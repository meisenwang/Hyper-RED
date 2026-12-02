import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillLoss_With_HyperGraph(nn.Module):
    """Distill image tokens (Q) into event tokens (K) with masked L1,
    pairwise graph alignment, and semantic hypergraph alignment.

    Pairwise similarities are Q Q^T (image), K K^T (event), and Q K^T
    (cross-modal). The teacher's image similarities define the hyperedges
    used to align membership distributions and prototypes.
    """

    def __init__(
        self,
        num_hyperedges=128,
        topk=32,
        temperature=0.07,
        sim_threshold=0.1,
        lambda_intra=10.0,
        lambda_cross=4.0,
        lambda_hyper=2.0,
        lambda_incidence=1.0,
        lambda_prototype=1.0,
        eps=1e-6,
    ):
        super().__init__()

        self.num_hyperedges = num_hyperedges
        self.topk = topk
        self.temperature = temperature
        self.sim_threshold = sim_threshold

        self.lambda_intra = lambda_intra
        self.lambda_cross = lambda_cross
        self.lambda_hyper = lambda_hyper
        self.lambda_incidence = lambda_incidence
        self.lambda_prototype = lambda_prototype
        self.eps = eps

        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()

    def forward(self, image_embeddings_dict, event_embeddings_dict, masks):
        """
        Args:
            image_embeddings_dict['x_norm_patchtokens']: [B, N, C]
                teacher image tokens

            event_embeddings_dict['x_norm_patchtokens']: [B, N, C]
                student event tokens

            masks: [B, H, W, 1] or [B, N, 1]
                event activation mask

        Returns:
            loss:
                total loss

            loss_sim:
                masked L1 loss

            loss_intra:
                event-event graph loss

            loss_cross:
                image-event cross graph loss

            loss_hyper:
                hypergraph loss

            loss_incidence:
                hyperedge membership alignment loss

            loss_prototype:
                hyperedge prototype alignment loss
        """

        image_features = image_embeddings_dict["x_norm_patchtokens"]
        event_features = event_embeddings_dict["x_norm_patchtokens"]

        B, N, C = image_features.shape

        # masks: [B, H, W, 1] -> [B, N, 1]
        masks = masks.view(B, -1, 1).to(
            device=image_features.device,
            dtype=image_features.dtype,
        )

        if masks.shape[1] != N:
            raise ValueError(
                f"Mask token number {masks.shape[1]} does not match feature token number {N}."
            )

        # Masked L1 distillation.
        image_target = image_features.detach()

        masked_image_features = image_target * masks
        masked_event_features = event_features * masks

        loss_sim = self.l1_loss(
            masked_event_features,
            masked_image_features,
        )

        # Pairwise graph structure loss.
        image_norm = F.normalize(masked_image_features, dim=-1)
        event_norm = F.normalize(masked_event_features, dim=-1)

        # [B, N, N]
        image_sim = torch.matmul(
            image_norm,
            image_norm.transpose(-1, -2),
        ).detach()

        event_sim = torch.matmul(
            event_norm,
            event_norm.transpose(-1, -2),
        )

        cross_sim = torch.matmul(
            image_norm,
            event_norm.transpose(-1, -2),
        )

        # remove negative similarities
        image_sim = image_sim.clamp_min(0.0)
        event_sim = event_sim.clamp_min(0.0)
        cross_sim = cross_sim.clamp_min(0.0)

        # keep only high-confidence structural relations from the teacher
        teacher_keep = image_sim > self.sim_threshold

        image_sim = image_sim.masked_fill(~teacher_keep, 0.0)
        event_sim = event_sim.masked_fill(~teacher_keep, 0.0)
        cross_sim = cross_sim.masked_fill(~teacher_keep, 0.0)

        loss_intra = self.mse_loss(event_sim, image_sim)
        loss_cross = self.mse_loss(cross_sim, image_sim)

        # Semantic hypergraph structure loss.
        (
            loss_hyper,
            loss_incidence,
            loss_prototype,
        ) = self._semantic_hypergraph_loss(
            teacher_score=image_sim,
            event_score=event_sim,
            cross_score=cross_sim,
            teacher_features=image_norm,
            event_features=event_norm,
        )

        loss = (
            loss_sim
            + self.lambda_intra * loss_intra
            + self.lambda_cross * loss_cross
            + self.lambda_hyper * loss_hyper
        )

        return (
            loss,
            loss_sim,
            loss_intra,
            loss_cross,
            loss_hyper,
            loss_incidence,
            loss_prototype,
        )

    def _semantic_hypergraph_loss(
        self,
        teacher_score,
        event_score,
        cross_score,
        teacher_features,
        event_features,
    ):
        """
        Build teacher-guided semantic hyperedges and align the event student hypergraph structure.

        Args:
            teacher_score: [B, N, N]
                image-image similarity graph

            event_score: [B, N, N]
                event-event similarity graph

            cross_score: [B, N, N]
                image-event similarity graph

            teacher_features: [B, N, C]
                normalized image features

            event_features: [B, N, C]
                normalized event features
        """

        B, N, C = teacher_features.shape

        E = min(self.num_hyperedges, N)
        K = min(self.topk, N)

        # Rank anchors by total teacher similarity: anchor_score[i] = sum_j teacher_score[i, j].
        anchor_score = teacher_score.sum(dim=-1)  # [B, N]

        anchor_value, anchor_idx = torch.topk(
            anchor_score,
            k=E,
            dim=-1,
        )  # [B, E]

        valid_anchor = anchor_value > self.eps  # [B, E]

        if valid_anchor.float().sum() == 0:
            zero = event_features.sum() * 0.0
            return zero, zero, zero

        # Each anchor selects its top-k members from the teacher graph.
        teacher_anchor_score = self._gather_anchor_score(
            teacher_score,
            anchor_idx,
        )  # [B, E, N]

        member_value, member_idx = torch.topk(
            teacher_anchor_score,
            k=K,
            dim=-1,
        )  # [B, E, K]

        valid_member = member_value > self.eps  # [B, E, K]
        valid_member = valid_member & valid_anchor.unsqueeze(-1)

        # H_teacher, H_event, and H_cross are membership distributions from
        # image-image, event-event, and image-event similarities, respectively.
        teacher_logits = self._gather_member_score(
            teacher_score,
            anchor_idx,
            member_idx,
        )  # [B, E, K]

        event_logits = self._gather_member_score(
            event_score,
            anchor_idx,
            member_idx,
        )  # [B, E, K]

        cross_logits = self._gather_member_score(
            cross_score,
            anchor_idx,
            member_idx,
        )  # [B, E, K]

        H_teacher = self._masked_softmax(
            teacher_logits,
            valid_member,
        ).detach()

        H_event = self._masked_softmax(
            event_logits,
            valid_member,
        )

        H_cross = self._masked_softmax(
            cross_logits,
            valid_member,
        )

        # valid hyperedge: at least one valid member
        valid_edge = valid_member.any(dim=-1)  # [B, E]
        loss_incidence_event = self._incidence_kl_loss(
            H_teacher,
            H_event,
            valid_edge,
        )

        loss_incidence_cross = self._incidence_kl_loss(
            H_teacher,
            H_cross,
            valid_edge,
        )

        loss_incidence = loss_incidence_event + loss_incidence_cross

        # For each edge e, L2-normalize the weighted sum of its member tokens:
        # P[e] = normalize(sum_k H[e, k] * tokens[member_idx[e, k]]).
        teacher_member_tokens = self._gather_member_tokens(
            teacher_features,
            member_idx,
        )  # [B, E, K, C]

        event_member_tokens = self._gather_member_tokens(
            event_features,
            member_idx,
        )  # [B, E, K, C]

        P_teacher = self._hyperedge_prototype(
            teacher_member_tokens,
            H_teacher,
        ).detach()  # [B, E, C]

        P_event = self._hyperedge_prototype(
            event_member_tokens,
            H_event,
        )  # [B, E, C]

        P_cross = self._hyperedge_prototype(
            event_member_tokens,
            H_cross,
        )  # [B, E, C]

        loss_proto_event = self._prototype_cosine_loss(
            P_teacher,
            P_event,
            valid_edge,
        )

        loss_proto_cross = self._prototype_cosine_loss(
            P_teacher,
            P_cross,
            valid_edge,
        )

        loss_prototype = loss_proto_event + loss_proto_cross

        loss_hyper = (
            self.lambda_incidence * loss_incidence
            + self.lambda_prototype * loss_prototype
        )

        return loss_hyper, loss_incidence, loss_prototype

    def _gather_anchor_score(self, score, anchor_idx):
        """
        Args:
            score: [B, N, N]
            anchor_idx: [B, E]

        Returns:
            anchor_score: [B, E, N]
        """
        B, N, _ = score.shape
        E = anchor_idx.shape[1]

        index = anchor_idx.unsqueeze(-1).expand(B, E, N)
        anchor_score = score.gather(dim=1, index=index)

        return anchor_score

    def _gather_member_score(self, score, anchor_idx, member_idx):
        """
        Args:
            score: [B, N, N]
            anchor_idx: [B, E]
            member_idx: [B, E, K]

        Returns:
            member_score: [B, E, K]
        """
        anchor_score = self._gather_anchor_score(
            score,
            anchor_idx,
        )  # [B, E, N]

        member_score = anchor_score.gather(
            dim=2,
            index=member_idx,
        )  # [B, E, K]

        return member_score

    def _gather_member_tokens(self, features, member_idx):
        """
        Args:
            features: [B, N, C]
            member_idx: [B, E, K]

        Returns:
            member_tokens: [B, E, K, C]
        """
        B, N, C = features.shape
        _, E, K = member_idx.shape

        expanded_features = features[:, None, :, :].expand(
            B,
            E,
            N,
            C,
        )  # [B, E, N, C]

        index = member_idx[..., None].expand(
            B,
            E,
            K,
            C,
        )  # [B, E, K, C]

        member_tokens = expanded_features.gather(
            dim=2,
            index=index,
        )  # [B, E, K, C]

        return member_tokens

    def _masked_softmax(self, logits, valid_mask):
        """
        Masked softmax over hyperedge members.

        Args:
            logits: [B, E, K]
            valid_mask: [B, E, K]

        Returns:
            prob: [B, E, K]
        """
        logits = logits / self.temperature

        logits = logits.masked_fill(
            ~valid_mask,
            -1.0e4,
        )

        prob = torch.softmax(
            logits,
            dim=-1,
        )

        prob = prob * valid_mask.to(prob.dtype)

        prob = prob / prob.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(self.eps)

        return prob

    def _incidence_kl_loss(self, H_teacher, H_student, valid_edge):
        """
        KL(H_teacher || H_student)

        Args:
            H_teacher: [B, E, K]
            H_student: [B, E, K]
            valid_edge: [B, E]

        Returns:
            scalar loss
        """
        H_teacher = H_teacher.detach().clamp_min(self.eps)
        H_student = H_student.clamp_min(self.eps)

        kl = H_teacher * (
            torch.log(H_teacher)
            - torch.log(H_student)
        )  # [B, E, K]

        kl = kl.sum(dim=-1)  # [B, E]

        valid_edge = valid_edge.to(kl.dtype)

        loss = (kl * valid_edge).sum()
        loss = loss / valid_edge.sum().clamp_min(1.0)

        return loss

    def _hyperedge_prototype(self, member_tokens, H):
        """
        Compute hyperedge prototype.

        Args:
            member_tokens: [B, E, K, C]
            H: [B, E, K]

        Returns:
            prototype: [B, E, C]
        """
        prototype = (
            H[..., None] * member_tokens
        ).sum(dim=2)  # [B, E, C]

        prototype = F.normalize(
            prototype,
            dim=-1,
        )

        return prototype

    def _prototype_cosine_loss(self, P_teacher, P_student, valid_edge):
        """
        Prototype alignment by cosine distance.

        Args:
            P_teacher: [B, E, C]
            P_student: [B, E, C]
            valid_edge: [B, E]

        Returns:
            scalar loss
        """
        P_teacher = P_teacher.detach()

        cosine_dist = 1.0 - F.cosine_similarity(
            P_student,
            P_teacher,
            dim=-1,
        )  # [B, E]

        valid_edge = valid_edge.to(cosine_dist.dtype)

        loss = (cosine_dist * valid_edge).sum()
        loss = loss / valid_edge.sum().clamp_min(1.0)

        return loss
