import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillLoss_With_HyperGraph(nn.Module):
    """
    Hypergraph extension of the pairwise graph distillation loss.
    Extends pairwise graph structure distillation to semantic hypergraph distillation.

    It contains:
    1. masked L1 distillation
       masked L1 distillation

    2. pairwise graph structure distillation
       pairwise graph structure distillation:
       image_sim  = Q Q^T
       event_sim  = K K^T
       cross_sim  = Q K^T

    3. semantic hypergraph distillation
       semantic hypergraph distillation:
       use teacher image_sim to build hyperedges,
       then align event incidence distribution and hyperedge prototypes.
       use the teacher's image_sim to construct hyperedges,
       then align event hyperedge membership distributions and prototypes.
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
        lambda_response=1.0,
        hypergraph_branch="both",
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
        self.lambda_response = lambda_response

        valid_branches = {"both", "event_event", "event_image"}
        if hypergraph_branch not in valid_branches:
            raise ValueError(
                f"Unsupported hypergraph_branch={hypergraph_branch!r}; "
                f"expected one of {sorted(valid_branches)}."
            )
        self.hypergraph_branch = hypergraph_branch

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

            loss_response:
                hypergraph response alignment loss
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

        # ------------------------------------------------------------------
        # 1. masked L1 distillation
        #    masked L1 distillation
        # ------------------------------------------------------------------
        image_target = image_features.detach()

        masked_image_features = image_target * masks
        masked_event_features = event_features * masks

        loss_sim = self.l1_loss(
            masked_event_features,
            masked_image_features,
        )

        # ------------------------------------------------------------------
        # 2. original pairwise graph structure loss
        #    original pairwise graph structure loss
        # ------------------------------------------------------------------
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

        # remove negative similarity
        # remove negative similarities
        image_sim = image_sim.clamp_min(0.0)
        event_sim = event_sim.clamp_min(0.0)
        cross_sim = cross_sim.clamp_min(0.0)

        # keep only teacher high-confidence relations
        # keep only high-confidence structural relations from the teacher
        teacher_keep = image_sim > self.sim_threshold

        image_sim = image_sim.masked_fill(~teacher_keep, 0.0)
        event_sim = event_sim.masked_fill(~teacher_keep, 0.0)
        cross_sim = cross_sim.masked_fill(~teacher_keep, 0.0)

        loss_intra = self.mse_loss(event_sim, image_sim)
        loss_cross = self.mse_loss(cross_sim, image_sim)

        # ------------------------------------------------------------------
        # 3. semantic hypergraph structure loss
        #    semantic hypergraph structure loss
        # ------------------------------------------------------------------
        (
            loss_hyper,
            loss_incidence,
            loss_prototype,
            loss_response,
        ) = self._semantic_hypergraph_loss(
            teacher_score=image_sim,
            event_score=event_sim,
            cross_score=cross_sim,
            teacher_features=image_norm,
            event_features=event_norm,
        )

        # ------------------------------------------------------------------
        # 4. total loss
        #    total loss
        # ------------------------------------------------------------------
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
            loss_response,
        )

    # ----------------------------------------------------------------------
    # Hypergraph construction and loss
    # Hypergraph construction and loss
    # ----------------------------------------------------------------------
    def _semantic_hypergraph_loss(
        self,
        teacher_score,
        event_score,
        cross_score,
        teacher_features,
        event_features,
    ):
        """
        Build teacher-guided semantic hyperedges and align student hypergraph.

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

        # --------------------------------------------------------------
        # Step 1. select anchor tokens
        # Step 1: select anchor tokens
        #
        # anchor_score[i] = sum_j teacher_score[i, j]
        # Meaning: how many other tokens the teacher considers structurally related to this token.
        # --------------------------------------------------------------
        anchor_score = teacher_score.sum(dim=-1)  # [B, N]

        anchor_value, anchor_idx = torch.topk(
            anchor_score,
            k=E,
            dim=-1,
        )  # [B, E]

        valid_anchor = anchor_value > self.eps  # [B, E]

        if valid_anchor.float().sum() == 0:
            zero = event_features.sum() * 0.0
            return zero, zero, zero, zero

        # --------------------------------------------------------------
        # Step 2. use teacher graph to select hyperedge members
        # Step 2: use the teacher graph structure to select members for each hyperedge
        #
        # For each anchor i, select TopK tokens from teacher_score[i, :].
        # For each anchor i, select top-k tokens from teacher_score[i, :].
        # --------------------------------------------------------------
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

        # --------------------------------------------------------------
        # Step 3. build incidence distribution
        # Step 3: construct the hyperedge incidence distribution H
        #
        # H_teacher: teacher membership distribution
        # H_event: event-event membership distribution
        # H_cross: image-event cross membership distribution
        # --------------------------------------------------------------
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
        zero = event_features.sum() * 0.0
        use_event_branch = self.hypergraph_branch in ("both", "event_event")
        use_cross_branch = self.hypergraph_branch in ("both", "event_image")

        # --------------------------------------------------------------
        # Step 4. incidence alignment loss
        # Step 4: hyperedge membership alignment loss
        #
        # KL(H_teacher || H_event) + KL(H_teacher || H_cross)
        # --------------------------------------------------------------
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

        loss_incidence = zero
        if use_event_branch:
            loss_incidence = loss_incidence + loss_incidence_event
        if use_cross_branch:
            loss_incidence = loss_incidence + loss_incidence_cross

        # --------------------------------------------------------------
        # Step 5. hyperedge prototype alignment loss
        # Step 5: hyperedge prototype alignment loss
        #
        # P_teacher = sum_j H_teacher[j, e] * Q_j
        # P_event   = sum_j H_event[j, e]   * K_j
        # --------------------------------------------------------------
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

        loss_prototype = zero
        if use_event_branch:
            loss_prototype = loss_prototype + loss_proto_event
        if use_cross_branch:
            loss_prototype = loss_prototype + loss_proto_cross


        Y_teacher, response_mask = self._hypergraph_response(
            teacher_features,
            member_idx,
            H_teacher,
        )
        Y_teacher = Y_teacher.detach()

        Y_event, _ = self._hypergraph_response(
            event_features,
            member_idx,
            H_event,
        )

        Y_cross, _ = self._hypergraph_response(
            event_features,
            member_idx,
            H_cross,
        )

        loss_response_event = self._masked_token_l1_loss(
            Y_event,
            Y_teacher,
            response_mask,
        )
        loss_response_cross = self._masked_token_l1_loss(
            Y_cross,
            Y_teacher,
            response_mask,
        )

        loss_response = zero
        if use_event_branch:
            loss_response = loss_response + loss_response_event
        if use_cross_branch:
            loss_response = loss_response + loss_response_cross

        # --------------------------------------------------------------
        # Step 6. final hypergraph loss
        # Step 6: final hypergraph loss
        # --------------------------------------------------------------
        loss_hyper = (
            self.lambda_incidence * loss_incidence
            + self.lambda_prototype * loss_prototype
            + self.lambda_response * loss_response
        )

        return loss_hyper, loss_incidence, loss_prototype, loss_response

    # ----------------------------------------------------------------------
    # Helper functions
    # Helper functions
    # ----------------------------------------------------------------------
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

    def _masked_token_l1_loss(self, pred, target, valid_token):
        """
        L1 over only tokens touched by at least one valid hyperedge.

        Args:
            pred: [B, N, C]
            target: [B, N, C]
            valid_token: [B, N, 1]
        """
        valid_token = valid_token.to(dtype=pred.dtype)
        abs_error = torch.abs(pred - target) * valid_token
        denom = valid_token.sum().clamp_min(1.0) * pred.shape[-1]

        return abs_error.sum() / denom

    def _hypergraph_response(self, features, member_idx, H):
        """
        token -> hyperedge -> token hypergraph propagation.

        Args:
            features: [B, N, C]
                token features

            member_idx: [B, E, K]
                token indices connected to each hyperedge

            H: [B, E, K]
                membership weights within each hyperedge

        Returns:
            response: [B, N, C]
                token responses after hypergraph propagation

            valid_token: [B, N, 1]
                whether a token is touched by at least one valid hyperedge
        """
        B, N, C = features.shape
        _, E, K = member_idx.shape

        # 1. Gather member tokens for each hyperedge.
        member_tokens = self._gather_member_tokens(
            features,
            member_idx,
        )  # [B, E, K, C]

        # 2. Node -> edge: aggregate member tokens into hyperedge prototypes.
        edge_proto = (
            H[..., None] * member_tokens
        ).sum(dim=2)  # [B, E, C]

        edge_proto = F.normalize(edge_proto, dim=-1, eps=self.eps)

        # 3. Edge -> node: propagate hyperedge prototypes back to each member token.
        msg = H[..., None] * edge_proto[:, :, None, :]  # [B, E, K, C]

        response = torch.zeros_like(features)
        norm = torch.zeros(
            B,
            N,
            1,
            device=features.device,
            dtype=features.dtype,
        )

        response.scatter_add_(
            dim=1,
            index=member_idx[..., None].expand(B, E, K, C).reshape(B, E * K, C),
            src=msg.reshape(B, E * K, C),
        )

        norm.scatter_add_(
            dim=1,
            index=member_idx[..., None].reshape(B, E * K, 1),
            src=H[..., None].reshape(B, E * K, 1),
        )

        valid_token = norm > self.eps

        response = response / (norm + self.eps)
        response = F.normalize(response, dim=-1, eps=self.eps)

        return response, valid_token.detach()
