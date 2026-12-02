import torch
import torch.distributed as dist
from transformers import Mask2FormerConfig
from transformers.models.mask2former.modeling_mask2former import Mask2FormerLoss
from torchmetrics.classification import MulticlassJaccardIndex

from HperRED.downstream.eomt_transfer_utils import decode_semantic_masks, split_eomt_targets


def summarize_ess_confusion(confusion, class_names):
    """Report pixel accuracy and mean IoU over every benchmark class, including absent ones."""
    confusion = confusion.cpu()
    counts = confusion.to(torch.float64)
    correct = counts.diagonal()
    union = counts.sum(0) + counts.sum(1) - correct
    iou = correct.mul(100).div(union.clamp_min(1))

    scores = dict(zip(class_names, iou.unbind()))
    scores.update(
        mean_iou=iou.mean(),
        acc=correct.sum().mul(100).div(counts.sum().clamp_min(1)),
        cm=confusion,
    )
    return scores


# EoMT mask-classification loss, © 2025 Mobile Perception Systems Lab at TU/e (eomt/LICENSE).
# Upstream incorporates Apache-2.0 portions from Hugging Face Transformers, Mask2Former
# and DETR (Facebook, Inc. and its affiliates). See depth_anything_v2/LICENSE for Apache-2.0.
# https://github.com/tue-mps/eomt/blob/590a4bb9f34b725399c2a3728486766c8223ce57/training/mask_classification_loss.py
# Hyper-RED adapts target inputs, matching costs, and the returned training losses.
class SegmentLoss_MOET(Mask2FormerLoss):
    def __init__(self, num_classes=6,
                 ignore_index=None,
                 mask_coefficient=5.0,
                 dice_coefficient=5.0,
                 class_coefficient=2.0,
                 no_object_coefficient=0.1,
                 num_points=12544,
                 oversample_ratio=3.0,
                 importance_sample_ratio=0.75,
                 ):
        config = Mask2FormerConfig(
            num_labels=num_classes,
            train_num_points=num_points,
            oversample_ratio=oversample_ratio,
            importance_sample_ratio=importance_sample_ratio,
            no_object_weight=no_object_coefficient,
            mask_weight=mask_coefficient,
            dice_weight=dice_coefficient,
            class_weight=class_coefficient,
        )
        weights = {
            "loss_mask": mask_coefficient,
            "loss_dice": dice_coefficient,
            "loss_cross_entropy": class_coefficient,
        }
        super().__init__(config, weights)
        if not any(weights.values()):
            raise ValueError("At least one matching cost must be nonzero.")
        self.matcher.cost_class = class_coefficient
        self.num_classes = num_classes
        self.mask_coefficient = mask_coefficient
        self.dice_coefficient = dice_coefficient
        self.class_coefficient = class_coefficient

    def forward(self, mask_queries_logits, class_queries_logits, mask_labels=None, class_labels=None, targets=None):
        if targets is not None:
            mask_labels, class_labels = split_eomt_targets(targets, mask_queries_logits)

        if mask_labels is None or class_labels is None:
            raise ValueError("SegmentLoss_MOET needs either targets or mask_labels/class_labels.")

        device = class_queries_logits.device
        self.empty_weight = self.empty_weight.to(device)
        assignments = self.matcher(
            masks_queries_logits=mask_queries_logits,
            mask_labels=mask_labels,
            class_queries_logits=class_queries_logits,
            class_labels=class_labels,
        )
        indices = [(source.to(device), target.to(device)) for source, target in assignments]
        mask_losses = self.loss_masks(mask_queries_logits, mask_labels, indices)
        mask = mask_losses["loss_mask"]
        dice = mask_losses["loss_dice"]
        classification = self.loss_labels(class_queries_logits, class_labels, indices)["loss_cross_entropy"]
        total = mask * self.mask_coefficient + dice * self.dice_coefficient + classification * self.class_coefficient
        return total, mask, dice, classification

    def loss_masks(self, masks_queries_logits, mask_labels, indices):
        loss_masks = super().loss_masks(masks_queries_logits, mask_labels, indices, 1)

        num_masks = sum(len(tgt) for (_, tgt) in indices)
        num_masks_tensor = torch.as_tensor(
            num_masks, dtype=torch.float, device=masks_queries_logits.device
        )

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(num_masks_tensor)
            world_size = dist.get_world_size()
        else:
            world_size = 1

        num_masks = torch.clamp(num_masks_tensor / world_size, min=1)

        for key in loss_masks.keys():
            loss_masks[key] = loss_masks[key] / num_masks

        return loss_masks



class MetricsSemseg_EoMT:
    def __init__(self, num_classes, ignore_label):
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.metrics = MulticlassJaccardIndex(
            num_classes=num_classes,
            validate_args=False,
            ignore_index=ignore_label,
            average=None,
            sync_on_compute=False,
        )


    def update_metrics_semantic(self, preds, targets):
        decoded = self.to_per_pixel_targets_semantic(targets)
        for prediction, target in zip(preds, decoded, strict=True):
            self.metrics.update(prediction.unsqueeze(0), target.unsqueeze(0))

    def to_per_pixel_targets_semantic(self, targets):
        return decode_semantic_masks(targets, self.ignore_label)
