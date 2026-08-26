import torch


def move_targets_to_device(targets, device):
    if isinstance(targets, list):
        moved = []
        for target in targets:
            moved.append(
                {
                    key: value.to(device) if torch.is_tensor(value) else value
                    for key, value in target.items()
                }
            )
        return moved

    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in targets.items()
    }


def split_eomt_targets(targets, mask_queries_logits):
    if isinstance(targets, list):
        mask_labels = [target["masks"].to(mask_queries_logits.dtype) for target in targets]
        class_labels = [target["labels"].long() for target in targets]
        return mask_labels, class_labels

    mask_labels = [
        targets["masks"][i].to(mask_queries_logits.dtype)
        for i in range(targets["masks"].shape[0])
    ]
    class_labels = [
        targets["labels"][i].long()
        for i in range(targets["labels"].shape[0])
    ]
    return mask_labels, class_labels


def targets_to_per_pixel(targets, ignore_index):
    if not isinstance(targets, list):
        if "seg_masks" in targets:
            return targets["seg_masks"]
        targets = [
            {key: value[i] for key, value in targets.items() if torch.is_tensor(value)}
            for i in range(targets["masks"].shape[0])
        ]

    per_pixel_targets = []
    for target in targets:
        per_pixel_target = torch.full(
            target["masks"].shape[-2:],
            ignore_index,
            dtype=target["labels"].dtype,
            device=target["labels"].device,
        )
        for i, mask in enumerate(target["masks"]):
            per_pixel_target[mask] = target["labels"][i]
        per_pixel_targets.append(per_pixel_target)
    return torch.stack(per_pixel_targets, dim=0)
