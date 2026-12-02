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


def decode_semantic_masks(targets, ignore_index):
    if isinstance(targets, list):
        samples = ((sample["masks"], sample["labels"]) for sample in targets)
    else:
        samples = zip(targets["masks"], targets["labels"], strict=True)

    decoded = []
    for masks, labels in samples:
        dense = labels.new_full(masks.shape[-2:], ignore_index)
        # Later masks take precedence wherever annotations overlap.
        for index, region in enumerate(masks):
            dense[region] = labels[index]
        decoded.append(dense)
    return decoded


def targets_to_per_pixel(targets, ignore_index):
    if not isinstance(targets, list) and "seg_masks" in targets:
        return targets["seg_masks"]
    return torch.stack(decode_semantic_masks(targets, ignore_index))
