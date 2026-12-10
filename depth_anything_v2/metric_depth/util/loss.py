# Hyper-RED extended the Depth Anything V2 loss with auxiliary RMSE and L1 terms.

import torch
from torch import nn


class SiLogLoss(nn.Module):
    def __init__(self, lambd=0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach()
        diff_log = torch.log(target[valid_mask]) - torch.log(pred[valid_mask])
        loss = torch.sqrt(torch.pow(diff_log, 2).mean() -
                          self.lambd * torch.pow(diff_log.mean(), 2))

        return loss


def compute_depth_loss(pred, depth, mask, criterion, args, *, sample_wise=False):
    silog_loss = criterion(pred, depth, mask)
    loss = silog_loss
    loss_parts = {
        "silog": float(silog_loss.detach().item()),
        "rmse_aux": 0.0,
        "l1_aux": 0.0,
    }

    if args.rmse_loss_weight <= 0 and args.l1_loss_weight <= 0:
        return loss, loss_parts

    valid_pred = pred[mask]
    valid_depth = depth[mask]
    if valid_pred.numel() == 0:
        return loss, loss_parts

    normalizer = max(float(args.aux_depth_loss_normalizer), 1e-6)
    if sample_wise:
        rmse_values = []
        l1_values = []
        for sample_idx in range(pred.shape[0]):
            sample_mask = mask[sample_idx]
            if sample_mask.sum() == 0:
                continue
            diff = pred[sample_idx][sample_mask] - depth[sample_idx][sample_mask]
            if args.rmse_loss_weight > 0:
                rmse_values.append(torch.sqrt(torch.mean(diff.square()) + 1e-6))
            if args.l1_loss_weight > 0:
                l1_values.append(torch.mean(diff.abs()))
        if rmse_values:
            rmse_aux = torch.stack(rmse_values).mean() / normalizer
            loss = loss + float(args.rmse_loss_weight) * rmse_aux
            loss_parts["rmse_aux"] = float(rmse_aux.detach().item())
        if l1_values:
            l1_aux = torch.stack(l1_values).mean() / normalizer
            loss = loss + float(args.l1_loss_weight) * l1_aux
            loss_parts["l1_aux"] = float(l1_aux.detach().item())
    else:
        diff = valid_pred - valid_depth
        if args.rmse_loss_weight > 0:
            rmse_aux = torch.sqrt(torch.mean(diff.square()) + 1e-6) / normalizer
            loss = loss + float(args.rmse_loss_weight) * rmse_aux
            loss_parts["rmse_aux"] = float(rmse_aux.detach().item())
        if args.l1_loss_weight > 0:
            l1_aux = torch.mean(diff.abs()) / normalizer
            loss = loss + float(args.l1_loss_weight) * l1_aux
            loss_parts["l1_aux"] = float(l1_aux.detach().item())
    return loss, loss_parts
