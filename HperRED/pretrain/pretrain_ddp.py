import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HperRED.dataset.distill_dataset import DistillDataset
from HperRED.models.build_distill_model import DistillEncoder
from HperRED.paths import PRETRAIN_DATA_ROOT
from HperRED.pretrain.criterion import DistillLoss_With_HyperGraph

DEFAULT_EXCLUDED_DATASETS = ("DSEC_v2e_noslomo", "DSEC_v2e_slomo", "ME3D")


import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def seed_everything(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def _event_encoder_state_dict(model):
    return {
        name: value
        for name, value in model.state_dict().items()
        if "event_encoder" in name
    }


def _load_event_encoder_state(model, event_state):
    model_state = model.state_dict()
    expected_state = _event_encoder_state_dict(model)
    missing_keys = sorted(set(expected_state) - set(event_state))
    unexpected_keys = sorted(set(event_state) - set(expected_state))
    shape_mismatches = [
        name
        for name in sorted(set(expected_state) & set(event_state))
        if expected_state[name].shape != event_state[name].shape
    ]
    if missing_keys or unexpected_keys or shape_mismatches:
        details = []
        if missing_keys:
            details.append(f"missing={missing_keys[:5]}")
        if unexpected_keys:
            details.append(f"unexpected={unexpected_keys[:5]}")
        if shape_mismatches:
            details.append(f"shape_mismatch={shape_mismatches[:5]}")
        raise RuntimeError(
            "Resume checkpoint event encoder state does not exactly match the "
            f"current model ({'; '.join(details)})"
        )

    model_state.update(event_state)
    model.load_state_dict(model_state, strict=True)
    return len(event_state), 0


def _save_checkpoint(
    checkpoint_dir,
    arch,
    epoch,
    iteration,
    model,
    optimizer,
    scheduler,
    config,
):
    epoch_idx = epoch + 1
    event_encoder_state = _event_encoder_state_dict(model)
    train_state = {
        "epoch": epoch_idx,
        "iteration": iteration,
        "arch": arch,
        "config": config,
        "event_encoder": event_encoder_state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }

    torch.save(event_encoder_state, checkpoint_dir / f"{arch}_Event_Encoder_EP{epoch_idx:02d}.pth")
    torch.save(train_state, checkpoint_dir / f"{arch}_TrainState_EP{epoch_idx:02d}.pth")
    torch.save(train_state, checkpoint_dir / "latest.pth")


def _format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:d}h{minutes:02d}m{seconds:02d}s"
    if minutes > 0:
        return f"{minutes:d}m{seconds:02d}s"
    return f"{seconds:d}s"


def _imagenet_stats(device, dtype):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=dtype).view(1, 3, 1, 1)
    return mean, std


def _build_center_lowpass_mask(height, width, device, dtype, cutoff_ratio, transition_ratio):
    max_radius = min(height, width) / 2.0
    cutoff = cutoff_ratio * max_radius
    transition = transition_ratio * max_radius

    yy = torch.arange(height, device=device, dtype=dtype).view(height, 1)
    xx = torch.arange(width, device=device, dtype=dtype).view(1, width)
    cy = (height - 1) / 2.0
    cx = (width - 1) / 2.0
    radius = torch.sqrt((yy - cy).pow(2) + (xx - cx).pow(2))

    if transition <= 0:
        return (radius <= cutoff).to(dtype=dtype)

    mask = torch.zeros((height, width), device=device, dtype=dtype)
    mask = torch.where(radius <= cutoff, torch.ones_like(mask), mask)
    band = (radius > cutoff) & (radius < cutoff + transition)
    taper = 0.5 * (1.0 + torch.cos(3.141592653589793 * (radius - cutoff) / transition))
    mask = torch.where(band, taper, mask)
    return mask


def _minmax_normalize_per_image_channel(x):
    flat = x.flatten(2)
    lo = flat.amin(dim=-1).view(x.shape[0], x.shape[1], 1, 1)
    hi = flat.amax(dim=-1).view(x.shape[0], x.shape[1], 1, 1)
    return ((x - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0)


def fourier_phase_lowmid_preprocess(batch, cutoff_ratio=0.35, transition_ratio=0.12):
    if batch.ndim != 4:
        raise ValueError(f"Expected BCHW tensor, got shape={tuple(batch.shape)}")
    if batch.shape[1] != 3:
        raise ValueError(f"Expected 3-channel tensor, got shape={tuple(batch.shape)}")
    if cutoff_ratio <= 0 or cutoff_ratio > 1:
        raise ValueError(f"cutoff_ratio must be in (0, 1], got {cutoff_ratio}")
    if transition_ratio < 0:
        raise ValueError(f"transition_ratio must be >= 0, got {transition_ratio}")

    # Inputs are ImageNet-normalized tensors. Do Fourier work in image space,
    # then normalize back to the encoder's expected input convention.
    input_dtype = batch.dtype
    mean, std = _imagenet_stats(batch.device, batch.dtype)
    x01 = (batch * std + mean).clamp(0.0, 1.0).float()

    freq = torch.fft.fft2(x01, dim=(-2, -1))
    phase_only = torch.exp(1j * torch.angle(freq))
    shifted = torch.fft.fftshift(phase_only, dim=(-2, -1))

    height, width = x01.shape[-2:]
    mask = _build_center_lowpass_mask(
        height=height,
        width=width,
        device=batch.device,
        dtype=x01.dtype,
        cutoff_ratio=cutoff_ratio,
        transition_ratio=transition_ratio,
    ).view(1, 1, height, width)
    lowmid_phase = shifted * mask

    rec = torch.fft.ifft2(
        torch.fft.ifftshift(lowmid_phase, dim=(-2, -1)),
        dim=(-2, -1),
    ).real
    rec01 = _minmax_normalize_per_image_channel(rec)
    mean, std = _imagenet_stats(batch.device, rec01.dtype)
    return ((rec01 - mean) / std).to(dtype=input_dtype)


def _resume_checkpoint(resume_path, model, optimizer, scheduler, rank):
    checkpoint = torch.load(resume_path, map_location="cpu")
    required = {"epoch", "iteration", "event_encoder", "optimizer", "scheduler"}
    missing = sorted(required - set(checkpoint))
    if missing:
        raise RuntimeError(
            f"Resume checkpoint {resume_path} is incomplete; missing fields: {missing}"
        )

    matched, _ = _load_event_encoder_state(model, checkpoint["event_encoder"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    start_epoch = int(checkpoint["epoch"])
    iteration = int(checkpoint["iteration"])
    if rank == 0:
        print(
            f"[resume] loaded complete train state from {resume_path}; "
            f"start_epoch={start_epoch}, iteration={iteration}, event_keys={matched}"
        )
    return start_epoch, iteration



def trainer(
    experiment_id="DINO01",
    epoch_num=10,
    batch_size=14,
    data_root=str(PRETRAIN_DATA_ROOT),
    exclude_datasets=DEFAULT_EXCLUDED_DATASETS,
    checkpoint_path=None,
    output_dir=None,
    arch="vits16",
    samples_per_epoch=100000,
    num_workers=4,
    seed=0,
    resume=None,
    learning_rate=0.000005,
    loss_type="hypergraph_simple",
    lambda_hyper_simple=1.0,
    lambda_response_simple=1.0,
    num_hyperedges_simple=128,
    topk_simple=32,
    hypergraph_branch_simple="both",
    fourier_phase_lowmid=False,
    fourier_cutoff_ratio=0.35,
    fourier_transition_ratio=0.12,
):
    # Set up distributed device
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device = torch.device("cuda", local_rank)
    seed = int(seed)
    process_seed = seed + rank
    seed_everything(process_seed)
    print(f"[init] == local rank: {local_rank}, global rank: {rank} ==")
    if rank == 0:
        print(f"[config] base_seed={seed}; process_seed=base_seed+global_rank")

    # Set project pathway
    if output_dir is None:
        project_dir = REPO_ROOT / "output" / experiment_id
    else:
        project_dir = Path(output_dir).expanduser()
    checkpoint_dir = project_dir / "checkpoints"
    if rank == 0:
        project_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    log_file = project_dir / "train.log"

    # Build dataloaders
    distilldataset = DistillDataset(
        W=640,
        H=480,
        S=1,
        samples_per_epoch=samples_per_epoch,
        data_root=data_root,
        exclude_datasets=exclude_datasets,
    )
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        distilldataset,
        shuffle=True,
        seed=seed,
    )
    dataloader_kwargs = {
        "dataset": distilldataset,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "sampler": train_sampler,
        "worker_init_fn": seed_worker,
        "generator": build_generator(process_seed),
    }
    if num_workers > 0:
        dataloader_kwargs["persistent_workers"] = True
        dataloader_kwargs["prefetch_factor"] = 2
    dataloader = torch.utils.data.DataLoader(**dataloader_kwargs)

    # Create the teacher and student encoders
    distill_encoder = DistillEncoder(
        arch=arch,
        checkpoint_path=checkpoint_path,
    )

    # Set trainable params
    train_params_embed = ["event_encoder.patch_embed"]
    train_params_backbone = [
        "event_encoder.blocks." + str(i) + "."
        for i in range(distill_encoder.event_encoder.n_blocks)
    ]

    train_params_embed_list = []
    train_params_backbone_list = []

    for n, p in distill_encoder.named_parameters():
        for p_name in train_params_embed:
            if p_name in n:
                p.requires_grad = True
                train_params_embed_list.append(n)

        for p_name in train_params_backbone:
            if p_name in n:
                p.requires_grad = True
                train_params_backbone_list.append(n)

    print("params_embed_trained:", train_params_embed_list)
    print("params_backbone_trained:",train_params_backbone_list)

    param_dicts = [
        {"params": [p for n, p in distill_encoder.named_parameters() if n in train_params_embed_list], "lr": learning_rate},
        {"params": [p for n, p in distill_encoder.named_parameters() if n in train_params_backbone_list], "lr": learning_rate},
    ]

    # Set multi-GPU train
    distill_encoder = distill_encoder.to(device)
    distill_encoder = DDP(distill_encoder,device_ids=[local_rank],output_device=local_rank)

    # Set optimizer
    optimizer = torch.optim.AdamW(param_dicts,weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.9)

    start_epoch = 0
    iteration = 1
    if resume is not None:
        resume_path = Path(resume).expanduser()
        start_epoch, iteration = _resume_checkpoint(
            resume_path=resume_path,
            model=distill_encoder,
            optimizer=optimizer,
            scheduler=scheduler,
            rank=rank,
        )
        dist.barrier()

    if loss_type != "hypergraph_simple":
        raise ValueError(
            f"Unsupported loss_type: {loss_type}. "
            "This release retains only hypergraph_simple."
        )
    loss_fun = DistillLoss_With_HyperGraph(
        num_hyperedges=num_hyperedges_simple,
        topk=topk_simple,
        lambda_hyper=lambda_hyper_simple,
        lambda_response=lambda_response_simple,
        hypergraph_branch=hypergraph_branch_simple,
    )

    checkpoint_config = {
        "experiment_id": experiment_id,
        "epoch_num": epoch_num,
        "batch_size": batch_size,
        "data_root": data_root,
        "exclude_datasets": list(exclude_datasets) if exclude_datasets is not None else [],
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "output_dir": str(project_dir),
        "arch": arch,
        "samples_per_epoch": samples_per_epoch,
        "num_workers": num_workers,
        "seed": seed,
        "learning_rate": learning_rate,
        "loss_type": loss_type,
        "lambda_hyper_simple": lambda_hyper_simple,
        "lambda_response_simple": lambda_response_simple,
        "num_hyperedges_simple": num_hyperedges_simple,
        "topk_simple": topk_simple,
        "hypergraph_branch_simple": hypergraph_branch_simple,
        "fourier_phase_lowmid": fourier_phase_lowmid,
        "fourier_cutoff_ratio": fourier_cutoff_ratio,
        "fourier_transition_ratio": fourier_transition_ratio,
    }
    if rank == 0 and fourier_phase_lowmid:
        print(
            "[fourier] enabled phase-lowmid preprocessing: "
            f"cutoff_ratio={fourier_cutoff_ratio}, "
            f"transition_ratio={fourier_transition_ratio}"
        )

    steps_per_epoch = len(dataloader)
    total_steps = steps_per_epoch * epoch_num
    run_start_time = time.time()
    start_iteration = iteration
    end_time = time.time()
    for epoch in range(start_epoch, epoch_num):
        train_sampler.set_epoch(epoch)
        for i,(images,events,masks) in enumerate(dataloader):
            data_time = time.time() - end_time
            images = images.to(device)
            events = events.to(device)
            masks = masks.to(device)
            if fourier_phase_lowmid:
                images = fourier_phase_lowmid_preprocess(
                    images,
                    cutoff_ratio=fourier_cutoff_ratio,
                    transition_ratio=fourier_transition_ratio,
                )
                events = fourier_phase_lowmid_preprocess(
                    events,
                    cutoff_ratio=fourier_cutoff_ratio,
                    transition_ratio=fourier_transition_ratio,
                )

            optimizer.zero_grad()

            image_embeddings_dict, event_embeddings_dict = distill_encoder(images,events)

            (
                loss,
                loss_sim,
                loss_intra,
                loss_cross,
                loss_hyper,
                loss_incidence,
                loss_prototype,
                loss_response,
            ) = loss_fun(
                image_embeddings_dict,
                event_embeddings_dict,
                masks,
            )
            loss.backward()

            # Gradient clipping/constraint.
            torch.nn.utils.clip_grad_norm_(distill_encoder.parameters(), 0.1)
            optimizer.step()
            iter_time = time.time() - end_time

            if rank == 0 and iteration % 20 == 1:
                completed_steps = epoch * steps_per_epoch + i + 1
                observed_steps = max(1, iteration - start_iteration + 1)
                avg_iter_time = (time.time() - run_start_time) / observed_steps
                remaining_steps = max(0, total_steps - completed_steps)
                eta = _format_duration(avg_iter_time * remaining_steps)
                log_str = (
                    "[Train: %d], [Iteration: %d/%d], Distill Loss: %.4f, "
                    "Similar Loss: %.4f, Intra-relation Loss: %.4f, "
                    "Cross-relation Loss: %.4f, Semantic-Hypergraph Loss: %.4f, "
                    "Incidence Loss: %.4f, Prototype Loss: %.4f, "
                    "Response Loss: %.4f, Data Time: %.2fs, Iter Time: %.2fs, "
                    "ETA: %s"
                ) % (
                    epoch + 1,
                    iteration,
                    total_steps,
                    loss.item(),
                    loss_sim.item(),
                    loss_fun.lambda_intra * loss_intra.item(),
                    loss_fun.lambda_cross * loss_cross.item(),
                    loss_fun.lambda_hyper * loss_hyper.item(),
                    loss_fun.lambda_hyper * loss_fun.lambda_incidence * loss_incidence.item(),
                    loss_fun.lambda_hyper * loss_fun.lambda_prototype * loss_prototype.item(),
                    loss_fun.lambda_hyper * loss_fun.lambda_response * loss_response.item(),
                    data_time,
                    iter_time,
                    eta,
                )
                with open(log_file, 'a') as f:
                    f.write(log_str + "\n")
                print(log_str)

            iteration += 1
            end_time = time.time()

        scheduler.step()
        if rank == 0:
            _save_checkpoint(
                checkpoint_dir=checkpoint_dir,
                arch=arch,
                epoch=epoch,
                iteration=iteration,
                model=distill_encoder,
                optimizer=optimizer,
                scheduler=scheduler,
                config=checkpoint_config,
            )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="HperRED DINOv3 distillation pretraining")
    parser.add_argument("--experiment-id", default="DINO")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=14)
    parser.add_argument("--data-root", default=str(PRETRAIN_DATA_ROOT))
    parser.add_argument(
        "--exclude-datasets",
        nargs="*",
        default=list(DEFAULT_EXCLUDED_DATASETS),
        help="Dataset names under data-root to skip during pretraining.",
    )
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--arch", choices=["vits16", "vitb16", "vitl16"], default="vits16")
    parser.add_argument("--samples-per-epoch", type=int, default=100000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--lr", type=float, default=0.000005)
    parser.add_argument("--loss-type", choices=["hypergraph_simple"], default="hypergraph_simple")
    parser.add_argument("--lambda-hyper-simple", type=float, default=1.0)
    parser.add_argument("--lambda-response-simple", type=float, default=1.0)
    parser.add_argument("--num-hyperedges-simple", type=int, default=128)
    parser.add_argument("--topk-simple", type=int, default=32)
    parser.add_argument(
        "--hypergraph-branch-simple",
        choices=["both", "event_event", "event_image"],
        default="both",
        help="Use both hypergraph branches, event-event only, or event-image only.",
    )
    parser.add_argument("--fourier-phase-lowmid", action="store_true")
    parser.add_argument("--fourier-cutoff-ratio", type=float, default=0.35)
    parser.add_argument("--fourier-transition-ratio", type=float, default=0.12)
    args = parser.parse_args()
    trainer(
        experiment_id=args.experiment_id,
        epoch_num=args.epochs,
        batch_size=args.batch_size,
        data_root=args.data_root,
        exclude_datasets=args.exclude_datasets,
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
        arch=args.arch,
        samples_per_epoch=args.samples_per_epoch,
        num_workers=args.num_workers,
        seed=args.seed,
        resume=args.resume,
        learning_rate=args.lr,
        loss_type=args.loss_type,
        lambda_hyper_simple=args.lambda_hyper_simple,
        lambda_response_simple=args.lambda_response_simple,
        num_hyperedges_simple=args.num_hyperedges_simple,
        topk_simple=args.topk_simple,
        hypergraph_branch_simple=args.hypergraph_branch_simple,
        fourier_phase_lowmid=args.fourier_phase_lowmid,
        fourier_cutoff_ratio=args.fourier_cutoff_ratio,
        fourier_transition_ratio=args.fourier_transition_ratio,
    )
