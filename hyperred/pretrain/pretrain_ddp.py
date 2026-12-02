import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HperRED.dataset.distill_dataset import DistillDataset
from HperRED.distributed import launch_workers
from HperRED.models.build_distill_model import DistillEncoder
from HperRED.paths import OUTPUT_ROOT, PRETRAIN_DATA_ROOT, PRETRAIN_RUN_NAMES
from HperRED.pretrain.criterion import DistillLoss_With_HyperGraph


DEFAULT_EPOCHS = 15
DEFAULT_BATCH_SIZE = 3
DEFAULT_WORLD_SIZE = 4
COMMON_DATASETS = (
    "COESOT", "Cityscapes_v2e_noslomo", "DAVIS17_existing_events", "DDD17",
    "DECD_v2e_noslomo", "DSEC", "FEVD", "GoPro_v2e_noslomo", "HighREV",
    "KITTI_image02_v2e_noslomo", "MVSEC", "SEE-600K", "VisEvent",
)
SYNTHETIC_DSEC = ("DSEC_v2e_noslomo", "DSEC_v2e_slomo")


def dataset_selection(arch, included, excluded):
    if included is None and excluded is None:
        if arch == "vits16":
            return COMMON_DATASETS + SYNTHETIC_DSEC, ()
        return COMMON_DATASETS, SYNTHETIC_DSEC + ("ME3D",)
    return included, excluded or ()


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
    return len(event_state)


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


def _resume_checkpoint(resume_path, model, optimizer, scheduler, rank):
    checkpoint = torch.load(resume_path, map_location="cpu")
    required = {"epoch", "iteration", "event_encoder", "optimizer", "scheduler"}
    missing = sorted(required - set(checkpoint))
    if missing:
        raise RuntimeError(
            f"Resume checkpoint {resume_path} is incomplete; missing fields: {missing}"
        )

    matched = _load_event_encoder_state(model, checkpoint["event_encoder"])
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
    experiment_id=None,
    epoch_num=DEFAULT_EPOCHS,
    batch_size=DEFAULT_BATCH_SIZE,
    data_root=str(PRETRAIN_DATA_ROOT),
    exclude_datasets=None,
    checkpoint_path=None,
    output_dir=None,
    arch="vits16",
    samples_per_epoch=100000,
    num_workers=4,
    seed=None,
    resume=None,
    learning_rate=0.000005,
    loss_type="hypergraph_simple",
    lambda_hyper_simple=2.0,
    num_hyperedges_simple=128,
    topk_simple=32,
    include_datasets=None,
):
    experiment_id = experiment_id or PRETRAIN_RUN_NAMES[arch]
    include_datasets, exclude_datasets = dataset_selection(arch, include_datasets, exclude_datasets)
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device = torch.device("cuda", local_rank)
    if seed is not None:
        seed_everything(int(seed) + rank)
    print(f"[init] == local rank: {local_rank}, global rank: {rank} ==")
    if rank == 0:
        print(f"[config] seed={seed}")

    if output_dir is None:
        project_dir = OUTPUT_ROOT / "pretraining" / experiment_id
    else:
        project_dir = Path(output_dir).expanduser()
    checkpoint_dir = project_dir / "checkpoints"
    if rank == 0:
        project_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    log_file = project_dir / "train.log"

    distilldataset = DistillDataset(
        W=640,
        H=480,
        S=1,
        samples_per_epoch=samples_per_epoch,
        data_root=data_root,
        include_datasets=include_datasets,
        exclude_datasets=exclude_datasets,
    )
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        distilldataset,
        shuffle=True,
        seed=0 if seed is None else int(seed),
    )
    dataloader_kwargs = {
        "dataset": distilldataset,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "sampler": train_sampler,
    }
    if seed is not None:
        dataloader_kwargs["worker_init_fn"] = seed_worker
        dataloader_kwargs["generator"] = build_generator(int(seed) + rank)
    if num_workers > 0:
        dataloader_kwargs["persistent_workers"] = True
        dataloader_kwargs["prefetch_factor"] = 2
    dataloader = torch.utils.data.DataLoader(**dataloader_kwargs)

    distill_encoder = DistillEncoder(
        arch=arch,
        checkpoint_path=checkpoint_path,
    )

    distill_encoder = distill_encoder.to(device)
    # Preserve the optimizer group order recorded in training checkpoints.
    param_dicts = []
    for log_name, component in (("embed", "patch_embed"), ("backbone", "blocks")):
        module = distill_encoder.event_encoder.get_submodule(component)
        module.requires_grad_(True)
        param_dicts.append({"params": list(module.parameters()), "lr": learning_rate})
        prefix = f"event_encoder.{component}"
        print(f"params_{log_name}_trained:", [name for name, _ in module.named_parameters(prefix=prefix)])

    distill_encoder = DDP(distill_encoder,device_ids=[local_rank],output_device=local_rank)

    optimizer = torch.optim.AdamW(param_dicts, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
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
    )

    checkpoint_config = {
        "experiment_id": experiment_id,
        "epoch_num": epoch_num,
        "batch_size": batch_size,
        "data_root": data_root,
        "world_size": dist.get_world_size(),
        "include_datasets": [dataset.name for dataset in distilldataset.datasets],
        "exclude_datasets": list(exclude_datasets),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "output_dir": str(project_dir),
        "arch": arch,
        "samples_per_epoch": samples_per_epoch,
        "num_workers": num_workers,
        "seed": seed,
        "learning_rate": learning_rate,
        "loss_type": loss_type,
        "lambda_hyper_simple": lambda_hyper_simple,
        "num_hyperedges_simple": num_hyperedges_simple,
        "topk_simple": topk_simple,
    }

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
            ) = loss_fun(
                image_embeddings_dict,
                event_embeddings_dict,
                masks,
            )
            loss.backward()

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
                    "Data Time: %.2fs, Iter Time: %.2fs, "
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="HperRED DINOv3 distillation pretraining")
    parser.add_argument("--experiment-id", help="Output run name (defaults to the archived run for --arch).")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Per-GPU batch size.")
    parser.add_argument("--data-root", default=str(PRETRAIN_DATA_ROOT))
    parser.add_argument(
        "--include-datasets", nargs="*",
        help="Dataset names to load. Defaults to the 15 (S) or 13 (B/L) archived sources. Pass an empty list to discover sources.",
    )
    parser.add_argument(
        "--exclude-datasets",
        nargs="*",
        help="Exclude named datasets. Used alone, this filters the sources discovered under data-root.",
    )
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--arch", choices=["vits16", "vitb16", "vitl16"], default="vits16")
    parser.add_argument("--samples-per-epoch", type=int, default=100000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, help="Fix the process and worker RNGs. The archived runs did not set a seed.")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--lr", type=float, default=0.000005)
    parser.add_argument("--loss-type", choices=["hypergraph_simple"], default="hypergraph_simple")
    parser.add_argument("--lambda-hyper-simple", type=float, default=2.0)
    parser.add_argument("--num-hyperedges-simple", type=int, default=128)
    parser.add_argument("--topk-simple", type=int, default=32)
    args = parser.parse_args(argv)
    args.experiment_id = args.experiment_id or PRETRAIN_RUN_NAMES[args.arch]
    args.include_datasets, args.exclude_datasets = dataset_selection(
        args.arch, args.include_datasets, args.exclude_datasets,
    )
    return args


if __name__ == "__main__":
    args = parse_args()
    launch_workers(__file__, DEFAULT_WORLD_SIZE)
    trainer(
        experiment_id=args.experiment_id,
        epoch_num=args.epochs,
        batch_size=args.batch_size,
        data_root=args.data_root,
        include_datasets=args.include_datasets,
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
        num_hyperedges_simple=args.num_hyperedges_simple,
        topk_simple=args.topk_simple,
    )
