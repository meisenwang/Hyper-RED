import argparse

from torch.optim import AdamW

from HperRED.paths import DEFAULT_EVENT_WEIGHTS, OUTPUT_ROOT, PRETRAINED_ROOT, REPO_ROOT


def depth_argument_parser(dataset, argv):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--arch", default="vits16", choices=["vits16", "vitb16", "vitl16"])
    selector.add_argument("--protocol", default="full", choices=["full"])
    selected, _ = selector.parse_known_args(argv)
    parser = argparse.ArgumentParser(
        parents=[selector],
        description=f"HperRED DAv2 fine-tuning on {dataset.upper()}-Depth",
    )
    return parser, selected


def set_depth_paths(args, dataset, load_head=True):
    split_dir = REPO_ROOT / "splits"
    if args.train_file is None:
        args.train_file = [str(split_dir / f"{dataset}_depth_train.txt.gz")]
    if args.test_file is None:
        split = "validation" if dataset == "dsec" else "test"
        args.test_file = str(split_dir / f"{dataset}_depth_{split}.txt.gz")
    if args.event_weight is None:
        args.event_weight = str(DEFAULT_EVENT_WEIGHTS[args.arch])
    if args.head_weight is None and load_head:
        args.head_weight = str(PRETRAINED_ROOT / f"depth_anything_v2_metric_vkitti_{args.arch[:-2]}.pth")
    if args.experiment_id is None:
        args.experiment_id = f"{args.arch}_{args.protocol}"
    if args.save_path is None:
        args.save_path = str(OUTPUT_ROOT / "depth" / dataset / args.experiment_id)


def build_optimizer(model, args):
    encoder_params = []
    decoder_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("encoder.", "model.encoder.")):
            encoder_params.append(param)
        else:
            decoder_params.append(param)
    groups = [
        {"params": encoder_params, "lr": args.encoder_lr, "name": "encoder"},
        {"params": decoder_params, "lr": args.decoder_lr, "name": "decoder"},
    ]
    return AdamW(groups, betas=(0.9, 0.999), weight_decay=args.weight_decay)
