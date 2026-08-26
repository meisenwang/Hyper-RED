#!/usr/bin/env python3
"""Plot the completed ViT-S/B/L pretraining losses from vfm-best logs.

One PNG and one PDF are written for each model.

The released logs do not contain literal PRD/HOI/HOC fields. For the figure,
we use the following explicit operational mapping:
  L1  = Similar Loss
  PRD  = weighted Intra-relation + weighted Cross-relation
  HOI  = weighted Incidence Loss
  HOC  = weighted Prototype Loss
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D


FIELD_RE = re.compile(
    r"\[Train:\s*(?P<epoch>\d+)\].*?"
    r"\[Iteration:\s*(?P<step>\d+)/\d+\].*?"
    r"Distill Loss:\s*(?P<total>[0-9.eE+-]+),\s*"
    r"Similar Loss:\s*(?P<l1>[0-9.eE+-]+),\s*"
    r"Intra-relation Loss:\s*(?P<intra>[0-9.eE+-]+),\s*"
    r"Cross-relation Loss:\s*(?P<cross>[0-9.eE+-]+),\s*"
    r"Semantic-Hypergraph Loss:\s*(?P<hyper>[0-9.eE+-]+),\s*"
    r"Incidence Loss:\s*(?P<incidence>[0-9.eE+-]+),\s*"
    r"Prototype Loss:\s*(?P<prototype>[0-9.eE+-]+),\s*"
    r"Response Loss:\s*(?P<response>[0-9.eE+-]+)"
)


RUNS = {
    "ViT-S": "vits16_hypergraph_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus3456",
    "ViT-B": "vitb16_hg_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus4auto",
    "ViT-L": "vitl16_hg_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus4auto",
}


def read_log(path: Path):
    # Keep the last occurrence for a duplicated (epoch, step) from a resume.
    records = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = FIELD_RE.search(line)
        if not match:
            continue
        values = match.groupdict()
        epoch = int(values.pop("epoch"))
        step = int(values.pop("step"))
        values = {key: float(value) for key, value in values.items()}
        values["prd"] = values["intra"] + values["cross"]
        values["hoi"] = values["incidence"]
        values["hoc"] = values["prototype"]
        records[(epoch, step)] = {"step": step, **values}
    return [records[key] for key in sorted(records)]


def exponential_smooth(values, alpha):
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"smoothing alpha must be in (0, 1], got {alpha}")
    smoothed = [values[0]]
    for value in values[1:]:
        smoothed.append(alpha * value + (1.0 - alpha) * smoothed[-1])
    return smoothed


def configure_font():
    requested = "Comic Sans MS"
    available = {font.name for font in font_manager.fontManager.ttflist}
    if requested in available:
        family = requested
    else:
        family = "DejaVu Sans"
        print(
            f"Warning: {requested!r} is not installed; using {family!r} as a fallback.",
        )
    plt.rcParams.update({"font.family": family})
    return family


def plot_model(args, root, model, run_name, colors, labels, font_family):
    log_path = root / run_name / "train.log"
    records = read_log(log_path)
    if not records:
        raise RuntimeError(f"No matching loss records found in {log_path}")

    steps = [record["step"] for record in records]
    ymax = max(
        max(exponential_smooth([record[key] for record in records], args.smoothing_alpha))
        for key in ("l1", "prd", "hoi", "hoc")
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_slug = model.lower().replace("-", "")

    for with_text in (True, False):
        fig, axis = plt.subplots(figsize=(12.8, 4.8))
        if with_text:
            fig.subplots_adjust(left=0.085, right=0.985, top=0.83, bottom=0.22)
        else:
            fig.subplots_adjust(left=0.035, right=0.995, top=0.985, bottom=0.04)

        for key in ("l1", "prd", "hoi", "hoc"):
            values = exponential_smooth(
                [record[key] for record in records],
                args.smoothing_alpha,
            )
            axis.plot(
                steps,
                values,
                color=colors[key],
                linewidth=1.0,
                alpha=0.92,
                solid_capstyle="round",
                label=labels[key],
            )

        if model in {"ViT-S", "ViT-B"}:
            axis.set_ylim(0.0, 0.4)
        else:
            axis.set_ylim(0.0, ymax * 1.08)
        axis.grid(axis="y", color="#c8c8c8", linewidth=0.6, alpha=0.58)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

        if with_text:
            axis.set_ylabel("Loss", fontsize=12)
            axis.set_xlabel("Training step", fontsize=12)
            axis.set_title(
                f"{model} cross-modal distillation losses",
                loc="left",
                fontsize=16,
                fontweight="bold",
                pad=10,
            )
            axis.tick_params(axis="both", labelsize=10)
            axis.legend(
                handles=[
                    Line2D([0], [0], color=colors[key], linewidth=2.2, label=labels[key])
                    for key in ("l1", "prd", "hoi", "hoc")
                ],
                loc="upper right",
                frameon=True,
                framealpha=0.94,
                edgecolor="#c8c8c8",
                fontsize=11,
            )
            fig.text(
                0.085,
                0.055,
                "Operational mapping: PRD = weighted Intra + Cross; HOI = weighted Incidence; "
                "HOC = weighted Prototype. Logs sampled every 20 steps. "
                f"EMA alpha = {args.smoothing_alpha:.2f}.",
                fontsize=8.5,
                color="#555555",
            )
        else:
            # Keep only the curves and axes; all textual annotations are omitted.
            axis.set_xticks([])
            axis.set_yticks([])
            axis.tick_params(
                axis="both",
                which="both",
                length=0,
                labelbottom=False,
                labelleft=False,
            )

        suffix = "with_text" if with_text else "no_text"
        output_stem = output_dir / f"{args.output_prefix}_{model_slug}_prd_hoi_hoc_{suffix}"
        fig.savefig(output_stem.with_suffix(".png"), dpi=300, facecolor="white")
        fig.savefig(output_stem.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)
        print(f"{model} ({suffix}): {output_stem}.png, {output_stem}.pdf ({font_family})")


def plot(args):
    root = Path(args.pretraining_root)
    font_family = configure_font()
    colors = {
        "l1": "#D81B60",
        "prd": "#0072B2",
        "hoi": "#009E73",
        "hoc": "#E69F00",
    }
    labels = {
        "l1": "L1 loss",
        "prd": "PRD loss",
        "hoi": "HOI",
        "hoc": "HOC",
    }

    for model, run_name in RUNS.items():
        plot_model(args, root, model, run_name, colors, labels, font_family)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pretraining-root",
        default="/repository/wangmeisen/ckpt/vfm-best/pretraining",
    )
    parser.add_argument(
        "--output-dir",
        default="/repository/wangmeisen/ckpt/vfm-best/pretraining",
        help="Directory for the per-model PNG and PDF files.",
    )
    parser.add_argument(
        "--output-prefix",
        default="fig6_loss",
        help="Prefix for the per-model output filenames.",
    )
    parser.add_argument(
        "--smoothing-alpha",
        type=float,
        default=0.55,
        help="EMA smoothing coefficient; larger values preserve more step-to-step variation.",
    )
    plot(parser.parse_args())


if __name__ == "__main__":
    main()
