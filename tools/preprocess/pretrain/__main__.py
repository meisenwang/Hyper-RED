"""Build the paired RGB and event images for one pretraining source."""

import argparse
from dataclasses import replace
from importlib import import_module
from pathlib import Path
import sys

import numpy as np

from HperRED.paths import PRETRAIN_DATA_ROOT
from ..event_representation import RepresentationConfig
from ..output import staged_output
from ..video_sources import SOURCES as VIDEO_SOURCES
from .common import DRIVING_CONFIG, TRACKING_CONFIG, PairWriter, read_selection


# Frozen frame lists preserve the published quality-ranked subsets.
SOURCES = {
    "DSEC": ("dsec", "convert", RepresentationConfig(), False),
    "DAVIS17_existing_events": ("frame_files", "davis", RepresentationConfig(346, 260), False),
    "DDD17": ("frame_files", "ddd17", replace(DRIVING_CONFIG, luma_dtype=np.float64), False),
    "HighREV": ("frame_files", "highrev", replace(TRACKING_CONFIG, sensor_w=1632, sensor_h=1224, luma_dtype=np.float64), False),
    "COESOT": ("aedat_frames", "convert", replace(TRACKING_CONFIG, luma_dtype=np.float64), True),
    "VisEvent": ("aedat_frames", "convert", replace(TRACKING_CONFIG, luma_dtype=np.float64), True),
    "MVSEC": ("mvsec", "convert", TRACKING_CONFIG, True),
    "FEVD": ("fevd", "convert", replace(TRACKING_CONFIG, sensor_w=1024, sensor_h=768, luma_dtype=np.float64), True),
    "SEE-600K": ("see600k", "convert", replace(DRIVING_CONFIG, luma_dtype=np.float64), True),
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in VIDEO_SOURCES:
        from ..synthetic import main as convert_video
        return convert_video(argv)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(set(SOURCES) | set(VIDEO_SOURCES)))
    parser.add_argument("--source", required=True, type=Path, help="Original dataset directory")
    parser.add_argument("--output", type=Path, help="Default: data/pretrain-processed/<dataset>")
    args = parser.parse_args(argv)
    source = args.source.resolve()
    if not source.is_dir():
        parser.error(f"Source directory does not exist: {source}")
    output = args.output or PRETRAIN_DATA_ROOT / args.dataset
    module, entry, config, ranked = SOURCES[args.dataset]
    convert = getattr(import_module("." + module, __package__), entry)
    options = {}
    if ranked:
        options["selected"] = read_selection(args.dataset)
    if module == "aedat_frames":
        options["dataset"] = args.dataset
    with staged_output(output) as result:
        writer = PairWriter(result)
        convert(source, writer, config, **options)
        if not writer.names:
            raise ValueError(f"No matching image/event pairs under {source}")
        if ranked and writer.names != options["selected"]:
            missing = sorted(options["selected"] - writer.names)
            raise ValueError(f"Missing {len(missing)} selected frames, including {missing[0]}")
    print(f"{args.dataset}: wrote {len(writer.names)} pairs to {output}")


if __name__ == "__main__":
    main()
