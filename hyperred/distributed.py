import os
import sys

import torch
from torch.distributed.run import main as torchrun


def launch_workers(script, world_size):
    """A direct invocation starts torchrun; externally launched workers train in place."""
    if "RANK" in os.environ:
        return
    if torch.cuda.device_count() < world_size:
        raise SystemExit(
            f"This preset uses {world_size} GPU(s). To choose a different world size, "
            "launch the script with torchrun --standalone --nproc-per-node=N."
        )
    torchrun(["--standalone", f"--nproc-per-node={world_size}", script, *sys.argv[1:]])
    sys.exit(0)
