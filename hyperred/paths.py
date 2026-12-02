import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _env_path(name, default):
    value = os.environ.get(name)
    return Path(value).expanduser() if value else Path(default)


DATA_ROOT = _env_path("HPERRED_DATA_ROOT", REPO_ROOT / "data")
PRETRAIN_DATA_ROOT = _env_path("HPERRED_PRETRAIN_DATA_ROOT", DATA_ROOT / "pretrain-processed")
DOWNSTREAM_DATA_ROOT = _env_path("HPERRED_DOWNSTREAM_DATA_ROOT", DATA_ROOT / "downstream")
CHECKPOINT_ROOT = _env_path("HPERRED_CHECKPOINT_ROOT", REPO_ROOT / "checkpoints")
VFM_ROOT = _env_path("HPERRED_VFM_ROOT", CHECKPOINT_ROOT / "vfm")
VFM_BEST_ROOT = _env_path("HPERRED_VFM_BEST_ROOT", CHECKPOINT_ROOT / "vfm-best")
OUTPUT_ROOT = _env_path("HPERRED_OUTPUT_ROOT", REPO_ROOT / "outputs")
PRETRAINED_ROOT = _env_path("HPERRED_PRETRAINED_ROOT", REPO_ROOT / "pretrained")


PRETRAIN_RUN_NAMES = {
    "vits16": "vits16_hypergraph_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus3456",
    "vitb16": "vitb16_hg_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus4auto",
    "vitl16": "vitl16_hg_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus4auto",
}


def default_checkpoint(released, trained):
    if not released.is_file() and trained.is_file():
        return trained
    return released


def _event_weight(arch, epoch):
    filename = f"{arch}_Event_Encoder_EP{epoch:02d}.pth"
    relative = Path("pretraining") / PRETRAIN_RUN_NAMES[arch] / "checkpoints" / filename
    return default_checkpoint(VFM_BEST_ROOT / relative, OUTPUT_ROOT / relative)


DEFAULT_EVENT_WEIGHTS = {
    arch: _event_weight(arch, epoch)
    for arch, epoch in (("vits16", 10), ("vitb16", 12), ("vitl16", 13))
}

_PATH_TOKENS = {
    "${REPO_ROOT}": REPO_ROOT,
    "${DATA_ROOT}": DATA_ROOT,
    "${PRETRAIN_DATA_ROOT}": PRETRAIN_DATA_ROOT,
    "${DOWNSTREAM_DATA_ROOT}": DOWNSTREAM_DATA_ROOT,
    "${CHECKPOINT_ROOT}": CHECKPOINT_ROOT,
    "${VFM_ROOT}": VFM_ROOT,
    "${VFM_BEST_ROOT}": VFM_BEST_ROOT,
    "${OUTPUT_ROOT}": OUTPUT_ROOT,
    "${PRETRAINED_ROOT}": PRETRAINED_ROOT,
}


def resolve_path(value):
    if value is None or value == "":
        return value
    text = os.path.expandvars(os.path.expanduser(str(value)))
    for token, path in _PATH_TOKENS.items():
        text = text.replace(token, str(path))
    return Path(text)
