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
