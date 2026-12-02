import gzip
import os
from pathlib import Path

from HperRED.paths import DOWNSTREAM_DATA_ROOT


def _open_text(path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _resolve_sample_path(value, split_path, event_root=None):
    token = "${HPERRED_DOWNSTREAM_DATA_ROOT}/"
    if value.startswith(token):
        relative = Path(value[len(token):])
        path = DOWNSTREAM_DATA_ROOT / relative
        if relative.parent.parts[-2:] == ("events", "event_repr"):
            if event_root is not None and relative.parts[0] == "dsec-depth":
                path = Path(event_root).expanduser().joinpath(*relative.parts[1:])
            if not path.is_file():
                alternate = path.parent.with_name("wang_repr") / path.name
                if alternate.is_file():
                    path = alternate
        return str(path)

    expanded = os.path.expandvars(os.path.expanduser(value))
    if "${" in expanded:
        raise EnvironmentError(f"Unresolved environment variable in {split_path}: {value}")
    path = Path(expanded)
    if not path.is_absolute():
        path = split_path.parent / path
    return str(path)


def read_two_column_splits(filelist_paths, event_root=None):
    if isinstance(filelist_paths, (str, bytes, Path)):
        filelist_paths = [filelist_paths]

    samples = []
    for filelist_path in filelist_paths:
        split_path = Path(filelist_path).expanduser()
        if not split_path.is_file():
            raise FileNotFoundError(f"Depth split file not found: {split_path}")
        with _open_text(split_path) as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                columns = line.split()
                if len(columns) != 2:
                    raise ValueError(
                        f"{split_path}:{line_number}: expected two paths, got {len(columns)}"
                    )
                samples.append(
                    (
                        _resolve_sample_path(columns[0], split_path, event_root),
                        _resolve_sample_path(columns[1], split_path),
                    )
                )
    if not samples:
        raise RuntimeError(f"No samples found in depth split files: {filelist_paths}")
    return samples
