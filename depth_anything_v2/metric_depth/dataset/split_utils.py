import gzip
import os
from pathlib import Path


def _open_text(path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _resolve_sample_path(value, split_path):
    expanded = os.path.expandvars(os.path.expanduser(value))
    if "${" in expanded:
        raise EnvironmentError(
            f"Unresolved environment variable in {split_path}: {value}. "
            "Export HPERRED_DOWNSTREAM_DATA_ROOT before loading bundled splits."
        )
    path = Path(expanded)
    if not path.is_absolute():
        path = split_path.parent / path
    return str(path)


def read_two_column_splits(filelist_paths):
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
                        _resolve_sample_path(columns[0], split_path),
                        _resolve_sample_path(columns[1], split_path),
                    )
                )
    if not samples:
        raise RuntimeError(f"No samples found in depth split files: {filelist_paths}")
    return samples
