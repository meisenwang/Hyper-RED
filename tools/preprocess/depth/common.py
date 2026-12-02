import gzip
from pathlib import Path

from HperRED.paths import REPO_ROOT


def split_pairs(dataset, splits):
    prefix = Path("${HPERRED_DOWNSTREAM_DATA_ROOT}") / f"{dataset}-depth"
    for split in splits:
        path = REPO_ROOT / "splits" / f"{dataset}_depth_{split}.txt.gz"
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                event, label = line.split()
                yield Path(event).relative_to(prefix), Path(label).relative_to(prefix)
