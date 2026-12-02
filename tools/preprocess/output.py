from contextlib import contextmanager
from pathlib import Path
import tempfile


@contextmanager
def staged_output(output):
    """Publish a complete dataset only after all source conversions succeed."""
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use an empty output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as stage:
        result = Path(stage) / "pairs"
        result.mkdir()
        yield result
        result.replace(output)
