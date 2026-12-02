"""Write generated images atomically so interrupted runs leave complete files."""

import os

import cv2


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_image(path, pixels, params=()):
    ok, encoded = cv2.imencode(path.suffix.lower(), pixels, params)
    if not ok:
        raise OSError(f"Could not encode {path}")
    write_bytes(path, encoded)


def write_rgb(path, rgb, params=()):
    write_image(path, rgb[..., ::-1], params)
