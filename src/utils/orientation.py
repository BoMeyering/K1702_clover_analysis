"""EXIF orientation handling for label masks.

Training and prediction load images with cv2.imread, which applies the JPEG EXIF orientation tag.
Labelbox mask exports are drawn on the stored (un-rotated) pixel buffer, so a mask for an image
with orientation != 1 must get the same transform before it lines up with the image the model sees.
"""

from pathlib import Path

import numpy as np
from PIL import Image

EXIF_ORIENTATION_TAG = 274
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def exif_orientation(image_path: Path) -> int:
    """EXIF orientation of an image (1 = upright, also returned when the tag is missing)."""
    with Image.open(image_path) as im:
        return int(im.getexif().get(EXIF_ORIENTATION_TAG, 1) or 1)


def orient_mask(mask: np.ndarray, orientation: int) -> np.ndarray:
    """Apply an EXIF orientation to a 2D array, matching PIL's exif_transpose and cv2.imread."""
    ops = {
        1: lambda m: m,
        2: lambda m: m[:, ::-1],  # mirror horizontal
        3: lambda m: m[::-1, ::-1],  # rotate 180
        4: lambda m: m[::-1, :],  # mirror vertical
        5: lambda m: m.T,  # transpose
        6: lambda m: np.rot90(m, -1),  # rotate 90 CW
        7: lambda m: np.rot90(m, 2).T,  # transverse
        8: lambda m: np.rot90(m, 1),  # rotate 90 CCW
    }
    if orientation not in ops:
        raise ValueError(f"Unknown EXIF orientation {orientation}")
    return np.ascontiguousarray(ops[orientation](mask))


def find_image(image_dir: Path, stem: str) -> Path:
    for suffix in IMAGE_SUFFIXES:
        p = image_dir / f"{stem}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"No image for '{stem}' in {image_dir}")


def oriented_size(image_path: Path) -> tuple[int, int]:
    """(height, width) of the image after EXIF orientation, i.e. as cv2.imread returns it."""
    with Image.open(image_path) as im:
        w, h = im.size
    return (w, h) if exif_orientation(image_path) in (5, 6, 7, 8) else (h, w)
