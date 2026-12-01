"""Simple measures of whether a photo is usable.

The quality check (design note D10) uses sharpness only: a photo is not used if
it is blurrier or noisier than almost every clean photo.
"""

import numpy as np
from PIL import Image


def brightness(image: Image.Image) -> float:
    """Mean grey level, from 0 (black) to 255 (white)."""
    return float(np.asarray(image.convert("L"), dtype=np.float32).mean())


def sharpness(image: Image.Image) -> float:
    """Variance of the Laplacian of the grey image. Blurred and dark photos score low, noisy ones high."""
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    laplacian = (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
                 - 4 * grey[1:-1, 1:-1])
    return float(laplacian.var())


def sharpness_limits(clean_sharpness, tail: float = 0.005) -> tuple[float, float]:
    """Lowest and highest sharpness allowed: the given share is cut from each end of clean photos."""
    low, high = np.quantile(clean_sharpness, [tail, 1 - tail])
    return float(low), float(high)


def is_usable(sharpness_values, limits: tuple[float, float]) -> np.ndarray:
    """True where the sharpness is inside the limits (neither too blurred nor too noisy)."""
    values = np.asarray(sharpness_values)
    return (values >= limits[0]) & (values <= limits[1])
