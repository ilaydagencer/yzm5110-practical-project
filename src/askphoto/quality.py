"""Simple measures of whether a photo is usable: is it too dark, is it too blurred?"""

import numpy as np
from PIL import Image


def brightness(image: Image.Image) -> float:
    """Mean grey level, from 0 (black) to 255 (white)."""
    return float(np.asarray(image.convert("L"), dtype=np.float32).mean())


def sharpness(image: Image.Image) -> float:
    """Variance of the Laplacian of the grey image. Blurred and dark photos score low."""
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    laplacian = (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
                 - 4 * grey[1:-1, 1:-1])
    return float(laplacian.var())
