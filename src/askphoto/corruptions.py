"""Damage a photo on purpose, to test what happens when a requested photo is poor.

The photo is first brought to what CLIP sees: the shorter side resized to 224
pixels and the centre cut to 224 x 224. The damage is applied to this view, so
a strength means the same for a small and a large photo.

Four kinds of damage, each at three strengths (1 = mild, 3 = severe), as listed
in docs/PROTOCOL.md. Blur, JPEG and noise use the values of severities 1, 3 and
5 of the ImageNet-C benchmark (Hendrycks and Dietterich, 2019).
"""

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

CLIP_SIZE = 224
KINDS = ("blur", "dark", "jpeg", "noise")
STRENGTHS = (1, 2, 3)

BLUR_SIGMA = {1: 1, 2: 3, 3: 6}             # width of the Gaussian blur, in pixels
DARK_FACTOR = {1: 0.5, 2: 0.3, 3: 0.1}       # share of the brightness that is kept
JPEG_QUALITY = {1: 25, 2: 15, 3: 7}          # JPEG quality, where 100 is the best
NOISE_SIGMA = {1: 0.08, 2: 0.18, 3: 0.38}    # size of the noise, as a share of the full pixel range


def clip_view(image: Image.Image) -> Image.Image:
    """Resize and cut the photo the way CLIP does: shorter side 224, centre 224 x 224."""
    image = image.convert("RGB")
    width, height = image.size
    new_long = int(CLIP_SIZE * max(width, height) / min(width, height))
    size = (CLIP_SIZE, new_long) if width <= height else (new_long, CLIP_SIZE)
    image = image.resize(size, Image.Resampling.BICUBIC)
    left, top = (size[0] - CLIP_SIZE) // 2, (size[1] - CLIP_SIZE) // 2
    return image.crop((left, top, left + CLIP_SIZE, top + CLIP_SIZE))


def corrupt(image: Image.Image, kind: str, strength: int, seed: int = 0) -> Image.Image:
    """Return a damaged copy of the photo. The seed only matters for noise."""
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(BLUR_SIGMA[strength]))
    if kind == "dark":
        return ImageEnhance.Brightness(image).enhance(DARK_FACTOR[strength])
    if kind == "jpeg":
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=JPEG_QUALITY[strength])
        return Image.open(buffer).convert("RGB")
    if kind == "noise":
        pixels = np.asarray(image, dtype=np.float32) / 255
        noisy = pixels + np.random.default_rng(seed).normal(0, NOISE_SIGMA[strength], pixels.shape)
        return Image.fromarray((np.clip(noisy, 0, 1) * 255).round().astype(np.uint8))
    raise ValueError(f"Unknown kind of damage: {kind}")
