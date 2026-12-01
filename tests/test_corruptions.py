import numpy as np
import pytest
from PIL import Image

from askphoto.corruptions import KINDS, STRENGTHS, clip_view, corrupt
from askphoto.quality import brightness, sharpness


def random_photo(width=224, height=224, seed=0) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


@pytest.mark.parametrize("width, height", [(640, 480), (300, 900), (224, 224)])
def test_clip_view_is_224_by_224(width, height):
    view = clip_view(random_photo(width, height))
    assert view.size == (224, 224) and view.mode == "RGB"


def test_clip_view_keeps_a_224_photo_unchanged():
    photo = random_photo()
    assert np.array_equal(np.asarray(clip_view(photo)), np.asarray(photo))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("strength", STRENGTHS)
def test_every_corruption_changes_the_photo_but_not_its_size(kind, strength):
    photo = random_photo()
    damaged = corrupt(photo, kind, strength)
    assert damaged.size == photo.size and damaged.mode == "RGB"
    assert not np.array_equal(np.asarray(damaged), np.asarray(photo))


def test_stronger_damage_is_darker_or_blurrier():
    photo = random_photo()
    darks = [brightness(corrupt(photo, "dark", s)) for s in STRENGTHS]
    blurs = [sharpness(corrupt(photo, "blur", s)) for s in STRENGTHS]
    assert brightness(photo) > darks[0] > darks[1] > darks[2]
    assert sharpness(photo) > blurs[0] > blurs[1] > blurs[2]


def test_noise_depends_only_on_the_seed():
    photo = random_photo()
    first, again, other = (np.asarray(corrupt(photo, "noise", 2, seed=s)) for s in (1, 1, 2))
    assert np.array_equal(first, again) and not np.array_equal(first, other)


def test_unknown_damage_is_an_error():
    with pytest.raises(ValueError):
        corrupt(random_photo(), "rain", 1)


def test_quality_measures_on_plain_photos():
    black, white = Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32), "white")
    assert brightness(black) == 0 and brightness(white) == 255
    assert sharpness(white) == 0 and sharpness(random_photo()) > 0
