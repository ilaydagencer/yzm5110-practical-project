"""Tests for the embedding loops. A small fake model replaces CLIP, so nothing is downloaded."""

import numpy as np
import torch
from PIL import Image
from transformers import BatchEncoding

from askphoto.features import embed_images, embed_texts


class FakeProcessor:
    """Turns every text or image into the vector [1, 2, 2], whose length is 3."""

    def __call__(self, text=None, images=None, **kwargs):
        count = len(text) if text is not None else len(images)
        return BatchEncoding({"x": torch.tensor([[1.0, 2.0, 2.0]] * count)})


class FakeModel:
    def get_text_features(self, x):
        return x

    def get_image_features(self, x):
        return x


def test_embed_texts_returns_one_unit_vector_per_text():
    texts = ["a", "b", "c", "d", "e"]

    out = embed_texts(texts, FakeModel(), FakeProcessor(), "cpu", batch_size=2)

    assert out.shape == (5, 3)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    assert np.allclose(out[0], [1 / 3, 2 / 3, 2 / 3])


def test_embed_images_reads_every_file(tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (8, 8)).save(path)
        paths.append(path)

    out = embed_images(paths, FakeModel(), FakeProcessor(), "cpu", batch_size=2)

    assert out.shape == (3, 3)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
