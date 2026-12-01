"""Turn texts and images into CLIP embeddings: 512 numbers per text or image.

CLIP is frozen. It is only used to compute the embeddings and is never trained.
Each embedding is scaled to length 1, as is usual for CLIP, so that texts and
images can be compared directly.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"  # model commit used in this project


def load_clip(device: str):
    """Download (once) and load the frozen CLIP model and its pre-processor."""
    model = CLIPModel.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    return model.to(device).eval(), processor


def to_unit_length(features: torch.Tensor) -> np.ndarray:
    """Scale every row to length 1 and return it as a float32 NumPy array."""
    return torch.nn.functional.normalize(features, dim=-1).cpu().numpy().astype(np.float32)


@torch.no_grad()
def embed_texts(texts: list[str], model, processor, device: str, batch_size: int = 256) -> np.ndarray:
    """Return one embedding per text. Texts longer than CLIP's 77 tokens are cut."""
    batches = []
    for start in range(0, len(texts), batch_size):
        inputs = processor(text=texts[start:start + batch_size], padding=True, truncation=True,
                           max_length=77, return_tensors="pt").to(device)
        batches.append(to_unit_length(model.get_text_features(**inputs)))
    return np.concatenate(batches)


@torch.no_grad()
def embed_image_batch(images: list[Image.Image], model, processor, device: str) -> np.ndarray:
    """Return one embedding per image in a list of already opened images."""
    inputs = processor(images=images, return_tensors="pt").to(device)
    return to_unit_length(model.get_image_features(**inputs))


def embed_images(paths: list[Path], model, processor, device: str, batch_size: int = 64) -> np.ndarray:
    """Return one embedding per image file."""
    batches = []
    for start in range(0, len(paths), batch_size):
        images = [Image.open(path).convert("RGB") for path in paths[start:start + batch_size]]
        batches.append(embed_image_batch(images, model, processor, device))
    return np.concatenate(batches)
