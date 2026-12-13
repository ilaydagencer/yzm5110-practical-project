"""Find dev or test reports that repeat a train report (design note D16).

The same photo is often shared again by other accounts, so a dev or test photo
can be a resized or recompressed copy of a train photo. The main results are
also given without these pairs, to show that they do not depend on them.
"""

import re

import numpy as np

PHOTO_COSINE = 0.95   # CLIP cosine from which two photos count as the same photo


def normal_text(text: str) -> str:
    """Lower case, letters and digits only, one space between words."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def repeated_in_train(texts, image_X, train_texts, train_image_X, cosine: float = PHOTO_COSINE) -> np.ndarray:
    """True where the text is a train text (ignoring case and signs) or the photo is a near copy of a train photo.

    The photo embeddings must have length 1, as the saved CLIP embeddings do.
    """
    train_set = {normal_text(text) for text in train_texts}
    same_text = np.array([normal_text(text) in train_set for text in texts], dtype=bool)
    nearest = (np.asarray(image_X) @ np.asarray(train_image_X).T).max(axis=1)
    return same_text | (nearest >= cosine)
