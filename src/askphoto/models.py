"""The text-only, image-only and text + image classifiers.

Every classifier is a logistic regression on the saved CLIP embeddings:
    text   uses the 512 text numbers
    image  uses the 512 image numbers
    both   uses the 1,024 numbers of the text and the image side by side
Late fusion needs no training: it averages the text-only and image-only probabilities.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from askphoto.paths import FEATURES_FILE


def load_features(path=FEATURES_FILE) -> dict:
    """Load the saved embeddings and an index from image_id to row number."""
    data = np.load(path)
    index = {image_id: row for row, image_id in enumerate(data["image_id"])}
    return {"index": index, "text": data["text"], "image": data["image"]}


def feature_matrix(pairs, features: dict, modality: str) -> np.ndarray:
    """Return the embeddings of the given pairs, in the same order as the pairs."""
    rows = [features["index"][image_id] for image_id in pairs["image_id"]]
    if modality == "text":
        return features["text"][rows]
    if modality == "image":
        return features["image"][rows]
    if modality == "both":
        return np.hstack([features["text"][rows], features["image"][rows]])
    raise ValueError(f"Unknown modality: {modality}")


def train_classifier(X: np.ndarray, y, C: float = 1.0):
    """Fit a logistic regression. Rare classes get more weight ("balanced")."""
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
    return model.fit(X, y)


def late_fusion(text_probs: np.ndarray, image_probs: np.ndarray) -> np.ndarray:
    """Average the class probabilities of the text-only and image-only models."""
    return (text_probs + image_probs) / 2
