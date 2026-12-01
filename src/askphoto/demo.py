"""The demo system: read a report, decide whether to ask for a photo, then check the photo.

scripts/export_demo_model.py trains the system and saves it to models/askphoto_demo.joblib,
and app/app.py puts a web page around it. The functions here take CLIP embeddings,
so they can be tested without CLIP.
"""

import joblib
import numpy as np

from askphoto.paths import REPO_ROOT
from askphoto.policies import learned_scores
from askphoto.robustness import check_photos

DEMO_MODEL_FILE = REPO_ROOT / "models" / "askphoto_demo.joblib"


def save_demo_model(bundle: dict, path=DEMO_MODEL_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_demo_model(path=DEMO_MODEL_FILE) -> dict:
    """Load the saved demo system. Only load files made by scripts/export_demo_model.py."""
    return joblib.load(path)


def assess_text(bundle: dict, text_X) -> dict:
    """Decide from the text alone: class probabilities, the policy score and whether to ask."""
    text_probs = bundle["text"].predict_proba(text_X)
    score = learned_scores(bundle["policy"], text_X, text_probs)
    return {"text_probs": text_probs, "score": score, "ask": score >= bundle["ask_threshold"]}


def assess_photo(bundle: dict, text_X, text_probs, image_X, sharpness_values) -> dict:
    """Check the photo and decide. The text + image model decides only if the photo passes."""
    image_probs = bundle["image"].predict_proba(image_X)
    checks = check_photos(bundle["limits"], text_X, image_X, sharpness_values, text_probs, image_probs)
    both_probs = bundle["both"].predict_proba(np.hstack([text_X, image_X]))
    return {**checks, "probs": np.where(checks["use"][:, None], both_probs, text_probs)}
