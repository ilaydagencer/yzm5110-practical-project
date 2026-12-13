"""Train the demo system and save it to models/askphoto_demo.joblib.

The models are trained on the train split, as in the experiments. The ask
threshold (about 30% of reports, docs/PROTOCOL.md) and the limits of the photo
checks (design note D10) come from the clean dev pairs. The file is small and is
kept in Git, so the demo runs without the dataset. It is derived from CrisisMMD
and follows CC BY-NC-SA 4.0.

As a check, the saved system is run again on dev; its macro-F1 must match the
robustness results (R014).

Needs data/features/clip_vit_b32.npz and clip_vit_b32_corrupted_dev.npz.

Usage, from the repository folder with the project venv:
    python scripts/export_demo_model.py
"""

import numpy as np
from sklearn.metrics import f1_score

from askphoto.data import load_pairs
from askphoto.demo import DEMO_MODEL_FILE, assess_photo, assess_text, load_demo_model, save_demo_model
from askphoto.features import MODEL_NAME, MODEL_REVISION
from askphoto.models import feature_matrix, load_features
from askphoto.paths import corrupted_features_file
from askphoto.policies import MAIN_BUDGET, learned_scores, train_system
from askphoto.robustness import check_limits


def main() -> None:
    features = load_features()
    pairs = load_pairs("humanitarian")
    train = pairs[(pairs["split"] == "train") & pairs["agree"]]
    dev = pairs[(pairs["split"] == "dev") & pairs["agree"]].sort_values("image_id").reset_index(drop=True)

    system = train_system(train, features)
    text_X, image_X = feature_matrix(dev, features, "text"), feature_matrix(dev, features, "image")
    text_probs, image_probs = system["text"].predict_proba(text_X), system["image"].predict_proba(image_X)
    corrupted = np.load(corrupted_features_file("dev"))
    assert list(corrupted["image_id"]) == list(dev["image_id"]), "run extract_corrupted_features.py again"
    clean_sharpness = corrupted["sharpness"][0]

    # The lowest policy score that is still asked when 30% of the dev reports are asked.
    scores = learned_scores(system["policy"], text_probs)
    ask_threshold = float(np.sort(scores)[::-1][round(MAIN_BUDGET * len(scores)) - 1])

    bundle = {
        "classes": system["classes"],
        "text": system["text"],
        "image": system["image"],
        "both": system["both"],
        "policy": system["policy"],
        "ask_threshold": ask_threshold,
        "limits": check_limits(text_X, image_X, text_probs, image_probs, clean_sharpness),
        "clip": {"model": MODEL_NAME, "revision": MODEL_REVISION},
    }
    save_demo_model(bundle)

    # Check: the saved system gives the same dev results as the robustness run (R014).
    saved = load_demo_model()
    text = assess_text(saved, text_X)
    photo = assess_photo(saved, text_X, text["text_probs"], image_X, clean_sharpness)
    both_probs = saved["both"].predict_proba(np.hstack([text_X, image_X]))
    y = dev["text_label"].to_numpy()
    asked = text["ask"]
    without_checks = np.where(asked[:, None], both_probs, text["text_probs"])
    with_checks = np.where(asked[:, None], photo["probs"], text["text_probs"])
    print(f"Saved {DEMO_MODEL_FILE} ({DEMO_MODEL_FILE.stat().st_size / 1024:.0f} KB)")
    print(f"Ask threshold {ask_threshold:.4f}: asks {asked.mean():.1%} of the dev reports")
    print(f"Limits: {saved['limits']}")
    for name, probs in [("without checks", without_checks), ("with checks", with_checks)]:
        print(f"Dev macro-F1 {name}: {f1_score(y, saved['classes'][probs.argmax(1)], average='macro'):.4f}")


if __name__ == "__main__":
    main()
