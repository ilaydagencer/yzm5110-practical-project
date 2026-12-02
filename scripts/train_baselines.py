"""Train the text-only, image-only and text + image classifiers and score them on dev.

Only pairs whose text and image labels agree are used (design note D6).
The models are trained on the train split and scored on the dev split. Each
classifier uses the regularisation chosen on train (design note D12); the
informative task uses the same values. The test split is not used here (D5).

Writes results/baselines_dev.csv.

Usage, from the repository folder with the project venv:
    python scripts/train_baselines.py
"""

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from askphoto.data import load_pairs
from askphoto.models import feature_matrix, late_fusion, load_features, train_modality
from askphoto.paths import RESULTS_DIR


def score(task, model_name, y_true, y_pred, n_train) -> dict:
    return {
        "task": task,
        "model": model_name,
        "train_pairs": n_train,
        "dev_pairs": len(y_true),
        "dev_macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "dev_accuracy": round(accuracy_score(y_true, y_pred), 4),
    }


def main() -> None:
    features = load_features()
    rows = []
    for task in ["humanitarian", "informative"]:
        pairs = load_pairs(task)
        pairs = pairs[pairs["agree"]]
        train = pairs[pairs["split"] == "train"]
        dev = pairs[pairs["split"] == "dev"]
        y_train, y_dev = train["text_label"], dev["text_label"]

        probs = {}
        for modality in ["text", "image", "both"]:
            model = train_modality(feature_matrix(train, features, modality), y_train, modality)
            probs[modality] = model.predict_proba(feature_matrix(dev, features, modality))
            classes = model.classes_
            y_pred = classes[probs[modality].argmax(axis=1)]
            rows.append(score(task, f"{modality}-only" if modality != "both" else "text+image (concat)",
                              y_dev, y_pred, len(train)))

        fused = late_fusion(probs["text"], probs["image"])
        rows.append(score(task, "text+image (late fusion)", y_dev, classes[fused.argmax(axis=1)], len(train)))

    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "baselines_dev.csv", index=False, lineterminator="\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
