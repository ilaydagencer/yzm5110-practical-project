"""Compare designs of the learned policy by nested cross-validation on train (D13).

Every design scores each report from the text alone; the reports with the
highest scores are asked for a photo. The learned designs predict whether the
photo will turn a wrong text-only decision into a right one.

On train, the base models give out-of-fold predictions for every pair, and each
policy is trained on four folds of those and scores the fifth, so no pair is
scored by a model that saw it. The choice is made on train; dev is shown as a
check only. The test split is not used.

Writes results/policy_designs.csv (macro-F1 at 10% to 50% and the area under the
curve from 0% to 100%).

Usage, from the repository folder with the project venv:
    python scripts/compare_policy_designs.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from askphoto.data import load_pairs
from askphoto.evaluation import macro_f1
from askphoto.models import REGULARISATION, feature_matrix, load_features, train_classifier, train_modality
from askphoto.paths import RESULTS_DIR
from askphoto.policies import (ask_mask, combine, out_of_fold_probs, photo_fixes, policy_features,
                               uncertainty_scores)

BUDGETS = np.round(np.arange(0, 1.0001, 0.05), 2)
SHOWN = (0.1, 0.2, 0.3, 0.4, 0.5)
RANDOM_SEEDS = 20


def predicted_class(text_probs):
    return np.eye(text_probs.shape[1])[text_probs.argmax(1)]


def logistic(Z, target):
    return train_classifier(Z, target)


def boosting(Z, target):
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          l2_regularization=1.0, random_state=0).fit(Z, target)


# name: (inputs from the text embedding X and the text-only probabilities p, how the policy is fit)
DESIGNS = {
    "learned: embedding + probabilities (D8)": (lambda X, p: np.hstack([X, p]), logistic),
    "learned: uncertainty features (D13, chosen)": (lambda X, p: policy_features(p), logistic),
    "learned: uncertainty features + predicted class": (
        lambda X, p: np.hstack([policy_features(p), predicted_class(p)]), logistic),
    "learned: uncertainty features, gradient boosting": (lambda X, p: policy_features(p), boosting),
}


def main() -> None:
    features = load_features()
    pairs = load_pairs("humanitarian")
    agreeing = pairs[pairs["agree"]]
    train, dev = agreeing[agreeing["split"] == "train"], agreeing[agreeing["split"] == "dev"]
    y, y_dev, groups = train["text_label"].to_numpy(), dev["text_label"].to_numpy(), train["tweet_id"].to_numpy()
    text_X, both_X = feature_matrix(train, features, "text"), feature_matrix(train, features, "both")
    text_dev, both_dev = feature_matrix(dev, features, "text"), feature_matrix(dev, features, "both")

    oof_text = out_of_fold_probs(text_X, y, groups, C=REGULARISATION["text"])
    oof_both = out_of_fold_probs(both_X, y, groups, C=REGULARISATION["both"])
    classes = np.array(sorted(set(y)))
    fixes = photo_fixes(classes[oof_text.argmax(1)], classes[oof_both.argmax(1)], y)
    text_model, both_model = train_modality(text_X, y, "text"), train_modality(both_X, y, "both")
    dev_text_probs, dev_both_probs = text_model.predict_proba(text_dev), both_model.predict_proba(both_dev)

    rows = []

    def add(split, design, curves):
        curve = np.mean(curves, axis=0)
        row = {"split": split, "design": design}
        row.update({f"at_{round(b * 100)}": round(float(curve[list(BUDGETS).index(b)]), 4) for b in SHOWN})
        row["auc"] = round(float(np.trapz(curve, BUDGETS)), 4)
        rows.append(row)

    for split, truth, text_probs, both_probs, X in [
        ("train, nested CV", y, oof_text, oof_both, text_X),
        ("dev (check)", y_dev, dev_text_probs, dev_both_probs, text_dev),
    ]:
        def curve(scores):
            return [macro_f1(truth, combine(ask_mask(scores, b), text_probs, both_probs, classes)) for b in BUDGETS]

        add(split, "random", [curve(np.random.default_rng(seed).random(len(truth))) for seed in range(RANDOM_SEEDS)])
        add(split, "text uncertainty", [curve(uncertainty_scores(text_probs))])
        for name, (inputs, fit) in DESIGNS.items():
            if split == "train, nested CV":
                Z, scores = inputs(text_X, oof_text), np.zeros(len(y))
                for fit_rows, score_rows in StratifiedGroupKFold(n_splits=5).split(Z, y, groups):
                    scores[score_rows] = fit(Z[fit_rows], fixes[fit_rows]).predict_proba(Z[score_rows])[:, 1]
            else:
                policy = fit(inputs(text_X, oof_text), fixes)
                scores = policy.predict_proba(inputs(X, text_probs))[:, 1]
            add(split, name, [curve(scores)])
            print(f"{split:16s} {name:50s} AUC {rows[-1]['auc']:.4f}", flush=True)

    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "policy_designs.csv", index=False, lineterminator="\n")
    print()
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
