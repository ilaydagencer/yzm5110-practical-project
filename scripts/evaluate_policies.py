"""Compare the photo-request policies on the dev split (docs/PROTOCOL.md).

The text-only and text + image models are trained on the train split. The
learned policy is trained on out-of-fold predictions on the train split. Every
policy is then scored on dev at budgets from 0% to 100% of reports asked.
The test split is not used here.

Writes results/policies_dev.csv.

Usage, from the repository folder with the project venv:
    python scripts/evaluate_policies.py
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from askphoto.data import load_pairs
from askphoto.models import feature_matrix, load_features, train_classifier
from askphoto.paths import RESULTS_DIR
from askphoto.policies import (decide, gain_recovered, learned_scores, out_of_fold_probs,
                               photo_fixes, train_learned_policy, uncertainty_scores)

BUDGETS = np.round(np.arange(0, 1.0001, 0.05), 2)
RANDOM_SEEDS = 20


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro")


def main() -> None:
    features = load_features()
    pairs = load_pairs("humanitarian")
    pairs = pairs[pairs["agree"]]
    train, dev = pairs[pairs["split"] == "train"], pairs[pairs["split"] == "dev"]
    y_train, y_dev = train["text_label"].to_numpy(), dev["text_label"].to_numpy()
    text_train, both_train = feature_matrix(train, features, "text"), feature_matrix(train, features, "both")
    text_dev, both_dev = feature_matrix(dev, features, "text"), feature_matrix(dev, features, "both")

    # The two decision models, trained on all of train.
    text_model = train_classifier(text_train, y_train)
    both_model = train_classifier(both_train, y_train)
    classes = text_model.classes_
    text_probs, both_probs = text_model.predict_proba(text_dev), both_model.predict_proba(both_dev)

    # The learned policy, trained on out-of-fold predictions so that its target is realistic.
    groups = train["tweet_id"].to_numpy()
    oof_text = out_of_fold_probs(text_train, y_train, groups)
    oof_both = out_of_fold_probs(both_train, y_train, groups)
    fixes_train = photo_fixes(classes[oof_text.argmax(1)], classes[oof_both.argmax(1)], y_train)
    policy = train_learned_policy(text_train, oof_text, fixes_train)

    fixes_dev = photo_fixes(classes[text_probs.argmax(1)], classes[both_probs.argmax(1)], y_dev)
    scores = {
        "text uncertainty": uncertainty_scores(text_probs),
        "learned": learned_scores(policy, text_dev, text_probs),
        "oracle (hindsight)": fixes_dev.astype(float),   # reference only: knows the answer
    }

    rows = []
    for budget in BUDGETS:
        for name, policy_scores in scores.items():
            predicted, _ = decide(policy_scores, text_probs, both_probs, classes, budget)
            rows.append({"policy": name, "budget": budget, "macro_f1": macro_f1(y_dev, predicted)})
        random_f1 = [macro_f1(y_dev, decide(np.random.default_rng(seed).random(len(dev)),
                                            text_probs, both_probs, classes, budget)[0])
                     for seed in range(RANDOM_SEEDS)]
        rows.append({"policy": "random", "budget": budget, "macro_f1": float(np.mean(random_f1))})

    table = pd.DataFrame(rows)
    table["macro_f1"] = table["macro_f1"].round(4)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "policies_dev.csv", index=False, lineterminator="\n")

    never = table.query("policy == 'random' and budget == 0")["macro_f1"].item()
    always = table.query("policy == 'random' and budget == 1")["macro_f1"].item()
    print(f"Photo fixes the decision for {fixes_train.mean():.1%} of train pairs "
          f"and {fixes_dev.mean():.1%} of dev pairs.")
    print(f"Never ask: macro-F1 {never:.4f}   Always ask: macro-F1 {always:.4f}\n")
    wide = table[table["budget"].isin([0.1, 0.2, 0.3, 0.4, 0.5])].pivot(
        index="policy", columns="budget", values="macro_f1")
    at_30 = table[table["budget"] == 0.3].set_index("policy")["macro_f1"]
    wide["gain recovered at 30%"] = [round(gain_recovered(at_30[p], never, always), 3) for p in wide.index]
    wide["area under curve"] = [round(float(np.trapz(table.query("policy == @p")["macro_f1"], BUDGETS)), 4)
                                for p in wide.index]
    print(wide.to_string())


if __name__ == "__main__":
    main()
