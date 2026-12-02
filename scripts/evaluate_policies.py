"""Compare the photo-request policies (docs/PROTOCOL.md).

The text-only and text + image models are trained on the train split. The
learned policy is trained on out-of-fold predictions on the train split. Every
policy is then scored at budgets from 0% to 100% of reports asked, on the dev
split, or on the test split in the single test run.

Writes results/policies_<split>.csv.

Usage, from the repository folder with the project venv:
    python scripts/evaluate_policies.py                 dev
    python scripts/evaluate_policies.py --split test    the single test run
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from askphoto.data import load_pairs
from askphoto.models import feature_matrix, load_features
from askphoto.paths import RESULTS_DIR
from askphoto.policies import (decide, gain_recovered, learned_scores, photo_fixes, train_system,
                               uncertainty_scores)

BUDGETS = np.round(np.arange(0, 1.0001, 0.05), 2)
RANDOM_SEEDS = 20


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()

    features = load_features()
    pairs = load_pairs("humanitarian")
    pairs = pairs[pairs["agree"]]
    train, evaluated = pairs[pairs["split"] == "train"], pairs[pairs["split"] == args.split]
    y = evaluated["text_label"].to_numpy()
    text_X, both_X = feature_matrix(evaluated, features, "text"), feature_matrix(evaluated, features, "both")

    system = train_system(train, features)
    classes, fixes_train = system["classes"], system["fixes_train"]
    text_probs, both_probs = system["text"].predict_proba(text_X), system["both"].predict_proba(both_X)

    fixes = photo_fixes(classes[text_probs.argmax(1)], classes[both_probs.argmax(1)], y)
    scores = {
        "text uncertainty": uncertainty_scores(text_probs),
        "learned": learned_scores(system["policy"], text_X, text_probs),
        "oracle (hindsight)": fixes.astype(float),   # reference only: knows the answer
    }

    rows = []
    for budget in BUDGETS:
        for name, policy_scores in scores.items():
            predicted, _ = decide(policy_scores, text_probs, both_probs, classes, budget)
            rows.append({"policy": name, "budget": budget, "macro_f1": macro_f1(y, predicted)})
        random_f1 = [macro_f1(y, decide(np.random.default_rng(seed).random(len(evaluated)),
                                        text_probs, both_probs, classes, budget)[0])
                     for seed in range(RANDOM_SEEDS)]
        rows.append({"policy": "random", "budget": budget, "macro_f1": float(np.mean(random_f1))})

    table = pd.DataFrame(rows)
    table["macro_f1"] = table["macro_f1"].round(4)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"policies_{args.split}.csv", index=False, lineterminator="\n")

    never = table.query("policy == 'random' and budget == 0")["macro_f1"].item()
    always = table.query("policy == 'random' and budget == 1")["macro_f1"].item()
    print(f"Photo fixes the decision for {fixes_train.mean():.1%} of train pairs "
          f"and {fixes.mean():.1%} of {args.split} pairs.")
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
