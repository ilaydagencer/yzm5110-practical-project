"""Test the system when a requested photo is missing, damaged or wrong (docs/PROTOCOL.md).

The learned policy asks for the photo of 30% of the reports, and Always asks
for every photo. The reports come from the dev split, or from the test split in
the single test run. Each test changes what arrives after the request:
    missing   25%, 50% or 100% of the requested photos never arrive
    damaged   every requested photo is blurred, dark, compressed or noisy (R005)
    wrong     25%, 50% or 100% of the requested photos come from a report of another class
A photo that arrives can be checked before it is used (design note D10):
    checks           not used if it fails the quality check or the match check
    discard flagged  not used if the conflict flag marks it (shown for comparison)
The conflict flag is also scored on the natural conflict pairs, whose text and
image labels disagree.

The limits of the checks always come from the clean dev pairs (docs/PROTOCOL.md).

Writes results/robustness_<split>.csv and results/conflict_flag_<split>.csv.
Needs the damaged-photo embeddings of dev and of the split (scripts/extract_corrupted_features.py).

Usage, from the repository folder with the project venv:
    python scripts/evaluate_robustness.py                 dev
    python scripts/evaluate_robustness.py --split test    the single test run
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from askphoto.data import load_pairs
from askphoto.models import feature_matrix, load_features, train_classifier
from askphoto.paths import RESULTS_DIR, corrupted_features_file
from askphoto.policies import MAIN_BUDGET, ask_mask, combine, learned_scores, train_system
from askphoto.robustness import (check_limits, check_photos, conflict_score, drop_photos, swap_photos,
                                 wrong_photo_rows,
                                 text_photo_match)

SEEDS = 20
MISSING_SHARES = (0.25, 0.5, 1.0)
WRONG_SHARES = (0.25, 0.5, 1.0)


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro")


def agreeing_pairs(pairs, split):
    return pairs[(pairs["split"] == split) & pairs["agree"]].sort_values("image_id").reset_index(drop=True)


def load_corrupted(split, pairs):
    corrupted = np.load(corrupted_features_file(split))
    assert list(corrupted["image_id"]) == list(pairs["image_id"]), "run extract_corrupted_features.py again"
    return corrupted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()

    features = load_features()
    pairs = load_pairs("humanitarian")
    train = pairs[(pairs["split"] == "train") & pairs["agree"]]
    dev, evaluated = agreeing_pairs(pairs, "dev"), agreeing_pairs(pairs, args.split)
    conflicts = pairs[(pairs["split"] == args.split) & ~pairs["agree"]]
    system = train_system(train, features)

    # The limits of the checks always come from the clean dev pairs.
    dev_text, dev_image = feature_matrix(dev, features, "text"), feature_matrix(dev, features, "image")
    limits = check_limits(dev_text, dev_image, system["text"].predict_proba(dev_text),
                          system["image"].predict_proba(dev_image), load_corrupted("dev", dev)["sharpness"][0])

    classes, y = system["classes"], evaluated["text_label"].to_numpy()
    text_X, image_X = feature_matrix(evaluated, features, "text"), feature_matrix(evaluated, features, "image")
    text_probs = system["text"].predict_proba(text_X)
    corrupted = load_corrupted(args.split, evaluated)
    clean_sharpness = corrupted["sharpness"][0]

    def photo(images, sharpness):
        """Text + image probabilities, and which photos pass the checks or are flagged."""
        checks = check_photos(limits, text_X, images, sharpness, text_probs, system["image"].predict_proba(images))
        return system["both"].predict_proba(np.hstack([text_X, images])), checks["use"], checks["flagged"]

    asked = {
        "learned 30%": ask_mask(learned_scores(system["policy"], text_probs), MAIN_BUDGET),
        "always": np.ones(len(evaluated), dtype=bool),
    }
    rows = []

    def add(test, condition, policy, guard, runs):
        """runs: (photo used, text + image probabilities), once or once per seed."""
        rows.append({"test": test, "condition": condition, "policy": policy, "guard": guard,
                     "macro_f1": np.mean([macro_f1(y, combine(use, text_probs, probs, classes))
                                          for use, probs in runs]),
                     "photo_used": np.mean([use.mean() for use, _ in runs])})

    def add_guards(test, condition, ask, policy, photos):
        """photos: one (probabilities, passes, flagged) per seed."""
        add(test, condition, policy, "none", [(ask, probs) for probs, _, _ in photos])
        add(test, condition, policy, "checks", [(ask & passes, probs) for probs, passes, _ in photos])
        add(test, condition, policy, "discard flagged", [(ask & ~flagged, probs) for probs, _, flagged in photos])

    clean = photo(image_X, clean_sharpness)
    add("clean", "clean", "never", "none", [(np.zeros(len(evaluated), dtype=bool), clean[0])])
    for policy, ask in asked.items():
        add_guards("clean", "clean", ask, policy, [clean])

        # Missing: the text-only model decides when the requested photo does not arrive.
        for share in MISSING_SHARES:
            add("missing", f"{share:.0%} missing", policy, "none",
                [(drop_photos(ask, share, np.random.default_rng(seed)), clean[0]) for seed in range(SEEDS)])

        for v, version in enumerate(corrupted["versions"][1:], start=1):
            add_guards("damaged", version, ask, policy,
                       [photo(corrupted["image"][v], corrupted["sharpness"][v])])

        # Wrong: a share of the requested photos comes from a report of another class (D14);
        # the text label stays the truth.
        for share in WRONG_SHARES:
            rows_per_seed = [wrong_photo_rows(ask, y, share, np.random.default_rng(seed)) for seed in range(SEEDS)]
            add_guards("wrong photo", f"{share:.0%} wrong", ask, policy,
                       [photo(image_X[rows], clean_sharpness[rows]) for rows in rows_per_seed])

    table = pd.DataFrame(rows).round({"macro_f1": 4, "photo_used": 3})
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"robustness_{args.split}.csv", index=False, lineterminator="\n")

    # Conflict flag: agreeing pairs (0) against natural conflicts or swapped photos (1).
    conflict_text = feature_matrix(conflicts, features, "text")
    conflict_image = feature_matrix(conflicts, features, "image")
    one_swap = swap_photos(y, np.random.default_rng(0))

    def pair_features(text, image):
        return np.hstack([text, image, text * image])

    # Two alternatives, for comparison only: CLIP cosine, and a detector trained on the train conflicts.
    train_conflicts = pairs[(pairs["split"] == "train") & ~pairs["agree"]]
    detector = train_classifier(
        np.vstack([pair_features(feature_matrix(train, features, "text"), feature_matrix(train, features, "image")),
                   pair_features(feature_matrix(train_conflicts, features, "text"),
                                 feature_matrix(train_conflicts, features, "image"))]),
        np.r_[np.zeros(len(train)), np.ones(len(train_conflicts))])
    inputs = [(text_X, image_X), (conflict_text, conflict_image), (text_X, image_X[one_swap])]
    candidates = {
        "model disagreement (used)": [conflict_score(system["text"].predict_proba(t), system["image"].predict_proba(i))
                                      for t, i in inputs],
        "1 - CLIP cosine": [1 - text_photo_match(t, i) for t, i in inputs],
        "trained detector": [detector.predict_proba(pair_features(t, i))[:, 1] for t, i in inputs],
    }

    def auroc(negatives, positives):
        return roc_auc_score(np.r_[np.zeros(len(negatives)), np.ones(len(positives))], np.r_[negatives, positives])

    flags = pd.DataFrame([{"flag": name, "auroc_natural": auroc(agree, natural), "auroc_swapped": auroc(agree, swap)}
                          for name, (agree, natural, swap) in candidates.items()]).round(3)
    flags.to_csv(RESULTS_DIR / f"conflict_flag_{args.split}.csv", index=False, lineterminator="\n")

    never = table.query("policy == 'never'")["macro_f1"].item()
    print(f"Never ask: macro-F1 {never:.4f}\n")
    print(table[table["policy"] != "never"].pivot_table(
        index=["test", "condition"], columns=["policy", "guard"], values="macro_f1", sort=False).to_string())
    missing = table.query("test == 'missing'")["macro_f1"]
    print(f"\nCriterion 4 (missing photos never more than 0.01 below Never): lowest {missing.min():.4f}, "
          f"{'met' if missing.min() >= never - 0.01 else 'not met'} on {args.split}")
    natural_flagged = np.mean(candidates["model disagreement (used)"][1] > limits["conflict"])
    print(f"Limits: sharpness {limits['quality'][0]:.1f} to {limits['quality'][1]:.1f}, "
          f"match {limits['match']:.3f}, conflict {limits['conflict']:.3f} (marks {natural_flagged:.0%} of the natural conflicts)\n")
    print(flags.to_string(index=False))


if __name__ == "__main__":
    main()
