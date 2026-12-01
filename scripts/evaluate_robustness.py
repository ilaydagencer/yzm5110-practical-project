"""Test the system when a requested photo is missing, damaged or wrong (docs/PROTOCOL.md).

The learned policy asks for the photo of 30% of the dev reports, and Always asks
for every photo. Each test changes what arrives after the request:
    missing   25%, 50% or 100% of the requested photos never arrive
    damaged   every requested photo is blurred, dark, compressed or noisy (R005)
    swapped   every requested photo comes from a report of another class
A photo that arrives can be checked before it is used (design note D10):
    checks           not used if it fails the quality check or the match check
    discard flagged  not used if the conflict flag marks it (shown for comparison)
The conflict flag is also scored on the natural conflict pairs, whose text and
image labels disagree.

Writes results/robustness_dev.csv and results/conflict_flag_dev.csv.
Needs data/features/clip_vit_b32_corrupted_dev.npz (scripts/extract_corrupted_features.py).

Usage, from the repository folder with the project venv:
    python scripts/evaluate_robustness.py
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from askphoto.data import load_pairs
from askphoto.models import feature_matrix, load_features, train_classifier
from askphoto.paths import FEATURES_FILE, RESULTS_DIR
from askphoto.policies import ask_mask, combine, learned_scores, train_system
from askphoto.quality import is_usable, sharpness_limits
from askphoto.robustness import conflict_score, drop_photos, swap_photos, text_photo_match

BUDGET = 0.3
SEEDS = 20
MISSING_SHARES = (0.25, 0.5, 1.0)
QUALITY_TAIL = 0.005       # quality check: reject the 0.5% blurriest and 0.5% noisiest clean photos
MATCH_TAIL = 0.05          # match check: reject the 5% of clean pairs whose photo matches the text least
FLAG_FALSE_ALARMS = 0.10   # conflict flag: marks 10% of the clean agreeing pairs
CORRUPTED_FILE = FEATURES_FILE.parent / "clip_vit_b32_corrupted_dev.npz"


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro")


def main() -> None:
    features = load_features()
    pairs = load_pairs("humanitarian")
    train = pairs[(pairs["split"] == "train") & pairs["agree"]]
    dev = pairs[(pairs["split"] == "dev") & pairs["agree"]].sort_values("image_id").reset_index(drop=True)
    conflicts = pairs[(pairs["split"] == "dev") & ~pairs["agree"]]

    system = train_system(train, features)
    classes, y = system["classes"], dev["text_label"].to_numpy()
    text_X, image_X = feature_matrix(dev, features, "text"), feature_matrix(dev, features, "image")
    text_probs, image_probs = system["text"].predict_proba(text_X), system["image"].predict_proba(image_X)

    corrupted = np.load(CORRUPTED_FILE)
    assert list(corrupted["image_id"]) == list(dev["image_id"]), "run extract_corrupted_features.py again"
    clean_sharpness = corrupted["sharpness"][0]

    # The limits of the checks come from the clean dev pairs.
    quality_limits = sharpness_limits(clean_sharpness, QUALITY_TAIL)
    match_limit = np.quantile(text_photo_match(text_X, image_X), MATCH_TAIL)
    flag_limit = np.quantile(conflict_score(text_probs, image_probs), 1 - FLAG_FALSE_ALARMS)

    def photo(images, sharpness):
        """Text + image probabilities, and which photos pass the checks or are flagged."""
        passes = is_usable(sharpness, quality_limits) & (text_photo_match(text_X, images) >= match_limit)
        flagged = conflict_score(text_probs, system["image"].predict_proba(images)) > flag_limit
        return system["both"].predict_proba(np.hstack([text_X, images])), passes, flagged

    asked = {
        "learned 30%": ask_mask(learned_scores(system["policy"], text_X, text_probs), BUDGET),
        "always": np.ones(len(dev), dtype=bool),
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
    add("clean", "clean", "never", "none", [(np.zeros(len(dev), dtype=bool), clean[0])])
    swaps = [swap_photos(y, np.random.default_rng(seed)) for seed in range(SEEDS)]
    swapped = [photo(image_X[rows_], clean_sharpness[rows_]) for rows_ in swaps]
    for policy, ask in asked.items():
        add_guards("clean", "clean", ask, policy, [clean])

        # Missing: the text-only model decides when the requested photo does not arrive.
        for share in MISSING_SHARES:
            add("missing", f"{share:.0%} missing", policy, "none",
                [(drop_photos(ask, share, np.random.default_rng(seed)), clean[0]) for seed in range(SEEDS)])

        for v, version in enumerate(corrupted["versions"][1:], start=1):
            add_guards("damaged", version, ask, policy,
                       [photo(corrupted["image"][v], corrupted["sharpness"][v])])

        # Swapped: the photo comes from a report of another class; the text label stays the truth.
        add_guards("swapped", "swapped", ask, policy, swapped)

    table = pd.DataFrame(rows).round({"macro_f1": 4, "photo_used": 3})
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "robustness_dev.csv", index=False, lineterminator="\n")

    # Conflict flag: agreeing dev pairs (0) against natural conflicts or swapped photos (1).
    conflict_text = feature_matrix(conflicts, features, "text")
    conflict_image = feature_matrix(conflicts, features, "image")
    one_swap = swaps[0]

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
    flags.to_csv(RESULTS_DIR / "conflict_flag_dev.csv", index=False, lineterminator="\n")

    never = table.query("policy == 'never'")["macro_f1"].item()
    print(f"Never ask: macro-F1 {never:.4f}\n")
    print(table[table["policy"] != "never"].pivot_table(
        index=["test", "condition"], columns=["policy", "guard"], values="macro_f1", sort=False).to_string())
    missing = table.query("test == 'missing'")["macro_f1"]
    print(f"\nCriterion 4 (missing photos never more than 0.01 below Never): lowest {missing.min():.4f}, "
          f"{'met' if missing.min() >= never - 0.01 else 'not met'} on dev")
    natural_flagged = np.mean(candidates["model disagreement (used)"][1] > flag_limit)
    print(f"Limits: sharpness {quality_limits[0]:.1f} to {quality_limits[1]:.1f}, match {match_limit:.3f}, "
          f"conflict {flag_limit:.3f} (marks {natural_flagged:.0%} of the natural conflicts)\n")
    print(flags.to_string(index=False))


if __name__ == "__main__":
    main()
