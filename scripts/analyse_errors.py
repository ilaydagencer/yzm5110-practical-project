"""Save every pair's predictions and break the errors down by stage (docs/PROTOCOL.md).

The system is trained as in evaluate_policies.py, and the checks and the ask
threshold of the demo come from the clean dev pairs (D10, D11).

results/predictions_<split>.csv has one row for every pair of the split: the
class probabilities of the three models, the two policy scores, whether the
photo is asked for, the three checks, the final decision and its outcome, and
whether the text or photo repeats a train pair (design note D16). The
natural conflict pairs are included for the conflict flag; decisions are only
made for the agreeing pairs, as in the main results.

results/error_stages_<split>.csv counts the outcomes of each policy at 30%
(askphoto.evaluation.OUTCOMES). A wrong decision is put in the stage where it
arises:
    beyond the photo       the text-only and the text + image model are both wrong
    photo not asked        the policy did not ask, and the photo would have fixed it
    photo rejected         the checks rejected a photo that would have fixed it
    photo made it worse    the photo turned a right text decision into a wrong one

Needs the damaged-photo embeddings of dev and of the split (for the sharpness of
the clean photos).

Usage, from the repository folder with the project venv:
    python scripts/analyse_errors.py                 dev
    python scripts/analyse_errors.py --split test    part of the single test run
"""

import argparse

import numpy as np
import pandas as pd

from askphoto.data import load_pairs
from askphoto.evaluation import OUTCOMES, macro_f1, outcomes
from askphoto.models import feature_matrix, load_features
from askphoto.overlap import repeated_in_train
from askphoto.paths import RESULTS_DIR, corrupted_features_file
from askphoto.policies import MAIN_BUDGET, ask_mask, learned_scores, train_system, uncertainty_scores
from askphoto.robustness import check_limits, check_photos, conflict_score, text_photo_match

RANDOM_SEEDS = 20


def clean_sharpness(split: str, subset) -> np.ndarray:
    """Sharpness of the clean photos of the given pairs (scripts/extract_corrupted_features.py)."""
    corrupted = np.load(corrupted_features_file(split))
    row = {image_id: i for i, image_id in enumerate(corrupted["image_id"])}
    return corrupted["sharpness"][0][[row[image_id] for image_id in subset["image_id"]]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()

    features = load_features()
    pairs = load_pairs("humanitarian")
    agreeing = pairs[pairs["agree"]]
    train = agreeing[agreeing["split"] == "train"]
    # The same pairs, in the same order, as evaluate_policies.py and evaluate_criteria.py.
    evaluated = agreeing[agreeing["split"] == args.split]
    conflicts = pairs[(pairs["split"] == args.split) & ~pairs["agree"]]
    dev = agreeing[agreeing["split"] == "dev"]
    system = train_system(train, features)
    classes = system["classes"]

    def outputs(subset) -> dict:
        text_X, image_X = feature_matrix(subset, features, "text"), feature_matrix(subset, features, "image")
        return {"text_X": text_X, "image_X": image_X,
                "text": system["text"].predict_proba(text_X), "image": system["image"].predict_proba(image_X),
                "both": system["both"].predict_proba(feature_matrix(subset, features, "both"))}

    # The limits of the checks and the ask threshold of the demo, from the clean dev pairs.
    d = outputs(dev)
    limits = check_limits(d["text_X"], d["image_X"], d["text"], d["image"], clean_sharpness("dev", dev))
    dev_scores = learned_scores(system["policy"], d["text"])
    threshold = np.sort(dev_scores)[::-1][round(MAIN_BUDGET * len(dev_scores)) - 1]

    # Agreeing pairs: the decisions of every policy at 30%.
    e = outputs(evaluated)
    y = evaluated["text_label"].to_numpy()
    text_pred, both_pred = classes[e["text"].argmax(1)], classes[e["both"].argmax(1)]
    text_right, both_right = text_pred == y, both_pred == y
    checks = check_photos(limits, e["text_X"], e["image_X"], clean_sharpness(args.split, evaluated),
                          e["text"], e["image"])
    scores = {"uncertainty": uncertainty_scores(e["text"]), "learned": learned_scores(system["policy"], e["text"])}
    asked = ask_mask(scores["learned"], MAIN_BUDGET)
    used_with_checks = asked & checks["use"]

    n = len(y)
    variants = {"never": (np.zeros(n, bool),) * 2,
                "text uncertainty 30%": (ask_mask(scores["uncertainty"], MAIN_BUDGET),) * 2,
                "learned 30%": (asked, asked),
                "learned 30% with checks": (asked, used_with_checks),
                "always": (np.ones(n, bool),) * 2}

    def count(ask, use) -> pd.Series:
        return pd.Series(outcomes(text_right, both_right, ask, use)).value_counts().reindex(OUTCOMES, fill_value=0)

    counts = {name: count(ask, use) for name, (ask, use) in variants.items()}
    random_asks = [ask_mask(np.random.default_rng(seed).random(n), MAIN_BUDGET) for seed in range(RANDOM_SEEDS)]
    counts = {"never": counts.pop("never"),
              "random 30% (mean of 20 seeds)": sum(count(a, a) for a in random_asks) / RANDOM_SEEDS,
              **counts}
    table = pd.DataFrame(counts)
    table.loc["all wrong"] = table.loc[[o for o in OUTCOMES if o.startswith("wrong")]].sum()
    whole = [name for name in table.columns if not name.startswith("random")]
    table[whole] = table[whole].astype(int)
    table = table.round(1).rename_axis("outcome").reset_index()
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"error_stages_{args.split}.csv", index=False, lineterminator="\n")

    # Every pair's predictions, agreeing pairs first, then the natural conflicts.
    train_image_X = feature_matrix(train, features, "image")

    def rows(subset, out, kind) -> pd.DataFrame:
        policy_score = learned_scores(system["policy"], out["text"])
        conflict = conflict_score(out["text"], out["image"])
        match = text_photo_match(out["text_X"], out["image_X"])
        frame = pd.DataFrame({
            "set": kind, "image_id": subset["image_id"].to_numpy(), "event": subset["event"].to_numpy(),
            "text_label": subset["text_label"].to_numpy(),
            "image_label": subset["image_label"].to_numpy(),
            **{f"{model}_pred": classes[out[model].argmax(1)] for model in ("text", "image", "both")},
            **{f"p_{model}_{c}": out[model][:, i].round(5) for model in ("text", "image", "both")
               for i, c in enumerate(classes)},
            "uncertainty_score": uncertainty_scores(out["text"]).round(5),
            "policy_score": policy_score.round(5),
            "asked_dev_threshold": (policy_score >= threshold).astype(int),
            "match": match.round(5), "match_ok": (match >= limits["match"]).astype(int),
            "conflict": conflict.round(5), "flagged": (conflict > limits["conflict"]).astype(int),
            "repeated_in_train": repeated_in_train(subset["text"], out["image_X"], train["text"],
                                                   train_image_X).astype(int)})
        return frame

    agreeing_rows = rows(evaluated, e, "agreeing").assign(
        asked_30=asked.astype(int),
        sharpness=clean_sharpness(args.split, evaluated).round(1),
        quality_ok=checks["quality_ok"].astype(int),
        used_with_checks=used_with_checks.astype(int),
        final_30=np.where(asked, both_pred, text_pred),
        final_30_with_checks=np.where(used_with_checks, both_pred, text_pred),
        outcome_30=outcomes(text_right, both_right, asked, asked),
        outcome_30_with_checks=outcomes(text_right, both_right, asked, used_with_checks))
    predictions = pd.concat([agreeing_rows, rows(conflicts, outputs(conflicts), "conflict")], ignore_index=True)
    predictions = predictions.sort_values(["set", "image_id"])
    for column in ["asked_30", "quality_ok", "used_with_checks"]:
        predictions[column] = predictions[column].astype("Int64")
    predictions.to_csv(RESULTS_DIR / f"predictions_{args.split}.csv", index=False, lineterminator="\n")

    # Check: the saved decisions give the same macro-F1 as evaluate_policies.py and evaluate_robustness.py.
    saved = predictions[predictions["set"] == "agreeing"]
    print(f"Split: {args.split}, {n} agreeing pairs, {len(conflicts)} natural conflicts")
    print(f"Macro-F1 of the saved decisions: learned 30% {macro_f1(saved['text_label'], saved['final_30']):.4f}, "
          f"with checks {macro_f1(saved['text_label'], saved['final_30_with_checks']):.4f}")
    print(f"With the dev threshold {threshold:.4f}, the learned policy asks "
          f"{saved['asked_dev_threshold'].mean():.1%} of the agreeing pairs.\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
