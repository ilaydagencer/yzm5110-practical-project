"""Check the five success criteria of docs/PROTOCOL.md, with 95% bootstrap intervals.

The models and policies are the same as in evaluate_policies.py. The pairs are
resampled 1,000 times with replacement, and every policy is scored on the same
resamples, so the differences between policies are paired. Random is averaged
over 20 seeds. Criterion 4 is read from robustness_<split>.csv, so run
evaluate_robustness.py with the same split first.

Extra results: the unimodal baselines on the same resamples (image only, and
late fusion of the text-only and image-only models); the learned policy with its
threshold fixed on dev, as in the demo (the share of reports it asks for is
whatever that threshold gives); the F1 of every class; and the main results
without the pairs whose text or photo repeats a train pair (design note D16).

Writes results/main_<split>.csv (macro-F1 at 10% to 50% with intervals),
results/criteria_<split>.csv (each criterion, its value, interval and result),
results/per_class_<split>.csv (F1 of every class) and
results/without_repeats_<split>.csv (the main results without repeated pairs).

Usage, from the repository folder with the project venv:
    python scripts/evaluate_criteria.py                 dev, a dry run of the test run
    python scripts/evaluate_criteria.py --split test    the single test run
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from askphoto.data import load_pairs
from askphoto.evaluation import bootstrap_rows, interval, macro_f1
from askphoto.models import feature_matrix, late_fusion, load_features
from askphoto.overlap import repeated_in_train
from askphoto.paths import RESULTS_DIR
from askphoto.policies import MAIN_BUDGET, combine, decide, learned_scores, train_system, uncertainty_scores
from askphoto.robustness import conflict_score

RESAMPLES = 1000
RANDOM_SEEDS = 20
BUDGETS = (0.1, 0.2, 0.3, 0.4, 0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    robustness_file = RESULTS_DIR / f"robustness_{args.split}.csv"
    if not robustness_file.exists():
        raise SystemExit(f"Run scripts/evaluate_robustness.py --split {args.split} first.")

    features = load_features()
    pairs = load_pairs("humanitarian")
    agreeing = pairs[pairs["agree"]]
    train, evaluated = agreeing[agreeing["split"] == "train"], agreeing[agreeing["split"] == args.split]
    conflicts = pairs[(pairs["split"] == args.split) & ~pairs["agree"]]
    system = train_system(train, features)
    classes = system["classes"]

    # Predictions of every policy, in the same order and with the same seeds as evaluate_policies.py.
    y = evaluated["text_label"].to_numpy()
    text_X = feature_matrix(evaluated, features, "text")
    text_probs = system["text"].predict_proba(text_X)
    both_probs = system["both"].predict_proba(feature_matrix(evaluated, features, "both"))
    image_X = feature_matrix(evaluated, features, "image")
    image_probs = system["image"].predict_proba(image_X)
    scores = {"text uncertainty": uncertainty_scores(text_probs),
              "learned": learned_scores(system["policy"], text_probs)}
    predictions = {("never", 0.0): classes[text_probs.argmax(1)], ("always", 1.0): classes[both_probs.argmax(1)],
                   ("image only", 1.0): classes[image_probs.argmax(1)],
                   ("always, late fusion", 1.0): classes[late_fusion(text_probs, image_probs).argmax(1)]}
    for budget in BUDGETS:
        for name, policy_scores in scores.items():
            predictions[(name, budget)] = decide(policy_scores, text_probs, both_probs, classes, budget)[0]
        for seed in range(RANDOM_SEEDS):
            random_scores = np.random.default_rng(seed).random(len(evaluated))
            predictions[("random", budget, seed)] = decide(random_scores, text_probs, both_probs, classes, budget)[0]

    # The learned policy as in the demo: the threshold is the lowest dev score that is still asked
    # when 30% of the dev reports are asked (D11). On another split it may ask a different share.
    dev = agreeing[agreeing["split"] == "dev"]
    dev_scores = learned_scores(system["policy"], system["text"].predict_proba(feature_matrix(dev, features, "text")))
    threshold = np.sort(dev_scores)[::-1][round(MAIN_BUDGET * len(dev_scores)) - 1]
    fixed_ask = scores["learned"] >= threshold
    predictions[("learned, dev threshold", round(float(fixed_ask.mean()), 3))] = combine(
        fixed_ask, text_probs, both_probs, classes)

    def scores_on(rows) -> dict:
        """Macro-F1 of every policy on the given rows; random is averaged over its seeds."""
        f1 = {key: macro_f1(y[rows], pred[rows]) for key, pred in predictions.items() if key[0] != "random"}
        for budget in BUDGETS:
            f1[("random", budget)] = np.mean([macro_f1(y[rows], predictions[("random", budget, seed)][rows])
                                             for seed in range(RANDOM_SEEDS)])
        return f1

    point = scores_on(np.arange(len(evaluated)))
    samples = [scores_on(rows) for rows in bootstrap_rows(len(evaluated), RESAMPLES)]

    def summary(statistic) -> tuple[float, float, float]:
        """The statistic on all pairs, and its 95% bootstrap interval."""
        return (statistic(point), *interval([statistic(sample) for sample in samples]))

    main_rows = [{"policy": key[0], "budget": key[1], **dict(zip(["macro_f1", "ci_low", "ci_high"],
                                                                summary(lambda f, k=key: f[k])))}
                 for key in point]
    main_table = pd.DataFrame(main_rows).sort_values(["budget", "policy"]).round(4)
    main_table.to_csv(RESULTS_DIR / f"main_{args.split}.csv", index=False, lineterminator="\n")

    shown = {"never": ("never", 0.0), "image only": ("image only", 1.0),
             "text uncertainty 30%": ("text uncertainty", MAIN_BUDGET),
             "learned 30%": ("learned", MAIN_BUDGET), "always": ("always", 1.0)}
    per_class = pd.DataFrame({"class": classes, "pairs": [int((y == c).sum()) for c in classes],
                              **{name: f1_score(y, predictions[key], labels=classes, average=None)
                                 for name, key in shown.items()}}).round(4)
    per_class.to_csv(RESULTS_DIR / f"per_class_{args.split}.csv", index=False, lineterminator="\n")

    def gain(f) -> float:
        return (f[("learned", MAIN_BUDGET)] - f[("never", 0.0)]) / (f[("always", 1.0)] - f[("never", 0.0)])

    c1 = summary(lambda f: f[("learned", MAIN_BUDGET)] - f[("random", MAIN_BUDGET)])
    c2 = summary(gain)
    c3 = summary(lambda f: f[("learned", MAIN_BUDGET)] - f[("text uncertainty", MAIN_BUDGET)])

    robustness = pd.read_csv(robustness_file)
    never = robustness.query("policy == 'never'")["macro_f1"].item()
    worst_missing = robustness.query("test == 'missing'")["macro_f1"].min()

    # Criterion 5: agreeing pairs (0) against natural conflicts (1), each set resampled on its own.
    def flag_scores(subset):
        return conflict_score(system["text"].predict_proba(feature_matrix(subset, features, "text")),
                              system["image"].predict_proba(feature_matrix(subset, features, "image")))
    agree_scores, conflict_scores = flag_scores(evaluated), flag_scores(conflicts)

    def auroc(negatives, positives) -> float:
        return roc_auc_score(np.r_[np.zeros(len(negatives)), np.ones(len(positives))], np.r_[negatives, positives])

    auroc_samples = [auroc(agree_scores[a], conflict_scores[c]) for a, c in
                     zip(bootstrap_rows(len(agree_scores), RESAMPLES, seed=1),
                         bootstrap_rows(len(conflict_scores), RESAMPLES, seed=2))]
    c5 = (auroc(agree_scores, conflict_scores), *interval(auroc_samples))

    def result(met: bool) -> str:
        return "met" if met else "not met"

    criteria = pd.DataFrame([
        {"criterion": 1, "measure": "learned minus random, macro-F1 at 30%", "value": c1[0],
         "ci_low": c1[1], "ci_high": c1[2], "target": "interval above 0", "result": result(c1[1] > 0)},
        {"criterion": 2, "measure": "gain recovered by learned at 30%", "value": c2[0],
         "ci_low": c2[1], "ci_high": c2[2], "target": ">= 0.5", "result": result(c2[0] >= 0.5)},
        {"criterion": 3, "measure": "learned minus text uncertainty, macro-F1 at 30%", "value": c3[0],
         "ci_low": c3[1], "ci_high": c3[2], "target": "reported either way", "result": "reported"},
        {"criterion": 4, "measure": "lowest macro-F1 with missing photos minus Never",
         "value": worst_missing - never, "ci_low": None, "ci_high": None, "target": ">= -0.01",
         "result": result(worst_missing - never >= -0.01)},
        {"criterion": 5, "measure": "conflict flag AUROC, natural conflicts", "value": c5[0],
         "ci_low": c5[1], "ci_high": c5[2], "target": ">= 0.70", "result": result(c5[0] >= 0.70)},
    ]).round(4)
    criteria.to_csv(RESULTS_DIR / f"criteria_{args.split}.csv", index=False, lineterminator="\n")

    # The main results without the pairs whose text or photo repeats a train pair (D16).
    repeated = repeated_in_train(evaluated["text"], image_X, train["text"], feature_matrix(train, features, "image"))
    kept = np.flatnonzero(~repeated)
    kept_point = scores_on(kept)
    kept_samples = [scores_on(kept[rows]) for rows in bootstrap_rows(len(kept), RESAMPLES, seed=3)]

    def kept_row(measure, statistic) -> dict:
        """The statistic on all pairs and without repeats, with the interval of the latter."""
        return {"measure": measure, "all_pairs": statistic(point), "without_repeats": statistic(kept_point),
                **dict(zip(["ci_low", "ci_high"], interval([statistic(sample) for sample in kept_samples])))}

    shown_f1 = {**{name: key for name, key in shown.items() if name in ("never", "image only")},
                "random 30%": ("random", MAIN_BUDGET),
                **{name: key for name, key in shown.items() if name not in ("never", "image only")}}
    without = pd.DataFrame(
        [kept_row(f"macro-F1, {name}", lambda f, k=key: f[k]) for name, key in shown_f1.items()]
        + [kept_row("learned minus random, macro-F1 at 30%", lambda f: f[("learned", MAIN_BUDGET)]
                    - f[("random", MAIN_BUDGET)]),
           kept_row("gain recovered by learned at 30%", gain),
           kept_row("learned minus text uncertainty, macro-F1 at 30%",
                    lambda f: f[("learned", MAIN_BUDGET)] - f[("text uncertainty", MAIN_BUDGET)])]).round(4)
    pair_counts = pd.DataFrame([{"measure": "pairs", "all_pairs": len(evaluated), "without_repeats": len(kept)}])
    without = pd.concat([pair_counts.astype(object), without.astype(object)], ignore_index=True)
    without.to_csv(RESULTS_DIR / f"without_repeats_{args.split}.csv", index=False, lineterminator="\n")

    print(f"Split: {args.split}, {len(evaluated)} agreeing pairs, {len(conflicts)} natural conflicts, "
          f"{RESAMPLES} bootstrap resamples")
    print(f"With the dev threshold {threshold:.4f}, the learned policy asks {fixed_ask.mean():.1%} of the reports.\n")
    print(main_table.to_string(index=False))
    print()
    print(per_class.to_string(index=False))
    print()
    print(criteria.to_string(index=False))
    print(f"\n{repeated.sum()} pairs ({repeated.mean():.1%}) repeat the text or photo of a train pair; "
          "the main results without them:")
    print(without.to_string(index=False))


if __name__ == "__main__":
    main()
