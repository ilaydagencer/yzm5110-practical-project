"""Choose the regularisation of each classifier by 5-fold cross-validation on train (D12).

For every modality (text, image, text + image) and every C in the grid, the
classifier is trained on four folds of the train split and predicts the fifth;
the macro-F1 of all out-of-fold predictions is the score. Pairs of one tweet stay
in one fold. Dev and test are not used. The best C of each modality must match
REGULARISATION in src/askphoto/models.py, otherwise the script stops.

Writes results/regularisation_cv.csv.

Usage, from the repository folder with the project venv:
    python scripts/choose_regularisation.py
"""

import pandas as pd

from askphoto.data import load_pairs
from askphoto.evaluation import macro_f1
from askphoto.models import C_GRID, REGULARISATION, feature_matrix, load_features
from askphoto.paths import RESULTS_DIR
from askphoto.policies import out_of_fold_probs


def main() -> None:
    features = load_features()
    pairs = load_pairs("humanitarian")
    train = pairs[(pairs["split"] == "train") & pairs["agree"]]
    y, groups = train["text_label"].to_numpy(), train["tweet_id"].to_numpy()
    classes = sorted(set(y))

    rows = []
    for modality in ("text", "image", "both"):
        X = feature_matrix(train, features, modality)
        for C in C_GRID:
            probs = out_of_fold_probs(X, y, groups, C=C)
            rows.append({"modality": modality, "C": C,
                         "cv_macro_f1": round(macro_f1(y, [classes[i] for i in probs.argmax(1)]), 4)})
            print(f"{modality:5s} C={C:<7} cross-validated macro-F1 {rows[-1]['cv_macro_f1']:.4f}", flush=True)

    table = pd.DataFrame(rows)
    best = table.loc[table.groupby("modality", sort=False)["cv_macro_f1"].idxmax()].set_index("modality")["C"]
    table["chosen"] = [C == best[m] for m, C in zip(table["modality"], table["C"])]
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "regularisation_cv.csv", index=False, lineterminator="\n")

    print("\nBest C:", best.to_dict())
    if best.to_dict() != REGULARISATION:
        raise SystemExit(f"REGULARISATION in models.py is {REGULARISATION}; update it to {best.to_dict()}.")
    print("REGULARISATION in models.py matches.")


if __name__ == "__main__":
    main()
