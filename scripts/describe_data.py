"""Count the tweet-image pairs per split and how often the two labels agree.

Writes two tables to results/:
    data_summary.csv   pairs, agreeing pairs and disagreeing pairs per task and split
    class_counts.csv   the classes of the agreeing pairs per task and split

Usage, from the repository folder with the project venv:
    python scripts/describe_data.py
"""

import pandas as pd

from askphoto.data import load_pairs
from askphoto.paths import REPO_ROOT

RESULTS_DIR = REPO_ROOT / "results"


def main() -> None:
    summary_rows = []
    class_rows = []
    for task in ["humanitarian", "informative"]:
        pairs = load_pairs(task)
        for split, part in pairs.groupby("split", sort=False):
            agree = int(part["agree"].sum())
            summary_rows.append({
                "task": task, "split": split, "pairs": len(part),
                "agree": agree, "disagree": len(part) - agree,
                "agree_share": round(agree / len(part), 3),
            })
            agreed = part[part["agree"]]
            for label, count in agreed["text_label"].value_counts().sort_index().items():
                class_rows.append({"task": task, "split": split, "class": label, "pairs": count})

    summary = pd.DataFrame(summary_rows)
    classes = pd.DataFrame(class_rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    summary.to_csv(RESULTS_DIR / "data_summary.csv", index=False, lineterminator="\n")
    classes.to_csv(RESULTS_DIR / "class_counts.csv", index=False, lineterminator="\n")

    print(summary.to_string(index=False))
    print()
    print(classes.pivot(index=["task", "class"], columns="split", values="pairs").to_string())


if __name__ == "__main__":
    main()
