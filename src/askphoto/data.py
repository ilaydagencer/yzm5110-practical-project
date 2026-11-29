"""Read CrisisMMD v2.0 into one table with one row per tweet-image pair.

The text label and the image label of each pair come from the per-event
TSV files. The train/dev/test split comes from the task's JSON files.
The "label" field inside the JSON files is not used: where the text and
image labels differ, it sometimes holds one and sometimes the other.
"""

import json
import re
from pathlib import Path

import pandas as pd

from askphoto.paths import CRISISMMD_DIR

SPLITS = ("train", "dev", "test")

# The 8 humanitarian classes merged into 5, as in Ofli, Alam and Imran (2020).
HUMANITARIAN_MERGE = {
    "affected_individuals": "affected_individuals",
    "injured_or_dead_people": "affected_individuals",
    "missing_or_found_people": "affected_individuals",
    "infrastructure_and_utility_damage": "infrastructure_and_utility_damage",
    "vehicle_damage": "infrastructure_and_utility_damage",
    "not_humanitarian": "not_humanitarian",
    "other_relevant_information": "other_relevant_information",
    "rescue_volunteering_or_donation_effort": "rescue_volunteering_or_donation_effort",
}
HUMANITARIAN_CLASSES = sorted(set(HUMANITARIAN_MERGE.values()))
INFORMATIVE_CLASSES = ["informative", "not_informative"]

# Names of the text-label and image-label columns in the TSV files.
LABEL_COLUMNS = {
    "humanitarian": ("text_human", "image_human"),
    "informative": ("text_info", "image_info"),
}


def fix_encoding(text: str) -> str:
    """Repair text whose UTF-8 bytes were read as Windows-1252 ("Weâ€™re" -> "We’re")."""
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def clean_text(text: str) -> str:
    """Fix the encoding, remove links and the retweet prefix, hide user names."""
    text = fix_encoding(text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"^RT @\w+:\s*", "", text)
    text = re.sub(r"@\w+", "@user", text)
    return " ".join(text.split())


def load_pairs(task: str = "humanitarian", root: Path = CRISISMMD_DIR) -> pd.DataFrame:
    """Return all tweet-image pairs of one task with their split and both labels.

    Columns: split, event, tweet_id, image_id, image_path, text, text_label,
    image_label, agree (True when the text and image labels are the same).
    """
    text_column, image_column = LABEL_COLUMNS[task]

    tsv_files = sorted((root / "files_individual_events").glob("*.tsv"))
    labels = pd.concat(pd.read_csv(path, sep="\t", dtype=str) for path in tsv_files)
    labels = labels[["image_id", text_column, image_column]].rename(
        columns={text_column: "text_label", image_column: "image_label"})

    parts = []
    for split in SPLITS:
        rows = json.loads((root / task / f"{split}.json").read_text(encoding="utf-8"))
        part = pd.DataFrame(rows)[["event_name", "tweet_id", "image_id", "tweet_text", "image_path"]]
        part.insert(0, "split", split)
        parts.append(part)

    pairs = pd.concat(parts, ignore_index=True)
    pairs = pairs.merge(labels, on="image_id", how="left", validate="one_to_one")
    pairs = pairs.dropna(subset=["text_label", "image_label"])

    if task == "humanitarian":
        pairs["text_label"] = pairs["text_label"].map(HUMANITARIAN_MERGE)
        pairs["image_label"] = pairs["image_label"].map(HUMANITARIAN_MERGE)
        if pairs[["text_label", "image_label"]].isna().any().any():
            raise ValueError("A label is missing from HUMANITARIAN_MERGE.")

    pairs["event"] = pairs["event_name"]
    pairs["tweet_id"] = pairs["tweet_id"].astype(str)
    pairs["text"] = pairs["tweet_text"].map(clean_text)
    pairs["agree"] = pairs["text_label"] == pairs["image_label"]
    columns = ["split", "event", "tweet_id", "image_id", "image_path",
               "text", "text_label", "image_label", "agree"]
    return pairs[columns].reset_index(drop=True)
