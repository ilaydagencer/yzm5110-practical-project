import json

import pandas as pd

from askphoto.data import HUMANITARIAN_CLASSES, HUMANITARIAN_MERGE, clean_text, load_pairs


def test_clean_text_repairs_encoding_and_removes_links():
    raw = "RT @Cal_OES: Weâ€™re here: https://t.co/abc thanks @FEMA"
    assert clean_text(raw) == "We’re here: thanks @user"


def test_clean_text_keeps_normal_text():
    assert clean_text("  Flooded   road near the bridge ") == "Flooded road near the bridge"


def test_merge_gives_five_classes():
    assert len(HUMANITARIAN_MERGE) == 8
    assert len(HUMANITARIAN_CLASSES) == 5


def make_fake_dataset(root):
    """Write a tiny dataset with the same file layout as CrisisMMD."""
    (root / "files_individual_events").mkdir(parents=True)
    pd.DataFrame({
        "image_id": ["1_0", "2_0", "3_0"],
        "text_human": ["vehicle_damage", "not_humanitarian", "injured_or_dead_people"],
        "image_human": ["infrastructure_and_utility_damage", "other_relevant_information",
                        "affected_individuals"],
    }).to_csv(root / "files_individual_events" / "event.tsv", sep="\t", index=False)

    (root / "humanitarian").mkdir()
    for split, image_id in [("train", "1_0"), ("dev", "2_0"), ("test", "3_0")]:
        row = {"event_name": "event", "tweet_id": int(image_id[0]), "image_id": image_id,
               "tweet_text": "help", "image_path": f"data_image/{image_id}.jpg", "label": "x"}
        (root / "humanitarian" / f"{split}.json").write_text(json.dumps([row]), encoding="utf-8")


def test_load_pairs_merges_labels_and_marks_agreement(tmp_path):
    make_fake_dataset(tmp_path)

    pairs = load_pairs("humanitarian", root=tmp_path)

    assert list(pairs["split"]) == ["train", "dev", "test"]
    assert list(pairs["text_label"]) == ["infrastructure_and_utility_damage", "not_humanitarian",
                                         "affected_individuals"]
    assert list(pairs["agree"]) == [True, False, True]
