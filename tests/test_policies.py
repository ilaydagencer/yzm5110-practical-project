import numpy as np
import pandas as pd
import pytest

from askphoto.policies import (decide, gain_recovered, out_of_fold_probs, photo_fixes, policy_features,
                               train_system, uncertainty_scores)

CLASSES = np.array(["fire", "flood"])
TEXT_PROBS = np.array([[0.9, 0.1], [0.6, 0.4], [0.8, 0.2], [0.55, 0.45]])   # text says "fire"
BOTH_PROBS = np.array([[0.1, 0.9], [0.1, 0.9], [0.1, 0.9], [0.1, 0.9]])     # text + image says "flood"


def test_budget_zero_uses_text_and_budget_one_uses_photo():
    scores = np.array([0.1, 0.2, 0.3, 0.4])

    text_only, asked_none = decide(scores, TEXT_PROBS, BOTH_PROBS, CLASSES, budget=0.0)
    with_photo, asked_all = decide(scores, TEXT_PROBS, BOTH_PROBS, CLASSES, budget=1.0)

    assert list(text_only) == ["fire"] * 4 and not asked_none.any()
    assert list(with_photo) == ["flood"] * 4 and asked_all.all()


def test_half_budget_asks_the_highest_scores():
    scores = np.array([0.1, 0.9, 0.2, 0.8])

    predictions, asked = decide(scores, TEXT_PROBS, BOTH_PROBS, CLASSES, budget=0.5)

    assert list(asked) == [False, True, False, True]
    assert list(predictions) == ["fire", "flood", "fire", "flood"]


def test_uncertainty_is_highest_when_the_text_model_is_least_sure():
    scores = uncertainty_scores(TEXT_PROBS)
    assert scores.argmax() == 3 and scores.argmin() == 0


def test_photo_fixes_only_wrong_text_decisions_made_right():
    fixes = photo_fixes(["fire", "fire", "flood"], ["flood", "fire", "fire"], ["flood", "flood", "flood"])
    assert list(fixes) == [True, False, False]


def test_out_of_fold_probs_cover_every_pair():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = np.where(X[:, 0] > 0, "flood", "fire")
    groups = np.arange(60) // 2   # two pairs per tweet

    probs = out_of_fold_probs(X, y, groups, folds=3)

    assert probs.shape == (60, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (CLASSES[probs.argmax(axis=1)] == y).mean() > 0.9


def test_gain_recovered():
    assert gain_recovered(0.75, 0.70, 0.80) == pytest.approx(0.5)


def test_train_system_returns_every_part():
    rng = np.random.default_rng(0)
    labels = np.repeat(["fire", "flood", "storm"], 40)
    image_ids = [f"img{i}" for i in range(len(labels))]
    pairs = pd.DataFrame({"image_id": image_ids, "tweet_id": np.arange(len(labels)) // 2, "text_label": labels})
    centres = {"fire": 0.0, "flood": 1.0, "storm": 2.0}
    text = rng.normal(size=(len(labels), 4)) + np.array([centres[l] for l in labels])[:, None]
    features = {"index": {image_id: row for row, image_id in enumerate(image_ids)},
                "text": text, "image": rng.normal(size=(len(labels), 4))}

    system = train_system(pairs, features)

    assert list(system["classes"]) == ["fire", "flood", "storm"]
    assert {"text", "image", "both", "policy"} <= set(system)
    assert system["fixes_train"].shape == (len(labels),)


def test_policy_features_measure_how_unsure_the_text_model_is():
    sure, unsure = policy_features(np.array([[1.0, 0.0]])), policy_features(np.array([[0.5, 0.5]]))

    assert sure.shape == (1, 4)                       # two probabilities, entropy, gap
    assert sure[0, 2] == pytest.approx(0.0, abs=1e-6) and unsure[0, 2] == pytest.approx(np.log(2))
    assert sure[0, 3] == pytest.approx(1.0) and unsure[0, 3] == pytest.approx(0.0)
