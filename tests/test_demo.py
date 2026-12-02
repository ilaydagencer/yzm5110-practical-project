"""Tests for the demo logic, with small made-up models instead of the real ones."""

import numpy as np

from askphoto.demo import assess_photo, assess_text, load_demo_model, save_demo_model
from askphoto.models import train_classifier
from askphoto.policies import learned_scores, policy_features


def small_bundle(**limits) -> dict:
    rng = np.random.default_rng(0)
    y = np.repeat(["fire", "flood"], 20)
    X = rng.normal(size=(40, 4)) + (y == "flood")[:, None]
    text = train_classifier(X, y)
    return {
        "classes": text.classes_,
        "text": text,
        "image": train_classifier(X, y),
        "both": train_classifier(np.hstack([X, X]), y),
        "policy": train_classifier(policy_features(text.predict_proba(X)), np.arange(40) % 2 == 0),
        "ask_threshold": 0.5,
        "limits": {"quality": (10.0, 100.0), "match": -1.0, "conflict": 2.0, **limits},
    }


def report() -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0, 0.0]])


def test_ask_only_when_the_score_reaches_the_threshold():
    bundle = small_bundle()
    score = learned_scores(bundle["policy"], bundle["text"].predict_proba(report()))[0]

    bundle["ask_threshold"] = score
    assert assess_text(bundle, report())["ask"][0]
    bundle["ask_threshold"] = score + 0.01
    assert not assess_text(bundle, report())["ask"][0]


def test_a_photo_that_passes_the_checks_is_used():
    bundle = small_bundle()
    text_probs = bundle["text"].predict_proba(report())

    result = assess_photo(bundle, report(), text_probs, report(), [50.0])

    both = bundle["both"].predict_proba(np.hstack([report(), report()]))
    assert result["use"][0] and np.allclose(result["probs"], both)


def test_a_blurred_or_unrelated_photo_is_not_used():
    text_probs = small_bundle()["text"].predict_proba(report())

    blurred = assess_photo(small_bundle(), report(), text_probs, report(), [1.0])
    unrelated = assess_photo(small_bundle(match=0.5), report(), text_probs, -report(), [50.0])

    for result in (blurred, unrelated):
        assert not result["use"][0] and np.allclose(result["probs"], text_probs)
    assert not blurred["quality_ok"][0] and not unrelated["match_ok"][0]


def test_the_conflict_flag_warns_but_does_not_block_the_photo():
    bundle = small_bundle(conflict=-1.0)
    text_probs = bundle["text"].predict_proba(report())

    result = assess_photo(bundle, report(), text_probs, report(), [50.0])

    assert result["flagged"][0] and result["use"][0]


def test_the_demo_model_can_be_saved_and_loaded(tmp_path):
    path = tmp_path / "models" / "demo.joblib"
    save_demo_model(small_bundle(), path)
    assert load_demo_model(path)["ask_threshold"] == 0.5
