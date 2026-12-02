import numpy as np
import pytest

from askphoto.quality import is_usable, sharpness_limits
from askphoto.robustness import (check_limits, conflict_score, drop_photos, swap_photos, text_photo_match,
                                 wrong_photo_rows)


def test_drop_photos_removes_the_given_share_of_requested_photos_only():
    asked = np.array([True, True, True, True, False, False])

    arrived = drop_photos(asked, 0.5, np.random.default_rng(0))

    assert arrived.sum() == 2 and not arrived[~asked].any()
    assert drop_photos(asked, 1.0, np.random.default_rng(0)).sum() == 0
    assert np.array_equal(drop_photos(asked, 0.0, np.random.default_rng(0)), asked)


def test_swapped_photos_always_come_from_another_class():
    labels = np.array(["fire", "flood", "fire", "storm", "flood"])

    rows = swap_photos(labels, np.random.default_rng(0))

    assert (labels[rows] != labels).all()
    assert np.array_equal(rows, swap_photos(labels, np.random.default_rng(0)))


def test_conflict_score_is_zero_for_agreement_and_one_for_certain_conflict():
    text = np.array([[1.0, 0.0], [1.0, 0.0], [0.5, 0.5]])
    image = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    assert np.allclose(conflict_score(text, image), [0.0, 1.0, 0.5])


def test_quality_check_rejects_both_ends():
    limits = sharpness_limits(np.arange(1000), tail=0.01)

    assert limits[0] < 20 and limits[1] > 980
    assert list(is_usable([0, 500, 999], limits)) == [False, True, False]


def test_check_limits_follow_the_clean_pairs():
    rng = np.random.default_rng(0)
    text = rng.normal(size=(1000, 3))
    image = text + rng.normal(size=(1000, 3))
    probs = rng.dirichlet(np.ones(3), size=1000)

    limits = check_limits(text, image, probs, probs[::-1], np.arange(1000.0))

    assert limits["quality"][0] < 10 and limits["quality"][1] > 989
    assert np.mean(text_photo_match(text, image) < limits["match"]) == pytest.approx(0.05, abs=0.01)
    assert np.mean(conflict_score(probs, probs[::-1]) > limits["conflict"]) == pytest.approx(0.10, abs=0.01)


def test_only_the_given_share_of_requested_photos_is_wrong():
    labels = np.array(["fire", "flood", "storm", "fire", "flood", "storm", "fire", "flood"])
    asked = np.array([True, True, True, True, False, False, False, False])

    rows = wrong_photo_rows(asked, labels, 0.5, np.random.default_rng(0))
    changed = rows != np.arange(len(labels))

    assert changed.sum() == 2 and not changed[~asked].any()
    assert (labels[rows[changed]] != labels[changed]).all()
    every = wrong_photo_rows(asked, labels, 1.0, np.random.default_rng(0))
    assert (every != np.arange(len(labels)))[asked].all()
