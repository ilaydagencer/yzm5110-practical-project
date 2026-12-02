import numpy as np
import pytest
from sklearn.metrics import f1_score

from askphoto.evaluation import bootstrap_rows, interval, macro_f1


@pytest.mark.parametrize("seed", range(5))
def test_macro_f1_matches_scikit_learn(seed):
    rng = np.random.default_rng(seed)
    y_true = rng.choice(["fire", "flood", "storm", "quake"], size=200)
    y_pred = rng.choice(["fire", "flood", "storm"], size=200)   # one class is never predicted

    assert macro_f1(y_true, y_pred) == pytest.approx(f1_score(y_true, y_pred, average="macro"))


def test_bootstrap_rows_are_repeatable_and_in_range():
    rows = bootstrap_rows(50, resamples=30, seed=1)

    assert rows.shape == (30, 50) and rows.min() >= 0 and rows.max() < 50
    assert np.array_equal(rows, bootstrap_rows(50, resamples=30, seed=1))


def test_interval_keeps_the_middle_95_percent():
    low, high = interval(np.arange(1001))
    assert low == pytest.approx(25) and high == pytest.approx(975)
