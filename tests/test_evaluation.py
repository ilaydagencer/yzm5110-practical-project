import numpy as np
import pytest
from sklearn.metrics import f1_score

from askphoto.evaluation import OUTCOMES, bootstrap_rows, interval, macro_f1, outcomes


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


def test_every_case_has_one_outcome_that_matches_the_final_decision():
    # Every combination of: text right, text + image right, asked, used (used only if asked).
    cases = [(t, b, a, u) for t in (0, 1) for b in (0, 1) for a in (0, 1) for u in (0, 1) if a or not u]
    text_right, both_right, asked, used = (np.array(column, dtype=bool) for column in zip(*cases))

    result = outcomes(text_right, both_right, asked, used)

    final_right = np.where(used, both_right, text_right)
    assert set(result) <= set(OUTCOMES)
    assert all(r.startswith("right") == f for r, f in zip(result, final_right))


def test_errors_are_put_in_the_stage_where_they_arise():
    #            text right  text + image right  asked  used
    cases = {(False, True, False, False): "wrong: photo not asked",
             (False, True, True, False): "wrong: photo rejected by the checks",
             (True, False, True, True): "wrong: photo made it worse",
             (False, False, False, False): "wrong: beyond the photo",
             (False, False, True, True): "wrong: beyond the photo",
             (False, True, True, True): "right: photo fixed the text",
             (True, False, True, False): "right: text only"}
    text_right, both_right, asked, used = (np.array(column) for column in zip(*cases))

    assert list(outcomes(text_right, both_right, asked, used)) == list(cases.values())


def test_a_photo_that_was_not_asked_for_cannot_be_used():
    with pytest.raises(ValueError):
        outcomes([True], [True], asked=[False], used=[True])
