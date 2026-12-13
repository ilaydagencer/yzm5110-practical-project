"""Macro-F1, bootstrap intervals and the stage of every error, for the final evaluation
(docs/PROTOCOL.md)."""

import numpy as np


def macro_f1(y_true, y_pred) -> float:
    """Macro-F1 over the classes that appear in y_true or y_pred.

    Gives the same value as scikit-learn's f1_score(average="macro"), but is fast
    enough to be called many thousand times for the bootstrap.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels, codes = np.unique(np.concatenate([y_true, y_pred]), return_inverse=True)
    true, pred = codes[:len(y_true)], codes[len(y_true):]
    k = len(labels)
    hits = np.bincount(true[true == pred], minlength=k)
    f1 = 2 * hits / (np.bincount(true, minlength=k) + np.bincount(pred, minlength=k))
    return float(f1.mean())


def bootstrap_rows(n: int, resamples: int = 1000, seed: int = 0) -> np.ndarray:
    """Row numbers of the bootstrap samples: each row draws n pairs with replacement."""
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def interval(values, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap values, for example the middle 95%."""
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


# Where a decision comes from. The four wrong outcomes are the stages where an error can arise.
OUTCOMES = (
    "right: text only",
    "right: photo confirmed the text",
    "right: photo fixed the text",
    "wrong: beyond the photo",              # the text-only and the text + image model are both wrong
    "wrong: photo not asked",               # asking would have fixed the decision
    "wrong: photo rejected by the checks",  # the rejected photo would have fixed the decision
    "wrong: photo made it worse",           # the photo turned a right text decision into a wrong one
)


def outcomes(text_right, both_right, asked, used) -> np.ndarray:
    """The outcome of every pair (one of OUTCOMES).

    text_right and both_right say whether the text-only and the text + image model
    are right; asked says whether the photo was asked for, and used whether it was
    used (asked and passed the checks).
    """
    text_right, both_right = np.asarray(text_right, dtype=bool), np.asarray(both_right, dtype=bool)
    asked, used = np.asarray(asked, dtype=bool), np.asarray(used, dtype=bool)
    if (used & ~asked).any():
        raise ValueError("A photo can only be used if it was asked for.")
    result = np.empty(len(text_right), dtype=object)
    result[~used & text_right] = OUTCOMES[0]
    result[used & text_right & both_right] = OUTCOMES[1]
    result[used & ~text_right & both_right] = OUTCOMES[2]
    result[~text_right & ~both_right] = OUTCOMES[3]
    result[~asked & ~text_right & both_right] = OUTCOMES[4]
    result[asked & ~used & ~text_right & both_right] = OUTCOMES[5]
    result[used & text_right & ~both_right] = OUTCOMES[6]
    return result
