"""Macro-F1 and bootstrap intervals for the final evaluation (docs/PROTOCOL.md)."""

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
