"""Photo-request policies: decide from the text alone whether to ask for the photo.

Every policy gives each report a score. With a budget of, say, 30%, the 30% of
reports with the highest scores are asked for a photo; the text + image model
decides them. The text-only model decides all other reports.
"""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from askphoto.models import train_classifier


def decide(scores, text_probs, both_probs, classes, budget: float):
    """Return the predicted classes and which reports were asked for a photo."""
    n_ask = round(budget * len(scores))
    ask = np.zeros(len(scores), dtype=bool)
    ask[np.argsort(-scores, kind="stable")[:n_ask]] = True
    probs = np.where(ask[:, None], both_probs, text_probs)
    return classes[probs.argmax(axis=1)], ask


def uncertainty_scores(text_probs: np.ndarray) -> np.ndarray:
    """Text uncertainty policy: the less sure the text-only model, the higher the score."""
    return 1 - text_probs.max(axis=1)


def photo_fixes(text_pred, both_pred, y_true) -> np.ndarray:
    """True where the text-only decision is wrong and the text + image decision is right."""
    return (np.asarray(text_pred) != np.asarray(y_true)) & (np.asarray(both_pred) == np.asarray(y_true))


def out_of_fold_probs(X, y, groups, folds: int = 5) -> np.ndarray:
    """Class probabilities for every training pair from a model that did not see it.

    Pairs of the same tweet stay in the same fold, so a tweet's text is never
    both trained on and predicted. Columns follow the sorted class names.
    """
    y = np.asarray(y)
    classes = np.unique(y)
    probs = np.zeros((len(y), len(classes)))
    splitter = StratifiedGroupKFold(n_splits=folds)
    for fit_rows, predict_rows in splitter.split(X, y, groups):
        model = train_classifier(X[fit_rows], y[fit_rows])
        assert list(model.classes_) == list(classes), "every fold must contain every class"
        probs[predict_rows] = model.predict_proba(X[predict_rows])
    return probs


def train_learned_policy(text_X, text_probs, fixes):
    """Learned policy: predict, from the text, whether the photo will fix the decision.

    Input: the text embedding and the text-only probabilities.
    Target: photo_fixes(...) computed with out-of-fold predictions on the train split.
    """
    return train_classifier(np.hstack([text_X, text_probs]), fixes)


def learned_scores(policy, text_X, text_probs) -> np.ndarray:
    """Probability, according to the learned policy, that the photo fixes the decision."""
    return policy.predict_proba(np.hstack([text_X, text_probs]))[:, 1]


def gain_recovered(f1_policy: float, f1_never: float, f1_always: float) -> float:
    """Share of the photo's benefit that a policy keeps: 0 = none, 1 = all of it."""
    return (f1_policy - f1_never) / (f1_always - f1_never)
