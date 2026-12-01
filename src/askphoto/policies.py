"""Photo-request policies: decide from the text alone whether to ask for the photo.

Every policy gives each report a score. With a budget of, say, 30%, the 30% of
reports with the highest scores are asked for a photo; the text + image model
decides them. The text-only model decides all other reports.
"""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from askphoto.models import feature_matrix, train_classifier

MAIN_BUDGET = 0.3   # share of reports asked for a photo in the main results (docs/PROTOCOL.md)


def ask_mask(scores, budget: float) -> np.ndarray:
    """True for the reports with the highest scores, as many as the budget allows."""
    n_ask = round(budget * len(scores))
    ask = np.zeros(len(scores), dtype=bool)
    ask[np.argsort(-scores, kind="stable")[:n_ask]] = True
    return ask


def combine(use_photo, text_probs, both_probs, classes) -> np.ndarray:
    """The text + image model decides where a photo is used, the text-only model elsewhere."""
    probs = np.where(np.asarray(use_photo)[:, None], both_probs, text_probs)
    return classes[probs.argmax(axis=1)]


def decide(scores, text_probs, both_probs, classes, budget: float):
    """Return the predicted classes and which reports were asked for a photo."""
    ask = ask_mask(scores, budget)
    return combine(ask, text_probs, both_probs, classes), ask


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


def train_system(train, features) -> dict:
    """Train the whole system on the train pairs.

    Returns the class names, the text-only, image-only and text + image models,
    the learned policy, and for each train pair whether the photo fixed the
    out-of-fold decision.
    """
    y = train["text_label"].to_numpy()
    text_X, both_X = feature_matrix(train, features, "text"), feature_matrix(train, features, "both")
    text_model = train_classifier(text_X, y)
    classes = text_model.classes_

    # The learned policy, trained on out-of-fold predictions so that its target is realistic.
    groups = train["tweet_id"].to_numpy()
    oof_text = out_of_fold_probs(text_X, y, groups)
    oof_both = out_of_fold_probs(both_X, y, groups)
    fixes = photo_fixes(classes[oof_text.argmax(1)], classes[oof_both.argmax(1)], y)
    return {
        "classes": classes,
        "text": text_model,
        "image": train_classifier(feature_matrix(train, features, "image"), y),
        "both": train_classifier(both_X, y),
        "policy": train_learned_policy(text_X, oof_text, fixes),
        "fixes_train": fixes,
    }


def gain_recovered(f1_policy: float, f1_never: float, f1_always: float) -> float:
    """Share of the photo's benefit that a policy keeps: 0 = none, 1 = all of it."""
    return (f1_policy - f1_never) / (f1_always - f1_never)
