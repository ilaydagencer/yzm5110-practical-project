"""What can go wrong after a photo is requested, and two checks on the photo that arrives.

The photo can be missing or wrong. The match check tests whether the photo is
about the same thing as the text. The conflict score tests whether the text and
the photo point to different classes (design note D10).
"""

import numpy as np

from askphoto.quality import is_usable, sharpness_limits

QUALITY_TAIL = 0.005       # quality check: reject the 0.5% blurriest and 0.5% noisiest clean photos
MATCH_TAIL = 0.05          # match check: reject the 5% of clean pairs whose photo matches the text least
FLAG_FALSE_ALARMS = 0.10   # conflict flag: marks 10% of the clean agreeing pairs


def drop_photos(asked, share: float, rng) -> np.ndarray:
    """Return which requested photos arrive when the given share of them is missing."""
    arrived = np.asarray(asked, dtype=bool).copy()
    requested = np.flatnonzero(arrived)
    arrived[rng.choice(requested, size=round(share * len(requested)), replace=False)] = False
    return arrived


def swap_photos(labels, rng) -> np.ndarray:
    """For every report, the row of a random other report of a different class.

    Used to simulate a wrong photo, for example one taken at another place.
    """
    labels = np.asarray(labels)
    return np.array([rng.choice(np.flatnonzero(labels != label)) for label in labels])


def wrong_photo_rows(asked, labels, share: float, rng) -> np.ndarray:
    """The photo row of every report when the given share of the requested photos is wrong.

    A wrong photo comes from a report of another class (swap_photos); every other report keeps
    its own photo. With share 1, every requested photo is wrong.
    """
    swapped = swap_photos(labels, rng)
    rows = np.arange(len(swapped))
    requested = np.flatnonzero(np.asarray(asked, dtype=bool))
    wrong = rng.choice(requested, size=round(share * len(requested)), replace=False)
    rows[wrong] = swapped[wrong]
    return rows


def text_photo_match(text_X, image_X) -> np.ndarray:
    """CLIP cosine between each text and its photo: low when the photo is about something else."""
    return (np.asarray(text_X) * np.asarray(image_X)).sum(axis=1)


def conflict_score(text_probs, image_probs) -> np.ndarray:
    """Chance that the text-only and image-only models name different classes.

    Each model picks a class with its own probabilities: 0 means both surely pick
    the same class, 1 means they surely pick different classes.
    """
    return 1 - (np.asarray(text_probs) * np.asarray(image_probs)).sum(axis=1)


def check_limits(text_X, image_X, text_probs, image_probs, clean_sharpness) -> dict:
    """Limits of the three checks, taken from clean pairs of the dev split (design note D10)."""
    return {
        "quality": sharpness_limits(clean_sharpness, QUALITY_TAIL),
        "match": float(np.quantile(text_photo_match(text_X, image_X), MATCH_TAIL)),
        "conflict": float(np.quantile(conflict_score(text_probs, image_probs), 1 - FLAG_FALSE_ALARMS)),
    }


def check_photos(limits: dict, text_X, image_X, sharpness_values, text_probs, image_probs) -> dict:
    """Run the three checks. A photo is used only if it passes the quality and match checks."""
    quality_ok = is_usable(sharpness_values, limits["quality"])
    match = text_photo_match(text_X, image_X)
    conflict = conflict_score(text_probs, image_probs)
    return {
        "quality_ok": quality_ok,
        "match": match,
        "match_ok": match >= limits["match"],
        "conflict": conflict,
        "flagged": conflict > limits["conflict"],
        "use": quality_ok & (match >= limits["match"]),
    }
