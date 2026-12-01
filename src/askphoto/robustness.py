"""What can go wrong after a photo is requested, and two checks on the photo that arrives.

The photo can be missing or wrong. The match check tests whether the photo is
about the same thing as the text. The conflict score tests whether the text and
the photo point to different classes (design note D10).
"""

import numpy as np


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


def text_photo_match(text_X, image_X) -> np.ndarray:
    """CLIP cosine between each text and its photo: low when the photo is about something else."""
    return (np.asarray(text_X) * np.asarray(image_X)).sum(axis=1)


def conflict_score(text_probs, image_probs) -> np.ndarray:
    """Chance that the text-only and image-only models name different classes.

    Each model picks a class with its own probabilities: 0 means both surely pick
    the same class, 1 means they surely pick different classes.
    """
    return 1 - (np.asarray(text_probs) * np.asarray(image_probs)).sum(axis=1)
