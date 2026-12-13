import numpy as np

from askphoto.overlap import normal_text, repeated_in_train


def unit(*values):
    vector = np.array(values, dtype=float)
    return vector / np.linalg.norm(vector)


def test_normal_text_ignores_case_signs_and_spaces():
    assert normal_text("Bridge  DOWN on Route 9!!") == normal_text("bridge down on route 9")


def test_a_repeated_text_or_a_near_copy_of_a_photo_is_flagged():
    train_texts = ["Bridge down on Route 9", "Water needed at the school"]
    train_photos = np.array([unit(1, 0, 0), unit(0, 1, 0)])
    texts = ["BRIDGE DOWN on route 9!",      # the same text as a train report
             "A new report",                 # new text, and a photo very close to a train photo
             "Another new report"]           # new text and a new photo
    photos = np.array([unit(0, 0, 1), unit(1, 0.1, 0), unit(1, 1, 1)])

    assert list(repeated_in_train(texts, photos, train_texts, train_photos)) == [True, True, False]
