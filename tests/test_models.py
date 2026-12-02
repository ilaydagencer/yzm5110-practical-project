import numpy as np
import pandas as pd

from askphoto.models import C_GRID, REGULARISATION, feature_matrix, late_fusion, train_classifier


def make_features():
    return {
        "index": {"a": 0, "b": 1},
        "text": np.array([[1.0, 0.0], [0.0, 1.0]]),
        "image": np.array([[5.0, 5.0], [6.0, 6.0]]),
    }


def test_feature_matrix_follows_the_order_of_the_pairs():
    pairs = pd.DataFrame({"image_id": ["b", "a"]})
    features = make_features()

    assert feature_matrix(pairs, features, "text").tolist() == [[0.0, 1.0], [1.0, 0.0]]
    assert feature_matrix(pairs, features, "both").tolist() == [[0.0, 1.0, 6.0, 6.0],
                                                                [1.0, 0.0, 5.0, 5.0]]


def test_classifier_learns_a_simple_rule():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = np.where(X[:, 0] > 0, "flood", "fire")

    model = train_classifier(X, y)

    assert (model.predict(X) == y).mean() > 0.95


def test_late_fusion_averages_probabilities():
    text = np.array([[0.8, 0.2]])
    image = np.array([[0.4, 0.6]])
    assert np.allclose(late_fusion(text, image), [[0.6, 0.4]])


def test_every_modality_has_a_regularisation_from_the_grid():
    assert set(REGULARISATION) == {"text", "image", "both"}
    assert all(C in C_GRID for C in REGULARISATION.values())
