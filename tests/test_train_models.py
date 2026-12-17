"""Tests for model construction and fold-only augmentation."""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from train import augment_canvases, build_final_model, model_factories


def synthetic_data(per_class: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(per_class * 3, 20)).astype(np.float32)
    y = np.repeat([0, 1, 2], per_class)
    X[y == 1] += 2.0
    X[y == 2] -= 2.0
    return X, y


def test_svc_final_model_is_calibrated_and_predicts_probabilities():
    model = build_final_model("svc")
    assert isinstance(model, CalibratedClassifierCV)

    X, y = synthetic_data()
    model.fit(X, y)
    probabilities = model.predict_proba(X)

    assert probabilities.shape == (len(y), 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert model.predict(X).shape == (len(y),)


def test_svc_is_excluded_for_many_class_problems():
    assert "svc" in model_factories(include_svc=True)
    letters = model_factories(include_svc=False)
    assert "svc" not in letters
    assert {"mlp", "logistic_regression"} <= set(letters)


def test_mlp_final_model_disables_early_stopping():
    model = build_final_model("mlp")
    assert isinstance(model, Pipeline)
    classifier = model.named_steps["clf"]
    assert isinstance(classifier, MLPClassifier)
    assert classifier.early_stopping is False


def test_augmentation_keeps_originals_and_adds_only_to_training_data():
    canvases = np.zeros((2, 28, 28), dtype=np.uint8)
    canvases[0, 10, 10] = 255
    canvases[1, 15, 15] = 255
    labels = np.array([3, 4])

    augmented, augmented_labels = augment_canvases(
        canvases, labels, copies=1, rng=np.random.default_rng(0)
    )

    assert augmented.shape == (4, 28, 28)
    assert np.array_equal(augmented[:2], canvases)
    assert np.array_equal(augmented_labels, np.array([3, 4, 3, 4]))
    assert augmented[2:].sum() == canvases.sum()
