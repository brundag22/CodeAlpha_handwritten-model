"""Tests for the exported model artifacts.

These run after ``py train.py``.  The artifact is small enough to commit, so the
skip normally only applies in a fresh checkout before training.
"""

from pathlib import Path

import joblib
import numpy as np
import pytest

from data_loader import load_mnist
from image_features import extract_features

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"


@pytest.fixture(scope="module")
def payload():
    if not MODEL_PATH.exists():
        pytest.skip("models/model.joblib missing; run `py train.py` first")
    return joblib.load(MODEL_PATH)


def test_artifact_is_small_enough_for_github():
    if not MODEL_PATH.exists():
        pytest.skip("models/model.joblib missing; run `py train.py` first")
    assert MODEL_PATH.stat().st_size < 100 * 1024 * 1024


def test_artifact_loads_and_predicts(payload):
    classes = payload["classes"]
    assert isinstance(classes, list) and len(classes) in {10, 36}
    assert all(isinstance(label, str) for label in classes)
    assert payload["feature_version"] == 1
    assert 0.8 <= payload["test_accuracy"] <= 1.0

    dataset = load_mnist()
    features = np.stack([extract_features(image) for image in dataset.test_images[:20]])
    model = payload["model"]

    predictions = model.predict(features)
    probabilities = model.predict_proba(features)

    assert predictions.shape == (20,)
    assert set(np.unique(predictions)) <= set(range(len(classes)))
    assert probabilities.shape == (20, len(classes))
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    # Loose sanity bound, not an accuracy claim.
    correct = predictions == dataset.test_labels[:20]
    assert correct.mean() >= 0.7
