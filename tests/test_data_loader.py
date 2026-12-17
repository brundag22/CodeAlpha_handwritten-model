"""Tests for dataset loading."""

import numpy as np
import pytest

from data_loader import DIGIT_CLASSES, Dataset, load_dataset, load_mnist


@pytest.fixture(scope="module")
def digits():
    return load_mnist()


def test_dataset_mode_and_shapes(digits):
    assert digits.num_train == 60000
    assert digits.num_test == 10000
    assert digits.train_images.shape == (60000, 28, 28)
    assert digits.test_images.shape == (10000, 28, 28)
    assert digits.train_images.dtype == np.uint8
    assert digits.class_names == DIGIT_CLASSES
    assert digits.train_labels.min() == 0
    assert digits.train_labels.max() == 9


def test_six_samples_are_valid(digits):
    # Deterministic sample spanning train and test.
    indices = [(0, i) for i in range(3)] + [(1, i) for i in range(3)]
    for split, index in indices:
        images = digits.train_images if split == 0 else digits.test_images
        labels = digits.train_labels if split == 0 else digits.test_labels
        image, label = images[index], int(labels[index])
        assert image.shape == (28, 28)
        assert image.dtype == np.uint8
        assert 0 <= label < len(digits.class_names)
        assert digits.class_names[label] == str(label)
        assert image.any(), "sample image should contain ink"


def test_letters_request_without_data_fails_clearly(tmp_path, monkeypatch):
    import data_loader

    fake = Dataset(
        train_images=np.zeros((2, 28, 28), dtype=np.uint8),
        train_labels=np.array([0, 1]),
        test_images=np.zeros((1, 28, 28), dtype=np.uint8),
        test_labels=np.array([0]),
        class_names=DIGIT_CLASSES,
        source="fake",
    )
    monkeypatch.setattr(data_loader, "load_mnist", lambda *args, **kwargs: fake)
    with pytest.raises(FileNotFoundError, match="EMNIST"):
        load_dataset(tmp_path, include_letters=True)
