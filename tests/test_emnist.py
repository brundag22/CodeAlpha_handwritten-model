"""Tests for the optional EMNIST letters path using synthetic IDX files.

Real EMNIST data is not bundled; these tests exercise the exact file format,
transposition and label mapping so the loader path is verified end to end.
"""

import gzip

import numpy as np
import pytest

import data_loader
from data_loader import (
    DIGIT_CLASSES,
    EMNIST_LETTERS_IDX_FILES,
    LETTER_CLASSES,
    Dataset,
    load_dataset,
    load_emnist_letters,
)


def write_idx_images(path, images: np.ndarray) -> None:
    with gzip.open(path, "wb") as handle:
        handle.write((2051).to_bytes(4, "big"))
        handle.write(images.shape[0].to_bytes(4, "big"))
        handle.write((28).to_bytes(4, "big"))
        handle.write((28).to_bytes(4, "big"))
        handle.write(images.astype(np.uint8).tobytes())


def write_idx_labels(path, labels: np.ndarray) -> None:
    with gzip.open(path, "wb") as handle:
        handle.write((2049).to_bytes(4, "big"))
        handle.write(len(labels).to_bytes(4, "big"))
        handle.write(labels.astype(np.uint8).tobytes())


def write_emnist(directory, intended_train, train_labels, intended_test, test_labels) -> None:
    # EMNIST stores each image transposed; the loader must transpose it back.
    write_idx_images(directory / EMNIST_LETTERS_IDX_FILES["train_images"], intended_train.transpose(0, 2, 1))
    write_idx_labels(directory / EMNIST_LETTERS_IDX_FILES["train_labels"], train_labels)
    write_idx_images(directory / EMNIST_LETTERS_IDX_FILES["test_images"], intended_test.transpose(0, 2, 1))
    write_idx_labels(directory / EMNIST_LETTERS_IDX_FILES["test_labels"], test_labels)


def intended_images(count: int) -> np.ndarray:
    # Asymmetric glyphs so a missing transpose would be detected.
    images = np.zeros((count, 28, 28), dtype=np.uint8)
    for index in range(count):
        images[index, 4 + index, 5:20] = 255
        images[index, 5:22, 6 + index] = 255
    return images


def test_missing_files_return_none(tmp_path):
    assert load_emnist_letters(tmp_path) is None


def test_letters_load_with_correct_orientation_and_labels(tmp_path):
    train_images = intended_images(2)
    test_images = intended_images(1)
    # EMNIST label 1 == A, 2 == B.
    write_emnist(tmp_path, train_images, np.array([1, 2]), test_images, np.array([3]))

    letters = load_emnist_letters(tmp_path)

    assert letters is not None
    assert letters.class_names == LETTER_CLASSES
    assert letters.train_images.shape == (2, 28, 28)
    assert letters.test_images.shape == (1, 28, 28)
    # Transposed back to the intended orientation.
    assert np.array_equal(letters.train_images, train_images)
    assert np.array_equal(letters.test_images, test_images)
    assert letters.train_labels.tolist() == [0, 1]
    assert letters.test_labels.tolist() == [2]


def test_letters_merge_with_digits_as_36_classes(tmp_path, monkeypatch):
    write_emnist(
        tmp_path,
        intended_images(2),
        np.array([1, 2]),
        intended_images(1),
        np.array([3]),
    )
    fake_digits = Dataset(
        train_images=np.zeros((2, 28, 28), dtype=np.uint8),
        train_labels=np.array([0, 1]),
        test_images=np.zeros((1, 28, 28), dtype=np.uint8),
        test_labels=np.array([2]),
        class_names=DIGIT_CLASSES,
        source="fake digits",
    )
    monkeypatch.setattr(data_loader, "load_mnist", lambda *args, **kwargs: fake_digits)

    merged = load_dataset(tmp_path, include_letters=True)

    assert len(merged.class_names) == 36
    assert merged.class_names[:10] == DIGIT_CLASSES
    assert merged.class_names[10:] == LETTER_CLASSES
    # Letters are offset by the 10 digit classes.
    assert merged.train_labels.tolist() == [0, 1, 10, 11]
    assert merged.test_labels.tolist() == [2, 12]


def test_bad_emnist_magic_is_rejected(tmp_path):
    path = tmp_path / EMNIST_LETTERS_IDX_FILES["train_images"]
    with gzip.open(path, "wb") as handle:
        handle.write((1234).to_bytes(4, "big"))
    with pytest.raises(ValueError, match="IDX"):
        from data_loader import _read_idx_images

        _read_idx_images(path)
