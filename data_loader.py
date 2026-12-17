"""Dataset loading for handwritten character recognition.

MNIST digits are downloaded into ``data/raw/`` on first use (or read from the
classic IDX files if you put them there).  EMNIST letters are supported only
when their IDX files are supplied in ``data/raw/``.
"""

from __future__ import annotations

import gzip
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
MNIST_NPZ_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_IDX_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
EMNIST_LETTERS_IDX_FILES = {
    "train_images": "emnist-letters-train-images-idx3-ubyte.gz",
    "train_labels": "emnist-letters-train-labels-idx1-ubyte.gz",
    "test_images": "emnist-letters-test-images-idx3-ubyte.gz",
    "test_labels": "emnist-letters-test-labels-idx1-ubyte.gz",
}
DIGIT_CLASSES = tuple(str(d) for d in range(10))
LETTER_CLASSES = tuple(chr(ord("A") + i) for i in range(26))


@dataclass(frozen=True)
class Dataset:
    """Images as uint8 ``(n, 28, 28)`` arrays with integer labels."""

    train_images: np.ndarray
    train_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    class_names: tuple[str, ...]
    source: str

    @property
    def num_train(self) -> int:
        return int(self.train_images.shape[0])

    @property
    def num_test(self) -> int:
        return int(self.test_images.shape[0])


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {url} -> {destination}")
    try:
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(destination)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {url} ({exc}). Place the dataset in {destination.parent} manually."
        ) from exc


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic = int.from_bytes(handle.read(4), "big")
        if magic != 2051:
            raise ValueError(f"{path} is not an IDX image file (magic {magic})")
        count = int.from_bytes(handle.read(4), "big")
        rows = int.from_bytes(handle.read(4), "big")
        cols = int.from_bytes(handle.read(4), "big")
        buffer = handle.read(count * rows * cols)
    return np.frombuffer(buffer, dtype=np.uint8).reshape(count, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic = int.from_bytes(handle.read(4), "big")
        if magic != 2049:
            raise ValueError(f"{path} is not an IDX label file (magic {magic})")
        count = int.from_bytes(handle.read(4), "big")
        buffer = handle.read(count)
    return np.frombuffer(buffer, dtype=np.uint8).astype(np.int64)


def _validate(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    num_classes: int,
) -> None:
    for name, images in (("train", train_images), ("test", test_images)):
        if images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError(f"{name} images must have shape (n, 28, 28), got {images.shape}")
        if images.dtype != np.uint8:
            raise ValueError(f"{name} images must be uint8, got {images.dtype}")
    if train_images.shape[0] != train_labels.shape[0]:
        raise ValueError("Train images and labels have different lengths")
    if test_images.shape[0] != test_labels.shape[0]:
        raise ValueError("Test images and labels have different lengths")
    for name, labels in (("train", train_labels), ("test", test_labels)):
        if labels.min() < 0 or labels.max() >= num_classes:
            raise ValueError(f"{name} labels outside [0, {num_classes})")


def load_mnist(raw_dir: Path | str = RAW_DIR, download: bool = True) -> Dataset:
    """Load MNIST digits, downloading the npz file when necessary."""
    raw = Path(raw_dir)
    npz_path = raw / "mnist.npz"
    idx_paths = {key: raw / name for key, name in MNIST_IDX_FILES.items()}

    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as data:
            train_images = data["x_train"]
            train_labels = data["y_train"].astype(np.int64)
            test_images = data["x_test"]
            test_labels = data["y_test"].astype(np.int64)
        source = str(npz_path)
    elif all(path.exists() for path in idx_paths.values()):
        train_images = _read_idx_images(idx_paths["train_images"])
        train_labels = _read_idx_labels(idx_paths["train_labels"])
        test_images = _read_idx_images(idx_paths["test_images"])
        test_labels = _read_idx_labels(idx_paths["test_labels"])
        source = f"IDX files in {raw}"
    elif download:
        _download(MNIST_NPZ_URL, npz_path)
        return load_mnist(raw, download=False)
    else:
        raise FileNotFoundError(
            f"No MNIST data in {raw}. Expected mnist.npz or the four IDX files."
        )

    train_images = np.ascontiguousarray(train_images, dtype=np.uint8)
    test_images = np.ascontiguousarray(test_images, dtype=np.uint8)
    _validate(train_images, train_labels, test_images, test_labels, 10)
    return Dataset(
        train_images=train_images,
        train_labels=train_labels,
        test_images=test_images,
        test_labels=test_labels,
        class_names=DIGIT_CLASSES,
        source=source,
    )


def load_emnist_letters(raw_dir: Path | str = RAW_DIR) -> Dataset | None:
    """Load EMNIST letters if the IDX files are present, else return None.

    EMNIST stores images transposed relative to MNIST; they are transposed back
    here.  This path is optional and only exercised when the files exist.
    """
    raw = Path(raw_dir)
    paths = {key: raw / name for key, name in EMNIST_LETTERS_IDX_FILES.items()}
    if not all(path.exists() for path in paths.values()):
        return None

    train_images = _read_idx_images(paths["train_images"]).transpose(0, 2, 1)
    test_images = _read_idx_images(paths["test_images"]).transpose(0, 2, 1)
    # EMNIST labels are 1-26 for A-Z.
    train_labels = _read_idx_labels(paths["train_labels"]) - 1
    test_labels = _read_idx_labels(paths["test_labels"]) - 1
    _validate(train_images, train_labels, test_images, test_labels, 26)
    return Dataset(
        train_images=np.ascontiguousarray(train_images),
        train_labels=train_labels,
        test_images=np.ascontiguousarray(test_images),
        test_labels=test_labels,
        class_names=LETTER_CLASSES,
        source=f"EMNIST letters IDX files in {raw}",
    )


def load_dataset(
    raw_dir: Path | str = RAW_DIR,
    include_letters: bool = False,
    download: bool = True,
) -> Dataset:
    """Load digits, optionally merged with EMNIST letters from ``data/raw/``."""
    digits = load_mnist(raw_dir, download=download)
    if not include_letters:
        return digits

    letters = load_emnist_letters(raw_dir)
    if letters is None:
        raise FileNotFoundError(
            "Letters requested but EMNIST letter IDX files were not found in "
            f"{Path(raw_dir)}. See data_loader.EMNIST_LETTERS_IDX_FILES for the expected names."
        )

    return Dataset(
        train_images=np.concatenate([digits.train_images, letters.train_images]),
        train_labels=np.concatenate([digits.train_labels, letters.train_labels + 10]),
        test_images=np.concatenate([digits.test_images, letters.test_images]),
        test_labels=np.concatenate([digits.test_labels, letters.test_labels + 10]),
        class_names=digits.class_names + letters.class_names,
        source=f"{digits.source} + {letters.source}",
    )
