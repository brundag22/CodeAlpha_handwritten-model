"""Image preprocessing and feature extraction for handwritten character recognition.

The pipeline mirrors the MNIST convention: a bright stroke on a dark background,
centred by its centre of mass in a 28x28 canvas.  Any input image (photo, scan,
canvas export, transparent PNG) is normalised into that form before features are
computed.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CANVAS = 28
DIGIT_BOX = 20
HOG_CELLS = 4
HOG_BINS = 9
ZONE_GRID = 7
FEATURE_SIZE = HOG_CELLS * HOG_CELLS * HOG_BINS + ZONE_GRID * ZONE_GRID


def load_image(source: bytes | str | Path | Image.Image) -> Image.Image:
    """Load an image from bytes, a path or an existing PIL image.

    EXIF orientation is applied so phone photos are not rotated.
    Raises ``ValueError`` when the bytes are not a decodable image.
    """
    if isinstance(source, Image.Image):
        image = source
    else:
        try:
            if isinstance(source, (str, Path)):
                image = Image.open(source)
            else:
                image = Image.open(io.BytesIO(source))
            image.load()
        except Exception as exc:  # PIL raises many exception types
            raise ValueError(f"Could not decode image: {exc}") from exc
    return ImageOps.exif_transpose(image)


def to_grayscale(image: Image.Image) -> np.ndarray:
    """Return an 8-bit grayscale array, flattening transparency onto white.

    A transparent PNG background becomes white (paper), which is what a user
    drawing on a canvas expects.  Alpha is used as a mask rather than being
    ignored, so anti-aliased edges stay smooth.
    """
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba)
    gray = image.convert("L")
    return np.asarray(gray, dtype=np.uint8)


def _foreground_bbox(gray: np.ndarray, threshold: int) -> tuple[int, int, int, int] | None:
    mask = gray > threshold
    if not mask.any():
        return None
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def normalise_digit(image: Image.Image) -> np.ndarray:
    """Convert an arbitrary image into a 28x28 float canvas in ``[0, 1]``.

    Steps: grayscale (transparency flattened on white), polarity detection,
    bounding-box crop, aspect-preserving resize to fit a 20x20 box, paste into
    the canvas and centre by centre of mass.  Blank input yields an all-zero
    canvas.
    """
    gray = to_grayscale(image).astype(np.float32)

    # Border pixels estimate the paper colour.  Dark paper -> invert so the
    # stroke is always bright, matching MNIST.
    border = np.concatenate(
        [gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]
    )
    if border.mean() > 127.0:
        gray = 255.0 - gray

    threshold = max(20.0, 0.2 * float(gray.max()))
    bbox = _foreground_bbox(gray, threshold)
    if bbox is None:
        return np.zeros((CANVAS, CANVAS), dtype=np.float32)

    top, bottom, left, right = bbox
    crop = gray[top:bottom, left:right]
    crop_img = Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8))

    height, width = crop.shape
    scale = DIGIT_BOX / max(height, width)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = np.asarray(
        crop_img.resize(new_size, Image.Resampling.LANCZOS), dtype=np.float32
    )

    canvas = np.zeros((CANVAS, CANVAS), dtype=np.float32)
    offset_y = (CANVAS - resized.shape[0]) // 2
    offset_x = (CANVAS - resized.shape[1]) // 2
    canvas[
        offset_y : offset_y + resized.shape[0],
        offset_x : offset_x + resized.shape[1],
    ] = resized

    total = float(canvas.sum())
    if total > 0:
        ys, xs = np.mgrid[0:CANVAS, 0:CANVAS]
        centre_y = float((ys * canvas).sum() / total)
        centre_x = float((xs * canvas).sum() / total)
        shift_y = int(round((CANVAS - 1) / 2 - centre_y))
        shift_x = int(round((CANVAS - 1) / 2 - centre_x))
        canvas = np.roll(np.roll(canvas, shift_y, axis=0), shift_x, axis=1)

    return np.clip(canvas / 255.0, 0.0, 1.0).astype(np.float32)


def is_blank(canvas: np.ndarray, min_ink: float = 0.01) -> bool:
    """True when the normalised canvas has effectively no ink.

    ``min_ink`` is the minimum mean intensity (0-1) for the canvas to count as
    non-blank.
    """
    return float(canvas.mean()) < min_ink


def _hog(canvas: np.ndarray) -> np.ndarray:
    """Unsigned-gradient HOG with 4x4 cells of 7x7 pixels and 9 bins."""
    gy, gx = np.gradient(canvas)
    magnitude = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx) % np.pi
    bin_idx = np.minimum((angle / np.pi * HOG_BINS).astype(int), HOG_BINS - 1)

    cell = CANVAS // HOG_CELLS
    hist = np.zeros((HOG_CELLS, HOG_CELLS, HOG_BINS), dtype=np.float32)
    for row in range(HOG_CELLS):
        for col in range(HOG_CELLS):
            mag_cell = magnitude[
                row * cell : (row + 1) * cell, col * cell : (col + 1) * cell
            ].ravel()
            bin_cell = bin_idx[
                row * cell : (row + 1) * cell, col * cell : (col + 1) * cell
            ].ravel()
            hist[row, col] = np.bincount(
                bin_cell, weights=mag_cell, minlength=HOG_BINS
            )[:HOG_BINS]

    norm = np.sqrt((hist**2).sum(axis=2, keepdims=True) + 1e-6)
    return (hist / norm).ravel()


def _zones(canvas: np.ndarray) -> np.ndarray:
    """Mean ink in a 7x7 grid of 4x4 blocks."""
    block = CANVAS // ZONE_GRID
    return (
        canvas.reshape(ZONE_GRID, block, ZONE_GRID, block).mean(axis=(1, 3)).ravel()
    )


def extract_features(image: Image.Image | np.ndarray) -> np.ndarray:
    """Return a fixed-length feature vector for an image.

    Accepts a PIL image or an already normalised 28x28 canvas.  The vector is
    HOG (144 values) concatenated with zone means (49 values).
    """
    if isinstance(image, np.ndarray):
        canvas = np.asarray(image, dtype=np.float32)
        if canvas.shape != (CANVAS, CANVAS):
            raise ValueError(f"Expected a {CANVAS}x{CANVAS} array, got {canvas.shape}")
        if canvas.max() > 1.0:
            canvas = canvas / 255.0
    else:
        canvas = normalise_digit(image)

    features = np.concatenate([_hog(canvas), _zones(canvas)]).astype(np.float32)
    if features.shape != (FEATURE_SIZE,):
        raise RuntimeError(f"Unexpected feature shape {features.shape}")
    return features
