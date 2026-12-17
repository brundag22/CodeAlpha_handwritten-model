"""Tests for image preprocessing and feature extraction."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from image_features import (
    FEATURE_SIZE,
    extract_features,
    is_blank,
    normalise_digit,
    to_grayscale,
)


def draw_one(background: tuple[int, int, int], ink: tuple[int, int, int], size: int = 64) -> Image.Image:
    """Draw a crude but recognisable '1' on a solid background."""
    image = Image.new("RGB", (size, size), background)
    draw = ImageDraw.Draw(image)
    draw.line([(size * 0.5, size * 0.15), (size * 0.5, size * 0.85)], fill=ink, width=6)
    draw.line([(size * 0.35, size * 0.28), (size * 0.5, size * 0.15)], fill=ink, width=6)
    draw.line([(size * 0.32, size * 0.82), (size * 0.68, size * 0.82)], fill=ink, width=6)
    return image


def test_blank_input_is_zero_canvas_and_blank():
    blank = Image.new("RGB", (64, 64), (255, 255, 255))
    canvas = normalise_digit(blank)
    assert canvas.shape == (28, 28)
    assert canvas.dtype == np.float32
    assert np.all(canvas == 0)
    assert is_blank(canvas)

    features = extract_features(blank)
    assert features.shape == (FEATURE_SIZE,)
    assert np.isfinite(features).all()


def test_inverted_colors_normalise_the_same():
    normal = draw_one((255, 255, 255), (0, 0, 0))
    inverted = draw_one((0, 0, 0), (255, 255, 255))

    canvas_normal = normalise_digit(normal)
    canvas_inverted = normalise_digit(inverted)

    assert not is_blank(canvas_normal)
    assert np.allclose(canvas_normal, canvas_inverted, atol=0.08)


def test_transparent_png_is_composited_on_white():
    transparent = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(transparent)
    draw.line([(32, 10), (32, 54)], fill=(0, 0, 0, 255), width=6)

    opaque = Image.new("RGB", (64, 64), (255, 255, 255))
    draw_opaque = ImageDraw.Draw(opaque)
    draw_opaque.line([(32, 10), (32, 54)], fill=(0, 0, 0), width=6)

    # Transparency must not turn the background into black ink.
    gray = to_grayscale(transparent)
    assert gray[0, 0] == 255
    assert np.allclose(normalise_digit(transparent), normalise_digit(opaque), atol=0.08)


def test_feature_vector_shape_and_range():
    features = extract_features(draw_one((255, 255, 255), (0, 0, 0)))
    assert features.shape == (FEATURE_SIZE,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_extract_features_accepts_canvas_array():
    canvas = normalise_digit(draw_one((255, 255, 255), (0, 0, 0)))
    from_array = extract_features(canvas)
    from_image = extract_features(draw_one((255, 255, 255), (0, 0, 0)))
    assert np.allclose(from_array, from_image)


def test_invalid_bytes_raise_value_error():
    from image_features import load_image

    with pytest.raises(ValueError):
        load_image(b"not an image")
