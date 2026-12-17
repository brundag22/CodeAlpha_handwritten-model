"""Endpoint tests for the FastAPI backend, including bad and blank uploads."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import MAX_UPLOAD_BYTES, create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def digit_image() -> Image.Image:
    image = Image.new("RGB", (64, 64), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.line([(32, 10), (32, 54)], fill=(0, 0, 0), width=6)
    draw.line([(20, 18), (32, 10)], fill=(0, 0, 0), width=6)
    draw.line([(20, 52), (44, 52)], fill=(0, 0, 0), width=6)
    return image


def blank_image() -> Image.Image:
    return Image.new("RGB", (64, 64), (255, 255, 255))


def transparent_digit() -> Image.Image:
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.line([(32, 10), (32, 54)], fill=(0, 0, 0, 255), width=6)
    return image


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_info(client):
    response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    assert body["model"] in {"mlp", "svc", "logistic_regression"}
    assert len(body["classes"]) in {10, 36}
    assert body["digits_only"] == (len(body["classes"]) == 10)
    assert 0.7 <= body["test_accuracy"] <= 1.0


def test_predict_digit(client):
    classes = client.get("/info").json()["classes"]
    response = client.post(
        "/predict", files={"file": ("digit.png", png_bytes(digit_image()), "image/png")}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in classes
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body["probabilities"]) == set(classes)
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-5
    assert body["model"] in {"mlp", "svc", "logistic_regression"}


def test_predict_transparent_png(client):
    classes = client.get("/info").json()["classes"]
    response = client.post(
        "/predict",
        files={"file": ("transparent.png", png_bytes(transparent_digit()), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["label"] in classes


def test_predict_inverted_colors(client):
    inverted = digit_image()
    pixels = inverted.load()
    for y in range(inverted.height):
        for x in range(inverted.width):
            r, g, b = pixels[x, y]
            pixels[x, y] = (255 - r, 255 - g, 255 - b)

    response = client.post(
        "/predict", files={"file": ("inverted.png", png_bytes(inverted), "image/png")}
    )
    assert response.status_code == 200


def test_blank_file_is_rejected(client):
    response = client.post(
        "/predict", files={"file": ("blank.png", png_bytes(blank_image()), "image/png")}
    )
    assert response.status_code == 400
    assert "Blank" in response.json()["detail"]


def test_bad_file_is_rejected(client):
    response = client.post(
        "/predict", files={"file": ("bad.png", b"this is not an image", "image/png")}
    )
    assert response.status_code == 400
    assert "decode" in response.json()["detail"].lower()


def test_empty_file_is_rejected(client):
    response = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert response.status_code == 400


def test_missing_file_is_rejected(client):
    response = client.post("/predict")
    assert response.status_code == 422


def test_oversized_file_is_rejected(client):
    payload = b"x" * (MAX_UPLOAD_BYTES + 1)
    response = client.post(
        "/predict", files={"file": ("huge.png", payload, "image/png")}
    )
    assert response.status_code == 413
