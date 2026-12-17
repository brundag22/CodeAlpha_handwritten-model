"""FastAPI service for handwritten digit recognition."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from image_features import extract_features, is_blank, load_image, normalise_digit

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "model.joblib"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def load_model(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {path}. Run `py train.py` first.")
    payload = joblib.load(path)
    for key in ("model", "classes", "model_name"):
        if key not in payload:
            raise ValueError(f"Model artifact {path} is missing '{key}'")
    return payload


def _probabilities(model: Any, features: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features), dtype=float)
    # Fallback for margin-only models: softmax over the decision function.
    scores = np.asarray(model.decision_function(features), dtype=float)
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def create_app(model_path: Path | None = None) -> FastAPI:
    path = Path(model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.artifact = load_model(path)
        yield

    app = FastAPI(
        title="Handwritten Character Recognition",
        description="Handwritten digits 0-9 and uppercase letters A-Z (MNIST + EMNIST).",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/info")
    def info() -> dict[str, Any]:
        artifact = app.state.artifact
        return {
            "model": artifact["model_name"],
            "classes": artifact["classes"],
            "digits_only": len(artifact["classes"]) == 10,
            "test_accuracy": artifact.get("test_accuracy"),
            "test_macro_f1": artifact.get("test_macro_f1"),
            "feature_version": artifact.get("feature_version"),
        }

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large (max 5 MB)")
        if not content:
            raise HTTPException(status_code=400, detail="Empty file")

        try:
            image = load_image(content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        canvas = normalise_digit(image)
        if is_blank(canvas):
            raise HTTPException(status_code=400, detail="Blank image: draw or upload a digit")

        artifact = app.state.artifact
        features = extract_features(canvas).reshape(1, -1)
        probabilities = _probabilities(artifact["model"], features)[0]
        classes = artifact["classes"]
        best = int(np.argmax(probabilities))
        return {
            "label": classes[best],
            "confidence": float(probabilities[best]),
            "probabilities": {
                str(label): float(probability)
                for label, probability in zip(classes, probabilities)
            },
            "model": artifact["model_name"],
        }

    return app


app = create_app()
