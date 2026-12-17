"""Train, cross-validate and export the handwritten character classifier.

Model selection uses macro-F1 from stratified cross-validation on the training
split only.  The test split is evaluated once, after the model has been chosen,
purely for reporting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_loader import RAW_DIR, Dataset, load_dataset
from image_features import FEATURE_SIZE, extract_features, normalise_digit

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / "data" / "cache"
FEATURE_VERSION = 2
RANDOM_STATE = 42
TARGET_TRAIN_SECONDS = 90
TARGET_ACCURACY = (0.96, 0.98)
GITHUB_FILE_LIMIT_MB = 100


def normalise_canvases(canvases: np.ndarray) -> np.ndarray:
    """Apply the exact serving preprocessing to ``(n, 28, 28)`` images.

    The backend normalises every upload with ``image_features.normalise_digit``;
    training on the same representation keeps train and serve distributions in
    sync.
    """
    return np.stack(
        [normalise_digit(Image.fromarray(image)) for image in canvases]
    ).astype(np.float32)


def features_for(canvases: np.ndarray) -> np.ndarray:
    """Extract features for already-normalised ``(n, 28, 28)`` canvases."""
    return np.stack([extract_features(canvas) for canvas in canvases]).astype(np.float32)


def _cache_path(dataset: Dataset) -> Path:
    key = hashlib.md5(
        "|".join(
            [
                dataset.source,
                ",".join(dataset.class_names),
                str(dataset.num_train),
                str(dataset.num_test),
                str(FEATURE_SIZE),
                str(FEATURE_VERSION),
            ]
        ).encode()
    ).hexdigest()[:12]
    return CACHE_DIR / f"features_v{FEATURE_VERSION}_{key}.npz"


def load_features(dataset: Dataset, refresh: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached train/test feature matrices and labels."""
    path = _cache_path(dataset)
    if path.exists() and not refresh:
        with np.load(path, allow_pickle=False) as cached:
            print(f"Using cached features: {path}")
            return cached["X_train"], cached["y_train"], cached["X_test"], cached["y_test"]

    started = time.perf_counter()
    print(f"Normalising and extracting features for {dataset.num_train + dataset.num_test} images...")
    X_train = features_for(normalise_canvases(dataset.train_images))
    X_test = features_for(normalise_canvases(dataset.test_images))
    print(f"Feature extraction took {time.perf_counter() - started:.1f}s")

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X_train=X_train, y_train=dataset.train_labels, X_test=X_test, y_test=dataset.test_labels)
    print(f"Cached features at {path}")
    return X_train, dataset.train_labels, X_test, dataset.test_labels


def augment_canvases(
    canvases: np.ndarray, labels: np.ndarray, copies: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Add shifted copies of the training fold (never applied to validation)."""
    augmented = [canvases]
    augmented_labels = [labels]
    padded = np.pad(canvases, ((0, 0), (2, 2), (2, 2)), mode="constant")
    for _ in range(copies):
        shifted = np.empty_like(canvases)
        for index in range(canvases.shape[0]):
            dy, dx = rng.integers(-2, 3, size=2)
            shifted[index] = padded[index, 2 + dy : 30 + dy, 2 + dx : 30 + dx]
        augmented.append(shifted)
        augmented_labels.append(labels)
    return np.concatenate(augmented), np.concatenate(augmented_labels)


def model_factories(include_svc: bool = True) -> dict[str, Callable[[], Pipeline]]:
    """Candidate models, all wrapped in a scaler fitted per training fold.

    SVC is excluded for many-class problems: a 36-class SVC stores one support
    vector set per class pair, so the artifact would be gigabytes, far above
    GitHub's 100 MB limit.
    """
    factories = {
        "logistic_regression": lambda: Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "mlp": lambda: Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(256,),
                        alpha=1e-4,
                        max_iter=80,
                        early_stopping=False,  # augmented copies must not leak into a validation split
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }
    if include_svc:
        # SVC(probability=True) is deprecated in the installed scikit-learn (the
        # warning fires at fit time), so CV ranks the plain decision function and
        # the final model is calibrated with CalibratedClassifierCV if SVC wins.
        factories["svc"] = lambda: Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", SVC(C=5.0, gamma="scale", random_state=RANDOM_STATE)),
            ]
        )
    return factories


def build_final_model(name: str):
    """Return a fresh final model that can emit probabilities.

    ``SVC(probability=True)`` is deprecated in scikit-learn 1.10, so SVC is
    wrapped in ``CalibratedClassifierCV`` instead.  The scaler lives inside the
    calibrated estimator, so each calibration fold is fitted independently.
    """
    if name == "svc":
        return CalibratedClassifierCV(
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("clf", SVC(C=5.0, gamma="scale", random_state=RANDOM_STATE)),
                ]
            ),
            cv=3,
            ensemble=False,
        )
    return model_factories()[name]()


def cross_validate(
    canvases: np.ndarray,
    labels: np.ndarray,
    cv_samples: int = 8000,
    folds: int = 3,
    augmentation_copies: int = 1,
    include_svc: bool = True,
) -> dict[str, dict]:
    """Rank models by mean macro-F1 across stratified folds."""
    if cv_samples < len(labels):
        subset, _, subset_labels, _ = train_test_split(
            canvases,
            labels,
            train_size=cv_samples,
            stratify=labels,
            random_state=RANDOM_STATE,
        )
    else:
        subset, subset_labels = canvases, labels

    # Same preprocessing as the backend, then augmentation only on training folds.
    subset = normalise_canvases(subset)

    print(f"Cross-validating on {len(subset_labels)} training samples with {folds} folds")
    base_features = features_for(subset)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    factories = model_factories(include_svc=include_svc)
    scores: dict[str, list[float]] = {name: [] for name in factories}

    for fold, (train_idx, val_idx) in enumerate(splitter.split(base_features, subset_labels), start=1):
        rng = np.random.default_rng(RANDOM_STATE + fold)
        aug_canvases, aug_labels = augment_canvases(
            subset[train_idx], subset_labels[train_idx], augmentation_copies, rng
        )
        X_train = features_for(aug_canvases)
        X_val, y_val = base_features[val_idx], subset_labels[val_idx]
        for name, factory in factories.items():
            started = time.perf_counter()
            model = factory()
            model.fit(X_train, aug_labels)
            score = f1_score(y_val, model.predict(X_val), average="macro")
            scores[name].append(float(score))
            print(
                f"  fold {fold} {name:20s} macro-F1={score:.4f} ({time.perf_counter() - started:.1f}s)"
            )

    summary = {
        name: {"folds": values, "mean": float(np.mean(values)), "std": float(np.std(values))}
        for name, values in scores.items()
    }
    print("\nCV macro-F1 (higher is better):")
    for name, stats in sorted(summary.items(), key=lambda item: item[1]["mean"], reverse=True):
        print(f"  {name:20s} {stats['mean']:.4f} +/- {stats['std']:.4f}  folds={stats['folds']}")
    return summary


def save_samples(
    dataset: Dataset,
    model: Pipeline,
    classes: tuple[str, ...],
    count: int = 8,
    seed: int = RANDOM_STATE,
) -> list[str]:
    """Save a few PNGs taken from the test split with true and predicted labels."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    indices = rng.choice(dataset.num_test, size=min(count, dataset.num_test), replace=False)
    predictions = model.predict(features_for(normalise_canvases(dataset.test_images[indices])))
    directory = MODELS_DIR / "samples"
    directory.mkdir(parents=True, exist_ok=True)
    for existing in directory.glob("*.png"):
        existing.unlink()

    saved = []
    for index, prediction in zip(indices, predictions):
        true_label = int(dataset.test_labels[index])
        predicted_label = int(prediction)
        image = Image.fromarray(dataset.test_images[index]).resize((112, 112), Image.Resampling.NEAREST)
        name = f"test_{int(index):05d}_true{classes[true_label]}_pred{classes[predicted_label]}.png"
        image.save(directory / name)
        saved.append(name)
    print(f"Saved {len(saved)} test-split samples to {directory}")
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-letters", action="store_true", help="Merge EMNIST letters from data/raw/")
    parser.add_argument("--cv-samples", type=int, default=8000)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--augmentation-copies", type=int, default=1)
    parser.add_argument("--refresh-features", action="store_true")
    args = parser.parse_args()

    overall_started = time.perf_counter()
    dataset = load_dataset(RAW_DIR, include_letters=args.include_letters)
    print(f"Dataset: {dataset.source} ({dataset.num_train} train / {dataset.num_test} test)")
    print(f"Classes: {', '.join(dataset.class_names)}")

    X_train, y_train, X_test, y_test = load_features(dataset, refresh=args.refresh_features)

    include_svc = len(dataset.class_names) <= 10
    if not include_svc:
        print(
            "SVC excluded from candidates: a 36-class SVC artifact would be gigabytes, "
            "far above GitHub's 100 MB file limit."
        )

    cv_started = time.perf_counter()
    cv_summary = cross_validate(
        dataset.train_images,
        dataset.train_labels,
        cv_samples=args.cv_samples,
        folds=args.folds,
        augmentation_copies=args.augmentation_copies,
        include_svc=include_svc,
    )
    cv_seconds = time.perf_counter() - cv_started
    best_name = max(cv_summary, key=lambda name: cv_summary[name]["mean"])
    print(f"\nSelected model by CV macro-F1: {best_name}")

    # Rebuild the chosen model, enabling probability output for serving.
    final_model = build_final_model(best_name)

    fit_started = time.perf_counter()
    final_model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - fit_started
    print(f"Final fit on {len(y_train)} samples took {fit_seconds:.1f}s")

    test_predictions = final_model.predict(X_test)
    accuracy = float(accuracy_score(y_test, test_predictions))
    macro_f1 = float(f1_score(y_test, test_predictions, average="macro"))
    report = classification_report(
        y_test, test_predictions, target_names=list(dataset.class_names), digits=4, zero_division=0
    )
    print("\nTest-set report (used for reporting only, never for selection):")
    print(report)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": best_name,
        "selection": "CV macro-F1 on training split",
        "cv": cv_summary,
        "cv_seconds": round(cv_seconds, 2),
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
        "test_confusion_matrix": confusion_matrix(y_test, test_predictions).tolist(),
        "classes": list(dataset.class_names),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "feature_size": FEATURE_SIZE,
        "fit_seconds": round(fit_seconds, 2),
        "total_seconds": round(time.perf_counter() - overall_started, 2),
    }
    payload = {
        "model": final_model,
        "model_name": best_name,
        "classes": list(dataset.class_names),
        "feature_version": FEATURE_VERSION,
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
    }
    model_path = MODELS_DIR / "model.joblib"
    joblib.dump(payload, model_path, compress=3)
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_samples(dataset, final_model, dataset.class_names)

    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved {model_path} ({size_mb:.2f} MB, compressed)")
    if size_mb >= GITHUB_FILE_LIMIT_MB:
        print(f"ERROR: artifact exceeds GitHub's {GITHUB_FILE_LIMIT_MB} MB file limit")
        return 1

    total_seconds = metrics["total_seconds"]
    print(f"Total training time: {total_seconds:.1f}s (target: <= {TARGET_TRAIN_SECONDS}s)")
    if total_seconds > TARGET_TRAIN_SECONDS:
        print(f"NOTE: the {TARGET_TRAIN_SECONDS}s target was MISSED by {total_seconds - TARGET_TRAIN_SECONDS:.1f}s.")
    print(f"Test accuracy: {accuracy:.4f}")
    if len(dataset.class_names) == 10:
        low, high = TARGET_ACCURACY
        print(f"Digit-task target range: {low:.0%}-{high:.0%}")
        if not low <= accuracy <= high:
            print("NOTE: test accuracy is outside the target range; the model still beats chance by a wide margin.")
    else:
        print("The 96-98% target was defined for the 10-digit task; this multiclass result is reported as measured.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
