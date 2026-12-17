# Handwritten Digit Recognition

Draw or upload a handwritten digit and get a prediction from a model trained on
MNIST.

> **Digits only.** This model recognises handwritten digits `0-9`. MNIST has no
> letters; supporting letters requires EMNIST data in `data/raw/` and a retrain
> with `py train.py --include-letters`.

## Results (measured on this machine)

| Metric | Value |
| --- | --- |
| Model selected by CV macro-F1 | MLP (256 hidden units) |
| CV macro-F1 (8,000-sample stratified subset, 3 folds) | MLP **0.9692** +/- 0.0011, SVC 0.9687 +/- 0.0012, logistic regression 0.9497 +/- 0.0037 |
| Held-out test accuracy (10,000 images) | **98.62%** |
| Held-out test macro-F1 | **0.9861** |
| Total `train.py` time (cold feature cache) | **318.7 s** |
| Final fit time | 115.4 s |
| Committed artifact size | 0.74 MB compressed |

The **90-second training target was missed** (318.7 s). The **96-98% accuracy
target** was slightly exceeded (98.62%). These are reported as measured, not as
promises.

Model selection uses macro-F1 from cross-validation on the **training split
only**; the test split is evaluated once for reporting. Augmentation (random
+/-2 px shifts) is applied to each CV training fold only, never to the
validation fold. The final model is trained on all 60,000 training images.

## Project structure

```
image_features.py     preprocessing (polarity, transparency, centring) + HOG/zone features
data_loader.py        MNIST download/IDX loading, optional EMNIST letters
train.py              CV model selection, final fit, artifact + metrics export
backend/app.py        FastAPI service (/health, /info, /predict)
frontend/             React + Vite drawing/upload UI
tests/                pytest suite
models/               model.joblib (0.74 MB), metrics.json, test-split sample PNGs
data/raw/             datasets (gitignored; MNIST downloads automatically)
```

## Setup

Python 3.14.5 and Node 26 were used. From the repository root:

```powershell
py -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes the runtime requirements plus pytest and httpx.

## 1. Train

```powershell
py train.py
```

MNIST is downloaded to `data/raw/mnist.npz` on first run (about 11 MB). To add
letters, put the EMNIST letter IDX files listed in `data_loader.py` in
`data/raw/` and run:

```powershell
py train.py --include-letters
```

Artifacts are written to `models/` and are checked against GitHub's 100 MB file
limit. Features are cached under `data/cache/`.

## 2. Run the backend

```powershell
py -m uvicorn backend.app:app --host 127.0.0.1 --port 8001
```

## 3. Run the frontend

The Vite dev server proxies `/api` to `http://127.0.0.1:8001`.

```powershell
cd frontend; npm install; npm run dev
```

Then open http://127.0.0.1:5173, draw a digit (or upload an image) and press
**Predict**.

## 4. Tests

```powershell
py -m pytest -q
```

Covers image preprocessing (blank input, inverted colors, transparent PNG,
feature shape), dataset mode and six samples, artifact loading/prediction, and
every backend endpoint including blank, corrupt, empty, missing and oversized
files.

## API

`GET /health` returns `{"status": "ok"}`.

`GET /info` returns the model name, classes, and held-out metrics.

`POST /predict` accepts multipart form data with a `file` field:

```powershell
curl.exe -s -F "file=@models/samples/test_00859_true7_pred7.png" http://127.0.0.1:8001/predict
```

Response (probabilities rounded for readability):

```json
{
  "label": "7",
  "confidence": 0.999996,
  "probabilities": {"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": 0.0, "6": 0.0, "7": 0.999996, "8": 0.0, "9": 0.000004},
  "model": "mlp"
}
```

Errors: `400` for blank, empty or undecodable images, `413` above 5 MB, `422`
when the file field is missing.

## How it works

1. **Preprocessing** (`image_features.py`): an uploaded image is converted to
   grayscale with transparency flattened onto white, inverted when the
   background is light, cropped to the ink, resized to fit a 20x20 box inside a
   28x28 canvas, and centred by centre of mass.
2. **Features**: 4x4-cell HOG with 9 unsigned orientation bins (144 values)
   plus 7x7 zone means (49 values) = 193 features.
3. **Models**: logistic regression, MLP (256 hidden units,
   `early_stopping=False`), and RBF SVC, each scaled inside its fold.
   `SVC(probability=True)` is deprecated in scikit-learn 1.10, so if SVC ever
   wins CV it is calibrated with `CalibratedClassifierCV`.

## Limitations

- The shipped model is digits `0-9` only. The EMNIST letters loader is verified
  against the real EMNIST letters IDX files (not committed) and synthetic IDX
  tests; a letters model was not trained for this release.
- CV uses 8,000 of 60,000 training images for speed; the final fit uses all
  60,000. Full-data CV was not run: measured fold times project to roughly
  1.5-2 hours, mostly SVC. Raise it with `py train.py --cv-samples N`.
- The 90-second training target was missed (318.7 s).
- Verified on Windows (win32) with Python 3.14.5: the CLI, tests, both servers,
  uploads through the Vite proxy, and drawing + prediction in Chromium via the
  in-app browser.
