# Handwritten Character Recognition

Draw or upload a handwritten character and get a prediction from a model
trained on MNIST digits and EMNIST letters.

The model recognises **36 classes: digits `0-9` and uppercase letters `A-Z`**.
EMNIST Letters merges uppercase and lowercase handwriting into one class per
letter, so the output is always uppercase.

## Results (measured on this machine):

<!-- METRICS -->

## Project structure

```
image_features.py     preprocessing (polarity, transparency, centring) + HOG/zone features
data_loader.py        MNIST download/IDX loading, optional EMNIST letters
train.py              CV model selection, final fit, artifact + metrics export
backend/app.py        FastAPI service (/health, /info, /predict)
frontend/             React + Vite drawing/upload UI
tests/                pytest suite
models/               model.joblib, metrics.json, test-split sample PNGs
data/raw/             datasets (gitignored; MNIST downloads automatically)
```

## Setup

Python 3.14.5 and Node 26 were used. From the repository root:

```powershell
py -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes the runtime requirements plus pytest and httpx.

## 1. Train

Digits only (10 classes):

```powershell
py train.py
```

Digits + letters (36 classes, the committed model):

```powershell
py train.py --include-letters
```

MNIST is downloaded to `data/raw/mnist.npz` automatically (about 11 MB). The
letters model additionally needs these four EMNIST Letters IDX files in
`data/raw/`:

```
emnist-letters-train-images-idx3-ubyte.gz
emnist-letters-train-labels-idx1-ubyte.gz
emnist-letters-test-images-idx3-ubyte.gz
emnist-letters-test-labels-idx1-ubyte.gz
```

They are available from the official NIST EMNIST download (`gzip.zip`) or the
mirror used here: https://huggingface.co/datasets/Royc30ne/emnist-letters. The
data files are not committed.

Artifacts are written to `models/` and checked against GitHub's 100 MB file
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

Then open http://127.0.0.1:5173, draw a character (or upload an image) and press
**Predict**.

## 4. Tests

```powershell
py -m pytest -q
```

Covers image preprocessing (blank input, inverted colors, transparent PNG,
feature shape), dataset mode and six samples, EMNIST IDX parsing and 36-class
merging, fold-only augmentation, SVC calibration, artifact loading/prediction,
and every backend endpoint including blank, corrupt, empty, missing and
oversized files.

## API

`GET /health` returns `{"status": "ok"}`.

`GET /info` returns the model name, classes, and held-out metrics.

`POST /predict` accepts multipart form data with a `file` field:

```powershell
curl.exe -s -F "file=@models/samples/test_13335_trueE_predE.png" http://127.0.0.1:8001/predict
```

Response (probabilities truncated for readability):

```json
{
  "label": "A",
  "confidence": 0.999,
  "probabilities": {"0": 0.0, "A": 0.999, "...": 0.0},
  "model": "mlp"
}
```

Errors: `400` for blank, empty or undecodable images, `413` above 5 MB, `422`
when the file field is missing.

## How it works

1. **Preprocessing** (`image_features.py`): an uploaded image is converted to
   grayscale with transparency flattened onto white, inverted when the
   background is light, cropped to the ink, resized to fit a 20x20 box inside a
   28x28 canvas, and centred by centre of mass. The same preprocessing is
   applied when training, so train and serve stay consistent.
2. **Features**: 4x4-cell HOG with 9 unsigned orientation bins (144 values)
   plus 7x7 zone means (49 values) = 193 features.
3. **Models**: logistic regression and an MLP (256 hidden units,
   `early_stopping=False`), each scaled inside its fold. For the 10-digit task
   an RBF SVC is also a candidate; for 36 classes it is excluded because its
   one-vs-one support-vector artifact would be gigabytes, far above the 100 MB
   limit. `SVC(probability=True)` is deprecated in scikit-learn 1.10, so an SVC
   winner would be calibrated with `CalibratedClassifierCV`.

Model selection uses macro-F1 from cross-validation on the **training split
only**; the test split is evaluated once for reporting. Augmentation (random
+/-2 px shifts) is applied to each CV training fold only, never to the
validation fold. The final model is trained on all training images.

## Limitations

<!-- LIMITATIONS -->
