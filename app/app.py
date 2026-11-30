"""Flask web app: upload one or more images and get CIFAR-10 predictions with probabilities.

Routes
- ``GET  /``             upload page
- ``POST /predict``      classify the uploaded images and show the results page
- ``GET  /samples``      classify the sample images from the ``test_images`` folder
- ``POST /api/predict``  same as /predict, but returns JSON (for scripts and testing)
- ``GET  /health``       backend status

Run locally (without TF Serving):
    pip install -r app/requirements.txt tensorflow
    unzip app/cifar10_savedmodel.zip -d app/models
    python app/app.py
"""
import base64
import glob
import logging
import os

import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, url_for
from PIL import UnidentifiedImageError

from model_client import CLASS_NAMES, format_predictions, make_backend, preprocess

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "gif"}
MAX_FILES = 20
LOW_CONFIDENCE = 0.5  # below this, the page warns that the model is unsure

SAMPLES_DIR = os.environ.get(
    "SAMPLES_DIR", os.path.join(os.path.dirname(__file__), "..", "test_images")
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cifar10-app")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB per request
backend = make_backend()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def classify(files):
    """Preprocess and classify a list of (filename, bytes) in a single batch request.

    Returns (results, errors): one result dict per valid image, and a message for
    every file that could not be read.
    """
    results, errors, images, kept = [], [], [], []
    for filename, data in files[:MAX_FILES]:
        if not allowed_file(filename):
            errors.append(f"{filename}: unsupported file type")
            continue
        try:
            images.append(preprocess(data))
            kept.append((filename, data))
        except (UnidentifiedImageError, OSError):
            errors.append(f"{filename}: not a valid image")
    if len(files) > MAX_FILES:
        errors.append(f"Only the first {MAX_FILES} files were processed")

    if images:
        try:
            probabilities = backend.predict(np.stack(images))
        except Exception as exc:  # model server down, timeout, unexpected response...
            log.exception("Prediction failed for %d image(s) with backend %s", len(images), backend.name)
            errors.append("The model server did not answer. If the app was asleep it may still be "
                          "starting: please try again in a minute.")
            errors.append(f"Technical details: {str(exc)[:600]}")
            return results, errors
        log.info("Classified %d image(s)", len(images))
        for (filename, data), probs in zip(kept, probabilities):
            ranking = format_predictions(probs)
            results.append({
                "filename": filename,
                "prediction": ranking[0]["label"],
                "confidence": ranking[0]["probability"],
                "low_confidence": ranking[0]["probability"] < LOW_CONFIDENCE,
                "probabilities": ranking,
                "image_data": base64.b64encode(data).decode("ascii"),
            })
    return results, errors


def uploaded_files():
    return [(f.filename, f.read()) for f in request.files.getlist("images") if f and f.filename]


@app.get("/")
def index():
    return render_template("index.html", classes=CLASS_NAMES, backend=backend.name,
                           has_samples=bool(sample_paths()))


@app.post("/predict")
def predict():
    files = uploaded_files()
    if not files:
        return redirect(url_for("index"))
    results, errors = classify(files)
    return render_template("index.html", classes=CLASS_NAMES, backend=backend.name,
                           has_samples=bool(sample_paths()), results=results, errors=errors)


def sample_paths():
    return sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.png")))


@app.get("/samples")
def samples():
    files = []
    for path in sample_paths():
        with open(path, "rb") as f:
            files.append((os.path.basename(path), f.read()))
    results, errors = classify(files)
    return render_template("index.html", classes=CLASS_NAMES, backend=backend.name,
                           has_samples=True, results=results, errors=errors, from_samples=True)


@app.post("/api/predict")
def api_predict():
    results, errors = classify(uploaded_files())
    for r in results:
        r.pop("image_data")
    return jsonify({"backend": backend.name, "results": results, "errors": errors})


@app.get("/health")
def health():
    ready = backend.is_ready()
    return jsonify({"backend": backend.name, "ready": ready}), (200 if ready else 503)


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", classes=CLASS_NAMES, backend=backend.name,
                           has_samples=bool(sample_paths()),
                           errors=["Upload too large: the limit is 50 MB per request"]), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
