"""Image preprocessing and model inference for the CIFAR-10 web app.

Two interchangeable backends return the 10 class probabilities for a batch of images:

- ``TFServingBackend`` sends the images to TensorFlow Serving over its REST API.
  This is what the deployed app uses.
- ``LocalBackend`` loads the same SavedModel in-process with TensorFlow. It is a
  fallback for running the app on a machine without TensorFlow Serving.
"""
import io
import os

import numpy as np
import requests
from PIL import Image, ImageOps

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
IMAGE_SIZE = 32  # the model was trained on 32x32 CIFAR-10 images


def preprocess(file_bytes):
    """Turn an uploaded image file into a 32x32x3 float32 array with pixels in [0, 255].

    The model normalizes and upscales internally, so we only need to match the
    CIFAR-10 input format:
    1. Apply the EXIF orientation (photos taken with a phone are often stored rotated).
    2. Convert to RGB (drops the alpha channel of PNGs, converts grayscale).
    3. Center-crop to a square, because CIFAR-10 objects are centered and a direct
       resize would distort the aspect ratio.
    4. Downscale to 32x32 with an anti-aliasing filter.
    """
    image = Image.open(io.BytesIO(file_bytes))
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageOps.fit(image, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32)


class TFServingBackend:
    """Get predictions from TensorFlow Serving through its REST API."""

    name = "TensorFlow Serving"

    def __init__(self, base_url, model_name="cifar10", timeout=120):
        self.model_url = f"{base_url.rstrip('/')}/v1/models/{model_name}"
        self.timeout = timeout

    def is_ready(self):
        """True when TF Serving reports the model version as AVAILABLE."""
        try:
            status = requests.get(self.model_url, timeout=2).json()
            return any(v.get("state") == "AVAILABLE" for v in status.get("model_version_status", []))
        except (requests.RequestException, ValueError):
            return False

    def predict(self, batch):
        """Send a batch of images (N, 32, 32, 3) and return probabilities (N, 10)."""
        payload = {"signature_name": "serving_default", "instances": batch.tolist()}
        response = requests.post(f"{self.model_url}:predict", json=payload, timeout=self.timeout)
        if response.status_code != 200:
            # TF Serving explains the problem in the body, e.g. {"error": "..."}
            detail = " ".join(response.text.split())[:2000]  # one line, so log search shows it all
            raise RuntimeError(f"TF Serving returned {response.status_code}: {detail}")
        predictions = response.json()["predictions"]
        # With a single named output TF Serving returns one list per image;
        # handle the dict form too in case the signature ever gets more outputs.
        if predictions and isinstance(predictions[0], dict):
            predictions = [p["predictions"] for p in predictions]
        return np.asarray(predictions, dtype=np.float32)


class LocalBackend:
    """Run the SavedModel in-process with TensorFlow (no TF Serving needed)."""

    name = "TensorFlow (local SavedModel)"

    def __init__(self, model_dir):
        import tensorflow as tf  # imported lazily: the Docker image does not need TensorFlow

        self._tf = tf
        self._serve = tf.saved_model.load(model_dir).signatures["serving_default"]

    def is_ready(self):
        return True

    def predict(self, batch):
        outputs = self._serve(image=self._tf.constant(batch, dtype=self._tf.float32))
        return next(iter(outputs.values())).numpy()   # single output (named "output_0" by keras export)


def find_local_model_dir(models_root):
    """Return the highest numbered version folder (e.g. models/cifar10/1) or None."""
    model_root = os.path.join(models_root, "cifar10")
    if not os.path.isdir(model_root):
        return None
    versions = sorted((d for d in os.listdir(model_root) if d.isdigit()), key=int)
    return os.path.join(model_root, versions[-1]) if versions else None


def make_backend():
    """Pick the inference backend.

    - ``TF_SERVING_URL`` set (as in the Docker image): use TensorFlow Serving.
    - Otherwise: load the SavedModel from ``MODELS_DIR`` (default ``app/models``).
    """
    serving_url = os.environ.get("TF_SERVING_URL")
    if serving_url:
        return TFServingBackend(serving_url)

    models_root = os.environ.get("MODELS_DIR", os.path.join(os.path.dirname(__file__), "models"))
    model_dir = find_local_model_dir(models_root)
    if model_dir is None:
        raise RuntimeError(
            f"No SavedModel found in {models_root}/cifar10/<version>. "
            "Unzip app/cifar10_savedmodel.zip into app/models/ or set TF_SERVING_URL."
        )
    return LocalBackend(model_dir)


def format_predictions(probabilities):
    """Convert one row of 10 probabilities into a sorted list of {label, probability}."""
    order = np.argsort(probabilities)[::-1]
    return [{"label": CLASS_NAMES[i], "probability": float(probabilities[i])} for i in order]
