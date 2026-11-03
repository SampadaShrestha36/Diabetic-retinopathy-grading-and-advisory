"""
Inference service used by the Django upload view.

Mirrors app.py's predict() pipeline (preprocess_image -> get_eval_transforms
-> predict_many_times/summarize -> GradCAM -> review-flag logic) without any
Gradio dependency. The ML modules (model.py, dataset.py, preprocessing.py,
grad_cam.py, uncertainty.py) are imported as-is from the repo root, never
copied.

The model, Grad-CAM explainer and uncertainty threshold are loaded lazily on
the first call to run_inference() and then reused for the life of the
process (not reloaded per request, not loaded at import time).
"""

import base64
import json
import threading

import cv2
import numpy as np
import torch
from django.conf import settings

from dataset import IMAGENET_MEAN, IMAGENET_STD, get_eval_transforms
from grad_cam import GradCAM
from model import build_model
from preprocessing import preprocess_image
from uncertainty import predict_many_times, summarize

DROPOUT_P = 0.3                  # must match DROPOUT_P in train.py
NUM_PASSES = 30                  # how many times each image is shown to the model
USE_BEN_GRAHAM = False           # True only if trained with --ben_graham

GRADE_NAMES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_lock = threading.Lock()
_inference_lock = threading.Lock()
_state = {
    "model": None,
    "transform": None,
    "explainer": None,
    "threshold": None,
    "loaded": False,
}


class ImageQualityError(Exception):
    """Raised when preprocess_image() rejects an image as unreadable or too low quality."""


def _load_review_threshold():
    path = settings.UNCERTAINTY_THRESHOLDS_PATH
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f).get("resnet50")


def _ensure_loaded():
    if _state["loaded"]:
        return
    with _lock:
        if _state["loaded"]:
            return

        model = build_model(num_classes=5, pretrained=False, dropout_p=DROPOUT_P)
        model.load_state_dict(torch.load(settings.MODEL_CHECKPOINT_PATH, map_location=device))
        model.to(device)
        model.eval()

        _state["model"] = model
        _state["transform"] = get_eval_transforms()
        _state["explainer"] = GradCAM(model, model.layer4[-1])
        _state["threshold"] = _load_review_threshold()
        _state["loaded"] = True


def _denormalize(image_tensor):
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(image * std + mean, 0, 1)


def _make_gradcam_overlay_base64(image_tensor, cam):
    image = _denormalize(image_tensor[0])
    image_uint8 = (image * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_uint8, 0.55, heatmap, 0.45, 0)

    ok, buffer = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to encode Grad-CAM overlay")
    return base64.b64encode(buffer).decode("ascii")


def _make_base_base64(image_tensor):
    """The model-input image exactly as it is blended into the Grad-CAM overlay (before blending)."""
    image_uint8 = (_denormalize(image_tensor[0]) * 255).astype(np.uint8)
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to encode model-input image")
    return base64.b64encode(buffer).decode("ascii")


def run_inference(image_path):
    """
    Runs the full predict() pipeline on one image and returns a dict:
    grade, grade_name, confidence, uncertainty, spread, review_flag,
    uncertainty_status, class_probs, overlay_base64, base_b64 (the model-input
    image the overlay was built on).

    Raises ImageQualityError if the image fails preprocess_image()'s
    quality check.

    Only one run executes at a time: the model is shared, MC dropout toggles
    its mode, and GradCAM keeps activations/gradients on the explainer.
    """
    _ensure_loaded()
    with _inference_lock:
        return _run_inference_locked(image_path)


def _run_inference_locked(image_path):
    _ensure_loaded()
    model = _state["model"]
    transform = _state["transform"]
    explainer = _state["explainer"]
    review_threshold = _state["threshold"]

    image = preprocess_image(image_path, size=224, use_ben_graham=USE_BEN_GRAHAM)
    if image is None:
        raise ImageQualityError("Image failed quality checks (unreadable or too low quality).")

    image_tensor = transform(image).unsqueeze(0).to(device)

    # 1) Show the image to the model many times with dropout ON
    result = summarize(predict_many_times(model, image_tensor, NUM_PASSES))
    predicted_class = int(result["predicted"][0])
    confidence = float(result["confidence"][0])
    uncertainty = float(result["uncertainty"][0])
    spread = float(result["spread"][0])

    # 2) Grad-CAM for the predicted grade (dropout is OFF again here)
    cam, _ = explainer(image_tensor, class_index=predicted_class)
    overlay_base64 = _make_gradcam_overlay_base64(image_tensor, cam)

    # 3) Flag the image if the model is unusually unsure
    if review_threshold is None:
        flag = "not available yet (run test_uncertainty.py first)"
        uncertainty_status = "UNKNOWN"
    elif uncertainty >= review_threshold:
        flag = "HIGH UNCERTAINTY - please have this image checked by a doctor"
        uncertainty_status = "HIGH"
    else:
        flag = "none"
        uncertainty_status = "LOW"

    class_probs = {GRADE_NAMES[i]: float(result["mean_probs"][0][i]) for i in range(5)}

    return {
        "grade": predicted_class,
        "grade_name": GRADE_NAMES[predicted_class],
        "confidence": confidence,
        "uncertainty": uncertainty,
        "spread": spread,
        "review_flag": flag,
        "uncertainty_status": uncertainty_status,
        "class_probs": class_probs,
        "overlay_base64": overlay_base64,
        "base_b64": _make_base_base64(image_tensor),
    }
