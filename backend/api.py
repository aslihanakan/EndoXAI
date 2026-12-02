"""EndoXAI research-prototype FastAPI application."""

import base64
import io
import logging
import math
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated

import matplotlib
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms

if __package__:
    from . import balanced, pathways, research, web
else:
    import balanced
    import pathways
    import research
    import web

LOGGER = logging.getLogger(__name__)
API_VERSION = "0.3.0"
LEGACY_VERSION = {"api": API_VERSION, "legacy_release": "0.2.0", "split": "A_v1.1", "data": "GLENDA v1.5",
                  "crop_model": "resnet18/resnet18_lr0.0001_ep20_ex1/seed42",
                  "evidence_model": "resnet18/binary/cv_fold0-4", "classes": list(balanced.CLASS_IDS)}
BALANCED_VERSION = {"api": API_VERSION, "split": "balanced_v1", "data": "GLENDA v1.5"}
DISCLAIMER = "Research prototype. Results are not intended for clinical decisions."
CAM_NOTE = "Class-score sensitivity visualization. No validated lesion segmentation or molecular-activity measurement."
MIN_BOX = 24
CROP_MARGIN = 0.25
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 24_000_000
FULL_SIZE = (224, 384)
MODELS_DIR = Path(__file__).resolve().parent / "models"
settings_path = MODELS_DIR.parent / "esikler.json"
legacy_settings = balanced.read_json(settings_path) if settings_path.is_file() else {}
LEGACY_THRESHOLDS = {"crop_low_conf": legacy_settings.get("crop_low_conf", 0.8),
                     "evidence_threshold": legacy_settings.get("evidence_threshold")}
FULL_TRANSFORM = transforms.Compose([transforms.Resize(FULL_SIZE), transforms.ToTensor(),
                                     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
LEGACY_PATHWAY = {"available": False, "level": "class", "scores": None,
                  "note": "Use the separate class-reference endpoint for pathway information."}
_legacy_lock = Lock()

app = FastAPI(title="EndoXAI Research API", version=API_VERSION,
              description="Research prototype for lesion-crop classification, legacy full-image evidence, and read-only scientific results.")
origins = [origin.strip() for origin in os.environ.get("CORS_ORIGINS", "http://localhost:3000").split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"], allow_credentials=False)
app.include_router(pathways.router)
app.include_router(research.router)
app.include_router(web.router)


def warning(code, message):
    return {"code": code, "message": message}


def error(code, message, status):
    return JSONResponse(status_code=status, content={"model_version": {"api": API_VERSION}, "input": None,
                        "prediction": None, "predictions": None, "explanation": None, "pathway": None,
                        "warnings": [], "disclaimer": DISCLAIMER, "error": warning(code, message)})


@app.exception_handler(RequestValidationError)
async def validation_error(_request, _exc):
    return error("VALIDATION_ERROR", "One or more required request fields are missing or invalid.", 422)


@app.get("/health", tags=["Service"], summary="Check API liveness without loading model weights")
def health():
    return {"status": "ok", "api": API_VERSION}


@app.get("/config", tags=["Service"], summary="Get model choices, class order and crop constraints")
def config():
    return {"model_version": LEGACY_VERSION, "modes": ["full", "crop"], "min_box_px": MIN_BOX,
            "classes": [{"id": key, "label": value} for key, value in balanced.CLASS_LABELS.items()],
            "thresholds": LEGACY_THRESHOLDS, "threshold_scope": "legacy_only", "default_model": "legacy",
            "balanced_models": [balanced.model_metadata(key, None) for key in balanced.MODEL_IDS],
            "comparison_model": "compare", "balanced_thresholds": None, "disclaimer": DISCLAIMER}


def png_base64(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def explanation(cam, image, target, box, overlay, aggregation):
    h, w = cam.shape
    result = {"method": "Grad-CAM", "target": target, "aggregation": aggregation, "note": CAM_NOTE,
              "heatmap": {"format": "png_gray8_base64", "width": w, "height": h, "crop_box": box,
                          "coordinate_space": "crop" if box else "model_input_full_image",
                          "normalization": "relative min-max within each map",
                          "data": png_base64((cam * 255).round().astype(np.uint8))},
              "overlay_png_base64": None}
    if overlay:
        colors = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
        merged = Image.blend(image.resize((w, h)), Image.fromarray(colors), 0.4)
        result["overlay_png_base64"] = png_base64(np.asarray(merged))
    return result


def crop_for_request(image, bbox):
    x, y, w, h = bbox
    if not all(math.isfinite(value) for value in bbox):
        return error("INVALID_BOX", "Box coordinates must be finite.", 422)
    if min(w, h) < MIN_BOX:
        return error("BOX_TOO_SMALL", f"Both box dimensions must be at least {MIN_BOX} pixels.", 422)
    if w > image.width or h > image.height:
        return error("INVALID_BOX", "Box dimensions must fit within the uploaded image size.", 422)
    if x + w <= 0 or y + h <= 0 or x >= image.width or y >= image.height:
        return error("BOX_OUTSIDE_IMAGE", "The box does not overlap the image.", 422)
    cx, cy = x + w / 2, y + h / 2
    half = max(w, h) * (1 + CROP_MARGIN) / 2
    box = [int(cx - half), int(cy - half), int(cx + half), int(cy + half)]
    return image.crop(tuple(box)), box


def input_metadata(image, mode, bbox, box, n_models):
    return {"mode": mode, "original_size": [image.width, image.height], "crop_box": box,
            "bbox": dict(zip(("x", "y", "w", "h"), bbox)) if bbox else None, "models_used": n_models}


def balanced_prediction(image, crop, bbox, box, model_choice, fold, target_class, overlay):
    model_ids = balanced.MODEL_IDS if model_choice == "compare" else (model_choice,)
    x = balanced.CROP_TRANSFORM(crop).unsqueeze(0)
    ensembles = {model_id: tuple(balanced.members(model_id, fold)) for model_id in model_ids}
    scores = {model_id: balanced.predict_scores(ensemble, x, model_id == "C")
              for model_id, ensemble in ensembles.items()}
    target = balanced.CLASS_IDS.index(target_class) if target_class else int(scores[model_ids[0]][0].argmax())
    heatmap_target = balanced.CLASS_IDS[target]
    output = {}
    for model_id, ensemble in ensembles.items():
        probabilities, auxiliary = scores[model_id]
        index = int(probabilities.argmax())
        label = balanced.CLASS_IDS[index]
        cam = balanced.ensemble_gradcam(ensemble, x, target)
        output[model_id] = {"model": balanced.model_metadata(model_id, fold),
                            "prediction": {"predicted_class": label, "label": balanced.CLASS_LABELS[label],
                                           "softmax_scores": dict(zip(balanced.CLASS_IDS, map(float, probabilities))),
                                           "score_kind": "uncalibrated_model_score"},
                            "explanation": explanation(cam, crop, heatmap_target, box, overlay,
                                                       "mean_of_normalized_member_maps_then_min_max"),
                            "pathway": {"class_reference": pathways.class_reference(index),
                                        "auxiliary_prediction": pathways.auxiliary_prediction(auxiliary)}}
    warnings = [warning("UNCALIBRATED_SCORE", "Softmax scores are uncalibrated model outputs."),
                warning("CROP_CLASSIFICATION_ONLY", "This classifier requires a lesion crop and does not detect lesions.")]
    warning_message = ("An all-fold ensemble can contain models trained on previously seen benchmark images." if fold is None
                       else "Held-out status depends on the supplied fold matching the original benchmark split.")
    warnings.append(warning("FOLD_SCOPE", warning_message))
    return {"model_version": BALANCED_VERSION, "mode": model_choice,
            "input": input_metadata(image, "crop", bbox, box, sum(len(ensemble) for ensemble in ensembles.values())),
            "gradcam_target_class": heatmap_target, "predictions": output, "warnings": warnings,
            "disclaimer": DISCLAIMER, "error": None}


@lru_cache(maxsize=10)
def legacy_model(mode, fold):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1 if mode == "full" else len(balanced.CLASS_IDS))
    path = (f"cv_fold{fold}.pt" if mode == "full"
            else f"cv_kirpma_resnet18_lr0.0001_ep20_ex1_s42_fold{fold}.pt")
    model.load_state_dict(torch.load(MODELS_DIR / path, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


def legacy_cam(model, x, target):
    captured = []
    hook = model.layer4.register_forward_hook(lambda _m, _i, output: captured.append(output))
    try:
        logits = model(x.detach().clone().requires_grad_(True))
        grad, = torch.autograd.grad(logits[0, target], captured[0])
    finally:
        hook.remove()
    cam = (grad.mean((2, 3), keepdim=True) * captured[0]).sum(1, keepdim=True).relu()
    cam = F.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def legacy_prediction(image, mode, crop, bbox, box, fold, overlay):
    ids = balanced.FOLDS if fold is None else (fold,)
    transform = FULL_TRANSFORM if mode == "full" else balanced.CROP_TRANSFORM
    x = transform(crop).unsqueeze(0)
    warnings = [warning("UNCALIBRATED_SCORE", "This score is an uncalibrated model output.")]
    with _legacy_lock:
        ensemble = [legacy_model(mode, k) for k in ids]
        with torch.inference_mode():
            if mode == "full":
                score = float(np.mean([member(x).sigmoid().item() for member in ensemble]))
                target = 0
                threshold = LEGACY_THRESHOLDS.get("evidence_threshold")
                low = threshold is None
                label = "undetermined" if low else "evidence_high" if score >= threshold else "evidence_low"
                title = {"undetermined": "Undetermined", "evidence_high": "High evidence score",
                         "evidence_low": "Low evidence score"}[label]
                prediction = {"probabilities": None, "evidence_score": score}
                scope = "evidence_logit"
                warnings.append(warning("TYPE_NOT_PREDICTED", "The legacy full-image model returns a binary evidence score only."))
                if low:
                    warnings.append(warning("THRESHOLD_UNSET", "No legacy evidence threshold is configured."))
            else:
                p = np.mean([member(x).softmax(1)[0].numpy() for member in ensemble], axis=0)
                target = int(p.argmax())
                label, score = balanced.CLASS_IDS[target], float(p[target])
                title = balanced.CLASS_LABELS[label]
                low = score < LEGACY_THRESHOLDS.get("crop_low_conf", 0.8)
                prediction = {"probabilities": dict(zip(balanced.CLASS_IDS, map(float, p)))}
                scope = "predicted_class"
                warnings.append(warning("TYPE_NOT_DETECTION", "The legacy crop model classifies lesion type without detecting lesions."))
                if label == "tie":
                    warnings.append(warning("DIE_LOW_PRECISION", "The legacy study found limited DIE precision."))
                if low:
                    warnings.append(warning("LOW_CONFIDENCE", "The score is below the legacy crop threshold."))
        cam = np.mean([legacy_cam(member, x, target) for member in ensemble], axis=0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    prediction.update(label=label, label_tr=title, confidence={"value": score, "kind": "uncalibrated_model_score"},
                      low_confidence=bool(low))
    return {"model_version": LEGACY_VERSION, "input": input_metadata(image, mode, bbox, box, len(ensemble)),
            "prediction": prediction, "explanation": explanation(cam, crop, scope, box, overlay,
                                                                 "mean_of_normalized_member_maps_then_min_max"),
            "pathway": LEGACY_PATHWAY, "warnings": warnings, "disclaimer": DISCLAIMER, "error": None}


def process_prediction(data, model, mode, bbox, fold, target_class, overlay, apply_exif_orientation=False):
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.width * opened.height > MAX_PIXELS:
                return error("IMAGE_TOO_LARGE", "The decoded image exceeds 24 million pixels.", 413)
            upright = ImageOps.exif_transpose(opened) if apply_exif_orientation else opened
            image = upright.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return error("IMAGE_UNREADABLE", "The upload is not a readable image.", 400)
    if mode == "crop":
        extracted = crop_for_request(image, bbox)
        if isinstance(extracted, JSONResponse):
            return extracted
        crop, box = extracted
    else:
        crop, box = image, None
    try:
        if model == "legacy":
            return legacy_prediction(image, mode, crop, bbox, box, fold, overlay)
        return balanced_prediction(image, crop, bbox, box, model, fold, target_class, overlay)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        LOGGER.exception("Model inference or artifact validation failed")
        return error("ARTIFACT_UNAVAILABLE", "A required model or reference artifact could not be used.", 503)


@app.post("/predict", tags=["Prediction"], summary="Classify a lesion crop or run legacy full-image evidence",
          responses={200: {"description": "Balanced results are keyed by variant under predictions. Legacy returns a single prediction.",
                           "content": {"application/json": {"example": {
                               "model_version": BALANCED_VERSION, "mode": "C", "gradcam_target_class": "tie",
                               "predictions": {"C": {"model": balanced.model_metadata("C", 2),
                                   "prediction": {"predicted_class": "tie", "label": "DIE",
                                                  "softmax_scores": {"peritoneum": 0.34, "ovar": 0.12, "tie": 0.54},
                                                  "score_kind": "uncalibrated_model_score"},
                                   "explanation": {"method": "Grad-CAM", "target": "tie",
                                                   "heatmap": {"format": "png_gray8_base64", "width": 224, "height": 224}},
                                   "pathway": {"class_reference": {"type": "class_level_reference_profile"},
                                               "auxiliary_prediction": {"type": "image_model_auxiliary_output"}}}},
                               "disclaimer": DISCLAIMER, "error": None}}}},
                     400: {"description": "Unreadable image"}, 413: {"description": "Image size limit exceeded"},
                     422: {"description": "Invalid model, mode, fold, box or explanation target"},
                     503: {"description": "Model or reference artifacts unavailable"}})
async def predict(
    image: Annotated[UploadFile, File(description="Image file, up to 15 MiB")],
    mode: Annotated[str | None, Form(description="crop or full; balanced models support crop only")] = None,
    x: Annotated[float | None, Form(description="Original image box left edge, px")] = None,
    y: Annotated[float | None, Form(description="Original image box top edge, px")] = None,
    w: Annotated[float | None, Form(description="Original image box width, px")] = None,
    h: Annotated[float | None, Form(description="Original image box height, px")] = None,
    fold: Annotated[int | None, Form(description="Optional fold 0–4, applied to all selected seeds")] = None,
    overlay: Annotated[bool, Form(description="Include a color PNG overlay")] = False,
    model: Annotated[str, Form(description="legacy, A_gpu, C, or compare")] = "legacy",
    target_class: Annotated[str | None, Form(description="Explicit balanced Grad-CAM target: peritoneum, ovar or tie")] = None,
    apply_exif_orientation: Annotated[bool, Form(description="Use the upright EXIF orientation for image and box coordinates")] = False,
):
    """For compare mode both models explain the same crop and same class logit."""
    if model not in ("legacy", "compare", *balanced.MODEL_IDS):
        return error("INVALID_MODEL", "Use legacy, A_gpu, C, or compare.", 422)
    has_box = None not in (x, y, w, h)
    mode = mode or ("crop" if has_box or model != "legacy" else "full")
    if mode not in ("crop", "full"):
        return error("INVALID_MODE", "Use crop or full.", 422)
    if model != "legacy" and mode != "crop":
        return error("MODEL_REQUIRES_CROP", "The balanced_v1 classifiers require crop mode and a lesion box.", 422)
    if mode == "crop" and not has_box:
        return error("BOX_REQUIRED", "Crop mode requires x, y, w and h.", 422)
    if fold is not None and fold not in balanced.FOLDS:
        return error("INVALID_FOLD", "Fold must be an integer from 0 to 4.", 422)
    if target_class is not None and (model == "legacy" or target_class not in balanced.CLASS_IDS):
        return error("INVALID_TARGET", "Choose peritoneum, ovar, or tie on a balanced model.", 422)
    data = await image.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return error("IMAGE_TOO_LARGE", "The upload exceeds 15 MiB.", 413)
    bbox = (x, y, w, h) if mode == "crop" else None
    return await run_in_threadpool(process_prediction, data, model, mode, bbox, fold, target_class, overlay, apply_exif_orientation)
