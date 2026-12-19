from __future__ import annotations

import json
import io
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.models import MODEL_SPECS, model_parameter_count, predict_image

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static"
MAX_IMAGE_BYTES = 12 * 1024 * 1024

app = FastAPI(title="Handwritten Digit Recognition — Model Comparison")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _read_json(relative_path: str | None) -> dict[str, Any]:
    if not relative_path:
        return {}
    path = ROOT / relative_path
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _metric_value(data: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = data.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _percentage_metric(data: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    value = _metric_value(data, keys)
    if value is None:
        return None
    return value / 100 if value > 1 else value


def _read_classification_report(relative_path: str | None) -> list[dict[str, Any]]:
    if not relative_path:
        return []
    path = ROOT / relative_path
    if not path.is_file():
        return []
    class_metrics = []
    pattern = re.compile(r"^\s*([0-9])\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$")
    with path.open(encoding="utf-8") as file:
        for line in file:
            match = pattern.match(line)
            if match:
                label, precision, recall, f1_score, support = match.groups()
                class_metrics.append(
                    {
                        "digit": int(label),
                        "precision": float(precision),
                        "recall": float(recall),
                        "f1": float(f1_score),
                        "support": int(support),
                    }
                )
    return class_metrics


def _model_metadata(spec: dict[str, Any]) -> dict[str, Any]:
    data = _read_json(spec.get("metrics_file"))
    checkpoint = ROOT / spec["checkpoint"]
    metrics = {
        "overall_accuracy": _percentage_metric(data, ("test_accuracy", "test_acc", "Overall_Accuracy_%")),
        "nmnist_accuracy": _percentage_metric(data, ("accuracy_nmnist", "test_acc_nmnist", "NMNIST_Accuracy_%")),
        "svhn_accuracy": _percentage_metric(data, ("accuracy_svhn", "test_acc_svhn", "SVHN_Accuracy_%")),
        "precision_macro": _percentage_metric(data, ("precision_macro", "test_precision_macro", "Macro_Precision_%")),
        "recall_macro": _percentage_metric(data, ("recall_macro", "test_recall_macro", "Macro_Recall_%")),
        "macro_f1": _percentage_metric(data, ("f1_macro", "test_f1_macro", "Macro_F1_%")),
        "training_time_sec": _metric_value(data, ("train_time_sec", "train_time_s", "Training_Time_sec")),
        "inference_time_ms": _metric_value(data, ("inference_ms_per_image", "inference_ms_per_image", "Inference_Time_ms_per_img")),
        "model_size_mb": _metric_value(data, ("model_size_mb", "model_size_MB", "Model_Size_MB")),
        "params_million": _metric_value(data, ("params_million", "params_M", "Params_M")),
    }
    if metrics["params_million"] is None and checkpoint.is_file():
        metrics["params_million"] = model_parameter_count(spec["architecture"]) / 1_000_000
    if checkpoint.is_file() and metrics["model_size_mb"] is None:
        metrics["model_size_mb"] = checkpoint.stat().st_size / (1024 * 1024)
    confusion_paths = spec.get("confusion_matrices", {})
    if not confusion_paths and spec.get("confusion_matrix"):
        confusion_paths = {"all": spec["confusion_matrix"]}
    confusion_urls = {
        domain: f"/api/confusion/{spec['id']}?domain={domain}"
        for domain, path in confusion_paths.items()
        if (ROOT / path).is_file()
    }
    return {
        "id": spec["id"],
        "name": spec["name"],
        "available": checkpoint.is_file(),
        "metrics": metrics,
        "per_class_metrics": _read_classification_report(spec.get("classification_report")),
        "confusion_matrices": confusion_urls,
        "confusion_matrix_url": confusion_urls.get("all") or next(iter(confusion_urls.values()), None),
    }


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/models")
def models() -> dict[str, Any]:
    return {"models": [_model_metadata(spec) for spec in MODEL_SPECS]}


@app.get("/api/confusion/{model_id}")
def confusion_matrix(model_id: str, domain: str = "all") -> FileResponse:
    spec = next((item for item in MODEL_SPECS if item["id"] == model_id), None)
    if spec is None:
        raise HTTPException(status_code=404, detail="Unknown model.")
    confusion_paths = spec.get("confusion_matrices", {})
    if not confusion_paths and spec.get("confusion_matrix"):
        confusion_paths = {"all": spec["confusion_matrix"]}
    image_path = confusion_paths.get(domain)
    if not image_path or not (ROOT / image_path).is_file():
        raise HTTPException(status_code=404, detail="No confusion matrix was provided for this model and domain.")
    return FileResponse(ROOT / image_path, media_type="image/png")


@app.post("/api/predict")
async def predict(
    image: UploadFile = File(...),
    model: str = Form("all"),
) -> dict[str, Any]:
    if model != "all" and model not in {spec["id"] for spec in MODEL_SPECS}:
        raise HTTPException(status_code=422, detail="Select a known model.")
    if image.content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(status_code=415, detail="Upload a PNG or JPG image.")

    contents = await image.read(MAX_IMAGE_BYTES + 1)
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be smaller than 12 MB.")
    try:
        with Image.open(io.BytesIO(contents)) as source:
            source.verify()
        with Image.open(io.BytesIO(contents)) as source:
            source.load()
            rgb_image = source.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PNG or JPG image.") from error

    chosen = [spec for spec in MODEL_SPECS if model == "all" or spec["id"] == model]
    missing = [spec["name"] for spec in chosen if not (ROOT / spec["checkpoint"]).is_file()]
    if missing:
        raise HTTPException(status_code=503, detail=f"Checkpoint not found for: {', '.join(missing)}")
    results = await run_in_threadpool(predict_image, rgb_image, chosen)
    return {"results": results}
