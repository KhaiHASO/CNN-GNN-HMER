from __future__ import annotations

import os
import time
from pathlib import Path
from uuid import uuid4

import requests

from .latex_tools import clean_latex, validate_latex_basic
from .models import ExpressionBox, now_iso
from .services import static_to_path


MODEL_LABELS = {
    "m4": "M4 · GAT 1L-4H",
    "m3": "M3 · PE sau GAT",
    "m5": "M5 · GAT 2L-8H",
}


class RecognitionError(RuntimeError):
    pass


def model_server_base_url() -> str:
    url = os.getenv("M4_API_URL", "http://127.0.0.1:7860/recognize")
    return url.rsplit("/recognize", 1)[0] if "/recognize" in url else url.rstrip("/")


def fetch_model_health() -> dict:
    base = model_server_base_url()
    try:
        resp = requests.get(f"{base}/health", timeout=3.0)
        resp.raise_for_status()
        data = resp.json()
        return {"online": bool(data.get("ok")), **data}
    except Exception as exc:
        return {
            "online": False,
            "ok": False,
            "error": str(exc),
            "default_model": "m4",
            "loaded_models": [],
            "available_models": [],
            "device": "offline",
        }


class M4Recognizer:
    def recognize(self, image_path: str, model_key: str = "m4") -> dict:
        raise NotImplementedError


class LocalHttpM4Recognizer(M4Recognizer):
    def __init__(self) -> None:
        self.url = os.getenv("M4_API_URL", "http://127.0.0.1:7860/recognize")
        self.timeout = float(os.getenv("M4_TIMEOUT_SECONDS", "120"))
        self.field = os.getenv("M4_IMAGE_FIELD", "image")

    def recognize(self, image_path: str, model_key: str = "m4") -> dict:
        with open(image_path, "rb") as handle:
            response = requests.post(
                self.url,
                files={self.field: (Path(image_path).name, handle, "image/png")},
                data={"model": model_key},
                timeout=self.timeout,
            )
        response.raise_for_status()
        payload = response.json()
        latex = payload.get("latex") or payload.get("pred") or payload.get("prediction")
        if not latex:
            raise RecognitionError(f"{model_key.upper()} không trả về chuỗi LaTeX")
        confidence = payload.get("confidence")
        return {
            "latex": latex,
            "confidence": confidence if isinstance(confidence, (int, float)) else None,
            "score": payload.get("score"),
            "elapsed_ms": payload.get("elapsed_ms"),
            "model_key": payload.get("model_key", model_key),
            "model_label": payload.get("model_label", MODEL_LABELS.get(model_key, model_key.upper())),
            "token_count": payload.get("token_count"),
        }


class MockM4Recognizer(M4Recognizer):
    def recognize(self, image_path: str, model_key: str = "m4") -> dict:
        return {
            "latex": r"(a+b)^2=a^2+2ab+b^2",
            "confidence": 0.99,
            "elapsed_ms": 120,
            "model_key": model_key,
            "model_label": MODEL_LABELS.get(model_key, model_key.upper()),
        }


def recognizer_from_env() -> M4Recognizer:
    backend = os.getenv("M4_BACKEND", "local_http").lower()
    if backend == "local_http":
        return LocalHttpM4Recognizer()
    if backend == "mock":
        return MockM4Recognizer()
    raise RecognitionError(f"M4_BACKEND không hỗ trợ: {backend}")


def recognize_image_direct(image_path: Path, model_key: str = "m4") -> dict:
    """Nhận dạng trực tiếp một file ảnh chuẩn CROHME với model chỉ định (dùng cho Compare M4 vs M3)."""
    key = (model_key or "m4").strip().lower()
    started = time.perf_counter()
    try:
        res = recognizer_from_env().recognize(str(image_path), model_key=key)
        raw = res["latex"]
        clean = clean_latex(raw)
        validation = validate_latex_basic(clean)
        elapsed_ms = res.get("elapsed_ms") or int((time.perf_counter() - started) * 1000)
        return {
            "model_key": res.get("model_key", key),
            "model_label": res.get("model_label", MODEL_LABELS.get(key, key.upper())),
            "latex_raw": raw,
            "latex_clean": clean,
            "confidence": res.get("confidence"),
            "score": res.get("score"),
            "elapsed_ms": int(elapsed_ms),
            "status": "ok" if validation.ok else "syntax_error",
            "error": validation.error,
        }
    except Exception as exc:
        return {
            "model_key": key,
            "model_label": MODEL_LABELS.get(key, key.upper()),
            "latex_raw": "",
            "latex_clean": "",
            "confidence": None,
            "score": None,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "status": "model_error",
            "error": str(exc),
        }


def run_recognition(expr: ExpressionBox, model_key: str = "m4") -> ExpressionBox:
    key = (model_key or "m4").strip().lower()
    model_name = key.upper()
    if expr.status in ("rejected", "noise") or expr.candidateType == "noise":
        expr.latexStatus = "model_error"
        expr.recognitionHistory.append(
            {
                "run_id": f"run_{uuid4().hex[:8]}",
                "model_name": model_name,
                "model_key": key,
                "input_image_path": expr.normalizedUrl,
                "latex_raw": "",
                "status": "model_error",
                "error": "Bbox đang bị đánh dấu nhiễu/loại bỏ. Hãy duyệt hoặc chỉnh lại bbox trước khi nhận dạng.",
                "created_at": now_iso(),
            }
        )
        return expr
    if not expr.normalizedUrl:
        raise RecognitionError("Expression chưa có normalized_crohme.png")
    image_path = static_to_path(expr.normalizedUrl)
    if not image_path.exists():
        raise RecognitionError("Không tìm thấy normalized image")

    started = time.perf_counter()
    expr.latexStatus = "running"
    res = recognize_image_direct(image_path, model_key=key)
    elapsed_ms = res.get("elapsed_ms") or int((time.perf_counter() - started) * 1000)

    if res["status"] != "model_error":
        expr.latexRaw = res["latex_raw"]
        expr.latexClean = res["latex_clean"]
        expr.latexConfidence = res["confidence"]
        expr.latexModel = res["model_key"]
        expr.latexElapsedMs = elapsed_ms
        expr.latexStatus = res["status"]
    else:
        expr.latexStatus = "model_error"
        expr.latexModel = key
        expr.latexElapsedMs = elapsed_ms

    expr.recognitionHistory.append(
        {
            "run_id": f"run_{uuid4().hex[:8]}",
            "model_name": model_name,
            "model_key": res["model_key"],
            "model_label": res["model_label"],
            "input_image_path": str(image_path),
            "latex_raw": res["latex_raw"],
            "latex_clean": res["latex_clean"],
            "confidence": res["confidence"],
            "status": res["status"],
            "error": res["error"],
            "created_at": now_iso(),
            "elapsed_ms": elapsed_ms,
        }
    )
    expr.updatedAt = now_iso()
    return expr
