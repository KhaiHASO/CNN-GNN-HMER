from __future__ import annotations

import math
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
TAMER_ROOT = ROOT / "chuyende_tamer_temp" / "1-cnn-gnn"
KETQUA_ROOT = ROOT / "chuyende_tamer_temp" / "KetQua"
CROHME_ZIP = ROOT / "chuyende_tamer_temp" / "data" / "CROHME.zip"
DEFAULT_DATA = TAMER_ROOT / "data" / "crohme"
FALLBACK_DICT = ROOT / "App" / "backend" / "data" / "dictionary.txt"

MODEL_REGISTRY: Dict[str, dict] = {
    "m4": {
        "key": "m4",
        "label": "M4 · GAT 1L-4H (MED 2,06)",
        "short": "M4",
        "desc": "Mô hình mặc định — MED thấp nhất (2,06), nhận dạng chính xác & ổn định",
        "ckpt": KETQUA_ROOT / "4_Coord_Aware_GAT_1L_4H" / "checkpoints" / "best_model.ckpt",
        "allowed_missing_suffixes": (),
    },
    "m3": {
        "key": "m3",
        "label": "M3 · PE sau GAT (Mô hình chính)",
        "short": "M3",
        "desc": "Mô hình chính trong luận văn — đặt PE sau GAT 2L-8H",
        "ckpt": KETQUA_ROOT / "3_Corrected_GNN_PE_After" / "checkpoints" / "best_model.ckpt",
        "allowed_missing_suffixes": (".rel_bias",),
    },
    "m5": {
        "key": "m5",
        "label": "M5 · Coord-Aware GAT 2L-8H",
        "short": "M5",
        "desc": "Mô hình đối chứng 2 lớp 8 head (minh họa over-smoothing)",
        "ckpt": KETQUA_ROOT / "5_Coord_Aware_GAT_2L_8H" / "checkpoints" / "best_model.ckpt",
        "allowed_missing_suffixes": (),
    },
}

DEFAULT_MODEL_KEY = os.getenv("DEFAULT_MODEL_KEY", "m4").lower()
if DEFAULT_MODEL_KEY not in MODEL_REGISTRY:
    DEFAULT_MODEL_KEY = "m4"

if str(TAMER_ROOT) not in sys.path:
    sys.path.insert(0, str(TAMER_ROOT))

try:
    import torch
    from tamer.datamodule import vocab
    from tamer.datamodule.transforms import ScaleToLimitRange
    from tamer.lit_tamer import LitTAMER
except Exception as exc:  # pragma: no cover - surfaced at startup/request time
    torch = None
    vocab = None
    ScaleToLimitRange = None
    LitTAMER = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


app = FastAPI(title="CNN-GNN-HMER Real Checkpoint Server")
LOADED_MODELS: Dict[str, Tuple[object, dict]] = {}
VOCAB_INITIALIZED = False
DEVICE = None


def ensure_dictionary_path() -> Path:
    data_dir = Path(os.getenv("M4_CROHME_DATA_DIR", str(DEFAULT_DATA)))
    dict_path = data_dir / "dictionary.txt"
    if dict_path.exists():
        return dict_path
    if FALLBACK_DICT.exists():
        return FALLBACK_DICT
    if CROHME_ZIP.exists():
        FALLBACK_DICT.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(CROHME_ZIP, "r") as zf:
            for member in zf.namelist():
                if member.endswith("dictionary.txt"):
                    FALLBACK_DICT.write_bytes(zf.read(member))
                    return FALLBACK_DICT
    raise FileNotFoundError(f"Không tìm thấy dictionary CROHME tại {dict_path} hoặc trong {CROHME_ZIP}")


def ensure_vocab_and_device():
    global VOCAB_INITIALIZED, DEVICE
    if IMPORT_ERROR is not None:
        raise RuntimeError(f"Thiếu dependency để chạy model thật: {IMPORT_ERROR}")
    if not VOCAB_INITIALIZED:
        dict_path = ensure_dictionary_path()
        vocab.init(str(dict_path))
        VOCAB_INITIALIZED = True
    if DEVICE is None:
        force_cpu = os.getenv("M4_FORCE_CPU", "1") == "1"
        if not force_cpu and torch.cuda.is_available():
            DEVICE = torch.device("cuda")
        else:
            # Trên Apple Silicon, CPU ổn định và nhanh hơn MPS cho autoregressive beam search batch=1.
            DEVICE = torch.device("cpu")
    return DEVICE


def resolve_ckpt_path(model_key: str) -> Path:
    if model_key == DEFAULT_MODEL_KEY and os.getenv("M4_CKPT_PATH"):
        return Path(os.environ["M4_CKPT_PATH"])
    return MODEL_REGISTRY[model_key]["ckpt"]


def load_model(model_key: str = DEFAULT_MODEL_KEY):
    key = (model_key or DEFAULT_MODEL_KEY).strip().lower()
    if key not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=400,
            detail=f"Model không hợp lệ: '{key}'. Hỗ trợ: {', '.join(MODEL_REGISTRY.keys())}",
        )
    if key in LOADED_MODELS:
        return LOADED_MODELS[key]

    device = ensure_vocab_and_device()
    meta = MODEL_REGISTRY[key]
    ckpt_path = resolve_ckpt_path(key)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint {key.upper()}: {ckpt_path}")

    started = time.perf_counter()
    # Local trusted Lightning checkpoint. PyTorch >=2.6 defaults to weights_only=True.
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    hparams = raw.get("hyper_parameters", {})
    state_dict = raw["state_dict"]

    model = LitTAMER(**hparams)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    allowed_suffixes = meta["allowed_missing_suffixes"]
    bad_missing = [k for k in missing if not any(k.endswith(suf) for suf in allowed_suffixes)]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Checkpoint {key.upper()} không khớp kiến trúc! bad_missing={bad_missing}, unexpected={unexpected}"
        )

    model.eval()
    model.to(device)
    LOADED_MODELS[key] = (model, hparams)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    print(f"[ModelServer] Loaded {key.upper()} ({ckpt_path.name}) on {device} in {elapsed_ms}ms | missing={missing}")
    return LOADED_MODELS[key]


@app.on_event("startup")
def startup_load_model():
    # Preload mô hình mặc định (M4) để sẵn sàng tức thì khi mở demo.
    load_model(DEFAULT_MODEL_KEY)


@app.get("/health")
def health():
    available = []
    for key, meta in MODEL_REGISTRY.items():
        ckpt_path = resolve_ckpt_path(key)
        available.append(
            {
                "key": key,
                "label": meta["label"],
                "short": meta["short"],
                "desc": meta["desc"],
                "exists": ckpt_path.exists(),
                "loaded": key in LOADED_MODELS,
                "checkpoint": str(ckpt_path),
            }
        )
    return {
        "ok": DEFAULT_MODEL_KEY in LOADED_MODELS,
        "default_model": DEFAULT_MODEL_KEY,
        "loaded_models": list(LOADED_MODELS.keys()),
        "available_models": available,
        "checkpoint": str(resolve_ckpt_path(DEFAULT_MODEL_KEY)),
        "device": str(DEVICE) if DEVICE is not None else "cpu",
    }


def score_to_confidence(score: float | None, token_count: int, alpha: float = 1.0) -> float | None:
    """Chuyển điểm beam search sum_logprobs / (L ** alpha) sang xác suất trung bình hình học trong [0, 1]."""
    if score is None or not math.isfinite(score):
        return None
    length = max(1, token_count + 1)  # BeamHypotheses dùng len(hyp) gồm cả SOS
    avg_logprob = score * ((length ** alpha) / length)
    try:
        conf = math.exp(min(0.0, avg_logprob))
    except OverflowError:
        conf = 0.0
    return round(max(0.0, min(1.0, conf)), 4)


@app.post("/recognize")
async def recognize(
    image: UploadFile = File(...),
    model_form: str | None = Form(default=None, alias="model"),
    model_query: str | None = Query(default=None, alias="model"),
):
    model_key = (model_form or model_query or DEFAULT_MODEL_KEY).strip().lower()
    started = time.perf_counter()
    model, hparams = load_model(model_key)
    meta = MODEL_REGISTRY[model_key]

    content = await image.read()
    if not content:
        raise HTTPException(status_code=400, detail="File ảnh rỗng")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        tensor, mask = image_to_batch(tmp_path)
        device = ensure_vocab_and_device()
        with torch.no_grad():
            hyps = model.approximate_joint_search(tensor.to(device), mask.to(device))
        if not hyps:
            raise HTTPException(status_code=500, detail=f"{meta['short']} không trả hypothesis")
        best = hyps[0]
        tokens = vocab.indices2words(best.seq)
        latex = " ".join(tokens).strip()
        raw_score = float(best.score) if hasattr(best, "score") else None
        alpha = float(hparams.get("alpha", 1.0))
        confidence = score_to_confidence(raw_score, len(tokens), alpha=alpha)
        return {
            "latex": latex,
            "confidence": confidence,
            "score": raw_score,
            "token_count": len(tokens),
            "model_key": model_key,
            "model_label": meta["label"],
            "model_short": meta["short"],
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "device": str(device),
            "input_shape": [int(tensor.shape[3]), int(tensor.shape[2])],
        }
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass


def image_to_batch(path: Path):
    gray = np.array(Image.open(path).convert("L"))
    # Chuẩn dữ liệu CROHME/TAMER là nền đen (0) - nét trắng (255).
    # Nếu ảnh lỡ có nền trắng thì đảo ngược lại.
    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if float(np.mean(border_pixels)) > 127.0:
        gray = 255 - gray

    # Giữ nguyên mức xám anti-aliased (KHÔNG ép ngưỡng cứng >127 làm gãy nét như chữ 'a' thành 'x').
    gray = gray.astype(np.uint8)

    # Bảo vệ tỷ lệ h/w nằm trong [16/1024, 256/16] trước khi gọi ScaleToLimitRange.
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        raise HTTPException(status_code=400, detail="Ảnh rỗng sau khi đọc")
    lo_r = 16.0 / 1024.0
    hi_r = 256.0 / 16.0
    ratio = h / float(w)
    if ratio < lo_r:
        new_h = int(math.ceil(w * lo_r)) + 2
        pad_top = (new_h - h) // 2
        pad_bot = new_h - h - pad_top
        gray = cv2.copyMakeBorder(gray, pad_top, pad_bot, 0, 0, cv2.BORDER_CONSTANT, value=0)
    elif ratio > hi_r:
        new_w = int(math.ceil(h / hi_r)) + 2
        pad_left = (new_w - w) // 2
        pad_right = new_w - w - pad_left
        gray = cv2.copyMakeBorder(gray, 0, 0, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)

    gray = ScaleToLimitRange(w_lo=16, w_hi=1024, h_lo=16, h_hi=256)(gray)
    if gray.ndim != 2:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    arr = gray.astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    mask = torch.zeros(1, tensor.shape[2], tensor.shape[3], dtype=torch.bool)
    return tensor, mask
