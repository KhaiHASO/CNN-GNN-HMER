"""Chạy kiểm thử cục bộ cho Baseline M1 (DenseNet + Transformer, không GAT) không cần typer/GPU.

Chạy chuột phải (Run Python File in Terminal) KHÔNG CẦN tham số:
  - Tự chuyển sang Python .venv có PyTorch
  - Mặc định nạp checkpoint gốc M1 trên 5 ảnh ngẫu nhiên CROHME 2014 (seed=2026)
  - Bắn log từng ảnh + tổng kết ra terminal và lưu tại:
      BaoVe_Lan2/03_KiemChung_TaiCho_HoiDong/ket_qua_chay_local/test_baseline_M1_<YEAR>_<timestamp>/
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
VENV_PY = REPO_ROOT / "App" / "backend" / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    try:
        import torch  # noqa: F401
        import editdistance  # noqa: F401
    except ImportError:
        os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import argparse
import datetime as dt
import json
import pickle
import random
import time
import zipfile

import editdistance
import numpy as np
import torch
from torchvision.transforms import ToTensor

# Dùng cùng định nghĩa LitTAMER (use_gat=False) tương thích Python 3.11 & strict=True với checkpoint M1 gốc
TAMER_ROOT = REPO_ROOT / "chuyende_tamer_temp" / "1-cnn-gnn"
KETQUA_ROOT = REPO_ROOT / "chuyende_tamer_temp" / "KetQua"
CROHME_ZIP = REPO_ROOT / "chuyende_tamer_temp" / "data" / "CROHME.zip"
DICT_PATH = TAMER_ROOT / "data" / "crohme" / "dictionary.txt"
LOCAL_OUT_ROOT = REPO_ROOT / "BaoVe_Lan2" / "03_KiemChung_TaiCho_HoiDong" / "ket_qua_chay_local"
M1_CKPT = KETQUA_ROOT / "1_Baseline" / "checkpoints" / "best_model.ckpt"

if str(TAMER_ROOT) not in sys.path:
    sys.path.insert(0, str(TAMER_ROOT))

from tamer.datamodule import vocab
from tamer.datamodule.transforms import ScaleToLimitRange
from tamer.lit_tamer import LitTAMER


class TeeStream:
    def __init__(self, stream, log_file):
        self._stream = stream
        self._log_file = log_file

    def write(self, data: str) -> int:
        n = self._stream.write(data)
        self._stream.flush()
        self._log_file.write(data)
        self._log_file.flush()
        return n

    def flush(self) -> None:
        self._stream.flush()
        self._log_file.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description="Test local cho mô hình gốc Baseline M1 (hỗ trợ chạy không tham số).")
    ap.add_argument("folder", nargs="?", default="data/crohme")
    ap.add_argument("version", nargs="?", default="m1")
    ap.add_argument("test_year", nargs="?", default="2014")
    ap.add_argument("max_size", nargs="?", type=int, default=320000)
    ap.add_argument("scale_to_limit", nargs="?", default="True")
    ap.add_argument("--limit", type=int, default=5, help="Số ảnh kiểm thử (0 = FULL)")
    ap.add_argument("--random-seed", type=int, default=2026)
    args = ap.parse_args()

    year = str(args.test_year)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = LOCAL_OUT_ROOT / f"test_baseline_M1_{year}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run_log.txt"

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    with open(log_path, "w", encoding="utf-8") as log_f:
        sys.stdout = TeeStream(orig_stdout, log_f)
        sys.stderr = TeeStream(orig_stderr, log_f)
        try:
            print("=" * 100)
            print(f"TEST LOCAL BASELINE M1 | CKPT={M1_CKPT.name} | CROHME {year} | LIMIT={args.limit}")
            print(f"Thư mục lưu output: {out_dir}")
            print("=" * 100)

            vocab.init(str(DICT_PATH))
            raw = torch.load(str(M1_CKPT), map_location="cpu", weights_only=False)
            sd = raw["state_dict"]
            hp = dict(raw.get("hyper_parameters", {}))
            hp["use_gat"] = False
            hp["gat_use_relative_bias"] = False

            model = LitTAMER(**hp)
            model.load_state_dict(sd, strict=True)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device).eval()

            with zipfile.ZipFile(CROHME_ZIP, "r") as z:
                imgs = pickle.loads(z.read(f"crohme/{year}/images.pkl"))
                lines = [l for l in z.read(f"crohme/{year}/caption.txt").decode("utf-8").splitlines() if l.strip()]
            samples = [(l.split()[0], imgs[l.split()[0]], l.split()[1:]) for l in lines]
            if args.limit > 0 and args.limit < len(samples):
                samples = random.Random(args.random_seed).sample(samples, args.limit)

            scale_tf = ScaleToLimitRange(w_lo=16, w_hi=1024, h_lo=16, h_hi=256)
            to_tensor = ToTensor()
            preds, errors, dists = {}, {}, []
            t_all = time.perf_counter()

            for idx, (iid, arr, gt_tokens) in enumerate(samples, 1):
                img = np.asarray(arr)
                if img.ndim == 3 and img.shape[0] == 1:
                    img = img[0]
                if img.dtype != np.uint8:
                    img = (img * 255.0).clip(0, 255).astype(np.uint8) if img.max() <= 1.0 else img.clip(0, 255).astype(np.uint8)
                scaled = scale_tf(img)
                if scaled.ndim == 2:
                    scaled = scaled[:, :, None]
                tensor = to_tensor(scaled).unsqueeze(0).to(device)
                mask = torch.zeros((1, tensor.shape[2], tensor.shape[3]), dtype=torch.bool, device=device)

                t0 = time.perf_counter()
                with torch.no_grad():
                    hyps = model.approximate_joint_search(tensor, mask)
                ms = (time.perf_counter() - t0) * 1000.0
                pred_tokens = vocab.indices2words(hyps[0].seq) if hyps else []
                d = int(editdistance.eval(pred_tokens, gt_tokens))
                dists.append(d)

                rec = {"gt": " ".join(gt_tokens), "pred": " ".join(pred_tokens), "dist": d, "latency_ms": round(ms, 2)}
                preds[iid] = rec
                if d > 0:
                    errors[iid] = rec
                tag = "ĐÚNG" if d == 0 else f"LỆCH({d})"
                print(f"[{idx}/{len(samples)}] {iid:<22} {int(ms):>5} ms [{tag}] GT: {rec['gt']} | PRED: {rec['pred']}", flush=True)

            n = len(dists)
            c0 = sum(1 for d in dists if d == 0)
            le1 = sum(1 for d in dists if d <= 1)
            le2 = sum(1 for d in dists if d <= 2)
            med = sum(dists) / max(1, n)

            (out_dir / f"pred_{year}.json").write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")
            (out_dir / f"errors_{year}.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
            summary = (
                f"Checkpoint: {M1_CKPT}\n"
                f"Dataset: CROHME {year} (N={n}, device={device}, elapsed={time.perf_counter() - t_all:.2f}s)\n"
                f"ExpRate:  {c0 / max(1, n):.6f}\n"
                f"ExpRate<=1:  {le1 / max(1, n):.6f}\n"
                f"ExpRate<=2:  {le2 / max(1, n):.6f}\n"
                f"MED:  {med:.6f}\n"
            )
            (out_dir / f"{year}.txt").write_text(summary, encoding="utf-8")
            print("-" * 100)
            print(summary.strip())
            print(f"\n[SAVED] pred_{year}.json, errors_{year}.json, {year}.txt, run_log.txt -> {out_dir}")
            print("=" * 100)
        finally:
            sys.stdout, sys.stderr = orig_stdout, orig_stderr


if __name__ == "__main__":
    main()
