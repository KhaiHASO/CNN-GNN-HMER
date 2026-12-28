"""Standalone evaluation for checkpoints on CROHME 2014/2016/2019 (supports multi-worker CPU)."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import editdistance
import numpy as np
import torch
from torchvision.transforms import ToTensor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tamer.datamodule import vocab
from tamer.datamodule.transforms import ScaleToLimitRange
from tamer.lit_tamer import LitTAMER
from tamer.utils.utils import compute_sequence_metrics

_W_MODEL = None
_W_SCALE_TF = None
_W_TO_TENSOR = None


def _init_worker(ckpt_path: str, dict_path: str, num_threads: int) -> None:
    global _W_MODEL, _W_SCALE_TF, _W_TO_TENSOR
    torch.set_num_threads(max(1, num_threads))
    vocab.init(dict_path)
    _W_MODEL = LitTAMER.load_from_checkpoint(ckpt_path, map_location="cpu", weights_only=False)
    _W_MODEL = _W_MODEL.to("cpu").eval()
    _W_SCALE_TF = ScaleToLimitRange(w_lo=16, w_hi=1024, h_lo=16, h_hi=256)
    _W_TO_TENSOR = ToTensor()


def _infer_one(sample):
    iid, arr, gt_tokens = sample
    img = np.asarray(arr)
    if img.ndim == 3 and img.shape[0] == 1:
        img = img[0]
    if img.dtype != np.uint8:
        img = (
            (img * 255.0).clip(0, 255).astype(np.uint8)
            if img.max() <= 1.0
            else img.clip(0, 255).astype(np.uint8)
        )
    scaled = _W_SCALE_TF(img)
    if scaled.ndim == 2:
        scaled = scaled[:, :, None]
    tensor = _W_TO_TENSOR(scaled).unsqueeze(0)
    mask = torch.zeros((1, tensor.shape[2], tensor.shape[3]), dtype=torch.bool)

    t0 = time.perf_counter()
    with torch.no_grad():
        hyps = _W_MODEL.approximate_joint_search(tensor, mask)
    ms = (time.perf_counter() - t0) * 1000.0
    pred_tokens = vocab.indices2words(hyps[0].seq) if hyps else []
    d = int(editdistance.eval(pred_tokens, gt_tokens))
    return iid, gt_tokens, pred_tokens, d, ms


def resolve_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_split(data_root: Path, year: str):
    split_dir = data_root / year
    with open(split_dir / "images.pkl", "rb") as f:
        images = pickle.load(f)
    with open(split_dir / "caption.txt", "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    return [(ln.split()[0], images[ln.split()[0]], ln.split()[1:]) for ln in lines]


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate checkpoint on CROHME.")
    ap.add_argument("--checkpoint", required=True, help="Path to .ckpt file")
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "crohme"))
    ap.add_argument("--years", nargs="+", default=["2014", "2016", "2019"])
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--workers", type=int, default=1, help="Parallel CPU workers (uses cpu device)")
    ap.add_argument("--limit", type=int, default=0, help="0 = full split")
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "eval_outputs"))
    args = ap.parse_args()

    data_root = Path(args.data_dir)
    dict_path = str(data_root / "dictionary.txt")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab.init(dict_path)

    raw_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_epoch = raw_meta.get("epoch")
    ckpt_step = raw_meta.get("global_step")
    del raw_meta

    use_mp = args.workers > 1
    device = torch.device("cpu") if use_mp else resolve_device(args.device)
    print(
        f"[EVAL] checkpoint={args.checkpoint} | epoch={ckpt_epoch} | step={ckpt_step} | "
        f"device={device} | workers={args.workers}",
        flush=True,
    )

    model = None
    scale_tf = None
    to_tensor = None
    if not use_mp:
        model = LitTAMER.load_from_checkpoint(args.checkpoint, map_location=device, weights_only=False)
        model = model.to(device).eval()
        print(f"[EVAL] total params = {sum(p.numel() for p in model.parameters()):,}", flush=True)
        scale_tf = ScaleToLimitRange(w_lo=16, w_hi=1024, h_lo=16, h_hi=256)
        to_tensor = ToTensor()

    summary = {"ckpt_epoch": ckpt_epoch, "ckpt_step": ckpt_step}
    for year in args.years:
        samples = load_split(data_root, year)
        if args.limit > 0:
            samples = samples[: args.limit]
        preds_dict, errs_dict = {}, {}
        all_preds, all_gts, latencies = [], [], []
        t_split = time.perf_counter()

        if use_mp:
            n_threads = max(1, (os.cpu_count() or 4) // args.workers)
            ctx = mp.get_context("spawn")
            with ctx.Pool(
                processes=args.workers,
                initializer=_init_worker,
                initargs=(args.checkpoint, dict_path, n_threads),
            ) as pool:
                for idx, (iid, gt_tokens, pred_tokens, d, ms) in enumerate(
                    pool.imap_unordered(_infer_one, samples, chunksize=4), 1
                ):
                    latencies.append(ms)
                    rec = {"gt": " ".join(gt_tokens), "pred": " ".join(pred_tokens), "dist": d, "latency_ms": round(ms, 2)}
                    preds_dict[iid] = rec
                    if d > 0:
                        errs_dict[iid] = rec
                    all_preds.append(pred_tokens)
                    all_gts.append(gt_tokens)
                    if idx % 200 == 0 or idx == len(samples):
                        elapsed = time.perf_counter() - t_split
                        print(f"  [{year} {idx}/{len(samples)}] elapsed={elapsed:.1f}s", flush=True)
        else:
            for idx, (iid, arr, gt_tokens) in enumerate(samples, 1):
                img = np.asarray(arr)
                if img.ndim == 3 and img.shape[0] == 1:
                    img = img[0]
                if img.dtype != np.uint8:
                    img = (
                        (img * 255.0).clip(0, 255).astype(np.uint8)
                        if img.max() <= 1.0
                        else img.clip(0, 255).astype(np.uint8)
                    )
                scaled = scale_tf(img)
                if scaled.ndim == 2:
                    scaled = scaled[:, :, None]
                tensor = to_tensor(scaled).unsqueeze(0).to(device)
                mask = torch.zeros((1, tensor.shape[2], tensor.shape[3]), dtype=torch.bool, device=device)

                t0 = time.perf_counter()
                with torch.no_grad():
                    hyps = model.approximate_joint_search(tensor, mask)
                ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(ms)

                pred_tokens = vocab.indices2words(hyps[0].seq) if hyps else []
                d = int(editdistance.eval(pred_tokens, gt_tokens))
                rec = {"gt": " ".join(gt_tokens), "pred": " ".join(pred_tokens), "dist": d, "latency_ms": round(ms, 2)}
                preds_dict[iid] = rec
                if d > 0:
                    errs_dict[iid] = rec
                all_preds.append(pred_tokens)
                all_gts.append(gt_tokens)
                if idx <= 5 or idx % 200 == 0 or idx == len(samples):
                    print(f"  [{year} {idx}/{len(samples)}] {iid} {ms:.1f}ms d={d} | pred={rec['pred'][:60]}", flush=True)

        metrics = compute_sequence_metrics(all_preds, all_gts)
        metrics["mean_latency_ms"] = round(sum(latencies) / max(1, len(latencies)), 2)
        metrics["wall_time_s"] = round(time.perf_counter() - t_split, 2)
        summary[year] = metrics

        (out_dir / f"pred_{year}.json").write_text(json.dumps(preds_dict, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / f"errors_{year}.json").write_text(json.dumps(errs_dict, ensure_ascii=False, indent=2), encoding="utf-8")
        txt = (
            f"Checkpoint: {args.checkpoint} (epoch={ckpt_epoch}, step={ckpt_step})\n"
            f"Dataset: CROHME {year} (N={metrics['n']}, device={device}, workers={args.workers})\n"
            f"ExpRate:    {metrics['ExpRate']*100:.2f}%\n"
            f"ExpRate<=1: {metrics['ExpRate_le1']*100:.2f}%\n"
            f"ExpRate<=2: {metrics['ExpRate_le2']*100:.2f}%\n"
            f"MED:        {metrics['MED']:.4f}\n"
            f"TER:        {metrics['TER']*100:.2f}%\n"
            f"NED:        {metrics['NED']:.4f}\n"
            f"Mean latency: {metrics['mean_latency_ms']:.2f} ms/img (wall={metrics['wall_time_s']}s)\n"
        )
        (out_dir / f"{year}.txt").write_text(txt, encoding="utf-8")
        print(txt.strip(), flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
