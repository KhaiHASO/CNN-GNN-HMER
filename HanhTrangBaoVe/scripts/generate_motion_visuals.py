"""Generate 11 ultra-sharp 60 FPS H.264 MP4 motion visuals with high-impact Keynote lighting."""

from __future__ import annotations

import math
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

ASSETS_DIR = Path(__file__).resolve().parents[1] / "Slide_Trinh_Chieu" / "assets"
MOTION_DIR = ASSETS_DIR / "motion"

FPS = 60
DURATION_S = 6.0
NUM_FRAMES = int(FPS * DURATION_S)  # 360 frames = exact 6.0s seamless loop

# Vibrant BGR colors
C_CYAN = (255, 200, 40)     # electric cyan
C_BLUE = (210, 120, 20)     # rich royal blue
C_TEAL = (155, 175, 15)     # vivid teal
C_GREEN = (75, 185, 20)     # bright emerald
C_AMBER = (15, 165, 255)    # radiant gold-amber
C_RED = (45, 45, 240)       # crisp crimson
C_VIOLET = (240, 75, 160)   # luminous violet


def _even(n: int) -> int:
    return n if n % 2 == 0 else n - 1


def _load_bgr(path: Path, target_w: int) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    nw = _even(min(w, target_w))
    nh = _even(max(2, round(h * (nw / w))))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _encode_mp4(frames: Iterable[np.ndarray], out_path: Path, width: int, height: int,
                fps: int = FPS, crf: int = 20) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
        "-preset", "fast",
        "-profile:v", "high",
        "-level", "4.2",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames:
            proc.stdin.write(fr.tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path.name} (code={code}): {err[-600:]}")
    print(f"  encoded {out_path.name} ({width}x{height} @ {fps}fps, {out_path.stat().st_size // 1024} KB)", flush=True)


# ---------------------------------------------------------------------------
# High-impact lighting primitives (crisp on BOTH dark & white slides!)
# ---------------------------------------------------------------------------

def add_glow_orb(canvas: np.ndarray, cx: float, cy: float, radius: float,
                 bgr_color: Tuple[int, int, int], intensity: float = 0.95,
                 dark_bg: bool = False) -> None:
    H, W = canvas.shape[:2]
    pad = int(radius * 3.6) + 3
    x0, x1 = max(0, int(cx) - pad), min(W, int(cx) + pad + 1)
    y0, y1 = max(0, int(cy) - pad), min(H, int(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    r2 = max(1.0, radius ** 2)
    halo = np.exp(-d2 / (2.0 * r2 * 2.4)) * (0.65 if dark_bg else 0.50) * intensity
    core = np.exp(-d2 / (2.0 * r2 * 0.25)) * 1.15 * intensity
    spec = np.exp(-d2 / (2.0 * r2 * 0.06)) * 1.10 * intensity

    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[y0:y1, x0:x1]
    if dark_bg:
        roi += (halo + core)[..., None] * col + spec[..., None] * 255.0
        np.clip(roi, 0.0, 255.0, out=roi)
    else:
        a = np.clip(halo + core, 0.0, 0.96)[..., None]
        sp = np.clip(spec, 0.0, 0.90)[..., None]
        mix_col = col * (1.0 - sp) + 255.0 * sp
        roi[:] = roi * (1.0 - a) + mix_col * a


def add_starburst(canvas: np.ndarray, cx: float, cy: float, size: float,
                  bgr_color: Tuple[int, int, int], intensity: float = 0.90,
                  angle_rad: float = 0.0, dark_bg: bool = False) -> None:
    """Crisp 4-point optical lens flare starburst with glowing core."""
    if intensity < 0.03:
        return
    H, W = canvas.shape[:2]
    pad = int(size * 1.5) + 4
    x0, x1 = max(0, int(cx) - pad), min(W, int(cx) + pad + 1)
    y0, y1 = max(0, int(cy) - pad), min(H, int(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    lx, ly = cx - x0, cy - y0
    for k in range(2):
        ang = angle_rad + k * (math.pi / 2.0)
        dx, dy = math.cos(ang) * size, math.sin(ang) * size
        cv2.line(m, (int(lx - dx), int(ly - dy)), (int(lx + dx), int(ly + dy)), 1.0, 2, cv2.LINE_AA)
    blur = cv2.GaussianBlur(m, (0, 0), max(2.0, size * 0.14))
    a = np.clip((blur * 0.9 + m * 0.95) * intensity, 0.0, 0.95)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[y0:y1, x0:x1]
    if dark_bg:
        roi += a * col + (m * intensity * 0.7)[..., None] * 255.0
        np.clip(roi, 0.0, 255.0, out=roi)
    else:
        sp = np.clip(m * intensity * 0.85, 0.0, 0.92)[..., None]
        mix_col = col * (1.0 - sp) + 255.0 * sp
        roi[:] = roi * (1.0 - a) + mix_col * a
    add_glow_orb(canvas, cx, cy, max(4.0, size * 0.22), bgr_color, intensity=0.95 * intensity, dark_bg=dark_bg)


def add_glow_box_border(canvas: np.ndarray, box_norm: Tuple[float, float, float, float],
                        bgr_color: Tuple[int, int, int], intensity: float = 0.75,
                        thickness: int = 4, radius_px: int = 16,
                        dark_bg: bool = False) -> None:
    """Neon glowing rounded-rectangle outline around a card/box (hollow interior: zero text blur!)."""
    if intensity < 0.03:
        return
    H, W = canvas.shape[:2]
    x0 = int(box_norm[0] * W)
    y0 = int(box_norm[1] * H)
    x1 = int(box_norm[2] * W)
    y1 = int(box_norm[3] * H)
    pad = thickness * 4 + 10
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(W, x1 + pad), min(H, y1 + pad)
    if rx1 <= rx0 or ry1 <= ry0:
        return

    m = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.float32)
    ax0, ay0, ax1, ay1 = x0 - rx0, y0 - ry0, x1 - rx0, y1 - ry0
    r = max(2, min(radius_px, (ax1 - ax0) // 4, (ay1 - ay0) // 4))
    # 4 straight segments + 4 rounded corner arcs
    cv2.line(m, (ax0 + r, ay0), (ax1 - r, ay0), 1.0, thickness, cv2.LINE_AA)
    cv2.line(m, (ax0 + r, ay1), (ax1 - r, ay1), 1.0, thickness, cv2.LINE_AA)
    cv2.line(m, (ax0, ay0 + r), (ax0, ay1 - r), 1.0, thickness, cv2.LINE_AA)
    cv2.line(m, (ax1, ay0 + r), (ax1, ay1 - r), 1.0, thickness, cv2.LINE_AA)
    cv2.ellipse(m, (ax0 + r, ay0 + r), (r, r), 180, 0, 90, 1.0, thickness, cv2.LINE_AA)
    cv2.ellipse(m, (ax1 - r, ay0 + r), (r, r), 270, 0, 90, 1.0, thickness, cv2.LINE_AA)
    cv2.ellipse(m, (ax1 - r, ay1 - r), (r, r), 0, 0, 90, 1.0, thickness, cv2.LINE_AA)
    cv2.ellipse(m, (ax0 + r, ay1 - r), (r, r), 90, 0, 90, 1.0, thickness, cv2.LINE_AA)

    blur = cv2.GaussianBlur(m, (0, 0), max(3.0, thickness * 1.9))
    a = np.clip((blur * 0.92 + m * 0.85) * intensity, 0.0, 0.92)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[ry0:ry1, rx0:rx1]
    if dark_bg:
        np.clip(roi + a * col, 0.0, 255.0, out=roi)
    else:
        roi[:] = roi * (1.0 - a) + col * a


def add_glow_line(canvas: np.ndarray, p1: Tuple[float, float], p2: Tuple[float, float],
                  bgr_color: Tuple[int, int, int], thickness: int = 4,
                  intensity: float = 0.72, dark_bg: bool = False) -> None:
    H, W = canvas.shape[:2]
    pad = thickness * 6 + 8
    x0 = max(0, int(min(p1[0], p2[0])) - pad)
    x1 = min(W, int(max(p1[0], p2[0])) + pad)
    y0 = max(0, int(min(p1[1], p2[1])) - pad)
    y1 = min(H, int(max(p1[1], p2[1])) + pad)
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    cv2.line(mask, (int(p1[0] - x0), int(p1[1] - y0)), (int(p2[0] - x0), int(p2[1] - y0)),
             1.0, max(1, thickness), cv2.LINE_AA)
    blur = cv2.GaussianBlur(mask, (0, 0), max(2.0, thickness * 2.0))
    a = np.clip((blur * 0.9 + mask * 0.7) * intensity, 0.0, 0.94)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[y0:y1, x0:x1]
    if dark_bg:
        np.clip(roi + a * col, 0.0, 255.0, out=roi)
    else:
        roi[:] = roi * (1.0 - a) + col * a


def add_traveling_pulse(canvas: np.ndarray, p1: Tuple[float, float], p2: Tuple[float, float],
                        phase: float, bgr_color: Tuple[int, int, int],
                        radius: float = 8.5, trail_steps: int = 10,
                        trail_len: float = 0.30, dark_bg: bool = False) -> None:
    p = phase % 1.0
    edge_fade = math.sin(math.pi * p) ** 0.38
    for k in range(trail_steps, -1, -1):
        frac = k / max(1, trail_steps)
        pk = p - frac * trail_len
        if pk < 0.0 or pk > 1.0:
            continue
        x = p1[0] + (p2[0] - p1[0]) * pk
        y = p1[1] + (p2[1] - p1[1]) * pk
        w_rad = radius * (1.0 - 0.56 * frac)
        w_int = edge_fade * (1.0 - 0.76 * frac) * (1.08 if k == 0 else 0.72)
        add_glow_orb(canvas, x, y, w_rad, bgr_color, intensity=w_int, dark_bg=dark_bg)


def add_polyline_pulse(canvas: np.ndarray, pts: Sequence[Tuple[float, float]],
                       phase: float, bgr_color: Tuple[int, int, int],
                       radius: float = 8.5, trail_len: float = 0.22,
                       trail_steps: int = 12, dark_bg: bool = False) -> None:
    if len(pts) < 2:
        return
    segs = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    total = sum(segs)
    if total < 1.0:
        return

    def sample(u: float) -> Tuple[float, float]:
        d = max(0.0, min(1.0, u)) * total
        acc = 0.0
        for (x1, y1), (x2, y2), sl in zip(pts[:-1], pts[1:], segs):
            if d <= acc + sl or sl < 1e-6:
                t = (d - acc) / max(1e-6, sl)
                return (x1 + (x2 - x1) * t, y1 + (y2 - y1) * t)
            acc += sl
        return pts[-1]

    p = phase % 1.0
    fade = math.sin(math.pi * p) ** 0.30
    for k in range(trail_steps, -1, -1):
        pk = p - (k / trail_steps) * trail_len
        if 0.0 <= pk <= 1.0:
            x, y = sample(pk)
            add_glow_orb(canvas, x, y, radius * (1.0 - 0.50 * k / trail_steps), bgr_color,
                         intensity=fade * (1.08 - 0.78 * k / trail_steps), dark_bg=dark_bg)


def add_pulse_ring(canvas: np.ndarray, cx: float, cy: float, phase: float,
                   max_r: float, bgr_color: Tuple[int, int, int],
                   intensity: float = 0.72, thickness: int = 4, dark_bg: bool = False) -> None:
    p = phase % 1.0
    r = max(4.0, p * max_r)
    alpha_val = (1.0 - p) ** 1.15 * intensity
    if alpha_val < 0.02:
        return
    H, W = canvas.shape[:2]
    pad = int(r) + thickness * 4 + 8
    x0, x1 = max(0, int(cx) - pad), min(W, int(cx) + pad + 1)
    y0, y1 = max(0, int(cy) - pad), min(H, int(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    cv2.circle(m, (int(cx - x0), int(cy - y0)), int(r), 1.0, thickness, cv2.LINE_AA)
    blur = cv2.GaussianBlur(m, (0, 0), 3.6)
    a = np.clip((m * 0.80 + blur * 0.92) * alpha_val, 0.0, 0.94)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[y0:y1, x0:x1]
    if dark_bg:
        np.clip(roi + a * col, 0.0, 255.0, out=roi)
    else:
        roi[:] = roi * (1.0 - a) + col * a


def add_iso_pulse_ellipse(canvas: np.ndarray, cx: float, cy: float, phase: float,
                          max_rx: float, max_ry: float, bgr_color: Tuple[int, int, int],
                          intensity: float = 0.75, thickness: int = 4) -> None:
    p = phase % 1.0
    rx = max(5, int(p * max_rx))
    ry = max(3, int(p * max_ry))
    alpha_val = (1.0 - p) ** 1.05 * intensity
    if alpha_val < 0.02:
        return
    H, W = canvas.shape[:2]
    pad_x, pad_y = rx + 20, ry + 20
    x0, x1 = max(0, int(cx) - pad_x), min(W, int(cx) + pad_x + 1)
    y0, y1 = max(0, int(cy) - pad_y), min(H, int(cy) + pad_y + 1)
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    cv2.ellipse(m, (int(cx - x0), int(cy - y0)), (rx, ry), 0, 0, 360, 1.0, thickness, cv2.LINE_AA)
    blur = cv2.GaussianBlur(m, (0, 0), 3.6)
    a = np.clip((m * 0.80 + blur * 0.95) * alpha_val, 0.0, 0.94)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[y0:y1, x0:x1]
    roi[:] = roi * (1.0 - a) + col * a


def add_light_sweep(canvas: np.ndarray, phase: float,
                    roi_norm: Tuple[float, float, float, float],
                    bgr_color: Tuple[int, int, int] = C_CYAN,
                    band_w: float = 0.16, intensity: float = 0.30,
                    dark_bg: bool = False) -> None:
    """Feathered diagonal light sweep — zero hard rectangular edges."""
    H, W = canvas.shape[:2]
    x0 = max(0, int(roi_norm[0] * W))
    y0 = max(0, int(roi_norm[1] * H))
    x1 = min(W, int(roi_norm[2] * W))
    y1 = min(H, int(roi_norm[3] * H))
    rw, rh = x1 - x0, y1 - y0
    if rw <= 2 or rh <= 2:
        return
    p = phase % 1.0
    pos = -0.35 + p * 1.70
    xs = np.linspace(0.0, 1.0, rw, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None]
    diag = xs + 0.24 * ys
    band = np.exp(-((diag - pos) ** 2) / (2.0 * (band_w ** 2)))
    fx = np.maximum(0.0, np.sin(np.pi * xs)) ** 0.78
    fy = np.maximum(0.0, np.sin(np.pi * ys)) ** 0.78
    a = (band * fx * fy * intensity)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[y0:y1, x0:x1]
    if dark_bg:
        np.clip(roi + a * col, 0.0, 255.0, out=roi)
    else:
        roi[:] = roi * (1.0 - a) + col * a


def add_scan_bar(canvas: np.ndarray, phase: float,
                 roi_norm: Tuple[float, float, float, float],
                 bgr_color: Tuple[int, int, int] = C_CYAN,
                 intensity: float = 0.78) -> None:
    """Razor-sharp white-core laser scanner bar sweeping left-to-right."""
    H, W = canvas.shape[:2]
    x0 = max(0, int(roi_norm[0] * W))
    y0 = max(0, int(roi_norm[1] * H))
    x1 = min(W, int(roi_norm[2] * W))
    y1 = min(H, int(roi_norm[3] * H))
    rw = x1 - x0
    if rw <= 4:
        return
    p = 0.5 - 0.5 * math.cos(2.0 * math.pi * phase)
    sx = x0 + p * rw
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    dist = np.abs(xs - sx)
    core = np.exp(-(dist ** 2) / (2.0 * 2.2 ** 2))
    halo = np.exp(-(dist ** 2) / (2.0 * 28.0 ** 2)) * 0.45
    a = np.clip((core + halo) * intensity, 0.0, 0.90)[..., None]
    sp = np.clip(core * 0.85, 0.0, 0.88)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    mix_col = col * (1.0 - sp) + 255.0 * sp
    roi = canvas[y0:y1, x0:x1]
    roi[:] = roi * (1.0 - a) + mix_col * a


def _cyc_pulse(t: float, idx: int, total: int, width: float = 0.16) -> float:
    """Smooth activation peak in [0, 1] as phase t cycles through idx / total."""
    center = (idx + 0.5) / total
    d = abs(((t - center + 0.5) % 1.0) - 0.5)
    return math.exp(-(d ** 2) / (2.0 * (width ** 2)))


def _render(name: str, src_path: Path, target_w: int,
            draw_fn: Callable[[np.ndarray, float, int, int], None],
            crf: int = 20) -> None:
    base_u8 = _load_bgr(src_path, target_w)
    H, W = base_u8.shape[:2]
    base_f = base_u8.astype(np.float32)

    def gen():
        for i in range(NUM_FRAMES):
            t = i / NUM_FRAMES
            canvas = base_f.copy()
            draw_fn(canvas, t, W, H)
            yield np.clip(canvas, 0, 255).astype(np.uint8)

    _encode_mp4(gen(), MOTION_DIR / name, W, H, fps=FPS, crf=crf)


# ---------------------------------------------------------------------------
# 11 High-Impact 60 FPS Keynote Slide Animations
# ---------------------------------------------------------------------------

def make_01_cover_right() -> None:
    im = Image.open(ASSETS_DIR / "img_01_cover_bg.jpg").convert("RGB")
    w, h = im.size
    x_start = int(round(w * (8.85 / 13.333)))
    crop = im.crop((x_start, 0, w, h))
    cw, ch = 720, 1206
    crop = crop.resize((cw, ch), Image.Resampling.LANCZOS)
    MOTION_DIR.mkdir(parents=True, exist_ok=True)
    crop.save(MOTION_DIR / "poster_01_cover_right.jpg", quality=95)

    base_f = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR).astype(np.float32)
    nodes = [
        (0.29, 0.37, C_CYAN), (0.29, 0.56, C_CYAN), (0.48, 0.25, C_CYAN),
        (0.42, 0.44, C_AMBER), (0.50, 0.52, C_CYAN), (0.40, 0.66, C_CYAN),
        (0.67, 0.31, C_AMBER), (0.65, 0.49, C_AMBER), (0.69, 0.64, C_CYAN),
        (0.84, 0.24, C_AMBER), (0.86, 0.42, C_CYAN), (0.83, 0.59, C_AMBER),
        (0.76, 0.74, C_CYAN), (0.94, 0.36, C_CYAN), (0.93, 0.54, C_AMBER),
    ]
    hero_nodes = [3, 6, 7, 10, 11]
    edges = [
        (0, 2), (0, 3), (1, 3), (1, 4), (1, 5), (2, 3), (2, 6), (3, 4),
        (3, 6), (3, 7), (4, 5), (4, 7), (4, 8), (5, 8), (6, 7), (6, 9),
        (6, 10), (7, 8), (7, 10), (7, 11), (8, 11), (8, 12), (9, 10),
        (9, 13), (10, 11), (10, 13), (10, 14), (11, 12), (11, 14), (13, 14),
    ]
    rng = np.random.default_rng(2026)
    specks = [(float(rng.uniform(0.06, 0.96)), float(rng.uniform(0.10, 0.90)),
               float(rng.uniform(0.015, 0.042)), float(rng.uniform(0, 1)),
               C_CYAN if i % 3 else C_AMBER, int(rng.choice([1, 2])))
              for i in range(28)]

    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        add_light_sweep(canvas, t, (0.02, 0.06, 0.99, 0.94), C_CYAN, band_w=0.16, intensity=0.28, dark_bg=True)
        add_pulse_ring(canvas, 0.42 * W, 0.44 * H, (t * 2.0) % 1.0, 128, C_CYAN, intensity=0.58, thickness=3, dark_bg=True)
        add_pulse_ring(canvas, 0.65 * W, 0.49 * H, (t * 2.0 + 0.5) % 1.0, 148, C_AMBER, intensity=0.62, thickness=3, dark_bg=True)
        for idx, (a, b) in enumerate(edges):
            p1 = (nodes[a][0] * W, nodes[a][1] * H)
            p2 = (nodes[b][0] * W, nodes[b][1] * H)
            wave = 0.5 + 0.5 * math.sin(2.0 * math.pi * (t * 2.0 + idx * 0.09))
            add_glow_line(canvas, p1, p2, nodes[b][2], thickness=2, intensity=0.28 * wave, dark_bg=True)
            add_traveling_pulse(canvas, p1, p2, (t * 2.0 + idx * 0.11) % 1.0, nodes[b][2], radius=6.4, trail_steps=8, trail_len=0.30, dark_bg=True)
        for idx, (nx, ny, col) in enumerate(nodes):
            pulse = 0.55 + 0.45 * math.sin(2.0 * math.pi * (t * 2.0 + idx * 0.17))
            add_glow_orb(canvas, nx * W, ny * H, 13.0 + 6.0 * pulse, col, intensity=0.78 * pulse + 0.25, dark_bg=True)
        for k, ni in enumerate(hero_nodes):
            tw = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(2.0 * math.pi * (t * 2.0 + k * 0.21)))
            add_starburst(canvas, nodes[ni][0] * W, nodes[ni][1] * H, 28 + 14 * tw, nodes[ni][2], intensity=0.85 * tw, angle_rad=t * math.pi, dark_bg=True)
        for sx, sy, amp, ph0, col, mult in specks:
            ang = 2.0 * math.pi * (t * mult + ph0)
            px = (sx + amp * math.cos(ang)) * W
            py = (sy + amp * 0.7 * math.sin(ang)) * H
            tw = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(ang * 2.0))
            add_glow_orb(canvas, px, py, 4.8, col, intensity=0.68 * tw, dark_bg=True)

    def gen():
        for i in range(NUM_FRAMES):
            t = i / NUM_FRAMES
            canvas = base_f.copy()
            draw(canvas, t, cw, ch)
            yield np.clip(canvas, 0, 255).astype(np.uint8)

    _encode_mp4(gen(), MOTION_DIR / "vid_01_cover_right.mp4", cw, ch, fps=FPS, crf=20)


def make_04_hmer_2d_to_1d() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        add_light_sweep(canvas, (t * 1.0) % 1.0, (0.09, 0.37, 0.28, 0.63), C_BLUE, band_w=0.16, intensity=0.30)
        pulse = 0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0)
        add_pulse_ring(canvas, 0.498 * W, 0.340 * H, (t * 2.0) % 1.0, 68, C_BLUE, intensity=0.72, thickness=4)
        add_pulse_ring(canvas, 0.498 * W, 0.340 * H, (t * 2.0 + 0.5) % 1.0, 68, C_TEAL, intensity=0.58, thickness=3)
        add_starburst(canvas, 0.498 * W, 0.340 * H, 26 + 10 * pulse, C_CYAN, intensity=0.82, angle_rad=t * math.pi)
        # Straight glowing bridges along middle dashed line
        add_traveling_pulse(canvas, (0.316 * W, 0.495 * H), (0.415 * W, 0.495 * H), (t * 2.0) % 1.0, C_TEAL, radius=8.0, trail_steps=9, trail_len=0.32)
        add_traveling_pulse(canvas, (0.582 * W, 0.495 * H), (0.675 * W, 0.495 * H), (t * 2.0 + 0.35) % 1.0, C_AMBER, radius=8.0, trail_steps=9, trail_len=0.32)
        # Sequential glowing beacon marching across the 8 token cubes
        tok_idx = int((t * 16.0) % 8)
        tx = (0.692 + tok_idx * 0.0335) * W
        add_glow_orb(canvas, tx, 0.495 * H, 19, C_AMBER, intensity=0.72)
        add_starburst(canvas, tx, 0.495 * H, 22, C_AMBER, intensity=0.65, angle_rad=0.0)
        # Glowing emerald border around VD formula pill
        vp = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0))
        add_glow_box_border(canvas, (0.748, 0.095, 0.872, 0.185), C_GREEN, intensity=0.68 * vp, thickness=4, radius_px=12)

    _render("vid_04_hmer_2d_to_1d.mp4", ASSETS_DIR / "ann_02_hmer_2d_to_1d.png", 1560, draw)


def make_05_grid_vs_symbol() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        sym_pts = [
            (0.089, 0.422), (0.089, 0.630), (0.205, 0.440),
            (0.268, 0.435), (0.326, 0.456), (0.405, 0.376), (0.415, 0.605),
        ]
        sym_edges = [(0, 1), (0, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
        for idx, (a, b) in enumerate(sym_edges):
            p1 = (sym_pts[a][0] * W, sym_pts[a][1] * H)
            p2 = (sym_pts[b][0] * W, sym_pts[b][1] * H)
            add_traveling_pulse(canvas, p1, p2, (t * 2.0 + idx * 0.15) % 1.0, C_RED, radius=6.8, trail_steps=9, trail_len=0.30)

        # Panel B: vivid 8-direction radar burst + starburst + self-loop comet!
        cx_b, cy_b = 0.740 * W, 0.534 * H
        dx_b, dy_b = 0.036 * W, 0.098 * H
        add_pulse_ring(canvas, cx_b, cy_b, (t * 2.0) % 1.0, max(dx_b, dy_b) * 1.72, C_GREEN, intensity=0.82, thickness=4)
        add_pulse_ring(canvas, cx_b, cy_b, (t * 2.0 + 0.5) % 1.0, max(dx_b, dy_b) * 1.72, C_TEAL, intensity=0.62, thickness=3)
        for k, (dr, dc) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
            p2 = (cx_b + dc * dx_b, cy_b + dr * dy_b)
            add_glow_line(canvas, (cx_b, cy_b), p2, C_GREEN, thickness=3, intensity=0.45)
            add_traveling_pulse(canvas, (cx_b, cy_b), p2, (t * 2.0 + k * 0.08) % 1.0, C_GREEN, radius=6.5, trail_steps=7, trail_len=0.30)
            np_glow = 0.5 + 0.5 * math.sin(2.0 * math.pi * (t * 2.0 - k * 0.08))
            add_glow_orb(canvas, p2[0], p2[1], 7.0, C_GREEN, intensity=0.58 * np_glow)
        # Orbiting fiery amber comet on self-loop ring
        for trail in range(6, -1, -1):
            ang = -math.pi / 2 + 2.0 * math.pi * (t * 3.0 - trail * 0.018)
            lx = cx_b + 11.0 * math.cos(ang)
            ly = cy_b - 17.0 + 11.0 * math.sin(ang)
            add_glow_orb(canvas, lx, ly, 6.2 * (1 - 0.1 * trail), C_AMBER, intensity=0.95 * (1 - 0.13 * trail))
        add_starburst(canvas, cx_b, cy_b, 16, C_AMBER, intensity=0.36, angle_rad=t * math.pi)

    _render("vid_05_grid_vs_symbol.mp4", ASSETS_DIR / "ann_03_grid_vs_symbol.png", 1560, draw)


def make_08_pipeline_hero() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        links = [
            ((0.174, 0.49), (0.228, 0.49), C_BLUE),
            ((0.378, 0.49), (0.422, 0.49), C_AMBER),
            ((0.562, 0.49), (0.608, 0.49), C_GREEN),
            ((0.772, 0.49), (0.822, 0.49), C_CYAN),
        ]
        for idx, (a, b, col) in enumerate(links):
            p1, p2 = (a[0] * W, a[1] * H), (b[0] * W, b[1] * H)
            add_glow_line(canvas, p1, p2, col, thickness=4, intensity=0.52)
            add_traveling_pulse(canvas, p1, p2, (t * 2.0 + idx * 0.22) % 1.0, col, radius=10.0, trail_steps=9, trail_len=0.35)

        # Sequential pill glow along the 5 top stage badges!
        top_badges = [
            ((0.068, 0.085, 0.155, 0.156), C_BLUE),
            ((0.258, 0.085, 0.345, 0.156), C_BLUE),
            ((0.428, 0.085, 0.562, 0.156), C_AMBER),
            ((0.625, 0.085, 0.768, 0.156), C_GREEN),
            ((0.835, 0.085, 0.958, 0.156), C_CYAN),
        ]
        for idx, (bx, col) in enumerate(top_badges):
            act = _cyc_pulse((t * 2.0) % 1.0, idx, 5, width=0.14)
            add_glow_box_border(canvas, bx, col, intensity=0.92 * act + (0.28 if idx == 3 else 0.0), thickness=4, radius_px=12)

        # Stage 4 HERO spotlight: emerald double radar + starburst + feathered sheen
        hp = 0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0)
        add_pulse_ring(canvas, 0.692 * W, 0.49 * H, (t * 1.5) % 1.0, 128, C_GREEN, intensity=0.72, thickness=4)
        add_pulse_ring(canvas, 0.692 * W, 0.49 * H, (t * 1.5 + 0.5) % 1.0, 128, C_TEAL, intensity=0.52, thickness=3)
        add_light_sweep(canvas, (t * 1.5) % 1.0, (0.56, 0.24, 0.82, 0.74), C_GREEN, band_w=0.20, intensity=0.26)
        add_starburst(canvas, 0.692 * W, 0.49 * H, 36 + 14 * hp, C_GREEN, intensity=0.78, angle_rad=t * math.pi)
        # GAT hub flare (Stage 3)
        add_starburst(canvas, 0.494 * W, 0.49 * H, 26, C_AMBER, intensity=0.62 * hp, angle_rad=-t * math.pi)
        # Decoder 3 output cubes glow sequentially
        for k in range(3):
            ph = 0.35 + 0.65 * _cyc_pulse((t * 2.0) % 1.0, k, 3, width=0.20)
            add_glow_orb(canvas, (0.892 + k * 0.032) * W, 0.465 * H, 13, C_CYAN, intensity=0.80 * ph)

    _render("vid_08_pipeline_hero.mp4", ASSETS_DIR / "ann_04_pipeline_hero.png", 1560, draw)


def make_08b_img_to_latex() -> None:
    """60 FPS motion walkthrough for Slide 9 (real anh03.jpg -> 8-neighbor grid -> step-by-step LaTeX)."""
    # Exact pixel-measured outer stage boxes on chart_08_img_to_latex_walkthrough.png
    stage_boxes = [
        ((0.026, 0.146, 0.295, 0.863), C_BLUE),
        ((0.317, 0.146, 0.608, 0.863), C_TEAL),
        ((0.631, 0.146, 0.974, 0.863), C_GREEN),
    ]
    # Stage 3 decoding step pills mapped from matplotlib y (2.66, 2.04, 1.42; h=0.50) onto outer card [0.146..0.863]
    def _y_map(y_data: float) -> float:
        # Card top y=3.98 -> 0.146, card bot y=0.52 -> 0.863
        return 0.146 + (3.98 - y_data) / (3.98 - 0.52) * (0.863 - 0.146)

    dec_rows = [
        ((0.651, _y_map(3.18), 0.955, _y_map(2.64)), C_BLUE),
        ((0.651, _y_map(2.56), 0.955, _y_map(2.02)), C_AMBER),
        ((0.651, _y_map(1.94), 0.955, _y_map(1.40)), C_TEAL),
    ]

    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Sequential glowing borders across Stages 1 -> 2 -> 3
        for idx, (bx, col) in enumerate(stage_boxes):
            act = _cyc_pulse(t, idx, 3, width=0.28)
            add_glow_box_border(canvas, bx, col, intensity=0.88 * act + 0.16, thickness=5, radius_px=20)

        # Sharp amber traveling pulses in the 2 connecting arrow gaps
        add_traveling_pulse(canvas, (0.295 * W, 0.504 * H), (0.317 * W, 0.504 * H), (t * 2.0) % 1.0, C_AMBER, radius=8.5, trail_steps=6, trail_len=0.35)
        add_traveling_pulse(canvas, (0.608 * W, 0.504 * H), (0.631 * W, 0.504 * H), (t * 2.0 + 0.35) % 1.0, C_AMBER, radius=8.5, trail_steps=6, trail_len=0.35)

        # Subtle laser scan beam across Stage 2 formula grid (no touching text outside!)
        add_scan_bar(canvas, (t * 1.5) % 1.0, (0.336, 0.394, 0.590, 0.640), C_TEAL, intensity=0.62)
        # Starburst pulse at the center 8-neighbor node over fraction bar x³/3
        hp = 0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0)
        add_starburst(canvas, 0.491 * W, 0.517 * H, 22 + 8 * hp, C_AMBER, intensity=0.72 * hp, angle_rad=t * math.pi)
        add_pulse_ring(canvas, 0.491 * W, 0.517 * H, (t * 2.0) % 1.0, 56, C_AMBER, intensity=0.58, thickness=3)

        # Sequential highlight borders along the 3 decoding step pills in Stage 3
        for k, (rbx, rcol) in enumerate(dec_rows):
            ract = _cyc_pulse((t * 2.0) % 1.0, k, 3, width=0.26)
            add_glow_box_border(canvas, rbx, rcol, intensity=0.86 * ract, thickness=4, radius_px=12)

        # Subtle light sweep across the dark LaTeX output bar
        add_light_sweep(canvas, (t * 1.5 + 0.5) % 1.0, (0.651, _y_map(1.38), 0.955, _y_map(1.07)), C_AMBER, band_w=0.22, intensity=0.34, dark_bg=True)

    _render("vid_08b_img_to_latex.mp4", ASSETS_DIR / "chart_08_img_to_latex_walkthrough.png", 1560, draw)


def make_09_densenet_flow() -> None:
    # Exact pixel-measured borders (zero overlap with Padding mask or heading B!)
    row_a_boxes = [
        (0.031, 0.166, 0.161, 0.419), (0.177, 0.166, 0.324, 0.419),
        (0.339, 0.166, 0.478, 0.419), (0.492, 0.166, 0.597, 0.419),
        (0.610, 0.166, 0.748, 0.419), (0.761, 0.166, 0.875, 0.419),
        (0.886, 0.166, 0.971, 0.419),
    ]
    row_b_boxes = [
        (0.031, 0.638, 0.145, 0.836), (0.165, 0.638, 0.311, 0.836),
        (0.331, 0.638, 0.478, 0.836), (0.498, 0.638, 0.636, 0.836),
    ]

    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Row A sequential neon box borders + arrow gap comets
        for idx, bx in enumerate(row_a_boxes):
            act = _cyc_pulse((t * 2.0) % 1.0, idx, len(row_a_boxes), width=0.14)
            col = C_AMBER if idx == 3 else C_BLUE
            add_glow_box_border(canvas, bx, col, intensity=0.88 * act, thickness=4, radius_px=14)
        xs_a = [0.161, 0.177, 0.324, 0.339, 0.478, 0.492, 0.597, 0.610, 0.748, 0.761, 0.875, 0.886]
        for i in range(0, len(xs_a), 2):
            add_traveling_pulse(canvas, (xs_a[i] * W, 0.292 * H), (xs_a[i + 1] * W, 0.292 * H),
                                (t * 2.0 + i * 0.08) % 1.0, C_CYAN, radius=7.0, trail_steps=6, trail_len=0.35)

        # Row B sequential neon emerald box borders + arrow gap pulses
        for idx, bx in enumerate(row_b_boxes):
            act = _cyc_pulse((t * 2.0) % 1.0, idx, len(row_b_boxes), width=0.18)
            add_glow_box_border(canvas, bx, C_GREEN, intensity=0.90 * act, thickness=4, radius_px=14)
        for k, (gx1, gx2) in enumerate([(0.145, 0.165), (0.311, 0.331), (0.478, 0.498)]):
            add_traveling_pulse(canvas, (gx1 * W, 0.737 * H), (gx2 * W, 0.737 * H),
                                (t * 2.0 + k * 0.22) % 1.0, C_GREEN, radius=7.0, trail_steps=6, trail_len=0.35)
        # Skip arc amber comet (compact radius to stay cleanly above orange caption!)
        arc = [((0.098 + u * (0.556 - 0.098)) * W, (0.858 + 0.044 * math.sin(math.pi * u)) * H) for u in np.linspace(0, 1, 29)]
        add_polyline_pulse(canvas, arc, (t * 2.0 + 0.25) % 1.0, C_AMBER, radius=4.8, trail_len=0.15, trail_steps=10)

    _render("vid_09_densenet_flow.mp4", ASSETS_DIR / "chart_densenet_tensor.png", 1560, draw)


def make_10_grid_8neighbor() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        cx, cy = 0.382 * W, 0.492 * H
        neighbors = [
            (0.184, 0.492), (0.282, 0.405), (0.382, 0.335), (0.488, 0.405),
            (0.584, 0.492), (0.482, 0.592), (0.382, 0.678), (0.282, 0.592),
        ]
        add_pulse_ring(canvas, cx, cy, (t * 2.0) % 1.0, 0.24 * W, C_AMBER, intensity=0.78, thickness=4)
        add_pulse_ring(canvas, cx, cy, (t * 2.0 + 0.5) % 1.0, 0.24 * W, C_CYAN, intensity=0.58, thickness=3)
        for idx, (nx, ny) in enumerate(neighbors):
            p2 = (nx * W, ny * H)
            add_glow_line(canvas, (cx, cy), p2, C_AMBER, thickness=3, intensity=0.45)
            add_traveling_pulse(canvas, (cx, cy), p2, (t * 2.0 + idx * 0.08) % 1.0, C_AMBER, radius=8.5, trail_steps=9, trail_len=0.32)
            fl = 0.4 + 0.6 * max(0.0, math.sin(2.0 * math.pi * (t * 2.0 - idx * 0.08)))
            add_starburst(canvas, p2[0], p2[1], 18 * fl, C_CYAN, intensity=0.82 * fl, angle_rad=t * math.pi)
        # Orbiting comet on self-loop ring
        for trail in range(8, -1, -1):
            ang = -math.pi / 2 + 2.0 * math.pi * (t * 3.0 - trail * 0.015)
            lx = cx + 0.044 * W * math.cos(ang)
            ly = 0.385 * H + 0.075 * H * math.sin(ang)
            add_glow_orb(canvas, lx, ly, 9.5 * (1 - 0.08 * trail), C_AMBER, intensity=0.95 * (1 - 0.10 * trail))
        add_starburst(canvas, cx, cy, 42, C_AMBER, intensity=0.88, angle_rad=t * math.pi * 0.5)
        # Pulsing red warning beacons on gray padding tiles
        wp = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0))
        add_iso_pulse_ellipse(canvas, 0.725 * W, 0.402 * H, (t * 2.0) % 1.0, 56, 32, C_RED, intensity=0.58 * wp, thickness=3)
        add_iso_pulse_ellipse(canvas, 0.855 * W, 0.502 * H, (t * 2.0 + 0.5) % 1.0, 56, 32, C_RED, intensity=0.58 * wp, thickness=3)

    _render("vid_10_grid_8neighbor.mp4", ASSETS_DIR / "ann_05_grid_8neighbor.png", 1280, draw)


def make_11_pe_before_after() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Left M2 panel: red caution border + scattered red blurring sparks
        lp = 0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0)
        add_glow_box_border(canvas, (0.042, 0.252, 0.478, 0.752), C_RED, intensity=0.48 * lp, thickness=4, radius_px=22)
        add_traveling_pulse(canvas, (0.16 * W, 0.50 * H), (0.205 * W, 0.50 * H), (t * 2.0) % 1.0, C_RED, radius=8.5, trail_steps=8, trail_len=0.34)
        add_traveling_pulse(canvas, (0.315 * W, 0.50 * H), (0.36 * W, 0.50 * H), (t * 2.0 + 0.45) % 1.0, C_RED, radius=8.5, trail_steps=8, trail_len=0.34)
        for k in range(5):
            ang = 2.0 * math.pi * (t * 2.0 + k * 0.20)
            bx = (0.415 + 0.030 * math.cos(ang)) * W
            by = (0.50 + 0.068 * math.sin(ang * 2.0)) * H
            add_glow_orb(canvas, bx, by, 18, C_RED if k % 2 == 0 else C_AMBER, intensity=0.42)

        # Right M3 panel: radiant emerald border + clean photon flow + starburst PE projection!
        add_glow_box_border(canvas, (0.522, 0.252, 0.958, 0.752), C_GREEN, intensity=0.68 + 0.22 * lp, thickness=5, radius_px=22)
        add_traveling_pulse(canvas, (0.618 * W, 0.50 * H), (0.642 * W, 0.50 * H), (t * 2.0) % 1.0, C_BLUE, radius=8.2, trail_steps=7, trail_len=0.34)
        add_traveling_pulse(canvas, (0.728 * W, 0.50 * H), (0.750 * W, 0.50 * H), (t * 2.0 + 0.30) % 1.0, C_TEAL, radius=8.2, trail_steps=7, trail_len=0.34)
        add_traveling_pulse(canvas, (0.835 * W, 0.50 * H), (0.858 * W, 0.50 * H), (t * 2.0 + 0.60) % 1.0, C_GREEN, radius=9.0, trail_steps=7, trail_len=0.34)
        add_traveling_pulse(canvas, (0.793 * W, 0.33 * H), (0.793 * W, 0.52 * H), (t * 2.0 + 0.15) % 1.0, C_GREEN, radius=8.0, trail_steps=8, trail_len=0.38)
        add_light_sweep(canvas, t, (0.74, 0.28, 0.94, 0.68), C_GREEN, band_w=0.18, intensity=0.28)
        add_pulse_ring(canvas, 0.896 * W, 0.50 * H, (t * 2.0) % 1.0, 74, C_GREEN, intensity=0.72, thickness=4)
        add_starburst(canvas, 0.896 * W, 0.50 * H, 32, C_GREEN, intensity=0.80 * lp, angle_rad=t * math.pi)

    _render("vid_11_pe_before_after.mp4", ASSETS_DIR / "ann_06_pe_before_after.png", 1560, draw)


def make_12_bias_oversmooth() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        cx, cy = 0.252 * W, 0.492 * H
        dirs = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]
        step_x, step_y = 0.118 * W, 0.195 * H
        active_idx = (t * 8.0) % 8.0
        for idx, (dc, dr) in enumerate(dirs):
            p2 = (cx + dc * step_x, cy + dr * step_y)
            d = min((idx - active_idx) % 8.0, (active_idx - idx) % 8.0)
            w_act = max(0.0, 1.0 - d / 1.35)
            if w_act > 0.06:
                add_glow_line(canvas, (cx, cy), p2, C_AMBER, thickness=4, intensity=0.82 * w_act)
                # Glow ring around destination tile
                bx0 = (0.252 + dc * 0.125 - 0.047)
                by0 = (0.492 + dr * 0.200 - 0.082)
                add_glow_box_border(canvas, (bx0, by0, bx0 + 0.094, by0 + 0.164), C_CYAN, intensity=0.72 * w_act, thickness=4, radius_px=14)
            add_traveling_pulse(canvas, (cx, cy), p2, (t * 1.0 + idx * 0.125) % 1.0, C_BLUE, radius=6.4, trail_steps=7, trail_len=0.26)
        add_starburst(canvas, cx, cy, 34, C_AMBER, intensity=0.85, angle_rad=t * math.pi)

        # Panel B: vivid cyan isometric ripples on M4 (top) + red ripples on M5 (bottom)
        add_iso_pulse_ellipse(canvas, 0.745 * W, 0.315 * H, (t * 1.5) % 1.0, 0.155 * W, 0.100 * H, C_CYAN, intensity=0.72, thickness=4)
        add_iso_pulse_ellipse(canvas, 0.745 * W, 0.315 * H, (t * 1.5 + 0.5) % 1.0, 0.155 * W, 0.100 * H, C_BLUE, intensity=0.52, thickness=3)
        add_iso_pulse_ellipse(canvas, 0.745 * W, 0.655 * H, (t * 2.0) % 1.0, 0.165 * W, 0.105 * H, C_RED, intensity=0.78, thickness=4)
        add_iso_pulse_ellipse(canvas, 0.745 * W, 0.655 * H, (t * 2.0 + 0.5) % 1.0, 0.165 * W, 0.105 * H, C_RED, intensity=0.56, thickness=3)
        # Twinkle sparkles on 4 bright gold nodes of M4
        for k, (gx, gy) in enumerate([(0.695, 0.31), (0.745, 0.28), (0.790, 0.33), (0.735, 0.36)]):
            tw = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(2.0 * math.pi * (t * 2.0 + k * 0.25)))
            add_starburst(canvas, gx * W, gy * H, 18 * tw, C_AMBER, intensity=0.80 * tw, angle_rad=t * math.pi)

    _render("vid_12_bias_oversmooth.mp4", ASSETS_DIR / "ann_07_bias_oversmooth.png", 1560, draw)


def make_13_decoder_arm() -> None:
    # Exact pixel-measured borders matching chart_decoder_arm.png
    arm_boxes = [
        (0.031, 0.152, 0.195, 0.382), (0.215, 0.152, 0.375, 0.382),
        (0.395, 0.152, 0.542, 0.382), (0.562, 0.152, 0.739, 0.382),
        (0.759, 0.152, 0.969, 0.382),
    ]

    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Row A: sequential neon borders on 5 ARM blocks + sharp pulses in 4 arrow gaps
        for idx, bx in enumerate(arm_boxes):
            act = _cyc_pulse((t * 2.0) % 1.0, idx, 5, width=0.15)
            col = C_AMBER if idx == 3 else (C_CYAN if idx == 4 else C_BLUE)
            add_glow_box_border(canvas, bx, col, intensity=0.90 * act, thickness=5, radius_px=16)
        for i, (x1, x2) in enumerate([(0.195, 0.215), (0.375, 0.395), (0.542, 0.562), (0.739, 0.759)]):
            add_traveling_pulse(canvas, (x1 * W, 0.267 * H), (x2 * W, 0.267 * H), (t * 2.0 + i * 0.18) % 1.0, C_BLUE, radius=7.0, trail_steps=6, trail_len=0.35)

        # Row B: clean bidirectional LED comets hugging bottom inner edge (never crossing text!)
        add_traveling_pulse(canvas, (0.245 * W, 0.674 * H), (0.517 * W, 0.674 * H), (t * 2.0) % 1.0, C_GREEN, radius=5.6, trail_steps=10, trail_len=0.28)
        add_traveling_pulse(canvas, (0.517 * W, 0.836 * H), (0.245 * W, 0.836 * H), (t * 2.0) % 1.0, C_VIOLET, radius=5.6, trail_steps=10, trail_len=0.28)

        # Row C: exact pixel-measured borders on fixed-decoder boxes (x: 0.554..0.969)
        p_loss = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0))
        p_beam = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(2.0 * math.pi * (t * 2.0 + 0.5)))
        add_glow_box_border(canvas, (0.554, 0.538, 0.969, 0.701), C_AMBER, intensity=0.84 * p_loss, thickness=4, radius_px=14)
        add_glow_box_border(canvas, (0.554, 0.714, 0.969, 0.884), C_BLUE, intensity=0.84 * p_beam, thickness=4, radius_px=14)
        add_light_sweep(canvas, (t * 1.0 + 0.25) % 1.0, (0.562, 0.546, 0.961, 0.693), C_AMBER, band_w=0.22, intensity=0.20)
        add_light_sweep(canvas, (t * 1.0 + 0.65) % 1.0, (0.562, 0.722, 0.961, 0.876), C_BLUE, band_w=0.22, intensity=0.18)

    _render("vid_13_decoder_arm.mp4", ASSETS_DIR / "chart_decoder_arm.png", 1560, draw)


def make_23_demo_pipeline() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Step 1: exact photo border [0.318..0.664] so scanner NEVER touches caption below!
        add_scan_bar(canvas, t, (0.014, 0.320, 0.275, 0.660), C_CYAN, intensity=0.78)
        add_glow_box_border(canvas, (0.011, 0.318, 0.278, 0.664), C_BLUE, intensity=0.72 * _cyc_pulse(t, 0, 4, 0.22), thickness=4, radius_px=8)
        # Arrow 1 -> 2
        add_traveling_pulse(canvas, (0.285 * W, 0.495 * H), (0.314 * W, 0.495 * H), (t * 2.0) % 1.0, C_AMBER, radius=8.5, trail_steps=7, trail_len=0.35)
        # Step 2: exact teal bitmap border [0.355..0.588]
        add_light_sweep(canvas, (t * 1.5) % 1.0, (0.320, 0.362, 0.608, 0.582), C_TEAL, band_w=0.18, intensity=0.38, dark_bg=True)
        add_glow_box_border(canvas, (0.315, 0.355, 0.613, 0.588), C_TEAL, intensity=0.84 * _cyc_pulse(t, 1, 4, 0.22), thickness=4, radius_px=8)
        # Arrow 2 -> 3
        add_traveling_pulse(canvas, (0.618 * W, 0.495 * H), (0.648 * W, 0.495 * H), (t * 2.0 + 0.40) % 1.0, C_AMBER, radius=8.5, trail_steps=7, trail_len=0.35)
        # Step 3: FastAPI server green radar LED
        add_pulse_ring(canvas, 0.684 * W, 0.340 * H, (t * 2.5) % 1.0, 26, C_GREEN, intensity=0.88, thickness=3, dark_bg=True)
        add_glow_orb(canvas, 0.684 * W, 0.340 * H, 10.5, C_GREEN, intensity=1.0, dark_bg=True)
        # Step 4: emerald border + starburst + sweep on rendered KaTeX formula
        add_glow_box_border(canvas, (0.653, 0.510, 0.988, 0.761), C_GREEN, intensity=0.86 * (0.45 + 0.55 * _cyc_pulse(t, 3, 4, 0.24)), thickness=5, radius_px=18)
        add_light_sweep(canvas, (t * 1.0 + 0.55) % 1.0, (0.660, 0.520, 0.980, 0.750), C_GREEN, band_w=0.20, intensity=0.26)
        add_starburst(canvas, 0.955 * W, 0.545 * H, 24, C_GREEN, intensity=0.72 * (0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0)), angle_rad=t * math.pi)

    _render("vid_23_demo_pipeline.mp4", ASSETS_DIR / "chart_07b_demo_pipeline_real.png", 1560, draw)


def make_24_sparse_future() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        hp = 0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0)
        add_glow_box_border(canvas, (0.048, 0.232, 0.456, 0.768), C_RED, intensity=0.75 * hp + 0.18, thickness=5, radius_px=10)
        add_light_sweep(canvas, (t * 1.5) % 1.0, (0.048, 0.232, 0.456, 0.768), C_RED, band_w=0.18, intensity=0.30)

        y_mid = 0.50 * H
        node_xs = [0.548, 0.592, 0.637, 0.681, 0.725, 0.770, 0.814, 0.858, 0.902, 0.946]
        top_arc = [((node_xs[0] + (node_xs[-1] - node_xs[0]) * u) * W,
                    (0.50 - 0.165 * math.sin(math.pi * u)) * H) for u in np.linspace(0, 1, 33)]
        bot_arc = [((node_xs[0] + (node_xs[-1] - node_xs[0]) * u) * W,
                    (0.50 + 0.165 * math.sin(math.pi * u)) * H) for u in np.linspace(0, 1, 33)]
        add_polyline_pulse(canvas, top_arc, (t * 2.0) % 1.0, C_TEAL, radius=9.2, trail_len=0.22, trail_steps=14)
        add_polyline_pulse(canvas, bot_arc, (t * 2.0 + 0.5) % 1.0, C_GREEN, radius=9.2, trail_len=0.22, trail_steps=14)
        add_traveling_pulse(canvas, (node_xs[0] * W, y_mid), (node_xs[-1] * W, y_mid), (t * 2.0 + 0.25) % 1.0, C_CYAN, radius=8.5, trail_steps=12, trail_len=0.24)
        # Sequential glow ripple along nodes
        for k, nx in enumerate(node_xs):
            act = _cyc_pulse((t * 2.0) % 1.0, k, len(node_xs), width=0.16)
            if act > 0.15:
                add_glow_orb(canvas, nx * W, y_mid, 12.0, C_TEAL, intensity=0.72 * act)
        add_pulse_ring(canvas, node_xs[0] * W, y_mid, (t * 2.0) % 1.0, 38, C_CYAN, intensity=0.72, thickness=3)
        add_pulse_ring(canvas, node_xs[-1] * W, y_mid, (t * 2.0 + 0.5) % 1.0, 38, C_GREEN, intensity=0.72, thickness=3)
        add_starburst(canvas, node_xs[0] * W, y_mid, 28, C_CYAN, intensity=0.80 * hp, angle_rad=t * math.pi)
        add_starburst(canvas, node_xs[-1] * W, y_mid, 28, C_GREEN, intensity=0.80 * (1.0 - 0.5 * hp), angle_rad=-t * math.pi)

    _render("vid_24_sparse_future.mp4", ASSETS_DIR / "ann_08_sparse_future.png", 1560, draw)


JOBS = [
    make_01_cover_right,
    make_04_hmer_2d_to_1d,
    make_05_grid_vs_symbol,
    make_08_pipeline_hero,
    make_08b_img_to_latex,
    make_09_densenet_flow,
    make_10_grid_8neighbor,
    make_11_pe_before_after,
    make_12_bias_oversmooth,
    make_13_decoder_arm,
    make_23_demo_pipeline,
    make_24_sparse_future,
]


def _run_job(fn):
    fn()


def main() -> None:
    MOTION_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Rendering 11 ultra-sharp 60 FPS MP4 motion visuals ({NUM_FRAMES} frames each) with 6 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        list(ex.map(_run_job, JOBS))
    total_mb = sum(p.stat().st_size for p in MOTION_DIR.glob("*.mp4")) / (1024 * 1024)
    print(f"DONE! Total 60 FPS motion MP4 size: {total_mb:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
