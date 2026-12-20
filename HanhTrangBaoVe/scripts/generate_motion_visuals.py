"""Generate 11 seamless-loop 30 FPS H.264 MP4 motion visuals with refined light/glow effects."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Callable, Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

ASSETS_DIR = Path(__file__).resolve().parents[1] / "Slide_Trinh_Chieu" / "assets"
MOTION_DIR = ASSETS_DIR / "motion"

FPS = 30
DURATION_S = 6.0
NUM_FRAMES = int(FPS * DURATION_S)  # 180 frames = exact 6.0s loop

# BGR colors
C_CYAN = (248, 189, 56)     # #38BDF8
C_BLUE = (180, 110, 25)     # rich deep sky-blue for light backgrounds
C_TEAL = (136, 148, 13)     # #0D9488
C_GREEN = (61, 155, 25)     # vibrant emerald
C_AMBER = (10, 145, 240)    # warm gold-amber
C_RED = (40, 40, 225)       # crisp crimson
C_VIOLET = (220, 70, 140)   # vivid purple
C_WHITE = (255, 255, 255)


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
                fps: int = FPS, crf: int = 23) -> None:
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
        "-preset", "medium",
        "-profile:v", "high",
        "-level", "4.1",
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
    print(f"  encoded {out_path.name} ({width}x{height}, {out_path.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# Reusable lighting primitives (work cleanly on BOTH dark & white slides!)
# ---------------------------------------------------------------------------

def _blend_patch(canvas: np.ndarray, overlay: np.ndarray, alpha_mask: np.ndarray,
                 mode: str = "mix", x0: int = 0, y0: int = 0) -> None:
    """Blend overlay onto canvas ROI using float alpha_mask in [0,1]."""
    h, w = overlay.shape[:2]
    roi = canvas[y0:y0 + h, x0:x0 + w]
    a = alpha_mask[..., None]
    if mode == "add":
        roi[:] = np.clip(roi + overlay * a, 0.0, 255.0)
    else:
        roi[:] = roi * (1.0 - a) + overlay * a


def add_glow_orb(canvas: np.ndarray, cx: float, cy: float, radius: float,
                 bgr_color: Tuple[int, int, int], intensity: float = 0.85,
                 dark_bg: bool = False) -> None:
    """Draw a luminous orb with soft outer bloom and crisp pinpoint core."""
    H, W = canvas.shape[:2]
    pad = int(radius * 3.4) + 2
    x0, x1 = max(0, int(cx) - pad), min(W, int(cx) + pad + 1)
    y0, y1 = max(0, int(cy) - pad), min(H, int(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    r2 = max(1.0, radius ** 2)
    halo = np.exp(-d2 / (2.0 * r2 * 2.2)) * (0.55 if dark_bg else 0.42) * intensity
    core = np.exp(-d2 / (2.0 * r2 * 0.24)) * intensity
    spec = np.exp(-d2 / (2.0 * r2 * 0.05)) * 0.95 * intensity

    col = np.array(bgr_color, dtype=np.float32)
    if dark_bg:
        roi = canvas[y0:y1, x0:x1]
        roi += (halo + core)[..., None] * col + spec[..., None] * 255.0
        np.clip(roi, 0.0, 255.0, out=roi)
    else:
        a = np.clip(halo + core, 0.0, 0.95)[..., None]
        roi = canvas[y0:y1, x0:x1]
        mix_col = col * (1.0 - np.clip(spec, 0.0, 0.85)[..., None]) + 255.0 * np.clip(spec, 0.0, 0.85)[..., None]
        roi[:] = roi * (1.0 - a) + mix_col * a


def add_glow_line(canvas: np.ndarray, p1: Tuple[float, float], p2: Tuple[float, float],
                  bgr_color: Tuple[int, int, int], thickness: int = 3,
                  intensity: float = 0.55, dark_bg: bool = False) -> None:
    H, W = canvas.shape[:2]
    pad = thickness * 6 + 6
    x0 = max(0, int(min(p1[0], p2[0])) - pad)
    x1 = min(W, int(max(p1[0], p2[0])) + pad)
    y0 = max(0, int(min(p1[1], p2[1])) - pad)
    y1 = min(H, int(max(p1[1], p2[1])) + pad)
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    cv2.line(mask, (int(p1[0] - x0), int(p1[1] - y0)), (int(p2[0] - x0), int(p2[1] - y0)),
             1.0, max(1, thickness), cv2.LINE_AA)
    blur = cv2.GaussianBlur(mask, (0, 0), max(1.5, thickness * 1.9))
    a = np.clip((blur * 0.8 + mask * 0.5) * intensity, 0.0, 0.9)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[y0:y1, x0:x1]
    if dark_bg:
        np.clip(roi + a * col, 0.0, 255.0, out=roi)
    else:
        roi[:] = roi * (1.0 - a) + col * a


def add_traveling_pulse(canvas: np.ndarray, p1: Tuple[float, float], p2: Tuple[float, float],
                        phase: float, bgr_color: Tuple[int, int, int],
                        radius: float = 7.0, trail_steps: int = 6,
                        trail_len: float = 0.22, dark_bg: bool = False) -> None:
    """Luminous photon dot with fading comet tail along p1 -> p2."""
    p = phase % 1.0
    # Smoothly fade in at start and fade out at end
    edge_fade = math.sin(math.pi * p) ** 0.45
    for k in range(trail_steps, -1, -1):
        frac = k / max(1, trail_steps)
        pk = p - frac * trail_len
        if pk < 0.0 or pk > 1.0:
            continue
        x = p1[0] + (p2[0] - p1[0]) * pk
        y = p1[1] + (p2[1] - p1[1]) * pk
        w_rad = radius * (1.0 - 0.52 * frac)
        w_int = edge_fade * (1.0 - 0.72 * frac) * (0.95 if k == 0 else 0.65)
        add_glow_orb(canvas, x, y, w_rad, bgr_color, intensity=w_int, dark_bg=dark_bg)


def add_polyline_pulse(canvas: np.ndarray, pts: Sequence[Tuple[float, float]],
                       phase: float, bgr_color: Tuple[int, int, int],
                       radius: float = 7.0, trail_len: float = 0.14,
                       dark_bg: bool = False) -> None:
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
    fade = math.sin(math.pi * p) ** 0.35
    for k in range(6, -1, -1):
        pk = p - (k / 6.0) * trail_len
        if 0.0 <= pk <= 1.0:
            x, y = sample(pk)
            add_glow_orb(canvas, x, y, radius * (1.0 - 0.45 * k / 6.0), bgr_color,
                         intensity=fade * (1.0 - 0.72 * k / 6.0), dark_bg=dark_bg)


def add_pulse_ring(canvas: np.ndarray, cx: float, cy: float, phase: float,
                   max_r: float, bgr_color: Tuple[int, int, int],
                   intensity: float = 0.55, thickness: int = 3, dark_bg: bool = False) -> None:
    p = phase % 1.0
    r = max(3.0, p * max_r)
    alpha_val = (1.0 - p) ** 1.4 * intensity
    if alpha_val < 0.02:
        return
    H, W = canvas.shape[:2]
    pad = int(r) + thickness * 4 + 6
    x0, x1 = max(0, int(cx) - pad), min(W, int(cx) + pad + 1)
    y0, y1 = max(0, int(cy) - pad), min(H, int(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    cv2.circle(m, (int(cx - x0), int(cy - y0)), int(r), 1.0, thickness, cv2.LINE_AA)
    blur = cv2.GaussianBlur(m, (0, 0), 3.0)
    a = np.clip((m * 0.65 + blur * 0.85) * alpha_val, 0.0, 0.9)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[y0:y1, x0:x1]
    if dark_bg:
        np.clip(roi + a * col, 0.0, 255.0, out=roi)
    else:
        roi[:] = roi * (1.0 - a) + col * a


def add_light_sweep(canvas: np.ndarray, phase: float,
                    roi_norm: Tuple[float, float, float, float],
                    bgr_color: Tuple[int, int, int] = C_CYAN,
                    band_w: float = 0.16, intensity: float = 0.22,
                    dark_bg: bool = False) -> None:
    """Smooth feathered diagonal keynote light sweep with ZERO hard rectangular edges."""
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
    # Smooth cosine/sine edge feathering to 0 on ALL 4 borders
    fx = np.maximum(0.0, np.sin(np.pi * xs)) ** 0.75
    fy = np.maximum(0.0, np.sin(np.pi * ys)) ** 0.75
    feather = fx * fy
    a = (band * feather * intensity)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[y0:y1, x0:x1]
    if dark_bg:
        np.clip(roi + a * col, 0.0, 255.0, out=roi)
    else:
        roi[:] = roi * (1.0 - a) + col * a


def add_iso_pulse_ellipse(canvas: np.ndarray, cx: float, cy: float, phase: float,
                          max_rx: float, max_ry: float, bgr_color: Tuple[int, int, int],
                          intensity: float = 0.55, thickness: int = 3) -> None:
    """Expanding isometric ellipse ripple matching tilted 3D grids."""
    p = phase % 1.0
    rx = max(4, int(p * max_rx))
    ry = max(3, int(p * max_ry))
    alpha_val = (1.0 - p) ** 1.15 * intensity
    if alpha_val < 0.02:
        return
    H, W = canvas.shape[:2]
    pad_x, pad_y = rx + 18, ry + 18
    x0, x1 = max(0, int(cx) - pad_x), min(W, int(cx) + pad_x + 1)
    y0, y1 = max(0, int(cy) - pad_y), min(H, int(cy) + pad_y + 1)
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    cv2.ellipse(m, (int(cx - x0), int(cy - y0)), (rx, ry), 0, 0, 360, 1.0, thickness, cv2.LINE_AA)
    blur = cv2.GaussianBlur(m, (0, 0), 3.0)
    a = np.clip((m * 0.65 + blur * 0.85) * alpha_val, 0.0, 0.9)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[y0:y1, x0:x1]
    roi[:] = roi * (1.0 - a) + col * a


def add_scan_bar(canvas: np.ndarray, phase: float,
                 roi_norm: Tuple[float, float, float, float],
                 bgr_color: Tuple[int, int, int] = C_CYAN,
                 intensity: float = 0.45) -> None:
    """Crisp horizontal OCR scanner bar sweeping smoothly left-to-right."""
    H, W = canvas.shape[:2]
    x0 = max(0, int(roi_norm[0] * W))
    y0 = max(0, int(roi_norm[1] * H))
    x1 = min(W, int(roi_norm[2] * W))
    y1 = min(H, int(roi_norm[3] * H))
    rw = x1 - x0
    if rw <= 4:
        return
    p = 0.5 - 0.5 * math.cos(2.0 * math.pi * phase)  # smooth bounce loop
    sx = x0 + p * rw
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    dist = np.abs(xs - sx)
    line = np.exp(-(dist ** 2) / (2.0 * 3.0 ** 2))
    trail = np.exp(-(dist ** 2) / (2.0 * 24.0 ** 2)) * 0.35
    a = np.clip((line + trail) * intensity, 0.0, 0.78)[..., None]
    col = np.array(bgr_color, dtype=np.float32)
    roi = canvas[y0:y1, x0:x1]
    roi[:] = roi * (1.0 - a) + col * a


def _render(name: str, src_path: Path, target_w: int,
            draw_fn: Callable[[np.ndarray, float, int, int], None],
            crf: int = 23) -> None:
    base_u8 = _load_bgr(src_path, target_w)
    H, W = base_u8.shape[:2]
    base_f = base_u8.astype(np.float32)

    def gen():
        for i in range(NUM_FRAMES):
            t = i / NUM_FRAMES  # exact [0, 1) seamless periodic phase
            canvas = base_f.copy()
            draw_fn(canvas, t, W, H)
            yield np.clip(canvas, 0, 255).astype(np.uint8)

    _encode_mp4(gen(), MOTION_DIR / name, W, H, fps=FPS, crf=crf)


# ---------------------------------------------------------------------------
# 11 Bespoke Slide Animations
# ---------------------------------------------------------------------------

def make_01_cover_right() -> None:
    """Right empty graphic panel of Slide 1 & Slide 25 (x >= 0.66375, zero text overlap!)."""
    im = Image.open(ASSETS_DIR / "img_01_cover_bg.jpg").convert("RGB")
    w, h = im.size
    x_start = int(round(w * (8.85 / 13.333)))
    crop = im.crop((x_start, 0, w, h))
    # Resize cleanly to 560 x 938 (even, exact aspect ratio of 4.483" x 7.5")
    cw, ch = 560, 938
    crop = crop.resize((cw, ch), Image.Resampling.LANCZOS)
    poster_path = MOTION_DIR / "poster_01_cover_right.jpg"
    MOTION_DIR.mkdir(parents=True, exist_ok=True)
    crop.save(poster_path, quality=94)

    base_f = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR).astype(np.float32)

    # Approximate luminous GNN node coordinates within the right cropped artwork (0..1)
    nodes = [
        (0.29, 0.37, C_CYAN), (0.29, 0.56, C_CYAN), (0.48, 0.25, C_CYAN),
        (0.42, 0.44, C_AMBER), (0.50, 0.52, C_CYAN), (0.40, 0.66, C_CYAN),
        (0.67, 0.31, C_AMBER), (0.65, 0.49, C_AMBER), (0.69, 0.64, C_CYAN),
        (0.84, 0.24, C_AMBER), (0.86, 0.42, C_CYAN), (0.83, 0.59, C_AMBER),
        (0.76, 0.74, C_CYAN), (0.94, 0.36, C_CYAN), (0.93, 0.54, C_AMBER),
    ]
    edges = [
        (0, 2), (0, 3), (1, 3), (1, 4), (1, 5), (2, 3), (2, 6), (3, 4),
        (3, 6), (3, 7), (4, 5), (4, 7), (4, 8), (5, 8), (6, 7), (6, 9),
        (6, 10), (7, 8), (7, 10), (7, 11), (8, 11), (8, 12), (9, 10),
        (9, 13), (10, 11), (10, 13), (10, 14), (11, 12), (11, 14), (13, 14),
    ]
    # Floating ambient neural bokeh specks
    rng = np.random.default_rng(2026)
    specks = [(float(rng.uniform(0.08, 0.96)), float(rng.uniform(0.14, 0.86)),
               float(rng.uniform(0.015, 0.035)), float(rng.uniform(0, 1)),
               C_CYAN if i % 3 else C_AMBER, int(rng.choice([1, 2])))
              for i in range(18)]

    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Seamless feathered sheen across the graph (zero box clipping!)
        add_light_sweep(canvas, t, (0.02, 0.08, 0.99, 0.92), C_CYAN, band_w=0.16, intensity=0.20, dark_bg=True)
        # Pulse rings on hero hub nodes
        add_pulse_ring(canvas, 0.42 * W, 0.44 * H, (t * 2.0) % 1.0, 82, C_CYAN, intensity=0.38, thickness=2, dark_bg=True)
        add_pulse_ring(canvas, 0.65 * W, 0.49 * H, (t * 2.0 + 0.5) % 1.0, 96, C_AMBER, intensity=0.40, thickness=2, dark_bg=True)
        # Traveling photons along edges
        for idx, (a, b) in enumerate(edges):
            if idx % 2 == 0:
                p1 = (nodes[a][0] * W, nodes[a][1] * H)
                p2 = (nodes[b][0] * W, nodes[b][1] * H)
                ph = (t * 2.0 + idx * 0.13) % 1.0
                add_traveling_pulse(canvas, p1, p2, ph, nodes[b][2], radius=5.2, trail_steps=5, trail_len=0.25, dark_bg=True)
        # Breathing node halos
        for idx, (nx, ny, col) in enumerate(nodes):
            pulse = 0.55 + 0.45 * math.sin(2.0 * math.pi * (t * 2.0 + idx * 0.17))
            add_glow_orb(canvas, nx * W, ny * H, 10.0 + 4.0 * pulse, col, intensity=0.62 * pulse + 0.20, dark_bg=True)
        # Drifting bokeh dust
        for sx, sy, amp, ph0, col, mult in specks:
            ang = 2.0 * math.pi * (t * mult + ph0)
            px = (sx + amp * math.cos(ang)) * W
            py = (sy + amp * 0.7 * math.sin(ang)) * H
            tw = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(ang * 2.0))
            add_glow_orb(canvas, px, py, 3.8, col, intensity=0.48 * tw, dark_bg=True)

    def gen():
        for i in range(NUM_FRAMES):
            t = i / NUM_FRAMES
            canvas = base_f.copy()
            draw(canvas, t, cw, ch)
            yield np.clip(canvas, 0, 255).astype(np.uint8)

    _encode_mp4(gen(), MOTION_DIR / "vid_01_cover_right.mp4", cw, ch, fps=FPS, crf=22)


def make_04_hmer_2d_to_1d() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Stage 1 (2D tablet): smooth diagonal sheen sweep (strictly feathered inside artwork)
        add_light_sweep(canvas, (t * 1.0) % 1.0, (0.06, 0.28, 0.31, 0.72), C_BLUE, band_w=0.18, intensity=0.22)
        # Stage 2 (spatial tree): gentle radial pulse waves expanding from exact root node (0.498, 0.340)
        pulse = 0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0)
        add_pulse_ring(canvas, 0.498 * W, 0.340 * H, (t * 2.0) % 1.0, 48, C_BLUE, intensity=0.52, thickness=3)
        add_pulse_ring(canvas, 0.498 * W, 0.340 * H, (t * 2.0 + 0.5) % 1.0, 48, C_TEAL, intensity=0.40, thickness=2)
        add_glow_orb(canvas, 0.498 * W, 0.340 * H, 10 + 3 * pulse, C_CYAN, intensity=0.58)
        # Soft luminous shimmer on the straight middle dashed connector (exact y = 0.495)
        add_traveling_pulse(canvas, (0.318 * W, 0.495 * H), (0.415 * W, 0.495 * H), (t * 2.0) % 1.0, C_TEAL, radius=5.6, trail_steps=4, trail_len=0.26)
        add_traveling_pulse(canvas, (0.582 * W, 0.495 * H), (0.675 * W, 0.495 * H), (t * 2.0 + 0.35) % 1.0, C_AMBER, radius=5.6, trail_steps=4, trail_len=0.26)
        # Stage 3 (1D tokens): sequential amber beacon gliding left -> right across the 8 cubes
        tok_pos = (t * 2.0) % 1.0
        tx = (0.692 + tok_pos * 0.236) * W
        add_glow_orb(canvas, tx, 0.495 * H, 14, C_AMBER, intensity=0.52)
        # Subtle sheen over the exact LaTeX example pill
        add_light_sweep(canvas, (t * 1.0) % 1.0, (0.74, 0.08, 0.88, 0.20), C_GREEN, band_w=0.24, intensity=0.22)

    _render("vid_04_hmer_2d_to_1d.mp4", ASSETS_DIR / "ann_02_hmer_2d_to_1d.png", 1200, draw)


def make_05_grid_vs_symbol() -> None:
    # Real CROHME 2019 expression: detect exact red-box centers automatically via color mask!
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Panel A exact center-to-center coordinates matching ann_03_grid_vs_symbol.png (no floating orbs!)
        # Measured directly on 1220x446 rendered image of UN19wb_1117_em_1137
        sym_pts = [
            (0.089, 0.422),  # left i
            (0.089, 0.630),  # left k+i
            (0.205, 0.440),  # =
            (0.268, 0.435),  # 1
            (0.326, 0.456),  # minus
            (0.405, 0.376),  # right k
            (0.415, 0.605),  # right k+i
        ]
        sym_edges = [(0, 1), (0, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
        for idx, (a, b) in enumerate(sym_edges):
            p1 = (sym_pts[a][0] * W, sym_pts[a][1] * H)
            p2 = (sym_pts[b][0] * W, sym_pts[b][1] * H)
            add_traveling_pulse(canvas, p1, p2, (t * 2.0 + idx * 0.16) % 1.0, C_RED, radius=5.0, trail_steps=4, trail_len=0.24)

        # Panel B: subtle crisp breathing ripple from exact green hub (zero boxy header sweep, keep '=' readable!)
        cx_b, cy_b = 0.740 * W, 0.534 * H
        dx_b, dy_b = 0.036 * W, 0.098 * H
        add_pulse_ring(canvas, cx_b, cy_b, (t * 2.0) % 1.0, max(dx_b, dy_b) * 1.55, C_GREEN, intensity=0.68, thickness=3)
        add_pulse_ring(canvas, cx_b, cy_b, (t * 2.0 + 0.5) % 1.0, max(dx_b, dy_b) * 1.55, C_TEAL, intensity=0.45, thickness=2)
        for k, (dr, dc) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
            p2 = (cx_b + dc * dx_b, cy_b + dr * dy_b)
            add_traveling_pulse(canvas, (cx_b, cy_b), p2, (t * 2.0 + k * 0.08) % 1.0, C_GREEN, radius=4.8, trail_steps=4, trail_len=0.26)
        # Orbiting amber dot on self-loop ring above center
        ang = -math.pi / 2 + 2.0 * math.pi * t * 3.0
        lx = cx_b + 8.5 * math.cos(ang)
        ly = cy_b - 13.0 + 8.5 * math.sin(ang)
        add_glow_orb(canvas, lx, ly, 4.8, C_AMBER, intensity=0.90)

    _render("vid_05_grid_vs_symbol.mp4", ASSETS_DIR / "ann_03_grid_vs_symbol.png", 1220, draw)


def make_08_pipeline_hero() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Four inter-stage arrows
        links = [
            ((0.175, 0.49), (0.228, 0.49), C_BLUE),
            ((0.378, 0.49), (0.422, 0.49), C_AMBER),
            ((0.562, 0.49), (0.608, 0.49), C_GREEN),
            ((0.772, 0.49), (0.822, 0.49), C_CYAN),
        ]
        # Flowing data wave moving stage 1 -> 5
        for idx, (a, b, col) in enumerate(links):
            p1, p2 = (a[0] * W, a[1] * H), (b[0] * W, b[1] * H)
            add_glow_line(canvas, p1, p2, col, thickness=2, intensity=0.35)
            add_traveling_pulse(canvas, p1, p2, (t * 2.0 + idx * 0.22) % 1.0, col, radius=7.5, trail_steps=5, trail_len=0.30)

        # Highlight HERO Stage 4 (2D Pos. Encoding AFTER GAT) with feathered emerald aura (zero box edges!)
        hero_pulse = 0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0)
        add_pulse_ring(canvas, 0.69 * W, 0.49 * H, (t * 1.0) % 1.0, 96, C_GREEN, intensity=0.52, thickness=3)
        add_light_sweep(canvas, (t * 1.5) % 1.0, (0.56, 0.24, 0.82, 0.74), C_GREEN, band_w=0.22, intensity=0.22 * (0.65 + 0.35 * hero_pulse))
        # Subtle GAT hub shimmer (Stage 3)
        add_glow_orb(canvas, 0.494 * W, 0.49 * H, 13 + 3 * hero_pulse, C_AMBER, intensity=0.40)
        # Decoder token output shimmer (Stage 5)
        for k in range(3):
            ph = 0.5 + 0.5 * math.sin(2.0 * math.pi * (t * 2.0 - k * 0.2))
            add_glow_orb(canvas, (0.892 + k * 0.032) * W, 0.465 * H, 9.5, C_CYAN, intensity=0.52 * ph)

    _render("vid_08_pipeline_hero.mp4", ASSETS_DIR / "ann_04_pipeline_hero.png", 1220, draw)


def make_09_densenet_flow() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Row A spine: flow across 7 boxes
        xs_a = [0.155, 0.180, 0.307, 0.330, 0.478, 0.502, 0.592, 0.616, 0.742, 0.766, 0.873, 0.892]
        y_a = 0.285 * H
        for i in range(0, len(xs_a), 2):
            p1, p2 = (xs_a[i] * W, y_a), (xs_a[i + 1] * W, y_a)
            add_traveling_pulse(canvas, p1, p2, (t * 2.0 + i * 0.08) % 1.0, C_BLUE, radius=6.8, trail_steps=4, trail_len=0.35)
        # Gentle sheen gliding left->right over Row A
        add_light_sweep(canvas, (t * 1.0) % 1.0, (0.03, 0.16, 0.97, 0.42), C_CYAN, band_w=0.10, intensity=0.20)

        # Row B bottleneck: crisp pulses ONLY on the 3 horizontal green arrow gaps (zero text overlap!)
        y_b = 0.728 * H
        for k, (gx1, gx2) in enumerate([(0.150, 0.175), (0.310, 0.335), (0.470, 0.496)]):
            add_traveling_pulse(canvas, (gx1 * W, y_b), (gx2 * W, y_b), (t * 2.0 + k * 0.22) % 1.0, C_GREEN, radius=6.0, trail_steps=4, trail_len=0.35)
        # Subtle curved skip connection X -> Concat (tight radius so it never touches caption below)
        arc = []
        for s in range(25):
            u = s / 24.0
            ax = (0.098 + u * (0.556 - 0.098)) * W
            ay = (0.86 + 0.068 * math.sin(math.pi * u)) * H
            arc.append((ax, ay))
        add_polyline_pulse(canvas, arc, (t * 2.0 + 0.25) % 1.0, C_AMBER, radius=4.8, trail_len=0.14)

    _render("vid_09_densenet_flow.mp4", ASSETS_DIR / "chart_densenet_tensor.png", 1220, draw)


def make_10_grid_8neighbor() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Center isometric yellow tile coordinates inside ann_05_grid_8neighbor.png
        cx, cy = 0.382 * W, 0.492 * H
        neighbors = [
            (0.184, 0.492), (0.282, 0.405), (0.382, 0.335), (0.488, 0.405),
            (0.584, 0.492), (0.482, 0.592), (0.382, 0.678), (0.282, 0.592),
        ]
        # Ripple outward from center node
        add_pulse_ring(canvas, cx, cy, (t * 2.0) % 1.0, 0.21 * W, C_AMBER, intensity=0.52, thickness=3)
        for idx, (nx, ny) in enumerate(neighbors):
            p2 = (nx * W, ny * H)
            add_traveling_pulse(canvas, (cx, cy), p2, (t * 2.0 + idx * 0.09) % 1.0, C_AMBER, radius=6.8, trail_steps=5, trail_len=0.28)
            add_glow_orb(canvas, p2[0], p2[1], 7.0, C_CYAN, intensity=0.35 + 0.35 * max(0.0, math.sin(2.0 * math.pi * (t * 2.0 - idx * 0.09))))

        # Self-loop orbital glow above center tile
        ang = -math.pi / 2 + 2.0 * math.pi * t * 3.0
        lx = cx + 0.044 * W * math.cos(ang)
        ly = 0.385 * H + 0.075 * H * math.sin(ang)
        add_glow_orb(canvas, lx, ly, 7.5, C_AMBER, intensity=0.92)
        add_glow_orb(canvas, cx, cy, 15.0, C_AMBER, intensity=0.58)

        # Gentle red warning shimmer on gray padding tiles (right side)
        wp = 0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0)
        add_glow_orb(canvas, 0.725 * W, 0.402 * H, 26, C_RED, intensity=0.22 * wp)
        add_glow_orb(canvas, 0.855 * W, 0.502 * H, 26, C_RED, intensity=0.22 * wp)

    _render("vid_10_grid_8neighbor.mp4", ASSETS_DIR / "ann_05_grid_8neighbor.png", 1040, draw)


def make_11_pe_before_after() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # LEFT (M2: PE Before GAT -> blurred red/amber pulse)
        add_traveling_pulse(canvas, (0.16 * W, 0.50 * H), (0.205 * W, 0.50 * H), (t * 2.0) % 1.0, C_RED, radius=6.5, trail_len=0.32)
        add_traveling_pulse(canvas, (0.315 * W, 0.50 * H), (0.36 * W, 0.50 * H), (t * 2.0 + 0.45) % 1.0, C_RED, radius=6.5, trail_len=0.32)
        # Scattered blurring shimmer on M2 blurred output
        for k in range(4):
            ang = 2.0 * math.pi * (t * 2.0 + k * 0.25)
            bx = (0.415 + 0.025 * math.cos(ang)) * W
            by = (0.50 + 0.055 * math.sin(ang * 2.0)) * H
            add_glow_orb(canvas, bx, by, 14, C_RED if k % 2 == 0 else C_AMBER, intensity=0.30)

        # RIGHT (M3: PE AFTER GAT -> crisp emerald flow + sparkling 2D PE grid)
        add_traveling_pulse(canvas, (0.618 * W, 0.50 * H), (0.642 * W, 0.50 * H), (t * 2.0) % 1.0, C_BLUE, radius=6.5, trail_len=0.32)
        add_traveling_pulse(canvas, (0.728 * W, 0.50 * H), (0.750 * W, 0.50 * H), (t * 2.0 + 0.30) % 1.0, C_TEAL, radius=6.5, trail_len=0.32)
        add_traveling_pulse(canvas, (0.835 * W, 0.50 * H), (0.858 * W, 0.50 * H), (t * 2.0 + 0.60) % 1.0, C_GREEN, radius=7.0, trail_len=0.32)
        # Crisp downward 2D PE overlay shimmer onto the M3 feature grid
        p_down = (t * 2.0 + 0.15) % 1.0
        add_traveling_pulse(canvas, (0.793 * W, 0.34 * H), (0.793 * W, 0.52 * H), p_down, C_GREEN, radius=6.5, trail_len=0.35)
        add_light_sweep(canvas, t, (0.75, 0.29, 0.94, 0.68), C_GREEN, band_w=0.18, intensity=0.22)
        add_pulse_ring(canvas, 0.896 * W, 0.50 * H, (t * 2.0) % 1.0, 56, C_GREEN, intensity=0.50, thickness=2)

    _render("vid_11_pe_before_after.mp4", ASSETS_DIR / "ann_06_pe_before_after.png", 1220, draw)


def make_12_bias_oversmooth() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Left panel: exact center of orange tile (0.252, 0.492) & 8 exact compass arrows
        cx, cy = 0.252 * W, 0.492 * H
        dirs = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]
        step_x, step_y = 0.118 * W, 0.195 * H
        active_idx = (t * 8.0) % 8.0
        for idx, (dc, dr) in enumerate(dirs):
            p2 = (cx + dc * step_x, cy + dr * step_y)
            d = min((idx - active_idx) % 8.0, (active_idx - idx) % 8.0)
            w_act = max(0.0, 1.0 - d / 1.4)
            if w_act > 0.08:
                add_glow_line(canvas, (cx, cy), p2, C_AMBER, thickness=2, intensity=0.55 * w_act)
            add_traveling_pulse(canvas, (cx, cy), p2, (t * 1.0 + idx * 0.125) % 1.0, C_BLUE, radius=4.8, trail_steps=4, trail_len=0.22)
        add_glow_orb(canvas, cx, cy, 12, C_AMBER, intensity=0.42 + 0.22 * math.sin(2.0 * math.pi * t * 2.0))

        # Right panel: feathered emerald/cyan shimmer on M4 top grid + isometric red ellipse ripples on M5 bottom grid!
        add_iso_pulse_ellipse(canvas, 0.745 * W, 0.315 * H, (t * 1.0) % 1.0, 0.14 * W, 0.09 * H, C_CYAN, intensity=0.50, thickness=3)
        add_iso_pulse_ellipse(canvas, 0.745 * W, 0.655 * H, (t * 2.0) % 1.0, 0.15 * W, 0.095 * H, C_RED, intensity=0.56, thickness=3)
        add_iso_pulse_ellipse(canvas, 0.745 * W, 0.655 * H, (t * 2.0 + 0.5) % 1.0, 0.15 * W, 0.095 * H, C_RED, intensity=0.42, thickness=2)

    _render("vid_12_bias_oversmooth.mp4", ASSETS_DIR / "ann_07_bias_oversmooth.png", 1220, draw)


def make_13_decoder_arm() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Row A ARM: exact pixel-measured 4 arrow gaps
        y_a = 0.275 * H
        for i, (x1, x2) in enumerate([(0.189, 0.208), (0.362, 0.381), (0.524, 0.543), (0.714, 0.733)]):
            add_traveling_pulse(canvas, (x1 * W, y_a), (x2 * W, y_a), (t * 2.0 + i * 0.18) % 1.0, C_BLUE, radius=5.2, trail_steps=4, trail_len=0.35)

        # Row B Bidirectional: strictly INSIDE the rounded L2R [0.552..0.679] & R2L [0.711..0.838] borders
        add_traveling_pulse(canvas, (0.232 * W, 0.571 * H), (0.518 * W, 0.571 * H), (t * 2.0) % 1.0, C_GREEN, radius=4.8, trail_steps=5, trail_len=0.18)
        add_traveling_pulse(canvas, (0.518 * W, 0.819 * H), (0.232 * W, 0.819 * H), (t * 2.0) % 1.0, C_VIOLET, radius=4.8, trail_steps=5, trail_len=0.18)

        # Row C Loss & Beam Search: softly feathered inner sweep strictly inside each rounded box
        add_light_sweep(canvas, (t * 1.0 + 0.25) % 1.0, (0.565, 0.555, 0.945, 0.675), C_AMBER, band_w=0.22, intensity=0.20)
        add_light_sweep(canvas, (t * 1.0 + 0.65) % 1.0, (0.565, 0.745, 0.945, 0.865), C_BLUE, band_w=0.22, intensity=0.18)

    _render("vid_13_decoder_arm.mp4", ASSETS_DIR / "chart_decoder_arm.png", 1220, draw)


def make_23_demo_pipeline() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Step 1: OCR scanner bar sweeping smoothly over real paper photo anh04.jpg
        add_scan_bar(canvas, t, (0.015, 0.315, 0.285, 0.665), C_CYAN, intensity=0.48)
        # Arrow 1 -> 2
        add_traveling_pulse(canvas, (0.292 * W, 0.495 * H), (0.318 * W, 0.495 * H), (t * 2.0) % 1.0, C_AMBER, radius=6.8, trail_len=0.35)
        # Step 2: crisp light sweep across real black-bg normalized CROHME bitmap
        add_light_sweep(canvas, (t * 1.0 + 0.25) % 1.0, (0.326, 0.39, 0.608, 0.59), C_TEAL, band_w=0.18, intensity=0.28, dark_bg=True)
        # Arrow 2 -> 3
        add_traveling_pulse(canvas, (0.618 * W, 0.495 * H), (0.648 * W, 0.495 * H), (t * 2.0 + 0.40) % 1.0, C_AMBER, radius=6.8, trail_len=0.35)
        # Step 3: FastAPI server status indicator dot glowing green
        st_pulse = 0.55 + 0.45 * math.sin(2.0 * math.pi * t * 3.0)
        add_glow_orb(canvas, 0.680 * W, 0.325 * H, 8.5, C_GREEN, intensity=0.90 * st_pulse, dark_bg=True)
        # Step 4: emerald sheen over rendered KaTeX output
        add_light_sweep(canvas, (t * 1.0 + 0.55) % 1.0, (0.655, 0.52, 0.985, 0.76), C_GREEN, band_w=0.18, intensity=0.22)

    _render("vid_23_demo_pipeline.mp4", ASSETS_DIR / "chart_07b_demo_pipeline_real.png", 1220, draw)


def make_24_sparse_future() -> None:
    def draw(canvas: np.ndarray, t: float, W: int, H: int) -> None:
        # Left: Dense O(N^2) matrix breathing red glow (feathered softly)
        hp = 0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0)
        add_light_sweep(canvas, (t * 1.5) % 1.0, (0.04, 0.21, 0.465, 0.79), C_RED, band_w=0.18, intensity=0.26)
        add_glow_orb(canvas, 0.252 * W, 0.50 * H, 42, C_RED, intensity=0.24 * hp)

        # Right: Sparse GAT O(N) smooth teal/emerald particles strictly on outer arcs & central node line
        y_mid = 0.50 * H
        node_xs = [0.548, 0.592, 0.637, 0.681, 0.725, 0.770, 0.814, 0.858, 0.902, 0.946]
        top_arc = [((node_xs[0] + (node_xs[-1] - node_xs[0]) * u) * W,
                    (0.50 - 0.165 * math.sin(math.pi * u)) * H) for u in np.linspace(0, 1, 29)]
        bot_arc = [((node_xs[0] + (node_xs[-1] - node_xs[0]) * u) * W,
                    (0.50 + 0.165 * math.sin(math.pi * u)) * H) for u in np.linspace(0, 1, 29)]
        add_polyline_pulse(canvas, top_arc, (t * 2.0) % 1.0, C_TEAL, radius=6.4, trail_len=0.14)
        add_polyline_pulse(canvas, bot_arc, (t * 2.0 + 0.5) % 1.0, C_GREEN, radius=6.4, trail_len=0.14)
        add_traveling_pulse(canvas, (node_xs[0] * W, y_mid), (node_xs[-1] * W, y_mid), (t * 2.0 + 0.25) % 1.0, C_TEAL, radius=6.2, trail_len=0.16)
        # Subtle breathing glow on the 2 outer endpoints
        add_pulse_ring(canvas, node_xs[0] * W, y_mid, (t * 2.0) % 1.0, 26, C_CYAN, intensity=0.45, thickness=2)
        add_pulse_ring(canvas, node_xs[-1] * W, y_mid, (t * 2.0 + 0.5) % 1.0, 26, C_GREEN, intensity=0.45, thickness=2)

    _render("vid_24_sparse_future.mp4", ASSETS_DIR / "ann_08_sparse_future.png", 1200, draw)


def main() -> None:
    MOTION_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Generating 11 seamless-loop 30 FPS MP4 motion visuals into {MOTION_DIR} ...")
    make_01_cover_right()
    make_04_hmer_2d_to_1d()
    make_05_grid_vs_symbol()
    make_08_pipeline_hero()
    make_09_densenet_flow()
    make_10_grid_8neighbor()
    make_11_pe_before_after()
    make_12_bias_oversmooth()
    make_13_decoder_arm()
    make_23_demo_pipeline()
    make_24_sparse_future()
    total_mb = sum(p.stat().st_size for p in MOTION_DIR.glob("*.mp4")) / (1024 * 1024)
    print(f"DONE! Total motion MP4 size: {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
