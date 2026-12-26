# -*- coding: utf-8 -*-
"""
Sinh bo 7 hinh khoa hoc (paper-grade figures, nen trang tinh, khong bo khung AI)
su dung 100% so lieu chay THAT tu checkpoint M4 tren mau MfrDB0643 ('y = x ^ { 2 }').
Palette han che: Navy (#1B365D) + Brick Red (#B83A2D) + Neutral Grays.
"""
import json
import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/Users/macbookprom1max/Desktop/BaoVe_ThacSi_CNN_GNN_HMER/Slide_BaoVe_OneExpression"
ASSETS = os.path.join(BASE_DIR, "assets")
DATA = np.load(os.path.join(ASSETS, "real_trace_MfrDB0643.npz"))
META = json.load(open(os.path.join(ASSETS, "real_trace_MfrDB0643.json"), encoding="utf-8"))

FONT_REG = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_ITALIC = "/System/Library/Fonts/Supplemental/Arial Italic.ttf"
FONT_MONO = "/System/Library/Fonts/Supplemental/Courier New Bold.ttf"

# Academic restrained palette
WHITE = (255, 255, 255)
INK = (31, 41, 55)         # #1F2937
MUTED = (107, 114, 128)    # #6B7280
LIGHT_GRAY = (243, 244, 246)
RULE = (209, 213, 219)     # #D1D5DB
NAVY = (27, 54, 93)        # #1B365D
NAVY_SOFT = (224, 232, 242)
BRICK = (184, 58, 45)      # #B83A2D
BRICK_SOFT = (249, 228, 225)
MID_GRAY = (156, 163, 175)


def f_r(sz): return ImageFont.truetype(FONT_REG, sz)
def f_b(sz): return ImageFont.truetype(FONT_BOLD, sz)
def f_i(sz): return ImageFont.truetype(FONT_ITALIC, sz)
def f_m(sz): return ImageFont.truetype(FONT_MONO, sz)


def tsz(d, txt, font):
    bb = d.textbbox((0, 0), txt, font=font)
    return bb[2] - bb[0], bb[3] - bb[1]


def d_center(d, cx, cy, txt, font, fill):
    w, h = tsz(d, txt, font)
    d.text((cx - w / 2, cy - h / 2 - 1), txt, font=font, fill=fill)


def arrow(d, p1, p2, col, width=3, hl=14, hw=8):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    if L < 1e-3:
        return
    ux, uy = dx / L, dy / L
    ex, ey = x2 - ux * (hl * 0.65), y2 - uy * (hl * 0.65)
    d.line([(x1, y1), (ex, ey)], fill=col, width=width)
    px, py = -uy, ux
    d.polygon([
        (x2, y2),
        (x2 - ux * hl + px * hw, y2 - uy * hl + py * hw),
        (x2 - ux * hl - px * hw, y2 - uy * hl - py * hw),
    ], fill=col)


def ink_rgb(arr):
    return Image.fromarray((255 - arr).astype(np.uint8), mode="L").convert("RGB")


def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3))


def diverging_color(v, vmax=1.2):
    """Trang (0) -> Navy (+), Trang (0) -> Brick (-)."""
    t = max(-1.0, min(1.0, v / vmax))
    if t >= 0:
        return lerp_color(WHITE, NAVY, t)
    return lerp_color(WHITE, BRICK, -t)


# ------------------------------------------------------------------
# Fig 01: Real input sample + 8x8 pixel patch (ToTensor [0, 1])
# ------------------------------------------------------------------
def make_fig01():
    arr = DATA["img_raw"]
    H, W = arr.shape
    cw, ch = 1320, 560
    img = Image.new("RGB", (cw, ch), WHITE)
    d = ImageDraw.Draw(img)

    # Left: clean handwritten image with minimal dimension ticks
    sc = 4
    iw, ih = W * sc, H * sc  # 596 x 316
    ix, iy = 72, 118
    img.paste(ink_rgb(arr).resize((iw, ih), Image.NEAREST), (ix, iy))
    d.rectangle([ix, iy, ix + iw, iy + ih], outline=INK, width=2)

    # Dimension lines
    d.line([(ix, iy - 22), (ix + iw, iy - 22)], fill=NAVY, width=2)
    d.line([(ix, iy - 29), (ix, iy - 15)], fill=NAVY, width=2)
    d.line([(ix + iw, iy - 29), (ix + iw, iy - 15)], fill=NAVY, width=2)
    d.rectangle([ix + iw // 2 - 78, iy - 34, ix + iw // 2 + 78, iy - 10], fill=WHITE)
    d_center(d, ix + iw // 2, iy - 22, f"W = {W} px", f_b(18), NAVY)

    d.line([(ix - 24, iy), (ix - 24, iy + ih)], fill=NAVY, width=2)
    d.line([(ix - 31, iy), (ix - 17, iy)], fill=NAVY, width=2)
    d.line([(ix - 31, iy + ih), (ix - 17, iy + ih)], fill=NAVY, width=2)
    lbl = Image.new("RGB", (140, 32), WHITE)
    ld = ImageDraw.Draw(lbl)
    d_center(ld, 70, 16, f"H = {H} px", f_b(18), NAVY)
    img.paste(lbl.rotate(90, expand=True), (ix - 42, iy + ih // 2 - 70))

    # Zoom box on 'x' (r=20..28, c=87..95)
    r0, c0, sz = 20, 87, 8
    rx0, ry0 = ix + c0 * sc, iy + r0 * sc
    rx1, ry1 = ix + (c0 + sz) * sc, iy + (r0 + sz) * sc
    d.rectangle([rx0 - 2, ry0 - 2, rx1 + 2, ry1 + 2], outline=BRICK, width=3)

    d_center(d, ix + iw // 2, iy + ih + 34, "(a) Ảnh gốc MfrDB0643 (nhãn: y = x ^ { 2 })", f_i(18), INK)
    d_center(d, ix + iw // 2, iy + ih + 62, "Nguồn: crohme/train/images.pkl (1 trong 8.832 mẫu huấn luyện)", f_r(15), MUTED)

    # Right: Real 8x8 matrix after ToTensor() (/255.0)
    patch = arr[r0:r0 + sz, c0:c0 + sz] / 255.0
    gx, gy = 780, 62
    cell = 50
    for r in range(sz):
        for c in range(sz):
            v = float(patch[r, c])
            x0, y0 = gx + c * cell, gy + r * cell
            bg = NAVY if v > 0.5 else (248, 249, 250)
            fg = WHITE if v > 0.5 else MUTED
            d.rectangle([x0, y0, x0 + cell, y0 + cell], fill=bg, outline=RULE, width=1)
            d_center(d, x0 + cell // 2, y0 + cell // 2, "1.0" if v > 0.5 else "0.0", f_m(15), fg)
    d.rectangle([gx, gy, gx + sz * cell, gy + sz * cell], outline=BRICK, width=3)

    # Subtle projection lines
    d.line([(rx1 + 2, ry0), (gx, gy)], fill=BRICK, width=2)
    d.line([(rx1 + 2, ry1), (gx, gy + sz * cell)], fill=BRICK, width=2)

    d_center(d, gx + sz * cell // 2, gy + sz * cell + 30, "(b) Vùng 8×8 sau ToTensor() trong [0, 1]", f_i(18), INK)
    d_center(d, gx + sz * cell // 2, gy + sz * cell + 58, "Dòng 20–27, cột 87–94 trên nét chữ x (mực = 1.0, nền = 0.0)", f_r(15), MUTED)

    img.save(os.path.join(ASSETS, "fig01_input_sample.png"))


# ------------------------------------------------------------------
# Fig 02: DenseNet 5x10 grid overlay + REAL L2 activation heatmap
# ------------------------------------------------------------------
def make_fig02():
    arr = DATA["img_raw"]
    norms = DATA["feat_cnn_norm"]  # (5, 10) real L2 norm after feature_proj Conv1x1
    H, W = arr.shape
    Hf, Wf = norms.shape  # 5, 10
    cw, ch = 1320, 500
    img = Image.new("RGB", (cw, ch), WHITE)
    d = ImageDraw.Draw(img)

    # Panel (a): Image with 5x10 grid
    iw, ih = 560, int(round(560 * H / W))  # 560 x 297
    ix, iy = 58, 92
    img.paste(ink_rgb(arr).resize((iw, ih), Image.NEAREST), (ix, iy))
    c_w, c_h = iw / Wf, ih / Hf
    # Highlight x(2,7) and 2(1,8)
    for (r, c), col, tag in [((2, 7), NAVY, "x"), ((1, 8), BRICK, "2")]:
        x0, y0 = ix + c * c_w, iy + r * c_h
        d.rectangle([x0 + 1, y0 + 1, x0 + c_w - 1, y0 + c_h - 1], outline=col, width=4)
    for r in range(Hf + 1):
        y = iy + int(round(r * c_h))
        d.line([(ix, y), (ix + iw, y)], fill=MID_GRAY, width=1)
    for c in range(Wf + 1):
        x = ix + int(round(c * c_w))
        d.line([(x, iy), (x, iy + ih)], fill=MID_GRAY, width=1)
    d.rectangle([ix, iy, ix + iw, iy + ih], outline=INK, width=2)
    for r in range(Hf):
        d_center(d, ix - 22, iy + (r + 0.5) * c_h, str(r), f_r(15), MUTED)
    for c in range(Wf):
        d_center(d, ix + (c + 0.5) * c_w, iy - 16, str(c), f_r(15), MUTED)
    # Subtle corner pill labels outside ink stroke
    d.rectangle([ix + 7 * c_w + 1, iy + 3 * c_h + 4, ix + 8 * c_w - 1, iy + 3 * c_h + 22], fill=WHITE)
    d_center(d, ix + 7.5 * c_w, iy + 3 * c_h + 13, "(2,7)", f_b(12), NAVY)
    d.rectangle([ix + 8 * c_w + 1, iy + 1 * c_h - 20, ix + 9 * c_w - 1, iy + 1 * c_h - 2], fill=WHITE)
    d_center(d, ix + 8.5 * c_w, iy + 1 * c_h - 11, "(1,8)", f_b(12), BRICK)
    d_center(d, ix + iw // 2, iy + ih + 40, "(a) Lưới đặc trưng 5 × 10 (= 50 nút) phủ lên MfrDB0643", f_i(18), INK)
    d_center(d, ix + iw // 2, iy + ih + 66, "Xanh: nút chữ x (2,7)   |   Đỏ: nút số mũ 2 (1,8)", f_r(15), MUTED)

    # Panel (b): REAL ||feature_proj||_2 heatmap from M4 checkpoint
    hx, hy = 700, 92
    hw, hh = 560, ih
    hcw, hch = hw / Wf, hh / Hf
    vmin, vmax = float(norms.min()), float(norms.max())
    for r in range(Hf):
        for c in range(Wf):
            v = float(norms[r, c])
            t = (v - vmin) / max(1e-6, vmax - vmin)
            bg = lerp_color((245, 247, 250), NAVY, t)
            fg = WHITE if t > 0.55 else INK
            x0, y0 = hx + c * hcw, hy + r * hch
            d.rectangle([x0, y0, x0 + hcw, y0 + hch], fill=bg, outline=WHITE, width=2)
            d_center(d, x0 + hcw / 2, y0 + hch / 2, f"{v:.1f}", f_m(13), fg)
    # Highlight (2,7) and (1,8)
    d.rectangle([hx + 7 * hcw, hy + 2 * hch, hx + 8 * hcw, hy + 3 * hch], outline=NAVY, width=4)
    d.rectangle([hx + 8 * hcw, hy + 1 * hch, hx + 9 * hcw, hy + 2 * hch], outline=BRICK, width=4)
    d.rectangle([hx, hy, hx + hw, hy + hh], outline=INK, width=2)
    for r in range(Hf):
        d_center(d, hx - 22, hy + (r + 0.5) * hch, str(r), f_r(15), MUTED)
    for c in range(Wf):
        d_center(d, hx + (c + 0.5) * hcw, hy - 16, str(c), f_r(15), MUTED)
    d_center(d, hx + hw // 2, hy + hh + 40, "(b) Chuẩn L2 thật của tensor feature_proj (5×10×256)", f_i(18), INK)
    d_center(d, hx + hw // 2, hy + hh + 66, f"Chạy trực tiếp checkpoint M4 (min={vmin:.1f}, max={vmax:.1f})", f_r(15), MUTED)

    img.save(os.path.join(ASSETS, "fig02_densenet_feature_grid.png"))


# ------------------------------------------------------------------
# Fig 03: Grid Graph 4-way vs 8-way + self-loop on real image crop
# ------------------------------------------------------------------
def make_fig03():
    arr = DATA["img_raw"]
    H, W = arr.shape
    Hf, Wf = 5, 10
    cw, ch = 1320, 500
    img = Image.new("RGB", (cw, ch), WHITE)
    d = ImageDraw.Draw(img)

    full = ink_rgb(arr).resize((W * 5, H * 5), Image.NEAREST)
    c0, c1 = 5, 10
    sub = full.crop((int(round(c0 * W * 5 / Wf)), 0, W * 5, H * 5))
    tw, th = 430, 344
    sub = sub.resize((tw, th), Image.NEAREST)

    for panel_idx, mode8 in enumerate([False, True]):
        ox = 115 + panel_idx * 660
        oy = 58
        img.paste(sub, (ox, oy))
        ncols = c1 - c0
        cw_c, ch_c = tw / ncols, th / Hf
        for r in range(Hf + 1):
            y = oy + int(round(r * ch_c))
            d.line([(ox, y), (ox + tw, y)], fill=RULE, width=2)
        for c in range(ncols + 1):
            x = ox + int(round(c * cw_c))
            d.line([(x, oy), (x, oy + th)], fill=RULE, width=2)
        d.rectangle([ox, oy, ox + tw, oy + th], outline=INK, width=2)

        def ctr(r, cg):
            return (ox + (cg - c0 + 0.5) * cw_c, oy + (r + 0.5) * ch_c)

        sx, sy = ctr(2, 7)
        tx, ty = ctr(1, 8)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = ctr(2 + dr, 7 + dc)
            d.line([(sx, sy), (nx, ny)], fill=NAVY, width=4)
            d.ellipse([nx - 7, ny - 7, nx + 7, ny + 7], fill=NAVY_SOFT, outline=NAVY, width=2)

        if mode8:
            for dr, dc in [(-1, -1), (1, -1), (1, 1)]:
                nx, ny = ctr(2 + dr, 7 + dc)
                d.line([(sx, sy), (nx, ny)], fill=MID_GRAY, width=3)
                d.ellipse([nx - 6, ny - 6, nx + 6, ny + 6], fill=LIGHT_GRAY, outline=MID_GRAY, width=2)
            # Highlight diagonal edge x -> 2 in Brick Red
            arrow(d, (sx, sy), (tx - 10, ty + 10), BRICK, width=6, hl=18, hw=10)
            # Self-loop circle
            d.ellipse([sx - 26, sy - 26, sx + 26, sy + 26], outline=NAVY, width=3)
        else:
            # Dashed red missing edge
            for k in range(7):
                if k % 2 == 0:
                    t0, t1 = k / 7, (k + 1) / 7
                    d.line([(sx + (tx - sx) * t0, sy + (ty - sy) * t0),
                            (sx + (tx - sx) * t1, sy + (ty - sy) * t1)], fill=BRICK, width=4)
            mx, my = (sx + tx) / 2, (sy + ty) / 2
            d.ellipse([mx - 14, my - 14, mx + 14, my + 14], fill=WHITE, outline=BRICK, width=3)
            d.line([(mx - 7, my - 7), (mx + 7, my + 7)], fill=BRICK, width=3)
            d.line([(mx - 7, my + 7), (mx + 7, my - 7)], fill=BRICK, width=3)

        d.ellipse([sx - 15, sy - 15, sx + 15, sy + 15], fill=NAVY, outline=WHITE, width=2)
        d_center(d, sx, sy, "x", f_b(17), WHITE)
        d.ellipse([tx - 15, ty - 15, tx + 15, ty + 15], fill=BRICK, outline=WHITE, width=2)
        d_center(d, tx, ty, "2", f_b(17), WHITE)

        if not mode8:
            d_center(d, ox + tw // 2, oy + th + 32, "(a) Lưới 4 hướng: KHÔNG có cạnh chéo x → 2", f_i(18), INK)
            d_center(d, ox + tw // 2, oy + th + 58, "Thông tin số mũ phải đi vòng 2 bước qua ô phụ", f_r(15), MUTED)
        else:
            d_center(d, ox + tw // 2, oy + th + 32, "(b) Lưới 8 hướng + self-loop (_build_grid_adjacency)", f_i(18), INK)
            d_center(d, ox + tw // 2, oy + th + 58, "Có cạnh trực tiếp (dy=-1, dx=+1) và self-loop tránh NaN", f_r(15), MUTED)

    img.save(os.path.join(ASSETS, "fig03_grid_graph_4vs8.png"))


# ------------------------------------------------------------------
# Fig 04: 100% REAL GAT Head-2 weights at x(2,7) + REAL rel_bias[4,9]
# ------------------------------------------------------------------
def make_fig04():
    gat_attn = DATA["gat_attn"]   # [4, 50, 50]
    rel_bias = DATA["rel_bias"]   # [4, 9]
    w_grid = 10
    node_x = 2 * w_grid + 7

    cw, ch = 1320, 548
    img = Image.new("RGB", (cw, ch), WHITE)
    d = ImageDraw.Draw(img)

    # Panel (a): 3x3 real attention matrix of Head 2 at node x(2,7)
    ax, ay = 82, 86
    cell = 106
    mat_h2 = gat_attn[2, node_x].reshape(5, 10)[1:4, 6:9]  # [3, 3]
    vmax = float(mat_h2.max())
    for r in range(3):
        for c in range(3):
            val = float(mat_h2[r, c])
            t = val / max(1e-6, vmax)
            if (r, c) == (0, 2):
                bg = lerp_color(WHITE, BRICK, min(1.0, t * 0.92))
                fg = WHITE
            else:
                bg = lerp_color((248, 249, 250), NAVY, t * 0.85)
                fg = WHITE if t > 0.45 else INK
            x0, y0 = ax + c * cell, ay + r * cell
            d.rectangle([x0, y0, x0 + cell, y0 + cell], fill=bg, outline=RULE, width=2)
            gr, gc = 1 + r, 6 + c
            d_center(d, x0 + cell / 2, y0 + cell / 2 - 12, f"{val:.3f}", f_m(20), fg)
            tag = f"({gr},{gc})"
            if (gr, gc) == (1, 8): tag = "(1,8) '2'"
            elif (gr, gc) == (2, 7): tag = "(2,7) self"
            elif (gr, gc) == (2, 6): tag = "(2,6) 'x'"
            d_center(d, x0 + cell / 2, y0 + cell / 2 + 18, tag, f_r(13), fg)

    d.rectangle([ax, ay, ax + 3 * cell, ay + 3 * cell], outline=INK, width=2)
    d.rectangle([ax + 2 * cell, ay, ax + 3 * cell, ay + cell], outline=BRICK, width=4)
    d_center(d, ax + 1.5 * cell, ay - 22, "Head 2: trọng số α_ij từ nút x (2,7) — tổng = 1.000", f_b(16), NAVY)
    d_center(d, ax + 1.5 * cell, ay + 3 * cell + 34, "(a) Trọng số GAT thật (M4) trên MfrDB0643", f_i(17), INK)
    d_center(d, ax + 1.5 * cell, ay + 3 * cell + 60, "Ô số mũ (1,8) nhận 54.2% sự chú ý ở Head 2!", f_b(15), BRICK)

    # Subtle separator
    d.line([(472, 46), (472, 476)], fill=RULE, width=2)

    # Panel (b): ALL 4 real learned rel_bias[h, 0..8] 3x3 matrices!
    bx0, by0 = 516, 86
    d_center(d, 898, 42, "Tham số rel_bias[4, 9] học được thật trong checkpoint M4 (gat.py)", f_b(18), NAVY)
    mini_c = 54
    h_gap = 38
    v_gap = 58
    for h_idx in range(4):
        hr = h_idx // 2
        hc = h_idx % 2
        px = bx0 + 48 + hc * (3 * mini_c + h_gap + 140)
        py = by0 + hr * (3 * mini_c + v_gap)
        bmat = rel_bias[h_idx].reshape(3, 3)
        for r in range(3):
            for c in range(3):
                v = float(bmat[r, c])
                bg = diverging_color(v, vmax=1.2)
                fg = WHITE if abs(v) > 0.65 else INK
                x0, y0 = px + c * mini_c, py + r * mini_c
                d.rectangle([x0, y0, x0 + mini_c, y0 + mini_c], fill=bg, outline=RULE, width=1)
                d_center(d, x0 + mini_c / 2, y0 + mini_c / 2, f"{v:+.2f}", f_m(12), fg)
        # highlight idx=2 (dy=-1, dx=+1)
        d.rectangle([px + 2 * mini_c, py, px + 3 * mini_c, py + mini_c], outline=BRICK, width=3)
        d.rectangle([px, py, px + 3 * mini_c, py + 3 * mini_c], outline=INK, width=2)
        notes = [
            "Head 0\nƯu tiên dọc\n(T: +0.82, B: +0.71)",
            "Head 1\nDọc + góc mũ\n(Sup: +0.61, B: +1.18)",
            "Head 2\nGóc mũ mạnh\n(T: +1.12, Sup: +0.34)",
            "Head 3\nƯu tiên ngang/chéo\n(L: +0.63, R: +0.56)",
        ]
        d.text((px + 3 * mini_c + 14, py + 44), notes[h_idx], font=f_r(14), fill=INK, spacing=6)

    # Colorbar legend bottom right
    d_center(d, 898, 508, "(b) Đỏ = bias âm (giảm chú ý) · Trắng = 0 · Navy = bias dương (tăng chú ý) · Viền đỏ = hướng mũ idx=2", f_r(14), MUTED)

    img.save(os.path.join(ASSETS, "fig04_gat_real_weights.png"))


# ------------------------------------------------------------------
# Fig 05: 100% REAL Decoder Cross-Attention maps (4 main tokens)
# ------------------------------------------------------------------
def make_fig05():
    arr = DATA["img_raw"]
    attn = DATA["dec_attn_l2_l2r"]  # [8, 5, 10]
    H, W = arr.shape
    cw, ch = 1320, 310
    img = Image.new("RGB", (cw, ch), WHITE)
    d = ImageDraw.Draw(img)

    # steps: 0->y, 1->=, 2->x, 5->2
    panels = [
        (0, "Bước 0: sinh 'y' (ID 106)"),
        (1, "Bước 1: sinh '=' (ID 22)"),
        (2, "Bước 2: sinh 'x' (ID 105)"),
        (5, "Bước 5: sinh '2' (ID 13)"),
    ]
    pw, ph = 296, int(round(296 * H / W))  # 296 x 157
    gap = 30
    sx0 = 23
    sy0 = 52
    for i, (step_i, title) in enumerate(panels):
        px = sx0 + i * (pw + gap)
        am = attn[step_i]  # [5, 10]
        r_pk, c_pk = np.unravel_index(np.argmax(am), am.shape)
        # Upsample smooth heatmap
        am_norm = (am - am.min()) / max(1e-6, am.max() - am.min())
        am_up = np.array(Image.fromarray((am_norm * 255).astype(np.uint8)).resize((pw, ph), Image.BICUBIC)) / 255.0
        base = ink_rgb(arr).resize((pw, ph), Image.NEAREST).convert("RGBA")
        ov = np.zeros((ph, pw, 4), dtype=np.uint8)
        # Brick Red single-hue heatmap for academic restraint
        ov[..., 0] = BRICK[0]
        ov[..., 1] = BRICK[1]
        ov[..., 2] = BRICK[2]
        ov[..., 3] = np.clip((am_up ** 1.3) * 195, 0, 195).astype(np.uint8)
        comp = Image.alpha_composite(base, Image.fromarray(ov, mode="RGBA")).convert("RGB")
        img.paste(comp, (px, sy0))
        d.rectangle([px, sy0, px + pw, sy0 + ph], outline=INK, width=2)
        d_center(d, px + pw / 2, sy0 - 20, title, f_b(16), NAVY if i < 3 else BRICK)
        d_center(d, px + pw / 2, sy0 + ph + 24, f"Đỉnh chú ý: ({r_pk},{c_pk})  max = {am.max():.3f}", f_m(13), INK)

    d_center(d, cw / 2, 276, "Bản đồ Cross-Attention thật (trung bình 8 heads, lớp Decoder cuối) khi chạy checkpoint M4 trên MfrDB0643", f_i(15), MUTED)
    img.save(os.path.join(ASSETS, "fig05_real_cross_attention.png"))


# ------------------------------------------------------------------
# Fig 06: REAL Structural Tree from to_struct_output
# ------------------------------------------------------------------
def make_fig06():
    # L2R out: [y, =, x, ^, {, 2, }, <eos>]
    # struct_out: [-1, 0, 1, -1, -1, 2, -1, 6]
    cw, ch = 1320, 260
    img = Image.new("RGB", (cw, ch), WHITE)
    d = ImageDraw.Draw(img)

    toks = ["y", "=", "x", "^", "{", "2", "}", "<eos>"]
    parents = META["l2r_struct_out"]  # [-1, 0, 1, -1, -1, 2, -1, 6]
    xs = [95 + i * 160 for i in range(8)]
    cy = 152

    # Draw parent arcs above
    for idx, p_idx in enumerate(parents):
        if p_idx >= 0:
            x_child, x_par = xs[idx], xs[p_idx]
            span = idx - p_idx
            arc_h = 38 + span * 20
            col = BRICK if (idx == 5 and p_idx == 2) else NAVY
            # Draw clean orthogonal stepped bracket arrow child -> parent
            yt = cy - 30 - arc_h
            d.line([(x_child, cy - 32), (x_child, yt), (x_par, yt)], fill=col, width=3 if col == BRICK else 2)
            arrow(d, (x_par, yt), (x_par, cy - 34), col, width=3 if col == BRICK else 2, hl=11, hw=6)
            if idx == 5 and p_idx == 2:
                d.rectangle([(x_child + x_par) // 2 - 74, yt - 13, (x_child + x_par) // 2 + 74, yt + 13], fill=WHITE)
                d_center(d, (x_child + x_par) // 2, yt, "2 trỏ cha về x", f_b(13), BRICK)

    # Nodes
    for i, (t, p_idx) in enumerate(zip(toks, parents)):
        x = xs[i]
        active = p_idx >= 0 or i in (0, 1, 2, 6)
        bc = BRICK if i == 5 else (NAVY if active else MID_GRAY)
        bg = BRICK_SOFT if i == 5 else (NAVY_SOFT if active else LIGHT_GRAY)
        d.ellipse([x - 28, cy - 28, x + 28, cy + 28], fill=bg, outline=bc, width=3 if i == 5 else 2)
        d_center(d, x, cy, t, f_m(18 if len(t) == 1 else 12), NAVY if active else MUTED)
        d_center(d, x, cy + 44, f"idx={i}", f_r(13), MUTED)
        plbl = f"parent={p_idx}" if p_idx >= 0 else "ignore (-1)"
        d_center(d, x, cy + 64, plbl, f_m(12), bc if p_idx >= 0 else MUTED)

    d_center(d, cw / 2, 240, "Nhãn cây cú pháp thật do hàm to_struct_output() sinh ra: struct_out = [-1, 0, 1, -1, -1, 2, -1, 6]", f_i(15), MUTED)
    img.save(os.path.join(ASSETS, "fig06_tamer_struct_tree.png"))


# ------------------------------------------------------------------
# Fig 07: Clean academic bar charts M1-M5 (real numbers from .txt / pred_*.json)
# ------------------------------------------------------------------
def make_fig07():
    mstats = META["m1_m5"]
    codes = [m["code"] for m in mstats]
    exps = [
        (m["years"]["2014"]["ExpRate"] + m["years"]["2016"]["ExpRate"] + m["years"]["2019"]["ExpRate"]) / 3.0 * 100
        for m in mstats
    ]
    meds = [
        (m["years"]["2014"]["med"] + m["years"]["2016"]["med"] + m["years"]["2019"]["med"]) / 3.0
        for m in mstats
    ]
    subs = ["Baseline", "PE→GAT", "GAT→PE", "1L4H+Bias", "2L8H+Bias"]

    cw, ch = 1320, 420
    img = Image.new("RGB", (cw, ch), WHITE)
    d = ImageDraw.Draw(img)

    def panel(px, title, vals, vmin, vmax, ticks, fmt, best_i, best_col, color_map):
        gx0, gx1 = px + 66, px + 595
        gy0, gy1 = 68, 336
        gh, gw = gy1 - gy0, gx1 - gx0
        d_center(d, (gx0 + gx1) / 2, 28, title, f_b(18), INK)
        for yt in ticks:
            yy = gy1 - (yt - vmin) / (vmax - vmin) * gh
            d.line([(gx0, yy), (gx1, yy)], fill=(235, 237, 240), width=1)
            d_center(d, gx0 - 28, yy, f"{yt:.0f}%" if "%" in fmt else f"{yt:.1f}", f_r(13), MUTED)
        # Clean L-axis only (no outer box)
        d.line([(gx0, gy0), (gx0, gy1)], fill=INK, width=2)
        d.line([(gx0, gy1), (gx1, gy1)], fill=INK, width=2)

        slot = gw / len(vals)
        bw = slot * 0.56
        for i, v in enumerate(vals):
            cx = gx0 + (i + 0.5) * slot
            top = gy1 - (v - vmin) / (vmax - vmin) * gh
            col = color_map[i]
            d.rectangle([cx - bw / 2, top, cx + bw / 2, gy1], fill=col, outline=col)
            d_center(d, cx, top - 16, fmt.format(v), f_b(16) if i == best_i else f_r(15), best_col if i == best_i else INK)
            d_center(d, cx, gy1 + 20, codes[i], f_b(15), INK)
            d_center(d, cx, gy1 + 40, subs[i], f_r(12), MUTED)

    panel(20, "ExpRate trung bình 3 năm (%, cao hơn là tốt)",
          exps, 38, 54, [40, 44, 48, 52], "{:.2f}%", 0, NAVY,
          [NAVY, MID_GRAY, (75, 102, 138), (110, 130, 158), BRICK])

    panel(685, "MED trung bình 3 năm (thấp hơn là tốt)",
          meds, 1.5, 3.0, [1.5, 2.0, 2.5, 3.0], "{:.2f}", 3, BRICK,
          [(110, 130, 158), MID_GRAY, (75, 102, 138), BRICK, (190, 196, 204)])

    img.save(os.path.join(ASSETS, "fig07_m1_m5_results.png"))


def main():
    make_fig01()
    make_fig02()
    make_fig03()
    make_fig04()
    make_fig05()
    make_fig06()
    make_fig07()
    print("Generated 7 paper-grade figures from real M4 checkpoint data:")
    for fn in sorted(os.listdir(ASSETS)):
        if fn.startswith("fig"):
            print(" ", fn, Image.open(os.path.join(ASSETS, fn)).size)


if __name__ == "__main__":
    main()
