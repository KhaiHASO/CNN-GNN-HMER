"""Generate publication-grade Matplotlib scientific charts and real CROHME/DataDemo galleries."""

from __future__ import annotations

import json
import pickle
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image

REPO_ROOT = Path("/Users/macbookprom1max/Projects/CNN-GNN-HMER")
ASSETS_DIR = REPO_ROOT / "HanhTrangBaoVe" / "Slide_Trinh_Chieu" / "assets"
CROHME_ZIP = REPO_ROOT / "chuyende_tamer_temp" / "data" / "CROHME.zip"
KETQUA_DIR = REPO_ROOT / "chuyende_tamer_temp" / "KetQua"
DATADEMO_DIR = REPO_ROOT / "DataDemo"

NAVY = "#0B1F3A"
NAVY_MID = "#15325B"
BLUE = "#1D6FA5"
TEAL = "#0D9488"
AMBER = "#D97706"
RED = "#DC2626"
GREEN = "#15803D"
SLATE = "#1E293B"
MUTED = "#64748B"
BORDER = "#CBD5E1"
BG = "#F8FAFC"
SOFT_BLUE = "#EFF6FF"
SOFT_GREEN = "#F0FDF4"
SOFT_AMBER = "#FFFBEB"
SOFT_RED = "#FEF2F2"

plt.rcParams["font.family"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def _save(fig, name: str, dpi: int = 220) -> Path:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out = ASSETS_DIR / name
    fig.savefig(out, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  saved {name} ({out.stat().st_size // 1024} KB)")
    return out


def _load_crohme_2019_images() -> dict:
    with zipfile.ZipFile(CROHME_ZIP) as z:
        pkl_name = [n for n in z.namelist() if n.endswith("2019/images.pkl")][0]
        return pickle.loads(z.read(pkl_name))


def _invert_crohme(arr: np.ndarray) -> np.ndarray:
    """Convert white-on-black CROHME bitmap to crisp dark-ink-on-white card image."""
    if arr.ndim == 3:
        arr = arr[..., 0]
    a = arr.astype(np.uint8)
    # Invert if background is dark
    if np.mean(a) < 127:
        a = 255 - a
    # Slight contrast stretch
    p2, p98 = np.percentile(a, (2, 98))
    if p98 > p2:
        a = np.clip((a.astype(np.float32) - p2) / (p98 - p2) * 255.0, 0, 255).astype(np.uint8)
    return a


def build_densenet_tensor_diagram() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 4.6), facecolor="#FFFFFF")
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    # Top: Macro DenseNet pipeline
    ax.text(0.25, 4.25, "A. Khối trích xuất đặc trưng DenseNet (giảm mẫu ~16×, đồng bộ padding mask)", fontsize=12, fontweight="bold", color=NAVY)
    boxes = [
        (0.25, 2.75, 1.45, 1.15, "#F1F5F9", BORDER, "Ảnh xám I\nB×1×H₀×W₀\n+ mask"),
        (2.00, 2.75, 1.65, 1.15, SOFT_BLUE, BLUE, "Conv 7×7 (s=2)\nBN → ReLU\nMaxPool 2×2\n(↓ ~4×)"),
        (3.95, 2.75, 1.55, 1.15, "#E0F2FE", BLUE, "DenseBlock 1\n16 Bottlenecks\nk = 24"),
        (5.78, 2.75, 1.15, 1.15, SOFT_AMBER, AMBER, "Trans 1\n1×1 + Avg\n(↓ ~2×)"),
        (7.20, 2.75, 1.55, 1.15, "#E0F2FE", BLUE, "DenseBlock 2\n16 Bottlenecks\n+ Trans 2 (↓ ~2×)"),
        (9.02, 2.75, 1.25, 1.15, "#E0F2FE", BLUE, "DenseBlock 3\n16 layers\nPost-BN"),
        (10.52, 2.75, 0.90, 1.15, NAVY, NAVY, "1×1 Conv\nd = 256"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        tc = "#FFFFFF" if fc == NAVY else NAVY
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.4, fontweight="bold", color=tc, linespacing=1.35)
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.04
        x2 = boxes[i + 1][0] - 0.04
        ax.add_patch(FancyArrowPatch((x1, 3.33), (x2, 3.33), arrowstyle="-|>", mutation_scale=12, color=NAVY_MID, linewidth=1.6))

    # Tensor note strip
    strip = FancyBboxPatch((0.25, 2.13), 11.17, 0.44, boxstyle="round,pad=0.03,rounding_size=0.06", facecolor="#F8FAFC", edgecolor=BORDER, linewidth=1.0)
    ax.add_patch(strip)
    ax.text(5.83, 2.35, "Padding mask giảm mẫu đồng bộ bằng out_mask[:, 0::2, 0::2] qua 4 bước (ceil_mode=True) → H ≈ ⌈H₀/16⌉, W ≈ ⌈W₀/16⌉",
            ha="center", va="center", fontsize=7.6, color=SLATE, fontweight="bold")

    # Bottom: _Bottleneck exact code order vs Textbook
    ax.text(0.25, 1.80, "B. Thứ tự cài đặt thực tế trong encoder.py (_Bottleneck, dòng 30–38) — ĐÃ HIỆU ĐÍNH ĐÚNG THEO CODE", fontsize=10.8, fontweight="bold", color=GREEN)
    bn_steps = [
        (0.25, 0.68, 1.25, 0.88, "#F1F5F9", BORDER, "Đầu vào\nX"),
        (1.85, 0.68, 1.65, 0.88, SOFT_GREEN, GREEN, "Conv 1×1 → BN₁\nReLU → Drop(0.2)\n(4k = 96 kênh)"),
        (3.85, 0.68, 1.65, 0.88, SOFT_GREEN, GREEN, "Conv 3×3 → BN₂\nReLU → Drop(0.2)\n(k = 24 kênh)"),
        (5.85, 0.68, 1.55, 0.88, NAVY, NAVY, "Concat\n[X ‖ V]"),
    ]
    for x, y, w, h, fc, ec, txt in bn_steps:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=fc, edgecolor=ec, linewidth=1.5))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF" if fc == NAVY else SLATE, linespacing=1.35)
    for i in range(len(bn_steps) - 1):
        ax.add_patch(FancyArrowPatch((bn_steps[i][0] + bn_steps[i][2] + 0.04, 1.12), (bn_steps[i + 1][0] - 0.04, 1.12), arrowstyle="-|>", mutation_scale=12, color=GREEN, linewidth=1.6))
    # Skip arc X -> Concat (cleanly above caption!)
    ax.add_patch(FancyArrowPatch((0.88, 0.63), (6.62, 0.63), connectionstyle="arc3,rad=0.11", arrowstyle="-|>", mutation_scale=12, color=AMBER, linewidth=1.8, linestyle="--"))
    ax.text(3.75, 0.08, "Kết nối nối kênh dày đặc (giữ nét mảnh tầng nông + mở rộng trường tiếp nhận)", ha="center", fontsize=7.9, color=AMBER, fontweight="bold")

    # Right callout box comparing Textbook vs Code
    note = FancyBboxPatch((7.85, 0.38), 3.57, 1.15, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=SOFT_AMBER, edgecolor=AMBER, linewidth=1.5)
    ax.add_patch(note)
    ax.text(9.63, 1.25, "Lưu ý kiểm toán code", ha="center", fontsize=9.8, fontweight="bold", color=AMBER)
    ax.text(9.63, 0.78, "DenseNet gốc: BN → ReLU → Conv\nMã TAMER/Đề án: Conv → BN → ReLU → Drop\n(Đã sửa đúng ở Phương trình 3.2–3.4)", ha="center", va="center", fontsize=8.4, color=SLATE, linespacing=1.45)

    _save(fig, "chart_densenet_tensor.png")


def build_decoder_arm_diagram() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 4.7), facecolor="#FFFFFF")
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    ax.text(0.25, 4.35, "A. Attention Refinement Module (ARM) — Kiểm soát vùng đã đọc (Cross + Self Coverage)", fontsize=11.5, fontweight="bold", color=NAVY)
    arm_boxes = [
        (0.25, 3.00, 1.85, 1.05, SOFT_BLUE, BLUE, "Cross + Self\nAttention\nBK × T × HW"),
        (2.45, 3.00, 1.80, 1.05, "#E0F2FE", BLUE, "Tích lũy lịch sử\nCₜ = Σ(τ<t) Aτ\n(loại trừ bước t)"),
        (4.60, 3.00, 1.65, 1.05, "#E0F2FE", TEAL, "Reshape về lưới\n2D không gian\nH × W"),
        (6.60, 3.00, 2.00, 1.05, SOFT_AMBER, AMBER, "Conv 5×5 → ReLU\nMask 0 padding\nConv 1×1 → MaskBN"),
        (8.95, 3.00, 2.40, 1.05, NAVY, NAVY, "Hiệu chỉnh Logits\nCross-Attention\nlớp Decoder kế tiếp"),
    ]
    for x, y, w, h, fc, ec, txt in arm_boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF" if fc == NAVY else NAVY, linespacing=1.35)
    for i in range(len(arm_boxes) - 1):
        ax.add_patch(FancyArrowPatch((arm_boxes[i][0] + arm_boxes[i][2] + 0.04, 3.52), (arm_boxes[i + 1][0] - 0.04, 3.52), arrowstyle="-|>", mutation_scale=12, color=NAVY_MID, linewidth=1.6))

    # Bottom Left: Bidirectional Training
    ax.text(0.25, 2.42, "B. Huấn luyện hai chiều (kế thừa TAMER)", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.add_patch(FancyBboxPatch((0.25, 0.72), 1.85, 1.25, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=SOFT_BLUE, edgecolor=NAVY, linewidth=1.5))
    ax.text(1.175, 1.35, "Memory Z\n(nhân đôi\n2B × H × W × d)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY)

    ax.add_patch(FancyBboxPatch((2.60, 1.48), 3.60, 0.56, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor=SOFT_GREEN, edgecolor=GREEN, linewidth=1.4))
    ax.text(4.40, 1.76, "L2R: <sos>, y₁, ..., yₜ, <eos>  (Trái→Phải)", ha="center", va="center", fontsize=7.1, fontweight="bold", color=GREEN)

    ax.add_patch(FancyBboxPatch((2.60, 0.68), 3.60, 0.56, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor="#EDE9FE", edgecolor="#6D28D9", linewidth=1.4))
    ax.text(4.40, 0.96, "R2L: <sos>, yₜ, ..., y₁, <eos>  (Phải→Trái)", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#5B21B6")

    ax.add_patch(FancyArrowPatch((2.14, 1.50), (2.56, 1.76), arrowstyle="-|>", mutation_scale=12, color=GREEN, linewidth=1.5))
    ax.add_patch(FancyArrowPatch((2.14, 1.20), (2.56, 0.96), arrowstyle="-|>", mutation_scale=12, color="#6D28D9", linewidth=1.5))

    # Bottom Right: Dual Loss & Beam Search
    ax.text(6.50, 2.42, "C. Hàm mục tiêu & Giải mã (giữ nguyên M1–M5)", fontsize=11.5, fontweight="bold", color=NAVY)
    loss_box = FancyBboxPatch((6.50, 1.38), 4.85, 0.72, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=SOFT_AMBER, edgecolor=AMBER, linewidth=1.6)
    ax.add_patch(loss_box)
    ax.text(8.925, 1.74, r"$\mathcal{L} = \mathcal{L}_{\mathrm{token}} + \mathcal{L}_{\mathrm{struct}}$  (1:1, bỏ qua −1)", ha="center", va="center", fontsize=9.6, fontweight="bold", color=NAVY)

    beam_box = FancyBboxPatch((6.50, 0.45), 4.85, 0.76, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor="#F1F5F9", edgecolor=BLUE, linewidth=1.4)
    ax.add_patch(beam_box)
    ax.text(8.925, 0.83, "Approximate Joint Beam Search khi suy luận:\nbeam=10  |  max_len=150  |  α=1.0  |  temp=1.0", ha="center", va="center", fontsize=8.0, fontweight="bold", color=SLATE, linespacing=1.45)

    ax.text(5.80, 0.14, "Dùng chung trọng số Decoder (3 lớp, 8 heads, FFN 1024, dropout 0,3, vocab 113)", ha="center", va="center", fontsize=8.8, color=MUTED, fontweight="bold")
    _save(fig, "chart_decoder_arm.png")


def build_crohme_splits_and_samples(imgs19: dict) -> None:
    fig = plt.figure(figsize=(11.6, 4.9), facecolor="#FFFFFF")
    # Left: Donut chart
    ax1 = fig.add_axes([0.02, 0.14, 0.42, 0.76])
    vals = [8836, 986, 1147, 1199]
    labels = ["Train\n8.836 (72,6%)", "Val/Test 2014\n986 (8,1%)", "Test 2016\n1.147 (9,4%)", "Test 2019\n1.199 (9,9%)"]
    colors = [NAVY, AMBER, BLUE, TEAL]
    wedges, texts = ax1.pie(
        vals, startangle=90, colors=colors,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2.5),
        counterclock=False,
    )
    ax1.text(0, 0.08, "12.168", ha="center", va="center", fontsize=22, fontweight="bold", color=NAVY)
    ax1.text(0, -0.15, "mẫu CROHME", ha="center", va="center", fontsize=10, color=MUTED)
    ax1.set_title("Phân bố các tập dữ liệu CROHME", fontsize=12.5, fontweight="bold", color=NAVY, pad=6)
    ax1.legend(wedges, labels, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8.8)

    # Right: 4 real CROHME 2019 handwritten samples grid (2x2)
    fig.text(0.71, 0.90, "4 mẫu viết tay THẬT trích từ CROHME 2019", ha="center", fontsize=12.5, fontweight="bold", color=NAVY)
    sample_info = [
        ("UN19_1004_em_59", r"$b = \sqrt{\frac{2\sqrt{3}}{5}}$"),
        ("UN19_1044_em_635", r"$(\frac{B}{A+1})^{\frac{1}{n+1}}$"),
        ("UN19_1045_em_647", r"$r^2 = \sum_i y^i y^i$"),
        ("UN19wb_1117_em_1137", r"$\frac{i}{k+i} = 1 - \frac{k}{k+i}$"),
    ]
    positions = [
        [0.47, 0.50, 0.24, 0.34],
        [0.73, 0.50, 0.24, 0.34],
        [0.47, 0.08, 0.24, 0.34],
        [0.73, 0.08, 0.24, 0.34],
    ]
    for (key, tex), pos in zip(sample_info, positions):
        ax = fig.add_axes(pos)
        img = _invert_crohme(imgs19[key])
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(BLUE)
            sp.set_linewidth(1.4)
        ax.set_title(key, fontsize=8.0, color=MUTED, pad=7)
        ax.set_xlabel(tex, fontsize=10.2, color=NAVY, labelpad=6)

    _save(fig, "chart_01_crohme_splits.png")


def build_exprate_all_years() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 4.45), facecolor="#FFFFFF")
    groups = ["CROHME 2014\n(986 | Val/Test)", "CROHME 2016\n(1.147 | Test độc lập)", "CROHME 2019\n(1.199 | Test độc lập)", "TB Macro\n(3 split)"]
    data = {
        "M1: Baseline": [51.12, 50.65, 48.54, 50.10],
        "M2: Naive GAT (PE trước)": [49.39, 47.43, 46.71, 47.84],
        "M3: Corrected GAT (Chính)": [48.88, 50.74, 47.87, 49.17],
        "M4: Coord-Aware (1L/4H)": [49.90, 49.17, 47.87, 48.98],
        "M5: Coord-Aware (2L/8H)": [46.65, 45.68, 37.70, 43.35],
    }
    colors = [NAVY, "#94A3B8", BLUE, TEAL, RED]
    x = np.arange(len(groups))
    w = 0.165

    for idx, (label, vals) in enumerate(data.items()):
        offset = (idx - 2) * w
        bars = ax.bar(x + offset, vals, w * 0.90, label=label, color=colors[idx], edgecolor="white", linewidth=0.8, zorder=3)
        for g_i, (b, v) in enumerate(zip(bars, vals)):
            dy = 0.45
            if g_i == 2 and idx == 3:
                dy = 1.65  # stagger twin 47,87 label above M3/M4 so they never touch
            ax.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:.2f}".replace(".", ","),
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY if idx in (0, 2) else SLATE, rotation=0)

    # Callout on M3 winning 2016 (stops cleanly above 50,74 label!)
    ax.annotate("M3 cao nhất 2016\n(+0,09 đpt vs M1)", xy=(1, 52.8), xytext=(1.0, 56.5),
                ha="center", fontsize=8.2, fontweight="bold", color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.4),
                bbox=dict(boxstyle="round,pad=0.25", fc=SOFT_BLUE, ec=BLUE, lw=1))
    # Callout on M5 2019 drop (placed cleanly in pure open sky!)
    ax.annotate("Negative result\nM5 giảm mạnh (-10,8 đpt)", xy=(2 + 2 * w, 40.0), xytext=(2 + 2.0 * w, 54.5),
                ha="center", fontsize=7.9, fontweight="bold", color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.3),
                bbox=dict(boxstyle="round,pad=0.22", fc=SOFT_RED, ec=RED, lw=1))

    ax.set_ylim(31, 60)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10, fontweight="bold", color=NAVY)
    ax.set_ylabel("ExpRate (%) — Cao hơn tốt hơn ↑", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=5, frameon=False, fontsize=8.8)
    _save(fig, "chart_02_exprate_all_years.png")


def build_med_and_thresholds() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.45), facecolor="#FFFFFF", gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Left: MED grouped bars
    groups = ["2014", "2016", "2019", "TB Macro"]
    meds = {
        "M1": [1.99, 2.17, 2.14, 2.10],
        "M2": [2.22, 2.31, 2.11, 2.21],
        "M3": [2.19, 2.19, 2.02, 2.14],
        "M4": [1.98, 2.13, 2.08, 2.06],
        "M5": [2.48, 2.53, 2.93, 2.65],
    }
    colors = [NAVY, "#94A3B8", BLUE, TEAL, RED]
    x = np.arange(len(groups))
    w = 0.165
    for idx, (lbl, vals) in enumerate(meds.items()):
        bars = ax1.bar(x + (idx - 2) * w, vals, w * 0.92, label=lbl, color=colors[idx], zorder=3)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}".replace(".", ","),
                     ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=SLATE, rotation=90)
    ax1.set_ylim(1.5, 3.68)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("MED — Thấp hơn tốt hơn ↓", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("Mean Edit Distance (MED) qua 3 năm", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=5, frameon=False, fontsize=8.5)
    ax1.annotate("M3 tốt nhất 2019\n(2,02)", xy=(2, 2.34), xytext=(0.95, 3.12),
                 fontsize=7.8, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.22", fc=SOFT_BLUE, ec=BLUE, lw=0.9))

    # Right: Tolerance staircase Macro Avg (ExpRate -> <=1 -> <=2)
    cats = ["ExpRate\n(0 edit)", "ExpRate ≤ 1\n(≤ 1 edit)", "ExpRate ≤ 2\n(≤ 2 edit)"]
    xc = np.arange(len(cats))
    series = [
        ("M1 Baseline", [50.10, 68.68, 76.98], NAVY, "o"),
        ("M3 Chính (PE sau)", [49.17, 67.17, 76.40], BLUE, "s"),
        ("M4 Coord 1L/4H", [48.98, 67.43, 76.61], TEAL, "^"),
        ("M2 PE trước", [47.84, 66.12, 75.29], "#94A3B8", "d"),
        ("M5 Coord 2L/8H", [43.35, 62.00, 72.27], RED, "v"),
    ]
    for lbl, vals, clr, mk in series:
        ax2.plot(xc, vals, marker=mk, markersize=7, linewidth=2.3, color=clr, label=lbl, zorder=4)
    # Annotate top gap on ExpRate <= 2
    ax2.annotate("76,98% (M1)\n76,61% (M4)\n76,40% (M3)", xy=(2, 76.6), xytext=(1.18, 77.6),
                 fontsize=7.8, fontweight="bold", color=NAVY,
                 bbox=dict(boxstyle="round,pad=0.25", fc=SOFT_BLUE, ec=BLUE, lw=0.9))
    ax2.set_ylim(40, 84)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Tỷ lệ biểu thức (%) — TB Macro", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("Ngưỡng dung sai chỉnh sửa (Macro Avg)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.0)

    fig.tight_layout(pad=1.6)
    _save(fig, "chart_03_med_and_thresholds.png")


def build_ablation_waterfall() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 4.35), facecolor="#FFFFFF")
    labels = ["M1\nBaseline\n(không GAT)", "M2 − M1\nThêm GAT\n(PE trước)", "M3 − M2\nChuyển PE\nSAU GAT", "M4 − M3\nĐổi 4 biến*\n(1L/4H+Bias)", "M5 − M4\nĐổi 2 biến\n(2L/8H+Bias)", "M5\nKết quả cuối\n(Negative)"]
    bottoms = [0, 47.84, 47.84, 48.98, 43.35, 0]
    heights = [50.10, 2.26, 1.33, 0.19, 5.63, 43.35]
    colors = [NAVY, RED, GREEN, AMBER, RED, "#7F1D1D"]

    x = np.arange(len(labels))
    bars = ax.bar(x, heights, bottom=bottoms, width=0.58, color=colors, edgecolor="white", linewidth=1.2, zorder=3)

    # Connector dashed lines
    levels = [50.10, 47.84, 49.17, 48.98, 43.35]
    for i, lv in enumerate(levels):
        ax.plot([i + 0.29, i + 0.71], [lv, lv], color="#475569", linestyle="--", linewidth=1.3, zorder=2)

    texts = ["50,10%\n(MED 2,10)", "−2,26 đpt\n(MED +0,11)", "+1,33 đpt\n(MED −0,07)\n✓ Sạch 1 biến", "−0,19 đpt\n(MED −0,08)\n*Nhiễu 4 biến", "−5,63 đpt\n(MED +0,59)", "43,35%\n(MED 2,65)"]
    for i, (b, t) in enumerate(zip(bars, texts)):
        y_pos = bottoms[i] + heights[i] + 0.65
        ax.text(b.get_x() + b.get_width() / 2, y_pos, t, ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=colors[i] if i not in (0, 5) else NAVY)

    # Highlight box around M3-M2 clean comparison
    rect = FancyBboxPatch((1.58, 40.5), 0.84, 15.2, boxstyle="round,pad=0.05,rounding_size=0.12",
                          facecolor="none", edgecolor=GREEN, linewidth=2.0, linestyle="--")
    ax.add_patch(rect)

    ax.set_ylim(38, 58)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2, fontweight="bold", color=NAVY)
    ax.set_ylabel("ExpRate TB Macro (%)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_title("Biểu đồ Waterfall: Diễn biến ExpRate & MED qua từng bước chuyển cấu hình M1 → M5", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "chart_04_ablation_waterfall.png")


def build_real_m3_wins(imgs19: dict) -> None:
    m1 = json.loads((KETQUA_DIR / "1_Baseline/lightning_logs/version_8ivyzmlm/pred_2019.json").read_text())
    m2 = json.loads((KETQUA_DIR / "2_Naive_GNN_PE_Before/evaluation_results/pred_2019.json").read_text())
    m3 = json.loads((KETQUA_DIR / "3_Corrected_GNN_PE_After/evaluation_results/pred_2019.json").read_text())

    cases = [
        ("UN19_1004_em_59", "M3 thắng cả M1 (edit=5) & M2 (edit=4)"),
        ("UN19_1041_em_586", "M3 đúng chỉ số trên/dưới; M1 & M2 sai (edit=4)"),
        ("UN19_1045_em_647", "M3 đúng tổng & mũ; M1 & M2 sai (edit=5)"),
        ("UN19wb_1117_em_1137", "M3 đúng 2 phân số; M1 & M2 sai (edit=3)"),
    ]
    fig = plt.figure(figsize=(11.6, 5.0), facecolor="#FFFFFF")
    fig.text(0.5, 0.96, "4 mẫu THẬT trên CROHME 2019: M3 (PE sau GAT) khớp 100%, trong khi M2 & M1 đều sai",
             ha="center", fontsize=12.5, fontweight="bold", color=NAVY)

    for idx, (key, note) in enumerate(cases):
        y_top = 0.72 - idx * 0.225
        # Image axis
        ax = fig.add_axes([0.03, y_top, 0.28, 0.175])
        ax.imshow(_invert_crohme(imgs19[key]), cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(GREEN); sp.set_linewidth(1.8)
        ax.set_title(key, fontsize=8.0, color=MUTED, pad=6)

        # Text panel
        axt = fig.add_axes([0.33, y_top, 0.64, 0.175])
        axt.axis("off")
        axt.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01,rounding_size=0.04", facecolor="#F8FAFC", edgecolor=BORDER, linewidth=1.2))
        axt.text(0.02, 0.80, note, fontsize=8.8, fontweight="bold", color=NAVY, va="center")
        axt.text(0.02, 0.54, f"✓ M3 (Chính — edit = 0):   {m3[key]['pred']}", fontsize=8.4, fontweight="bold", color=GREEN, va="center", family="monospace")
        axt.text(0.02, 0.30, f"✗ M2 (PE trước — edit = {m2[key]['dist']}):  {m2[key]['pred']}", fontsize=8.1, color=RED, va="center", family="monospace")
        axt.text(0.02, 0.10, f"✗ M1 (Baseline — edit = {m1[key]['dist']}):  {m1[key]['pred']}", fontsize=8.1, color="#475569", va="center", family="monospace")

    _save(fig, "chart_05_real_m3_wins.png")


def build_m3_error_profile() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.35), facecolor="#FFFFFF", gridspec_kw={"width_ratios": [1.35, 0.9]})

    cats = ["edit = 1\n(Lỗi nhẹ 1 token)", "edit = 2\n(Lỗi nhẹ 2 token)", "edit ≥ 3\n(Lỗi cấu trúc / dài)"]
    counts = [239, 122, 264]
    pcts = [38.2, 19.5, 42.2]
    colors = [GREEN, BLUE, AMBER]
    y = np.arange(len(cats))
    bars = ax1.barh(y, counts, height=0.58, color=colors, edgecolor="white", zorder=3)
    for b, c, p in zip(bars, counts, pcts):
        ax1.text(c + 6, b.get_y() + b.get_height() / 2, f"{c} mẫu ({p:.1f}%)".replace(".", ","),
                 va="center", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 355)
    ax1.set_xlabel("Số lượng mẫu sai (Tổng: 625 / 1.199 mẫu)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_title("Phân bố 625 lỗi của M3 trên CROHME 2019 (57,8% sai ≤ 2 edit)", fontsize=10.8, fontweight="bold", color=NAVY, pad=8)
    ax1.xaxis.grid(True, linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Error-only MED comparison
    years = ["CROHME\n2014", "CROHME\n2016", "CROHME\n2019"]
    emeds = [4.29, 4.45, 3.88]
    ecols = ["#64748B", "#64748B", GREEN]
    bars2 = ax2.bar(years, emeds, width=0.55, color=ecols, edgecolor="white", zorder=3)
    for b, v in zip(bars2, emeds):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}".replace(".", ","),
                 ha="center", va="bottom", fontsize=11, fontweight="bold", color=GREEN if v == 3.88 else SLATE)
    ax2.set_ylim(0, 5.4)
    ax2.set_ylabel("MED chỉ trên mẫu sai ↓", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.set_title("Mức độ nghiêm trọng lỗi của M3", fontsize=10.8, fontweight="bold", color=NAVY, pad=8)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.5)
    _save(fig, "chart_06_m3_error_profile.png")


def build_real_m3_errors(imgs19: dict) -> None:
    e19 = json.loads((KETQUA_DIR / "3_Corrected_GNN_PE_After/evaluation_results/errors_2019.json").read_text())
    err_cases = [
        ("UN19_1010_em_142", "Nhầm hình dạng (edit = 1)"),
        ("ISICal19_1207_em_840", "Nhầm nét chữ H/M (edit = 1)"),
        ("UN19_1047_em_688", "Nhầm hoa/thường F/f (edit = 1)"),
        ("UN19_1017_em_229", "Thiếu chỉ số dưới (edit = 5)"),
    ]
    fig = plt.figure(figsize=(11.6, 2.85), facecolor="#FFFFFF")
    for idx, (key, tag) in enumerate(err_cases):
        x0 = 0.015 + idx * 0.246
        ax = fig.add_axes([x0, 0.42, 0.225, 0.46])
        ax.imshow(_invert_crohme(imgs19[key]), cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        ec = AMBER if e19[key]["dist"] == 1 else RED
        for sp in ax.spines.values():
            sp.set_edgecolor(ec); sp.set_linewidth(1.8)
        ax.set_title(tag, fontsize=8.5, fontweight="bold", color=ec, pad=7)

        axt = fig.add_axes([x0, 0.03, 0.225, 0.36])
        axt.axis("off")
        axt.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="#F8FAFC", edgecolor=BORDER, linewidth=1.0))
        axt.text(0.5, 0.77, key, ha="center", va="center", fontsize=7.2, color=MUTED)
        axt.text(0.5, 0.48, f"M3: {e19[key]['pred']}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=RED, family="monospace")
        axt.text(0.5, 0.19, f"GT: {e19[key]['gt']}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=GREEN, family="monospace")

    _save(fig, "chart_07a_real_m3_errors.png")


def build_demo_pipeline_real() -> None:
    fig = plt.figure(figsize=(11.6, 3.85), facecolor="#FFFFFF")
    fig.text(0.5, 0.94, "Luồng hoạt động THẬT của ứng dụng Expression Page Explorer (trên dữ liệu DataDemo/)",
             ha="center", fontsize=12, fontweight="bold", color=NAVY)

    # Step 1: Real photo anh04.jpg
    ax1 = fig.add_axes([0.02, 0.24, 0.26, 0.56])
    raw_im = Image.open(DATADEMO_DIR / "anh04.jpg")
    ax1.imshow(raw_im)
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor(BLUE); sp.set_linewidth(2.0)
    ax1.set_title("1. Ảnh chụp trang giấy (anh04.jpg)", fontsize=9.2, fontweight="bold", color=NAVY, pad=6)
    ax1.set_xlabel("OpenCV tách vùng biểu thức\n(cấp trang giấy, không phải ký hiệu)", fontsize=8.0, color=MUTED, labelpad=6)

    # Arrow 1
    fig.text(0.30, 0.52, "→", ha="center", va="center", fontsize=22, fontweight="bold", color=AMBER)

    # Step 2: Real normalized black-bg CROHME-like bitmap
    ax2 = fig.add_axes([0.32, 0.24, 0.29, 0.56])
    norm_im = Image.open(DATADEMO_DIR / "anh04_crohme_h128_black.png")
    ax2.imshow(norm_im, cmap="gray", vmin=0, vmax=255)
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor(TEAL); sp.set_linewidth(2.0)
    ax2.set_title("2. Chuẩn hóa CROHME-like Bitmap", fontsize=9.2, fontweight="bold", color=TEAL, pad=6)
    ax2.set_xlabel("Nền đen (0) / Nét trắng (255)\nScaleToLimitRange 16–1024 × 16–256", fontsize=8.0, color=MUTED, labelpad=6)

    # Arrow 2
    fig.text(0.63, 0.52, "→", ha="center", va="center", fontsize=22, fontweight="bold", color=AMBER)

    # Step 3: Model Server + KaTeX render
    ax3 = fig.add_axes([0.65, 0.24, 0.33, 0.56])
    ax3.axis("off")
    ax3.add_patch(FancyBboxPatch((0.02, 0.56), 0.96, 0.40, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=NAVY, edgecolor=NAVY, linewidth=1.6))
    ax3.text(0.50, 0.81, "3. FastAPI Server (port 7860)", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#FDE68A")
    ax3.text(0.50, 0.65, "M4 (MED 2,06) | Đổi M3 qua M4_CKPT_PATH", ha="center", va="center", fontsize=8.1, color="#FFFFFF")

    ax3.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.40, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=SOFT_GREEN, edgecolor=GREEN, linewidth=1.8))
    ax3.text(0.50, 0.33, "4. Render KaTeX & Hậu kiểm người dùng", ha="center", va="center", fontsize=8.8, fontweight="bold", color=GREEN)
    ax3.text(0.50, 0.16, r"$(a + b)^2 = a^2 + 2ab + b^2$", ha="center", va="center", fontsize=14.0, fontweight="bold", color=NAVY)
    ax3.set_title("3–4. Suy luận & Giao diện KaTeX", fontsize=9.2, fontweight="bold", color=GREEN, pad=6)

    fig.text(0.5, 0.05, "Lưu ý: Demo sẵn sàng chạy cục bộ trên CPU Apple Silicon (0,5–2 s/công thức) + có kịch bản video dự phòng Plan B.",
             ha="center", fontsize=8.8, color=SLATE, fontweight="bold")
    _save(fig, "chart_07b_demo_pipeline_real.png")


def main() -> None:
    print("Loading real CROHME 2019 images from CROHME.zip...")
    imgs19 = _load_crohme_2019_images()
    print(f"Loaded {len(imgs19)} CROHME 2019 images.")
    build_densenet_tensor_diagram()
    build_decoder_arm_diagram()
    build_crohme_splits_and_samples(imgs19)
    build_exprate_all_years()
    build_med_and_thresholds()
    build_ablation_waterfall()
    build_real_m3_wins(imgs19)
    build_m3_error_profile()
    build_real_m3_errors(imgs19)
    build_demo_pipeline_real()
    print("All 10 scientific charts & real-data galleries generated successfully!")


if __name__ == "__main__":
    main()
