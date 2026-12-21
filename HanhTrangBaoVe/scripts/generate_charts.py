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
    fig.savefig(out, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.05)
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

    # Top: Macro DenseNet pipeline (clean Vietnamese, exact same box coordinates for 60 FPS video!)
    ax.text(0.25, 4.25, "A. Luồng trích xuất đặc trưng DenseNet (thu gọn ~16×, giữ nét mảnh)", fontsize=15.2, fontweight="bold", color=NAVY)
    boxes = [
        (0.25, 2.75, 1.45, 1.15, "#F1F5F9", BORDER, "Ảnh xám\nđầu vào\n+ mặt nạ"),
        (2.00, 2.75, 1.65, 1.15, SOFT_BLUE, BLUE, "Tích chập 7×7\nGom đặc trưng\n(giảm 4×)"),
        (3.95, 2.75, 1.55, 1.15, "#E0F2FE", BLUE, "Khối 1\n16 tầng\n(nét mảnh)"),
        (5.78, 2.75, 1.15, 1.15, SOFT_AMBER, AMBER, "Chuyển tiếp\nThu gọn\n(giảm 2×)"),
        (7.20, 2.75, 1.55, 1.15, "#E0F2FE", BLUE, "Khối 2\n16 tầng\n(giảm 2×)"),
        (9.02, 2.75, 1.25, 1.15, "#E0F2FE", BLUE, "Khối 3\n16 tầng\n(vùng rộng)"),
        (10.52, 2.75, 0.90, 1.15, NAVY, NAVY, "Chiếu 1×1\n256\nkênh"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        tc = "#FFFFFF" if fc == NAVY else NAVY
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.8, fontweight="bold", color=tc, linespacing=1.24)
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.04
        x2 = boxes[i + 1][0] - 0.04
        ax.add_patch(FancyArrowPatch((x1, 3.33), (x2, 3.33), arrowstyle="-|>", mutation_scale=12, color=NAVY_MID, linewidth=1.6))

    # Mask explanation strip
    strip = FancyBboxPatch((0.25, 2.13), 11.17, 0.44, boxstyle="round,pad=0.03,rounding_size=0.06", facecolor="#F8FAFC", edgecolor=BORDER, linewidth=1.0)
    ax.add_patch(strip)
    ax.text(5.83, 2.35, "Mặt nạ vùng đệm thu gọn đồng bộ — bỏ qua hoàn toàn phần nền trống thừa",
            ha="center", va="center", fontsize=11.5, color=SLATE, fontweight="bold")

    # Bottom: Conceptual dense block reuse (exact same box coordinates!)
    ax.text(0.25, 1.80, "B. Cơ chế kết nối dày đặc bên trong mỗi khối DenseNet", fontsize=14.5, fontweight="bold", color=GREEN)
    bn_steps = [
        (0.25, 0.68, 1.25, 0.88, "#F1F5F9", BORDER, "Đặc trưng\nđầu vào"),
        (1.85, 0.68, 1.65, 0.88, SOFT_GREEN, GREEN, "Nén 1×1\nChuẩn hóa\n(96 kênh)"),
        (3.85, 0.68, 1.65, 0.88, SOFT_GREEN, GREEN, "Tích chập 3×3\nHọc nét mới\n(+24 kênh)"),
        (5.85, 0.68, 1.55, 0.88, NAVY, NAVY, "Ghép kênh\n(cũ + mới)"),
    ]
    for x, y, w, h, fc, ec, txt in bn_steps:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=fc, edgecolor=ec, linewidth=1.5))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#FFFFFF" if fc == NAVY else SLATE, linespacing=1.22)
    for i in range(len(bn_steps) - 1):
        ax.add_patch(FancyArrowPatch((bn_steps[i][0] + bn_steps[i][2] + 0.04, 1.12), (bn_steps[i + 1][0] - 0.04, 1.12), arrowstyle="-|>", mutation_scale=12, color=GREEN, linewidth=1.6))
    ax.add_patch(FancyArrowPatch((0.88, 0.63), (6.62, 0.63), connectionstyle="arc3,rad=0.11", arrowstyle="-|>", mutation_scale=12, color=AMBER, linewidth=1.8, linestyle="--"))
    ax.text(3.75, 0.07, "Giữ nét mảnh tầng nông kết hợp vùng nhìn rộng tầng sâu", ha="center", fontsize=11.5, color=AMBER, fontweight="bold")

    note = FancyBboxPatch((7.85, 0.38), 3.57, 1.15, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=SOFT_AMBER, edgecolor=AMBER, linewidth=1.5)
    ax.add_patch(note)
    ax.text(9.63, 1.25, "Vì sao chọn DenseNet?", ha="center", fontsize=12.4, fontweight="bold", color=AMBER)
    ax.text(9.63, 0.75, "Ký hiệu toán nhiều nét mảnh\n(chấm, trừ, mũ). Tái sử dụng đặc trưng\ngiúp giữ chi tiết trước khi vào GAT.", ha="center", va="center", fontsize=10.2, color=SLATE, linespacing=1.30)

    _save(fig, "chart_densenet_tensor.png")


def build_decoder_arm_diagram() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 4.7), facecolor="#FFFFFF")
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    ax.text(0.25, 4.35, "A. Cơ chế đánh dấu vùng đã đọc (tránh đọc lặp / bỏ sót ký tự)", fontsize=14.9, fontweight="bold", color=NAVY)
    arm_boxes = [
        (0.25, 3.00, 1.85, 1.05, SOFT_BLUE, BLUE, "Chú ý ảnh\ncác bước trước"),
        (2.45, 3.00, 1.80, 1.05, "#E0F2FE", BLUE, "Cộng dồn vùng\nđã dịch qua"),
        (4.60, 3.00, 1.65, 1.05, "#E0F2FE", TEAL, "Trải về lưới\n2 chiều"),
        (6.60, 3.00, 2.00, 1.05, SOFT_AMBER, AMBER, "Lọc 5×5 & che\nvùng nền trống"),
        (8.95, 3.00, 2.40, 1.05, NAVY, NAVY, "Ưu tiên vùng\nchưa được đọc"),
    ]
    for x, y, w, h, fc, ec, txt in arm_boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=11.0, fontweight="bold", color="#FFFFFF" if fc == NAVY else NAVY, linespacing=1.26)
    for i in range(len(arm_boxes) - 1):
        ax.add_patch(FancyArrowPatch((arm_boxes[i][0] + arm_boxes[i][2] + 0.04, 3.52), (arm_boxes[i + 1][0] - 0.04, 3.52), arrowstyle="-|>", mutation_scale=12, color=NAVY_MID, linewidth=1.6))

    # Bottom Left: Bidirectional Training
    ax.text(0.25, 2.42, "B. Học đọc hai chiều (tăng ổn định)", fontsize=14.7, fontweight="bold", color=NAVY)
    ax.add_patch(FancyBboxPatch((0.25, 0.72), 1.85, 1.25, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=SOFT_BLUE, edgecolor=NAVY, linewidth=1.5))
    ax.text(1.175, 1.35, "Đặc trưng ảnh\ngắn tọa độ 2D", ha="center", va="center", fontsize=12.4, fontweight="bold", color=NAVY, linespacing=1.3)

    ax.add_patch(FancyBboxPatch((2.60, 1.44), 3.55, 0.64, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor=SOFT_GREEN, edgecolor=GREEN, linewidth=1.4))
    ax.text(4.375, 1.76, "Chiều xuôi: Trái → Phải\n(dự đoán tuần tự)", ha="center", va="center", fontsize=11.5, fontweight="bold", color=GREEN, linespacing=1.22)

    ax.add_patch(FancyBboxPatch((2.60, 0.62), 3.55, 0.64, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor="#EDE9FE", edgecolor="#6D28D9", linewidth=1.4))
    ax.text(4.375, 0.94, "Chiều ngược: Phải → Trái\n(kiểm chéo cấu trúc)", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#5B21B6", linespacing=1.22)

    ax.add_patch(FancyArrowPatch((2.14, 1.50), (2.56, 1.76), arrowstyle="-|>", mutation_scale=12, color=GREEN, linewidth=1.5))
    ax.add_patch(FancyArrowPatch((2.14, 1.20), (2.56, 0.94), arrowstyle="-|>", mutation_scale=12, color="#6D28D9", linewidth=1.5))

    # Bottom Right: Fixed shared decoder
    ax.text(6.50, 2.42, "C. Giữ cố định bộ giải mã cho M1–M5", fontsize=14.7, fontweight="bold", color=NAVY)
    loss_box = FancyBboxPatch((6.50, 1.38), 4.85, 0.72, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=SOFT_AMBER, edgecolor=AMBER, linewidth=1.6)
    ax.add_patch(loss_box)
    ax.text(8.925, 1.74, "Học đồng thời: Đúng ký tự + Đúng cấu trúc", ha="center", va="center", fontsize=10.6, fontweight="bold", color=NAVY)

    beam_box = FancyBboxPatch((6.50, 0.45), 4.85, 0.76, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor="#F1F5F9", edgecolor=BLUE, linewidth=1.4)
    ax.add_patch(beam_box)
    ax.text(8.925, 0.83, "So sánh công bằng tuyệt đối khi suy luận:\nBeam = 10  |  Từ điển 113 ký hiệu", ha="center", va="center", fontsize=10.5, fontweight="bold", color=SLATE, linespacing=1.30)

    ax.text(5.80, 0.14, "Dùng chung bộ giải mã (3 lớp) cho cả 5 mô hình để khác biệt chỉ đến từ bộ đọc ảnh", ha="center", va="center", fontsize=10.8, color=MUTED, fontweight="bold")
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
    ax1.text(0, 0.08, "12.168", ha="center", va="center", fontsize=27.0, fontweight="bold", color=NAVY)
    ax1.text(0, -0.15, "mẫu CROHME", ha="center", va="center", fontsize=13.6, color=MUTED)
    ax1.set_title("Phân bố các tập dữ liệu CROHME", fontsize=16.1, fontweight="bold", color=NAVY, pad=8)
    ax1.legend(wedges, labels, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, fontsize=12.5)

    # Right: 4 real CROHME 2019 handwritten samples grid (2x2)
    fig.text(0.71, 0.90, "4 mẫu viết tay THẬT trích từ CROHME 2019", ha="center", fontsize=16.1, fontweight="bold", color=NAVY)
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
        ax.set_title(key, fontsize=11.8, color=MUTED, pad=7)
        ax.set_xlabel(tex, fontsize=14.0, color=NAVY, labelpad=6)

    _save(fig, "chart_01_crohme_splits.png")


def build_exprate_all_years() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 4.45), facecolor="#FFFFFF")
    groups = ["CROHME 2014\n(986 | Chọn mô hình)", "CROHME 2016\n(1.147 | Độc lập)", "CROHME 2019\n(1.199 | Độc lập)", "Trung bình\n(3 năm)"]
    data = {
        "M1: Mô hình gốc": [51.12, 50.65, 48.54, 50.10],
        "M2: GAT (tọa độ trước)": [49.39, 47.43, 46.71, 47.84],
        "M3: GAT chính (tọa độ sau)": [48.88, 50.74, 47.87, 49.17],
        "M4: Định hướng (1 lớp)": [49.90, 49.17, 47.87, 48.98],
        "M5: Định hướng (2 lớp)": [46.65, 45.68, 37.70, 43.35],
    }
    colors = [NAVY, "#94A3B8", BLUE, TEAL, RED]
    x = np.arange(len(groups))
    w = 0.165

    for idx, (label, vals) in enumerate(data.items()):
        offset = (idx - 2) * w
        bars = ax.bar(x + offset, vals, w * 0.90, label=label, color=colors[idx], edgecolor="white", linewidth=0.8, zorder=3)
        for g_i, (b, v) in enumerate(zip(bars, vals)):
            dy = 0.50
            if g_i in (2, 3) and idx == 3:
                dy = 2.05  # stagger M4 label above M3 (47,87/47,87 and 49,17/48,98) so zero touch
            elif g_i == 0 and idx == 1:
                dy = 2.35  # extra clearance for 49,39 next to 51,12
            ax.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:.2f}".replace(".", ","),
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY if idx in (0, 2) else SLATE, rotation=0)

    # Callout on M3 slightly edging M1 on 2016
    ax.annotate("M3 nhỉnh nhẹ 2016\n(50,74% vs 50,65%)", xy=(1, 53.0), xytext=(1.0, 57.5),
                ha="center", fontsize=10.8, fontweight="bold", color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.4),
                bbox=dict(boxstyle="round,pad=0.25", fc=SOFT_BLUE, ec=BLUE, lw=1))
    # Callout on M5 2019 drop
    ax.annotate("M5 suy giảm mạnh\n(−10,8 đpt)", xy=(2 + 2 * w, 40.5), xytext=(2 + 2.0 * w, 55.2),
                ha="center", fontsize=10.8, fontweight="bold", color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.3),
                bbox=dict(boxstyle="round,pad=0.22", fc=SOFT_RED, ec=RED, lw=1))

    ax.set_ylim(31, 62.5)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=12.5, fontweight="bold", color=NAVY)
    ax.set_ylabel("ExpRate (%) — Cao hơn tốt hơn ↑", fontsize=12.8, fontweight="bold", color=NAVY)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=3, frameon=False, fontsize=11.4)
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
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}".replace(".", ","),
                     ha="center", va="bottom", fontsize=10.9, fontweight="bold", color=SLATE, rotation=90)
    ax1.set_ylim(1.5, 3.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=13.7, fontweight="bold", color=NAVY)
    ax1.set_ylabel("MED — Thấp hơn tốt hơn ↓", fontsize=13.4, fontweight="bold", color=NAVY)
    ax1.set_title("Mean Edit Distance (MED) qua 3 năm", fontsize=14.9, fontweight="bold", color=NAVY, pad=10)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=5, frameon=False, fontsize=12.0)
    ax1.annotate("M3 tốt nhất 2019\n(2,02)", xy=(2, 2.48), xytext=(0.90, 3.22),
                 fontsize=11.5, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.3),
                 bbox=dict(boxstyle="round,pad=0.22", fc=SOFT_BLUE, ec=BLUE, lw=0.9))

    # Right: Tolerance staircase Macro Avg (ExpRate -> <=1 -> <=2)
    cats = ["ExpRate\n(0 lỗi)", "≤ 1 lỗi", "≤ 2 lỗi"]
    xc = np.arange(len(cats))
    series = [
        ("M1 Baseline", [50.10, 68.68, 76.98], NAVY, "o"),
        ("M3 Chính (PE sau)", [49.17, 67.17, 76.40], BLUE, "s"),
        ("M4 Định hướng 1L", [48.98, 67.43, 76.61], TEAL, "^"),
        ("M2 PE trước", [47.84, 66.12, 75.29], "#94A3B8", "d"),
        ("M5 Định hướng 2L", [43.35, 62.00, 72.27], RED, "v"),
    ]
    for lbl, vals, clr, mk in series:
        ax2.plot(xc, vals, marker=mk, markersize=7.5, linewidth=2.4, color=clr, label=lbl, zorder=4)
    # Annotate top gap on ExpRate <= 2
    ax2.annotate("76,98% (M1)\n76,61% (M4)\n76,40% (M3)", xy=(2, 76.6), xytext=(0.95, 76.2),
                 fontsize=11.7, fontweight="bold", color=NAVY,
                 bbox=dict(boxstyle="round,pad=0.25", fc=SOFT_BLUE, ec=BLUE, lw=0.9))
    ax2.set_ylim(40, 85.5)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=13.4, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Tỷ lệ biểu thức (%) — TB", fontsize=13.4, fontweight="bold", color=NAVY)
    ax2.set_title("Ngưỡng dung sai chỉnh sửa (Macro)", fontsize=14.9, fontweight="bold", color=NAVY, pad=10)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=11.8)

    fig.tight_layout(pad=1.6)
    _save(fig, "chart_03_med_and_thresholds.png")


def build_ablation_waterfall() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 4.35), facecolor="#FFFFFF")
    labels = ["M1\nMô hình gốc\n(không GAT)", "M2 − M1\nThêm GAT\n(PE trước)", "M3 − M2\nĐặt PE\nSAU GAT", "M4 − M3\nTổ hợp*\n(1L + hướng)", "M5 − M4\nTăng sâu\n(2L + hướng)", "M5 (2L)\nKết quả cuối\nSuy giảm"]
    bottoms = [0, 47.84, 47.84, 48.98, 43.35, 0]
    heights = [50.10, 2.26, 1.33, 0.19, 5.63, 43.35]
    colors = [NAVY, RED, GREEN, AMBER, RED, "#7F1D1D"]

    x = np.arange(len(labels))
    bars = ax.bar(x, heights, bottom=bottoms, width=0.58, color=colors, edgecolor="white", linewidth=1.2, zorder=3)

    # Connector dashed lines
    levels = [50.10, 47.84, 49.17, 48.98, 43.35]
    for i, lv in enumerate(levels):
        ax.plot([i + 0.29, i + 0.71], [lv, lv], color="#475569", linestyle="--", linewidth=1.3, zorder=2)

    texts = ["50,10%\n(MED 2,10)", "−2,26 đpt\n(MED +0,11)", "+1,33 đpt\n(MED −0,07)\n✓ Đổi đúng\n1 yếu tố", "−0,19 đpt\n(MED −0,08)\n*Đổi nhiều\nyếu tố", "−5,63 đpt\n(MED +0,59)", "43,35%\n(MED 2,65)"]
    for i, (b, t) in enumerate(zip(bars, texts)):
        y_pos = bottoms[i] + heights[i] + 0.55
        ax.text(b.get_x() + b.get_width() / 2, y_pos, t, ha="center", va="bottom",
                fontsize=11.8, fontweight="bold", color=colors[i] if i not in (0, 5) else NAVY, linespacing=1.22)

    # Highlight box around M3-M2 clean comparison (generous padding around wrapped text)
    rect = FancyBboxPatch((1.50, 40.5), 1.00, 16.6, boxstyle="round,pad=0.05,rounding_size=0.12",
                          facecolor="none", edgecolor=GREEN, linewidth=2.2, linestyle="--")
    ax.add_patch(rect)

    ax.set_ylim(38, 59.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.4, fontweight="bold", color=NAVY)
    ax.set_ylabel("ExpRate TB Macro (%)", fontsize=13.8, fontweight="bold", color=NAVY)
    ax.set_title("Biểu đồ Waterfall: Diễn biến ExpRate & MED từ M1 → M5", fontsize=15.4, fontweight="bold", color=NAVY, pad=12)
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
    fig.text(0.5, 0.96, "4 mẫu THẬT trên CROHME 2019: M3 khớp 100%, trong khi M2 & M1 đều sai",
             ha="center", fontsize=15.9, fontweight="bold", color=NAVY)

    for idx, (key, note) in enumerate(cases):
        y_top = 0.72 - idx * 0.225
        # Image axis
        ax = fig.add_axes([0.03, y_top, 0.28, 0.175])
        ax.imshow(_invert_crohme(imgs19[key]), cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(GREEN); sp.set_linewidth(1.8)
        ax.set_title(key, fontsize=11.5, color=MUTED, pad=6)

        # Text panel
        axt = fig.add_axes([0.33, y_top, 0.64, 0.175])
        axt.axis("off")
        axt.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01,rounding_size=0.04", facecolor="#F8FAFC", edgecolor=BORDER, linewidth=1.2))
        axt.text(0.02, 0.80, note, fontsize=12.7, fontweight="bold", color=NAVY, va="center")
        axt.text(0.02, 0.54, f"✓ M3 (edit=0):  {m3[key]['pred']}", fontsize=11.9, fontweight="bold", color=GREEN, va="center", family="monospace")
        axt.text(0.02, 0.30, f"✗ M2 (edit={m2[key]['dist']}):  {m2[key]['pred']}", fontsize=11.5, color=RED, va="center", family="monospace")
        axt.text(0.02, 0.10, f"✗ M1 (edit={m1[key]['dist']}):  {m1[key]['pred']}", fontsize=11.5, color="#475569", va="center", family="monospace")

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
                 va="center", fontsize=13.7, fontweight="bold", color=NAVY)
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=13.7, fontweight="bold", color=NAVY)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 412)
    ax1.set_xlabel("Số mẫu sai (Tổng: 625 / 1.199 mẫu)", fontsize=13.2, fontweight="bold", color=NAVY)
    ax1.set_title("625 lỗi của M3 — 2019 (57,8% ≤ 2 lỗi)", fontsize=13.8, fontweight="bold", color=NAVY, pad=8)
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
                 ha="center", va="bottom", fontsize=14.5, fontweight="bold", color=GREEN if v == 3.88 else SLATE)
    ax2.set_ylim(0, 5.5)
    ax2.set_ylabel("MED chỉ trên mẫu sai ↓", fontsize=13.4, fontweight="bold", color=NAVY)
    ax2.set_title("Mức độ nghiêm trọng lỗi của M3", fontsize=14.0, fontweight="bold", color=NAVY, pad=8)
    ax2.tick_params(axis="x", labelsize=10.6)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.6, w_pad=2.5)
    _save(fig, "chart_06_m3_error_profile.png")


def build_real_m3_errors(imgs19: dict) -> None:
    e19 = json.loads((KETQUA_DIR / "3_Corrected_GNN_PE_After/evaluation_results/errors_2019.json").read_text())
    err_cases = [
        ("UN19_1010_em_142", "Nhầm hình dạng\n(edit = 1)"),
        ("ISICal19_1207_em_840", "Nhầm nét H/M\n(edit = 1)"),
        ("UN19_1047_em_688", "Nhầm hoa/thường F/f\n(edit = 1)"),
        ("UN19_1017_em_229", "Thiếu chỉ số dưới\n(edit = 5)"),
    ]
    fig = plt.figure(figsize=(11.6, 3.05), facecolor="#FFFFFF")
    for idx, (key, tag) in enumerate(err_cases):
        x0 = 0.015 + idx * 0.246
        ax = fig.add_axes([x0, 0.40, 0.225, 0.42])
        ax.imshow(_invert_crohme(imgs19[key]), cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        ec = AMBER if e19[key]["dist"] == 1 else RED
        for sp in ax.spines.values():
            sp.set_edgecolor(ec); sp.set_linewidth(1.8)
        ax.set_title(tag, fontsize=11.2, fontweight="bold", color=ec, pad=6)

        axt = fig.add_axes([x0, 0.03, 0.225, 0.36])
        axt.axis("off")
        axt.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="#F8FAFC", edgecolor=BORDER, linewidth=1.0))
        axt.text(0.5, 0.77, key, ha="center", va="center", fontsize=10.9, color=MUTED)
        axt.text(0.5, 0.48, f"M3: {e19[key]['pred']}", ha="center", va="center", fontsize=11.5, fontweight="bold", color=RED, family="monospace")
        axt.text(0.5, 0.19, f"GT: {e19[key]['gt']}", ha="center", va="center", fontsize=11.5, fontweight="bold", color=GREEN, family="monospace")

    _save(fig, "chart_07a_real_m3_errors.png")


def build_demo_pipeline_real() -> None:
    fig = plt.figure(figsize=(11.6, 3.85), facecolor="#FFFFFF")
    fig.text(0.5, 0.94, "Quy trình 4 bước của ứng dụng số hóa công thức từ trang giấy",
             ha="center", fontsize=15.9, fontweight="bold", color=NAVY)

    # Step 1: Real photo anh04.jpg
    ax1 = fig.add_axes([0.02, 0.24, 0.26, 0.56])
    raw_im = Image.open(DATADEMO_DIR / "anh04.jpg")
    ax1.imshow(raw_im)
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor(BLUE); sp.set_linewidth(2.0)
    ax1.set_title("1. Ảnh chụp trang giấy", fontsize=13.4, fontweight="bold", color=NAVY, pad=7)
    ax1.set_xlabel("Khoanh vùng từng công thức\n(không khoanh từng chữ cái)", fontsize=11.8, color=MUTED, labelpad=7)

    # Arrow 1
    fig.text(0.30, 0.52, "→", ha="center", va="center", fontsize=25.9, fontweight="bold", color=AMBER)

    # Step 2: Real normalized black-bg bitmap
    ax2 = fig.add_axes([0.32, 0.24, 0.29, 0.56])
    norm_im = Image.open(DATADEMO_DIR / "anh04_crohme_h128_black.png")
    ax2.imshow(norm_im, cmap="gray", vmin=0, vmax=255)
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor(TEAL); sp.set_linewidth(2.0)
    ax2.set_title("2. Tiền xử lý ảnh đầu vào", fontsize=13.4, fontweight="bold", color=TEAL, pad=7)
    ax2.set_xlabel("Làm sạch nền, chuyển về\nnét trắng nền đen chuẩn", fontsize=11.8, color=MUTED, labelpad=7)

    # Arrow 2
    fig.text(0.63, 0.52, "→", ha="center", va="center", fontsize=25.9, fontweight="bold", color=AMBER)

    # Step 3: Model Server + KaTeX render
    ax3 = fig.add_axes([0.65, 0.24, 0.33, 0.56])
    ax3.axis("off")
    ax3.add_patch(FancyBboxPatch((0.02, 0.56), 0.96, 0.40, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=NAVY, edgecolor=NAVY, linewidth=1.6))
    ax3.text(0.50, 0.82, "3. Chạy mô hình nhận dạng", ha="center", va="center", fontsize=13.7, fontweight="bold", color="#FDE68A")
    ax3.text(0.50, 0.65, "Mặc định M4 (MED 2,06) • Đổi sang M3", ha="center", va="center", fontsize=11.8, color="#FFFFFF")

    ax3.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.40, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=SOFT_GREEN, edgecolor=GREEN, linewidth=1.8))
    ax3.text(0.50, 0.33, "4. Hiển thị trực quan & Sửa nhanh", ha="center", va="center", fontsize=13.1, fontweight="bold", color=GREEN)
    ax3.text(0.50, 0.16, r"$(a + b)^2 = a^2 + 2ab + b^2$", ha="center", va="center", fontsize=17.3, fontweight="bold", color=NAVY)
    ax3.set_title("3–4. Nhận dạng & Xem trước LaTeX", fontsize=13.4, fontweight="bold", color=GREEN, pad=7)

    fig.text(0.5, 0.04, "Chạy trực tiếp trên máy cá nhân (0,5–2 giây/công thức), xuất mã LaTeX để sửa nhanh nếu lệch.",
             ha="center", fontsize=12.5, color=SLATE, fontweight="bold")
    _save(fig, "chart_07b_demo_pipeline_real.png")


def _crop_and_clean_photo(path: Path, box: tuple[int, int, int, int], stretch: bool = True) -> np.ndarray:
    """Crop a real paper photo cleanly and gently boost ink contrast for slide projection."""
    im = Image.open(path).convert("RGB").crop(box)
    arr = np.array(im, dtype=np.float32)
    if stretch:
        gray = arr.mean(axis=2)
        p_lo, p_hi = np.percentile(gray, (1.5, 92.0))
        if p_hi > p_lo + 20:
            arr = np.clip((arr - p_lo) / (p_hi - p_lo) * 250.0 + 4.0, 0, 255)
    return arr.astype(np.uint8)


def build_img_to_latex_walkthrough() -> None:
    """Slide 9 hero diagram: real handwritten photo -> 8-neighbor grid -> step-by-step LaTeX (NO character detection)."""
    fig = plt.figure(figsize=(11.8, 4.55), facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#FFFFFF")
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 4.55)
    ax.axis("off")

    ax.text(5.90, 4.24, "Cơ chế Mã hóa – Giải mã:  Dịch thẳng ảnh 2D thành chuỗi LaTeX",
            ha="center", va="center", fontsize=14.9, fontweight="bold", color=NAVY)

    # 3 stage outer cards (exact round coordinates for 60 FPS neon borders!)
    s1 = FancyBboxPatch((0.22, 0.56), 3.16, 3.38, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="#F8FAFC", edgecolor=BLUE, linewidth=1.7)
    s2 = FancyBboxPatch((3.74, 0.56), 3.42, 3.38, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="#F0FDFA", edgecolor=TEAL, linewidth=1.7)
    s3 = FancyBboxPatch((7.52, 0.56), 4.06, 3.38, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="#F0FDF4", edgecolor=GREEN, linewidth=1.7)
    for p in (s1, s2, s3):
        ax.add_patch(p)

    # Connecting arrows between stages
    ax.add_patch(FancyArrowPatch((3.42, 2.25), (3.70, 2.25), arrowstyle="-|>", mutation_scale=16, color=AMBER, linewidth=2.4))
    ax.add_patch(FancyArrowPatch((7.20, 2.25), (7.48, 2.25), arrowstyle="-|>", mutation_scale=16, color=AMBER, linewidth=2.4))

    # Stage headers
    ax.text(1.80, 3.68, "1. Ảnh đầu vào", ha="center", va="center", fontsize=13.3, fontweight="bold", color=BLUE)
    ax.text(1.80, 3.37, "(Ảnh tự chụp anh03.jpg)", ha="center", va="center", fontsize=11.4, color=MUTED)

    ax.text(5.45, 3.68, "2. Lưới 8 hướng + Tọa độ", ha="center", va="center", fontsize=13.8, fontweight="bold", color=TEAL)
    ax.text(5.45, 3.37, "(DenseNet → GAT → 2D)", ha="center", va="center", fontsize=11.4, color=MUTED)

    ax.text(9.55, 3.68, "3. Sinh từng ký hiệu LaTeX", ha="center", va="center", fontsize=13.3, fontweight="bold", color=GREEN)
    ax.text(9.55, 3.37, "(Transformer + nhớ vùng đọc)", ha="center", va="center", fontsize=11.4, color=MUTED)

    # Real cropped handwritten formula from DataDemo/anh03.jpg: ∫ x² dx = x³/3 + C
    crop = _crop_and_clean_photo(DATADEMO_DIR / "anh03.jpg", (45, 305, 765, 615), stretch=True)

    # Stage 1 image box
    ax_im1 = fig.add_axes([0.38 / 11.8, 1.38 / 4.55, 2.84 / 11.8, 1.62 / 4.55])
    ax_im1.imshow(crop)
    ax_im1.set_xticks([]); ax_im1.set_yticks([])
    for sp in ax_im1.spines.values():
        sp.set_edgecolor(BLUE); sp.set_linewidth(1.4)

    # Stage 1 bottom caption & red badge
    ax.text(1.80, 1.15, "Đưa nguyên ảnh vào mạng\n(không dò từng chữ)", ha="center", va="center", fontsize=11.3, color=SLATE, linespacing=1.24)
    ax.add_patch(FancyBboxPatch((0.36, 0.65), 2.88, 0.32, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=SOFT_RED, edgecolor=RED, linewidth=1.2))
    ax.text(1.80, 0.81, "✕ Không cắt từng chữ cái", ha="center", va="center", fontsize=11.5, fontweight="bold", color=RED)

    # Stage 2 image box with overlaid 5x9 feature grid + 8-neighbor arrows around fraction x³/3
    ax_im2 = fig.add_axes([3.92 / 11.8, 1.38 / 4.55, 3.06 / 11.8, 1.62 / 4.55])
    ax_im2.imshow(crop, alpha=0.80)
    ih, iw = crop.shape[:2]
    n_rows, n_cols = 5, 9
    for r in range(1, n_rows):
        ax_im2.axhline(r * ih / n_rows, color=TEAL, linewidth=0.9, alpha=0.72, linestyle="-")
    for c in range(1, n_cols):
        ax_im2.axvline(c * iw / n_cols, color=TEAL, linewidth=0.9, alpha=0.72, linestyle="-")
    # Highlight center node over fraction bar (row 2, col 5) and 8-neighbor links
    cr, cc = 2, 5
    cx, cy = (cc + 0.5) * iw / n_cols, (cr + 0.5) * ih / n_rows
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nx, ny = (cc + dc + 0.5) * iw / n_cols, (cr + dr + 0.5) * ih / n_rows
            ax_im2.annotate("", xy=(nx, ny), xytext=(cx, cy),
                            arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.45, shrinkA=3, shrinkB=3))
    ax_im2.scatter([cx], [cy], s=58, color=AMBER, edgecolor="#FFFFFF", linewidth=1.2, zorder=5)
    # Subtle coordinate corner markers
    ax_im2.text(8, 28, "(0,0)", fontsize=10.6, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=TEAL, lw=0.7, alpha=0.92))
    ax_im2.text(iw - 82, ih - 12, "(4,8)", fontsize=10.6, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=TEAL, lw=0.7, alpha=0.92))
    ax_im2.set_xticks([]); ax_im2.set_yticks([])
    for sp in ax_im2.spines.values():
        sp.set_edgecolor(TEAL); sp.set_linewidth(1.5)

    ax.text(5.45, 1.15, "Tử số (x³) ↔ gạch ↔ mẫu (3)\ntự liên kết theo trọng số học", ha="center", va="center", fontsize=11.2, color=SLATE, linespacing=1.24)
    ax.add_patch(FancyBboxPatch((3.90, 0.65), 3.10, 0.32, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#CCFBF1", edgecolor=TEAL, linewidth=1.2))
    ax.text(5.45, 0.81, "Gom ngữ cảnh → gắn tọa độ 2D", ha="center", va="center", fontsize=11.4, fontweight="bold", color="#0F766E")

    # Stage 3: 3 stacked attention -> token decoding rows + full LaTeX strip
    steps = [
        ("B1", "Nhìn vùng ∫", r"\int", BLUE, SOFT_BLUE),
        ("B6", "Nhìn x³ / 3", r"\frac{x^3}", AMBER, SOFT_AMBER),
        ("B12", "Nhìn 3, +C", r"{3}+C", TEAL, "#CCFBF1"),
    ]
    ry = 2.66
    for lbl, focus, tok, col, bg in steps:
        ax.add_patch(FancyBboxPatch((7.72, ry), 3.66, 0.50, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=bg, edgecolor=col, linewidth=1.3))
        ax.text(8.08, ry + 0.25, lbl, ha="center", va="center", fontsize=11.5, fontweight="bold", color=col)
        ax.text(9.10, ry + 0.25, focus, ha="center", va="center", fontsize=11.7, color=SLATE, fontweight="bold")
        ax.text(10.56, ry + 0.25, f"→ {tok}", ha="center", va="center", fontsize=11.8, fontweight="bold", color=NAVY, family="DejaVu Sans Mono")
        ry -= 0.62

    # Full output LaTeX bar
    ax.add_patch(FancyBboxPatch((7.72, 1.06), 3.66, 0.33, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=NAVY, edgecolor=NAVY, linewidth=1.2))
    ax.text(9.55, 1.225, r"\int x^2 dx = \frac{x^3}{3} + C", ha="center", va="center", fontsize=11.8, fontweight="bold", color="#FDE68A", family="DejaVu Sans Mono")

    ax.add_patch(FancyBboxPatch((7.72, 0.65), 3.66, 0.32, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#DCFCE7", edgecolor=GREEN, linewidth=1.2))
    ax.text(9.55, 0.81, "✓ Nhớ vùng đã đọc → tránh lặp/sót", ha="center", va="center", fontsize=11.4, fontweight="bold", color=GREEN)

    # Bottom crisp summary line
    ax.text(5.90, 0.25, "Ảnh → lưới đặc trưng (không cắt chữ) → gom ngữ cảnh 8 hướng → gắn tọa độ 2D → sinh LaTeX.",
            ha="center", va="center", fontsize=12.1, fontweight="bold", color=NAVY)

    _save(fig, "chart_08_img_to_latex_walkthrough.png")


def build_crohme_evolution_vs_real(imgs19: dict) -> None:
    """Slide 17: 3 CROHME benchmarks evolution (why 3 sets) + real CROHME vs self-captured DataDemo photos."""
    fig = plt.figure(figsize=(11.8, 4.65), facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#FFFFFF")
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 4.65)
    ax.axis("off")

    # TOP HALF: Why 3 CROHME test sets?
    ax.text(0.26, 4.38, "A.  Vì sao đánh giá 3 tập CROHME? (Khác người viết, độ khó tăng dần)",
            ha="left", va="center", fontsize=14.5, fontweight="bold", color=NAVY)

    sets_info = [
        (0.26, "CROHME 2014 • 986 mẫu", "Tập chuẩn đời đầu",
         "• Công thức gọn hơn\n• Dùng chung chọn mô hình\n• M1: 51,12% | M4: 49,90%",
         "Cần thêm tập độc lập\nđể tránh chọn ăn may", AMBER, SOFT_AMBER),
        (4.14, "CROHME 2016 • 1.147 mẫu", "Kiểm thử độc lập #1",
         "• Nhiều nét chữ mới\n• Không tham gia chọn\n• M1: 50,65% | M3: 50,74%",
         "M3 bám sát mô hình gốc\ntrên dữ liệu mới", BLUE, SOFT_BLUE),
        (8.02, "CROHME 2019 • 1.199 mẫu", "Độc lập #2 (Khó nhất)",
         "• Đa dạng & dài nhất\n• Cả 5 mô hình giảm điểm\n• M1: 48,54% | M5: 37,70%",
         "M3 tốt MED (2,02);\nM5 lộ rõ suy giảm", RED, SOFT_RED),
    ]
    for x0, title, sub, body, badge, col, bg in sets_info:
        ax.add_patch(FancyBboxPatch((x0, 2.54), 3.52, 1.64, boxstyle="round,pad=0.04,rounding_size=0.10", facecolor=bg, edgecolor=col, linewidth=1.6))
        ax.text(x0 + 1.76, 4.00, title, ha="center", va="center", fontsize=12.6, fontweight="bold", color=col)
        ax.text(x0 + 1.76, 3.74, sub, ha="center", va="center", fontsize=11.3, fontweight="bold", color=NAVY)
        ax.text(x0 + 0.14, 3.31, body, ha="left", va="center", fontsize=10.9, color=SLATE, linespacing=1.28)
        ax.add_patch(FancyBboxPatch((x0 + 0.14, 2.59), 3.24, 0.39, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="#FFFFFF", edgecolor=col, linewidth=1.0))
        ax.text(x0 + 1.76, 2.785, badge, ha="center", va="center", fontsize=10.6, fontweight="bold", color=col, linespacing=1.18)

    ax.add_patch(FancyArrowPatch((3.83, 3.36), (4.09, 3.36), arrowstyle="-|>", mutation_scale=14, color=NAVY_MID, linewidth=2.0))
    ax.add_patch(FancyArrowPatch((7.71, 3.36), (7.97, 3.36), arrowstyle="-|>", mutation_scale=14, color=NAVY_MID, linewidth=2.0))

    # BOTTOM HALF: Benchmark vs Self-captured real paper photos
    ax.text(0.26, 2.25, "B.  Đối sánh 2 lớp dữ liệu:  Benchmark chuẩn vs Ảnh tự chụp thực tế",
            ha="left", va="center", fontsize=14.5, fontweight="bold", color=NAVY)

    # Left card: CROHME international benchmark
    ax.add_patch(FancyBboxPatch((0.26, 0.18), 5.45, 1.88, boxstyle="round,pad=0.04,rounding_size=0.10", facecolor="#F8FAFC", edgecolor=BLUE, linewidth=1.6))
    ax.text(2.985, 1.87, "1. Chuẩn quốc tế CROHME (12.168)", ha="center", va="center", fontsize=13.2, fontweight="bold", color=BLUE)
    crohme_sample = _invert_crohme(imgs19["UN19wb_1117_em_1137"])
    ax_c = fig.add_axes([0.44 / 11.8, 0.72 / 4.65, 2.34 / 11.8, 0.96 / 4.65])
    ax_c.imshow(crohme_sample, cmap="gray")
    ax_c.set_xticks([]); ax_c.set_yticks([])
    for sp in ax_c.spines.values():
        sp.set_edgecolor(BLUE); sp.set_linewidth(1.2)
    ax.text(1.61, 0.44, "Ảnh cắt sẵn nền sạch\n(một công thức duy nhất)", ha="center", va="center", fontsize=10.7, color=MUTED, linespacing=1.22)
    ax.text(2.94, 1.07,
            "• Chuẩn 113 ký hiệu LaTeX\n"
            "• ~9.000 mẫu huấn luyện\n"
            "• So sánh khách quan\n"
            "• Kiểm tra tổng quát hóa\n"
            "  trên nhiều người viết mới",
            ha="left", va="center", fontsize=11.5, color=SLATE, linespacing=1.34)

    # Right card: Self-captured real paper photos (DataDemo)
    ax.add_patch(FancyBboxPatch((6.09, 0.18), 5.45, 1.88, boxstyle="round,pad=0.04,rounding_size=0.10", facecolor=SOFT_GREEN, edgecolor=GREEN, linewidth=1.6))
    ax.text(8.815, 1.87, "2. Ảnh giấy tự chụp (DataDemo)", ha="center", va="center", fontsize=13.2, fontweight="bold", color=GREEN)

    p1 = _crop_and_clean_photo(DATADEMO_DIR / "anh01.jpg", (95, 110, 1740, 810), stretch=False)
    p5 = _crop_and_clean_photo(DATADEMO_DIR / "anh05.jpg", (180, 160, 1950, 820), stretch=False)
    ax_d1 = fig.add_axes([6.26 / 11.8, 1.10 / 4.65, 2.34 / 11.8, 0.62 / 4.65])
    ax_d1.imshow(p1); ax_d1.set_xticks([]); ax_d1.set_yticks([])
    for sp in ax_d1.spines.values():
        sp.set_edgecolor(GREEN); sp.set_linewidth(1.1)
    ax_d2 = fig.add_axes([6.26 / 11.8, 0.42 / 4.65, 2.34 / 11.8, 0.62 / 4.65])
    ax_d2.imshow(p5); ax_d2.set_xticks([]); ax_d2.set_yticks([])
    for sp in ax_d2.spines.values():
        sp.set_edgecolor(GREEN); sp.set_linewidth(1.1)
    ax.text(7.43, 0.28, "Nhiều dòng, bóng & in hằn", ha="center", va="center", fontsize=10.6, color=MUTED)

    ax.text(8.76, 1.07,
            "• Tự viết & chụp điện thoại\n"
            "• Nhiều dòng, lệch sáng,\n"
            "  bóng tay & mực mặt sau\n"
            "• Tự xây tách dòng & làm\n"
            "  sạch nền cho ứng dụng",
            ha="left", va="center", fontsize=11.5, color=SLATE, linespacing=1.34)

    _save(fig, "chart_01b_crohme_evolution_vs_real.png")


def build_exprate_vs_med_meaning() -> None:
    """Slide 22: Real-world meaning of MED vs ExpRate + heavy-error MED bar chart + 2-level comparison with TAMER."""
    fig = plt.figure(figsize=(11.8, 4.65), facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#FFFFFF")
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 4.65)
    ax.axis("off")

    # LEFT HALF: Why ExpRate (0/1) needs MED + Heavy-error bar chart
    ax.text(0.22, 4.38, "A.  Vì sao ExpRate cần đi kèm MED?", ha="left", va="center", fontsize=14.5, fontweight="bold", color=NAVY)

    # 2 visual contrast cards
    ax.add_patch(FancyBboxPatch((0.22, 3.26), 2.74, 0.90, boxstyle="round,pad=0.03,rounding_size=0.09", facecolor=SOFT_GREEN, edgecolor=GREEN, linewidth=1.4))
    ax.text(1.59, 3.96, "Lỗi nhẹ (MED=1) • ExpRate 0%", ha="center", va="center", fontsize=10.9, fontweight="bold", color=GREEN)
    ax.text(1.59, 3.68, "Nhầm ΔA → AA (1 ký tự)", ha="center", va="center", fontsize=11.8, fontweight="bold", color=NAVY)
    ax.text(1.59, 3.41, "✓ Sửa ~2 giây (57,8% lỗi)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=GREEN)

    ax.add_patch(FancyBboxPatch((3.12, 3.26), 2.74, 0.90, boxstyle="round,pad=0.03,rounding_size=0.09", facecolor=SOFT_RED, edgecolor=RED, linewidth=1.4))
    ax.text(4.49, 3.96, "Lỗi nặng (MED≥7) • ExpRate 0%", ha="center", va="center", fontsize=10.9, fontweight="bold", color=RED)
    ax.text(4.49, 3.68, "Vỡ cấu trúc / lặp phân số", ha="center", va="center", fontsize=11.8, fontweight="bold", color=NAVY)
    ax.text(4.49, 3.41, "✕ Phải gõ lại từ đầu", ha="center", va="center", fontsize=11.0, fontweight="bold", color=RED)

    # Inset bar chart: Heavy-error MED (edit >= 3), M1 vs M4
    ax_bar = fig.add_axes([0.74 / 11.8, 0.72 / 4.65, 4.98 / 11.8, 2.15 / 4.65])
    years = ["CROHME 2014", "CROHME 2016", "CROHME 2019"]
    m1_heavy = [7.37, 7.65, 7.73]
    m4_heavy = [7.06, 7.32, 7.33]
    xb = np.arange(len(years))
    bw = 0.34
    b1 = ax_bar.bar(xb - bw / 2, m1_heavy, bw, color=NAVY, label="M1 (Gốc)", zorder=3)
    b4 = ax_bar.bar(xb + bw / 2, m4_heavy, bw, color=GREEN, label="M4 (1 lớp)", zorder=3)
    for bar, val in zip(b1, m1_heavy):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=11.7, fontweight="bold", color=NAVY)
    for bar, val in zip(b4, m4_heavy):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=11.7, fontweight="bold", color=GREEN)
    # Delta annotations above each pair
    deltas = ["−0,31", "−0,33", "−0,40"]
    for i, d in enumerate(deltas):
        ax_bar.text(i, max(m1_heavy[i], m4_heavy[i]) + 0.45, f"M4 {d}", ha="center", va="bottom", fontsize=10.9, fontweight="bold", color=GREEN,
                    bbox=dict(boxstyle="round,pad=0.18", fc=SOFT_GREEN, ec=GREEN, lw=0.8))
    ax_bar.set_ylim(6.0, 9.20)
    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels(years, fontsize=11.8, fontweight="bold", color=NAVY)
    ax_bar.set_ylabel("MED lỗi nặng ↓", fontsize=11.5, fontweight="bold", color=NAVY)
    ax_bar.set_title("Nhóm lỗi nặng (≥ 3 ký tự): M4 luôn nhẹ hơn M1", fontsize=12.2, fontweight="bold", color=NAVY, pad=6)
    ax_bar.yaxis.grid(True, linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.tick_params(axis="y", labelsize=9.0)
    ax_bar.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER, fontsize=11.0)

    ax.text(3.04, 0.25, "ExpRate là số 1 — MED bổ sung góc nhìn sửa tay.",
            ha="center", va="center", fontsize=11.7, fontweight="bold", color=MUTED)

    # Vertical subtle divider
    ax.plot([6.08, 6.08], [0.22, 4.45], color=BORDER, linewidth=1.2, linestyle="--")

    # RIGHT HALF: Honest 2-level comparison with TAMER + 3 real contributions
    ax.text(6.30, 4.38, "B.  Đối chiếu 2 mức với bài báo gốc TAMER", ha="left", va="center", fontsize=14.5, fontweight="bold", color=NAVY)

    # Level 1 card
    ax.add_patch(FancyBboxPatch((6.30, 3.24), 5.26, 0.92, boxstyle="round,pad=0.04,rounding_size=0.10", facecolor=SOFT_AMBER, edgecolor=AMBER, linewidth=1.5))
    ax.text(6.50, 3.94, "Mức 1 — Số công bố gốc TAMER", ha="left", va="center", fontsize=13.0, fontweight="bold", color=AMBER)
    ax.text(6.50, 3.53,
            "• Train dài (300–400 ep + giảm tốc độ học).\n"
            "• Khác tài nguyên → KHÔNG tuyên bố vượt.",
            ha="left", va="center", fontsize=11.8, color=SLATE, linespacing=1.34)

    # Level 2 card
    ax.add_patch(FancyBboxPatch((6.30, 2.12), 5.26, 0.92, boxstyle="round,pad=0.04,rounding_size=0.10", facecolor=SOFT_BLUE, edgecolor=BLUE, linewidth=1.5))
    ax.text(6.50, 2.82, "Mức 2 — Đối chứng cùng 100 epoch", ha="left", va="center", fontsize=13.0, fontweight="bold", color=BLUE)
    ax.text(6.50, 2.41,
            "• M1 (gốc) cao nhất ExpRate TB: 50,10%.\n"
            "• M3 (49,17%) & M4 (48,98%) CHƯA vượt M1.",
            ha="left", va="center", fontsize=11.8, color=SLATE, linespacing=1.34)

    # 3 real contributions card
    ax.add_patch(FancyBboxPatch((6.30, 0.24), 5.26, 1.68, boxstyle="round,pad=0.04,rounding_size=0.10", facecolor=SOFT_GREEN, edgecolor=GREEN, linewidth=1.6))
    ax.text(6.50, 1.70, "3 đóng góp thực chất của Đề án ứng dụng", ha="left", va="center", fontsize=13.0, fontweight="bold", color=GREEN)
    ax.text(6.50, 0.95,
            "1. Kiến trúc: Tọa độ 2D SAU GAT (+1,33 đpt)\n"
            "   và chỉ rõ giới hạn độ sâu ở M5.\n"
            "2. Phân tích lỗi: M4 nhẹ hơn (−0,31 → −0,40);\n"
            "   57,8% lỗi M3-2019 chỉ sai 1–2 ký tự.\n"
            "3. Ứng dụng thật: Trợ lý số hóa trang giấy.",
            ha="left", va="center", fontsize=11.7, color=SLATE, linespacing=1.34)

    _save(fig, "chart_03b_exprate_vs_med_meaning.png")


def build_story_intro_diagram() -> None:
    """Slide 3 narrative intro storyboard: (1) Problem -> (2) TAMER base paper -> (3) Gap -> (4) Our solution."""
    fig = plt.figure(figsize=(11.8, 4.55), facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#FFFFFF")
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 4.55)
    ax.axis("off")

    ax.text(5.90, 4.24, "Bức tranh tổng thể:  Đề tài làm gì, kế thừa từ đâu và giải quyết vấn đề nào?",
            ha="center", va="center", fontsize=14.9, fontweight="bold", color=NAVY)

    cols = [
        (0.20, "①  Bài toán thực tế", "Ảnh viết tay → Mã LaTeX", BLUE, SOFT_BLUE,
         "Học & soạn thảo toán nhanh",
         "• Dịch ảnh biểu thức 2D\n  thành chuỗi LaTeX dùng ngay.\n• Khó vì phân số, căn, mũ\n  lồng ghép nhiều tầng."),
        (3.14, "②  Bài báo gốc (TAMER)", "Khung nền kế thừa (2025)", NAVY, "#F1F5F9",
         "DenseNet → Transformer",
         "• Nền rất mạnh: giải mã\n  2 chiều + nhớ vùng đã đọc.\n• Chưa có mạng đồ thị (GNN)\n  để các ô trao đổi ngữ cảnh."),
        (6.08, "③  Vấn đề đặt ra", "Khoảng trống nghiên cứu", RED, SOFT_RED,
         "Đồ thị ký tự vs Đồ thị lưới",
         "• Đồ thị ký tự phải cắt từng\n  chữ → dễ sai dây chuyền.\n• Ghép GAT lên lưới: chưa rõ\n  vị trí tọa độ 2D & độ sâu."),
        (9.02, "④  Giải pháp của em", "Đóng góp thực nghiệm", GREEN, SOFT_GREEN,
         "5 mô hình M1–M5 + App thật",
         "• Đồ thị lưới 8 hướng + GAT\n  trực tiếp, không cắt chữ.\n• Đối chứng 12.168 mẫu +\n  app số hóa trang giấy."),
    ]

    col_w = 2.58
    for idx, (x0, title, sub, col, bg, pill, body) in enumerate(cols):
        # Outer card
        ax.add_patch(FancyBboxPatch((x0, 0.56), col_w, 3.38, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor=bg, edgecolor=col, linewidth=1.8))
        # Colored header bar
        ax.add_patch(FancyBboxPatch((x0, 3.22), col_w, 0.72, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor=col, edgecolor=col, linewidth=1.0))
        ax.text(x0 + col_w / 2, 3.66, title, ha="center", va="center", fontsize=13.2, fontweight="bold", color="#FFFFFF")
        ax.text(x0 + col_w / 2, 3.38, sub, ha="center", va="center", fontsize=11.3, color="#E2E8F0", fontweight="bold")

        # Middle visual slot (y = 2.02..3.06)
        if idx == 0:
            # Real cropped handwritten formula from DataDemo/anh03.jpg
            crop = _crop_and_clean_photo(DATADEMO_DIR / "anh03.jpg", (45, 305, 765, 615), stretch=True)
            ax_im = fig.add_axes([(x0 + 0.14) / 11.8, 2.18 / 4.55, (col_w - 0.28) / 11.8, 0.86 / 4.55])
            ax_im.imshow(crop)
            ax_im.set_xticks([]); ax_im.set_yticks([])
            for sp in ax_im.spines.values():
                sp.set_edgecolor(BLUE); sp.set_linewidth(1.3)
            ax.text(x0 + col_w / 2, 1.98, r"$\rightarrow\ \int x^2 dx = \frac{x^3}{3} + C$",
                    ha="center", va="center", fontsize=11.5, fontweight="bold", color=BLUE)
        elif idx == 1:
            ax.add_patch(FancyBboxPatch((x0 + 0.16, 2.48), col_w - 0.32, 0.50, boxstyle="round,pad=0.03,rounding_size=0.08",
                                        facecolor="#FFFFFF", edgecolor=NAVY, linewidth=1.3))
            ax.text(x0 + col_w / 2, 2.73, "DenseNet  →  Transformer", ha="center", va="center", fontsize=10.3, fontweight="bold", color=NAVY)
            ax.add_patch(FancyBboxPatch((x0 + 0.42, 1.94), col_w - 0.84, 0.38, boxstyle="round,pad=0.02,rounding_size=0.07",
                                        facecolor=NAVY, edgecolor=NAVY, linewidth=1.0))
            ax.text(x0 + col_w / 2, 2.13, "Mô hình gốc (M1)", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#FDE68A")
        elif idx == 2:
            ax.add_patch(FancyBboxPatch((x0 + 0.16, 2.50), col_w - 0.32, 0.46, boxstyle="round,pad=0.03,rounding_size=0.08",
                                        facecolor="#FFFFFF", edgecolor=RED, linewidth=1.3, linestyle="--"))
            ax.text(x0 + col_w / 2, 2.73, "✕  Cắt chữ → lỗi dây chuyền", ha="center", va="center", fontsize=9.8, fontweight="bold", color=RED)
            ax.add_patch(FancyBboxPatch((x0 + 0.16, 1.94), col_w - 0.32, 0.42, boxstyle="round,pad=0.03,rounding_size=0.08",
                                        facecolor="#FFFBEB", edgecolor=AMBER, linewidth=1.3))
            ax.text(x0 + col_w / 2, 2.15, "?  Tọa độ 2D: trước / sau GAT", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#B45309")
        else:
            ax.add_patch(FancyBboxPatch((x0 + 0.16, 2.50), col_w - 0.32, 0.46, boxstyle="round,pad=0.03,rounding_size=0.08",
                                        facecolor="#FFFFFF", edgecolor=GREEN, linewidth=1.3))
            ax.text(x0 + 0.16 + (col_w - 0.32) / 2, 2.73, "✓  Lưới 8 hướng + GAT (M2–M5)", ha="center", va="center", fontsize=9.3, fontweight="bold", color=GREEN)
            ax.add_patch(FancyBboxPatch((x0 + 0.16, 1.94), col_w - 0.32, 0.42, boxstyle="round,pad=0.03,rounding_size=0.08",
                                        facecolor=GREEN, edgecolor=GREEN, linewidth=1.0))
            ax.text(x0 + 0.16 + (col_w - 0.32) / 2, 2.15, "✓  Ứng dụng số hóa chạy thật", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#FFFFFF")

        # Divider line inside card
        ax.plot([x0 + 0.18, x0 + col_w - 0.18], [1.78, 1.78], color=col, linewidth=1.0, alpha=0.45)

        # Bottom body text (big legible bullets)
        ax.text(x0 + 0.14, 1.18, body, ha="left", va="center", fontsize=10.3, color=SLATE, linespacing=1.35)

        # Connecting arrow to next column
        if idx < 3:
            ax.add_patch(FancyArrowPatch((x0 + col_w + 0.05, 2.25), (x0 + col_w + 0.31, 2.25),
                                         arrowstyle="-|>", mutation_scale=16, color=AMBER, linewidth=2.6))

    # Clean bottom summary line
    ax.text(5.90, 0.25, "Đi từ gốc vấn đề (bài báo TAMER)  →  nêu rõ khoảng trống  →  kiểm chứng khoa học  →  xây dựng ứng dụng thực tế.",
            ha="center", va="center", fontsize=12.1, fontweight="bold", color=NAVY)

    _save(fig, "chart_00_story_intro.png")


def main() -> None:
    print("Loading real CROHME 2019 images from CROHME.zip...")
    imgs19 = _load_crohme_2019_images()
    print(f"Loaded {len(imgs19)} CROHME 2019 images.")
    build_story_intro_diagram()
    build_img_to_latex_walkthrough()
    build_densenet_tensor_diagram()
    build_decoder_arm_diagram()
    build_crohme_splits_and_samples(imgs19)
    build_crohme_evolution_vs_real(imgs19)
    build_exprate_all_years()
    build_med_and_thresholds()
    build_exprate_vs_med_meaning()
    build_ablation_waterfall()
    build_real_m3_wins(imgs19)
    build_m3_error_profile()
    build_real_m3_errors(imgs19)
    build_demo_pipeline_real()
    print("All 14 scientific charts & real-data galleries generated successfully!")


if __name__ == "__main__":
    main()
