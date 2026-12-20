"""Overlay crisp Vietnamese & LaTeX annotations onto generated scientific artwork."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ASSETS_DIR = Path("/Users/macbookprom1max/Projects/CNN-GNN-HMER/HanhTrangBaoVe/Slide_Trinh_Chieu/assets")

NAVY = "#0B1F3A"
BLUE = "#1D6FA5"
TEAL = "#0D9488"
AMBER = "#D97706"
RED = "#DC2626"
GREEN = "#15803D"
SLATE = "#1E293B"
MUTED = "#64748B"

plt.rcParams["font.family"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def _badge(ax, x: float, y: float, text: str, fc: str, ec: str, tc: str = "#FFFFFF",
           fs: float = 9.0, ha: str = "center", va: str = "center", pad: float = 0.012,
           bold: bool = True) -> None:
    ax.text(
        x, y, text, ha=ha, va=va, fontsize=fs,
        fontweight="bold" if bold else "normal", color=tc,
        transform=ax.transAxes,
        bbox=dict(boxstyle=f"round,pad={pad*22:.2f}", facecolor=fc, edgecolor=ec, linewidth=1.4),
        linespacing=1.35, zorder=10,
    )


def _save_fig(fig, name: str, dpi: int = 200) -> None:
    out = ASSETS_DIR / name
    fig.savefig(out, dpi=dpi, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  annotated {name} ({out.stat().st_size // 1024} KB)")


def annotate_02_hmer_2d_to_1d() -> None:
    im = Image.open(ASSETS_DIR / "img_02_hmer_2d_to_1d.jpg")
    fig = plt.figure(figsize=(9.6, 5.4), facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(im, aspect="auto")
    ax.axis("off")

    _badge(ax, 0.19, 0.14, "1. Ảnh biểu thức 2D\n(phân số, căn, mũ, tích phân)", "#EFF6FF", BLUE, NAVY, fs=9.5)
    _badge(ax, 0.50, 0.14, "2. Cấu trúc cây không gian\n(trên/dưới, lồng nhau)", "#F0FDFA", TEAL, NAVY, fs=9.5)
    _badge(ax, 0.81, 0.14, "3. Chuỗi token LaTeX 1D\n(tuyến tính, nhạy dấu ngoặc)", "#FFFBEB", AMBER, NAVY, fs=9.5)

    # Bottom exact LaTeX example strip
    _badge(ax, 0.19, 0.86, "Đầu vào: Ảnh xám 1 kênh", "#F1F5F9", "#94A3B8", SLATE, fs=9.0)
    _badge(ax, 0.50, 0.86, "Sai 1 nút / thiếu '{' → hỏng cả công thức", "#FEF2F2", RED, RED, fs=8.8)
    _badge(ax, 0.81, 0.86, r"VD: $\frac{x_i^2}{\sqrt{a_i} + b}$", "#F0FDF4", GREEN, NAVY, fs=12.8, pad=0.020)

    _save_fig(fig, "ann_02_hmer_2d_to_1d.png")


def annotate_03_grid_vs_symbol() -> None:
    """Crisp side-by-side scientific diagram using a real CROHME 2019 expression (zero AI scribble)."""
    import sys
    import numpy as np
    from matplotlib.patches import Rectangle, FancyArrowPatch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from generate_charts import _load_crohme_2019_images

    imgs19 = _load_crohme_2019_images()
    arr = 255 - imgs19["UN19wb_1117_em_1137"]

    fig = plt.figure(figsize=(11.6, 4.6), facecolor="#FFFFFF")

    # Left panel: A. Symbol Layout Graph (bounding boxes + relation arrows)
    ax1 = fig.add_axes([0.02, 0.14, 0.45, 0.62])
    ax1.imshow(arr, cmap="gray", vmin=0, vmax=255, alpha=0.88)
    ax1.set_xticks([]); ax1.set_yticks([])
    h, w = arr.shape
    for sp in ax1.spines.values():
        sp.set_edgecolor(RED); sp.set_linewidth(2.0)

    # Exact ink-measured bounding boxes (padded cleanly) over UN19wb_1117_em_1137 (W=407, H=165)
    # Formula: i/(k+i) = 1 - k/(k+i)
    px_boxes = [
        (64, 24, 88, 62),      # left numerator i
        (26, 90, 120, 158),    # left denominator k+i
        (158, 50, 200, 82),    # =
        (210, 34, 254, 96),    # 1
        (270, 62, 312, 86),    # minus
        (334, 6, 380, 65),     # right numerator k
        (326, 86, 401, 154),   # right denominator k+i
    ]
    centers = []
    for x1, y1, x2, y2 in px_boxes:
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1, facecolor="none", edgecolor=RED, linewidth=1.8, linestyle="--")
        ax1.add_patch(rect)
        centers.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
    for i, j in [(0, 1), (0, 2), (2, 3), (3, 4), (4, 5), (5, 6)]:
        arr_p = FancyArrowPatch(centers[i], centers[j], arrowstyle="-|>", mutation_scale=11, color=RED, linewidth=1.5, alpha=0.9)
        ax1.add_patch(arr_p)

    # Right panel: B. Feature-Grid Graph (8-neighbor CNN grid overlay)
    ax2 = fig.add_axes([0.53, 0.14, 0.45, 0.62])
    ax2.imshow(arr, cmap="gray", vmin=0, vmax=255, alpha=0.82)
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor(BLUE); sp.set_linewidth(2.0)

    # Draw uniform feature grid (12 cols x 5 rows)
    n_cols, n_rows = 12, 5
    for c in range(1, n_cols):
        ax2.axvline(c * w / n_cols, color=BLUE, linewidth=0.75, alpha=0.55)
    for r in range(1, n_rows):
        ax2.axhline(r * h / n_rows, color=BLUE, linewidth=0.75, alpha=0.55)

    # Highlight one center node, its 8 neighbors, and an explicit self-loop ring
    cr, cc = 2, 5
    cx_p = (cc + 0.5) * w / n_cols
    cy_p = (cr + 0.5) * h / n_rows
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            nx_p = (cc + dc + 0.5) * w / n_cols
            ny_p = (cr + dr + 0.5) * h / n_rows
            if dr == 0 and dc == 0:
                ax2.add_patch(Rectangle((cc * w / n_cols, cr * h / n_rows), w / n_cols, h / n_rows, facecolor=AMBER, alpha=0.36, edgecolor=AMBER, linewidth=1.8))
                ax2.plot(cx_p, cy_p, "o", color=AMBER, markersize=8.5, markeredgecolor=NAVY, markeredgewidth=1.2, zorder=8)
                # Explicit self-loop arrow arc
                loop = FancyArrowPatch((cx_p - 6, cy_p - 9), (cx_p + 6, cy_p - 9),
                                       connectionstyle="arc3,rad=-2.4", arrowstyle="-|>", mutation_scale=10,
                                       color=AMBER, linewidth=2.0, zorder=9)
                ax2.add_patch(loop)
            else:
                ax2.plot([cx_p, nx_p], [cy_p, ny_p], color=GREEN, linewidth=2.0, alpha=0.9, zorder=6)
                ax2.plot(nx_p, ny_p, "o", color=GREEN, markersize=6.0, markeredgecolor="#FFFFFF", markeredgewidth=0.9, zorder=7)

    # Headings & Bottom Badges (plain Vietnamese per CapNhat.txt)
    fig.text(0.245, 0.90, "A. Đồ thị theo từng ký tự (Symbol Graph)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=RED,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor=RED, linewidth=1.5))
    fig.text(0.245, 0.81, "Phải cắt và khoanh khung từng chữ cái riêng lẻ\n✗ Cắt sai một chữ là sai dây chuyền", ha="center", va="center", fontsize=9.6, color=SLATE, fontweight="bold")

    fig.text(0.755, 0.90, "B. Đồ thị lưới trên ảnh đặc trưng (Đề xuất)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor=BLUE, linewidth=1.5))
    fig.text(0.755, 0.81, "Chia trực tiếp ảnh đặc trưng thành lưới ô nối 8 hướng\n✓ KHÔNG cần khoanh khung từng ký tự", ha="center", va="center", fontsize=9.6, color=GREEN, fontweight="bold")

    fig.text(0.245, 0.06, "Đồ thị trên từng ký hiệu (minh họa trên ảnh CROHME thật)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=RED,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF1F2", edgecolor=RED, linewidth=1.3))
    fig.text(0.755, 0.06, "Mỗi ô đặc trưng là 1 nút  |  Nối 8 hướng lân cận & chính nó", ha="center", va="center", fontsize=9.2, fontweight="bold", color=GREEN,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor=GREEN, linewidth=1.3))

    _save_fig(fig, "ann_03_grid_vs_symbol.png")


def annotate_04_pipeline_hero() -> None:
    im = Image.open(ASSETS_DIR / "img_04_pipeline_hero.jpg")
    # Crop wide margins slightly to emphasize the 5 modules
    w, h = im.size
    cropped = im.crop((0, int(h * 0.14), w, int(h * 0.84)))
    fig = plt.figure(figsize=(11.8, 4.4), facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(cropped, aspect="auto")
    ax.axis("off")

    stages = [
        (0.11, "① Ảnh xám đầu vào", "Ảnh viết tay 1 kênh\n+ mặt nạ nền trống", "#F1F5F9", "#64748B", NAVY),
        (0.30, "② Đọc ảnh DenseNet", "Lưới đặc trưng 256 kênh\n(giữ nét mảnh & vùng rộng)", "#EFF6FF", BLUE, NAVY),
        (0.495, "③ Đồ thị lưới + GAT", "Nối 8 hướng lân cận\n& chính ô đang xét", "#FFFBEB", AMBER, NAVY),
        (0.695, "④ Gắn tọa độ 2D", "Mã hóa vị trí trên/dưới\nCộng SAU bước GAT", "#F0FDF4", GREEN, GREEN),
        (0.895, "⑤ Giải mã LaTeX", "Transformer Decoder\n→ Chuỗi công thức", "#0B1F3A", NAVY, "#FDE68A"),
    ]
    for x, title, sub, fc, ec, tc in stages:
        _badge(ax, x, 0.88, title, fc, ec, tc, fs=9.6)
        _badge(ax, x, 0.11, sub, "#FFFFFF", ec, SLATE, fs=8.3, bold=True)

    _save_fig(fig, "ann_04_pipeline_hero.png")


def annotate_05_grid_8neighbor() -> None:
    p = ASSETS_DIR / "img_05_grid_8neighbor_gat.jpg"
    if not p.exists():
        print("  SKIP ann_05 (img_05 not ready yet)")
        return
    im = Image.open(p)
    fig = plt.figure(figsize=(7.6, 5.4), facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(im, aspect="auto")
    ax.axis("off")

    _badge(ax, 0.50, 0.93, "Lưới đặc trưng H × W → Đồ thị N = HW nút (Nối 8 hướng & chính nó)", "#EFF6FF", BLUE, NAVY, fs=9.0, pad=0.018)
    _badge(ax, 0.19, 0.12, "Nút tâm (r, c)\nô đang xét", "#FFFBEB", AMBER, NAVY, fs=8.4, pad=0.016)
    _badge(ax, 0.52, 0.08, "8 ô lân cận + chính nó\n(giữ thông tin tự thân)", "#F0FDF4", GREEN, GREEN, fs=8.3, pad=0.016)
    _badge(ax, 0.83, 0.14, "Ô vùng đệm (nền trống)\nNgắt kết nối để tránh nhiễu", "#FEF2F2", RED, RED, fs=8.3, pad=0.016)

    _save_fig(fig, "ann_05_grid_8neighbor.png")


def annotate_06_pe_before_after() -> None:
    im = Image.open(ASSETS_DIR / "img_06_pe_before_vs_after.jpg")
    w, h = im.size
    cropped = im.crop((0, int(h * 0.12), w, int(h * 0.88)))
    fig = plt.figure(figsize=(11.6, 4.9), facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(cropped, aspect="auto")
    ax.axis("off")

    _badge(ax, 0.255, 0.90, "M2: Tọa độ 2D đặt TRƯỚC GAT  |  ExpRate 47,84%  |  MED 2,21", "#FEF2F2", RED, RED, fs=10.0)
    _badge(ax, 0.745, 0.90, "M3 (Chính): Tọa độ 2D đặt SAU GAT  |  ExpRate 49,17%  |  MED 2,14", "#F0FDF4", GREEN, GREEN, fs=10.0)

    _badge(ax, 0.255, 0.11, "Giả thuyết: Trộn lẫn tọa độ khi truyền tin qua đồ thị\n−2,26 điểm % so với M1 Baseline (50,10%)", "#FFF1F2", RED, SLATE, fs=8.8, pad=0.018)
    _badge(ax, 0.745, 0.11, "Tách bạch đặc trưng hình ảnh & tọa độ 2D sắc nét\n+1,33 điểm % ExpRate & −0,07 MED so với M2", "#F0FDF4", GREEN, SLATE, fs=8.8, pad=0.018)

    _save_fig(fig, "ann_06_pe_before_after.png")


def annotate_07_bias_oversmooth() -> None:
    p = ASSETS_DIR / "img_07_relative_bias_oversmooth.jpg"
    if not p.exists():
        print("  SKIP ann_07 (img_07 not ready yet)")
        return
    im = Image.open(p)
    fig = plt.figure(figsize=(11.2, 5.0), facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(im, aspect="auto")
    ax.axis("off")

    _badge(ax, 0.255, 0.91, "A. Trọng số định hướng 9 chiều (M4 / M5)", "#EFF6FF", BLUE, NAVY, fs=10.0)
    _badge(ax, 0.745, 0.91, "B. So sánh M4 (1 lớp) vs M5 (2 lớp)", "#FFFBEB", AMBER, NAVY, fs=10.0)

    _badge(ax, 0.255, 0.09, "9 hướng lân cận (trên, dưới, trái, phải, chéo, tâm)\nGiúp GAT phân biệt rõ vị trí tương đối giữa các ô", "#F8FAFC", BLUE, SLATE, fs=8.7, pad=0.016)
    _badge(ax, 0.745, 0.09, "M4 (1 lớp / 4 heads): MED 2,06 thấp nhất (đổi tổ hợp cấu hình)\nM5 (2 lớp / 8 heads): 43,35% (−5,63 đpt) — khó hội tụ / suy giảm độ sâu", "#FEF2F2", RED, SLATE, fs=8.4)

    _save_fig(fig, "ann_07_bias_oversmooth.png")


def annotate_08_sparse_future() -> None:
    im = Image.open(ASSETS_DIR / "img_08_sparse_future_graph.jpg")
    fig = plt.figure(figsize=(9.6, 4.9), facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(im, aspect="auto")
    ax.axis("off")

    _badge(ax, 0.25, 0.90, "Hiện tại: Kết nối dày (ma trận N×N)", "#FEF2F2", RED, RED, fs=10.0)
    _badge(ax, 0.75, 0.90, "Hướng phát triển: Đồ thị thưa + Kết nối xa", "#F0FDFA", TEAL, TEAL, fs=10.0)

    _badge(ax, 0.25, 0.10, "Tốn bộ nhớ khi công thức quá dài\n(tăng nhanh theo bình phương số ô)", "#FFF1F2", RED, SLATE, fs=8.7)
    _badge(ax, 0.75, 0.10, "Đồ thị thưa (nhẹ bộ nhớ hơn)\nNối được các cặp ngoặc / phân số ở xa nhau", "#F0FDF4", GREEN, SLATE, fs=8.7)

    _save_fig(fig, "ann_08_sparse_future.png")


def main() -> None:
    annotate_02_hmer_2d_to_1d()
    annotate_03_grid_vs_symbol()
    annotate_04_pipeline_hero()
    annotate_05_grid_8neighbor()
    annotate_06_pe_before_after()
    annotate_07_bias_oversmooth()
    annotate_08_sparse_future()


if __name__ == "__main__":
    main()
