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
    im = Image.open(ASSETS_DIR / "img_03_grid_vs_symbol_graph.jpg")
    fig = plt.figure(figsize=(11.2, 5.3), facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(im, aspect="auto")
    ax.axis("off")

    _badge(ax, 0.25, 0.90, "A. Symbol Layout Graph (Peng 2021, GRN, GETD)", "#FEF2F2", RED, RED, fs=10.2)
    ax.text(0.25, 0.80, "Cần bộ phát hiện Bounding Box & nhãn quan hệ ký hiệu\n✗ Dễ tích tụ lỗi detector / phân đoạn",
            transform=ax.transAxes, ha="center", va="center", fontsize=8.8, color=SLATE, fontweight="bold")

    _badge(ax, 0.75, 0.90, "B. Feature-Grid Graph (Hướng đề xuất của đề án)", "#EFF6FF", BLUE, NAVY, fs=10.2)
    ax.text(0.75, 0.80, "Tạo lưới 8 hướng trực tiếp từ Feature Map DenseNet\n✓ KHÔNG cần Bounding Box hay nhãn phân đoạn",
            transform=ax.transAxes, ha="center", va="center", fontsize=8.8, color=GREEN, fontweight="bold")

    _badge(ax, 0.25, 0.08, "Đồ thị thưa trên từng ký hiệu đã cắt", "#FFF1F2", RED, RED, fs=8.6)
    _badge(ax, 0.75, 0.08, "Nút = ô trường tiếp nhận CNN | Kề 8 hướng + Self-loop", "#F0FDF4", GREEN, GREEN, fs=8.6)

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
        (0.11, "① Ảnh xám I", "B × 1 × H₀ × W₀\n+ padding mask", "#F1F5F9", "#64748B", NAVY),
        (0.30, "② DenseNet", "k=24 | 3×16 layers\nConv 1×1 → d=256", "#EFF6FF", BLUE, NAVY),
        (0.495, "③ Grid Graph + GAT", "N = H×W nút\n8 hướng + self-loop", "#FFFBEB", AMBER, NAVY),
        (0.695, "④ 2D Pos. Encoding", "ImgPosEnc (sin/cos)\nCộng SAU GAT", "#F0FDF4", GREEN, GREEN),
        (0.895, "⑤ Decoder + ARM", "3L/8H | beam = 10\n→ Chuỗi LaTeX", "#0B1F3A", NAVY, "#FDE68A"),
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

    _badge(ax, 0.50, 0.93, "Lưới đặc trưng H × W → Đồ thị N = HW nút (Kề 8 hướng + Self-loop)", "#EFF6FF", BLUE, NAVY, fs=9.0, pad=0.018)
    _badge(ax, 0.19, 0.12, "Nút tâm (r, c)\nchỉ số i = r·W + c", "#FFFBEB", AMBER, NAVY, fs=8.2, pad=0.016)
    _badge(ax, 0.52, 0.08, "8 lân cận + Self-loop\n(tránh NaN Softmax)", "#F0FDF4", GREEN, GREEN, fs=8.2, pad=0.016)
    _badge(ax, 0.83, 0.14, "Ô Padding (mask = 1)\nCắt mọi cạnh nối tới!", "#FEF2F2", RED, RED, fs=8.2, pad=0.016)

    _save_fig(fig, "ann_05_grid_8neighbor.png")


def annotate_06_pe_before_after() -> None:
    im = Image.open(ASSETS_DIR / "img_06_pe_before_vs_after.jpg")
    w, h = im.size
    cropped = im.crop((0, int(h * 0.12), w, int(h * 0.88)))
    fig = plt.figure(figsize=(11.6, 4.9), facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(cropped, aspect="auto")
    ax.axis("off")

    _badge(ax, 0.255, 0.90, "M2: PE đặt TRƯỚC GAT  |  ExpRate 47,84%  |  MED 2,21", "#FEF2F2", RED, RED, fs=10.2)
    _badge(ax, 0.745, 0.90, "M3 (Chính): PE đặt SAU GAT  |  ExpRate 49,17%  |  MED 2,14", "#F0FDF4", GREEN, GREEN, fs=10.2)

    _badge(ax, 0.255, 0.11, "Giả thuyết: Trộn tọa độ khi truyền tin (PE blurring)\n−2,26 điểm % so với M1 Baseline (50,10%)", "#FFF1F2", RED, SLATE, fs=8.8, pad=0.018)
    _badge(ax, 0.745, 0.11, "Tách bạch nội dung thị giác & tọa độ 2D sắc nét\n+1,33 điểm % ExpRate & −0,07 MED so với M2", "#F0FDF4", GREEN, SLATE, fs=8.8, pad=0.018)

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

    _badge(ax, 0.255, 0.91, "A. Relative Position Bias 9 hướng (M4 / M5)", "#EFF6FF", BLUE, NAVY, fs=10.0)
    _badge(ax, 0.745, 0.91, "B. Tương phản M4 (1L/4H) vs M5 (2L/8H)", "#FFFBEB", AMBER, NAVY, fs=10.0)

    _badge(ax, 0.255, 0.09, r"$\rho = 3(\Delta r+1)+(\Delta c+1) \in \{0..8\}$  |  $B \in \mathbb{R}^{K\times 9}$" + "\nCộng vào raw score TRƯỚC LeakyReLU(0,2)", "#F8FAFC", BLUE, SLATE, fs=8.8, pad=0.016)
    _badge(ax, 0.745, 0.09, "M4 (1L/4H): MED 2,06 tốt nhất (đổi 4 biến)\nM5 (2L/8H): 43,35% (−5,63 đpt) — giả thuyết over-smoothing", "#FEF2F2", RED, SLATE, fs=8.6)

    _save_fig(fig, "ann_07_bias_oversmooth.png")


def annotate_08_sparse_future() -> None:
    im = Image.open(ASSETS_DIR / "img_08_sparse_future_graph.jpg")
    fig = plt.figure(figsize=(9.6, 4.9), facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(im, aspect="auto")
    ax.axis("off")

    _badge(ax, 0.25, 0.90, "Hiện tại: Dense Attention N×N", "#FEF2F2", RED, RED, fs=10.0)
    _badge(ax, 0.75, 0.90, "Hướng phát triển: Sparse + Tầm xa", "#F0FDFA", TEAL, TEAL, fs=10.0)

    _badge(ax, 0.25, 0.10, "Bộ nhớ O(BN² + BKN²)\nTăng nhanh với ảnh công thức dài", "#FFF1F2", RED, SLATE, fs=8.7)
    _badge(ax, 0.75, 0.10, "Sparse edge_index: O(BKN)\nTop-K & cạnh nối cặp ngoặc / phân số xa", "#F0FDF4", GREEN, SLATE, fs=8.7)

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
