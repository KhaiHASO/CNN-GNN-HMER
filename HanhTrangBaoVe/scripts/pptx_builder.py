"""Keynote-grade 25-slide (+1 hidden Q&A appendix) PPTX builder following PPTAgent schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ASSETS_DIR = Path(__file__).resolve().parents[1] / "Slide_Trinh_Chieu" / "assets"

FONT_NAME = "Arial"
MONO_FONT = "Courier New"

NAVY = RGBColor(11, 31, 58)        # #0B1F3A
NAVY_MID = RGBColor(21, 50, 91)    # #15325B
BLUE = RGBColor(29, 111, 165)      # #1D6FA5
CYAN = RGBColor(56, 189, 248)      # #38BDF8
TEAL = RGBColor(13, 148, 136)      # #0D9488
AMBER = RGBColor(217, 119, 6)      # #D97706
GOLD_TEXT = RGBColor(253, 230, 138)
RED = RGBColor(185, 28, 28)        # #B91C1C
GREEN = RGBColor(21, 128, 61)      # #15803D
SLATE = RGBColor(30, 41, 59)       # #1E293B
MUTED = RGBColor(100, 116, 139)    # #64748B
WHITE = RGBColor(255, 255, 255)
BG = RGBColor(248, 250, 252)       # #F8FAFC
SOFT_BLUE = RGBColor(239, 246, 255)
SOFT_GREEN = RGBColor(240, 253, 244)
SOFT_AMBER = RGBColor(255, 251, 235)
SOFT_RED = RGBColor(254, 242, 242)
BORDER = RGBColor(203, 213, 225)


def _rect(slide, x, y, w, h, fill, border=None, rounded=False, adj=0.06):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(stype, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        sh.adjustments[0] = adj
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if border is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = border
        sh.line.width = Pt(1.0)
    return sh


def _text(slide, x, y, w, h, txt, size=13, bold=False, color=SLATE,
          align=PP_ALIGN.LEFT, font=FONT_NAME, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.18
    r = p.add_run()
    r.text = txt
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def _bullets(slide, x, y, w, h, items: Sequence[Tuple[str, str]], size=11.8, space_after=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.2
        if lead:
            r1 = p.add_run()
            r1.text = "• " + lead + " "
            r1.font.name = FONT_NAME
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_NAME
            r2.font.size = Pt(size)
            r2.font.color.rgb = SLATE
        else:
            r = p.add_run()
            r.text = "• " + body
            r.font.name = FONT_NAME
            r.font.size = Pt(size)
            r.font.color.rgb = SLATE
    return tb


def _add_pic_fit(slide, path: Path, x: float, y: float, w: float, h: float, pad_border=False):
    """Place image centered inside bounding box (x,y,w,h) preserving exact aspect ratio."""
    with Image.open(path) as im:
        iw, ih = im.size
    ratio_img = iw / ih
    ratio_box = w / h
    if ratio_img > ratio_box:
        nw = w
        nh = w / ratio_img
    else:
        nh = h
        nw = h * ratio_img
    px = x + (w - nw) / 2.0
    py = y + (h - nh) / 2.0
    if pad_border:
        _rect(slide, px - 0.04, py - 0.04, nw + 0.08, nh + 0.08, WHITE, BORDER, rounded=True, adj=0.02)
    return slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(nw), height=Inches(nh))


def _style_table(table, widths: Sequence[float], fs=10.5, highlight_row: int | None = None):
    for i, w in enumerate(widths):
        table.columns[i].width = Inches(w)
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight_row is not None and r_idx == highlight_row:
                cell.fill.fore_color.rgb = SOFT_BLUE
            else:
                cell.fill.fore_color.rgb = WHITE if r_idx % 2 == 1 else BG
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.name = FONT_NAME
                    run.font.size = Pt(fs)
                    run.font.bold = (r_idx == 0 or c_idx == 0 or (highlight_row is not None and r_idx == highlight_row))
                    run.font.color.rgb = WHITE if r_idx == 0 else SLATE


def _content_slide(prs, section_tag: str, title: str, subtitle: str, num: int, notes: str, total=25):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _rect(s, 0, 0, 13.333, 7.5, BG)
    _rect(s, 0, 0, 13.333, 0.08, NAVY)
    _rect(s, 0.50, 0.22, 1.55, 0.28, SOFT_BLUE, BLUE, rounded=True, adj=0.3)
    _text(s, 0.50, 0.23, 1.55, 0.26, section_tag, size=8.5, bold=True, color=BLUE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    _text(s, 2.18, 0.16, 10.6, 0.42, title, size=19.5, bold=True, color=NAVY)
    _text(s, 0.50, 0.58, 12.2, 0.30, subtitle, size=11, color=MUTED)
    _rect(s, 0.50, 0.92, 12.33, 0.018, BORDER)
    # Footer
    _rect(s, 0.50, 7.06, 12.33, 0.012, BORDER)
    _text(s, 0.50, 7.12, 10.2, 0.28,
          "Phan Hoàng Khải (2531308)  |  Đề án Thạc sĩ KHMT — HCMUTE 2026  |  CNN–GNN cho HMER",
          size=9, color=MUTED)
    label = f"{num} / {total}" if num <= total else "Phụ lục Q&A"
    _text(s, 11.4, 7.12, 1.43, 0.28, label, size=9, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def _section_divider(prs, part_no: str, title: str, subtitle: str, bullets: str, num: int, notes: str):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _rect(s, 0, 0, 13.333, 7.5, NAVY)
    _rect(s, 0, 0, 0.26, 7.5, AMBER)
    # Subtle geometric accent card on right
    _rect(s, 8.9, 1.35, 3.8, 4.8, NAVY_MID, CYAN, rounded=True, adj=0.05)
    _text(s, 9.15, 2.0, 3.3, 1.7, part_no, size=92, bold=True, color=RGBColor(37, 99, 155), align=PP_ALIGN.CENTER)
    _text(s, 9.2, 3.85, 3.2, 1.8, bullets, size=12.5, color=RGBColor(226, 232, 240), align=PP_ALIGN.CENTER)
    _text(s, 0.9, 2.05, 7.5, 0.42, f"PHẦN {part_no}  |  BẢO VỆ ĐỀ ÁN THẠC SĨ", size=13, bold=True, color=GOLD_TEXT)
    _text(s, 0.9, 2.55, 7.5, 1.65, title, size=34, bold=True, color=WHITE)
    _text(s, 0.9, 4.35, 7.4, 1.0, subtitle, size=15.5, color=RGBColor(203, 213, 225))
    _text(s, 11.4, 7.05, 1.4, 0.28, f"{num} / 25", size=9.5, bold=True, color=RGBColor(148, 163, 184), align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def build_pptx(output_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    def _pic(name: str) -> Path:
        return ASSETS_DIR / name

    # =========================================================================
    # SLIDE 1: Hero Cover (Bespoke cover artwork + Official HCMUTE Logo)
    # =========================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    s1.shapes.add_picture(str(_pic("img_01_cover_bg.jpg")), Inches(0), Inches(0), width=Inches(13.333), height=Inches(7.5))
    _rect(s1, 0, 0, 0.22, 7.5, AMBER)
    # White circular badge for official HCMUTE logo
    _rect(s1, 0.72, 0.55, 0.95, 0.95, WHITE, CYAN, rounded=True, adj=0.5)
    _add_pic_fit(s1, _pic("logo_hcmute.png"), 0.80, 0.63, 0.79, 0.79)
    _text(s1, 1.85, 0.64, 9.8, 0.36, "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH (HCMUTE)", size=13.5, bold=True, color=RGBColor(186, 230, 253))
    _text(s1, 1.85, 1.00, 9.8, 0.32, "VIỆN SAU ĐẠI HỌC  •  NGÀNH KHOA HỌC MÁY TÍNH (8480101)", size=11.5, bold=True, color=GOLD_TEXT)
    _text(s1, 0.72, 2.00, 7.9, 1.75, "NGHIÊN CỨU MÔ HÌNH LAI\nCNN–GNN TRONG NHẬN DẠNG\nBIỂU THỨC TOÁN HỌC VIẾT TAY", size=29, bold=True, color=WHITE)
    _text(s1, 0.72, 3.85, 7.6, 0.55, "Research on a Hybrid CNN-GNN Model for Handwritten Mathematical Expression Recognition", size=13.5, color=RGBColor(203, 213, 225))
    _rect(s1, 0.72, 4.68, 7.55, 1.88, NAVY_MID, CYAN, rounded=True, adj=0.05)
    _text(s1, 0.98, 4.86, 3.65, 1.50,
          "Học viên:  Phan Hoàng Khải\nMã HV:  2531308 (KMT25A)\nQĐ giao đề tài:  1174/QĐ-ĐHCNKT",
          size=12.5, color=WHITE)
    _text(s1, 4.72, 4.86, 3.35, 1.50,
          "GVHD:  TS. Bùi Mạnh Quân\nĐợt bảo vệ:  Đợt 4 / 2026\nNgày:  08:00 Thứ Ba, 22/12/2026",
          size=12.5, color=WHITE)
    s1.notes_slide.notes_text_frame.text = (
        "[00:00–00:25 | 25s] Kính thưa Chủ tịch Hội đồng, Quý Thầy Cô. Em là Phan Hoàng Khải (2531308), "
        "lớp KMT25A. Xin trình bày đề án Thạc sĩ: Nghiên cứu mô hình lai CNN-GNN trong nhận dạng biểu thức toán học viết tay, "
        "GVHD TS. Bùi Mạnh Quân."
    )

    # =========================================================================
    # SLIDE 2: Visual Agenda (5-chapter roadmap, 12m00 budget)
    # =========================================================================
    s2 = _content_slide(
        prs, "CẤU TRÚC TRÌNH BÀY", "Lộ trình trình bày (12 phút — 25 slide trực quan)",
        "Tách mạch rõ ràng: Bối cảnh → Kiến trúc CNN–GAT → Giao thức → Thực nghiệm & Demo → Kết luận",
        2, "[00:25–00:45 | 20s] Điểm nhanh 5 phần trình bày trong 12 phút."
    )
    agenda = [
        ("01", "Bối cảnh &\nMục tiêu", "Slide 3–6\n(~1m 45s)", "Bài toán HMER 2D→1D,\nkhoảng trống Symbol Graph\nvs Feature-Grid GAT, RQ1–4", BLUE),
        ("02", "Phương pháp\nCNN–GAT", "Slide 7–13\n(~3m 30s)", "Pipeline 5 khối, DenseNet,\nGrid 8 hướng, PE trước/sau,\nRelative Bias & ARM Decoder", NAVY),
        ("03", "Dữ liệu &\nGiao thức", "Slide 14–16\n(~1m 20s)", "CROHME 12.168 mẫu thật,\n5 cấu hình M1–M5, 2×T4,\nProvenance & val=test 2014", TEAL),
        ("04", "Kết quả,\nLỗi & Demo", "Slide 17–23\n(~4m 00s)", "ExpRate 3 năm, MED, Waterfall,\nGallery thắng/lỗi thật 2019\n& Demo Expression Explorer", AMBER),
        ("05", "Kết luận &\nHướng tới", "Slide 24–25\n(~1m 15s)", "4 đóng góp, 4 hạn chế,\nlộ trình Sparse GAT O(N)\nvà phiên hỏi đáp Hội đồng", GREEN),
    ]
    ax = 0.50
    for no, tit, meta, desc, col in agenda:
        _rect(s2, ax, 1.55, 2.30, 4.25, WHITE, col, rounded=True, adj=0.04)
        _rect(s2, ax, 1.55, 2.30, 0.98, col, col)
        _text(s2, ax, 1.66, 2.30, 0.76, no, size=34, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _text(s2, ax + 0.14, 2.68, 2.02, 0.72, tit, size=15.0, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        _rect(s2, ax + 0.25, 3.55, 1.80, 0.58, BG, BORDER, rounded=True, adj=0.15)
        _text(s2, ax + 0.25, 3.60, 1.80, 0.48, meta, size=10.5, bold=True, color=col, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _text(s2, ax + 0.14, 4.30, 2.02, 1.30, desc, size=11.0, color=SLATE, align=PP_ALIGN.CENTER)
        ax += 2.51

    # =========================================================================
    # SLIDE 3: Section Divider 01
    # =========================================================================
    _section_divider(
        prs, "01", "Bối cảnh,\nKhoảng trống &\nMục tiêu nghiên cứu",
        "Vì sao HMER khó hơn OCR thường và tại sao khảo sát Feature-Grid GAT?",
        "• Thách thức 2D → 1D\n• Symbol Graph vs Grid\n• Mục tiêu & RQ1–RQ4\n• Phạm vi đề án",
        3, "[00:45–00:50 | 5s] Chuyển sang Phần 1: Bối cảnh và mục tiêu."
    )

    # =========================================================================
    # SLIDE 4: HMER 2D -> 1D (Annotated Nano Banana visual)
    # =========================================================================
    s4 = _content_slide(
        prs, "PHẦN 01 • BỐI CẢNH", "HMER phải hiểu cấu trúc không gian 2D, không chỉ nhận dạng ký tự",
        "Một token sai hoặc mất dấu ngoặc nhọn làm sụp đổ ngữ nghĩa cả công thức (ExpRate = 0%)",
        4, "[00:50–01:25 | 35s] Chỉ vào hình minh họa 3 bước: ảnh viết tay 2D -> cây không gian -> chuỗi LaTeX 1D."
    )
    _add_pic_fit(s4, _pic("ann_02_hmer_2d_to_1d.png"), 0.50, 1.05, 12.33, 4.95, pad_border=True)
    chips = [
        ("Biến thiên nét viết", "Kích thước, độ nghiêng, khoảng cách ký hiệu rất đa dạng.", BLUE),
        ("Quan hệ lồng ghép 2D", "Phân số, chỉ số trên/dưới, căn thức, tích phân tạo cây cấu trúc sâu.", TEAL),
        ("Đánh giá khắt khe", "ExpRate đòi hỏi khớp 100% chuỗi token LaTeX — cần đo thêm MED.", AMBER),
    ]
    cx = 0.50
    for ct, cd, cc in chips:
        _rect(s4, cx, 6.12, 3.96, 0.84, WHITE, cc, rounded=True, adj=0.1)
        _text(s4, cx + 0.14, 6.18, 3.68, 0.28, ct, size=11.5, bold=True, color=cc)
        _text(s4, cx + 0.14, 6.46, 3.68, 0.44, cd, size=10.2, color=SLATE)
        cx += 4.18

    # =========================================================================
    # SLIDE 5: Research Gap (Annotated visual + concise comparison strip)
    # =========================================================================
    s5 = _content_slide(
        prs, "PHẦN 01 • KHOẢNG TRỐNG", "Symbol Layout Graph vs Feature-Grid Graph (Hướng đề xuất)",
        "Dung hòa giữa CNN–Transformer học ngầm và Symbol Graph phụ thuộc nhãn bounding box",
        5, "[01:25–02:00 | 35s] So sánh 2 ảnh: bên trái Symbol Graph cần BBox/segmentation; bên phải Grid Graph tạo thẳng trên feature map."
    )
    _add_pic_fit(s5, _pic("ann_03_grid_vs_symbol.png"), 0.50, 1.04, 12.33, 4.88, pad_border=True)
    _rect(s5, 0.50, 6.02, 12.33, 0.92, SOFT_AMBER, AMBER, rounded=True, adj=0.08)
    _text(s5, 0.72, 6.13, 11.9, 0.70,
          "Định vị Novelty trung thực (Chương 2, mục 2.4): Đề án kế thừa khung TAMER (AAAI 2025) và khảo sát cách tích hợp Feature-Grid GAT + vị trí 2D PE — không tuyên bố thay thế Symbol Graph (Peng 2021, GRN, GETD) hay là công trình GNN đầu tiên cho HMER.",
          size=11.6, bold=True, color=SLATE, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # SLIDE 6: Objectives, RQ1-RQ4 & Scope
    # =========================================================================
    s6 = _content_slide(
        prs, "PHẦN 01 • MỤC TIÊU", "Bốn câu hỏi nghiên cứu (RQ1–RQ4) & Phạm vi đề án",
        "Ánh xạ chặt chẽ từng câu hỏi nghiên cứu tới đối chứng thực nghiệm M1–M5 và bằng chứng",
        6, "[02:00–02:35 | 35s] Nhấn mạnh RQ2 (M2 vs M3) là đối chứng sạch nhất; RQ3 và RQ4 là so sánh cấp cấu hình."
    )
    tbl = s6.shapes.add_table(5, 4, Inches(0.50), Inches(1.22), Inches(8.15), Inches(4.55)).table
    rows6 = [
        ["Câu hỏi", "Đối chứng", "Metric chính", "Ghi chú thiết kế"],
        ["RQ1: GAT có vượt baseline?", "M1 vs M3", "ExpRate, MED", "Giữ nguyên M1 làm mốc đối chứng công bằng"],
        ["RQ2: PE đặt trước hay sau GAT?", "M2 vs M3", "ExpRate macro", "Đối chứng SẠCH NHẤT (chỉ đổi vị trí 2D PE)"],
        ["RQ3: Coord-Aware M4 giúp giảm MED?", "M3 vs M4", "MED, ExpRate ≤ 2", "Đổi 4 biến đồng thời → không quy riêng bias"],
        ["RQ4: Tăng 2L/8H có tiếp tục cải thiện?", "M4 vs M5", "ExpRate, MED", "Đổi cả lớp & head → negative result ở M5"],
    ]
    for r, row in enumerate(rows6):
        for c, val in enumerate(row):
            tbl.cell(r, c).text = val
    _style_table(tbl, [2.75, 1.35, 1.55, 2.50], fs=10.8, highlight_row=2)

    _rect(s6, 8.95, 1.22, 3.88, 2.15, SOFT_BLUE, BLUE, rounded=True, adj=0.05)
    _text(s6, 9.18, 1.38, 3.42, 0.34, "✓  Trong phạm vi đề án", size=13, bold=True, color=BLUE)
    _bullets(s6, 9.18, 1.78, 3.42, 1.45, [
        ("", "HMER ngoại tuyến (ảnh raster 1 kênh → LaTeX)."),
        ("", "DenseNet + Grid Graph 8 hướng + GAT + Transformer."),
        ("", "Kiểm toán Provenance & phân tích lỗi JSON."),
    ], size=11.0, space_after=6)

    _rect(s6, 8.95, 3.55, 3.88, 2.22, SOFT_RED, RED, rounded=True, adj=0.05)
    _text(s6, 9.18, 3.71, 3.42, 0.34, "✕  Ngoài phạm vi đề án", size=13, bold=True, color=RED)
    _bullets(s6, 9.18, 4.10, 3.42, 1.55, [
        ("", "Không nhận dạng nét bút online theo thời gian."),
        ("", "Không phát hiện bounding box cấp ký hiệu / SLG."),
        ("", "Không kiểm tra ngữ nghĩa toán học bằng CAS."),
    ], size=11.0, space_after=6)

    _rect(s6, 0.50, 6.00, 12.33, 0.86, NAVY, NAVY, rounded=True, adj=0.08)
    _text(s6, 0.75, 6.14, 11.83, 0.58,
          "Mục tiêu cốt lõi:  Thiết lập pipeline Feature-Grid GAT minh bạch, kiểm chứng trung thực cả kết quả thuận lợi lẫn kết quả âm (M2, M5).",
          size=13, bold=True, color=GOLD_TEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # SLIDE 7: Section Divider 02
    # =========================================================================
    _section_divider(
        prs, "02", "Phương pháp đề xuất:\nCNN–Grid Graph/GAT\nTransformer Decoder",
        "Chi tiết dòng biến đổi tensor, DenseNet, GAT, thứ tự 2D PE và Decoder ARM",
        "• Pipeline 5 khối\n• DenseNet đúng code\n• Grid Graph 8 hướng\n• PE trước vs sau GAT\n• Relative Bias & ARM",
        7, "[02:35–02:40 | 5s] Chuyển sang Phần 2: Kiến trúc phương pháp."
    )

    # =========================================================================
    # SLIDE 8: Full Pipeline Hero (Annotated Nano Banana 5-module visual)
    # =========================================================================
    s8 = _content_slide(
        prs, "PHẦN 02 • KIẾN TRÚC", "Pipeline end-to-end: DenseNet → Grid Graph/GAT → 2D PE → Decoder",
        "Học trực tiếp từ cặp (ảnh, chuỗi LaTeX); điểm nhấn kiến trúc nằm ở bước ④ cộng 2D PE sau GAT",
        8, "[02:40–03:20 | 40s] Đi lần lượt 5 khối ①→⑤ từ trái sang phải; nhấn mạnh bước ④ đứng sau bước ③."
    )
    _add_pic_fit(s8, _pic("ann_04_pipeline_hero.png"), 0.50, 1.06, 12.33, 4.45, pad_border=True)
    # Compact tensor flow ribbon
    flow = [
        ("I: B×1×H₀×W₀", "Ảnh xám + mask"),
        ("F: B×256×H×W", "H≈⌈H₀/16⌉, W≈⌈W₀/16⌉"),
        ("X: B×HW×256", "Flatten thành N nút"),
        ("Z: B×H×W×256", "GAT+LN rồi + 2D PE"),
        ("y: 2B×T×113", "Logits L2R & R2L"),
    ]
    fx = 0.50
    for idx, (ft, fs) in enumerate(flow):
        _rect(s8, fx, 5.72, 2.26, 1.12, WHITE, BLUE if idx != 3 else GREEN, rounded=True, adj=0.1)
        _text(s8, fx + 0.08, 5.86, 2.10, 0.36, ft, size=10.5, bold=True, color=NAVY, font=MONO_FONT, align=PP_ALIGN.CENTER)
        _text(s8, fx + 0.08, 6.26, 2.10, 0.44, fs, size=10.0, color=MUTED, align=PP_ALIGN.CENTER)
        if idx < 4:
            _text(s8, fx + 2.27, 6.08, 0.24, 0.36, "→", size=14, bold=True, color=AMBER, align=PP_ALIGN.CENTER)
        fx += 2.51

    # =========================================================================
    # SLIDE 9: DenseNet Encoder (300-DPI Matplotlib diagram)
    # =========================================================================
    s9 = _content_slide(
        prs, "PHẦN 02 • ENCODER CNN", "Bộ mã hóa DenseNet & Hiệu đính công thức khớp 100% mã nguồn",
        "Khai thác nối kênh dày đặc (k=24, 3 blocks × 16 layers) với giảm mẫu mặt nạ đồng bộ",
        9, "[03:20–03:50 | 30s] Nhấn mạnh chi tiết kiểm toán: encoder.py chạy Conv→BN→ReLU→Dropout(0.2), đã sửa đúng ở Chương 3."
    )
    _add_pic_fit(s9, _pic("chart_densenet_tensor.png"), 0.50, 1.06, 12.33, 4.95, pad_border=True)
    _rect(s9, 0.50, 6.12, 12.33, 0.80, SOFT_BLUE, BLUE, rounded=True, adj=0.1)
    _text(s9, 0.72, 6.22, 11.9, 0.58,
          "Vai trò:  Chiếu đặc trưng 1×1 về d = 256 kênh trước khi trải thành đồ thị. Mặt nạ out_mask đảm bảo các ô padding không bao giờ tham gia message passing hay cross-attention.",
          size=11.8, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # SLIDE 10: 8-Neighbor Grid Graph & GAT (Annotated artwork + Code box)
    # =========================================================================
    s10 = _content_slide(
        prs, "PHẦN 02 • GRID GRAPH & GAT", "Cơ chế Grid Graph 8 hướng & Vector Attention dùng chung trong GAT",
        "Mỗi ô feature map là một đỉnh; cạnh nối 8 hướng + self-loop; ngắt hoàn toàn cạnh tới vùng padding",
        10, "[03:50–04:30 | 40s] Trỏ sang ảnh minh họa 8 hướng + self-loop + padding xám, và nêu 3 công thức cốt lõi bên phải."
    )
    _add_pic_fit(s10, _pic("ann_05_grid_8neighbor.png"), 0.50, 1.08, 7.15, 5.75, pad_border=True)
    _rect(s10, 7.90, 1.08, 4.93, 5.75, WHITE, BORDER, rounded=True, adj=0.03)
    _text(s10, 8.15, 1.24, 4.43, 0.36, "Cài đặt thực tế (encoder.py & gat.py)", size=13.5, bold=True, color=NAVY)
    _bullets(s10, 8.15, 1.72, 4.43, 2.75, [
        ("Ánh xạ chỉ số:", "i = r·W + c, tổng N = H·W đỉnh."),
        ("Residual + LayerNorm:", "X_G = LN(X + GAT(X, A))."),
        ("Shared vector self.a:", "Shape (2·d_k, 1) dùng chung giữa các head; tính bằng e₁ + e₂ (tránh nối tensor 2·d_k)."),
        ("ELU + Dropout:", "Đặt giữa các lớp GAT khi num_layers > 1 (M3, M5)."),
    ], size=11.5, space_after=9)
    _rect(s10, 8.15, 4.60, 4.43, 1.98, RGBColor(15, 23, 42), CYAN, rounded=True, adj=0.05)
    _text(s10, 8.32, 4.76, 4.10, 1.65,
          "# gat.py:28, 117-125\nself.a = Parameter(2*head_dim, 1)\na1, a2 = a[:d_k], a[d_k:]\ne = (Wh @ a1) + (Wh @ a2).T\n# encoder.py:242-247\nadj.masked_fill_(pad_mask, 0)\nadj[:, idx, idx] = 1  # self-loop",
          size=9.5, color=RGBColor(186, 230, 253), font=MONO_FONT)

    # =========================================================================
    # SLIDE 11: PE Order Before vs After (Annotated artwork)
    # =========================================================================
    s11 = _content_slide(
        prs, "PHẦN 02 • PHÁT HIỆN CỐT LÕI", "Thứ tự 2D Positional Encoding: PE trước GAT (M2) vs sau GAT (M3)",
        "Cặp đối chứng sạch nhất (cùng 2L/8H, cùng GAT chuẩn) làm rõ lý do M3 phục hồi +1,33 điểm phần trăm",
        11, "[04:30–05:10 | 40s] So sánh 2 khung trực quan: trái (M2) tọa độ bị lăng kính GAT làm nhòe; phải (M3) truyền tin xong mới đặt lưới 2D sắc nét."
    )
    _add_pic_fit(s11, _pic("ann_06_pe_before_after.png"), 0.50, 1.05, 12.33, 5.10, pad_border=True)
    _rect(s11, 0.50, 6.22, 12.33, 0.72, SOFT_GREEN, GREEN, rounded=True, adj=0.1)
    _text(s11, 0.72, 6.28, 11.9, 0.58,
          "Bài học kiến trúc:  Để GAT tổng hợp đặc trưng thị giác thuần túy trước, rồi mới cộng ImgPosEnc (sin/cos chuẩn hóa) ngay trước Decoder giúp giữ sắc nét tọa độ 2D.",
          size=12.0, bold=True, color=GREEN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # SLIDE 12: Relative Bias & Over-smoothing Hypothesis (Annotated artwork)
    # =========================================================================
    s12 = _content_slide(
        prs, "PHẦN 02 • COORDINATE-AWARE GAT", "Relative Position Bias 9 hướng (M4/M5) & Giả thuyết Over-smoothing",
        "Bổ sung inductive bias hình học cục bộ 1 bước trên lưới 8 hướng trước LeakyReLU(0,2)",
        12, "[05:10–05:45 | 35s] Giải thích la bàn 9 hướng (Δr, Δc) ∈ {-1,0,+1}² cộng trước LeakyReLU và giả thuyết làm trơn ở M5."
    )
    _add_pic_fit(s12, _pic("ann_07_bias_oversmooth.png"), 0.50, 1.05, 12.33, 5.10, pad_border=True)
    _rect(s12, 0.50, 6.22, 12.33, 0.72, SOFT_AMBER, AMBER, rounded=True, adj=0.1)
    _text(s12, 0.72, 6.28, 11.9, 0.58,
          "Lưu ý khoa học:  M3→M4 đổi đồng thời 4 yếu tố (bias, 2L→1L, 8H→4H, dropout 0,1→0,2); M4→M5 đổi 2 yếu tố (lớp & head). Over-smoothing là giả thuyết kỹ thuật cần kiểm chứng.",
          size=11.4, bold=True, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # SLIDE 13: Transformer Decoder + ARM + Bidirectional (Matplotlib diagram)
    # =========================================================================
    s13 = _content_slide(
        prs, "PHẦN 02 • DECODER & LOSS", "Transformer Decoder, Coverage ARM & Huấn luyện hai chiều",
        "Kế thừa trọn vẹn từ CoMER & TAMER để đảm bảo so sánh công bằng giữa M1 (không GAT) và M2–M5",
        13, "[05:45–06:10 | 25s] Nói nhanh: Decoder giữ nguyên cho cả M1–M5 nên khác biệt thực nghiệm chỉ đến từ encoder."
    )
    _add_pic_fit(s13, _pic("chart_decoder_arm.png"), 0.50, 1.06, 12.33, 5.10, pad_border=True)
    _rect(s13, 0.50, 6.24, 12.33, 0.70, SOFT_BLUE, BLUE, rounded=True, adj=0.1)
    _text(s13, 0.72, 6.30, 11.9, 0.56,
          "Giải thích chi tiết code:  vocab_size trong crohme.yaml = 113 (110 ký hiệu + <pad>, <sos>, <eos>), ghi đè default 114 trong chữ ký hàm tamer.py.",
          size=11.4, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # SLIDE 14: Section Divider 03
    # =========================================================================
    _section_divider(
        prs, "03", "Dữ liệu CROHME &\nGiao thức thực nghiệm",
        "Quy mô dữ liệu thật, 5 cấu hình M1–M5 và hồ sơ kiểm toán Provenance",
        "• 12.168 mẫu CROHME\n• 4 mẫu viết tay thật\n• Bảng M1–M5 & Commit\n• 2×Tesla T4, 100 ep\n• Selection bias 2014",
        14, "[06:10–06:15 | 5s] Chuyển sang Phần 3: Dữ liệu và giao thức."
    )

    # =========================================================================
    # SLIDE 15: CROHME Splits + Real Handwritten Samples
    # =========================================================================
    s15 = _content_slide(
        prs, "PHẦN 03 • DỮ LIỆU", "Bộ dữ liệu CROHME (12.168 mẫu) & 4 mẫu viết tay thật (2019)",
        "Ảnh raster ngoại tuyến 1 kênh nền đen nét trắng (hiển thị đảo màu dễ đọc trên slide)",
        15, "[06:15–06:45 | 30s] Chỉ vào donut chart và 4 ảnh viết tay thật từ CROHME.zip; nhắc minh bạch tập 2014 dùng val/test."
    )
    _add_pic_fit(s15, _pic("chart_01_crohme_splits.png"), 0.50, 1.05, 12.33, 5.10, pad_border=True)
    _rect(s15, 0.50, 6.24, 12.33, 0.70, SOFT_AMBER, AMBER, rounded=True, adj=0.1)
    _text(s15, 0.72, 6.30, 11.9, 0.56,
          "Minh bạch dữ liệu:  CROHME.zip SHA-256 bc456695... | HMEDatamodule gán test_folder='2014' cho cả val & test (selection bias riêng 2014); 2016 & 2019 độc lập.",
          size=11.0, bold=True, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # SLIDE 16: 5 Configs M1-M5 & Provenance KPI Strip
    # =========================================================================
    s16 = _content_slide(
        prs, "PHẦN 03 • CẤU HÌNH & PROVENANCE", "Thiết kế 5 cấu hình M1–M5 & Giao thức huấn luyện đã kiểm toán",
        "Đóng băng Run ID, commit huấn luyện, checkpoint và artifact pred_YYYY.json / errors_YYYY.json",
        16, "[06:45–07:30 | 45s] Điểm nhanh bảng M1–M5 (M3 defiant-mole-974) và 4 lưu ý kiểm toán: 2×T4 vs local 1 GPU, dynamic batch, milestones 300/350, early_stopping=false."
    )
    kpis = [
        ("2 × T4 GPU", "Kaggle train FP16\n(local yaml: 1 GPU)", NAVY),
        ("100 Epochs", "Seed = 7 (1 run)\nCheck val mỗi 2 ep", BLUE),
        ("Adadelta 1.0", "Milestones [300,350]\n→ LR giữ nguyên 1.0", TEAL),
        ("Max 320.000", "Dynamic batch ≤8/GPU\nBeam = 10 | max 150", AMBER),
    ]
    kx = 0.50
    for kv, kd, kc in kpis:
        _rect(s16, kx, 1.12, 2.92, 1.05, kc, kc, rounded=True, adj=0.08)
        _text(s16, kx + 0.1, 1.20, 2.72, 0.42, kv, size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _text(s16, kx + 0.1, 1.62, 2.72, 0.46, kd, size=9.8, color=RGBColor(241, 245, 249), align=PP_ALIGN.CENTER)
        kx += 3.13

    t16 = s16.shapes.add_table(6, 6, Inches(0.50), Inches(2.40), Inches(12.33), Inches(3.38)).table
    rows16 = [
        ["Mã", "Cấu hình / Vai trò", "Lớp / Head", "Vị trí PE", "Bias & Drop", "Run Name / Commit"],
        ["M1", "1_Baseline (Mốc gốc)", "Không GAT", "Sau DenseNet", "—", "W&B 8ivyzmlm / 26318be"],
        ["M2", "2_Naive_GNN_PE_Before", "2L / 8H", "TRƯỚC GAT", "Không / 0,1", "colorful-moose-173 / c367169"],
        ["M3", "3_Corrected_GNN_PE_After (Chính)", "2L / 8H", "SAU GAT", "Không / 0,1", "defiant-mole-974 / fd40fe7"],
        ["M4", "4_Coord_Aware_GAT_1L_4H", "1L / 4H", "SAU GAT", "9 hướng / 0,2", "skittish-worm-90 / 8f2af9e"],
        ["M5", "5_Coord_Aware_GAT_2L_8H (Negative)", "2L / 8H", "SAU GAT", "9 hướng / 0,2", "welcoming-dog-350 / 29aa18b"],
    ]
    for r, row in enumerate(rows16):
        for c, val in enumerate(row):
            t16.cell(r, c).text = val
    _style_table(t16, [0.75, 3.15, 1.30, 1.45, 1.55, 4.13], fs=10.5, highlight_row=3)

    _rect(s16, 0.50, 6.02, 12.33, 0.84, SOFT_BLUE, BLUE, rounded=True, adj=0.08)
    _text(s16, 0.72, 6.12, 11.9, 0.62,
          "Kiểm toán mã nguồn:  Callback early stopping KHÔNG bật (tham số early_stopping: false chỉ điều khiển beam search). ModelCheckpoint lưu best_model.ckpt theo val_ExpRate cao nhất.",
          size=11.2, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # SLIDE 17: Section Divider 04
    # =========================================================================
    _section_divider(
        prs, "04", "Kết quả thực nghiệm,\nPhân tích lỗi &\nDemo ứng dụng",
        "Đối chiếu định lượng M1–M5, mẫu thật CROHME 2019 và ứng dụng Expression Page Explorer",
        "• ExpRate 3 năm\n• MED & Dung sai ≤2\n• Waterfall M1→M5\n• Gallery M3 thắng thật\n• 625 lỗi & Demo thật",
        17, "[07:30–07:35 | 5s] Chuyển sang Phần 4: Kết quả và demo."
    )

    # =========================================================================
    # SLIDE 18: ExpRate Across 3 Years (300-DPI Grouped Bar Chart)
    # =========================================================================
    s18 = _content_slide(
        prs, "PHẦN 04 • KẾT QUẢ EXPRATE", "ExpRate qua 3 năm CROHME: M1 dẫn đầu Macro, M3 nhất nhóm GAT",
        "Toàn bộ con số được tính lại trực tiếp từ artifact pred_YYYY.json (3.332 mẫu test mỗi mô hình)",
        18, "[07:35–08:20 | 45s] Đọc đúng: M1 50.10%, M3 49.17% (vượt M1 trên 2016 = 50.74%, nhưng 0.09 đpt chưa có ý nghĩa thống kê), M5 tụt mạnh 2019 (37.70%)."
    )
    _add_pic_fit(s18, _pic("chart_02_exprate_all_years.png"), 0.50, 1.05, 12.33, 4.92, pad_border=True)
    takeaways18 = [
        ("M1 Baseline: 50,10%", "Cao nhất trung bình macro (2014: 51,12% | 2019: 48,54%).", NAVY),
        ("M3 Chính: 49,17%", "Cao nhất nhóm GAT; nhỉnh hơn M1 ở 2016 (+0,09 đpt, 1 seed).", BLUE),
        ("M5 Negative: 43,35%", "Giảm sâu ở cả 3 tập, đặc biệt CROHME 2019 còn 37,70%.", RED),
    ]
    tx = 0.50
    for tt, td, tc in takeaways18:
        _rect(s18, tx, 6.08, 3.96, 0.86, WHITE, tc, rounded=True, adj=0.1)
        _text(s18, tx + 0.14, 6.14, 3.68, 0.30, tt, size=12, bold=True, color=tc)
        _text(s18, tx + 0.14, 6.44, 3.68, 0.44, td, size=10.2, color=SLATE)
        tx += 4.18

    # =========================================================================
    # SLIDE 19: MED & Tolerance Staircase (Dual 300-DPI chart)
    # =========================================================================
    s19 = _content_slide(
        prs, "PHẦN 04 • MED & DUNG SAI", "M4 thấp nhất MED Macro (2,06); M3 dẫn đầu CROHME 2019 (MED 2,02)",
        "ExpRate chỉ đo khớp 100%; MED và ngưỡng ≤ 1, ≤ 2 đo mức độ bảo toàn cấu trúc khi chưa đúng hoàn toàn",
        19, "[08:20–09:00 | 40s] Nêu sự khác biệt thú vị: M1 thắng ExpRate (50.10%), M4 thắng MED macro (2.06), M3 thắng cả MED (2.02) & ExpRate≤2 (77.98%) trên 2019."
    )
    _add_pic_fit(s19, _pic("chart_03_med_and_thresholds.png"), 0.50, 1.05, 12.33, 4.95, pad_border=True)
    _rect(s19, 0.50, 6.12, 12.33, 0.80, SOFT_GREEN, GREEN, rounded=True, adj=0.1)
    _text(s19, 0.72, 6.22, 11.9, 0.58,
          "Kiểm toán TB Macro vs TB Pooled (trên 3.332 mẫu):  Thứ hạng giống hệt nhau — M4 (2,06 / 2,06) < M1 (2,10 / 2,10) < M3 (2,14 / 2,13) < M2 (2,21 / 2,21) < M5 (2,65 / 2,66).",
          size=11.4, bold=True, color=GREEN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # SLIDE 20: Ablation Waterfall M1 -> M5
    # =========================================================================
    s20 = _content_slide(
        prs, "PHẦN 04 • SO SÁNH BƯỚC CHUYỂN", "Biểu đồ Waterfall: Diễn biến ExpRate & MED từ M1 đến M5",
        "Chỉ cặp M2 → M3 là đối chứng 1 biến sạch nhất; các bước còn lại phải đọc ở cấp độ cấu hình",
        20, "[09:00–09:35 | 35s] Theo dõi bậc thang: M1 50.10 -> M2 -2.26 -> M3 +1.33 (cặp sạch!) -> M4 -0.19 (đổi 4 biến) -> M5 -5.63."
    )
    _add_pic_fit(s20, _pic("chart_04_ablation_waterfall.png"), 0.50, 1.08, 12.33, 4.95, pad_border=True)
    _rect(s20, 0.50, 6.14, 12.33, 0.78, SOFT_AMBER, AMBER, rounded=True, adj=0.1)
    _text(s20, 0.72, 6.22, 11.9, 0.58,
          "Kết luận khoa học:  Không có 1 mô hình thắng mọi chỉ số. Đặt PE sau GAT (+1,33 đpt) là tín hiệu kiến trúc rõ nhất, cần lặp ≥ 3–5 seed để xác nhận ý nghĩa thống kê.",
          size=11.6, bold=True, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # SLIDE 21: Real CROHME 2019 Qualitative Success Gallery (M3 Wins!)
    # =========================================================================
    s21 = _content_slide(
        prs, "PHẦN 04 • MẪU THẬT M3 THẮNG", "Minh họa định tính: 4 biểu thức THẬT M3 khớp 100%, M2 & M1 đều sai",
        "Trích trực tiếp ảnh gốc CROHME 2019 & dự đoán JSON của M1, M2, M3 (dùng minh họa, không đại diện toàn tập)",
        21, "[09:35–10:10 | 35s] Cho Hội đồng thấy bằng chứng sống: trên căn lồng nhau, chỉ số trên/dưới, tổng Σ và 2 phân số, M3 dự đoán đúng 100%."
    )
    _add_pic_fit(s21, _pic("chart_05_real_m3_wins.png"), 0.50, 1.04, 12.33, 5.88, pad_border=True)

    # =========================================================================
    # SLIDE 22: M3 Error Analysis + Real Error Gallery (2019)
    # =========================================================================
    s22 = _content_slide(
        prs, "PHẦN 04 • PHÂN TÍCH LỖI", "Phân bố 625 mẫu sai của M3 (2019): Hơn một nửa sai nhẹ (d ≤ 2)",
        "Nhóm edit = 1 chiếm 38,2% và edit = 2 chiếm 19,5% (tổng 57,8% ≤ 2 edit); MED nhóm sai chỉ là 3,88",
        22, "[10:10–10:50 | 40s] Trình bày biểu đồ 625 lỗi trên + 4 ảnh lỗi thật bên dưới (nhấn mạnh ΔA vs A A, H/M, F/f là lỗi edit=1)."
    )
    _add_pic_fit(s22, _pic("chart_06_m3_error_profile.png"), 0.50, 1.00, 12.33, 3.22, pad_border=True)
    _add_pic_fit(s22, _pic("chart_07a_real_m3_errors.png"), 0.50, 4.30, 12.33, 2.66, pad_border=True)

    # =========================================================================
    # SLIDE 23: Live Demo Showcase (Real DataDemo images!)
    # =========================================================================
    s23 = _content_slide(
        prs, "PHẦN 04 • ỨNG DỤNG DEMO", "Demo thực tế: Expression Page Explorer (Human-in-the-loop)",
        "Tiền xử lý cấp trang giấy → Chuẩn hóa nền đen nét trắng → LitTAMER (M4/M3) → KaTeX hậu kiểm",
        23, "[10:50–11:15 | 25s] Phân biệt rõ OpenCV trong App chỉ cắt biểu thức cấp trang giấy (khác BBox ký hiệu). Sẵn sàng demo trực tiếp / video Plan B."
    )
    _add_pic_fit(s23, _pic("chart_07b_demo_pipeline_real.png"), 0.50, 1.08, 12.33, 4.35, pad_border=True)
    demo_cards = [
        ("Cấp trang giấy ≠ Cấp ký hiệu", "OpenCV trong App tách từng công thức đơn từ ảnh trang bài tập; model HMER bên trong KHÔNG dùng BBox ký hiệu.", BLUE),
        ("Vì sao mặc định M4?", "M4 có MED thấp nhất (2,06), thuận tiện cho người dùng sửa tay 1–2 token; có thể chuyển sang M3 qua M4_CKPT_PATH.", TEAL),
        ("Ứng dụng phù hợp hiện tại", "Trợ lý nhập liệu LaTeX có hậu kiểm (không dùng chấm thi tự động hoàn toàn khi ExpRate ~50%).", AMBER),
    ]
    dx = 0.50
    for dt, dd, dc in demo_cards:
        _rect(s23, dx, 5.58, 3.96, 1.32, WHITE, dc, rounded=True, adj=0.07)
        _text(s23, dx + 0.14, 5.68, 3.68, 0.30, dt, size=11.5, bold=True, color=dc)
        _text(s23, dx + 0.14, 6.02, 3.68, 0.78, dd, size=10.2, color=SLATE)
        dx += 4.18

    # =========================================================================
    # SLIDE 24: Contributions, Limitations & Sparse Future Roadmap
    # =========================================================================
    s24 = _content_slide(
        prs, "PHẦN 05 • TỔNG KẾT & LỘ TRÌNH", "Đóng góp, Hạn chế minh bạch & Lộ trình Sparse GAT tương lai",
        "Ưu tiên độ tin cậy thực nghiệm (val độc lập, đa seed, ablation 1 biến) trước khi tăng độ phức tạp mô hình",
        24, "[11:15–11:50 | 35s] Đọc gọn 4 đóng góp, thừa nhận thẳng 4 hạn chế và chỉ sang hình Dense O(N²) → Sparse O(N)."
    )
    # Left: Annotated Sparse Future Graph artwork
    _add_pic_fit(s24, _pic("ann_08_sparse_future.png"), 0.50, 1.12, 6.20, 3.45, pad_border=True)
    _rect(s24, 0.50, 4.70, 6.20, 2.20, WHITE, AMBER, rounded=True, adj=0.05)
    _text(s24, 0.72, 4.82, 5.76, 0.32, "Lộ trình 4 bước phát triển ưu tiên", size=12.5, bold=True, color=AMBER)
    _bullets(s24, 0.72, 5.18, 5.76, 1.65, [
        ("Giai đoạn 1 (Giao thức):", "Tách val từ train, chạy 3–5 seed (mean ± SD)."),
        ("Giai đoạn 2 (Ablation):", "Giữ nguyên lớp/head, chỉ bật/tắt relative bias."),
        ("Giai đoạn 3 (Sparse GAT):", "Top-K lân cận & cạnh nối cặp ngoặc tầm xa."),
        ("Giai đoạn 4 (Phân tích lỗi):", "Loss nhạy cấu trúc & tối ưu hóa hậu xử lý LaTeX."),
    ], size=10.5, space_after=5)

    # Right: Contributions + Honest Limitations
    _rect(s24, 6.96, 1.12, 5.87, 2.82, SOFT_GREEN, GREEN, rounded=True, adj=0.05)
    _text(s24, 7.18, 1.24, 5.43, 0.34, "✓  4 Đóng góp chính của đề án", size=13, bold=True, color=GREEN)
    _bullets(s24, 7.18, 1.62, 5.43, 2.20, [
        ("Kiến trúc:", "Pipeline Feature-Grid GAT end-to-end + App Demo."),
        ("Đối chứng:", "Bằng chứng vị trí PE đặt sau GAT (M2 → M3: +1,33 đpt)."),
        ("Đánh giá:", "Đa metric (ExpRate, ≤1, ≤2, MED) & phân tích lỗi thật."),
        ("Kiểm toán:", "Hồ sơ dấu vết Provenance, giữ nguyên negative results."),
    ], size=11.0, space_after=6)

    _rect(s24, 6.96, 4.10, 5.87, 2.80, SOFT_RED, RED, rounded=True, adj=0.05)
    _text(s24, 7.18, 4.22, 5.43, 0.34, "⚠  4 Hạn chế công bố minh bạch", size=13, bold=True, color=RED)
    _bullets(s24, 7.18, 4.60, 5.43, 2.20, [
        ("1 seed (seed = 7):", "Chênh 0,09 đpt trên 2016 chưa có kiểm định thống kê."),
        ("Nhiễu biến M4/M5:", "M3→M4 đổi 4 biến; M4→M5 đổi 2 biến cùng lúc."),
        ("Selection bias 2014:", "Dùng 2014 vừa val vừa test (2016 & 2019 độc lập)."),
        ("Bộ nhớ O(N²):", "Attention dày chưa tối ưu thưa; lỗi mới phân tích định tính."),
    ], size=11.0, space_after=6)

    # =========================================================================
    # SLIDE 25: Closing Hero (Bespoke bg + HCMUTE logo + Q&A call)
    # =========================================================================
    s25 = prs.slides.add_slide(prs.slide_layouts[6])
    s25.shapes.add_picture(str(_pic("img_01_cover_bg.jpg")), Inches(0), Inches(0), width=Inches(13.333), height=Inches(7.5))
    _rect(s25, 0, 0, 0.22, 7.5, AMBER)
    _rect(s25, 0.72, 0.72, 0.90, 0.90, WHITE, CYAN, rounded=True, adj=0.5)
    _add_pic_fit(s25, _pic("logo_hcmute.png"), 0.80, 0.80, 0.74, 0.74)
    _text(s25, 1.80, 0.86, 8.0, 0.60, "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH\nĐề án Thạc sĩ Khoa học Máy tính — Đợt 4/2026", size=12.5, bold=True, color=RGBColor(186, 230, 253))
    _text(s25, 0.72, 2.35, 7.8, 1.45, "XIN TRÂN TRỌNG CẢM ƠN\nQUÝ THẦY CÔ TRONG HỘI ĐỒNG!", size=33, bold=True, color=WHITE)
    _text(s25, 0.72, 3.92, 7.5, 0.75, "Phần trình bày xin được khép lại. Rất mong nhận được những ý kiến đóng góp và câu hỏi phản biện từ Hội đồng.", size=15.5, color=RGBColor(226, 232, 240))
    _rect(s25, 0.72, 4.95, 7.45, 1.42, NAVY_MID, AMBER, rounded=True, adj=0.06)
    _text(s25, 0.98, 5.14, 6.95, 1.05,
          "Phan Hoàng Khải (2531308)  •  GVHD: TS. Bùi Mạnh Quân\nSẵn sàng trình diễn Demo trực tiếp (Expression Page Explorer trên DataDemo/)\nvà mở mã nguồn đối chiếu (encoder.py, gat.py, datamodule.py, pred_*.json).",
          size=12.5, color=GOLD_TEXT)
    _text(s25, 11.4, 7.05, 1.4, 0.28, "25 / 25", size=9.5, bold=True, color=RGBColor(148, 163, 184), align=PP_ALIGN.RIGHT)
    s25.notes_slide.notes_text_frame.text = (
        "[11:50–12:00 | 10s] Cảm ơn Quý Thầy Cô đã lắng nghe. Chuyển sang phiên hỏi đáp và demo nếu Hội đồng yêu cầu."
    )

    # =========================================================================
    # SLIDE 26: Hidden Q&A Appendix (show="0") — Full Frozen Table + 4 Anchors
    # =========================================================================
    s26 = _content_slide(
        prs, "PHỤ LỤC Q&A (ẨN)", "Bảng số liệu đóng băng đầy đủ M1–M5 & 4 câu chốt phản biện",
        "Chỉ mở khi Hội đồng hỏi sâu chi tiết số liệu từng năm CROHME — khớp 100% RESULTS_FREEZE.md",
        26, "[SLIDE ẨN] Dùng để tra cứu số liệu chính xác từng năm và từng ngưỡng khi trả lời câu hỏi Hội đồng."
    )
    s26._element.set("show", "0")
    t26 = s26.shapes.add_table(9, 6, Inches(0.50), Inches(1.06), Inches(12.33), Inches(3.25)).table
    rows26 = [
        ["CROHME / Metric", "M1 (Baseline)", "M2 (PE trước)", "M3 (Chính)", "M4 (1L/4H)", "M5 (2L/8H)"],
        ["2014 (986) — ExpRate / ≤1 / ≤2", "51,12 / 69,98 / 77,69", "49,39 / 66,53 / 75,25", "48,88 / 66,73 / 75,36", "49,90 / 67,44 / 77,18", "46,65 / 63,99 / 73,43"],
        ["2014 — MED", "1,99", "2,22", "2,19", "1,98", "2,48"],
        ["2016 (1.147) — ExpRate / ≤1 / ≤2", "50,65 / 67,92 / 76,02", "47,43 / 64,95 / 74,72", "50,74 / 66,96 / 75,85", "49,17 / 67,13 / 75,76", "45,68 / 63,03 / 73,23"],
        ["2016 — MED", "2,17", "2,31", "2,19", "2,13", "2,53"],
        ["2019 (1.199) — ExpRate / ≤1 / ≤2", "48,54 / 68,14 / 77,23", "46,71 / 66,89 / 75,90", "47,87 / 67,81 / 77,98", "47,87 / 67,72 / 76,90", "37,70 / 58,97 / 70,14"],
        ["2019 — MED", "2,14", "2,11", "2,02", "2,08", "2,93"],
        ["TB Macro — ExpRate / ≤1 / ≤2", "50,10 / 68,68 / 76,98", "47,84 / 66,12 / 75,29", "49,17 / 67,17 / 76,40", "48,98 / 67,43 / 76,61", "43,35 / 62,00 / 72,27"],
        ["TB Macro MED (Pooled MED)", "2,10 (2,10)", "2,21 (2,21)", "2,14 (2,13)", "2,06 (2,06)", "2,65 (2,66)"],
    ]
    for r, row in enumerate(rows26):
        for c, val in enumerate(row):
            t26.cell(r, c).text = val
    _style_table(t26, [2.78, 1.91, 1.91, 1.91, 1.91, 1.91], fs=9.5, highlight_row=7)

    qas = [
        ("Q1. M3 giảm MED so với M1?", "Trên 2019: M3 = 2,02 < M1 = 2,14; trên Macro: M4 = 2,06 < M1 = 2,10 < M3 = 2,14."),
        ("Q2. Tập 2014 val=test?", "Selection bias riêng 2014; hai tập 2016 (1.147) và 2019 (1.199) hoàn toàn độc lập."),
        ("Q3. M4 thắng nhờ Bias?", "Chưa quy kết riêng vì M3→M4 đổi 4 biến đồng thời; cần ablation 1 biến."),
        ("Q4. Sao coi trọng MED?", "Hỗ trợ hậu kiểm thực tế: sửa 1 lỗi (edit = 1) nhanh hơn gõ lại công thức."),
    ]
    qx = 0.50
    for qq, qa in qas:
        _rect(s26, qx, 4.58, 2.94, 2.28, WHITE, BLUE, rounded=True, adj=0.06)
        _text(s26, qx + 0.12, 4.72, 2.70, 0.55, qq, size=11.0, bold=True, color=NAVY)
        _text(s26, qx + 0.12, 5.34, 2.70, 1.35, qa, size=10.5, color=SLATE)
        qx += 3.13

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    print(f"Saved 26-slide PPTX: {output_path} ({output_path.stat().st_size // 1024} KB)")
