"""Builder for the editable 16:9 Master's defense PowerPoint deck."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

FONT_NAME = "Arial"
MONO_FONT = "Courier New"

NAVY = RGBColor(15, 41, 74)       # #0F294A
BLUE = RGBColor(29, 111, 165)     # #1D6FA5
TEAL = RGBColor(13, 148, 136)     # #0D9488
AMBER = RGBColor(217, 119, 6)     # #D97706
RED = RGBColor(185, 28, 28)       # #B91C1C
GREEN = RGBColor(21, 128, 61)     # #15803D
SLATE = RGBColor(30, 41, 59)      # #1E293B
MUTED = RGBColor(100, 116, 139)   # #64748B
BG_LIGHT = RGBColor(248, 250, 252)  # #F8FAFC
CARD_BG = RGBColor(255, 255, 255)
SOFT_BLUE = RGBColor(239, 246, 255)
SOFT_AMBER = RGBColor(255, 251, 235)
SOFT_GREEN = RGBColor(240, 253, 244)
SOFT_RED = RGBColor(254, 242, 242)
BORDER_GRAY = RGBColor(203, 213, 225)
WHITE = RGBColor(255, 255, 255)


def _new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def _add_slide(prs: Presentation, title: str, subtitle: str, page_num: int, notes: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG_LIGHT
    bg.line.fill.background()

    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Header block
    _add_textbox(
        slide, 0.55, 0.22, 11.4, 0.52,
        title, font_size=21, bold=True, color=NAVY
    )
    _add_textbox(
        slide, 0.55, 0.72, 11.4, 0.32,
        subtitle, font_size=12, bold=False, color=MUTED
    )

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.08), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER_GRAY
    line.line.fill.background()

    # Footer
    _add_textbox(
        slide, 0.55, 7.12, 9.8, 0.28,
        "Phan Hoàng Khải (2531308) | Đề án Thạc sĩ KHMT — HCMUTE 2026 | Mô hình lai CNN–GNN cho HMER",
        font_size=9.5, color=MUTED
    )
    _add_textbox(
        slide, 11.8, 7.12, 0.98, 0.28,
        f"{page_num} / 15" if page_num <= 15 else "Phụ lục",
        font_size=9.5, bold=True, color=NAVY, align=PP_ALIGN.RIGHT
    )

    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_size: float = 13,
    bold: bool = False,
    color: RGBColor = SLATE,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    font_name: str = FONT_NAME,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill: RGBColor = CARD_BG,
    border: RGBColor = BORDER_GRAY,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    card = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = fill
    card.line.color.rgb = border
    card.line.width = Pt(1)
    return card


def _add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: Sequence[Tuple[str, str]],
    font_size: float = 13,
    space_after: float = 8,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.2
        if lead:
            r1 = p.add_run()
            r1.text = "• " + lead + " "
            r1.font.name = FONT_NAME
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_NAME
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = SLATE
        else:
            r = p.add_run()
            r.text = "• " + body
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.color.rgb = SLATE
    return tb


def _style_table(table, col_widths: Sequence[float], font_size: float = 11.5):
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.05)
            cell.margin_bottom = Inches(0.05)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = NAVY
            else:
                cell.fill.fore_color.rgb = WHITE if r_idx % 2 == 1 else BG_LIGHT
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.name = FONT_NAME
                    run.font.size = Pt(font_size)
                    run.font.bold = (r_idx == 0 or c_idx == 0)
                    run.font.color.rgb = WHITE if r_idx == 0 else SLATE


def build_pptx(output_path: Path) -> None:
    prs = _new_deck()

    # =========================================================================
    # SLIDE 1: Cover (No watermark, clean HCMUTE metadata)
    # =========================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = AMBER
    accent.line.fill.background()

    _add_textbox(
        s1, 0.9, 0.75, 11.6, 0.45,
        "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH (HCMUTE) — VIỆN SAU ĐẠI HỌC",
        font_size=14, bold=True, color=RGBColor(186, 230, 253)
    )
    _add_textbox(
        s1, 0.9, 1.35, 11.6, 0.42,
        "BẢO VỆ ĐỀ ÁN TỐT NGHIỆP THẠC SĨ | NGÀNH KHOA HỌC MÁY TÍNH (8480101)",
        font_size=13, bold=True, color=RGBColor(253, 230, 138)
    )
    _add_textbox(
        s1, 0.9, 2.25, 11.6, 1.5,
        "NGHIÊN CỨU MÔ HÌNH LAI CNN–GNN TRONG NHẬN DẠNG\nBIỂU THỨC TOÁN HỌC VIẾT TAY",
        font_size=30, bold=True, color=WHITE
    )
    _add_textbox(
        s1, 0.9, 3.85, 11.6, 0.55,
        "Research on a Hybrid CNN-GNN Model for Handwritten Mathematical Expression Recognition",
        font_size=15, color=RGBColor(203, 213, 225)
    )

    info_card = _add_card(s1, 0.9, 4.75, 11.5, 1.85, fill=RGBColor(23, 55, 94), border=RGBColor(56, 189, 248))
    _add_textbox(
        s1, 1.2, 4.95, 5.4, 1.45,
        "Học viên thực hiện:  Phan Hoàng Khải\nMã học viên:  2531308 (Khóa 2025–2027 / KMT25A)\nQuyết định giao đề tài:  1174/QĐ-ĐHCNKT (18/03/2026)",
        font_size=13.5, color=WHITE
    )
    _add_textbox(
        s1, 6.8, 4.95, 5.3, 1.45,
        "Giảng viên hướng dẫn:  TS. Bùi Mạnh Quân\nHội đồng chấm đề án:  Đợt 4 năm 2026\nNgày bảo vệ:  08:00 Thứ Ba, 22/12/2026",
        font_size=13.5, color=WHITE
    )
    s1.notes_slide.notes_text_frame.text = (
        "[00:00-00:25 | 25s] Chào Chủ tịch và Hội đồng. Tự giới thiệu Phan Hoàng Khải (2531308), "
        "KMT25A, đề tài Nghiên cứu mô hình lai CNN-GNN trong nhận dạng biểu thức toán học viết tay, GVHD TS. Bùi Mạnh Quân."
    )

    # =========================================================================
    # SLIDE 2: Problem & Complexity (FIXED LaTeX syntax)
    # =========================================================================
    s2 = _add_slide(
        prs,
        "1. Bối cảnh: HMER đòi hỏi hiểu cấu trúc không gian 2D, không chỉ nhận dạng ký tự",
        "Chuyển đổi ảnh biểu thức viết tay 2D sang chuỗi LaTeX tuyến tính 1D có cấu trúc lồng nhau",
        2,
        "[00:25-01:10 | 45s] Giải thích sự khác biệt với OCR thường: cần nhận biết cả ký hiệu và quan hệ trên-dưới, chỉ số, căn thức. "
        "Sai 1 token hoặc thiếu ngoặc làm hỏng hoàn toàn ngữ nghĩa."
    )
    # Flow diagram cards
    _add_card(s2, 0.55, 1.35, 3.6, 2.2, fill=WHITE, border=BLUE)
    _add_textbox(s2, 0.7, 1.45, 3.3, 0.35, "1. Ảnh biểu thức viết tay (2D)", font_size=13, bold=True, color=BLUE, align=PP_ALIGN.CENTER)
    _add_textbox(s2, 0.7, 2.0, 3.3, 1.15, "xᵢ² / (√aᵢ + b)\n(Ảnh xám raster 1 kênh)", font_size=22, bold=True, color=SLATE, align=PP_ALIGN.CENTER)

    _add_textbox(s2, 4.22, 2.15, 0.5, 0.5, "→", font_size=26, bold=True, color=AMBER, align=PP_ALIGN.CENTER)

    _add_card(s2, 4.8, 1.35, 3.6, 2.2, fill=SOFT_BLUE, border=NAVY)
    _add_textbox(s2, 4.95, 1.45, 3.3, 0.35, "2. Mô hình CNN–GNN–Transformer", font_size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    _add_textbox(s2, 4.95, 2.0, 3.3, 1.2, "Học đồng thời:\n• Đặc trưng thị giác nét viết\n• Quan hệ không gian 2D\n• Ngữ pháp chuỗi LaTeX", font_size=12.5, color=SLATE, align=PP_ALIGN.CENTER)

    _add_textbox(s2, 8.47, 2.15, 0.5, 0.5, "→", font_size=26, bold=True, color=AMBER, align=PP_ALIGN.CENTER)

    _add_card(s2, 9.05, 1.35, 3.73, 2.2, fill=SOFT_GREEN, border=GREEN)
    _add_textbox(s2, 9.2, 1.45, 3.43, 0.35, "3. Chuỗi cấu trúc LaTeX (1D)", font_size=13, bold=True, color=GREEN, align=PP_ALIGN.CENTER)
    _add_textbox(s2, 9.2, 2.08, 3.43, 0.9, "\\frac{x_i^2}{\\sqrt{a_i} + b}", font_size=18, bold=True, color=NAVY, align=PP_ALIGN.CENTER, font_name=MONO_FONT)
    _add_textbox(s2, 9.2, 3.02, 3.43, 0.35, "Đúng ngoặc { }, đúng phạm vi √aᵢ", font_size=11, color=GREEN, align=PP_ALIGN.CENTER)

    _add_card(s2, 0.55, 3.85, 12.23, 3.0, fill=WHITE, border=BORDER_GRAY)
    _add_textbox(s2, 0.8, 4.02, 11.7, 0.38, "Ba thách thức cốt lõi của bài toán HMER ngoại tuyến", font_size=15, bold=True, color=NAVY)
    _add_bullets(s2, 0.8, 4.48, 11.7, 2.2, [
        ("Biến thiên nét viết tay:", "Cùng một ký hiệu nhưng kích thước, độ nghiêng, nét nối và khoảng cách giữa các người viết rất khác nhau."),
        ("Quan hệ không gian 2D đa hướng:", "Phân số (trên/dưới), chỉ số trên/dưới, căn thức, tích phân tạo cây cấu trúc lồng nhau phức tạp."),
        ("Độ nhạy cao với lỗi cấu trúc:", "Chỉ cần thiếu một dấu ngoặc '{' hoặc sai một token là sai toàn bộ biểu thức (ExpRate = 0%)."),
    ], font_size=13.5, space_after=10)

    # =========================================================================
    # SLIDE 3: Research Gap (FIXED table row label & comparison)
    # =========================================================================
    s3 = _add_slide(
        prs,
        "2. Khoảng trống nghiên cứu: Dung hòa giữa học ngầm và nhãn ký hiệu",
        "Định vị hướng Feature-Grid GAT so với CNN–Transformer thuần và Symbol Graph (GETD, GRN)",
        3,
        "[01:10-01:55 | 45s] So sánh 3 hướng: CNN-Transformer học không gian ngầm; Symbol Graph cần bbox/phân đoạn ký hiệu; "
        "Feature-Grid GAT trực tiếp trên feature map nên không cần nhãn phụ."
    )
    tbl_s3 = s3.shapes.add_table(4, 4, Inches(0.55), Inches(1.35), Inches(12.23), Inches(3.95)).table
    s3_rows = [
        ["Tiêu chí so sánh", "CNN–Transformer (WAP, BTTR, CoMER)", "Symbol Layout Graph (Peng 2021, GRN, GETD)", "Feature-Grid GAT (Hướng đề xuất)"],
        ["Điểm mạnh chính", "Pipeline ảnh–chuỗi đơn giản, end-to-end, mạnh về đặc trưng cục bộ.", "Biểu diễn quan hệ không gian giữa các ký hiệu tường minh.", "Truyền tin GAT trực tiếp trên lưới đặc trưng; vẫn end-to-end."],
        ["Hạn chế / Đánh đổi", "Quan hệ không gian chỉ học ngầm qua kernel tích chập và attention.", "Phụ thuộc bộ phát hiện / phân đoạn ký hiệu; dễ tích tụ lỗi detector.", "Nút là ô feature map (không phải ký hiệu); phụ thuộc vị trí PE & độ sâu."],
        ["Nhãn phụ yêu cầu", "Không (chỉ cần ảnh + chuỗi LaTeX).", "Cần bounding box hoặc nhãn quan hệ ký hiệu.", "Không (tạo đồ thị trực tiếp từ feature map DenseNet)."],
    ]
    for r, row in enumerate(s3_rows):
        for c, val in enumerate(row):
            tbl_s3.cell(r, c).text = val
    _style_table(tbl_s3, [2.15, 3.36, 3.36, 3.36], font_size=12)
    for r in range(1, 4):
        tbl_s3.cell(r, 3).fill.solid()
        tbl_s3.cell(r, 3).fill.fore_color.rgb = SOFT_BLUE

    _add_card(s3, 0.55, 5.55, 12.23, 1.3, fill=SOFT_AMBER, border=AMBER)
    _add_textbox(
        s3, 0.8, 5.72, 11.7, 0.95,
        "Định vị Novelty trung thực: Đề án kế thừa khung TAMER (AAAI 2025) và kiểm chứng việc tích hợp Feature-Grid GAT cùng thứ tự đặt Positional Encoding — không tuyên bố thay thế Symbol Graph hay phát minh GNN đầu tiên cho HMER.",
        font_size=13, bold=False, color=SLATE
    )

    # =========================================================================
    # SLIDE 4: Objectives (4 clear goals)
    # =========================================================================
    s4 = _add_slide(
        prs,
        "3. Mục tiêu nghiên cứu & Câu hỏi thực nghiệm",
        "Xây dựng và đánh giá có kiểm soát pipeline DenseNet – Grid Graph/GAT – 2D PE – Transformer Decoder",
        4,
        "[01:55-02:30 | 35s] Đọc nhanh 4 mục tiêu trọng tâm: (1) Grid graph không bbox; (2) Đối chứng vị trí PE; "
        "(3) Đánh giá đa metric ExpRate & MED; (4) Provenance đầy đủ."
    )
    goals = [
        ("01", "Thiết lập Grid Graph không nhãn phụ", "Biến feature map DenseNet thành đồ thị lưới 8 hướng kèm self-loop, xử lý mask padding đồng bộ mà không cần bounding box.", BLUE),
        ("02", "Đối chứng vị trí PE & biến thể GAT", "Kiểm chứng RQ1–RQ4 qua 5 cấu hình M1–M5: bật/tắt GAT, đặt PE trước hay sau GAT, relative position bias và scale-up.", NAVY),
        ("03", "Đánh giá đa chiều ExpRate & MED", "Đo lường đồng thời ExpRate (khớp 100%), ExpRate ≤ 1, ≤ 2 và Mean Edit Distance trên CROHME 2014, 2016, 2019.", TEAL),
        ("04", "Thiết lập hồ sơ Provenance minh bạch", "Đóng băng mã commit, Run ID (W&B/MLflow), checkpoint và file dự đoán JSON; báo cáo trung thực cả negative results.", AMBER),
    ]
    coords = [(0.55, 1.4), (6.8, 1.4), (0.55, 4.2), (6.8, 4.2)]
    for (num, hd, desc, col), (lx, ty) in zip(goals, coords):
        _add_card(s4, lx, ty, 5.95, 2.5, fill=WHITE, border=BORDER_GRAY)
        badge = _add_card(s4, lx + 0.25, ty + 0.28, 0.72, 0.72, fill=col, border=col)
        _add_textbox(s4, lx + 0.25, ty + 0.38, 0.72, 0.55, num, font_size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s4, lx + 1.15, ty + 0.28, 4.55, 0.45, hd, font_size=15, bold=True, color=NAVY)
        _add_textbox(s4, lx + 1.15, ty + 0.85, 4.55, 1.4, desc, font_size=13, color=SLATE)

    # =========================================================================
    # SLIDE 5: Dataset & Scope (Native Chart)
    # =========================================================================
    s5 = _add_slide(
        prs,
        "4. Dữ liệu thực nghiệm CROHME (12.168 mẫu) & Phạm vi đề án",
        "Ảnh raster ngoại tuyến 1 kênh; minh bạch phạm vi nút đồ thị và vai trò tập CROHME 2014",
        5,
        "[02:30-03:10 | 40s] Nhấn mạnh 12.168 mẫu (Train 8.836, 2014=986, 2016=1.147, 2019=1.199). Nêu rõ 2 điểm: "
        "nút là ô feature map (không phải ký hiệu) và 2014 dùng làm val/test theo datamodule gốc."
    )
    _add_card(s5, 0.55, 1.35, 5.8, 5.45, fill=WHITE, border=BORDER_GRAY)
    _add_textbox(s5, 0.8, 1.5, 5.3, 0.4, "Phân bố các split CROHME (Tổng: 12.168 mẫu)", font_size=14.5, bold=True, color=NAVY)
    cdata = CategoryChartData()
    cdata.categories = ["Train (8.836 — 72,6%)", "Val/Test 2014 (986)", "Test 2016 (1.147)", "Test 2019 (1.199)"]
    cdata.add_series("Số mẫu", (8836, 986, 1147, 1199))
    chart_s5 = s5.shapes.add_chart(
        XL_CHART_TYPE.DOUGHNUT, Inches(0.8), Inches(2.0), Inches(5.3), Inches(4.5), cdata
    ).chart
    chart_s5.has_legend = True
    chart_s5.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart_s5.legend.font.name = FONT_NAME
    chart_s5.legend.font.size = Pt(11)
    for idx, clr in enumerate([NAVY, AMBER, BLUE, TEAL]):
        pt = chart_s5.series[0].points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = clr

    _add_card(s5, 6.65, 1.35, 6.13, 1.65, fill=SOFT_BLUE, border=BLUE)
    _add_textbox(s5, 6.9, 1.48, 5.65, 0.35, "Phạm vi đầu vào & biểu diễn", font_size=14, bold=True, color=NAVY)
    _add_textbox(s5, 6.9, 1.88, 5.65, 0.98, "Chỉ xử lý ảnh raster ngoại tuyến (ảnh nền đen nét trắng lưu trong images.pkl); không dùng dữ liệu nét bút theo thời gian (online strokes) hay bộ giải CAS.", font_size=12.5, color=SLATE)

    _add_card(s5, 6.65, 3.2, 6.13, 1.7, fill=WHITE, border=BORDER_GRAY)
    _add_textbox(s5, 6.9, 3.33, 5.65, 0.35, "Bản chất nút đồ thị & tiền xử lý", font_size=14, bold=True, color=NAVY)
    _add_textbox(s5, 6.9, 3.73, 5.65, 1.05, "Mỗi nút là một ô trường tiếp nhận của DenseNet (không phải 1 ký hiệu). ScaleToLimitRange giữ ảnh trong khung 16–1024 × 16–256; tắt scale_aug; từ điển cấu hình vocab_size = 113.", font_size=12.5, color=SLATE)

    _add_card(s5, 6.65, 5.1, 6.13, 1.7, fill=SOFT_AMBER, border=AMBER)
    _add_textbox(s5, 6.9, 5.23, 5.65, 0.35, "Minh bạch vai trò CROHME 2014", font_size=14, bold=True, color=AMBER)
    _add_textbox(s5, 6.9, 5.63, 5.65, 1.05, "Kế thừa HMEDatamodule từ mã nguồn gốc: test_folder='2014' được dùng làm val_dataset (chọn checkpoint) và test_dataset. Hai tập 2016 & 2019 hoàn toàn độc lập.", font_size=12.5, color=SLATE)

    # =========================================================================
    # SLIDE 6: Architecture Pipeline (FIXED pure LaTeX output box)
    # =========================================================================
    s6 = _add_slide(
        prs,
        "5. Kiến trúc tổng thể: CNN – Grid Graph / GAT – 2D PE – Transformer",
        "Pipeline end-to-end từ ảnh xám đến chuỗi LaTeX; điểm mấu chốt là đặt 2D Positional Encoding sau GAT",
        6,
        "[03:10-04:05 | 55s] Trình bày 5 khối tuần tự từ trái sang phải. Nhấn mạnh bước 3 (GAT trên đặc trưng thị giác) "
        "xong mới đến bước 4 (cộng 2D PE)."
    )
    blocks = [
        ("Ảnh xám I", "B × 1 × H₀ × W₀\n+ padding mask", WHITE, BORDER_GRAY, SLATE),
        ("DenseNet\nEncoder", "k=24, 3 blocks×16\nConv-BN-ReLU-Drop\nChiếu 1×1 → d=256", SOFT_BLUE, BLUE, NAVY),
        ("Grid Graph\n& GAT", "N = H×W nút\nKề 8 hướng + self\n+ Residual & LN", SOFT_AMBER, AMBER, NAVY),
        ("2D Positional\nEncoding", "ImgPosEnc (sin/cos)\nCộng SAU GAT\n+ LayerNorm", SOFT_GREEN, GREEN, GREEN),
        ("Transformer\nDecoder", "3 lớp, 8 heads\nARM 5×5 coverage\nBeam size = 10", SOFT_BLUE, NAVY, NAVY),
    ]
    bx = 0.55
    for idx, (btitle, bsub, bfill, bborder, btcol) in enumerate(blocks):
        _add_card(s6, bx, 1.6, 2.15, 2.35, fill=bfill, border=bborder)
        _add_textbox(s6, bx + 0.08, 1.75, 1.99, 0.65, btitle, font_size=13.5, bold=True, color=btcol, align=PP_ALIGN.CENTER)
        _add_textbox(s6, bx + 0.08, 2.52, 1.99, 1.25, bsub, font_size=11, color=SLATE, align=PP_ALIGN.CENTER)
        if idx < len(blocks) - 1:
            _add_textbox(s6, bx + 2.16, 2.48, 0.35, 0.45, "→", font_size=20, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        bx += 2.52

    # Output LaTeX strip (CLEAN pure LaTeX string!)
    _add_card(s6, 0.55, 4.25, 12.23, 0.9, fill=NAVY, border=NAVY)
    _add_textbox(
        s6, 0.8, 4.42, 4.1, 0.55,
        "Đầu ra chuỗi token LaTeX (từ điển 113):",
        font_size=13.5, bold=True, color=RGBColor(253, 230, 138)
    )
    _add_textbox(
        s6, 5.0, 4.4, 7.5, 0.58,
        "\\int _ a ^ b x ^ 2 \\, d x",
        font_size=18, bold=True, color=WHITE, font_name=MONO_FONT
    )

    _add_card(s6, 0.55, 5.38, 12.23, 1.48, fill=WHITE, border=BORDER_GRAY)
    _add_bullets(s6, 0.8, 5.52, 11.7, 1.2, [
        ("Kế thừa chuẩn hóa từ TAMER/CoMER:", "Decoder giữ nguyên Cross-Coverage & Self-Coverage (ARM 5×5), huấn luyện hai chiều (trái→phải & phải→trái) và loss cấu trúc StructSim (hệ số 1:1)."),
        ("M1 Baseline tắt khối GAT:", "Khi tắt GAT, feature map đi thẳng từ Conv 1×1 sang 2D PE rồi vào Transformer Decoder."),
    ], font_size=12.5, space_after=6)

    # =========================================================================
    # SLIDE 7: 8-Neighbor Grid Graph & GAT (Vector diagram)
    # =========================================================================
    s7 = _add_slide(
        prs,
        "6. Chi tiết Grid Graph 8 hướng và cơ chế Graph Attention (GAT)",
        "Ánh xạ feature map H × W thành N nút đồ thị; cập nhật đặc trưng theo lân cận và mask padding",
        7,
        "[04:05-04:55 | 50s] Chỉ vào lưới 4×3 bên trái: nút (1,1) nối 8 hàng xóm + self-loop, cắt toàn bộ cạnh nối ô padding. "
        "Nêu chi tiết code: self.a dùng chung giữa các head; rel_bias cộng trước LeakyReLU."
    )
    _add_card(s7, 0.55, 1.35, 5.4, 5.45, fill=WHITE, border=BORDER_GRAY)
    _add_textbox(s7, 0.75, 1.5, 5.0, 0.4, "Minh họa lưới đặc trưng 4 × 3 (12 nút)", font_size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    grid_x0, grid_y0 = 1.0, 2.15
    cw, ch, gap = 1.05, 0.95, 0.2
    for r in range(3):
        for c in range(4):
            cx = grid_x0 + c * (cw + gap)
            cy = grid_y0 + r * (ch + gap)
            is_center = (r == 1 and c == 1)
            is_pad = (c == 3 and r >= 1)
            if is_center:
                fill, bdr, tcol, lbl = AMBER, AMBER, WHITE, f"Tâm (1,1)\nNút {r*4+c}"
            elif is_pad:
                fill, bdr, tcol, lbl = RGBColor(226, 232, 240), MUTED, MUTED, f"Padding\n(mask=1)"
            else:
                fill, bdr, tcol, lbl = SOFT_BLUE, BLUE, NAVY, f"({r},{c})\nNút {r*4+c}"
            _add_card(s7, cx, cy, cw, ch, fill=fill, border=bdr)
            _add_textbox(s7, cx + 0.03, cy + 0.16, cw - 0.06, ch - 0.25, lbl, font_size=11, bold=is_center, color=tcol, align=PP_ALIGN.CENTER)

    _add_textbox(
        s7, 0.75, 5.7, 5.0, 0.9,
        "• Tâm (1,1) kết nối 8 lân cận hợp lệ + 1 self-loop.\n• Cạnh nối tới ô Padding (mask=1) bị gán 0; giữ self-loop để tránh NaN ở Softmax.",
        font_size=11.5, color=SLATE
    )

    _add_card(s7, 6.2, 1.35, 6.58, 5.45, fill=WHITE, border=BORDER_GRAY)
    _add_textbox(s7, 6.45, 1.5, 6.1, 0.4, "Chi tiết cài đặt trong encoder.py & gat.py", font_size=14.5, bold=True, color=NAVY)
    _add_bullets(s7, 6.45, 2.0, 6.1, 4.6, [
        ("Ánh xạ chỉ số nút:", "Vị trí (r, c) trên lưới H×W ánh xạ thành chỉ số i = r·W + c (N = H·W)."),
        ("Kết nối tắt Residual + LayerNorm:", "X_G = LayerNorm(X + GAT(X, A)), bảo toàn luồng gradient và đặc trưng gốc từ DenseNet."),
        ("Vector attention dùng chung (self.a):", "Trong gat.py, self.a có kích thước (2·d_k, 1) dùng chung giữa các head; tính bằng e1 + e2 để tránh nối tensor."),
        ("Relative Position Bias (M4/M5):", "Bảng B ∈ R^(K×9) mã hóa 9 hướng dịch chuyển (Δr, Δc) ∈ {-1, 0, +1}², cộng vào raw score TRƯỚC LeakyReLU(0.2)."),
        ("Độ phức tạp bộ nhớ thực tế:", "Do vật hóa ma trận kề N×N và attention dày trước khi mask, chi phí bộ nhớ là O(BN²) + O(BKN²)."),
    ], font_size=12.5, space_after=10)

    # =========================================================================
    # SLIDE 8: 5 Configurations M1-M5 (FIXED Coord-Aware naming & confounding note)
    # =========================================================================
    s8 = _add_slide(
        prs,
        "7. Thiết kế 5 cấu hình đối chứng M1–M5",
        "Khảo sát có hệ thống từ Baseline M1 đến PE-order (M2–M3) và Coordinate-Aware GAT (M4–M5)",
        8,
        "[04:55-05:50 | 55s] Giới thiệu từng dòng M1..M5. Nhấn mạnh M2 vs M3 là cặp đối chứng sạch nhất (chỉ đổi vị trí PE); "
        "còn M3→M4 đổi 4 tham số cùng lúc nên là so sánh cấu hình."
    )
    tbl_s8 = s8.shapes.add_table(6, 6, Inches(0.55), Inches(1.35), Inches(12.23), Inches(3.85)).table
    s8_rows = [
        ["Mã", "Thư mục / Vai trò", "Mô-đun đồ thị", "Lớp / Head", "Vị trí 2D PE", "Relative Bias & Dropout"],
        ["M1", "1_Baseline (Mốc đối chứng)", "Không GAT", "—", "Sau DenseNet", "Không"],
        ["M2", "2_Naive_GNN_PE_Before (Suy giảm)", "GAT chuẩn", "2 lớp / 8 head", "TRƯỚC GAT", "Không (dropout 0,1)"],
        ["M3", "3_Corrected_GNN_PE_After (Chính)", "GAT chuẩn", "2 lớp / 8 head", "SAU GAT", "Không (dropout 0,1)"],
        ["M4", "4_Coord_Aware_GAT_1L_4H (Mở rộng)", "Coord-Aware GAT", "1 lớp / 4 head", "SAU GAT", "9 hướng (dropout 0,2)"],
        ["M5", "5_Coord_Aware_GAT_2L_8H (Negative result)", "Coord-Aware GAT", "2 lớp / 8 head", "SAU GAT", "9 hướng (dropout 0,2)"],
    ]
    for r, row in enumerate(s8_rows):
        for c, val in enumerate(row):
            tbl_s8.cell(r, c).text = val
    _style_table(tbl_s8, [0.75, 3.65, 2.15, 1.75, 1.75, 2.18], font_size=11.5)
    for c in range(6):
        tbl_s8.cell(3, c).fill.solid()
        tbl_s8.cell(3, c).fill.fore_color.rgb = SOFT_BLUE

    _add_card(s8, 0.55, 5.42, 5.95, 1.45, fill=SOFT_GREEN, border=GREEN)
    _add_textbox(s8, 0.78, 5.55, 5.5, 0.35, "Đối chứng sạch nhất: M2 ↔ M3", font_size=13.5, bold=True, color=GREEN)
    _add_textbox(s8, 0.78, 5.92, 5.5, 0.85, "Giữ nguyên 2L/8H và GAT chuẩn, chỉ đổi vị trí 2D PE từ trước GAT (M2) sang sau GAT (M3) — cho phép đánh giá trực tiếp tác động thứ tự PE.", font_size=12, color=SLATE)

    _add_card(s8, 6.83, 5.42, 5.95, 1.45, fill=SOFT_AMBER, border=AMBER)
    _add_textbox(s8, 7.06, 5.55, 5.5, 0.35, "Lưu ý nhiễu biến ở M3→M4 và M4→M5", font_size=13.5, bold=True, color=AMBER)
    _add_textbox(s8, 7.06, 5.92, 5.5, 0.85, "M3→M4 đổi đồng thời 4 yếu tố (bias, 2L→1L, 8H→4H, dropout 0,1→0,2); M4→M5 đổi cùng lúc lớp & head. Chỉ kết luận ở cấp cấu hình.", font_size=12, color=SLATE)

    # =========================================================================
    # SLIDE 9: Training Protocol & Provenance
    # =========================================================================
    s9 = _add_slide(
        prs,
        "8. Giao thức huấn luyện & Hồ sơ kiểm toán (Provenance)",
        "Khóa tham số huấn luyện trên Kaggle 2×Tesla T4, suy luận beam search và lưu vết artifact JSON",
        9,
        "[05:50-06:30 | 40s] Nêu thông số train 2×T4, 100 epoch, Adadelta lr=1.0, dynamic batch max_size=320000, beam=10. "
        "Chỉ rõ provenance W&B/MLflow & lưu ý 1 seed + val=test 2014."
    )
    stages = [
        ("1. Huấn luyện", "2 × NVIDIA Tesla T4\nMixed Precision 16-bit\n100 epochs | Seed = 7\nAdadelta (lr = 1.0)"),
        ("2. Dynamic Batch", "Sắp xếp theo diện tích\nmax_size = 320.000\n≤ 8 ảnh / GPU (≤ 16 global)\nBidirectional + StructSim"),
        ("3. Checkpoint & Beam", "ModelCheckpoint theo\nval_ExpRate (mỗi 2 epoch)\nBeam search: beam = 10\nmax_len = 150, α = 1,0"),
        ("4. Lưu vết Provenance", "M1: W&B 8ivyzmlm\nM3: defiant-mole-974\nCommit, ckpt (.ckpt)\npred_YYYY.json & errors"),
    ]
    sx = 0.55
    for idx, (stitle, sbody) in enumerate(stages):
        _add_card(s9, sx, 1.4, 2.8, 2.55, fill=WHITE, border=BLUE)
        hdr = _add_card(s9, sx, 1.4, 2.8, 0.52, fill=NAVY, border=NAVY, rounded=False)
        _add_textbox(s9, sx + 0.08, 1.48, 2.64, 0.38, stitle, font_size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s9, sx + 0.12, 2.08, 2.56, 1.7, sbody, font_size=12, color=SLATE, align=PP_ALIGN.CENTER)
        if idx < 3:
            _add_textbox(s9, sx + 2.81, 2.42, 0.32, 0.45, "→", font_size=18, bold=True, color=AMBER, align=PP_ALIGN.CENTER)
        sx += 3.14

    _add_card(s9, 0.55, 4.25, 12.23, 2.55, fill=SOFT_BLUE, border=BORDER_GRAY)
    _add_textbox(s9, 0.8, 4.4, 11.7, 0.38, "Các chi tiết kỹ thuật đã kiểm toán đối chiếu mã nguồn", font_size=14, bold=True, color=NAVY)
    _add_bullets(s9, 0.8, 4.82, 11.7, 1.85, [
        ("LR Scheduler & Early Stopping:", "MultiStepLR có milestones [300, 350] > max_epochs=100 nên LR giữ 1,0 suốt 100 epoch; callback early stopping không bật (early_stopping: false là cờ của beam search)."),
        ("Profile Local vs Train:", "File config/crohme.yaml trên nhánh main đặt gpus: 1 cho chạy local/demo; các commit huấn luyện M1–M5 trên Kaggle đều dùng gpus: 2."),
        ("Kiểm toán số liệu:", "Mọi bảng ExpRate và MED trong đề án được tính lại trực tiếp từ tệp pred_YYYY.json (tổng 3.332 mẫu test mỗi mô hình)."),
    ], font_size=12.5, space_after=7)

    # =========================================================================
    # SLIDE 10: Quantitative Results (Native dual charts + exact frozen numbers)
    # =========================================================================
    s10 = _add_slide(
        prs,
        "9. Kết quả định lượng M1–M5: Baseline mạnh về ExpRate, GAT giảm MED",
        "Trung bình macro trên 3 tập CROHME (2014, 2016, 2019); M3 đứng đầu nhóm GAT về ExpRate",
        10,
        "[06:30-07:35 | 65s] Đọc đúng số: M1 ExpRate 50.10% (MED 2.10); M3 ExpRate 49.17% (nhất nhóm GAT, vượt M1 trên 2016 = 50.74%, "
        "tốt nhất <=2 = 77.98% & MED = 2.02 trên 2019); M4 MED macro thấp nhất 2.06."
    )
    # Left Chart: Macro ExpRate
    _add_card(s10, 0.55, 1.32, 5.95, 3.85, fill=WHITE, border=BORDER_GRAY)
    _add_textbox(s10, 0.75, 1.42, 5.55, 0.35, "ExpRate trung bình macro (%) — Cao hơn tốt hơn ↑", font_size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    c_exp = CategoryChartData()
    c_exp.categories = ["M1", "M2", "M3 (Chính)", "M4", "M5"]
    c_exp.add_series("ExpRate (%)", (50.10, 47.84, 49.17, 48.98, 43.35))
    ch_exp = s10.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.75), Inches(1.82), Inches(5.55), Inches(3.2), c_exp).chart
    ch_exp.has_legend = False
    ch_exp.value_axis.minimum_scale = 35.0
    ch_exp.value_axis.maximum_scale = 55.0
    ch_exp.plots[0].has_data_labels = True
    ch_exp.plots[0].data_labels.number_format = "0.00"
    for idx, clr in enumerate([NAVY, MUTED, BLUE, TEAL, RED]):
        pt = ch_exp.series[0].points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = clr

    # Right Chart: Macro MED
    _add_card(s10, 6.83, 1.32, 5.95, 3.85, fill=WHITE, border=BORDER_GRAY)
    _add_textbox(s10, 7.03, 1.42, 5.55, 0.35, "Mean Edit Distance (MED) macro — Thấp hơn tốt hơn ↓", font_size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    c_med = CategoryChartData()
    c_med.categories = ["M1", "M2", "M3 (Chính)", "M4", "M5"]
    c_med.add_series("MED", (2.10, 2.21, 2.14, 2.06, 2.65))
    ch_med = s10.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(7.03), Inches(1.82), Inches(5.55), Inches(3.2), c_med).chart
    ch_med.has_legend = False
    ch_med.value_axis.minimum_scale = 1.6
    ch_med.value_axis.maximum_scale = 2.9
    ch_med.plots[0].has_data_labels = True
    ch_med.plots[0].data_labels.number_format = "0.00"
    for idx, clr in enumerate([NAVY, MUTED, BLUE, GREEN, RED]):
        pt = ch_med.series[0].points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = clr

    _add_card(s10, 0.55, 5.35, 12.23, 1.52, fill=SOFT_BLUE, border=BLUE)
    _add_bullets(s10, 0.8, 5.48, 11.7, 1.25, [
        ("Kết quả theo từng năm CROHME:", "2014: M1 dẫn đầu ExpRate (51,12%), M4 tốt nhất MED (1,98) | 2016: M3 đạt ExpRate cao nhất (50,74% vs M1 50,65%) | 2019: M3 dẫn đầu ExpRate ≤ 2 (77,98%) và MED (2,02)."),
        ("Kết luận thận trọng:", "M1 giữ ExpRate macro cao nhất (50,10%); M3 là cấu hình GAT tốt nhất theo ExpRate (49,17%); M4 đạt MED macro tốt nhất (2,06). Không có mô hình thắng tuyệt đối mọi chỉ số."),
    ], font_size=12, space_after=6)

    # =========================================================================
    # SLIDE 11: PE Order (M2 vs M3) & M5 Negative Result (FIXED wording)
    # =========================================================================
    s11 = _add_slide(
        prs,
        "10. Vị trí Positional Encoding quyết định hiệu quả (M2 vs M3) & Kết quả âm M5",
        "Đặt 2D PE sau GAT giúp tách tổng hợp thị giác khỏi tọa độ tuyệt đối, phục hồi +1,33 điểm phần trăm",
        11,
        "[07:35-08:25 | 50s] Nhấn mạnh cặp M2–M3: M2 tụt xuống 47.84% do trộn nhòe tọa độ; M3 phục hồi +1.33 đpt lên 49.17% và giảm MED xuống 2.14. "
        "Nêu giả thuyết về M5 tụt còn 43.35%."
    )
    # M2 box
    _add_card(s11, 0.55, 1.35, 5.95, 3.65, fill=SOFT_RED, border=RED)
    _add_textbox(s11, 0.8, 1.48, 5.45, 0.4, "M2: PE đặt TRƯỚC GAT — ExpRate 47,84% | MED 2,21", font_size=14, bold=True, color=RED)
    _add_textbox(s11, 0.8, 2.02, 5.45, 0.58, "[Feature F] + [2D PE]  →  [GAT 2L/8H]  →  [Decoder]", font_size=13, bold=True, color=SLATE, align=PP_ALIGN.CENTER, font_name=MONO_FONT)
    _add_bullets(s11, 0.8, 2.75, 5.45, 2.0, [
        ("Giả thuyết nhòe tọa độ (PE blurring):", "Message passing lấy tổng có trọng số giữa các nút làm thông tin vị trí tuyệt đối bị trộn lẫn."),
        ("Suy giảm so với M1:", "Giảm 2,26 điểm phần trăm ExpRate và tăng +0,11 MED so với Baseline."),
    ], font_size=12.5, space_after=8)

    # M3 box
    _add_card(s11, 6.83, 1.35, 5.95, 3.65, fill=SOFT_GREEN, border=GREEN)
    _add_textbox(s11, 7.08, 1.48, 5.45, 0.4, "M3: PE đặt SAU GAT — ExpRate 49,17% | MED 2,14", font_size=14, bold=True, color=GREEN)
    _add_textbox(s11, 7.08, 2.02, 5.45, 0.58, "[Feature F]  →  [GAT + LN]  →  + [2D PE]  →  [Decoder]", font_size=13, bold=True, color=SLATE, align=PP_ALIGN.CENTER, font_name=MONO_FONT)
    _add_bullets(s11, 7.08, 2.75, 5.45, 2.0, [
        ("Tách bạch nội dung và tọa độ:", "GAT chỉ làm giàu đặc trưng thị giác; 2D PE được cộng sắc nét ngay trước Transformer Decoder."),
        ("Cải thiện sạch so với M2:", "Tăng +1,33 điểm phần trăm ExpRate và giảm 0,07 MED trong cùng 1 seed."),
    ], font_size=12.5, space_after=8)

    # M5 box
    _add_card(s11, 0.55, 5.22, 12.23, 1.62, fill=SOFT_AMBER, border=AMBER)
    _add_textbox(s11, 0.8, 5.34, 11.7, 0.35, "Kết quả âm (Negative Result) ở M5: Scale-up Coord-Aware 1L/4H → 2L/8H", font_size=14, bold=True, color=AMBER)
    _add_textbox(
        s11, 0.8, 5.74, 11.7, 0.98,
        "Từ M4 (48,98%, MED 2,06) sang M5 (43,35%, MED 2,65), ExpRate giảm 5,63 điểm phần trăm. Giả thuyết kỹ thuật: xếp chồng 2 lớp GAT có relative bias cộng trước LeakyReLU với 8 head dễ gây làm trơn đặc trưng quá mức (over-smoothing) hoặc khó tối ưu trong 100 epoch; cần ablation tách riêng lớp và head.",
        font_size=12.5, color=SLATE
    )

    # =========================================================================
    # SLIDE 12: Error Analysis M3-2019 (FIXED 'Hơn một nửa' & 'edit = 1')
    # =========================================================================
    s12 = _add_slide(
        prs,
        "11. Phân tích 625 mẫu lỗi của M3 trên CROHME 2019: Hơn một nửa sai nhẹ (d ≤ 2)",
        "Kiểm tra artifact errors_2019.json cho thấy M3 bảo toàn khung cấu trúc tốt dù chưa khớp 100%",
        12,
        "[08:25-09:15 | 50s] Nêu 625 lỗi: 239 edit=1 (38.2%) + 122 edit=2 (19.5%) = 57.8% sai <=2 edit. "
        "MED riêng nhóm sai trên 2019 là 3.88 (thấp hơn 4.29 ở 2014 và 4.45 ở 2016). Dẫn ví dụ thật."
    )
    _add_card(s12, 0.55, 1.35, 5.65, 5.45, fill=WHITE, border=BORDER_GRAY)
    _add_textbox(s12, 0.78, 1.5, 5.2, 0.4, "Phân bố 625 mẫu sai của M3 trên CROHME 2019", font_size=14, bold=True, color=NAVY)
    c_err = CategoryChartData()
    c_err.categories = ["edit = 1 (239 mẫu | 38,2%)", "edit = 2 (122 mẫu | 19,5%)", "edit ≥ 3 (264 mẫu | 42,2%)"]
    c_err.add_series("Số mẫu lỗi", (239, 122, 264))
    ch_err = s12.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.75), Inches(2.0), Inches(5.25), Inches(2.7), c_err).chart
    ch_err.has_legend = False
    ch_err.plots[0].has_data_labels = True
    for idx, clr in enumerate([GREEN, BLUE, AMBER]):
        pt = ch_err.series[0].points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = clr

    _add_card(s12, 0.78, 4.92, 5.2, 1.65, fill=SOFT_BLUE, border=BLUE)
    _add_textbox(
        s12, 0.95, 5.05, 4.85, 1.4,
        "• 57,8% mẫu lỗi (361/625) chỉ lệch ≤ 2 edit (1–2 token).\n"
        "• MED tính riêng trên các mẫu sai: 3,88 (2019) < 4,29 (2014) < 4,45 (2016) — chứng tỏ lỗi trên 2019 nhẹ hơn.",
        font_size=12.5, color=SLATE
    )

    _add_card(s12, 6.45, 1.35, 6.33, 5.45, fill=WHITE, border=BORDER_GRAY)
    _add_textbox(s12, 6.7, 1.5, 5.85, 0.4, "3 nhóm lỗi định tính từ errors_2019.json", font_size=14.5, bold=True, color=NAVY)
    _add_bullets(s12, 6.7, 2.02, 5.85, 3.0, [
        ("1. Nhầm hình dạng ký hiệu gần nhau:", "Chữ hoa/thường (F/f), g/y, m/n. Ví dụ thật: dự đoán '\\Delta A' thay vì 'A A' (edit = 1); '\\sqrt{-H}' thay vì '\\sqrt{-M}' (edit = 1)."),
        ("2. Lỗi quan hệ không gian:", "Thiếu/thừa chỉ số dưới, số mũ, dấu căn, cặp ngoặc (ví dụ x_{y+t} thay vì x y t)."),
        ("3. Lỗi lan truyền chuỗi dài:", "Một sai lệch cấu trúc ban đầu kéo theo nhiều token sai phía sau."),
    ], font_size=12.5, space_after=10)

    _add_card(s12, 6.7, 5.15, 5.85, 1.42, fill=SOFT_GREEN, border=GREEN)
    _add_textbox(
        s12, 6.9, 5.28, 5.45, 1.15,
        "Ý nghĩa ứng dụng thực tế: Khi làm trợ lý nhập liệu LaTeX có người hậu kiểm, sửa 1 lỗi nhỏ (edit = 1) trên công thức giữ đúng cấu trúc nhanh hơn rất nhiều so với gõ lại từ đầu.",
        font_size=12.5, bold=False, color=SLATE
    )

    # =========================================================================
    # SLIDE 13: Contributions (FIXED natural Vietnamese wording)
    # =========================================================================
    s13 = _add_slide(
        prs,
        "12. Tổng kết bốn đóng góp chính của đề án",
        "Đóng góp đồng thời ở góc độ kiến trúc tích hợp, bằng chứng đối chứng, đánh giá đa chiều và kiểm toán",
        13,
        "[09:15-09:50 | 35s] Tóm lược 4 đóng góp rõ ràng, khiêm tốn và đúng phạm vi chứng minh được."
    )
    contribs = [
        ("1. Kiến trúc Feature-Grid GAT", "Tích hợp thành công GAT vào feature map DenseNet trên lân cận 8 hướng, tối ưu end-to-end không cần bounding box hay nhãn SLG, kèm ứng dụng demo Expression Page Explorer.", BLUE),
        ("2. Bằng chứng thứ tự PE (M2–M3)", "Thiết kế đối chứng M2–M3 chỉ ra message passing trên đặc trưng thị giác trước khi cộng 2D PE giúp phục hồi +1,33 điểm phần trăm ExpRate so với đặt PE trước GAT.", TEAL),
        ("3. Đánh giá đa metric & Phân tích lỗi", "Báo cáo song song ExpRate, ExpRate ≤ 1, ≤ 2 và MED trên 3 tập CROHME; giải thích sự khác biệt giữa Exact Match và độ lệch cấu trúc từ artifact lỗi.", NAVY),
        ("4. Quy trình thực nghiệm minh bạch", "Thiết lập hồ sơ dấu vết Provenance đầy đủ (commit, run ID, checkpoint, pred_*.json), tính lại toàn bộ số liệu và báo cáo trung thực cả negative results (M2, M5).", AMBER),
    ]
    for (ct, cd, ccol), (lx, ty) in zip(contribs, [(0.55, 1.4), (6.8, 1.4), (0.55, 4.2), (6.8, 4.2)]):
        _add_card(s13, lx, ty, 5.95, 2.5, fill=WHITE, border=ccol)
        _add_textbox(s13, lx + 0.25, ty + 0.25, 5.45, 0.42, ct, font_size=15, bold=True, color=ccol)
        _add_textbox(s13, lx + 0.25, ty + 0.82, 5.45, 1.45, cd, font_size=13, color=SLATE)

    # =========================================================================
    # SLIDE 14: Limitations
    # =========================================================================
    s14 = _add_slide(
        prs,
        "13. Hạn chế của nghiên cứu (Công bố minh bạch)",
        "Tự đánh giá các giới hạn phương pháp luận để xác định đúng phạm vi kết luận của đề án",
        14,
        "[09:50-10:35 | 45s] Chủ động thừa nhận 3 hạn chế — điều này giúp Hội đồng đánh giá cao tính liêm chính khoa học."
    )
    lims = [
        ("Hạn chế 1 — Chỉ có một seed (seed = 7)", "Do giới hạn tài nguyên GPU trên Kaggle, mỗi cấu hình mới chạy 1 lần. Các chênh lệch nhỏ như 0,09 điểm % giữa M3 và M1 trên CROHME 2016 chưa có khoảng tin cậy và không khẳng định ý nghĩa thống kê.", RED),
        ("Hạn chế 2 — Nhiễu biến ở M4 và M5 (Confounding)", "Từ M3 sang M4 thay đổi đồng thời 4 yếu tố (relative bias, 2L→1L, 8H→4H, dropout 0,1→0,2); từ M4 sang M5 đổi cả lớp và head. Do đó chưa tách được tác động đơn lẻ của relative bias.", AMBER),
        ("Hạn chế 3 — Selection Bias trên tập CROHME 2014", "Do kế thừa HMEDatamodule gán test_folder='2014' cho cả val_dataset và test_dataset, riêng tập 2014 có nguy cơ thiên lệch chọn checkpoint; tuy nhiên 2016 và 2019 hoàn toàn độc lập.", BLUE),
        ("Hạn chế 4 — Chi phí O(N²) & Thiếu phân loại lỗi tự động", "Cài đặt GAT vật hóa tensor attention dày [B, K, N, N] (chưa tận dụng thưa); phân tích lỗi mới dừng ở thống kê khoảng cách edit và ví dụ định tính từ errors_2019.json.", NAVY),
    ]
    for i, (lt, ld, lc) in enumerate(lims):
        y = 1.38 + i * 1.38
        _add_card(s14, 0.55, y, 12.23, 1.22, fill=WHITE, border=BORDER_GRAY)
        strip = _add_card(s14, 0.55, y, 0.16, 1.22, fill=lc, border=lc, rounded=False)
        _add_textbox(s14, 0.88, y + 0.1, 11.7, 0.35, lt, font_size=14, bold=True, color=lc)
        _add_textbox(s14, 0.88, y + 0.48, 11.7, 0.68, ld, font_size=12.5, color=SLATE)

    # =========================================================================
    # SLIDE 15: Future Work Roadmap (FIXED typo 'tối ưu hóa hậu xử lý')
    # =========================================================================
    s15 = _add_slide(
        prs,
        "14. Hướng phát triển: Ưu tiên độ tin cậy trước độ phức tạp mô hình",
        "Lộ trình 4 giai đoạn khắc phục triệt để các giới hạn thực nghiệm và tối ưu hiệu năng",
        15,
        "[10:35-11:30 | 55s] Trình bày lộ trình 4 giai đoạn, kết thúc bằng lời cảm ơn Hội đồng (nếu có demo 90s thì chuyển sang demo)."
    )
    steps = [
        ("Giai đoạn 1", "Giao thức & Đa seed", "Tách validation độc lập từ 8.836 mẫu train; giữ nguyên test 2014/2016/2019; chạy ≥ 3–5 seed báo cáo mean ± SD và paired bootstrap CI.", NAVY),
        ("Giai đoạn 2", "Ablation một biến chuẩn", "Giữ nguyên cấu hình M3 (2L/8H) hoặc 1L/4H, chỉ bật/tắt riêng relative bias để kiểm chứng nguyên nhân giảm MED.", BLUE),
        ("Giai đoạn 3", "Sparse GAT & Đồ thị đa tỉ lệ", "Chuyển sang sparse edge_index đưa bộ nhớ về tuyến tính O(BKN); thử nghiệm top-K lân cận hoặc cạnh kết nối vùng xa.", TEAL),
        ("Giai đoạn 4", "Phân tích lỗi & Hậu xử lý", "Gán nhãn lỗi định lượng (ký hiệu, cấu trúc, ngoặc); tích hợp loss nhạy cấu trúc và mô-đun tối ưu hóa hậu xử lý cú pháp LaTeX.", AMBER),
    ]
    rx = 0.55
    for idx, (gp, gt, gd, gc) in enumerate(steps):
        _add_card(s15, rx, 1.5, 2.8, 3.65, fill=WHITE, border=gc)
        _add_card(s15, rx, 1.5, 2.8, 0.62, fill=gc, border=gc, rounded=False)
        _add_textbox(s15, rx + 0.1, 1.6, 2.6, 0.42, gp, font_size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s15, rx + 0.12, 2.28, 2.56, 0.55, gt, font_size=13.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        _add_textbox(s15, rx + 0.14, 2.92, 2.52, 2.05, gd, font_size=12.5, color=SLATE)
        if idx < 3:
            _add_textbox(s15, rx + 2.81, 3.05, 0.32, 0.45, "→", font_size=20, bold=True, color=AMBER, align=PP_ALIGN.CENTER)
        rx += 3.14

    _add_card(s15, 0.55, 5.45, 12.23, 1.38, fill=NAVY, border=NAVY)
    _add_textbox(
        s15, 0.85, 5.62, 11.6, 0.45,
        "Phần trình bày đề án xin được khép lại — Kính mời Quý Thầy Cô đặt câu hỏi!",
        font_size=16, bold=True, color=RGBColor(253, 230, 138), align=PP_ALIGN.CENTER
    )
    _add_textbox(
        s15, 0.85, 6.12, 11.6, 0.5,
        "Sẵn sàng trình diễn Demo trực tiếp Expression Page Explorer (M3/M4 trên DataDemo/) hoặc mở mã nguồn đối chiếu.",
        font_size=12.5, color=WHITE, align=PP_ALIGN.CENTER
    )

    # =========================================================================
    # SLIDE 16: Hidden Q&A Backup Slide (show="0", FIXED Q1 & edit = 1)
    # =========================================================================
    s16 = _add_slide(
        prs,
        "Phụ lục Q&A: Giải đáp nhanh các câu hỏi trọng tâm từ Hội đồng",
        "Slide ẩn dùng dự phòng khi trả lời phản biện — khớp hoàn toàn DeAn.pdf & RESULTS_FREEZE.md",
        16,
        "[SLIDE ẨN — Chỉ nhảy tới khi Hội đồng hỏi sâu về M1 vs M3, Selection Bias 2014, M4 confounding hoặc lý do dùng MED]."
    )
    s16._element.set("show", "0")
    qa_pairs = [
        ("Q1. Tại sao M3 không thắng M1 về ExpRate trung bình?",
         "M1 kế thừa trọn vẹn TAMER (50,10%). GAT truyền tin cục bộ trên lưới giúp M3 phục hồi +1,33 đpt so với M2, vượt M1 trên 2016 (50,74%) và giảm MED trên tập 2019 (2,02 vs 2,14), còn M4 đạt MED macro thấp nhất (2,06 vs 2,10). Tuy nhiên M3 MED macro (2,14) vẫn cao hơn M1 (2,10) và phụ thuộc xa vẫn dựa vào cross-attention."),
        ("Q2. Dùng 2014 làm val/test có làm mất giá trị kết quả?",
         "Có nguy cơ selection bias trên riêng tập 2014 (kế thừa từ HMEDatamodule gốc). Tuy nhiên, CROHME 2016 (1.147 mẫu) và CROHME 2019 (1.199 mẫu) hoàn toàn không tham gia chọn checkpoint nên vẫn phản ánh đánh giá độc lập."),
        ("Q3. Có quy kết M4 giảm MED nhờ Relative Bias không?",
         "Không quy kết nhân quả đơn lẻ vì M3→M4 đổi đồng thời 4 yếu tố (relative bias, 2L→1L, 8H→4H, dropout 0,2). Đề án chỉ ghi nhận đây là kết quả ở cấp cấu hình và đề xuất ablation 1 biến ở hướng phát triển."),
        ("Q4. Vì sao coi trọng MED và ExpRate ≤ 2 ngang ExpRate?",
         "ExpRate tính nhị phân (sai 1 token = 0 điểm). Trong trợ lý nhập liệu có người hậu kiểm, sửa 1 lỗi nhỏ (edit = 1) trên công thức giữ đúng cấu trúc nhanh hơn nhiều so với gõ lại từ đầu; gần 77% mẫu nằm trong ngưỡng ≤ 2 edit."),
    ]
    for idx, (qq, qa) in enumerate(qa_pairs):
        y = 1.32 + idx * 1.4
        _add_card(s16, 0.55, y, 12.23, 1.25, fill=WHITE, border=BORDER_GRAY)
        _add_textbox(s16, 0.78, y + 0.08, 11.75, 0.34, qq, font_size=13, bold=True, color=NAVY)
        _add_textbox(s16, 0.78, y + 0.44, 11.75, 0.75, qa, font_size=11.8, color=SLATE)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
