"""Keynote-grade 25-slide (+1 hidden Q&A appendix) PPTX builder following CapNhat.txt polish."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from pptx_animations import (
    add_fade_entrance_animations,
    add_slide_transition,
    group_ids,
)

ASSETS_DIR = Path(__file__).resolve().parents[1] / "Slide_Trinh_Chieu" / "assets"
MOTION_DIR = ASSETS_DIR / "motion"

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


def _notes(time_range: str, clicks: str, script: str, cue: str) -> str:
    return (
        f"⏱ {time_range}  |  🖱 Nhịp bấm: {clicks}\n"
        f"🎤 LỜI NÓI GỢI Ý:\n{script}\n"
        f"🎯 CHUYỂN SLIDE / GHI NHỚ: {cue}"
    )


def _rect(slide, x, y, w, h, fill, border=None, rounded=False, adj=0.06, line_pt=1.2):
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
        sh.line.width = Pt(line_pt)
    return sh


def _text(
    slide,
    x,
    y,
    w,
    h,
    txt,
    size=14,
    bold=False,
    color=SLATE,
    align=PP_ALIGN.LEFT,
    font=FONT_NAME,
    valign=MSO_ANCHOR.TOP,
    line_spacing=1.18,
    margin_lr=0.06,
    margin_tb=0.03,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = txt
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def _bullets(
    slide,
    x,
    y,
    w,
    h,
    items: Sequence[Tuple[str, str]],
    size=13.5,
    space_after=8,
    line_spacing=1.18,
    lead_color=NAVY,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if lead:
            r1 = p.add_run()
            r1.text = "• " + lead + " "
            r1.font.name = FONT_NAME
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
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
        _rect(slide, px - 0.04, py - 0.04, nw + 0.08, nh + 0.08, WHITE, BORDER, rounded=True, adj=0.02, line_pt=1.0)
    return slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(nw), height=Inches(nh))


def _add_video_fit(
    slide,
    video_path: Path,
    poster_path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    pad_border: bool = False,
):
    with Image.open(poster_path) as im:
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
        _rect(slide, px - 0.04, py - 0.04, nw + 0.08, nh + 0.08, WHITE, BORDER, rounded=True, adj=0.02, line_pt=1.0)
    return slide.shapes.add_movie(
        str(video_path),
        Inches(px),
        Inches(py),
        width=Inches(nw),
        height=Inches(nh),
        poster_frame_image=str(poster_path),
        mime_type="video/mp4",
    )


def _style_table(table, widths: Sequence[float], fs=12.5, highlight_row: int | None = None, pad_tb=0.06, pad_lr=0.08):
    for i, w in enumerate(widths):
        table.columns[i].width = Inches(w)
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(pad_lr)
            cell.margin_right = Inches(pad_lr)
            cell.margin_top = Inches(pad_tb)
            cell.margin_bottom = Inches(pad_tb)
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
                    run.font.bold = (
                        r_idx == 0
                        or c_idx == 0
                        or (highlight_row is not None and r_idx == highlight_row)
                    )
                    run.font.color.rgb = WHITE if r_idx == 0 else SLATE


def _content_slide(prs, section_tag: str, title: str, subtitle: str, num: int, notes: str, total=28):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _rect(s, 0, 0, 13.333, 7.5, BG)
    _rect(s, 0, 0, 13.333, 0.08, NAVY)
    _rect(s, 0.50, 0.19, 2.02, 0.30, SOFT_BLUE, BLUE, rounded=True, adj=0.35, line_pt=1.0)
    _text(
        s, 0.50, 0.19, 2.02, 0.30, section_tag,
        size=9.5, bold=True, color=BLUE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.04, margin_tb=0.0,
    )
    _text(
        s, 2.66, 0.13, 10.17, 0.44, title,
        size=21.0, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.04, margin_tb=0.0,
    )
    _text(
        s, 0.50, 0.56, 12.33, 0.30, subtitle,
        size=12.4, color=MUTED, valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.02, margin_tb=0.0,
    )
    _rect(s, 0.50, 0.92, 12.33, 0.018, BORDER)
    _rect(s, 0.50, 7.08, 12.33, 0.012, BORDER)
    _text(
        s, 0.50, 7.13, 10.4, 0.28,
        "Phan Hoàng Khải (2531308)  |  Đề án Thạc sĩ KHMT — HCMUTE 2026  |  CNN–GNN cho HMER",
        size=9.5, color=MUTED, margin_lr=0.0, margin_tb=0.0,
    )
    label = f"{num} / {total}" if num <= total else "Phụ lục Q&A"
    _text(
        s, 11.4, 7.13, 1.43, 0.28, label,
        size=9.5, bold=True, color=NAVY, align=PP_ALIGN.RIGHT, margin_lr=0.0, margin_tb=0.0,
    )
    s.notes_slide.notes_text_frame.text = notes
    add_slide_transition(s, kind="fade", speed="med")
    return s


def _section_divider(prs, part_no: str, title: str, subtitle: str, bullets: str, num: int, notes: str):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _rect(s, 0, 0, 13.333, 7.5, NAVY)
    _rect(s, 0, 0, 0.28, 7.5, AMBER)
    card = _rect(s, 8.75, 1.30, 4.00, 4.90, NAVY_MID, CYAN, rounded=True, adj=0.05, line_pt=1.5)
    t_no = _text(s, 8.95, 1.85, 3.60, 1.65, part_no, size=94, bold=True, color=RGBColor(96, 175, 232), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    t_bl = _text(s, 9.05, 3.70, 3.40, 2.05, bullets, size=14.5, color=RGBColor(241, 245, 249), align=PP_ALIGN.CENTER, line_spacing=1.35)
    _text(s, 0.88, 1.95, 7.45, 0.44, f"PHẦN {part_no}  |  BẢO VỆ ĐỀ ÁN THẠC SĨ", size=14, bold=True, color=GOLD_TEXT)
    _text(s, 0.88, 2.50, 7.45, 1.80, title, size=36, bold=True, color=WHITE, line_spacing=1.12)
    _text(s, 0.88, 4.45, 7.35, 1.00, subtitle, size=16.5, color=RGBColor(203, 213, 225), line_spacing=1.25)
    _text(s, 11.4, 7.06, 1.43, 0.28, f"{num} / 28", size=10, bold=True, color=RGBColor(148, 163, 184), align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    add_slide_transition(s, kind="push", speed="med")
    add_fade_entrance_animations(s, [group_ids(card, t_no, t_bl)])
    return s


def build_pptx(output_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    def _pic(name: str) -> Path:
        return ASSETS_DIR / name

    def _vid(name: str) -> Path:
        return MOTION_DIR / name

    # =========================================================================
    # SLIDE 1: Hero Cover (Bespoke cover + live 60 FPS GNN panel + HCMUTE Logo)
    # =========================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    s1.shapes.add_picture(str(_pic("img_01_cover_bg.jpg")), Inches(0), Inches(0), width=Inches(13.333), height=Inches(7.5))
    s1.shapes.add_picture(str(_pic("cover_scrim_left.png")), Inches(0), Inches(0), width=Inches(13.333), height=Inches(7.5))
    v1 = s1.shapes.add_movie(
        str(_vid("vid_01_cover_right.mp4")),
        Inches(8.85), Inches(0.0), width=Inches(4.483), height=Inches(7.5),
        poster_frame_image=str(_vid("poster_01_cover_right.jpg")),
        mime_type="video/mp4",
    )
    _rect(s1, 0, 0, 0.24, 7.5, AMBER)
    _rect(s1, 0.72, 0.50, 1.00, 1.00, WHITE, CYAN, rounded=True, adj=0.5, line_pt=1.5)
    _add_pic_fit(s1, _pic("logo_hcmute.png"), 0.81, 0.59, 0.82, 0.82)
    _text(s1, 1.92, 0.58, 6.76, 0.44, "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH (HCMUTE)", size=13.2, bold=True, color=RGBColor(186, 230, 253))
    _text(s1, 1.92, 1.00, 6.76, 0.34, "VIỆN SAU ĐẠI HỌC  •  NGÀNH KHOA HỌC MÁY TÍNH (8480101)", size=12.0, bold=True, color=GOLD_TEXT)
    _text(s1, 0.72, 1.88, 7.95, 1.90, "NGHIÊN CỨU MÔ HÌNH LAI\nCNN–GNN TRONG NHẬN DẠNG\nBIỂU THỨC TOÁN HỌC VIẾT TAY", size=30.5, bold=True, color=WHITE, line_spacing=1.12)
    _text(s1, 0.72, 3.88, 7.9, 0.56, "Research on a Hybrid CNN-GNN Model for Handwritten Mathematical Expression Recognition", size=14.5, color=RGBColor(203, 213, 225))
    s1_box = _rect(s1, 0.72, 4.70, 7.95, 1.92, NAVY_MID, CYAN, rounded=True, adj=0.05, line_pt=1.5)
    s1_l = _text(
        s1, 1.02, 4.94, 3.78, 1.48,
        "Học viên:  Phan Hoàng Khải\nMã HV:  2531308 (KMT25A)\nQĐ giao đề tài:  1174/QĐ-ĐHCNKT",
        size=14, color=WHITE, line_spacing=1.45,
    )
    s1_r = _text(
        s1, 4.92, 4.94, 3.55, 1.48,
        "GVHD:  TS. Bùi Mạnh Quân\nĐợt bảo vệ:  Đợt 4 / 2026\nNgày:  08:00 Thứ Ba, 22/12/2026",
        size=14, color=WHITE, line_spacing=1.45,
    )
    s1.notes_slide.notes_text_frame.text = _notes(
        "[00:00–00:20 | 20s]",
        "Click 1 hiện hộp thông tin học viên & GVHD.",
        "Kính thưa Chủ tịch Hội đồng và Quý Thầy Cô. Em là Phan Hoàng Khải, mã học viên 2531308, lớp KMT25A. "
        "Hôm nay em xin phép trình bày đề án Thạc sĩ ngành Khoa học máy tính: Nghiên cứu mô hình lai CNN–GNN trong nhận dạng biểu thức toán học viết tay, "
        "dưới sự hướng dẫn của Tiến sĩ Bùi Mạnh Quân.",
        "Chuyển nhanh sang tóm tắt 5 kết quả chính của đề án."
    )
    add_slide_transition(s1, kind="fade", speed="med")
    add_fade_entrance_animations(s1, [group_ids(s1_box, s1_l, s1_r)], autoplay_video_spids=[v1.shape_id])

    # =========================================================================
    # SLIDE 2: Tóm tắt 5 kết quả chính của đề án (khiêm tốn, khách quan, dễ nhớ)
    # =========================================================================
    s2 = _content_slide(
        prs, "TÓM TẮT KẾT QUẢ", "Tóm tắt 5 kết quả chính của đề án",
        "Từ thiết kế mô hình CNN–GAT, thực nghiệm trên dữ liệu CROHME đến ứng dụng hỗ trợ gõ LaTeX",
        2,
        _notes(
            "[00:20–00:45 | 25s]",
            "5 click mượt — điểm lướt nhanh 5 giây/thẻ, không sa đà.",
            "Trước khi đi vào chi tiết, em xin tóm tắt 5 kết quả chính đạt được trong ngân sách thực nghiệm đồng nhất 100 epoch: "
            "(1) Xây dựng trọn bộ 5 cấu hình M1–M5 trên 12.168 mẫu ảnh viết tay thật; "
            "(2) Phát hiện nguyên tắc đặt mã hóa vị trí 2D sau GAT giúp phục hồi +1,33% (M2 → M3); "
            "(3) M3 đạt kết quả tốt nhất trong nhóm có GAT và ổn định trên các tập kiểm thử độc lập; "
            "(4) M4 đạt khoảng cách chỉnh sửa thấp nhất trung bình 3 năm (MED 2,06), hỗ trợ sửa tay nhanh; "
            "(5) Xây dựng ứng dụng chạy thực tế từ ảnh chụp trang giấy.",
            "Lưu ý giọng văn khiêm tốn, khách quan — lướt nhanh sang lộ trình trình bày."
        ),
    )
    top_cards = [
        ("01", "5 Cấu hình M1–M5", "Xây dựng trọn quy trình CNN–GAT\ntrên 12.168 mẫu ảnh viết tay thật", NAVY, WHITE),
        ("02", "+1,33 điểm %", "Đặt tọa độ 2D sau GAT (M2 → M3)\nphục hồi độ chính xác rõ rệt", BLUE, SOFT_BLUE),
        ("03", "Nhất nhóm có GAT", "M3 hoạt động tốt nhất nhóm GAT,\nổn định trên tập kiểm thử độc lập", TEAL, WHITE),
    ]
    bot_cards = [
        ("04", "Giảm công sửa tay (MED 2,06)", "M4 đạt khoảng cách chỉnh sửa thấp nhất trung bình 3 năm\nGiúp người dùng sửa nhanh khi công thức chưa khớp 100%", GREEN, SOFT_GREEN),
        ("05", "Ứng dụng chạy thực tế", "Công cụ Expression Page Explorer chạy trực tiếp mô hình đã huấn luyện\nLưu trữ đầy đủ kết quả đối chứng để kiểm tra lại", AMBER, SOFT_AMBER),
    ]
    s2_groups = []
    cx = 0.50
    for badge, hero, desc, col, bg_col in top_cards:
        sh_card = _rect(s2, cx, 1.38, 3.91, 2.40, bg_col, col, rounded=True, adj=0.06, line_pt=1.8)
        sh_bar = _rect(s2, cx, 1.38, 3.91, 0.14, col, col)
        sh_bg = _rect(s2, cx + 1.64, 1.68, 0.62, 0.38, col, col, rounded=True, adj=0.25)
        sh_no = _text(s2, cx + 1.64, 1.68, 0.62, 0.38, badge, size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0)
        sh_hero = _text(s2, cx + 0.16, 2.16, 3.59, 0.62, hero, size=25.0, bold=True, color=col, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        sh_desc = _text(s2, cx + 0.16, 2.86, 3.59, 0.78, desc, size=14.4, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.26)
        s2_groups.append(group_ids(sh_card, sh_bar, sh_bg, sh_no, sh_hero, sh_desc))
        cx += 4.21

    bx = 0.62
    for badge, hero, desc, col, bg_col in bot_cards:
        sh_card = _rect(s2, bx, 4.14, 5.86, 2.40, bg_col, col, rounded=True, adj=0.06, line_pt=1.8)
        sh_bar = _rect(s2, bx, 4.14, 5.86, 0.14, col, col)
        sh_bg = _rect(s2, bx + 2.62, 4.44, 0.62, 0.38, col, col, rounded=True, adj=0.25)
        sh_no = _text(s2, bx + 2.62, 4.44, 0.62, 0.38, badge, size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0)
        sh_hero = _text(s2, bx + 0.22, 4.92, 5.42, 0.60, hero, size=24.5, bold=True, color=col, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        sh_desc = _text(s2, bx + 0.22, 5.60, 5.42, 0.80, desc, size=14.4, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.26)
        s2_groups.append(group_ids(sh_card, sh_bar, sh_bg, sh_no, sh_hero, sh_desc))
        bx += 6.23
    add_fade_entrance_animations(s2, s2_groups)

    # =========================================================================
    # SLIDE 3: Lộ trình trình bày (5 phần — Việt hóa dễ theo dõi)
    # =========================================================================
    s3 = _content_slide(
        prs, "LỘ TRÌNH TRÌNH BÀY", "5 Phần trọng tâm trong 12 phút báo cáo",
        "Từ bài toán 2D → Kiến trúc đề xuất → Dữ liệu & Thử nghiệm → Kết quả & Demo → Kết luận",
        3,
        _notes(
            "[00:45–00:55 | 10s]",
            "2 click nhanh: Phần 01–03, rồi Phần 04–05.",
            "Bài trình bày gồm 5 phần ngắn gọn; em sẽ đi nhanh các phần mở đầu và chuyển tiếp để dành trọng tâm cho cơ chế dịch ảnh sang LaTeX (Slide 9), đồ thị lưới & tọa độ 2D (Slide 11–12), và phần kết quả, đối chiếu bài báo gốc, demo (Slide 20–26).",
            "Vào ngay Phần 1: thách thức của bài toán HMER."
        ),
    )
    agenda = [
        ("01", "Bài toán &\nMục tiêu", "Slide 4–6\n~1m 10s", "Thách thức 2D\nHướng tiếp cận\n4 câu hỏi nghiên cứu", BLUE),
        ("02", "Kiến trúc\nđề xuất", "Slide 7–14\n~3m 30s", "Ảnh → LaTeX (không detect)\nĐồ thị lưới 8 hướng\nVị trí tọa độ 2D", NAVY),
        ("03", "Dữ liệu &\nThử nghiệm", "Slide 15–18\n~1m 35s", "3 tập CROHME & ảnh thật\n5 mô hình M1–M5\nĐiều kiện chạy", TEAL),
        ("04", "Kết quả,\nLỗi & Demo", "Slide 19–26\n~4m 40s", "ExpRate, MED & TAMER\nLỗi thường gặp\nChạy thử ứng dụng", AMBER),
        ("05", "Kết luận &\nMở rộng", "Slide 27–28\n~1m 05s", "Đóng góp chính\nHạn chế & bài học\nTối ưu bộ nhớ", GREEN),
    ]
    ax = 0.50
    col_groups = []
    for no, tit, meta, desc, col in agenda:
        c_bg = _rect(s3, ax, 1.56, 2.24, 4.62, WHITE, col, rounded=True, adj=0.05, line_pt=1.5)
        c_hd = _rect(s3, ax, 1.56, 2.24, 1.05, col, col)
        c_no = _text(s3, ax, 1.62, 2.24, 0.94, no, size=34, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        c_ti = _text(s3, ax + 0.12, 2.76, 2.00, 0.80, tit, size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        c_mb = _rect(s3, ax + 0.20, 3.70, 1.84, 0.68, BG, BORDER, rounded=True, adj=0.16, line_pt=1.0)
        c_mt = _text(s3, ax + 0.20, 3.72, 1.84, 0.64, meta, size=12.5, bold=True, color=col, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        c_ds = _text(s3, ax + 0.10, 4.56, 2.04, 1.44, desc, size=13.8, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.42)
        col_groups.append(group_ids(c_bg, c_hd, c_no, c_ti, c_mb, c_mt, c_ds))
        ax += 2.52
    add_fade_entrance_animations(s3, [sum(col_groups[:3], []), sum(col_groups[3:], [])])

    # =========================================================================
    # SLIDE 4: HMER 2D -> 1D (60 FPS motion video)
    # =========================================================================
    s4 = _content_slide(
        prs, "PHẦN 01 • BỐI CẢNH", "HMER phải hiểu cấu trúc 2D, không chỉ đọc từng ký tự",
        "Chỉ cần sai một dấu ngoặc hay chỉ số, toàn bộ công thức LaTeX sẽ bị tính là sai hoàn toàn",
        4,
        _notes(
            "[00:55–01:20 | 25s]",
            "3 click hiện 3 thẻ thách thức sau khi chỉ hình động.",
            "Khác với đọc chữ một dòng, nhận dạng công thức toán phải biến nét viết tay 2D thành cây quan hệ rồi mới sinh chuỗi LaTeX 1D. "
            "Chỉ cần thiếu một dấu ngoặc là cả công thức bị tính 0 điểm. Vì vậy em đo cả tỷ lệ đúng tuyệt đối (ExpRate) lẫn số bước cần sửa (MED).",
            "Chuyển sang câu hỏi: vì sao chọn Đồ thị lưới thay vì Đồ thị ký tự?"
        ),
    )
    v4 = _add_video_fit(s4, _vid("vid_04_hmer_2d_to_1d.mp4"), _pic("ann_02_hmer_2d_to_1d.png"), 0.50, 1.08, 12.33, 4.44, pad_border=True)
    chips = [
        ("Biến thiên nét viết", "Cỡ chữ, độ nghiêng,\nkhoảng cách rất đa dạng.", BLUE),
        ("Quan hệ lồng ghép 2D", "Phân số, mũ, căn thức\ntạo cây cấu trúc sâu.", TEAL),
        ("Thước đo toàn diện", "Đo cả tỷ lệ đúng 100% (ExpRate)\nlẫn số bước cần sửa (MED).", AMBER),
    ]
    cx = 0.50
    s4_groups = []
    for ct, cd, cc in chips:
        sh_r = _rect(s4, cx, 5.76, 3.91, 1.12, WHITE, cc, rounded=True, adj=0.09, line_pt=1.5)
        sh_t = _text(s4, cx + 0.18, 5.86, 3.55, 0.34, ct, size=14.5, bold=True, color=cc)
        sh_d = _text(s4, cx + 0.18, 6.22, 3.55, 0.58, cd, size=13.1, color=SLATE, line_spacing=1.18)
        s4_groups.append(group_ids(sh_r, sh_t, sh_d))
        cx += 4.21
    add_fade_entrance_animations(s4, s4_groups, autoplay_video_spids=[v4.shape_id])

    # =========================================================================
    # SLIDE 5: Vì sao chọn Đồ thị lưới thay cho Đồ thị ký tự?
    # =========================================================================
    s5 = _content_slide(
        prs, "PHẦN 01 • KHOẢNG TRỐNG", "Vì sao chọn Đồ thị lưới thay cho Đồ thị ký tự?",
        "Tận dụng cấu trúc không gian ngay trên ảnh đặc trưng mà không cần khoanh khung từng chữ cái",
        5,
        _notes(
            "[01:20–01:50 | 30s]",
            "Click 1 hiện dải định vị đề tài bên dưới.",
            "Trên cùng 1 ảnh công thức CROHME thật: hướng bên trái phải cắt và khoanh khung từng ký tự riêng lẻ, chỉ cần cắt sai 1 chữ là lỗi dây chuyền. "
            "Hướng em chọn bên phải chia thẳng ảnh đặc trưng thành lưới ô vuông nối 8 hướng xung quanh — hoàn toàn không cần khoanh khung từng ký tự. "
            "Nếu Hội đồng hỏi vì sao cần GAT sau DenseNet: DenseNet gom nét cục bộ cố định, còn GAT cho phép các ô tự học trọng số chú ý linh hoạt giữa các vùng liên quan.",
            "Chuyển sang 4 câu hỏi nghiên cứu và phạm vi đề án."
        ),
    )
    v5 = _add_video_fit(s5, _vid("vid_05_grid_vs_symbol.mp4"), _pic("ann_03_grid_vs_symbol.png"), 0.50, 1.08, 12.33, 4.62, pad_border=True)
    b5 = _rect(s5, 0.50, 5.96, 12.33, 0.90, SOFT_AMBER, AMBER, rounded=True, adj=0.10, line_pt=1.5)
    t5 = _text(
        s5, 0.78, 6.02, 11.77, 0.78,
        "Định vị đề tài:  Kế thừa nền tảng TAMER (2025) để khảo sát việc kết hợp đồ thị lưới GAT và tọa độ 2D mà không cần nhãn khung ký tự.",
        size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s5, [group_ids(b5, t5)], autoplay_video_spids=[v5.shape_id])

    # =========================================================================
    # SLIDE 6: 4 câu hỏi nghiên cứu & Phạm vi
    # =========================================================================
    s6 = _content_slide(
        prs, "PHẦN 01 • MỤC TIÊU", "Bốn câu hỏi nghiên cứu & Phạm vi đề án",
        "Mỗi câu hỏi đều gắn trực tiếp với cặp mô hình đối chứng từ M1 đến M5",
        6,
        _notes(
            "[01:50–02:15 | 25s]",
            "3 click: Trong phạm vi → Ngoài phạm vi → Mục tiêu cốt lõi.",
            "Đề án trả lời 4 câu hỏi ngắn gọn. Đặc biệt câu hỏi 2 (M2 so với M3) là thử nghiệm thay đổi duy nhất 1 yếu tố về vị trí tọa độ 2D. "
            "Các câu 3 và 4 là thử nghiệm tổ hợp để kiểm chứng giới hạn khi thêm trọng số định hướng và tăng độ sâu.",
            "Bước sang Phần 2: Kiến trúc đề xuất."
        ),
    )
    tbl = s6.shapes.add_table(5, 4, Inches(0.50), Inches(1.18), Inches(7.92), Inches(4.56)).table
    rows6 = [
        ["Câu hỏi nghiên cứu", "So sánh", "Thước đo", "Thiết kế thử nghiệm"],
        ["1. Thêm GAT có vượt mô hình gốc?", "M1 vs M3", "ExpRate, MED", "Dùng M1 làm mốc gốc"],
        ["2. Tọa độ 2D đặt trước hay sau GAT?", "M2 vs M3", "ExpRate", "Đổi duy nhất 1 yếu tố"],
        ["3. Thêm trọng số hướng giảm lỗi sửa?", "M3 vs M4", "MED, ≤2 lỗi", "Đổi tổ hợp cấu hình"],
        ["4. Tăng 2 lớp định hướng tốt hơn?", "M4 vs M5", "ExpRate, MED", "Kiểm chứng giới hạn"],
    ]
    for r, row in enumerate(rows6):
        for c, val in enumerate(row):
            tbl.cell(r, c).text = val
    _style_table(tbl, [2.92, 1.24, 1.44, 2.32], fs=12.3, highlight_row=2, pad_tb=0.07)

    r_in = _rect(s6, 8.74, 1.18, 4.09, 2.14, SOFT_BLUE, BLUE, rounded=True, adj=0.06, line_pt=1.5)
    t_in = _text(s6, 8.98, 1.32, 3.61, 0.36, "✓  Trong phạm vi", size=15, bold=True, color=BLUE)
    b_in = _bullets(s6, 8.98, 1.76, 3.61, 1.46, [
        ("", "Ảnh công thức viết tay tĩnh (1 kênh)."),
        ("", "Kết hợp DenseNet và đồ thị lưới GAT."),
        ("", "Đánh giá lỗi & làm ứng dụng demo."),
    ], size=13.8, space_after=10)

    r_out = _rect(s6, 8.74, 3.60, 4.09, 2.14, SOFT_RED, RED, rounded=True, adj=0.06, line_pt=1.5)
    t_out = _text(s6, 8.98, 3.74, 3.61, 0.36, "✕  Ngoài phạm vi", size=15, bold=True, color=RED)
    b_out = _bullets(s6, 8.98, 4.18, 3.61, 1.46, [
        ("", "Không nhận nét vẽ thời gian thực."),
        ("", "Không khoanh khung từng ký tự."),
        ("", "Không giải kết quả phép toán."),
    ], size=13.8, space_after=10)

    r_goal = _rect(s6, 0.50, 6.02, 12.33, 0.84, NAVY, NAVY, rounded=True, adj=0.09)
    t_goal = _text(
        s6, 0.78, 6.10, 11.77, 0.68,
        "Mục tiêu cốt lõi:  Xây dựng quy trình đồ thị lưới GAT minh bạch — báo cáo trung thực cả kết quả tốt lẫn cấu hình suy giảm.",
        size=14.3, bold=True, color=GOLD_TEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s6, [
        group_ids(r_in, t_in, b_in),
        group_ids(r_out, t_out, b_out),
        group_ids(r_goal, t_goal),
    ])

    # =========================================================================
    # SLIDE 7: Section Divider 02
    # =========================================================================
    _section_divider(
        prs, "02", "Kiến trúc đề xuất:\nCNN–Đồ thị lưới GAT\n& Bộ giải mã LaTeX",
        "Từ ảnh xám viết tay qua mạng đọc ảnh DenseNet,\nđồ thị lưới 8 hướng, tọa độ 2D đến chuỗi LaTeX",
        "• Quy trình 5 bước\n• Ảnh → LaTeX (không detect)\n• DenseNet & Đồ thị lưới\n• Vị trí tọa độ 2D\n• Hướng định vị & Giải mã",
        7,
        _notes(
            "[02:15–02:20 | 5s]",
            "Lướt nhanh 5 giây chuyển phần.",
            "Phần 2 trình bày kiến trúc 5 bước, cách dịch thẳng từ ảnh ra LaTeX (Slide 9), và trọng tâm GAT + tọa độ 2D (Slide 11–12).",
            "Đi vào bức tranh tổng thể."
        ),
    )

    # =========================================================================
    # SLIDE 8: Pipeline 5 bước (60 FPS motion video + mô tả bằng lời)
    # =========================================================================
    s8 = _content_slide(
        prs, "PHẦN 02 • KIẾN TRÚC", "Quy trình 5 bước: Ảnh xám → DenseNet → Đồ thị → Tọa độ 2D → LaTeX",
        "Điểm nhấn thiết kế nằm ở bước ④: gắn thông tin tọa độ 2D sau khi đồ thị GAT hoàn tất truyền tin",
        8,
        _notes(
            "[02:20–02:55 | 35s]",
            "2 click: hiện 3 bước đầu rồi 2 bước sau.",
            "Quy trình chạy xuyên suốt từ ảnh viết tay đến mã LaTeX: "
            "ảnh xám vào DenseNet rút thành lưới đặc trưng 256 kênh, sau đó các ô nối nhau thành đồ thị 8 hướng để hiểu liên kết. "
            "Điểm quan trọng nhất nằm ở bước 4: gắn tọa độ 2D ngay sau GAT rồi mới đưa vào bộ giải mã xuất chuỗi LaTeX.",
            "Đi lướt nhanh Bước 1: DenseNet (Slide 9)."
        ),
    )
    v8 = _add_video_fit(s8, _vid("vid_08_pipeline_hero.mp4"), _pic("ann_04_pipeline_hero.png"), 0.50, 1.08, 12.33, 4.30, pad_border=True)
    flow = [
        ("Bước 1", "Ảnh xám đầu vào\n+ mặt nạ nền trống"),
        ("Bước 2", "Trích xuất lưới\nđặc trưng 256 kênh"),
        ("Bước 3", "Truyền tin đồ thị\n8 hướng lân cận"),
        ("Bước 4", "Gắn tọa độ 2D\n(SAU bước GAT)"),
        ("Bước 5", "Giải mã ra\nchuỗi mã LaTeX"),
    ]
    fx = 0.50
    f_groups = []
    for idx, (ft, fs) in enumerate(flow):
        col = GREEN if idx == 3 else BLUE
        bg = SOFT_GREEN if idx == 3 else WHITE
        sh_r = _rect(s8, fx, 5.66, 2.22, 1.18, bg, col, rounded=True, adj=0.10, line_pt=1.8 if idx == 3 else 1.4)
        sh_t = _text(s8, fx + 0.08, 5.78, 2.06, 0.34, ft, size=13.5, bold=True, color=col, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        sh_s = _text(s8, fx + 0.08, 6.14, 2.06, 0.58, fs, size=12.6, bold=(idx == 3), color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.20)
        ids = group_ids(sh_r, sh_t, sh_s)
        if idx < 4:
            sh_arr = _text(s8, fx + 2.22, 6.02, 0.30, 0.42, "→", size=18, bold=True, color=AMBER, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0)
            ids.append(int(sh_arr.shape_id))
        f_groups.append(ids)
        fx += 2.52
    add_fade_entrance_animations(s8, [sum(f_groups[:3], []), sum(f_groups[3:], [])], autoplay_video_spids=[v8.shape_id])

    # =========================================================================
    # SLIDE 9 (MỚI): Từ ảnh viết tay ra LaTeX thế nào? (Không detect từng chữ!)
    # =========================================================================
    s9_new = _content_slide(
        prs, "PHẦN 02 • CƠ CHẾ DỊCH ẢNH", "Từ ảnh viết tay ra LaTeX thế nào? (Không detect từng ký tự)",
        "Cơ chế Mã hóa – Giải mã dịch thẳng ảnh 2 chiều sang chuỗi LaTeX bằng cách sinh từng ký hiệu một",
        9,
        _notes(
            "[02:45–03:15 | 30s]",
            "2 click hiện 2 thẻ đối chiếu bên dưới sau khi chỉ luồng động trên ảnh thật anh03.jpg.",
            "Nếu Hội đồng hỏi 'em là detect hay là gì, làm sao từ ảnh ra LaTeX?': "
            "Trả lời thẳng: bên trong mô hình chính KHÔNG detect/khoanh khung từng chữ cái, mà dùng cơ chế Mã hóa – Giải mã (Encoder–Decoder): "
            "đọc nguyên ảnh thành lưới đặc trưng → các ô trao đổi ngữ cảnh 8 hướng → gắn tọa độ 2D → bộ giải mã Transformer 'gõ' lần lượt từng ký hiệu LaTeX như người vừa nhìn ảnh vừa chép (nhớ vùng đã đọc để không lặp/bỏ sót). "
            "Chỉ rõ thêm: bước khoanh vùng OpenCV ở Slide 26 CHỈ dùng vòng ngoài để cắt rời từng công thức trên trang giấy chụp nhiều dòng.",
            "Đi vào từng khối chi tiết: DenseNet (Slide 10)."
        ),
    )
    v9_new = _add_video_fit(s9_new, _vid("vid_08b_img_to_latex.mp4"), _pic("chart_08_img_to_latex_walkthrough.png"), 0.50, 1.08, 12.33, 4.46, pad_border=True)
    r9_l = _rect(s9_new, 0.50, 5.76, 6.02, 1.12, SOFT_GREEN, GREEN, rounded=True, adj=0.09, line_pt=1.6)
    t9_lt = _text(s9_new, 0.72, 5.86, 5.58, 0.34, "✓  Bên trong mô hình (Mã hóa – Giải mã)", size=14.2, bold=True, color=GREEN)
    t9_ld = _text(s9_new, 0.72, 6.22, 5.58, 0.58, "KHÔNG khoanh khung từng chữ cái — dịch thẳng từ lưới đặc trưng ảnh 2D sang chuỗi LaTeX.", size=12.8, color=SLATE, line_spacing=1.18)

    r9_r = _rect(s9_new, 6.81, 5.76, 6.02, 1.12, SOFT_AMBER, AMBER, rounded=True, adj=0.09, line_pt=1.6)
    t9_rt = _text(s9_new, 7.03, 5.86, 5.58, 0.34, "ℹ  Vòng ngoài ứng dụng Demo (Slide 26)", size=14.2, bold=True, color=AMBER)
    t9_rd = _text(s9_new, 7.03, 6.22, 5.58, 0.58, "CHỈ dùng xử lý ảnh (OpenCV) tách riêng từng cụm công thức trên trang giấy có nhiều dòng.", size=12.8, color=SLATE, line_spacing=1.18)
    add_fade_entrance_animations(s9_new, [group_ids(r9_l, t9_lt, t9_ld), group_ids(r9_r, t9_rt, t9_rd)], autoplay_video_spids=[v9_new.shape_id])

    # =========================================================================
    # SLIDE 10 (cũ 9): Bước 2 — DenseNet (rút gọn dễ nói, xóa hết vết kiểm toán code)
    # =========================================================================
    s9 = _content_slide(
        prs, "PHẦN 02 • ĐỌC ẢNH CNN", "Bước 2: Trích xuất đặc trưng ảnh với DenseNet",
        "Đọc trọn vẹn cả nét mảnh (dấu chấm, dấu trừ) lẫn ngữ cảnh vùng rộng xung quanh ký hiệu",
        10,
        _notes(
            "[02:55–03:15 | 20s]",
            "Click 1 hiện dải chốt 2 ý ngắn.",
            "Slide này chỉ cần nhớ đúng 2 ý: thứ nhất, kết nối dày đặc của DenseNet giúp giữ lại nét mảnh như dấu chấm, dấu trừ hay mũ nhỏ trước khi vào đồ thị; "
            "thứ hai, mặt nạ vùng đệm giúp mô hình bỏ qua hoàn toàn phần nền trống thừa khi ghép các ảnh khác kích thước.",
            "Chuyển vào trọng tâm: Đồ thị lưới 8 hướng & cơ chế chú ý GAT."
        ),
    )
    v9 = _add_video_fit(s9, _vid("vid_09_densenet_flow.mp4"), _pic("chart_densenet_tensor.png"), 0.50, 1.08, 12.33, 4.62, pad_border=True)
    b9 = _rect(s9, 0.50, 5.96, 12.33, 0.90, SOFT_BLUE, BLUE, rounded=True, adj=0.10, line_pt=1.5)
    t9 = _text(
        s9, 0.78, 6.02, 11.77, 0.78,
        "Vai trò kép:  Giữ nét mảnh tầng nông + hiểu vùng rộng tầng sâu  •  Mặt nạ vùng đệm giúp bỏ qua phần nền trống thừa.",
        size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s9, [group_ids(b9, t9)], autoplay_video_spids=[v9.shape_id])

    # =========================================================================
    # SLIDE 10: Đồ thị lưới 8 hướng & GAT (XÓA HẲN HỘP CODE ĐEN!)
    # =========================================================================
    s10 = _content_slide(
        prs, "PHẦN 02 • ĐỒ THỊ LƯỚI", "Đồ thị lưới 8 hướng & Cơ chế chú ý GAT",
        "Mỗi ô trên bản đồ đặc trưng tự học cách ưu tiên thông tin từ những ô hàng xóm liên quan nhất",
        11,
        _notes(
            "[03:15–04:00 | 45s]",
            "3 click hiện lần lượt 3 thẻ giải thích trực quan bên phải.",
            "Đây là một trong hai slide trọng tâm của Phần 2. "
            "(Click 1) Mỗi ô đặc trưng là 1 nút, nối với 8 ô xung quanh và chính nó để giữ thông tin tự thân. "
            "(Click 2) Với các ô nền trống thừa ở mép ảnh, hệ thống ngắt toàn bộ liên kết để không làm nhiễu. "
            "(Click 3) Nhờ cơ chế chú ý GAT, các ô tự học trọng số linh hoạt — ví dụ ô tử số sẽ ưu tiên liên kết với gạch phân số và mẫu số thay vì gom đều mọi hướng như tích chập cố định.",
            "Chuyển sang slide đắt giá nhất đề án: tọa độ 2D đặt trước hay sau GAT?"
        ),
    )
    v10 = _add_video_fit(s10, _vid("vid_10_grid_8neighbor.mp4"), _pic("ann_05_grid_8neighbor.png"), 0.50, 1.12, 6.95, 5.74, pad_border=True)

    c10_cards = [
        ("1. Cấu trúc đồ thị", "Mỗi ô đặc trưng là 1 nút, nối với 8 ô xung quanh và chính nó để giữ lại đặc trưng gốc.", AMBER, SOFT_AMBER),
        ("2. Xử lý vùng nền trống", "Ngắt hoàn toàn mọi kết nối tới vùng đệm để tránh lan truyền thông tin nhiễu.", RED, SOFT_RED),
        ("3. Cơ chế chú ý (GAT)", "Tự học trọng số ưu tiên hàng xóm liên quan nhất (vd: tử số nối gạch phân số & mẫu số).", BLUE, SOFT_BLUE),
    ]
    y10 = 1.24
    s10_groups = []
    for title10, body10, col10, bg10 in c10_cards:
        rc = _rect(s10, 7.78, y10, 5.05, 1.62, bg10, col10, rounded=True, adj=0.07, line_pt=1.6)
        rt = _text(s10, 8.08, y10 + 0.18, 4.46, 0.36, title10, size=15.5, bold=True, color=col10)
        rb = _text(s10, 8.08, y10 + 0.60, 4.46, 0.86, body10, size=14.0, color=SLATE, line_spacing=1.28)
        s10_groups.append(group_ids(rc, rt, rb))
        y10 += 1.92
    add_fade_entrance_animations(s10, s10_groups, autoplay_video_spids=[v10.shape_id])

    # =========================================================================
    # SLIDE 11: Phát hiện cốt lõi — Tọa độ 2D trước hay sau GAT?
    # =========================================================================
    s11 = _content_slide(
        prs, "PHẦN 02 • PHÁT HIỆN CHÍNH", "Tọa độ 2D nên đặt trước GAT (M2) hay sau GAT (M3)?",
        "Thử nghiệm thay đổi duy nhất 1 yếu tố (cùng 2 lớp, 8 heads) làm rõ chênh lệch +1,33 điểm %",
        12,
        _notes(
            "[04:00–04:50 | 50s]",
            "Click 1 hiện kết luận thiết kế màu xanh lá bên dưới.",
            "Đây là phát hiện đắt giá nhất của đề án. Ở mô hình M2, cộng tọa độ 2D ngay trước GAT khiến phép truyền tin làm trộn lẫn thông tin vị trí (ExpRate tụt còn 47,84%). "
            "Khi chuyển tọa độ 2D ra ngay sau GAT ở M3, mạng đồ thị tập trung hiểu nét hình ảnh thuần túy trước rồi mới gắn tọa độ sắc nét trước khi giải mã — phục hồi +1,33 điểm % lên 49,17%.",
            "Tiếp theo em lướt nhanh thử nghiệm mở rộng M4 & M5."
        ),
    )
    v11 = _add_video_fit(s11, _vid("vid_11_pe_before_after.mp4"), _pic("ann_06_pe_before_after.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b11 = _rect(s11, 0.50, 5.96, 12.33, 0.90, SOFT_GREEN, GREEN, rounded=True, adj=0.10, line_pt=1.8)
    t11 = _text(
        s11, 0.78, 6.02, 11.77, 0.78,
        "Kết luận thiết kế:  Để GAT tổng hợp đặc trưng hình ảnh thuần túy trước, sau đó mới cộng tọa độ 2D ngay trước bước giải mã (+1,33 điểm %).",
        size=14.0, bold=True, color=GREEN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s11, [group_ids(b11, t11)], autoplay_video_spids=[v11.shape_id])

    # =========================================================================
    # SLIDE 12: Thử nghiệm mở rộng — Trọng số định hướng 9 chiều (M4 & M5)
    # =========================================================================
    s12 = _content_slide(
        prs, "PHẦN 02 • MỞ RỘNG", "Thử nghiệm mở rộng: Thêm trọng số định hướng 9 chiều (M4 & M5)",
        "Gắn thêm 9 trọng số nhỏ để mô hình phân biệt rõ ô bên trên, bên dưới, trái, phải hay đường chéo",
        13,
        _notes(
            "[04:50–05:15 | 25s]",
            "Click 1 hiện nhận xét thận trọng (bịt kín câu hỏi M3 vs M5!).",
            "Em thử gắn thêm 9 trọng số định hướng nhỏ quanh mỗi ô. Bản nhẹ 1 lớp M4 đạt MED thấp nhất (2,06), nhưng khi tăng lên 2 lớp ở M5 hiệu năng tụt còn 43,35%. "
            "Lưu ý nếu Hội đồng hỏi sao M3 cũng 2 lớp mà không tụt: M5 thay đổi đồng thời trọng số hướng + tăng dropout 0,1→0,2 nên nhiều khả năng là tương tác khó hội tụ trong 100 epoch không giảm tốc độ học.",
            "Chuyển nhanh qua bộ giải mã dùng chung ở Slide 13."
        ),
    )
    v12 = _add_video_fit(s12, _vid("vid_12_bias_oversmooth.mp4"), _pic("ann_07_bias_oversmooth.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b12 = _rect(s12, 0.50, 5.96, 12.33, 0.90, SOFT_AMBER, AMBER, rounded=True, adj=0.10, line_pt=1.5)
    t12 = _text(
        s12, 0.78, 6.02, 11.77, 0.78,
        "Nhận xét thận trọng:  M4 (1 lớp) giảm lỗi cần sửa (MED 2,06); M5 (2 lớp + hướng + dropout cao) khó hội tụ trong 100 epoch — cần tách thử nghiệm từng yếu tố.",
        size=13.2, bold=True, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s12, [group_ids(b12, t12)], autoplay_video_spids=[v12.shape_id])

    # =========================================================================
    # SLIDE 13: Bộ giải mã dùng chung (đơn giản, dễ lướt 25s)
    # =========================================================================
    s13 = _content_slide(
        prs, "PHẦN 02 • GIẢI MÃ", "Bộ giải mã Transformer: Giữ cố định để so sánh công bằng",
        "Kế thừa trọn vẹn cơ chế giải mã từ mô hình gốc cho cả 5 cấu hình từ M1 đến M5",
        14,
        _notes(
            "[05:15–05:40 | 25s]",
            "Click 1 hiện dải chốt 3 ý đơn giản.",
            "Bộ giải mã giữ nguyên cho cả 5 mô hình gồm 3 ý: nhớ vùng đã đọc để tránh lặp/sót ký tự; học đọc cả 2 chiều Trái→Phải và Phải→Trái cho ổn định; "
            "và dùng chung từ điển 113 ký hiệu toán học để mọi khác biệt đo được chỉ đến từ bộ đọc ảnh phía trước.",
            "Chuyển sang Phần 3: dữ liệu CROHME, ảnh tự chụp và bảng 5 cấu hình M1–M5."
        ),
    )
    v13 = _add_video_fit(s13, _vid("vid_13_decoder_arm.mp4"), _pic("chart_decoder_arm.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b13 = _rect(s13, 0.50, 5.96, 12.33, 0.90, SOFT_BLUE, BLUE, rounded=True, adj=0.10, line_pt=1.5)
    t13 = _text(
        s13, 0.78, 6.02, 11.77, 0.78,
        "3 điểm chính:  Nhớ vùng đã đọc (tránh lặp/sót)  •  Học đọc 2 chiều  •  Giữ cố định cho cả M1–M5 (từ điển 113 ký hiệu).",
        size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s13, [group_ids(b13, t13)], autoplay_video_spids=[v13.shape_id])

    # =========================================================================
    # SLIDE 14: Section Divider 03
    # =========================================================================
    _section_divider(
        prs, "03", "Dữ liệu CROHME &\nCách thức thử nghiệm",
        "12.168 mẫu viết tay thật, bảng so sánh 5 mô hình M1–M5\nvà thiết lập huấn luyện đồng nhất",
        "• 12.168 mẫu CROHME\n• 3 tập khác nhau ra sao?\n• Benchmark vs Ảnh tự chụp\n• Bảng 5 mô hình M1–M5\n• Thiết lập đồng nhất",
        15,
        _notes(
            "[05:40–05:45 | 5s]",
            "Lướt nhanh 5 giây chuyển phần.",
            "Phần 3 giới thiệu bộ chuẩn CROHME, so sánh với ảnh trang giấy tự chụp và thiết lập thực nghiệm công bằng cho cả 5 cấu hình.",
            "Xem phân bố dữ liệu ở Slide 16."
        ),
    )

    # =========================================================================
    # SLIDE 15: Bộ dữ liệu CROHME (bỏ SHA-256 khỏi mặt slide)
    # =========================================================================
    s15 = _content_slide(
        prs, "PHẦN 03 • DỮ LIỆU", "Bộ dữ liệu CROHME (12.168 mẫu) & 4 mẫu viết tay thật",
        "Sử dụng bộ dữ liệu chuẩn quốc tế với ảnh nét viết tay thực tế ở nhiều mức độ phức tạp",
        16,
        _notes(
            "[05:45–06:10 | 25s]",
            "Click 1 hiện dải phân chia tập dữ liệu.",
            "Em huấn luyện trên 8.836 mẫu và kiểm tra trên 3 kỳ thi CROHME với tổng cộng 3.332 mẫu thử. "
            "Em nêu rõ tập 2014 được dùng để chọn mô hình tốt nhất; còn hai tập 2016 (1.147 mẫu) và 2019 (1.199 mẫu) hoàn toàn độc lập.",
            "Giải thích thêm ở Slide 17: 3 tập này khác nhau thế nào & dữ liệu tự chụp thực tế ở đâu."
        ),
    )
    _add_pic_fit(s15, _pic("chart_01_crohme_splits.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b15 = _rect(s15, 0.50, 5.96, 12.33, 0.90, SOFT_AMBER, AMBER, rounded=True, adj=0.10, line_pt=1.5)
    t15 = _text(
        s15, 0.78, 6.02, 11.77, 0.78,
        "Phân chia minh bạch:  Tập 2014 dùng để chọn mô hình; hai tập 2016 (1.147 mẫu) và 2019 (1.199 mẫu) dùng để kiểm thử hoàn toàn độc lập.",
        size=13.8, bold=True, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s15, [group_ids(b15, t15)])

    # =========================================================================
    # SLIDE 17 (MỚI): Vì sao đánh giá 3 tập CROHME & Dữ liệu thực tế tự chụp
    # =========================================================================
    s17_new = _content_slide(
        prs, "PHẦN 03 • PHÂN TÍCH DỮ LIỆU", "Vì sao đánh giá 3 tập CROHME & Dữ liệu thực tế của học viên",
        "Kết hợp bộ chuẩn quốc tế (đo khách quan, chống ăn may) với ảnh trang giấy tự chụp ngoài đời thực",
        17,
        _notes(
            "[06:10–06:35 | 25s]",
            "Click 1 hiện dải chốt 2 lớp dữ liệu bên dưới.",
            "Nếu Hội đồng hỏi '3 bộ data khác gì nhau, sao phải dùng nhiều bộ, mà đây là data người ta chứ đâu phải của em?': "
            "(1) Cả 3 tập đều là các kỳ thi quốc tế qua từng năm với người viết khác nhau và độ khó tăng dần (2014 gọn nhất → 2016 nhiều nét mới → 2019 khó nhất, cả 5 mô hình đều giảm điểm). "
            "(2) Dùng cả 3 tập giúp kiểm chứng tính ổn định, tránh ăn may vào 1 nhóm người viết (đặc biệt vì tập 2014 có dùng chọn checkpoint). "
            "(3) Benchmark quốc tế CROHME (~9.000 mẫu train chuẩn 113 ký hiệu) giúp so sánh khách quan; còn ở ứng dụng Demo em đã TỰ CHỤP ảnh trang giấy thật nhiều dòng có bóng & mực in hằn để kiểm chứng ngoài đời.",
            "Sang bảng tổng hợp 5 cấu hình M1–M5 (Slide 18)."
        ),
    )
    _add_pic_fit(s17_new, _pic("chart_01b_crohme_evolution_vs_real.png"), 0.50, 1.08, 12.33, 4.62, pad_border=True)
    b17_new = _rect(s17_new, 0.50, 5.94, 12.33, 0.92, SOFT_BLUE, BLUE, rounded=True, adj=0.10, line_pt=1.5)
    t17_new = _text(
        s17_new, 0.78, 6.00, 11.77, 0.80,
        "Kết hợp 2 lớp dữ liệu:  CROHME chuẩn quốc tế để đo công bằng & tổng quát hóa  +  Ảnh trang giấy tự chụp để chứng minh chạy được ngoài đời thực.",
        size=13.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s17_new, [group_ids(b17_new, t17_new)])

    # =========================================================================
    # SLIDE 18 (cũ 16): Bảng tổng hợp 5 cấu hình thực nghiệm (M1–M5) — Sạch đẹp!
    # =========================================================================
    s16 = _content_slide(
        prs, "PHẦN 03 • CẤU HÌNH THỬ NGHIỆM", "Bảng tổng hợp 5 cấu hình thực nghiệm (M1–M5)",
        "Cố định cùng ngân sách huấn luyện 100 epochs để so sánh công bằng trên cùng điểm dừng",
        18,
        _notes(
            "[06:15–06:55 | 40s]",
            "2 click: 4 thẻ điều kiện chạy → dòng lưu trữ đối chiếu.",
            "Chủ động đón đầu điểm yếu: do giới hạn thời gian và tài nguyên GPU Kaggle 2×T4, em cố định đồng nhất 100 epoch (1 lượt chạy, seed=7, tốc độ học cố định 1,0) cho cả 5 mô hình M1–M5 để so sánh công bằng trên cùng điểm dừng, thay vì so chép số liệu từ bài báo khác. "
            "Nếu Hội đồng hỏi chi tiết commit, mã hash hay tên run gốc, em có sẵn ở sổ tay đối chiếu.",
            "Chuyển sang Phần 4 — kết quả, phân tích lỗi và Demo."
        ),
    )
    kpis = [
        ("2 × T4 GPU", "Phần cứng huấn luyện\n(Kaggle)", NAVY),
        ("100 Epochs", "Ngân sách đồng nhất\n(1 lượt, seed = 7)", BLUE),
        ("Adadelta 1,0", "Tối ưu hóa cố định\ntốc độ học 1,0", TEAL),
        ("Chọn tốt nhất", "Theo độ chính xác\ntrên tập đánh giá", AMBER),
    ]
    kx = 0.50
    kpi_ids = []
    for kv, kd, kc in kpis:
        kr = _rect(s16, kx, 1.12, 2.86, 1.16, kc, kc, rounded=True, adj=0.09)
        kt = _text(s16, kx + 0.10, 1.22, 2.66, 0.44, kv, size=18.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        ks = _text(s16, kx + 0.10, 1.66, 2.66, 0.52, kd, size=11.5, color=RGBColor(241, 245, 249), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        kpi_ids.extend(group_ids(kr, kt, ks))
        kx += 3.15

    t16 = s16.shapes.add_table(6, 5, Inches(0.50), Inches(2.54), Inches(12.33), Inches(3.22)).table
    rows16 = [
        ["Mã", "Vai trò cấu hình", "Độ sâu GAT", "Vị trí tọa độ 2D", "Trọng số hướng & Dropout"],
        ["M1", "Mô hình gốc (không GAT)", "Không dùng", "Sau DenseNet", "—"],
        ["M2", "GAT cơ bản (tọa độ đặt trước)", "2 lớp / 8 heads", "TRƯỚC GAT", "Không / 0,1"],
        ["M3", "GAT chính (tọa độ đặt sau)", "2 lớp / 8 heads", "SAU GAT", "Không / 0,1"],
        ["M4", "GAT định hướng nhẹ (1 lớp)", "1 lớp / 4 heads", "SAU GAT", "9 hướng / 0,2"],
        ["M5", "GAT định hướng sâu (2 lớp)", "2 lớp / 8 heads", "SAU GAT", "9 hướng / 0,2"],
    ]
    for r, row in enumerate(rows16):
        for c, val in enumerate(row):
            t16.cell(r, c).text = val
    _style_table(t16, [0.95, 3.85, 2.30, 2.45, 2.78], fs=12.6, highlight_row=3, pad_tb=0.06)

    b16 = _rect(s16, 0.50, 6.02, 12.33, 0.84, SOFT_BLUE, BLUE, rounded=True, adj=0.10, line_pt=1.5)
    t16n = _text(
        s16, 0.78, 6.08, 11.77, 0.72,
        "Toàn bộ mã nguồn, trọng số và tệp dự đoán của cả 5 mô hình đều được lưu trữ đầy đủ để đối chiếu khi Hội đồng yêu cầu.",
        size=13.8, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s16, [kpi_ids, group_ids(b16, t16n)])

    # =========================================================================
    # SLIDE 17: Section Divider 04
    # =========================================================================
    _section_divider(
        prs, "04", "Kết quả thực nghiệm,\nPhân tích lỗi &\nDemo ứng dụng",
        "Đánh giá trên 3.332 mẫu thật CROHME và chạy thử ứng dụng\nsố hóa công thức từ trang giấy",
        "• Tỷ lệ đúng (ExpRate)\n• Số bước sửa (MED)\n• Ý nghĩa chỉ số & TAMER\n• Thay đổi từng bước M1→M5\n• 4 mẫu đúng, lỗi & Demo",
        19,
        _notes(
            "[06:55–07:00 | 5s]",
            "Lướt nhanh 5 giây chuyển phần.",
            "Chuyển sang Phần 4 — kết quả định lượng, đối chiếu minh bạch với bài báo gốc, phân tích lỗi và ứng dụng thực tế.",
            "Xem biểu đồ tỷ lệ đúng hoàn toàn (ExpRate) ở Slide 20."
        ),
    )

    # =========================================================================
    # SLIDE 18: Tỷ lệ đúng hoàn toàn (ExpRate) qua 3 tập CROHME
    # =========================================================================
    s18 = _content_slide(
        prs, "PHẦN 04 • KẾT QUẢ", "Tỷ lệ đúng hoàn toàn (ExpRate) qua 3 tập CROHME",
        "Đánh giá đồng bộ trên 3.332 mẫu kiểm thử với cùng ngân sách huấn luyện 100 epochs",
        20,
        _notes(
            "[07:00–07:45 | 45s]",
            "3 click hiện lần lượt 3 thẻ M1, M3, M5.",
            "Nói thẳng thắn, tự tin ngay từ đầu: trong giới hạn 100 epoch, mô hình gốc M1 vẫn dẫn đầu trung bình 3 năm (50,10%). "
            "M3 đứng đầu nhóm có GAT với 49,17% và nhỉnh nhẹ hơn M1 trên tập độc lập 2016 (50,74% so với 50,65% — chênh 1 mẫu trên 1 seed nên em không tuyên bố vượt trội thống kê). "
            "M5 tụt mạnh ở cả 3 tập (43,35%), đặc biệt năm 2019 còn 37,70%.",
            "Xem thêm thước đo thực tế hơn cho người dùng: số bước cần sửa tay MED."
        ),
    )
    _add_pic_fit(s18, _pic("chart_02_exprate_all_years.png"), 0.50, 1.08, 12.33, 4.44, pad_border=True)
    takeaways18 = [
        ("M1 (Gốc): 50,10%", "Dẫn đầu trung bình 3 năm\ntrong giới hạn 100 epoch", NAVY),
        ("M3 (GAT chính): 49,17%", "Tốt nhất nhóm có GAT; nhỉnh nhẹ\ntrên tập độc lập 2016 (50,74%)", BLUE),
        ("M5 (2 lớp hướng): 43,35%", "Suy giảm rõ rệt cả 3 tập\n(đặc biệt tập 2019 còn 37,70%)", RED),
    ]
    tx = 0.50
    s18_groups = []
    for tt, td, tc in takeaways18:
        sh_r = _rect(s18, tx, 5.76, 3.91, 1.12, WHITE, tc, rounded=True, adj=0.09, line_pt=1.5)
        sh_t = _text(s18, tx + 0.16, 5.86, 3.59, 0.34, tt, size=14.2, bold=True, color=tc)
        sh_d = _text(s18, tx + 0.16, 6.22, 3.59, 0.58, td, size=12.8, color=SLATE, line_spacing=1.18)
        s18_groups.append(group_ids(sh_r, sh_t, sh_d))
        tx += 4.21
    add_fade_entrance_animations(s18, s18_groups)

    # =========================================================================
    # SLIDE 19: Số bước cần sửa tay (MED) & Tỷ lệ gần đúng
    # =========================================================================
    s19 = _content_slide(
        prs, "PHẦN 04 • SỐ BƯỚC SỬA", "Số bước cần sửa tay (MED) & Tỷ lệ gần đúng (≤1, ≤2 lỗi)",
        "Khi công thức chưa khớp 100%, khoảng cách chỉnh sửa phản ánh sát công sức hậu kiểm thực tế",
        21,
        _notes(
            "[07:45–08:20 | 35s]",
            "Click 1 hiện dải nhận xét theo góc nhìn người dùng.",
            "Nhìn sang số bước sửa tay: M4 đạt trung bình thấp nhất cả 3 năm (2,06 bước), thấp hơn cả M1 (2,10). "
            "Còn riêng tập mới nhất 2019, M3 có MED tốt nhất là 2,02 và tỷ lệ ≤2 lỗi cao nhất 77,98%.",
            "Giải trình sâu ở Slide 22: MED có giá trị gì so với ExpRate và kết quả có hơn bài báo gốc không?"
        ),
    )
    _add_pic_fit(s19, _pic("chart_03_med_and_thresholds.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b19 = _rect(s19, 0.50, 5.96, 12.33, 0.90, SOFT_GREEN, GREEN, rounded=True, adj=0.10, line_pt=1.5)
    t19 = _text(
        s19, 0.78, 6.02, 11.77, 0.78,
        "Góc nhìn người dùng:  Khi công thức chưa khớp 100%, M4 đạt trung bình lỗi thấp nhất (2,06 bước sửa) và M3 tốt nhất trên tập mới nhất 2019 (2,02 bước sửa).",
        size=13.5, bold=True, color=GREEN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s19, [group_ids(b19, t19)])

    # =========================================================================
    # SLIDE 22 (MỚI): Giá trị thực tế của MED & Đối chiếu minh bạch với bài báo gốc
    # =========================================================================
    s22_new = _content_slide(
        prs, "PHẦN 04 • ĐỐI CHIẾU & Ý NGHĨA", "Giá trị thực tế của MED & So sánh minh bạch với bài báo gốc",
        "ExpRate vẫn là chỉ số số 1 — MED bổ sung góc nhìn công sức sửa tay và lý giải 3 đóng góp thực chất",
        22,
        _notes(
            "[08:20–08:50 | 30s]",
            "Click 1 hiện dải kết luận trung thực bên dưới — slide 'lá chắn thép' khi Hội đồng hỏi vặn đóng góp!",
            "Nếu Hội đồng hỏi 'kết quả có hơn bài báo gốc không? MED sao bằng ExpRate? đóng góp ở đâu?': "
            "(1) Trả lời thẳng: CHƯA vượt được bài báo gốc về ExpRate — bài báo gốc train 300–400 ep + giảm LR nên khác ngân sách; còn trong cùng 100 ep công bằng, M1 vẫn cao nhất (50,10%). "
            "(2) ExpRate vẫn là số 1, nhưng MED không vô nghĩa: nhầm 1 ký tự (sửa 2 giây) khác hẳn vỡ cả phân số (gõ lại từ đầu). Bằng chứng ở nhóm lỗi nặng (sai ≥3 ký tự): M4 luôn ít vỡ cấu trúc hơn M1 trên cả 3 tập (−0,31 đến −0,40 bước sửa)! "
            "(3) Đúng tinh thần Đề án ứng dụng, 3 đóng góp thực chất gồm: quy tắc tọa độ 2D sau GAT (+1,33 đpt) + cảnh báo M5; phân tích lỗi & giảm vỡ lỗi nặng; và ứng dụng số hóa chạy thật.",
            "Xem biểu đồ tăng giảm từng bước M1 → M5 ở Slide 23."
        ),
    )
    _add_pic_fit(s22_new, _pic("chart_03b_exprate_vs_med_meaning.png"), 0.50, 1.08, 12.33, 4.62, pad_border=True)
    b22_new = _rect(s22_new, 0.50, 5.94, 12.33, 0.92, SOFT_AMBER, AMBER, rounded=True, adj=0.10, line_pt=1.5)
    t22_new = _text(
        s22_new, 0.78, 6.00, 11.77, 0.80,
        "Thẳng thắn khoa học:  ExpRate vẫn là chỉ số số 1 (M1 dẫn đầu trong 100 epoch) — đề án đóng góp ở nguyên tắc kiến trúc, giảm vỡ lỗi nặng và ứng dụng thực tế.",
        size=13.2, bold=True, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s22_new, [group_ids(b22_new, t22_new)])

    # =========================================================================
    # SLIDE 23 (cũ 20): Biểu đồ thay đổi từng bước M1 -> M5
    # =========================================================================
    s20 = _content_slide(
        prs, "PHẦN 04 • SO SÁNH BƯỚC", "Mức tăng giảm độ chính xác khi chuyển đổi giữa các cấu hình",
        "Chỉ bước M2 → M3 thay đổi duy nhất 1 yếu tố; các bước còn lại thay đổi đồng thời nhiều yếu tố",
        23,
        _notes(
            "[08:25–08:55 | 30s]",
            "Click 1 hiện dải thông điệp chính duy nhất.",
            "Bậc thang tổng kết rõ ràng: thêm GAT với tọa độ đặt trước làm tụt −2,26%, chuyển tọa độ ra sau GAT bật lại +1,33% — đây là bằng chứng sạch nhất. "
            "Từ M3 sang M4 đổi tổ hợp nên chỉ đọc ở mức cấu hình; M5 suy giảm mạnh khi tăng lên 2 lớp định hướng.",
            "Xem 4 ví dụ ảnh viết tay thật M3 xử lý đúng 100%."
        ),
    )
    _add_pic_fit(s20, _pic("chart_04_ablation_waterfall.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b20 = _rect(s20, 0.50, 5.96, 12.33, 0.90, SOFT_AMBER, AMBER, rounded=True, adj=0.10, line_pt=1.5)
    t20 = _text(
        s20, 0.78, 6.02, 11.77, 0.78,
        "Thông điệp chính:  Bước chuyển M2 → M3 (+1,33%) là bằng chứng rõ ràng nhất vì chỉ đổi đúng vị trí tọa độ 2D; cần lặp 3–5 lượt để kiểm định thống kê.",
        size=13.6, bold=True, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s20, [group_ids(b20, t20)])

    # =========================================================================
    # SLIDE 21: 4 mẫu thật M3 thắng (giữ nguyên hình, cập nhật note đối ứng M1/M3!)
    # =========================================================================
    s21 = _content_slide(
        prs, "PHẦN 04 • VÍ DỤ THỰC TẾ", "4 biểu thức THẬT (2019): M3 đúng 100%, M1 & M2 đều sai",
        "Ví dụ điển hình cho thấy khi đặt tọa độ sau GAT, M3 xử lý tốt các cấu trúc lồng nhau",
        24,
        _notes(
            "[08:55–09:25 | 30s]",
            "Không click phụ — để Hội đồng nhìn trực tiếp 4 ảnh viết tay thật.",
            "Đây là 4 ví dụ điển hình trên tập 2019 với căn trong phân số, chỉ số trên/dưới, tổng sigma và phân số kép — M3 khớp đúng 100% còn M1 và M2 đều sai 3–5 bước. "
            "Số liệu đối ứng đầy đủ trên tập 2019 (1.199 mẫu) để sẵn nếu Hội đồng hỏi: hai mô hình cùng đúng 434 mẫu, chỉ M3 đúng 140 mẫu, chỉ M1 đúng 148 mẫu (tổng 574 vs 582).",
            "Để công bằng, em phân tích ngay 625 mẫu sai của M3 ở Slide 25."
        ),
    )
    _add_pic_fit(s21, _pic("chart_05_real_m3_wins.png"), 0.50, 1.08, 12.33, 5.76, pad_border=True)

    # =========================================================================
    # SLIDE 22: Phân tích 625 lỗi của M3 (2019)
    # =========================================================================
    s22 = _content_slide(
        prs, "PHẦN 04 • PHÂN TÍCH LỖI", "625 lỗi của M3 (2019): 57,8% là lỗi nhẹ (chỉ sửa 1–2 ký tự)",
        "239 mẫu sai 1 ký tự (38,2%) + 122 mẫu sai 2 ký tự (19,5%)  •  Trung bình nhóm sai chỉ 3,88 bước",
        25,
        _notes(
            "[09:25–09:55 | 30s]",
            "Không click phụ — chỉ vào biểu đồ trên rồi 4 ảnh lỗi thật dưới.",
            "Khi mổ xẻ 625 lỗi của M3 trên tập 2019, hơn một nửa (57,8%) chỉ sai nhẹ 1–2 ký tự do nhầm chữ giống nhau như tam giác ΔA vs AA, H vs M, hay chữ hoa/thường F vs f. "
            "Chính vì đa phần là lỗi nhỏ dễ sửa, em mới thiết kế ứng dụng hỗ trợ rà soát nhanh ở slide tiếp theo.",
            "Chuyển sang Demo ứng dụng số hóa công thức từ trang giấy."
        ),
    )
    _add_pic_fit(s22, _pic("chart_06_m3_error_profile.png"), 0.50, 1.06, 12.33, 2.86, pad_border=True)
    _add_pic_fit(s22, _pic("chart_07a_real_m3_errors.png"), 0.50, 4.18, 12.33, 2.70, pad_border=True)

    # =========================================================================
    # SLIDE 23: Ứng dụng thử nghiệm: Trợ lý số hóa công thức từ trang giấy
    # =========================================================================
    s23 = _content_slide(
        prs, "PHẦN 04 • ỨNG DỤNG DEMO", "Ứng dụng thử nghiệm: Trợ lý số hóa công thức từ trang giấy",
        "Chụp trang giấy → Làm sạch ảnh → Nhận dạng bằng M4/M3 → Xem trước LaTeX & sửa nhanh",
        26,
        _notes(
            "[09:55–11:00 | 65s (kể cả Demo nhanh nếu trình diễn trực tiếp)]",
            "3 click hiện 3 thẻ giải thích — chuẩn bị sẵn 1 ảnh phân số/căn thức trong DataDemo/ phòng Hội đồng muốn test khó hơn!",
            "Đây là ứng dụng thực tế em xây dựng. Lưu ý giải thích rõ 2 điểm để không bị hỏi vặn: "
            "(1) Bước tự khoanh vùng chỉ tách từng công thức trên trang giấy, bên trong mô hình hoàn toàn không khoanh từng ký tự; "
            "(2) Ứng dụng mặc định dùng M4 vì nhẹ hơn (1 lớp/4 heads), chạy CPU nhanh và có MED thấp nhất (2,06), đồng thời vẫn có thể chuyển sang M3 linh hoạt.",
            "Bấm dừng Demo đúng giờ để chuyển sang Slide 27 tổng kết!"
        ),
    )
    v23 = _add_video_fit(s23, _vid("vid_23_demo_pipeline.mp4"), _pic("chart_07b_demo_pipeline_real.png"), 0.50, 1.08, 12.33, 4.18, pad_border=True)
    demo_cards = [
        ("Tách trang ≠ Tách ký tự", "Chỉ tự khoanh vùng công thức\ntrên trang giấy, không cắt chữ.", BLUE),
        ("Vì sao mặc định M4?", "Nhẹ hơn (1 lớp), chạy nhanh\nvà ít lỗi cần sửa nhất (2,06).", TEAL),
        ("Hỗ trợ sửa nhanh", "Trợ lý nhập liệu LaTeX kèm\nkhung xem trước trực quan.", AMBER),
    ]
    dx = 0.50
    s23_groups = []
    for dt, dd, dc in demo_cards:
        sh_r = _rect(s23, dx, 5.54, 3.91, 1.32, WHITE, dc, rounded=True, adj=0.09, line_pt=1.5)
        sh_t = _text(s23, dx + 0.18, 5.66, 3.55, 0.36, dt, size=14.5, bold=True, color=dc)
        sh_d = _text(s23, dx + 0.18, 6.06, 3.55, 0.68, dd, size=13.2, color=SLATE, line_spacing=1.22)
        s23_groups.append(group_ids(sh_r, sh_t, sh_d))
        dx += 4.21
    add_fade_entrance_animations(s23, s23_groups, autoplay_video_spids=[v23.shape_id])

    # =========================================================================
    # SLIDE 24: Tổng kết đóng góp, Hạn chế & Hướng phát triển
    # =========================================================================
    s24 = _content_slide(
        prs, "PHẦN 05 • TỔNG KẾT", "Tổng kết đóng góp, Hạn chế & Hướng phát triển",
        "Hoàn thiện độ tin cậy thực nghiệm trước khi mở rộng sang đồ thị thưa tiết kiệm bộ nhớ",
        27,
        _notes(
            "[11:00–11:45 | 45s]",
            "3 click: 4 Đóng góp → 4 Hạn chế → Hướng phát triển.",
            "Em xin tổng kết thẳng thắn và gọn gàng: đề án mang lại 4 đóng góp thực chất về quy trình CNN–GAT, nguyên tắc đặt tọa độ 2D sau GAT (+1,33%), đánh giá cả độ đúng lẫn công sức sửa tay và công bố minh bạch cả kết quả chưa đạt kỳ vọng. "
            "Bốn hạn chế hiện tại gồm giới hạn 1 lượt chạy 100 epoch, một số cấu hình đổi nhiều yếu tố, dùng chung tập 2014 và chi phí bộ nhớ. "
            "Hướng tiếp theo là chạy lặp nhiều lượt, tách thử nghiệm độc lập và chuyển sang đồ thị thưa nối các cặp ngoặc ở xa.",
            "Chuyển sang lời cảm ơn Hội đồng."
        ),
    )
    v24 = _add_video_fit(s24, _vid("vid_24_sparse_future.mp4"), _pic("ann_08_sparse_future.png"), 0.50, 1.12, 6.02, 3.16, pad_border=True)

    r_road = _rect(s24, 0.50, 4.56, 6.02, 2.30, WHITE, AMBER, rounded=True, adj=0.06, line_pt=1.5)
    t_road = _text(s24, 0.76, 4.70, 5.50, 0.36, "Hướng phát triển ưu tiên", size=15, bold=True, color=AMBER)
    b_road = _bullets(s24, 0.76, 5.10, 5.50, 1.62, [
        ("1. Đáng tin cậy hơn:", "Tách tập chọn mô hình, chạy lặp 3–5 lượt."),
        ("2. Tách lẻ yếu tố:", "Thử nghiệm riêng từng thay đổi nhỏ."),
        ("3. Đồ thị thưa:", "Giảm bộ nhớ, nối cặp ngoặc ở xa."),
        ("4. Huấn luyện dài:", "Tăng epoch kèm giảm tốc độ học."),
    ], size=13.0, space_after=6, lead_color=AMBER)

    r_con = _rect(s24, 6.86, 1.12, 5.97, 2.74, SOFT_GREEN, GREEN, rounded=True, adj=0.06, line_pt=1.6)
    t_con = _text(s24, 7.12, 1.26, 5.45, 0.38, "✓  4 Đóng góp chính", size=15.5, bold=True, color=GREEN)
    b_con = _bullets(s24, 7.12, 1.72, 5.45, 1.98, [
        ("Hệ thống:", "Quy trình CNN–GAT + ứng dụng thực tế."),
        ("Thiết kế:", "Đặt tọa độ 2D sau GAT (+1,33%)."),
        ("Đánh giá:", "Đo cả độ đúng lẫn công sức sửa tay."),
        ("Minh bạch:", "Báo cáo cả cấu hình chưa đạt kỳ vọng."),
    ], size=13.4, space_after=8, lead_color=GREEN)

    r_lim = _rect(s24, 6.86, 4.14, 5.97, 2.72, SOFT_RED, RED, rounded=True, adj=0.06, line_pt=1.5)
    t_lim = _text(s24, 7.12, 4.28, 5.45, 0.38, "⚠  4 Hạn chế thẳng thắn", size=15.5, bold=True, color=RED)
    b_lim = _bullets(s24, 7.12, 4.74, 5.45, 1.96, [
        ("Ngân sách:", "Mới chạy 1 lượt trong 100 epochs."),
        ("Tổ hợp:", "M4, M5 đổi nhiều yếu tố cùng lúc."),
        ("Tập 2014:", "Dùng chung chọn mô hình và kiểm thử."),
        ("Bộ nhớ:", "Kết nối dày tốn bộ nhớ GPU với ảnh dài."),
    ], size=13.4, space_after=8, lead_color=RED)

    add_fade_entrance_animations(s24, [
        group_ids(r_con, t_con, b_con),
        group_ids(r_lim, t_lim, b_lim),
        group_ids(r_road, t_road, b_road),
    ], autoplay_video_spids=[v24.shape_id])

    # =========================================================================
    # SLIDE 25: Closing Hero (sạch bóng tên file code!)
    # =========================================================================
    s25 = prs.slides.add_slide(prs.slide_layouts[6])
    s25.shapes.add_picture(str(_pic("img_01_cover_bg.jpg")), Inches(0), Inches(0), width=Inches(13.333), height=Inches(7.5))
    s25.shapes.add_picture(str(_pic("cover_scrim_left.png")), Inches(0), Inches(0), width=Inches(13.333), height=Inches(7.5))
    v25 = s25.shapes.add_movie(
        str(_vid("vid_01_cover_right.mp4")),
        Inches(8.85), Inches(0.0), width=Inches(4.483), height=Inches(7.5),
        poster_frame_image=str(_vid("poster_01_cover_right.jpg")),
        mime_type="video/mp4",
    )
    _rect(s25, 0, 0, 0.24, 7.5, AMBER)
    _rect(s25, 0.72, 0.68, 0.94, 0.94, WHITE, CYAN, rounded=True, adj=0.5, line_pt=1.5)
    _add_pic_fit(s25, _pic("logo_hcmute.png"), 0.80, 0.76, 0.78, 0.78)
    _text(s25, 1.88, 0.84, 6.80, 0.64, "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH\nĐề án Thạc sĩ Khoa học Máy tính — Đợt 4/2026", size=13.2, bold=True, color=RGBColor(186, 230, 253))
    _text(s25, 0.72, 2.24, 7.95, 1.55, "XIN TRÂN TRỌNG CẢM ƠN\nQUÝ THẦY CÔ TRONG HỘI ĐỒNG!", size=32.5, bold=True, color=WHITE, line_spacing=1.15)
    _text(s25, 0.72, 3.92, 7.9, 0.86, "Em rất mong nhận được những ý kiến đóng góp quý báu\nvà câu hỏi phản biện từ Hội đồng.", size=16.5, color=RGBColor(226, 232, 240), line_spacing=1.35)
    c25_box = _rect(s25, 0.72, 4.96, 8.00, 1.48, NAVY_MID, AMBER, rounded=True, adj=0.06, line_pt=1.6)
    c25_txt = _text(
        s25, 1.00, 5.04, 7.46, 1.32,
        "Phan Hoàng Khải (2531308)  •  GVHD: TS. Bùi Mạnh Quân\n"
        "Sẵn sàng trình diễn trực tiếp ứng dụng và đối chiếu\n"
        "mã nguồn, số liệu khi Hội đồng yêu cầu.",
        size=13.8, color=GOLD_TEXT, line_spacing=1.38, valign=MSO_ANCHOR.MIDDLE,
    )
    _text(s25, 11.4, 7.06, 1.43, 0.28, "28 / 28", size=10, bold=True, color=RGBColor(148, 163, 184), align=PP_ALIGN.RIGHT)
    s25.notes_slide.notes_text_frame.text = _notes(
        "[11:45–12:00 | 15s]",
        "Click 1 hiện hộp sẵn sàng trình diễn & đối chiếu.",
        "Em xin trân trọng cảm ơn Quý Thầy Cô trong Hội đồng đã dành thời gian lắng nghe. Em sẵn sàng trình diễn trực tiếp ứng dụng và giải đáp các câu hỏi phản biện từ Hội đồng.",
        "Bấm tới Slide 29 (ẩn) nếu Hội đồng hỏi số liệu từng năm, đối chiếu cặp M1 vs M3 hoặc MED lỗi nặng M4 vs M1."
    )
    add_slide_transition(s25, kind="fade", speed="med")
    add_fade_entrance_animations(s25, [group_ids(c25_box, c25_txt)], autoplay_video_spids=[v25.shape_id])

    # =========================================================================
    # SLIDE 26: Hidden Q&A Appendix (show="0") — Giữ nguyên bảng đóng băng + bổ sung đối chiếu sắc bén!
    # =========================================================================
    s26 = _content_slide(
        prs, "PHỤ LỤC Q&A (ẨN)", "Bảng số liệu đóng băng M1–M5 & 4 câu chốt phản biện",
        "Chỉ mở khi Hội đồng hỏi sâu từng năm CROHME — khớp 100% RESULTS_FREEZE.md & pred_*.json",
        29,
        _notes(
            "[SLIDE ẨN | TRA CỨU PHẢN BIỆN]",
            "Chỉ mở khi Hội đồng hỏi số liệu chi tiết từng năm.",
            "Đối chiếu cặp M1 vs M3:\n"
            "• 2014 (986): cùng đúng 387 | chỉ M1: 117 | chỉ M3: 95\n"
            "• 2016 (1.147): cùng đúng 478 | chỉ M1: 103 | chỉ M3: 104\n"
            "• 2019 (1.199): cùng đúng 434 | chỉ M1: 148 | chỉ M3: 140\n"
            "MED riêng nhóm lỗi nặng (edit ≥ 3) M4 vs M1:\n"
            "• 2014: 7,06 vs 7,37  |  2016: 7,32 vs 7,65  |  2019: 7,33 vs 7,73 (M4 ít sai kéo dài dây chuyền hơn!)",
            "Giữ giọng điệu bình tĩnh, khiêm tốn và đúng số liệu đóng băng."
        ),
    )
    s26._element.set("show", "0")
    t26 = s26.shapes.add_table(9, 6, Inches(0.50), Inches(1.08), Inches(12.33), Inches(3.26)).table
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
    _style_table(t26, [2.88, 1.89, 1.89, 1.89, 1.89, 1.89], fs=10.5, highlight_row=7, pad_tb=0.05, pad_lr=0.05)

    qas = [
        ("Q1. Đối chiếu cặp M1 vs M3 (2019)?", "Cùng đúng: 434 mẫu.\nChỉ M3 đúng: 140 mẫu.\nChỉ M1 đúng: 148 mẫu."),
        ("Q2. Sao M4 MED < M1 dù ≤2 thấp hơn?", "Nhóm lỗi nặng (≥3) M4 ít sai\nkéo dài hơn M1 ở cả 3 năm\n(2019: 7,33 vs 7,73)."),
        ("Q3. Sao M3 sống khỏe còn M5 sập?", "M5 thêm bias + tăng dropout\n0,1→0,2 trên 2 tầng, khó hội\ntụ trong 100 ep cố định LR."),
        ("Q4. Tập 2014 val=test?", "Selection bias riêng 2014;\ntập 2016 (1.147) và 2019\n(1.199) hoàn toàn độc lập."),
    ]
    qx = 0.50
    for qq, qa in qas:
        _rect(s26, qx, 4.70, 2.88, 1.98, WHITE, BLUE, rounded=True, adj=0.07, line_pt=1.4)
        _text(s26, qx + 0.14, 4.86, 2.60, 0.54, qq, size=11.8, bold=True, color=NAVY)
        _text(s26, qx + 0.14, 5.44, 2.60, 1.12, qa, size=11.5, color=SLATE, line_spacing=1.28)
        qx += 3.15

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    print(f"Saved 26-slide PPTX (CapNhat.txt polish + 60 FPS motion): {output_path} ({output_path.stat().st_size // 1024} KB)")
