"""Keynote-grade 25-slide (+1 hidden Q&A appendix) PPTX builder with OOXML transitions & fade animations."""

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
    """Place an embedded H.264 MP4 centered inside (x,y,w,h) preserving exact aspect ratio."""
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


def _content_slide(prs, section_tag: str, title: str, subtitle: str, num: int, notes: str, total=25):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _rect(s, 0, 0, 13.333, 7.5, BG)
    _rect(s, 0, 0, 13.333, 0.08, NAVY)
    _rect(s, 0.50, 0.19, 1.98, 0.30, SOFT_BLUE, BLUE, rounded=True, adj=0.35, line_pt=1.0)
    _text(
        s, 0.50, 0.19, 1.98, 0.30, section_tag,
        size=9.5, bold=True, color=BLUE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.04, margin_tb=0.0,
    )
    _text(
        s, 2.62, 0.13, 10.21, 0.44, title,
        size=21.5, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.04, margin_tb=0.0,
    )
    _text(
        s, 0.50, 0.56, 12.33, 0.30, subtitle,
        size=12.5, color=MUTED, valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.02, margin_tb=0.0,
    )
    _rect(s, 0.50, 0.92, 12.33, 0.018, BORDER)
    # Footer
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
    _text(s, 11.4, 7.06, 1.43, 0.28, f"{num} / 25", size=10, bold=True, color=RGBColor(148, 163, 184), align=PP_ALIGN.RIGHT)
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
    # SLIDE 1: Hero Cover (Bespoke cover artwork + Live 30 FPS right GNN panel + Official HCMUTE Logo)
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
        "[00:00–00:25 | 25s]",
        "Click 1 hiện hộp thông tin học viên & GVHD.",
        "Kính thưa Chủ tịch Hội đồng và Quý Thầy Cô. Em là Phan Hoàng Khải, mã học viên 2531308, lớp KMT25A. "
        "Hôm nay em xin trân trọng báo cáo đề án Thạc sĩ ngành Khoa học máy tính: Nghiên cứu mô hình lai CNN–GNN trong nhận dạng biểu thức toán học viết tay, "
        "dưới sự hướng dẫn của Tiến sĩ Bùi Mạnh Quân.",
        "Mời Quý Thầy Cô xem ngay 5 thành quả nổi bật mà em đã hoàn thiện trong đề án."
    )
    add_slide_transition(s1, kind="fade", speed="med")
    add_fade_entrance_animations(s1, [group_ids(s1_box, s1_l, s1_r)], autoplay_video_spids=[v1.shape_id])

    # =========================================================================
    # SLIDE 2: Hero Achievements Showcase — 5 Thành quả Tự hào của Đề án
    # =========================================================================
    s2 = _content_slide(
        prs, "THÀNH QUẢ NỔI BẬT", "5 Thành quả cốt lõi tôi tự hào nhất từ đề án",
        "Từ thiết kế kiến trúc, huấn luyện 5 mô hình thực nghiệm, kiểm toán dữ liệu đến ứng dụng Demo chạy thật",
        2,
        _notes(
            "[00:25–00:55 | 30s]",
            "5 click mượt — mỗi click hiện 1 thành quả (5–6 giây/thẻ).",
            "Trước khi đi vào chi tiết, em xin điểm 5 thành quả tâm đắc nhất. "
            "(Click 1) Em đã xây dựng trọn bộ 5 cấu hình M1–M5 end-to-end trên 12.168 mẫu CROHME thật. "
            "(Click 2) Phát hiện thực nghiệm sạch nhất M2→M3: đặt 2D PE sau GAT giúp phục hồi +1,33 điểm phần trăm. "
            "(Click 3) Mô hình chính M3 dẫn đầu nhóm GAT, đạt 50,74% trên CROHME 2016 và dẫn đầu cả ExpRate ≤2 (77,98%) lẫn MED (2,02) trên CROHME 2019. "
            "(Click 4) Cấu hình M4 giảm MED Macro xuống thấp nhất 2,06 trên 3.332 mẫu, rất hữu ích cho hậu kiểm thực tế. "
            "(Click 5) Em đã hoàn thiện ứng dụng Demo Expression Page Explorer chạy checkpoint thật và khóa dấu vết Provenance 100% minh bạch.",
            "Chuyển sang lộ trình 5 phần trình bày trong đúng 12 phút."
        ),
    )
    top_cards = [
        ("01", "5 Mô hình M1–M5", "Pipeline CNN–GAT hoàn chỉnh\ntrên 12.168 mẫu CROHME thật", NAVY, WHITE),
        ("02", "+1,33 đpt", "Đặt 2D PE sau GAT (M2 → M3)\nĐối chứng 1 biến sạch nhất", BLUE, SOFT_BLUE),
        ("03", "50,74% | 77,98%", "M3: 2016 ExpRate | 2019 ≤2 lỗi\nMED thấp nhất 2019: 2,02", TEAL, WHITE),
    ]
    bot_cards = [
        ("04", "MED 2,06 thấp nhất", "M4 dẫn đầu toàn bảng trên 3.332 mẫu test\nGiảm công sức sửa tay 1–2 token khi hậu kiểm", GREEN, SOFT_GREEN),
        ("05", "Demo App + Provenance", "Expression Page Explorer chạy checkpoint thật\nKhóa run ID, commit, SHA-256 & negative results", AMBER, SOFT_AMBER),
    ]
    s2_groups = []
    cx = 0.50
    for badge, hero, desc, col, bg_col in top_cards:
        sh_card = _rect(s2, cx, 1.38, 3.91, 2.40, bg_col, col, rounded=True, adj=0.06, line_pt=1.8)
        sh_bar = _rect(s2, cx, 1.38, 3.91, 0.14, col, col)
        sh_bg = _rect(s2, cx + 1.64, 1.68, 0.62, 0.38, col, col, rounded=True, adj=0.25)
        sh_no = _text(s2, cx + 1.64, 1.68, 0.62, 0.38, badge, size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0)
        sh_hero = _text(s2, cx + 0.18, 2.16, 3.55, 0.62, hero, size=26.5, bold=True, color=col, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        sh_desc = _text(s2, cx + 0.18, 2.86, 3.55, 0.78, desc, size=14.8, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.26)
        s2_groups.append(group_ids(sh_card, sh_bar, sh_bg, sh_no, sh_hero, sh_desc))
        cx += 4.21

    bx = 0.62
    for badge, hero, desc, col, bg_col in bot_cards:
        sh_card = _rect(s2, bx, 4.14, 5.86, 2.40, bg_col, col, rounded=True, adj=0.06, line_pt=1.8)
        sh_bar = _rect(s2, bx, 4.14, 5.86, 0.14, col, col)
        sh_bg = _rect(s2, bx + 2.62, 4.44, 0.62, 0.38, col, col, rounded=True, adj=0.25)
        sh_no = _text(s2, bx + 2.62, 4.44, 0.62, 0.38, badge, size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0)
        sh_hero = _text(s2, bx + 0.24, 4.92, 5.38, 0.60, hero, size=26.5, bold=True, color=col, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        sh_desc = _text(s2, bx + 0.24, 5.60, 5.38, 0.80, desc, size=15.0, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.26)
        s2_groups.append(group_ids(sh_card, sh_bar, sh_bg, sh_no, sh_hero, sh_desc))
        bx += 6.23
    add_fade_entrance_animations(s2, s2_groups)

    # =========================================================================
    # SLIDE 3: Visual Agenda (5-chapter roadmap, 12m00 budget)
    # =========================================================================
    s3 = _content_slide(
        prs, "LỘ TRÌNH TRÌNH BÀY", "5 Phần trọng tâm trong 12 phút báo cáo",
        "Từ bài toán không gian 2D → Kiến trúc CNN–GAT → Giao thức kiểm toán → Kết quả & Demo → Tầm nhìn",
        3,
        _notes(
            "[00:55–01:10 | 15s]",
            "2 click: Click 1 hiện Phần 01–03; Click 2 hiện Phần 04–05.",
            "Bài trình bày gồm 5 phần ngắn gọn. Phần 1 nêu bài toán HMER 2D→1D và 4 câu hỏi nghiên cứu. "
            "Phần 2 đi sâu vào kiến trúc DenseNet + Feature-Grid GAT và vị trí 2D PE. "
            "Phần 3 trình bày dữ liệu CROHME và hồ sơ kiểm toán. "
            "(Click 2) Phần 4 là trọng tâm thực nghiệm, phân tích lỗi thật và Demo ứng dụng. "
            "Phần 5 khép lại bằng đóng góp, hạn chế minh bạch và hướng Sparse GAT.",
            "Bắt đầu ngay vào Phần 1: bài toán HMER đòi hỏi hiểu cấu trúc không gian 2D."
        ),
    )
    agenda = [
        ("01", "Bối cảnh &\nMục tiêu", "Slide 4–6\n~1m 25s", "HMER 2D → 1D\nGrid vs Symbol\n4 câu hỏi RQ1–4", BLUE),
        ("02", "Kiến trúc\nCNN–GAT", "Slide 7–13\n~3m 35s", "Pipeline 5 khối\nGrid 8 hướng\nPE trước vs sau", NAVY),
        ("03", "Dữ liệu &\nGiao thức", "Slide 14–16\n~1m 20s", "12.168 mẫu thật\nCấu hình M1–M5\nHồ sơ Provenance", TEAL),
        ("04", "Kết quả,\nLỗi & Demo", "Slide 17–23\n~4m 05s", "ExpRate & MED\nẢnh thật M3 thắng\nDemo Expression", AMBER),
        ("05", "Kết luận &\nLộ trình", "Slide 24–25\n~1m 25s", "Đóng góp cốt lõi\nHạn chế minh bạch\nSparse GAT O(N)", GREEN),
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
        c_ds = _text(s3, ax + 0.10, 4.56, 2.04, 1.44, desc, size=14.2, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.42)
        col_groups.append(group_ids(c_bg, c_hd, c_no, c_ti, c_mb, c_mt, c_ds))
        ax += 2.52
    add_fade_entrance_animations(s3, [sum(col_groups[:3], []), sum(col_groups[3:], [])])

    # =========================================================================
    # SLIDE 4: HMER 2D -> 1D (Annotated Nano Banana visual)
    # =========================================================================
    s4 = _content_slide(
        prs, "PHẦN 01 • BỐI CẢNH", "HMER phải hiểu cấu trúc 2D, không chỉ đọc từng ký tự",
        "Chỉ sai một dấu ngoặc nhọn hay chỉ số là cả công thức LaTeX mất điểm tuyệt đối (ExpRate = 0%)",
        4,
        _notes(
            "[01:10–01:40 | 30s]",
            "3 click hiện lần lượt 3 thẻ thách thức bên dưới sau khi chỉ hình.",
            "Khác với OCR văn bản 1 dòng, nhận dạng công thức toán phải chuyển nét viết tay 2D thành cây quan hệ rồi mới sinh chuỗi LaTeX 1D. "
            "(Click 1) Nét viết rất biến thiên về kích thước và độ nghiêng. "
            "(Click 2) Các quan hệ phân số, mũ, căn, tích phân lồng sâu nhiều tầng. "
            "(Click 3) Vì ExpRate chỉ tính khớp 100%, em đo thêm MED để thấy rõ độ bảo toàn cấu trúc.",
            "Từ đó đặt câu hỏi: đưa cấu trúc đồ thị vào như thế nào cho gọn và thực tế?"
        ),
    )
    v4 = _add_video_fit(s4, _vid("vid_04_hmer_2d_to_1d.mp4"), _pic("ann_02_hmer_2d_to_1d.png"), 0.50, 1.08, 12.33, 4.44, pad_border=True)
    chips = [
        ("Biến thiên nét viết", "Cỡ chữ, độ nghiêng,\nkhoảng cách rất đa dạng.", BLUE),
        ("Quan hệ lồng ghép 2D", "Phân số, mũ, căn thức\ntạo cây cấu trúc sâu.", TEAL),
        ("Đánh giá khắt khe", "ExpRate đòi khớp 100%\n→ Cần đo thêm MED.", AMBER),
    ]
    cx = 0.50
    s4_groups = []
    for ct, cd, cc in chips:
        sh_r = _rect(s4, cx, 5.76, 3.91, 1.12, WHITE, cc, rounded=True, adj=0.09, line_pt=1.5)
        sh_t = _text(s4, cx + 0.18, 5.86, 3.55, 0.34, ct, size=14.5, bold=True, color=cc)
        sh_d = _text(s4, cx + 0.18, 6.22, 3.55, 0.58, cd, size=13.5, color=SLATE, line_spacing=1.18)
        s4_groups.append(group_ids(sh_r, sh_t, sh_d))
        cx += 4.21
    add_fade_entrance_animations(s4, s4_groups, autoplay_video_spids=[v4.shape_id])

    # =========================================================================
    # SLIDE 5: Research Gap (Annotated visual + concise comparison strip)
    # =========================================================================
    s5 = _content_slide(
        prs, "PHẦN 01 • KHOẢNG TRỐNG", "Symbol Layout Graph vs Feature-Grid Graph (Hướng đề xuất)",
        "Cầu nối gọn nhẹ giữa CNN–Transformer học ngầm và Symbol Graph phụ thuộc nhãn bounding box",
        5,
        _notes(
            "[01:40–02:10 | 30s]",
            "Click 1 hiện dải định vị đóng góp màu hổ phách bên dưới.",
            "Bên trái là hướng Symbol Layout Graph rất mạnh nhưng thường cần phân đoạn ký hiệu hoặc nhãn bounding box. "
            "Bên phải là hướng em chọn: Feature-Grid Graph xây thẳng trên lưới feature map CNN 8 hướng, không cần nhãn ký hiệu phụ. "
            "(Click 1) Em định vị rất minh bạch trên nền TAMER (AAAI 2025): đề án kiểm chứng hiệu quả và thứ tự 2D PE của Feature-Grid GAT, không thay thế Symbol Graph.",
            "Cụ thể hóa thành 4 câu hỏi nghiên cứu RQ1–RQ4 ngay sau đây."
        ),
    )
    v5 = _add_video_fit(s5, _vid("vid_05_grid_vs_symbol.mp4"), _pic("ann_03_grid_vs_symbol.png"), 0.50, 1.08, 12.33, 4.62, pad_border=True)
    b5 = _rect(s5, 0.50, 5.96, 12.33, 0.90, SOFT_AMBER, AMBER, rounded=True, adj=0.10, line_pt=1.5)
    t5 = _text(
        s5, 0.78, 6.02, 11.77, 0.78,
        "Định vị trung thực (Mục 2.4):  Kế thừa TAMER (AAAI 2025) để khảo sát Feature-Grid GAT + 2D PE — không đòi hỏi nhãn BBox ký hiệu phụ.",
        size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s5, [group_ids(b5, t5)], autoplay_video_spids=[v5.shape_id])

    # =========================================================================
    # SLIDE 6: Objectives, RQ1-RQ4 & Scope
    # =========================================================================
    s6 = _content_slide(
        prs, "PHẦN 01 • MỤC TIÊU", "Bốn câu hỏi nghiên cứu (RQ1–RQ4) & Phạm vi đề án",
        "Mỗi câu hỏi đều gắn trực tiếp với cặp đối chứng M1–M5 và dữ liệu đo lường rõ ràng",
        6,
        _notes(
            "[02:10–02:40 | 30s]",
            "3 click: Trong phạm vi → Ngoài phạm vi → Mục tiêu cốt lõi.",
            "Đề án thiết kế 4 câu hỏi rõ ràng. Trong đó RQ2 (M2 so với M3) là đối chứng sạch nhất vì chỉ đổi vị trí 2D PE. "
            "RQ3 và RQ4 là so sánh cấp cấu hình giúp khám phá cả điểm mạnh M4 lẫn kết quả âm M5. "
            "(Click 1) Trong phạm vi: HMER ngoại tuyến, Feature-Grid GAT, kiểm toán Provenance. "
            "(Click 2) Ngoài phạm vi: online stroke, BBox ký hiệu, kiểm tra ngữ nghĩa CAS. "
            "(Click 3) Mục tiêu lớn nhất là báo cáo trung thực cả thành công lẫn bài học thất bại.",
            "Bây giờ em bước sang Phần 2: chi tiết kiến trúc đề xuất."
        ),
    )
    tbl = s6.shapes.add_table(5, 4, Inches(0.50), Inches(1.18), Inches(7.92), Inches(4.56)).table
    rows6 = [
        ["Câu hỏi nghiên cứu", "Cặp đo", "Chỉ số", "Thiết kế"],
        ["RQ1: GAT vượt baseline?", "M1 vs M3", "ExpRate, MED", "Giữ M1 làm mốc"],
        ["RQ2: PE trước hay sau GAT?", "M2 vs M3", "ExpRate", "SẠCH NHẤT (1 biến)"],
        ["RQ3: M4 giảm MED?", "M3 vs M4", "MED, ≤2", "Đổi 4 biến cùng lúc"],
        ["RQ4: 2L/8H có tốt hơn?", "M4 vs M5", "ExpRate, MED", "Negative result M5"],
    ]
    for r, row in enumerate(rows6):
        for c, val in enumerate(row):
            tbl.cell(r, c).text = val
    _style_table(tbl, [2.72, 1.32, 1.48, 2.40], fs=12.5, highlight_row=2, pad_tb=0.07)

    r_in = _rect(s6, 8.74, 1.18, 4.09, 2.14, SOFT_BLUE, BLUE, rounded=True, adj=0.06, line_pt=1.5)
    t_in = _text(s6, 8.98, 1.32, 3.61, 0.36, "✓  Trong phạm vi", size=15, bold=True, color=BLUE)
    b_in = _bullets(s6, 8.98, 1.76, 3.61, 1.46, [
        ("", "HMER ngoại tuyến ảnh 1 kênh."),
        ("", "DenseNet + Grid 8 hướng + GAT."),
        ("", "Kiểm toán Provenance & lỗi JSON."),
    ], size=14.2, space_after=10)

    r_out = _rect(s6, 8.74, 3.60, 4.09, 2.14, SOFT_RED, RED, rounded=True, adj=0.06, line_pt=1.5)
    t_out = _text(s6, 8.98, 3.74, 3.61, 0.36, "✕  Ngoài phạm vi", size=15, bold=True, color=RED)
    b_out = _bullets(s6, 8.98, 4.18, 3.61, 1.46, [
        ("", "Không nhận nét bút online."),
        ("", "Không BBox ký hiệu / SLG."),
        ("", "Không giải toán bằng CAS."),
    ], size=14.2, space_after=10)

    r_goal = _rect(s6, 0.50, 6.02, 12.33, 0.84, NAVY, NAVY, rounded=True, adj=0.09)
    t_goal = _text(
        s6, 0.78, 6.10, 11.77, 0.68,
        "Mục tiêu cốt lõi:  Thiết lập pipeline Feature-Grid GAT minh bạch — tôn vinh phát hiện đúng, giữ nguyên kết quả âm.",
        size=14.5, bold=True, color=GOLD_TEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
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
        prs, "02", "Kiến trúc đề xuất:\nCNN–Grid Graph/GAT\nTransformer Decoder",
        "Hành trình từ ảnh xám viết tay qua DenseNet,\nđồ thị 8 hướng, 2D PE đến chuỗi LaTeX",
        "• Pipeline 5 khối\n• DenseNet (theo mã nguồn)\n• Grid Graph 8 hướng\n• PE trước vs sau GAT\n• Relative Bias & ARM",
        7,
        _notes(
            "[02:40–02:45 | 5s]",
            "Hiệu ứng trượt sang ngang; Click 1 hiện danh mục bên phải.",
            "Phần 2 trình bày toàn bộ kiến trúc hệ thống và các điểm kiểm toán sát mã nguồn.",
            "Xem bức tranh tổng thể 5 khối ở Slide 8."
        ),
    )

    # =========================================================================
    # SLIDE 8: Full Pipeline Hero (Annotated Nano Banana 5-module visual)
    # =========================================================================
    s8 = _content_slide(
        prs, "PHẦN 02 • KIẾN TRÚC", "Pipeline 5 khối: DenseNet → Grid GAT → 2D PE → Decoder",
        "Điểm nhấn thiết kế nằm ở khối ④: cộng 2D Positional Encoding sau khi GAT hoàn tất truyền tin",
        8,
        _notes(
            "[02:45–03:25 | 40s]",
            "2 click: hiện dòng tensor khối 1–3, rồi khối 4–5 (khối 4 viền xanh lá).",
            "Hệ thống chạy hoàn toàn end-to-end từ ảnh xám sang LaTeX. "
            "(Click 1) Ảnh được DenseNet rút xuống 1/16 kích thước với 256 kênh, rồi trải phẳng thành N=H×W nút đồ thị. "
            "(Click 2) Điểm nhấn của M3 là GAT tổng hợp lân cận 8 hướng trước, sau đó mới cộng 2D PE để đưa vào Transformer Decoder sinh logits hai chiều L2R và R2L.",
            "Đi sâu vào khối đầu tiên: DenseNet Encoder khớp 100% mã nguồn."
        ),
    )
    v8 = _add_video_fit(s8, _vid("vid_08_pipeline_hero.mp4"), _pic("ann_04_pipeline_hero.png"), 0.50, 1.08, 12.33, 4.30, pad_border=True)
    flow = [
        ("B×1×H₀×W₀", "Ảnh xám + mask"),
        ("B×256×H×W", "H≈⌈H₀/16⌉"),
        ("B×HW×256", "Trải N nút"),
        ("B×H×W×256", "GAT → cộng 2D PE"),
        ("2B×T×113", "Logits L2R/R2L"),
    ]
    fx = 0.50
    f_groups = []
    for idx, (ft, fs) in enumerate(flow):
        col = GREEN if idx == 3 else BLUE
        bg = SOFT_GREEN if idx == 3 else WHITE
        sh_r = _rect(s8, fx, 5.66, 2.22, 1.18, bg, col, rounded=True, adj=0.10, line_pt=1.8 if idx == 3 else 1.4)
        sh_t = _text(s8, fx + 0.06, 5.82, 2.10, 0.38, ft, size=12, bold=True, color=NAVY, font=MONO_FONT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        sh_s = _text(s8, fx + 0.06, 6.26, 2.10, 0.44, fs, size=12.5, bold=(idx == 3), color=col if idx == 3 else MUTED, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        ids = group_ids(sh_r, sh_t, sh_s)
        if idx < 4:
            sh_arr = _text(s8, fx + 2.22, 6.02, 0.30, 0.42, "→", size=18, bold=True, color=AMBER, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0)
            ids.append(int(sh_arr.shape_id))
        f_groups.append(ids)
        fx += 2.52
    add_fade_entrance_animations(s8, [sum(f_groups[:3], []), sum(f_groups[3:], [])], autoplay_video_spids=[v8.shape_id])

    # =========================================================================
    # SLIDE 9: DenseNet Encoder (300-DPI Matplotlib diagram)
    # =========================================================================
    s9 = _content_slide(
        prs, "PHẦN 02 • ENCODER CNN", "Bộ mã hóa DenseNet — Khớp 100% mã nguồn encoder.py",
        "Khai thác kết nối dày đặc (k=24, 3 blocks × 16 layers) kèm mặt nạ giảm mẫu đồng bộ",
        9,
        _notes(
            "[03:25–03:55 | 30s]",
            "Click 1 hiện dải chốt vai trò chiếu 1×1 và mặt nạ padding.",
            "DenseNet trong encoder.py thực thi chuỗi Conv → BN → ReLU → Dropout(0,2) qua 3 dense block. "
            "Em đã kiểm toán trực tiếp và hiệu đính chính xác công thức này trong Chương 3 đề án. "
            "(Click 1) Cuối cùng Conv 1×1 chiếu về 256 kênh, mặt nạ out_mask khóa sạch các ô padding để đồ thị không bị nhiễu.",
            "Sang khối cốt lõi thứ hai: Grid Graph 8 hướng và lớp GAT."
        ),
    )
    v9 = _add_video_fit(s9, _vid("vid_09_densenet_flow.mp4"), _pic("chart_densenet_tensor.png"), 0.50, 1.08, 12.33, 4.62, pad_border=True)
    b9 = _rect(s9, 0.50, 5.96, 12.33, 0.90, SOFT_BLUE, BLUE, rounded=True, adj=0.10, line_pt=1.5)
    t9 = _text(
        s9, 0.78, 6.02, 11.77, 0.78,
        "Chiếu 1×1 về d = 256 kênh  •  Mặt nạ out_mask chặn tuyệt đối ô padding khỏi truyền tin GAT & Cross-Attention.",
        size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s9, [group_ids(b9, t9)], autoplay_video_spids=[v9.shape_id])

    # =========================================================================
    # SLIDE 10: 8-Neighbor Grid Graph & GAT (Annotated artwork + Code box)
    # =========================================================================
    s10 = _content_slide(
        prs, "PHẦN 02 • GRID GRAPH & GAT", "Grid Graph 8 hướng & Vector Attention dùng chung",
        "Mỗi ô feature map là một nút; nối 8 hướng + self-loop; ngắt toàn bộ cạnh tới vùng padding",
        10,
        _notes(
            "[03:55–04:35 | 40s]",
            "2 click: Click 1 hiện thẻ tóm tắt thiết kế; Click 2 hiện khung mã nguồn thực tế.",
            "Bên trái minh họa trực quan 1 ô tâm nhìn 8 hướng lân cận cộng chính nó, và cắt sạch liên kết với ô padding xám. "
            "(Click 1) Đầu ra GAT cộng residual và chuẩn hóa LayerNorm; vector chú ý self.a dùng chung giữa các head giúp tiết kiệm tham số. "
            "(Click 2) Dưới đây là đúng các dòng code trong gat.py và encoder.py chứng minh triển khai minh bạch.",
            "Tiếp theo là phát hiện kiến trúc thú vị nhất của đề án: đặt 2D PE ở đâu?"
        ),
    )
    v10 = _add_video_fit(s10, _vid("vid_10_grid_8neighbor.mp4"), _pic("ann_05_grid_8neighbor.png"), 0.50, 1.12, 6.95, 5.74, pad_border=True)
    r10 = _rect(s10, 7.76, 1.12, 5.07, 2.86, WHITE, BORDER, rounded=True, adj=0.05, line_pt=1.4)
    t10 = _text(s10, 8.04, 1.28, 4.52, 0.38, "Thiết kế thực tế (encoder.py & gat.py)", size=15.5, bold=True, color=NAVY)
    b10 = _bullets(s10, 8.04, 1.76, 4.52, 2.08, [
        ("Chỉ số nút:", "i = r·W + c, tổng N = H·W."),
        ("Residual + LN:", "X_G = LN(X + GAT(X, A))."),
        ("Shared self.a:", "Cộng e₁ + e₂, gọn nhẹ bộ nhớ."),
        ("ELU + Dropout:", "Giữa 2 lớp GAT (M3, M5)."),
    ], size=14.2, space_after=10)

    c10_box = _rect(s10, 7.76, 4.24, 5.07, 2.62, RGBColor(15, 23, 42), CYAN, rounded=True, adj=0.05, line_pt=1.8)
    c10_txt = s10.shapes.add_textbox(Inches(7.98), Inches(4.42), Inches(4.64), Inches(2.26))
    tf10 = c10_txt.text_frame
    tf10.word_wrap = True
    tf10.vertical_anchor = MSO_ANCHOR.MIDDLE
    code_lines = [
        ("# gat.py:28, 117-125", RGBColor(148, 163, 184), False),
        ("self.a = Param(2*d_k, 1)", RGBColor(241, 245, 249), True),
        ("e = (Wh@a1) + (Wh@a2).T", RGBColor(241, 245, 249), True),
        ("# encoder.py:242-247", RGBColor(148, 163, 184), False),
        ("adj.masked_fill_(pad, 0)", RGBColor(241, 245, 249), True),
        ("adj[:, idx, idx] = 1", RGBColor(186, 230, 253), True),
    ]
    for ci, (ln_txt, ln_col, ln_bold) in enumerate(code_lines):
        p = tf10.paragraphs[0] if ci == 0 else tf10.add_paragraph()
        p.line_spacing = 1.32
        r = p.add_run()
        r.text = ln_txt
        r.font.name = MONO_FONT
        r.font.size = Pt(13.2)
        r.font.bold = ln_bold
        r.font.color.rgb = ln_col
    add_fade_entrance_animations(s10, [group_ids(r10, t10, b10), group_ids(c10_box, c10_txt)], autoplay_video_spids=[v10.shape_id])

    # =========================================================================
    # SLIDE 11: PE Order Before vs After (Annotated artwork)
    # =========================================================================
    s11 = _content_slide(
        prs, "PHẦN 02 • PHÁT HIỆN CỐT LÕI", "Đặt 2D PE trước GAT (M2) hay sau GAT (M3)?",
        "Đối chứng 1 biến sạch nhất (cùng 2L/8H) giải thích vì sao M3 phục hồi +1,33 điểm phần trăm",
        11,
        _notes(
            "[04:35–05:15 | 40s]",
            "Click 1 hiện bài học kiến trúc màu xanh lá bên dưới.",
            "Đây là phát hiện em tâm đắc nhất. Khi đặt 2D PE trước GAT (M2), tín hiệu tọa độ bị hòa trộn qua các tầng tổng hợp lân cận làm nhòe ranh giới không gian. "
            "Khi chuyển 2D PE ra sau GAT (M3), đồ thị chỉ trao đổi đặc trưng thị giác thuần túy rồi mới gắn lưới tọa độ sắc nét trước Decoder. "
            "(Click 1) Kết quả: M3 phục hồi +1,33 đpt Macro ExpRate so với M2.",
            "Bước tiếp theo: thử bổ sung thiên kiến vị trí tương đối 9 hướng (M4/M5)."
        ),
    )
    v11 = _add_video_fit(s11, _vid("vid_11_pe_before_after.mp4"), _pic("ann_06_pe_before_after.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b11 = _rect(s11, 0.50, 5.96, 12.33, 0.90, SOFT_GREEN, GREEN, rounded=True, adj=0.10, line_pt=1.8)
    t11 = _text(
        s11, 0.78, 6.02, 11.77, 0.78,
        "Bài học vàng:  GAT tổng hợp thị giác thuần túy trước → Cộng 2D PE ngay trước Decoder giữ tọa độ sắc nét (+1,33 đpt).",
        size=14.2, bold=True, color=GREEN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s11, [group_ids(b11, t11)], autoplay_video_spids=[v11.shape_id])

    # =========================================================================
    # SLIDE 12: Relative Bias & Over-smoothing Hypothesis (Annotated artwork)
    # =========================================================================
    s12 = _content_slide(
        prs, "PHẦN 02 • COORD-AWARE GAT", "Relative Bias 9 hướng (M4/M5) & Giả thuyết Over-smoothing",
        "Bổ sung thiên kiến hướng tương đối cục bộ (Δr, Δc) ∈ {−1, 0, +1}² trước LeakyReLU(0,2)",
        12,
        _notes(
            "[05:15–05:50 | 35s]",
            "Click 1 hiện dải lưu ý thiết kế khoa học màu hổ phách.",
            "M4 và M5 thêm bảng tham số bias cho 9 hướng lân cận để phân biệt rõ trên/dưới/trái/phải ngay khi tính trọng số chú ý. "
            "Tuy nhiên khi mở rộng lên 2 lớp 8 head ở M5, độ chính xác sụt mạnh — em đề xuất giả thuyết over-smoothing cần kiểm chứng. "
            "(Click 1) Em nhấn mạnh minh bạch: M3→M4 đổi đồng thời 4 yếu tố nên chưa quy riêng hiệu quả cho bias.",
            "Khối cuối cùng của kiến trúc là Transformer Decoder được giữ cố định."
        ),
    )
    v12 = _add_video_fit(s12, _vid("vid_12_bias_oversmooth.mp4"), _pic("ann_07_bias_oversmooth.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b12 = _rect(s12, 0.50, 5.96, 12.33, 0.90, SOFT_AMBER, AMBER, rounded=True, adj=0.10, line_pt=1.5)
    t12 = _text(
        s12, 0.78, 6.02, 11.77, 0.78,
        "Thận trọng khoa học:  M3→M4 đổi 4 biến (bias, 2L→1L, 8H→4H, drop 0,1→0,2); Over-smoothing là giả thuyết cần kiểm chứng.",
        size=13.8, bold=True, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s12, [group_ids(b12, t12)], autoplay_video_spids=[v12.shape_id])

    # =========================================================================
    # SLIDE 13: Transformer Decoder + ARM + Bidirectional (Matplotlib diagram)
    # =========================================================================
    s13 = _content_slide(
        prs, "PHẦN 02 • DECODER & LOSS", "Transformer Decoder, Coverage ARM & Huấn luyện hai chiều",
        "Giữ cố định Decoder từ CoMER & TAMER để so sánh hoàn toàn công bằng giữa M1 và M2–M5",
        13,
        _notes(
            "[05:50–06:15 | 25s]",
            "Click 1 hiện dải kiểm toán vocab_size = 113.",
            "Để bảo đảm công bằng tuyệt đối, cả 5 mô hình đều dùng chung Transformer Decoder 3 lớp 8 head, module ARM 5×5 và học hai chiều L2R + R2L. "
            "Mọi khác biệt đo được đều đến từ bộ mã hóa phía trước. "
            "(Click 1) Một chi tiết kiểm toán nhỏ: crohme.yaml cấu hình vocab_size = 113, ghi đè mặc định 114 trong chữ ký hàm.",
            "Chuyển sang Phần 3: bộ dữ liệu CROHME và giao thức thực nghiệm."
        ),
    )
    v13 = _add_video_fit(s13, _vid("vid_13_decoder_arm.mp4"), _pic("chart_decoder_arm.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b13 = _rect(s13, 0.50, 5.96, 12.33, 0.90, SOFT_BLUE, BLUE, rounded=True, adj=0.10, line_pt=1.5)
    t13 = _text(
        s13, 0.78, 6.02, 11.77, 0.78,
        "Kiểm toán config:  vocab_size = 113 (110 ký hiệu + <pad>, <sos>, <eos>) trong crohme.yaml  •  Beam size = 10.",
        size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s13, [group_ids(b13, t13)], autoplay_video_spids=[v13.shape_id])

    # =========================================================================
    # SLIDE 14: Section Divider 03
    # =========================================================================
    _section_divider(
        prs, "03", "Dữ liệu CROHME &\nGiao thức thực nghiệm",
        "12.168 mẫu viết tay thật, 5 cấu hình M1–M5\nvà hồ sơ kiểm toán Provenance toàn diện",
        "• 12.168 mẫu CROHME\n• 4 ảnh thật 2019\n• Bảng M1–M5 & Commit\n• 2×Tesla T4, 100 ep\n• Selection bias 2014",
        14,
        _notes(
            "[06:15–06:20 | 5s]",
            "Hiệu ứng trượt ngang; Click 1 hiện danh mục bên phải.",
            "Phần 3 giúp Hội đồng kiểm tra tính chặt chẽ và khả năng tái lập của toàn bộ thực nghiệm.",
            "Xem phân bố dữ liệu CROHME ở Slide 15."
        ),
    )

    # =========================================================================
    # SLIDE 15: CROHME Splits + Real Handwritten Samples
    # =========================================================================
    s15 = _content_slide(
        prs, "PHẦN 03 • DỮ LIỆU", "Bộ dữ liệu CROHME (12.168 mẫu) & 4 mẫu viết tay thật",
        "Ảnh raster 1 kênh nền đen nét trắng (hiển thị đảo màu rõ nét trên slide)",
        15,
        _notes(
            "[06:20–06:50 | 30s]",
            "Click 1 hiện dải minh bạch SHA-256 và lưu ý tập 2014.",
            "Em huấn luyện trên 8.836 mẫu Train và đánh giá trên 3.332 mẫu Test qua 3 kỳ thi 2014, 2016 và 2019. "
            "Bên phải là 4 ảnh thật trích từ tập CROHME 2019 với đủ độ phức tạp phân số, mũ, căn. "
            "(Click 1) Em công bố minh bạch mã băm SHA-256 và điểm cần cải thiện: datamodule gán 2014 cho cả val và test, riêng 2016 và 2019 độc lập.",
            "Chi tiết 5 cấu hình M1–M5 và môi trường huấn luyện ở Slide 16."
        ),
    )
    _add_pic_fit(s15, _pic("chart_01_crohme_splits.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b15 = _rect(s15, 0.50, 5.96, 12.33, 0.90, SOFT_AMBER, AMBER, rounded=True, adj=0.10, line_pt=1.5)
    t15 = _text(
        s15, 0.78, 6.02, 11.77, 0.78,
        "Minh bạch dữ liệu:  CROHME.zip SHA-256 bc456695...  •  2014 dùng chung val/test; 2016 (1.147) & 2019 (1.199) hoàn toàn độc lập.",
        size=13.8, bold=True, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s15, [group_ids(b15, t15)])

    # =========================================================================
    # SLIDE 16: 5 Configs M1-M5 & Provenance KPI Strip
    # =========================================================================
    s16 = _content_slide(
        prs, "PHẦN 03 • PROVENANCE", "5 Cấu hình M1–M5 & Giao thức huấn luyện đã kiểm toán",
        "Đóng băng Run ID, commit huấn luyện, checkpoint và toàn bộ pred_YYYY.json / errors_YYYY.json",
        16,
        _notes(
            "[06:50–07:35 | 45s]",
            "2 click: Click 1 hiện 4 thẻ KPI cấu hình; Click 2 hiện dải kiểm toán callback.",
            "Em khóa chặt dấu vết cho cả 5 lần chạy trên Kaggle 2×Tesla T4 FP16, 100 epoch, seed=7. "
            "Bảng dưới liệt kê rõ M1 đến M5 kèm commit và run name (M3 chính là defiant-mole-974). "
            "(Click 1) Lưu ý nhỏ từ kiểm toán: milestones [300,350] không kích hoạt trong 100 epoch nên LR Adadelta giữ ở 1,0. "
            "(Click 2) Tham số early_stopping=false chỉ dành cho beam search; checkpoint tốt nhất được chọn theo val_ExpRate.",
            "Bây giờ là phần hấp dẫn nhất: kết quả thực nghiệm, ảnh thật và Demo!"
        ),
    )
    kpis = [
        ("2 × T4 GPU", "Kaggle FP16\n(local: 1 GPU)", NAVY),
        ("100 Epochs", "Seed = 7 (1 run)\nCheck mỗi 2 ep", BLUE),
        ("Adadelta 1,0", "Milestones [300,350]\n→ LR giữ 1,0", TEAL),
        ("Max 320.000", "Dynamic batch ≤8\nBeam = 10", AMBER),
    ]
    kx = 0.50
    kpi_ids = []
    for kv, kd, kc in kpis:
        kr = _rect(s16, kx, 1.12, 2.86, 1.16, kc, kc, rounded=True, adj=0.09)
        kt = _text(s16, kx + 0.10, 1.22, 2.66, 0.44, kv, size=19, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        ks = _text(s16, kx + 0.10, 1.66, 2.66, 0.52, kd, size=11.5, color=RGBColor(241, 245, 249), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        kpi_ids.extend(group_ids(kr, kt, ks))
        kx += 3.15

    t16 = s16.shapes.add_table(6, 6, Inches(0.50), Inches(2.54), Inches(12.33), Inches(3.22)).table
    rows16 = [
        ["Mã", "Vai trò", "Lớp/Head", "Vị trí PE", "Bias / Drop", "Run Name / Commit"],
        ["M1", "Baseline (Mốc gốc)", "Không GAT", "Sau CNN", "—", "W&B 8ivyzmlm / 26318be"],
        ["M2", "Naive PE Before", "2L / 8H", "TRƯỚC GAT", "Không / 0,1", "colorful-moose-173 / c367169"],
        ["M3", "Corrected (Chính)", "2L / 8H", "SAU GAT", "Không / 0,1", "defiant-mole-974 / fd40fe7"],
        ["M4", "Coord-Aware 1L/4H", "1L / 4H", "SAU GAT", "9 hướng / 0,2", "skittish-worm-90 / 8f2af9e"],
        ["M5", "Coord-Aware (Negative)", "2L / 8H", "SAU GAT", "9 hướng / 0,2", "welcoming-dog-350 / 29aa18b"],
    ]
    for r, row in enumerate(rows16):
        for c, val in enumerate(row):
            t16.cell(r, c).text = val
    _style_table(t16, [0.76, 2.95, 1.32, 1.46, 1.64, 4.20], fs=12.0, highlight_row=3, pad_tb=0.06)

    b16 = _rect(s16, 0.50, 6.02, 12.33, 0.84, SOFT_BLUE, BLUE, rounded=True, adj=0.10, line_pt=1.5)
    t16n = _text(
        s16, 0.78, 6.08, 11.77, 0.72,
        "Kiểm toán mã nguồn:  early_stopping: false chỉ điều khiển beam search  •  Lưu best_model.ckpt theo val_ExpRate cao nhất.",
        size=13.8, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s16, [kpi_ids, group_ids(b16, t16n)])

    # =========================================================================
    # SLIDE 17: Section Divider 04
    # =========================================================================
    _section_divider(
        prs, "04", "Kết quả thực nghiệm,\nPhân tích lỗi &\nDemo ứng dụng",
        "Bằng chứng định lượng trên 3.332 mẫu, ảnh thật CROHME 2019 và Expression Page Explorer",
        "• ExpRate 3 năm\n• MED & Dung sai ≤2\n• Waterfall M1→M5\n• 4 mẫu M3 thắng thật\n• 625 lỗi & Demo App",
        17,
        _notes(
            "[07:35–07:40 | 5s]",
            "Hiệu ứng trượt ngang; Click 1 hiện danh mục bên phải.",
            "Chuyển sang Phần 4 — nơi thể hiện toàn bộ kết quả thực nghiệm và ứng dụng chạy thật.",
            "Xem bảng so sánh ExpRate qua 3 kỳ CROHME."
        ),
    )

    # =========================================================================
    # SLIDE 18: ExpRate Across 3 Years (300-DPI Grouped Bar Chart)
    # =========================================================================
    s18 = _content_slide(
        prs, "PHẦN 04 • EXPRATE", "ExpRate 3 năm CROHME: M1 dẫn đầu Macro, M3 nhất nhóm GAT",
        "Tất cả con số được tính lại trực tiếp từ pred_YYYY.json (3.332 mẫu test mỗi mô hình)",
        18,
        _notes(
            "[07:40–08:25 | 45s]",
            "3 click hiện lần lượt 3 thẻ nhận định M1, M3, M5.",
            "Trên biểu đồ cột, mỗi mô hình đo trên đúng 3.332 mẫu test. "
            "(Click 1) M1 Baseline đạt Macro cao nhất 50,10% (2014: 51,12% | 2019: 48,54%). "
            "(Click 2) M3 mô hình chính dẫn đầu nhóm GAT với 49,17% và nhỉnh hơn M1 trên tập độc lập 2016 (50,74% so với 50,65%, 1 seed). "
            "(Click 3) M5 là kết quả âm rõ ràng khi tụt còn 43,35% (2019: 37,70%).",
            "Tuy nhiên ExpRate chưa kể hết câu chuyện — hãy xem MED và ngưỡng dung sai ≤2."
        ),
    )
    _add_pic_fit(s18, _pic("chart_02_exprate_all_years.png"), 0.50, 1.08, 12.33, 4.44, pad_border=True)
    takeaways18 = [
        ("M1 Baseline: 50,10%", "Cao nhất trung bình macro\n2014: 51,12% | 2019: 48,54%", NAVY),
        ("M3 Chính: 49,17%", "Nhất nhóm GAT; 2016: 50,74%\n(+0,09 đpt so với M1, 1 seed)", BLUE),
        ("M5 Negative: 43,35%", "Tụt sâu cả 3 tập dữ liệu\n2019 giảm mạnh còn 37,70%", RED),
    ]
    tx = 0.50
    s18_groups = []
    for tt, td, tc in takeaways18:
        sh_r = _rect(s18, tx, 5.76, 3.91, 1.12, WHITE, tc, rounded=True, adj=0.09, line_pt=1.5)
        sh_t = _text(s18, tx + 0.18, 5.86, 3.55, 0.34, tt, size=14.5, bold=True, color=tc)
        sh_d = _text(s18, tx + 0.18, 6.22, 3.55, 0.58, td, size=13, color=SLATE, line_spacing=1.18)
        s18_groups.append(group_ids(sh_r, sh_t, sh_d))
        tx += 4.21
    add_fade_entrance_animations(s18, s18_groups)

    # =========================================================================
    # SLIDE 19: MED & Tolerance Staircase (Dual 300-DPI chart)
    # =========================================================================
    s19 = _content_slide(
        prs, "PHẦN 04 • MED & DUNG SAI", "M4 dẫn đầu MED Macro (2,06); M3 tốt nhất 2019 (MED 2,02)",
        "Khi công thức chưa khớp 100%, MED và ngưỡng ≤1, ≤2 phản ánh sát công sức hậu kiểm của người dùng",
        19,
        _notes(
            "[08:25–09:00 | 35s]",
            "Click 1 hiện dải đối chiếu Macro vs Pooled MED.",
            "Nhìn sang thước đo khoảng cách chỉnh sửa MED, câu chuyện rất đáng tự hào: "
            "M4 đạt MED Macro thấp nhất 2,06 (vượt cả M1 = 2,10); còn trên tập khó nhất CROHME 2019, M3 dẫn đầu cả MED (2,02) lẫn ExpRate ≤2 (77,98%). "
            "(Click 1) Kiểm toán giữa trung bình Macro và Pooled trên 3.332 mẫu cho thứ hạng giống hệt nhau.",
            "Cùng xem biểu đồ Waterfall để nhìn rõ từng bước chuyển M1 → M5."
        ),
    )
    _add_pic_fit(s19, _pic("chart_03_med_and_thresholds.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b19 = _rect(s19, 0.50, 5.96, 12.33, 0.90, SOFT_GREEN, GREEN, rounded=True, adj=0.10, line_pt=1.5)
    t19 = _text(
        s19, 0.78, 6.02, 11.77, 0.78,
        "Kiểm toán Macro / Pooled MED (3.332 mẫu):  M4 (2,06/2,06) < M1 (2,10/2,10) < M3 (2,14/2,13) < M2 (2,21/2,21) < M5 (2,65/2,66).",
        size=13.5, bold=True, color=GREEN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s19, [group_ids(b19, t19)])

    # =========================================================================
    # SLIDE 20: Ablation Waterfall M1 -> M5
    # =========================================================================
    s20 = _content_slide(
        prs, "PHẦN 04 • WATERFALL", "Biểu đồ Waterfall: Diễn biến ExpRate từ M1 đến M5",
        "Chỉ cặp M2 → M3 là đối chứng 1 biến sạch nhất; các bước còn lại đánh giá ở cấp cấu hình",
        20,
        _notes(
            "[09:00–09:30 | 30s]",
            "Click 1 hiện dải kết luận khoa học màu hổ phách.",
            "Biểu đồ Waterfall tóm gọn toàn bộ hành trình: M1 50,10% → M2 tụt -2,26 đpt khi đặt PE trước GAT → M3 bật lại +1,33 đpt (đối chứng sạch nhất) → M4 giữ ổn định 48,98% nhưng giảm MED tốt nhất → M5 tụt -5,63 đpt. "
            "(Click 1) Kết luận trung thực: không có 1 mô hình thắng mọi metric; bước chuyển vị trí PE là tín hiệu rõ nhất cần lặp đa seed.",
            "Tiếp theo là bằng chứng sống: 4 biểu thức thật M3 đoán đúng 100%."
        ),
    )
    _add_pic_fit(s20, _pic("chart_04_ablation_waterfall.png"), 0.50, 1.08, 12.33, 4.64, pad_border=True)
    b20 = _rect(s20, 0.50, 5.96, 12.33, 0.90, SOFT_AMBER, AMBER, rounded=True, adj=0.10, line_pt=1.5)
    t20 = _text(
        s20, 0.78, 6.02, 11.77, 0.78,
        "Kết luận then chốt:  M2 → M3 (+1,33 đpt) là tín hiệu kiến trúc sạch nhất  •  Cần lặp 3–5 seed để kiểm định ý nghĩa thống kê.",
        size=14, bold=True, color=SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fade_entrance_animations(s20, [group_ids(b20, t20)])

    # =========================================================================
    # SLIDE 21: Real CROHME 2019 Qualitative Success Gallery (M3 Wins!)
    # =========================================================================
    s21 = _content_slide(
        prs, "PHẦN 04 • M3 THẮNG THẬT", "4 biểu thức THẬT (2019): M3 đúng 100%, M1 & M2 đều sai",
        "Trích nguyên bản từ tập CROHME 2019 & JSON dự đoán — minh họa định tính sức mạnh cấu trúc 2D",
        21,
        _notes(
            "[09:30–10:05 | 35s]",
            "Không có click phụ — để Hội đồng quan sát trực tiếp 4 ảnh thật.",
            "Đây là bằng chứng trực quan em rất thích: cả 4 mẫu viết tay thật có cấu trúc khó như căn thức lồng nhau, chỉ số trên/dưới, tổng Σ và phân số kép. "
            "Cả M1 Baseline lẫn M2 đều sai từ 3 đến 5 thao tác sửa, riêng M3 đặt 2D PE sau GAT đoán đúng tuyệt đối 100%.",
            "Để công bằng, em cũng mổ xẻ 625 mẫu sai của M3 trên tập 2019 ngay ở Slide 22."
        ),
    )
    _add_pic_fit(s21, _pic("chart_05_real_m3_wins.png"), 0.50, 1.08, 12.33, 5.76, pad_border=True)

    # =========================================================================
    # SLIDE 22: M3 Error Analysis + Real Error Gallery (2019)
    # =========================================================================
    s22 = _content_slide(
        prs, "PHẦN 04 • PHÂN TÍCH LỖI", "625 lỗi của M3 (2019): 57,8% là lỗi nhẹ (edit ≤ 2)",
        "239 lỗi edit = 1 (38,2%) + 122 lỗi edit = 2 (19,5%)  •  MED trung bình trên riêng nhóm sai chỉ là 3,88",
        22,
        _notes(
            "[10:05–10:45 | 40s]",
            "Không có click phụ — chỉ vào biểu đồ phân bố phía trên rồi 4 ảnh thật phía dưới.",
            "Phân tích 625 mẫu sai của M3 trên CROHME 2019 cho thấy hơn một nửa (57,8%) chỉ sai nhẹ từ 1 đến 2 token. "
            "Nhìn xuống 4 ảnh thật: đa phần là nhầm ký tự rất giống nhau như ΔA vs A A, H vs M, hoặc chữ hoa/thường F vs f — hoàn toàn phù hợp để người dùng sửa nhanh trong ứng dụng thực tế.",
            "Đó cũng chính là lý do em xây dựng ứng dụng Expression Page Explorer ở Slide 23!"
        ),
    )
    _add_pic_fit(s22, _pic("chart_06_m3_error_profile.png"), 0.50, 1.06, 12.33, 2.86, pad_border=True)
    _add_pic_fit(s22, _pic("chart_07a_real_m3_errors.png"), 0.50, 4.18, 12.33, 2.70, pad_border=True)

    # =========================================================================
    # SLIDE 23: Live Demo Showcase (Real DataDemo images!)
    # =========================================================================
    s23 = _content_slide(
        prs, "PHẦN 04 • ỨNG DỤNG DEMO", "Demo thực tế: Expression Page Explorer (Human-in-the-loop)",
        "Tách biểu thức cấp trang → Chuẩn hóa nét trắng nền đen → LitTAMER (M4/M3) → Hậu kiểm KaTeX",
        23,
        _notes(
            "[10:45–11:10 | 25s]",
            "3 click hiện lần lượt 3 thẻ giải thích dưới pipeline ảnh thật.",
            "Em đóng gói toàn bộ kết quả vào ứng dụng web FastAPI + React/KaTeX chạy checkpoint thật. "
            "(Click 1) Lưu ý phân biệt rõ: OpenCV chỉ cắt từng biểu thức cấp trang giấy, mô hình bên trong không dùng BBox ký hiệu. "
            "(Click 2) Mặc định dùng M4 vì MED thấp nhất (2,06), có thể đổi sang M3 qua biến M4_CKPT_PATH. "
            "(Click 3) Định vị sản phẩm làm trợ lý nhập liệu LaTeX có hậu kiểm nhanh.",
            "Em xin tổng kết đóng góp, hạn chế và lộ trình phát triển ở Slide 24."
        ),
    )
    v23 = _add_video_fit(s23, _vid("vid_23_demo_pipeline.mp4"), _pic("chart_07b_demo_pipeline_real.png"), 0.50, 1.08, 12.33, 4.18, pad_border=True)
    demo_cards = [
        ("Cấp trang ≠ Cấp ký hiệu", "OpenCV chỉ cắt công thức\ntừ trang; HMER không BBox.", BLUE),
        ("Mặc định dùng M4", "MED thấp nhất (2,06); đổi M3\nqua biến M4_CKPT_PATH.", TEAL),
        ("Giá trị thực tiễn", "Trợ lý gõ LaTeX hậu kiểm\n(ExpRate ~50%, sửa tay nhanh).", AMBER),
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
    # SLIDE 24: Contributions, Limitations & Sparse Future Roadmap
    # =========================================================================
    s24 = _content_slide(
        prs, "PHẦN 05 • TỔNG KẾT", "Đóng góp, Hạn chế minh bạch & Lộ trình Sparse GAT",
        "Khóa vững độ tin cậy khoa học trước khi mở rộng lên đồ thị thưa O(N) và kết nối tầm xa",
        24,
        _notes(
            "[11:10–11:45 | 35s]",
            "3 click: Đóng góp tự hào → Hạn chế minh bạch → Lộ trình 4 bước Sparse GAT.",
            "Nhìn lại toàn bộ hành trình, em tự tin tổng kết 3 điểm. "
            "(Click 1) 4 đóng góp thực chất: pipeline Feature-Grid GAT + App Demo, bằng chứng PE sau GAT (+1,33 đpt), đánh giá đa metric kèm ảnh thật, và hồ sơ Provenance minh bạch. "
            "(Click 2) 4 hạn chế công bố thẳng thắn: mới chạy 1 seed, nhiễu biến M4/M5, selection bias tập 2014 và chi phí O(N²). "
            "(Click 3) Lộ trình 4 bước ưu tiên tách val độc lập + đa seed trước khi tiến lên Sparse GAT O(N).",
            "Chuyển sang slide cảm ơn và sẵn sàng mở Demo trực tiếp cho Hội đồng."
        ),
    )
    v24 = _add_video_fit(s24, _vid("vid_24_sparse_future.mp4"), _pic("ann_08_sparse_future.png"), 0.50, 1.12, 6.02, 3.16, pad_border=True)

    r_road = _rect(s24, 0.50, 4.56, 6.02, 2.30, WHITE, AMBER, rounded=True, adj=0.06, line_pt=1.5)
    t_road = _text(s24, 0.76, 4.70, 5.50, 0.36, "Lộ trình 4 bước ưu tiên", size=15, bold=True, color=AMBER)
    b_road = _bullets(s24, 0.76, 5.10, 5.50, 1.62, [
        ("1. Giao thức:", "Tách val khỏi train, chạy 3–5 seed."),
        ("2. Ablation sạch:", "Chỉ bật/tắt bias trên cùng lớp/head."),
        ("3. Sparse GAT:", "Top-K & cạnh nối ngoặc tầm xa."),
        ("4. Hậu xử lý:", "Loss cấu trúc & chuẩn hóa LaTeX."),
    ], size=13.2, space_after=6, lead_color=AMBER)

    r_con = _rect(s24, 6.86, 1.12, 5.97, 2.74, SOFT_GREEN, GREEN, rounded=True, adj=0.06, line_pt=1.6)
    t_con = _text(s24, 7.12, 1.26, 5.45, 0.38, "✓  4 Đóng góp nổi bật", size=15.5, bold=True, color=GREEN)
    b_con = _bullets(s24, 7.12, 1.72, 5.45, 1.98, [
        ("Hệ thống:", "Feature-Grid GAT + App Demo thật."),
        ("Kiến trúc:", "PE sau GAT phục hồi +1,33 đpt."),
        ("Đánh giá:", "Đa metric & 57,8% lỗi nhẹ (2019)."),
        ("Minh bạch:", "Provenance đầy đủ & negative results."),
    ], size=13.8, space_after=8, lead_color=GREEN)

    r_lim = _rect(s24, 6.86, 4.14, 5.97, 2.72, SOFT_RED, RED, rounded=True, adj=0.06, line_pt=1.5)
    t_lim = _text(s24, 7.12, 4.28, 5.45, 0.38, "⚠  4 Hạn chế công bố minh bạch", size=15.5, bold=True, color=RED)
    b_lim = _bullets(s24, 7.12, 4.74, 5.45, 1.96, [
        ("1 seed:", "Chênh 0,09 đpt (2016) chưa kiểm định."),
        ("Nhiễu biến:", "M4 đổi 4 biến; M5 đổi 2 biến."),
        ("Bias 2014:", "Dùng 2014 val=test (2016/19 độc lập)."),
        ("Bộ nhớ O(N²):", "Attention dày chưa tối ưu thưa."),
    ], size=13.8, space_after=8, lead_color=RED)

    add_fade_entrance_animations(s24, [
        group_ids(r_con, t_con, b_con),
        group_ids(r_lim, t_lim, b_lim),
        group_ids(r_road, t_road, b_road),
    ], autoplay_video_spids=[v24.shape_id])

    # =========================================================================
    # SLIDE 25: Closing Hero (Bespoke bg + HCMUTE logo + Q&A call)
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
    c25_box = _rect(s25, 0.72, 4.96, 8.10, 1.48, NAVY_MID, AMBER, rounded=True, adj=0.06, line_pt=1.6)
    c25_txt = _text(
        s25, 1.00, 5.04, 7.56, 1.32,
        "Phan Hoàng Khải (2531308)  •  GVHD: TS. Bùi Mạnh Quân\n"
        "Sẵn sàng Demo trực tiếp (Expression Page Explorer trên DataDemo/)\n"
        "và mở mã nguồn đối chiếu (encoder.py, gat.py, pred_*.json).",
        size=13.5, color=GOLD_TEXT, line_spacing=1.38, valign=MSO_ANCHOR.MIDDLE,
    )
    _text(s25, 11.4, 7.06, 1.43, 0.28, "25 / 25", size=10, bold=True, color=RGBColor(148, 163, 184), align=PP_ALIGN.RIGHT)
    s25.notes_slide.notes_text_frame.text = _notes(
        "[11:45–12:00 | 15s]",
        "Click 1 hiện hộp sẵn sàng Demo & đối chiếu mã nguồn.",
        "Em xin trân trọng cảm ơn Quý Thầy Cô trong Hội đồng đã dành thời gian lắng nghe. "
        "(Click 1) Em đã mở sẵn ứng dụng Expression Page Explorer cùng mã nguồn gốc để trình diễn và trả lời phản biện ngay khi Hội đồng yêu cầu.",
        "Nếu cần số liệu chi tiết từng năm CROHME, bấm phím mũi tên tới Slide 26 (Phụ lục Q&A ẩn)."
    )
    add_slide_transition(s25, kind="fade", speed="med")
    add_fade_entrance_animations(s25, [group_ids(c25_box, c25_txt)], autoplay_video_spids=[v25.shape_id])

    # =========================================================================
    # SLIDE 26: Hidden Q&A Appendix (show="0") — Full Frozen Table + 4 Anchors
    # =========================================================================
    s26 = _content_slide(
        prs, "PHỤ LỤC Q&A (ẨN)", "Bảng số liệu đóng băng M1–M5 & 4 câu chốt phản biện",
        "Chỉ mở khi Hội đồng hỏi sâu từng năm CROHME — khớp 100% RESULTS_FREEZE.md",
        26,
        _notes(
            "[SLIDE ẨN | TRA CỨU Q&A]",
            "Không trình bày trong 12 phút — mở nhanh khi Hội đồng hỏi số liệu chi tiết.",
            "Tra cứu tức thời ExpRate / ≤1 / ≤2 / MED theo từng năm 2014, 2016, 2019, Macro và Pooled MED cho cả 5 mô hình M1–M5. "
            "4 thẻ dưới là 4 câu trả lời chuẩn, ngắn gọn cho các câu hỏi phản biện sắc bén nhất.",
            "Luôn giữ thái độ bình tĩnh, trả lời đúng số liệu đóng băng và thừa nhận rõ phạm vi 1 seed."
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
        ("Q1. M3 giảm MED so với M1?", "2019: M3 = 2,02 < M1 = 2,14.\nMacro: M4 = 2,06 < M1 = 2,10\nvà M3 = 2,14."),
        ("Q2. Tập 2014 val=test?", "Selection bias riêng 2014;\ntập 2016 và 2019 hoàn toàn\nđộc lập."),
        ("Q3. M4 thắng nhờ Bias?", "Chưa quy kết riêng vì M3→M4\nđổi 4 biến đồng thời;\ncần ablation 1 biến."),
        ("Q4. Sao coi trọng MED?", "Hỗ trợ hậu kiểm thực tế:\nsửa 1 lỗi nhanh hơn gõ lại\ncả công thức."),
    ]
    qx = 0.50
    for qq, qa in qas:
        _rect(s26, qx, 4.70, 2.88, 1.98, WHITE, BLUE, rounded=True, adj=0.07, line_pt=1.4)
        _text(s26, qx + 0.16, 4.86, 2.56, 0.54, qq, size=12.5, bold=True, color=NAVY)
        _text(s26, qx + 0.16, 5.44, 2.56, 1.10, qa, size=12.0, color=SLATE, line_spacing=1.30)
        qx += 3.15

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    print(f"Saved 26-slide PPTX with OOXML transitions & animations: {output_path} ({output_path.stat().st_size // 1024} KB)")
