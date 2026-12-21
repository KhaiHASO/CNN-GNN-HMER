"""Keynote-grade 28-slide (+1 hidden Q&A appendix) PPTX builder.

All explanatory text cards come from slide_content.py so PPTX and PDF stay 100% in sync,
giving readers and committee members complete, crystal-clear understanding on every slide.
"""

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
from slide_content import SLIDES_CARDS

ASSETS_DIR = Path(__file__).resolve().parents[1] / "Slide_Trinh_Chieu" / "assets"
MOTION_DIR = ASSETS_DIR / "motion"

FONT_NAME = "Arial"

NAVY = RGBColor(11, 31, 58)
NAVY_MID = RGBColor(21, 50, 91)
BLUE = RGBColor(29, 111, 165)
CYAN = RGBColor(56, 189, 248)
TEAL = RGBColor(13, 148, 136)
AMBER = RGBColor(217, 119, 6)
GOLD_TEXT = RGBColor(253, 230, 138)
RED = RGBColor(185, 28, 28)
GREEN = RGBColor(21, 128, 61)
SLATE = RGBColor(30, 41, 59)
MUTED = RGBColor(100, 116, 139)
WHITE = RGBColor(255, 255, 255)
BG = RGBColor(248, 250, 252)
SOFT_BLUE = RGBColor(239, 246, 255)
SOFT_GREEN = RGBColor(240, 253, 244)
SOFT_AMBER = RGBColor(255, 251, 235)
SOFT_RED = RGBColor(254, 242, 242)
BORDER = RGBColor(203, 213, 225)

ACCENT_MAP = {
    "navy": NAVY,
    "blue": BLUE,
    "teal": TEAL,
    "amber": AMBER,
    "green": GREEN,
    "red": RED,
}
SOFT_BG_MAP = {
    None: WHITE,
    "soft_blue": SOFT_BLUE,
    "soft_green": SOFT_GREEN,
    "soft_amber": SOFT_AMBER,
    "soft_red": SOFT_RED,
}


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
    size=13,
    bold=False,
    color=SLATE,
    align=PP_ALIGN.LEFT,
    font=FONT_NAME,
    valign=MSO_ANCHOR.TOP,
    line_spacing=1.15,
    margin_lr=0.05,
    margin_tb=0.02,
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
    size=11.0,
    space_after=4.5,
    line_spacing=1.14,
    lead_color=NAVY,
    valign=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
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


def _detail_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    accent_key: str,
    soft_bg_key: str | None,
    items: Sequence[Tuple[str, str]],
    title_size: float = 12.2,
    body_size: float = 10.6,
    space_after: float = 4.0,
    line_spacing: float = 1.13,
) -> list[int]:
    acc = ACCENT_MAP[accent_key]
    bg = SOFT_BG_MAP[soft_bg_key]
    rc = _rect(slide, x, y, w, h, bg, acc, rounded=True, adj=0.05, line_pt=1.35)
    bar = _rect(slide, x, y, w, 0.06, acc)
    rt = _text(
        slide, x + 0.12, y + 0.08, w - 0.24, 0.44, title,
        size=title_size, bold=True, color=acc, valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.02, margin_tb=0.0,
    )
    rb = _bullets(
        slide, x + 0.10, y + 0.54, w - 0.20, h - 0.60, items,
        size=body_size, space_after=space_after, line_spacing=line_spacing,
        lead_color=NAVY,
    )
    return group_ids(rc, bar, rt, rb)


def _detail_row(
    slide,
    cards: Sequence[tuple],
    y: float,
    h: float,
    x_start: float = 0.50,
    total_w: float = 12.33,
    gap: float = 0.20,
    title_size: float = 12.2,
    body_size: float = 10.6,
    space_after: float = 4.0,
    line_spacing: float = 1.13,
) -> list[list[int]]:
    n = len(cards)
    cw = (total_w - gap * (n - 1)) / n
    groups: list[list[int]] = []
    cx = x_start
    for title, acc_key, bg_key, items in cards:
        groups.append(
            _detail_card(
                slide, cx, y, cw, h, title, acc_key, bg_key, items,
                title_size=title_size, body_size=body_size,
                space_after=space_after, line_spacing=line_spacing,
            )
        )
        cx += cw + gap
    return groups


def _detail_col(
    slide,
    cards: Sequence[tuple],
    x: float,
    w: float,
    y_start: float = 1.04,
    total_h: float = 5.90,
    gap: float = 0.16,
    title_size: float = 12.6,
    body_size: float = 11.0,
    space_after: float = 4.5,
    line_spacing: float = 1.14,
) -> list[list[int]]:
    n = len(cards)
    ch = (total_h - gap * (n - 1)) / n
    groups: list[list[int]] = []
    cy = y_start
    for title, acc_key, bg_key, items in cards:
        groups.append(
            _detail_card(
                slide, x, cy, w, ch, title, acc_key, bg_key, items,
                title_size=title_size, body_size=body_size,
                space_after=space_after, line_spacing=line_spacing,
            )
        )
        cy += ch + gap
    return groups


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


def _style_table(table, widths: Sequence[float], fs=11.5, highlight_row: int | None = None, pad_tb=0.05, pad_lr=0.07):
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
    _rect(s, 0.50, 0.17, 2.08, 0.30, SOFT_BLUE, BLUE, rounded=True, adj=0.35, line_pt=1.0)
    _text(
        s, 0.50, 0.17, 2.08, 0.30, section_tag,
        size=9.2, bold=True, color=BLUE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.03, margin_tb=0.0,
    )
    _text(
        s, 2.70, 0.11, 10.13, 0.42, title,
        size=19.8, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.04, margin_tb=0.0,
    )
    _text(
        s, 0.50, 0.53, 12.33, 0.29, subtitle,
        size=11.6, color=MUTED, valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.02, margin_tb=0.0,
    )
    _rect(s, 0.50, 0.87, 12.33, 0.016, BORDER)
    _rect(s, 0.50, 7.10, 12.33, 0.012, BORDER)
    _text(
        s, 0.50, 7.15, 10.4, 0.26,
        "Phan Hoàng Khải (2531308)  |  Đề án Thạc sĩ KHMT — HCMUTE 2026  |  CNN–GNN cho HMER",
        size=9.2, color=MUTED, margin_lr=0.0, margin_tb=0.0,
    )
    label = f"{num} / {total}" if num <= total else "Phụ lục Q&A"
    _text(
        s, 11.4, 7.15, 1.43, 0.26, label,
        size=9.2, bold=True, color=NAVY, align=PP_ALIGN.RIGHT, margin_lr=0.0, margin_tb=0.0,
    )
    s.notes_slide.notes_text_frame.text = notes
    add_slide_transition(s, kind="fade", speed="med")
    return s


def _section_divider(prs, part_no: str, title: str, subtitle: str, bullets: str, num: int, notes: str):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _rect(s, 0, 0, 13.333, 7.5, NAVY)
    _rect(s, 0, 0, 0.28, 7.5, AMBER)
    card = _rect(s, 8.65, 1.25, 4.10, 5.00, NAVY_MID, CYAN, rounded=True, adj=0.05, line_pt=1.5)
    t_no = _text(s, 8.85, 1.72, 3.70, 1.50, part_no, size=92, bold=True, color=RGBColor(96, 175, 232), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    t_bl = _text(s, 8.95, 3.45, 3.50, 2.40, bullets, size=13.5, color=RGBColor(241, 245, 249), align=PP_ALIGN.CENTER, line_spacing=1.35)
    _text(s, 0.88, 1.90, 7.45, 0.42, f"PHẦN {part_no}  |  BẢO VỆ ĐỀ ÁN THẠC SĨ", size=13.5, bold=True, color=GOLD_TEXT)
    _text(s, 0.88, 2.44, 7.45, 1.80, title, size=34.5, bold=True, color=WHITE, line_spacing=1.12)
    _text(s, 0.88, 4.40, 7.35, 1.15, subtitle, size=15.5, color=RGBColor(203, 213, 225), line_spacing=1.28)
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
    # SLIDE 1: Hero Cover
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
        "Chuyển sang lộ trình 5 phần của bài báo cáo."
    )
    add_slide_transition(s1, kind="fade", speed="med")
    add_fade_entrance_animations(s1, [group_ids(s1_box, s1_l, s1_r)], autoplay_video_spids=[v1.shape_id])

    # =========================================================================
    # SLIDE 2: Lộ trình 5 phần (giải thích đầy đủ mỗi phần gồm gì)
    # =========================================================================
    s2 = _content_slide(
        prs, "LỘ TRÌNH TRÌNH BÀY", "5 Phần trọng tâm trong 12 phút báo cáo",
        "Mạch trình bày từ gốc vấn đề → Thiết kế kiến trúc → Thực nghiệm công bằng → Kết quả & Demo → Kết luận",
        2,
        _notes(
            "[00:20–00:35 | 15s]",
            "2 click nhanh: Phần 01–03, rồi Phần 04–05.",
            "Bài trình bày gồm 5 phần liền mạch, ai đọc vào cũng nắm được trọn vẹn từ bài toán thực tế, bài báo gốc TAMER, cách mô hình dịch ảnh ra LaTeX không cắt chữ, kết quả đối chứng M1–M5 đến ứng dụng chạy thật.",
            "Vào ngay Phần 1: Tổng quan đề tài (Slide 3)."
        ),
    )
    ax = 0.50
    col_groups = []
    for no, tit, meta, col_key, bullets in SLIDES_CARDS["s2_agenda"]:
        col = ACCENT_MAP[col_key]
        c_bg = _rect(s2, ax, 1.18, 2.29, 5.66, WHITE, col, rounded=True, adj=0.04, line_pt=1.5)
        c_hd = _rect(s2, ax, 1.18, 2.29, 0.96, col, col)
        c_no = _text(s2, ax, 1.24, 2.29, 0.84, no, size=32, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        c_ti = _text(s2, ax + 0.10, 2.26, 2.09, 0.72, tit, size=15.0, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        c_mb = _rect(s2, ax + 0.14, 3.06, 2.01, 0.44, BG, BORDER, rounded=True, adj=0.22, line_pt=1.0)
        c_mt = _text(s2, ax + 0.14, 3.06, 2.01, 0.44, meta, size=10.2, bold=True, color=col, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        c_bl = _bullets(s2, ax + 0.10, 3.68, 2.09, 2.98, bullets, size=11.1, space_after=8.5, line_spacing=1.20, lead_color=col)
        col_groups.append(group_ids(c_bg, c_hd, c_no, c_ti, c_mb, c_mt, c_bl))
        ax += 2.51
    add_fade_entrance_animations(s2, [sum(col_groups[:3], []), sum(col_groups[3:], [])])

    # =========================================================================
    # SLIDE 3: Tổng quan đề tài (Dẫn nhập đầu–đuôi + 4 thẻ tường tận)
    # =========================================================================
    s3 = _content_slide(
        prs, "PHẦN 01 • DẪN NHẬP", "Tổng quan đề tài: Từ bài toán thực tế đến giải pháp đề xuất",
        "Kế thừa nền tảng TAMER (2025), kiểm chứng cầu nối đồ thị lưới GAT và phát triển ứng dụng chạy thật",
        3,
        _notes(
            "[00:35–01:15 | 40s]",
            "Lần lượt giới thiệu 4 cột ① → ④ khớp trực tiếp với 4 thẻ chi tiết bên dưới.",
            "Đi từ gốc vấn đề cho mạch lạc: (1) Bài toán chuyển ảnh công thức viết tay 2D sang LaTeX. (2) Bài báo gốc TAMER (2025) dùng DenseNet→Transformer (M1) nhưng chưa có mạng đồ thị GNN. (3) Hai nút thắt: GNN cũ phải cắt từng ký tự dễ sai dây chuyền; còn ghép GAT lên lưới thì chưa rõ đặt tọa độ 2D trước hay sau. (4) Giải pháp đề án: đồ thị lưới 8 hướng + GAT không cắt chữ, đối chứng M1–M5 trên 12.168 mẫu và ứng dụng web chạy thật.",
            "Đi sâu hơn vào thách thức cấu trúc 2D ở Slide 4."
        ),
    )
    _add_pic_fit(s3, _pic("chart_00_story_intro.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g3 = _detail_row(s3, SLIDES_CARDS["s3_cards"], y=4.44, h=2.50, gap=0.18, title_size=12.6, body_size=11.4, space_after=6.0, line_spacing=1.18)
    add_fade_entrance_animations(s3, g3)

    # =========================================================================
    # SLIDE 4: HMER 2D -> 1D (2 cột: Video lớn trái + 3 thẻ sâu phải)
    # =========================================================================
    s4 = _content_slide(
        prs, "PHẦN 01 • BỐI CẢNH", "HMER phải hiểu cấu trúc 2D, không chỉ đọc từng ký tự",
        "Sai một dấu ngoặc, mũ hay chỉ số dưới là toàn bộ biểu thức LaTeX bị tính 0 điểm (Exact Match)",
        4,
        _notes(
            "[01:15–01:45 | 30s]",
            "3 click hiện lần lượt 3 thẻ giải thích bên phải sau khi chỉ hình động.",
            "Khác với OCR văn bản 1 dòng, công thức toán chứa cấu trúc cây 2D lồng nhau (phân số, căn, mũ, chỉ số). Chỉ cần thiếu 1 ngoặc là ExpRate = 0, vì vậy đề án đo song song ExpRate (số 1) và MED (số bước sửa tay thực tế).",
            "Chuyển sang lý do chọn Đồ thị lưới thay cho Đồ thị ký tự."
        ),
    )
    v4 = _add_video_fit(s4, _vid("vid_04_hmer_2d_to_1d.mp4"), _pic("ann_02_hmer_2d_to_1d.png"), 0.50, 1.12, 6.28, 5.70, pad_border=True)
    g4 = _detail_col(s4, SLIDES_CARDS["s4_cards"], x=7.02, w=5.81, y_start=1.08, total_h=5.80, gap=0.18, title_size=13.2, body_size=11.1, space_after=4.5, line_spacing=1.15)
    add_fade_entrance_animations(s4, g4, autoplay_video_spids=[v4.shape_id])

    # =========================================================================
    # SLIDE 5: Grid Graph vs Symbol Graph
    # =========================================================================
    s5 = _content_slide(
        prs, "PHẦN 01 • KHOẢNG TRỐNG", "Vì sao chọn Đồ thị lưới thay cho Đồ thị ký tự?",
        "Tận dụng thẳng bản đồ đặc trưng CNN thành đồ thị 8 hướng, loại bỏ hoàn toàn bước cắt từng chữ cái",
        5,
        _notes(
            "[01:45–02:15 | 30s]",
            "3 click hiện 3 thẻ phân tích rõ ưu/nhược điểm từng hướng và lý do cần GAT sau DenseNet.",
            "Bên trái là hướng cũ phải cắt và khoanh khung từng ký hiệu (dễ lỗi dây chuyền). Bên phải là hướng đề án chọn: lấy thẳng ô lưới CNN nối 8 hướng xung quanh — hoàn toàn End-to-End không cần nhãn bounding-box từng chữ cái.",
            "Chuyển sang 4 câu hỏi nghiên cứu và phạm vi đề án."
        ),
    )
    v5 = _add_video_fit(s5, _vid("vid_05_grid_vs_symbol.mp4"), _pic("ann_03_grid_vs_symbol.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g5 = _detail_row(s5, SLIDES_CARDS["s5_cards"], y=4.44, h=2.50, gap=0.20, title_size=13.0, body_size=11.7, space_after=6.5, line_spacing=1.19)
    add_fade_entrance_animations(s5, g5, autoplay_video_spids=[v5.shape_id])

    # =========================================================================
    # SLIDE 6: 4 câu hỏi nghiên cứu & Phạm vi (đầy đủ hơn)
    # =========================================================================
    s6 = _content_slide(
        prs, "PHẦN 01 • MỤC TIÊU", "Bốn câu hỏi nghiên cứu & Phạm vi đề án",
        "Mỗi câu hỏi gắn trực tiếp với một cặp đối chứng M1–M5 và ghi rõ thiết kế đơn biến hay tổ hợp",
        6,
        _notes(
            "[02:15–02:40 | 25s]",
            "3 click: Trong phạm vi → Ngoài phạm vi → Nguyên tắc cốt lõi.",
            "Đặc biệt câu hỏi 2 (M2 so với M3) là thử nghiệm đơn biến sạch nhất (chỉ đổi duy nhất vị trí tọa độ 2D). Các câu 3 và 4 là thử nghiệm tổ hợp để tìm giới hạn khi thêm trọng số định hướng và tăng độ sâu.",
            "Bước sang Phần 2: Kiến trúc đề xuất."
        ),
    )
    tbl = s6.shapes.add_table(5, 4, Inches(0.50), Inches(1.06), Inches(7.92), Inches(4.56)).table
    rows6 = [
        ["Câu hỏi nghiên cứu & Mục tiêu kiểm chứng", "Cặp so sánh", "Thước đo", "Thiết kế thử nghiệm"],
        ["1. Thêm GAT lên lưới 8 hướng có vượt mô hình gốc TAMER?", "M1 vs M3", "ExpRate, MED", "M1 làm mốc đối chứng"],
        ["2. Tọa độ 2D nên đặt TRƯỚC hay SAU bước truyền tin GAT?", "M2 vs M3", "ExpRate", "Đổi DUY NHẤT 1 yếu tố"],
        ["3. Thêm trọng số định hướng 9 chiều có giảm lỗi sửa tay?", "M3 vs M4", "MED, ≤2 lỗi", "Đổi tổ hợp cấu hình"],
        ["4. Tăng lên 2 lớp GAT định hướng sâu hơn có tốt hơn?", "M4 vs M5", "ExpRate, MED", "Kiểm chứng giới hạn"],
    ]
    for r, row in enumerate(rows6):
        for c, val in enumerate(row):
            tbl.cell(r, c).text = val
    _style_table(tbl, [3.34, 1.18, 1.32, 2.08], fs=11.4, highlight_row=2, pad_tb=0.06)

    g6_in = _detail_card(
        s6, 8.66, 1.06, 4.17, 2.18, "✓  Trong phạm vi đề án", "blue", "soft_blue",
        [
            ("Dữ liệu:", "Ảnh công thức viết tay tĩnh (1 kênh xám)."),
            ("Mô hình:", "DenseNet + Đồ thị lưới GAT + Transformer."),
            ("Sản phẩm:", "Đánh giá định lượng, phân tích lỗi & app Demo."),
        ],
        title_size=12.8, body_size=11.0, space_after=6.0,
    )
    g6_out = _detail_card(
        s6, 8.66, 3.44, 4.17, 2.18, "✕  Ngoài phạm vi đề án", "red", "soft_red",
        [
            ("Không online:", "Không xử lý chuỗi nét vẽ thời gian thực."),
            ("Không detect chữ:", "Không khoanh khung / gán nhãn từng ký tự."),
            ("Không giải toán:", "Chỉ xuất mã LaTeX, không tính kết quả."),
        ],
        title_size=12.8, body_size=11.0, space_after=6.0,
    )
    r_goal = _rect(s6, 0.50, 5.88, 12.33, 1.00, NAVY, NAVY, rounded=True, adj=0.08)
    t_goal = _text(
        s6, 0.80, 5.96, 11.73, 0.84,
        "Nguyên tắc khoa học xuyên suốt:  Mọi cấu hình M1–M5 đều chạy chung ngân sách 100 epochs / seed = 7 / LR = 1,0.\n"
        "Báo cáo trung thực cả kết quả tích cực lẫn những cấu hình suy giảm để tránh kết luận phóng đại.",
        size=12.8, bold=True, color=GOLD_TEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.28,
    )
    add_fade_entrance_animations(s6, [g6_in, g6_out, group_ids(r_goal, t_goal)])

    # =========================================================================
    # SLIDE 7: Section Divider 02
    # =========================================================================
    _section_divider(
        prs, "02", "Kiến trúc đề xuất:\nCNN–Đồ thị lưới GAT\n& Bộ giải mã LaTeX",
        "Giải thích rõ từng mắt xích: từ ảnh xám viết tay qua DenseNet,\nđồ thị lưới 8 hướng, vị trí tọa độ 2D đến chuỗi mã LaTeX",
        "• Quy trình 5 bước (Đầu–Cuối)\n• Ảnh → LaTeX (không detect)\n• DenseNet & Mặt nạ đệm\n• Đồ thị lưới & Công thức GAT\n• PE trước/sau & 9 hướng bias\n• Bộ giải mã TAMER dùng chung",
        7,
        _notes(
            "[02:40–02:45 | 5s]",
            "Lướt nhanh 5 giây chuyển phần.",
            "Phần 2 đi xuyên suốt 5 bước kiến trúc, nhấn mạnh cách dịch thẳng từ ảnh ra LaTeX (Slide 9), công thức GAT (Slide 11), và phát hiện đặt tọa độ 2D sau GAT (Slide 12).",
            "Đi vào bức tranh tổng thể 5 bước."
        ),
    )

    # =========================================================================
    # SLIDE 8: Pipeline 5 bước (video + 5 thẻ Đầu vào/Cơ chế/Đầu ra)
    # =========================================================================
    s8 = _content_slide(
        prs, "PHẦN 02 • KIẾN TRÚC", "Quy trình 5 bước: Ảnh xám → DenseNet → Đồ thị → Tọa độ 2D → LaTeX",
        "Mỗi bước đều ghi rõ dạng dữ liệu và kích thước để người đọc theo dõi xuyên suốt luồng xử lý",
        8,
        _notes(
            "[02:45–03:20 | 35s]",
            "2 click: hiện 3 bước đầu rồi 2 bước sau.",
            "Bám theo 5 thẻ dưới hình: (1) Ảnh xám nền đen nét trắng + mask padding → (2) DenseNet giảm 16× còn [H/16, W/16, 256] → (3) GAT truyền tin 8 hướng trên đặc trưng ảnh thuần túy → (4) Gắn tọa độ 2D SAU GAT (điểm nhấn của M3/M4/M5) → (5) Decoder sinh chuỗi LaTeX 113 token.",
            "Giải thích trực quan câu hỏi 'làm sao từ ảnh ra LaTeX' ở Slide 9."
        ),
    )
    v8 = _add_video_fit(s8, _vid("vid_08_pipeline_hero.mp4"), _pic("ann_04_pipeline_hero.png"), 0.50, 1.00, 12.33, 3.16, pad_border=True)
    fx = 0.50
    f_groups = []
    for idx, (ft, acc_key, bg_key, io_spec, fdesc) in enumerate(SLIDES_CARDS["s8_steps"]):
        acc = ACCENT_MAP[acc_key]
        bg = SOFT_BG_MAP[bg_key]
        sh_r = _rect(s8, fx, 4.38, 2.25, 2.54, bg, acc, rounded=True, adj=0.06, line_pt=1.8 if idx == 3 else 1.35)
        sh_b = _rect(s8, fx, 4.38, 2.25, 0.06, acc)
        sh_t = _text(s8, fx + 0.08, 4.49, 2.09, 0.34, ft, size=11.4, bold=True, color=acc, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        sh_m_bg = _rect(s8, fx + 0.12, 4.87, 2.01, 0.56, BG if idx != 3 else WHITE, BORDER, rounded=True, adj=0.14, line_pt=0.9)
        sh_m = _text(s8, fx + 0.14, 4.88, 1.97, 0.54, io_spec, size=10.1, bold=True, color=NAVY if idx != 3 else GREEN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.12)
        sh_d = _text(s8, fx + 0.12, 5.52, 2.01, 1.28, fdesc, size=10.1, color=SLATE, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.18)
        ids = group_ids(sh_r, sh_b, sh_t, sh_m_bg, sh_m, sh_d)
        if idx < 4:
            sh_arr = _text(s8, fx + 2.25, 5.42, 0.27, 0.38, "→", size=17, bold=True, color=AMBER, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0)
            ids.append(int(sh_arr.shape_id))
        f_groups.append(ids)
        fx += 2.52
    add_fade_entrance_animations(s8, [sum(f_groups[:3], []), sum(f_groups[3:], [])], autoplay_video_spids=[v8.shape_id])

    # =========================================================================
    # SLIDE 9: Từ ảnh ra LaTeX thế nào? (Không detect từng chữ!)
    # =========================================================================
    s9 = _content_slide(
        prs, "PHẦN 02 • CƠ CHẾ DỊCH ẢNH", "Từ ảnh viết tay ra LaTeX thế nào? (Không detect từng ký tự)",
        "Cơ chế Mã hóa – Giải mã dịch thẳng ảnh 2 chiều sang chuỗi LaTeX bằng cách sinh tuần tự từng ký hiệu",
        9,
        _notes(
            "[03:20–03:50 | 30s]",
            "3 click hiện 3 thẻ phân biệt rõ Encoder, Decoder và OpenCV vòng ngoài.",
            "Trả lời trực diện câu hỏi 'em có detect từng chữ không?': KHÔNG — bên trong mô hình hoàn toàn là Encoder–Decoder dịch thẳng ảnh → LaTeX như người nhìn ảnh chép bài. Bước OpenCV ở Demo chỉ làm nhiệm vụ cắt rời từng công thức trên trang giấy có nhiều dòng.",
            "Đi vào chi tiết Bước 2: DenseNet (Slide 10)."
        ),
    )
    v9 = _add_video_fit(s9, _vid("vid_08b_img_to_latex.mp4"), _pic("chart_08_img_to_latex_walkthrough.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g9 = _detail_row(s9, SLIDES_CARDS["s9_cards"], y=4.44, h=2.50, gap=0.20, title_size=13.0, body_size=11.7, space_after=6.5, line_spacing=1.19)
    add_fade_entrance_animations(s9, g9, autoplay_video_spids=[v9.shape_id])

    # =========================================================================
    # SLIDE 10: DenseNet
    # =========================================================================
    s10 = _content_slide(
        prs, "PHẦN 02 • ĐỌC ẢNH CNN", "Bước 2: Trích xuất đặc trưng ảnh với DenseNet",
        "Giữ trọn nét mảnh (dấu chấm, dấu trừ, mũ nhỏ) trước khi dựng đồ thị và loại bỏ nhiễu vùng nền trống",
        10,
        _notes(
            "[03:50–04:10 | 20s]",
            "3 click hiện 3 thẻ giải thích kết nối dày đặc, giảm 16× và mặt nạ padding.",
            "DenseNet dùng kết nối dày đặc để giữ lại cả nét mảnh tầng nông lẫn ngữ cảnh tầng sâu, chiếu 1×1 về 256 kênh và truyền mặt nạ padding xuyên suốt để không tính toán trên phần nền trống.",
            "Vào trọng tâm: Đồ thị lưới 8 hướng & GAT (Slide 11)."
        ),
    )
    v10 = _add_video_fit(s10, _vid("vid_09_densenet_flow.mp4"), _pic("chart_densenet_tensor.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g10 = _detail_row(s10, SLIDES_CARDS["s10_cards"], y=4.44, h=2.50, gap=0.20, title_size=12.9, body_size=11.7, space_after=6.5, line_spacing=1.19)
    add_fade_entrance_animations(s10, g10, autoplay_video_spids=[v10.shape_id])

    # =========================================================================
    # SLIDE 11: Đồ thị lưới 8 hướng & Công thức GAT (2 cột)
    # =========================================================================
    s11 = _content_slide(
        prs, "PHẦN 02 • ĐỒ THỊ LƯỚI", "Bước 3: Đồ thị lưới 8 hướng & Cơ chế chú ý GAT",
        "Mỗi ô trên bản đồ đặc trưng tự học trọng số chú ý tới 8 ô lân cận — giữ an toàn bằng kết nối tắt Residual",
        11,
        _notes(
            "[04:10–04:55 | 45s]",
            "4 click hiện lần lượt 4 thẻ kỹ thuật & công thức bên phải.",
            "Đây là một trong hai slide trọng tâm nhất. Giải thích rõ 4 cơ chế: (1) Đồ thị 8 hướng + tự nối; (2) Ngắt cạnh padding nhưng giữ tự nối tránh NaN; (3) Multi-head GAT tự học trọng số động theo nội dung ô; (4) Residual + LayerNorm bảo vệ đặc trưng CNN gốc.",
            "Sang slide phát hiện đắt giá nhất đề án: tọa độ 2D đặt trước hay sau GAT?"
        ),
    )
    v11 = _add_video_fit(s11, _vid("vid_10_grid_8neighbor.mp4"), _pic("ann_05_grid_8neighbor.png"), 0.50, 1.12, 6.08, 5.70, pad_border=True)
    g11 = _detail_col(s11, SLIDES_CARDS["s11_cards"], x=6.82, w=6.01, y_start=1.04, total_h=5.88, gap=0.14, title_size=12.6, body_size=10.8, space_after=3.5, line_spacing=1.14)
    add_fade_entrance_animations(s11, g11, autoplay_video_spids=[v11.shape_id])

    # =========================================================================
    # SLIDE 12: Phát hiện chính — PE trước hay sau GAT
    # =========================================================================
    s12 = _content_slide(
        prs, "PHẦN 02 • PHÁT HIỆN CHÍNH", "Bước 4: Tọa độ 2D đặt trước GAT (M2) hay sau GAT (M3)?",
        "Thử nghiệm đối chứng đơn biến (cùng 2 lớp, 8 heads, dropout 0,1) chứng minh chênh lệch +1,33 điểm %",
        12,
        _notes(
            "[04:55–05:40 | 45s]",
            "3 click hiện 3 thẻ giải thích cơ chế suy giảm M2, phục hồi M3 và lý do đây là bằng chứng sạch nhất.",
            "Điểm nhấn thiết kế quan trọng nhất đề án: cộng ImgPosEnc trước GAT (M2) làm nhòe tọa độ trong quá trình truyền tin (tụt xuống 47,84%). Đặt ImgPosEnc ngay sau GAT (M3) giúp đặc trưng vừa giàu ngữ cảnh lân cận vừa giữ tọa độ (x,y) sắc nét — phục hồi +1,33 điểm % trung bình 3 tập (+3,31 điểm % trên tập 2016).",
            "Xem thử nghiệm mở rộng M4 & M5 với trọng số định hướng 9 chiều."
        ),
    )
    v12 = _add_video_fit(s12, _vid("vid_11_pe_before_after.mp4"), _pic("ann_06_pe_before_after.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g12 = _detail_row(s12, SLIDES_CARDS["s12_cards"], y=4.44, h=2.50, gap=0.20, title_size=12.7, body_size=11.6, space_after=6.5, line_spacing=1.19)
    add_fade_entrance_animations(s12, g12, autoplay_video_spids=[v12.shape_id])

    # =========================================================================
    # SLIDE 13: Coordinate-Aware GAT (M4 & M5)
    # =========================================================================
    s13 = _content_slide(
        prs, "PHẦN 02 • MỞ RỘNG", "Mở rộng: Trọng số định hướng 9 chiều (M4 & M5)",
        "Bổ sung độ lệch học được b_h(Δy, Δx) để GAT phân biệt rõ quan hệ TRÊN / DƯỚI / TRÁI / PHẢI / CHÉO",
        13,
        _notes(
            "[05:40–06:10 | 30s]",
            "3 click hiện công thức, kết quả tích cực của M4 và lý giải thận trọng về M5.",
            "M4 thêm 9 trọng số hướng cho 1 lớp/4 heads (chỉ 36 tham số!) đạt MED thấp nhất 2,06. Khi tăng lên 2 lớp ở M5 (đồng thời tăng dropout 0,1→0,2), kết quả tụt còn 43,35% — em diễn giải thận trọng là tương tác khó hội tụ trong 100 epoch cố định LR=1,0.",
            "Chuyển nhanh qua bộ giải mã TAMER dùng chung (Slide 14)."
        ),
    )
    v13 = _add_video_fit(s13, _vid("vid_12_bias_oversmooth.mp4"), _pic("ann_07_bias_oversmooth.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g13 = _detail_row(s13, SLIDES_CARDS["s13_cards"], y=4.44, h=2.50, gap=0.20, title_size=12.7, body_size=11.5, space_after=6.0, line_spacing=1.19)
    add_fade_entrance_animations(s13, g13, autoplay_video_spids=[v13.shape_id])

    # =========================================================================
    # SLIDE 14: Bộ giải mã Transformer TAMER (dùng chung)
    # =========================================================================
    s14 = _content_slide(
        prs, "PHẦN 02 • GIẢI MÃ", "Bước 5: Bộ giải mã Transformer TAMER dùng chung cho M1–M5",
        "Kế thừa trọn vẹn bộ nhớ vùng đã đọc (ARM), học 2 chiều L2R/R2L và nhánh cây cấu trúc để so sánh công bằng",
        14,
        _notes(
            "[06:10–06:35 | 25s]",
            "3 click hiện ARM, học 2 chiều + struct_loss, và cam kết cố định decoder.",
            "Mọi cấu hình M1–M5 đều giữ nguyên 100% bộ giải mã, từ điển 113 ký hiệu và beam=10, đảm bảo mọi chênh lệch đo được chỉ bắt nguồn từ khối Encoder.",
            "Sang Phần 3: Dữ liệu CROHME và bảng thiết lập 5 cấu hình."
        ),
    )
    v14 = _add_video_fit(s14, _vid("vid_13_decoder_arm.mp4"), _pic("chart_decoder_arm.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g14 = _detail_row(s14, SLIDES_CARDS["s14_cards"], y=4.44, h=2.50, gap=0.20, title_size=12.9, body_size=11.7, space_after=6.5, line_spacing=1.19)
    add_fade_entrance_animations(s14, g14, autoplay_video_spids=[v14.shape_id])

    # =========================================================================
    # SLIDE 15: Section Divider 03
    # =========================================================================
    _section_divider(
        prs, "03", "Dữ liệu CROHME &\nCách thức thử nghiệm",
        "12.168 mẫu viết tay thật qua 3 kỳ thi quốc tế, ảnh tự chụp thực tế\nvà bảng thiết lập công bằng cho cả 5 cấu hình M1–M5",
        "• Phân chia 12.168 mẫu CROHME\n• Khác biệt 2014 / 2016 / 2019\n• Đối chiếu ảnh giấy tự chụp\n• Bảng 5 mô hình M1–M5\n• Điều kiện chạy đồng nhất",
        15,
        _notes(
            "[06:35–06:40 | 5s]",
            "Lướt nhanh 5 giây chuyển phần.",
            "Phần 3 giải thích rõ nguồn dữ liệu CROHME, lý do đánh giá trên 3 tập khác nhau, ảnh tự chụp thực tế và thiết lập 100 epochs công bằng.",
            "Xem phân bố tập dữ liệu ở Slide 16."
        ),
    )

    # =========================================================================
    # SLIDE 16: Bộ dữ liệu CROHME (12.168 mẫu)
    # =========================================================================
    s16 = _content_slide(
        prs, "PHẦN 03 • DỮ LIỆU", "Bộ dữ liệu CROHME (12.168 mẫu) & 4 mẫu viết tay thật",
        "Bộ chuẩn quốc tế 113 ký hiệu — minh bạch rõ vai trò từng tập để tránh thổi phồng kết quả",
        16,
        _notes(
            "[06:40–07:05 | 25s]",
            "3 click hiện quy mô, định dạng ảnh và vai trò tách bạch của tập 2014/2016/2019.",
            "Huấn luyện 8.836 mẫu, kiểm thử tổng cộng 3.332 mẫu qua 3 kỳ thi. Em công khai minh bạch tập 2014 dùng chọn checkpoint tốt nhất, còn 2016 (1.147) và 2019 (1.199) hoàn toàn độc lập.",
            "Giải thích kỹ vì sao cần cả 3 tập và dữ liệu tự chụp ở Slide 17."
        ),
    )
    _add_pic_fit(s16, _pic("chart_01_crohme_splits.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g16 = _detail_row(s16, SLIDES_CARDS["s16_cards"], y=4.44, h=2.50, gap=0.20, title_size=12.9, body_size=11.6, space_after=6.0, line_spacing=1.19)
    add_fade_entrance_animations(s16, g16)

    # =========================================================================
    # SLIDE 17: Vì sao đánh giá 3 tập CROHME & Dữ liệu tự chụp
    # =========================================================================
    s17 = _content_slide(
        prs, "PHẦN 03 • PHÂN TÍCH DỮ LIỆU", "Vì sao đánh giá 3 tập CROHME & Dữ liệu thực tế tự chụp",
        "Kết hợp chuẩn quốc tế (đo khách quan, kiểm chứng độ bền) với ảnh chụp giấy thật ngoài đời",
        17,
        _notes(
            "[07:05–07:35 | 30s]",
            "3 click hiện độ khó tăng dần, lý do dùng benchmark quốc tế và bộ DataDemo tự chụp.",
            "Trả lời trọn vẹn câu hỏi '3 bộ khác nhau chỗ nào và data này đâu phải của em?': 3 kỳ thi khác người viết và khó dần (2014 → 2016 → 2019); dùng benchmark quốc tế để so công bằng, đồng thời tự chụp 7 ảnh trang giấy thật (DataDemo/) để kiểm chứng trong thực tế.",
            "Sang bảng 5 cấu hình M1–M5 ở Slide 18."
        ),
    )
    _add_pic_fit(s17, _pic("chart_01b_crohme_evolution_vs_real.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g17 = _detail_row(s17, SLIDES_CARDS["s17_cards"], y=4.44, h=2.50, gap=0.20, title_size=12.9, body_size=11.6, space_after=6.0, line_spacing=1.19)
    add_fade_entrance_animations(s17, g17)

    # =========================================================================
    # SLIDE 18: Bảng tổng hợp 5 cấu hình (M1–M5) & Điều kiện chạy
    # =========================================================================
    s18 = _content_slide(
        prs, "PHẦN 03 • CẤU HÌNH THỬ NGHIỆM", "Bảng tổng hợp 5 cấu hình thực nghiệm (M1–M5)",
        "Cố định cùng phần cứng, ngân sách huấn luyện và siêu tham số tối ưu để so sánh công bằng",
        18,
        _notes(
            "[07:35–08:05 | 30s]",
            "2 click: 4 thẻ KPI → 2 thẻ giải thích vì sao cố định 100 ep & khả năng tái lập.",
            "Cả 5 cấu hình đều chạy trên Kaggle 2×T4 GPU, 100 epochs, seed=7, Adadelta LR=1,0 cố định. Bảng nêu rõ cột nào đơn biến (M2 vs M3) và cột nào đổi tổ hợp (M4, M5).",
            "Chuyển sang Phần 4: Kết quả thực nghiệm, Phân tích lỗi & Demo."
        ),
    )
    kpis = [
        ("2 × T4 GPU", "Phần cứng huấn luyện\n(Kaggle Notebook)", NAVY),
        ("100 Epochs", "Ngân sách đồng nhất\n(1 lượt chạy, seed = 7)", BLUE),
        ("Adadelta 1,0", "Tối ưu hóa cố định\nkhông giảm LR giữa chừng", TEAL),
        ("Chọn tốt nhất", "Theo val ExpRate\ntrên tập CROHME 2014", AMBER),
    ]
    kx = 0.50
    kpi_ids = []
    for kv, kd, kc in kpis:
        kr = _rect(s18, kx, 1.04, 2.86, 1.02, kc, kc, rounded=True, adj=0.09)
        kt = _text(s18, kx + 0.08, 1.11, 2.70, 0.40, kv, size=17.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        ks = _text(s18, kx + 0.08, 1.50, 2.70, 0.48, kd, size=10.8, color=RGBColor(241, 245, 249), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        kpi_ids.extend(group_ids(kr, kt, ks))
        kx += 3.15

    t18 = s18.shapes.add_table(6, 5, Inches(0.50), Inches(2.26), Inches(12.33), Inches(2.86)).table
    rows18 = [
        ["Mã", "Vai trò cấu hình", "Độ sâu GAT", "Vị trí tọa độ 2D", "Trọng số hướng & Dropout"],
        ["M1", "Mô hình gốc TAMER (không GAT)", "Không dùng", "Sau DenseNet", "—"],
        ["M2", "GAT cơ bản (tọa độ đặt trước)", "2 lớp / 8 heads", "TRƯỚC GAT", "Không / 0,1"],
        ["M3", "GAT chính (tọa độ đặt sau) ★", "2 lớp / 8 heads", "SAU GAT", "Không / 0,1"],
        ["M4", "GAT định hướng nhẹ (Demo mặc định)", "1 lớp / 4 heads", "SAU GAT", "9 hướng / 0,2"],
        ["M5", "GAT định hướng sâu (đối chứng)", "2 lớp / 8 heads", "SAU GAT", "9 hướng / 0,2"],
    ]
    for r, row in enumerate(rows18):
        for c, val in enumerate(row):
            t18.cell(r, c).text = val
    _style_table(t18, [0.92, 4.02, 2.25, 2.38, 2.76], fs=11.8, highlight_row=3, pad_tb=0.05)

    g18 = _detail_row(s18, SLIDES_CARDS["s18_notes_cards"], y=5.32, h=1.62, gap=0.24, title_size=12.8, body_size=11.4, space_after=5.0, line_spacing=1.17)
    add_fade_entrance_animations(s18, [kpi_ids, sum(g18, [])])

    # =========================================================================
    # SLIDE 19: Section Divider 04
    # =========================================================================
    _section_divider(
        prs, "04", "Kết quả thực nghiệm,\nPhân tích lỗi &\nDemo ứng dụng",
        "Đánh giá toàn diện trên 3.332 mẫu thật CROHME, giải mã ý nghĩa\ntừng chỉ số và trình diễn ứng dụng chạy checkpoint thật",
        "• Tỷ lệ đúng (ExpRate)\n• Số bước sửa tay (MED)\n• Ý nghĩa MED & TAMER gốc\n• Bậc thang M1 → M5\n• 4 ca thắng & 625 lỗi (2019)\n• Demo thật M4 / M3 / KaTeX",
        19,
        _notes(
            "[08:05–08:10 | 5s]",
            "Lướt nhanh 5 giây chuyển phần.",
            "Phần 4 trình bày toàn bộ số liệu định lượng đóng băng, đối chiếu thẳng thắn với bài báo gốc, phân tích lỗi và kết quả Demo thật.",
            "Xem ExpRate qua 3 năm ở Slide 20."
        ),
    )

    # =========================================================================
    # SLIDE 20: ExpRate qua 3 tập CROHME
    # =========================================================================
    s20 = _content_slide(
        prs, "PHẦN 04 • KẾT QUẢ", "Tỷ lệ đúng hoàn toàn (ExpRate) qua 3 tập CROHME",
        "Đánh giá đồng bộ trên 3.332 mẫu kiểm thử (2014, 2016, 2019) trong cùng ngân sách 100 epochs",
        20,
        _notes(
            "[08:10–08:45 | 35s]",
            "3 click phân tích rõ M1, M3 và M4/M5.",
            "Nêu thẳng thắn ngay từ đầu: M1 vẫn dẫn đầu TB 3 năm (50,10%); M3 tốt nhất nhóm GAT (49,17%) và nhỉnh 1 mẫu trên tập độc lập 2016 (50,74% vs 50,65%); M5 tụt mạnh cả 3 tập (43,35%).",
            "Chuyển sang góc nhìn công sức sửa tay: MED & ≤1/≤2 lỗi."
        ),
    )
    _add_pic_fit(s20, _pic("chart_02_exprate_all_years.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g20 = _detail_row(s20, SLIDES_CARDS["s20_cards"], y=4.44, h=2.50, gap=0.20, title_size=12.9, body_size=11.7, space_after=6.5, line_spacing=1.19)
    add_fade_entrance_animations(s20, g20)

    # =========================================================================
    # SLIDE 21: MED & Tỷ lệ gần đúng
    # =========================================================================
    s21 = _content_slide(
        prs, "PHẦN 04 • SỐ BƯỚC SỬA", "Số bước cần sửa tay (MED) & Tỷ lệ gần đúng (≤1, ≤2 lỗi)",
        "Khi công thức chưa khớp 100%, MED cho biết trung bình người dùng cần sửa bao nhiêu bước token",
        21,
        _notes(
            "[08:45–09:15 | 30s]",
            "3 click giải thích MED, ưu thế M4 (2,06) và ưu thế M3 năm 2019 (2,02).",
            "M4 đạt MED thấp nhất cả 3 năm (2,06 < M1 2,10), còn M3 xuất sắc nhất trên tập khó nhất 2019 (MED 2,02; ≤2 lỗi đạt 77,98%).",
            "Sang Slide 22 giải trình thẳng: có hơn bài báo gốc không & MED có ý nghĩa gì?"
        ),
    )
    _add_pic_fit(s21, _pic("chart_03_med_and_thresholds.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g21 = _detail_row(s21, SLIDES_CARDS["s21_cards"], y=4.44, h=2.50, gap=0.20, title_size=12.9, body_size=11.7, space_after=6.5, line_spacing=1.19)
    add_fade_entrance_animations(s21, g21)

    # =========================================================================
    # SLIDE 22: Ý nghĩa MED & Đối chiếu minh bạch TAMER gốc
    # =========================================================================
    s22 = _content_slide(
        prs, "PHẦN 04 • ĐỐI CHIẾU & Ý NGHĨA", "Giá trị thực tế của MED & So sánh minh bạch với bài báo gốc",
        "ExpRate vẫn là chỉ số số 1 — MED giải thích sâu sự khác biệt ở nhóm lỗi nặng (edit ≥ 3)",
        22,
        _notes(
            "[09:15–09:50 | 35s]",
            "3 click: Trả lời thẳng bài báo gốc → Bằng chứng lỗi nặng edit≥3 → 3 đóng góp thực chất.",
            "Chưa vượt ExpRate bài báo gốc (train 300–400 ep), nhưng ở nhóm lỗi nặng (≥3 ký tự) M4 giảm vỡ cấu trúc từ −0,31 đến −0,40 bước trên cả 3 tập. Ba đóng góp thực chất: quy tắc PE sau GAT, đánh giá sâu lỗi nặng/nhẹ, và ứng dụng chạy thật.",
            "Xem bậc thang tăng giảm M1 → M5 ở Slide 23."
        ),
    )
    _add_pic_fit(s22, _pic("chart_03b_exprate_vs_med_meaning.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g22 = _detail_row(s22, SLIDES_CARDS["s22_cards"], y=4.44, h=2.50, gap=0.20, title_size=12.8, body_size=11.6, space_after=6.0, line_spacing=1.19)
    add_fade_entrance_animations(s22, g22)

    # =========================================================================
    # SLIDE 23: Ablation Waterfall M1 -> M5
    # =========================================================================
    s23 = _content_slide(
        prs, "PHẦN 04 • SO SÁNH BƯỚC", "Mức tăng giảm độ chính xác qua từng bước M1 → M5",
        "Tách bạch rõ ràng bước đơn biến sạch (M2 → M3) với các bước thay đổi tổ hợp (M3 → M4 → M5)",
        23,
        _notes(
            "[09:50–10:15 | 25s]",
            "3 click: Bằng chứng đơn biến → Cách đọc bước tổ hợp → Kiểm định thống kê tiếp theo.",
            "Đọc thẳng đúng tinh thần khoa học: bước M2 → M3 (+1,33 đpt) là bằng chứng chắc nhất vì chỉ đổi vị trí PE; các bước sau đổi nhiều yếu tố nên đọc thận trọng và cần lặp 3–5 seed.",
            "Xem 4 mẫu viết tay thật M3 thắng hoàn toàn ở Slide 24."
        ),
    )
    _add_pic_fit(s23, _pic("chart_04_ablation_waterfall.png"), 0.50, 1.00, 12.33, 3.24, pad_border=True)
    g23 = _detail_row(s23, SLIDES_CARDS["s23_cards"], y=4.44, h=2.50, gap=0.20, title_size=12.7, body_size=11.6, space_after=6.0, line_spacing=1.19)
    add_fade_entrance_animations(s23, g23)

    # =========================================================================
    # SLIDE 24: 4 mẫu thật 2019 (M3 đúng 100%, M1 & M2 sai)
    # =========================================================================
    s24 = _content_slide(
        prs, "PHẦN 04 • VÍ DỤ THỰC TẾ", "4 biểu thức THẬT (2019): M3 đúng 100%, M1 & M2 đều sai",
        "Minh họa cụ thể trường hợp đặt tọa độ 2D sau GAT giúp xử lý chính xác cấu trúc lồng sâu",
        24,
        _notes(
            "[10:15–10:40 | 25s]",
            "3 click hiện nhận xét điểm chung, cơ chế M3 thắng và số liệu đối ứng đầy đủ để tránh chọn mẫu thiên lệch.",
            "4 ca thật chứa phân số kép, căn bậc hai, tổng sigma. Đồng thời công bố đầy đủ bảng đối ứng 2019: cùng đúng 434, chỉ M3 đúng 140, chỉ M1 đúng 148.",
            "Chuyển sang phân tích 625 lỗi của M3 trên 2019 (Slide 25)."
        ),
    )
    _add_pic_fit(s24, _pic("chart_05_real_m3_wins.png"), 0.50, 1.00, 12.33, 3.80, pad_border=True)
    g24 = _detail_row(s24, SLIDES_CARDS["s24_cards"], y=4.98, h=1.96, gap=0.20, title_size=12.7, body_size=11.4, space_after=5.5, line_spacing=1.18)
    add_fade_entrance_animations(s24, g24)

    # =========================================================================
    # SLIDE 25: Phân tích 625 lỗi của M3 (2019)
    # =========================================================================
    s25 = _content_slide(
        prs, "PHẦN 04 • PHÂN TÍCH LỖI", "625 lỗi của M3 (2019): 57,8% là lỗi nhẹ (chỉ sửa 1–2 ký tự)",
        "239 mẫu sai 1 token (38,2%) + 122 mẫu sai 2 token (19,5%)  •  Trung bình nhóm sai chỉ 3,88 bước",
        25,
        _notes(
            "[10:40–11:05 | 25s]",
            "3 click tóm tắt phân bố lỗi nhẹ, 3 nhóm nhầm lẫn và cầu nối sang Demo hậu kiểm nhanh.",
            "Chính vì hơn một nửa số lỗi chỉ lệch 1–2 ký tự (nhầm mặt chữ, hoa/thường hoặc đóng ngoặc dài), nên hướng ứng dụng thực tế hiệu quả nhất là hỗ trợ hậu kiểm nhanh kèm render KaTeX tức thì.",
            "Chuyển sang ứng dụng Demo chạy thật ở Slide 26."
        ),
    )
    _add_pic_fit(s25, _pic("chart_06_m3_error_profile.png"), 0.50, 0.99, 12.33, 1.88, pad_border=True)
    _add_pic_fit(s25, _pic("chart_07a_real_m3_errors.png"), 0.50, 2.98, 12.33, 1.72, pad_border=True)
    g25 = _detail_row(s25, SLIDES_CARDS["s25_cards"], y=4.84, h=2.12, gap=0.20, title_size=12.6, body_size=11.2, space_after=5.0, line_spacing=1.17)
    add_fade_entrance_animations(s25, g25)

    # =========================================================================
    # SLIDE 26: Ứng dụng Demo chạy thật (cập nhật kết quả test thật b473933!)
    # =========================================================================
    s26 = _content_slide(
        prs, "PHẦN 04 • ỨNG DỤNG DEMO", "Ứng dụng thực tế: Trợ lý số hóa công thức từ trang giấy",
        "Chạy 100% offline bằng checkpoint thật (M4/M3/M5) • ~1–2,3s/công thức trên CPU Apple Silicon",
        26,
        _notes(
            "[11:05–11:55 | 50s (hoặc chuyển sang demo live ./App/start_demo.sh)]",
            "3 click: Kiến trúc 3 tầng → Số liệu kiểm thử thật → Hậu kiểm tức thì & ca khó trung thực.",
            "Ứng dụng chạy thật bằng checkpoint M4 (mặc định) và so sánh song song với M3 trên cùng crop chuẩn CROHME. "
            "Điểm nổi bật đã kiểm chứng: anh03.jpg đúng 100% (M4 95,4% / ~1,0s), anh04.jpg đúng 100% (99,9%), anh05.jpg xuyên thấu mặt sau dòng 2 M3 đúng 100% (85,5%). "
            "Ca bóng đậm anh02.jpg chỉ thiếu 1 dấu '(' (MED=1) sửa 2 giây; anh01/anh06 ghi nhận trung thực giới hạn độ phân giải.",
            "Sang Slide 27: Tổng kết đóng góp, hạn chế và hướng phát triển."
        ),
    )
    v26 = _add_video_fit(s26, _vid("vid_23_demo_pipeline.mp4"), _pic("chart_07b_demo_pipeline_real.png"), 0.50, 1.00, 12.33, 3.18, pad_border=True)
    g26 = _detail_row(s26, SLIDES_CARDS["s26_cards"], y=4.38, h=2.56, gap=0.20, title_size=12.7, body_size=11.2, space_after=5.5, line_spacing=1.18)
    add_fade_entrance_animations(s26, g26, autoplay_video_spids=[v26.shape_id])

    # =========================================================================
    # SLIDE 27: Tổng kết đóng góp, Hạn chế & Hướng phát triển
    # =========================================================================
    s27 = _content_slide(
        prs, "PHẦN 05 • TỔNG KẾT", "Tổng kết đóng góp, Hạn chế & Hướng phát triển",
        "Đánh giá cân bằng: 4 đóng góp thực chất, 4 hạn chế thẳng thắn và lộ trình khắc phục rõ ràng",
        27,
        _notes(
            "[11:55–12:15 | 20s]",
            "3 click: 4 Đóng góp → 4 Hạn chế → 4 Hướng phát triển.",
            "Tổng kết thẳng thắn và mạch lạc để Hội đồng nắm trọn cả thành quả đạt được lẫn hướng hoàn thiện tiếp theo: chạy lặp nhiều seed, tách lẻ nhân tố, đồ thị thưa tiết kiệm bộ nhớ và huấn luyện dài có giảm LR.",
            "Chuyển sang lời cảm ơn Hội đồng (Slide 28)."
        ),
    )
    v27 = _add_video_fit(s27, _vid("vid_24_sparse_future.mp4"), _pic("ann_08_sparse_future.png"), 0.50, 1.06, 5.95, 3.06, pad_border=True)
    g_road = _detail_card(
        s27, 0.50, 4.30, 5.95, 2.62, "→  4 Hướng phát triển ưu tiên", "amber", "soft_amber",
        SLIDES_CARDS["s27_road"], title_size=12.6, body_size=10.7, space_after=5.2,
    )
    g_con = _detail_card(
        s27, 6.72, 1.06, 6.11, 2.86, "✓  4 Đóng góp chính của đề án", "green", "soft_green",
        SLIDES_CARDS["s27_con"], title_size=12.8, body_size=10.9, space_after=5.8,
    )
    g_lim = _detail_card(
        s27, 6.72, 4.10, 6.11, 2.82, "⚠  4 Hạn chế thẳng thắn", "red", "soft_red",
        SLIDES_CARDS["s27_lim"], title_size=12.8, body_size=10.9, space_after=5.5,
    )
    add_fade_entrance_animations(s27, [g_con, g_lim, g_road], autoplay_video_spids=[v27.shape_id])

    # =========================================================================
    # SLIDE 28: Closing Hero
    # =========================================================================
    s28 = prs.slides.add_slide(prs.slide_layouts[6])
    s28.shapes.add_picture(str(_pic("img_01_cover_bg.jpg")), Inches(0), Inches(0), width=Inches(13.333), height=Inches(7.5))
    s28.shapes.add_picture(str(_pic("cover_scrim_left.png")), Inches(0), Inches(0), width=Inches(13.333), height=Inches(7.5))
    v28 = s28.shapes.add_movie(
        str(_vid("vid_01_cover_right.mp4")),
        Inches(8.85), Inches(0.0), width=Inches(4.483), height=Inches(7.5),
        poster_frame_image=str(_vid("poster_01_cover_right.jpg")),
        mime_type="video/mp4",
    )
    _rect(s28, 0, 0, 0.24, 7.5, AMBER)
    _rect(s28, 0.72, 0.68, 0.94, 0.94, WHITE, CYAN, rounded=True, adj=0.5, line_pt=1.5)
    _add_pic_fit(s28, _pic("logo_hcmute.png"), 0.80, 0.76, 0.78, 0.78)
    _text(s28, 1.88, 0.84, 6.80, 0.64, "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH\nĐề án Thạc sĩ Khoa học Máy tính — Đợt 4/2026", size=13.2, bold=True, color=RGBColor(186, 230, 253))
    _text(s28, 0.72, 2.24, 7.95, 1.55, "XIN TRÂN TRỌNG CẢM ƠN\nQUÝ THẦY CÔ TRONG HỘI ĐỒNG!", size=32.5, bold=True, color=WHITE, line_spacing=1.15)
    _text(s28, 0.72, 3.92, 7.9, 0.86, "Em rất mong nhận được những ý kiến đóng góp quý báu\nvà câu hỏi phản biện từ Hội đồng.", size=16.5, color=RGBColor(226, 232, 240), line_spacing=1.35)
    c28_box = _rect(s28, 0.72, 4.96, 8.00, 1.48, NAVY_MID, AMBER, rounded=True, adj=0.06, line_pt=1.6)
    c28_txt = _text(
        s28, 1.00, 5.04, 7.46, 1.32,
        "Phan Hoàng Khải (2531308)  •  GVHD: TS. Bùi Mạnh Quân\n"
        "Sẵn sàng trình diễn trực tiếp ứng dụng (./App/start_demo.sh)\n"
        "và đối chiếu mã nguồn, số liệu, checkpoint khi Hội đồng yêu cầu.",
        size=13.4, color=GOLD_TEXT, line_spacing=1.38, valign=MSO_ANCHOR.MIDDLE,
    )
    _text(s28, 11.4, 7.06, 1.43, 0.28, "28 / 28", size=10, bold=True, color=RGBColor(148, 163, 184), align=PP_ALIGN.RIGHT)
    s28.notes_slide.notes_text_frame.text = _notes(
        "[12:15–12:30 | 15s]",
        "Click 1 hiện hộp sẵn sàng trình diễn & đối chiếu.",
        "Em xin trân trọng cảm ơn Quý Thầy Cô trong Hội đồng đã dành thời gian lắng nghe. Em sẵn sàng trình diễn trực tiếp ứng dụng và giải đáp các câu hỏi phản biện.",
        "Bấm sang Slide 29 (ẩn) nếu Hội đồng hỏi số liệu chi tiết từng năm."
    )
    add_slide_transition(s28, kind="fade", speed="med")
    add_fade_entrance_animations(s28, [group_ids(c28_box, c28_txt)], autoplay_video_spids=[v28.shape_id])

    # =========================================================================
    # SLIDE 29: Hidden Q&A Appendix (show="0")
    # =========================================================================
    s29 = _content_slide(
        prs, "PHỤ LỤC Q&A (ẨN)", "Bảng số liệu đóng băng M1–M5 & 4 câu chốt phản biện",
        "Chỉ mở khi Hội đồng hỏi sâu từng năm CROHME — khớp 100% RESULTS_FREEZE.md & pred_*.json",
        29,
        _notes(
            "[SLIDE ẨN | TRA CỨU PHẢN BIỆN]",
            "Chỉ mở khi Hội đồng hỏi số liệu chi tiết từng năm.",
            "Tất cả con số khớp 100% với RESULTS_FREEZE.md. Giữ giọng điệu bình tĩnh, khiêm tốn và minh bạch.",
            "Quay lại Slide 28 khi kết thúc phần hỏi đáp."
        ),
    )
    s29._element.set("show", "0")
    t29 = s29.shapes.add_table(9, 6, Inches(0.50), Inches(1.04), Inches(12.33), Inches(3.26)).table
    rows29 = [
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
    for r, row in enumerate(rows29):
        for c, val in enumerate(row):
            t29.cell(r, c).text = val
    _style_table(t29, [2.88, 1.89, 1.89, 1.89, 1.89, 1.89], fs=10.3, highlight_row=7, pad_tb=0.05, pad_lr=0.05)

    qx = 0.50
    for qq, qa in SLIDES_CARDS["s29_qas"]:
        _rect(s29, qx, 4.52, 2.94, 2.38, WHITE, BLUE, rounded=True, adj=0.06, line_pt=1.35)
        _rect(s29, qx, 4.52, 2.94, 0.06, BLUE)
        _text(s29, qx + 0.14, 4.64, 2.66, 0.52, qq, size=11.4, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE)
        _text(s29, qx + 0.14, 5.18, 2.66, 1.62, qa, size=10.6, color=SLATE, line_spacing=1.24)
        qx += 3.13

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    print(f"Saved 29-slide (28+1 Q&A) rich self-explanatory PPTX: {output_path} ({output_path.stat().st_size // 1024} KB)")
