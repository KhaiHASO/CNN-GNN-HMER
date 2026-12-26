# -*- coding: utf-8 -*-
"""
Bo slide PowerPoint 16 slide bao ve Thac si CNN-GAT-Transformer (HMER)
Phong cach hoc thuat toi gian (Academic Minimal / LaTeX Beamer):
- Nen trang tinh (#FFFFFF), chi 2 mau chu dao: Navy (#1B365D) + Do gach (#B83A2D).
- KHONG dung the bo goc (rounded cards), KHONG badge pill cau vong, KHONG banner gradient.
- Bang chuan Booktabs (chi ke ngang manh, khong luoi day, khong soc ran).
- 100% so lieu trich truc tiep tu source code tamer/ va ket qua chay THAT checkpoint M4 tren MfrDB0643.
"""
import json
import os
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement
from pptx.oxml.ns import qn

BASE_DIR = "/Users/macbookprom1max/Desktop/BaoVe_ThacSi_CNN_GNN_HMER/Slide_BaoVe_OneExpression"
ASSETS = os.path.join(BASE_DIR, "assets")
OUT_PPTX = os.path.join(BASE_DIR, "Slide_BaoVe_CNN_GNN_HMER_OneExpression.pptx")

META = json.load(open(os.path.join(ASSETS, "real_trace_MfrDB0643.json"), encoding="utf-8"))
NPZ = np.load(os.path.join(ASSETS, "real_trace_MfrDB0643.npz"))

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL = 16

# Academic restrained palette
C_WHITE = RGBColor(255, 255, 255)
C_INK = RGBColor(31, 41, 55)         # #1F2937
C_BODY = RGBColor(55, 65, 81)        # #374151
C_MUTED = RGBColor(107, 114, 128)    # #6B7280
C_RULE = RGBColor(209, 213, 219)     # #D1D5DB
C_CODE_BG = RGBColor(244, 245, 247)  # #F4F5F7
C_NAVY = RGBColor(27, 54, 93)        # #1B365D
C_BRICK = RGBColor(184, 58, 45)      # #B83A2D

FONT = "Arial"
MONO = "Courier New"


def set_bg(slide, color=C_WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_line(slide, x, y, w, h, color=C_RULE):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_box(slide, x, y, w, h, fill_c=C_CODE_BG, border_c=None, border_pt=0.75):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill_c is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_c
    else:
        shp.fill.background()
    if border_c is not None:
        shp.line.color.rgb = border_c
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_text(slide, x, y, w, h, text, size=12.5, bold=False, italic=False,
             color=C_INK, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
             font_name=FONT, line_spacing=1.22):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = font_name
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def add_rich_paras(slide, x, y, w, h, paras, size=12.2, color=C_BODY,
                   space_after=7, line_spacing=1.24, prefix=""):
    """paras: list of str or (lead_bold, body) or (lead_bold, lead_color, body)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, item in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if isinstance(item, tuple) and len(item) == 2:
            r0 = p.add_run()
            r0.text = prefix + item[0]
            r0.font.name = FONT
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = C_INK
            r1 = p.add_run()
            r1.text = item[1]
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.color.rgb = color
        elif isinstance(item, tuple) and len(item) == 3:
            r0 = p.add_run()
            r0.text = prefix + item[0]
            r0.font.name = FONT
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = item[1]
            r1 = p.add_run()
            r1.text = item[2]
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = prefix + item
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return tb


def add_code(slide, x, y, w, h, code, size=10.5, caption=None):
    top = y
    if caption:
        add_text(slide, x, y, w, 0.24, caption, size=9.8, italic=True, color=C_MUTED)
        top = y + 0.25
        h -= 0.25
    add_box(slide, x, top, w, h, fill_c=C_CODE_BG, border_c=C_RULE, border_pt=0.6)
    add_line(slide, x, top, 0.045, h, color=C_NAVY)
    add_text(slide, x + 0.14, top + 0.08, w - 0.22, h - 0.14, code,
             size=size, color=C_INK, font_name=MONO, line_spacing=1.28)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    """Booktabs-style cell borders via OOXML. arg: None (no border) or (hex_color, width_pt)."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    for tag, spec in [("a:lnL", left), ("a:lnR", right), ("a:lnT", top), ("a:lnB", bottom)]:
        existing = tcPr.find(qn(tag))
        if existing is not None:
            tcPr.remove(existing)
        ln = OxmlElement(tag)
        if spec is None:
            ln.set("w", "0")
            noFill = OxmlElement("a:noFill")
            ln.append(noFill)
        else:
            hex_c, pt_w = spec
            ln.set("w", str(int(pt_w * 12700)))
            ln.set("cap", "flat")
            ln.set("cmpd", "sng")
            ln.set("algn", "ctr")
            solid = OxmlElement("a:solidFill")
            srgb = OxmlElement("a:srgbClr")
            srgb.set("val", hex_c.lstrip("#"))
            solid.append(srgb)
            ln.append(solid)
        tcPr.append(ln)


def add_booktabs(slide, x, y, w, h, rows, col_widths, font_size=10.8, aligns=None,
                 highlight_row=None, highlight_color=C_BRICK, mono_cols=None):
    nr, nc = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    # Turn off default banded styling
    tblPr = tbl._tbl.tblPr
    for attr in ["bandRow", "firstRow", "bandCol", "firstCol", "lastRow", "lastCol"]:
        tblPr.set(attr, "0")
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            top_b = ("1B365D", 1.5) if ri == 0 else None
            bot_b = ("1B365D", 0.9) if ri == 0 else (("1B365D", 1.5) if ri == nr - 1 else ("E5E7EB", 0.45))
            set_cell_borders(cell, top=top_b, bottom=bot_b, left=None, right=None)
            p = cell.text_frame.paragraphs[0]
            p.alignment = aligns[ci] if aligns else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = MONO if (mono_cols and ci in mono_cols and ri > 0) else FONT
            r.font.size = Pt(font_size)
            r.font.bold = (ri == 0) or (highlight_row is not None and ri == highlight_row)
            if ri == 0:
                r.font.color.rgb = C_NAVY
            elif highlight_row is not None and ri == highlight_row:
                r.font.color.rgb = highlight_color
            else:
                r.font.color.rgb = C_INK
    return shape


def add_pic(slide, fname, x, y, w, h):
    p = os.path.join(ASSETS, fname)
    with Image.open(p) as im:
        iw, ih = im.size
    ratio = iw / ih
    if ratio >= w / h:
        fw, fh = w, w / ratio
    else:
        fh, fw = h, h * ratio
    fx = x + (w - fw) / 2
    fy = y + (h - fh) / 2
    return slide.shapes.add_picture(p, Inches(fx), Inches(fy), Inches(fw), Inches(fh))


def add_chrome(slide, num, section, title, lead=None):
    set_bg(slide, C_WHITE)
    # Minimal top thin rule + section label
    add_text(slide, 0.65, 0.30, 8.0, 0.24, section.upper(),
             size=9.5, bold=True, color=C_BRICK)
    add_text(slide, 8.9, 0.30, 3.78, 0.24, "MfrDB0643  ·  y = x^2  (CROHME train)",
             size=9.5, color=C_MUTED, align=PP_ALIGN.RIGHT)
    add_text(slide, 0.65, 0.54, 12.03, 0.44, title, size=21.5, bold=True, color=C_NAVY)
    add_line(slide, 0.65, 1.03, 12.03, 0.022, C_NAVY)
    if lead:
        add_text(slide, 0.65, 1.12, 12.03, 0.28, lead, size=11.5, italic=True, color=C_MUTED)

    # Minimal footer
    add_line(slide, 0.65, 7.06, 12.03, 0.01, C_RULE)
    add_text(slide, 0.65, 7.11, 9.5, 0.26,
             "Phan Hoàng Khải (2531308)  ·  Nhận dạng biểu thức toán học viết tay (CNN–GAT–Transformer)",
             size=9.2, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, 11.4, 7.11, 1.28, 0.26, f"{num} / {TOTAL}",
             size=9.5, bold=True, color=C_NAVY, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text.strip()


def build():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # ================================================================
    # SLIDE 1 — TRANG BÌA (Nền trắng học thuật, dải dọc Navy)
    # ================================================================
    s = prs.slides.add_slide(blank)
    set_bg(s, C_WHITE)
    add_line(s, 0, 0, 0.28, 7.5, C_NAVY)
    add_line(s, 0.28, 0, 0.06, 7.5, C_BRICK)

    add_text(s, 0.85, 0.92, 6.2, 0.30, "BẢO VỆ ĐỀ ÁN THẠC SĨ", size=11.0, bold=True, color=C_BRICK)
    add_line(s, 0.85, 1.26, 1.4, 0.03, C_BRICK)

    add_text(s, 0.85, 1.56, 6.4, 1.95,
             "Nhận dạng biểu thức toán học\nviết tay bằng kiến trúc\nCNN – GAT – Transformer",
             size=30.0, bold=True, color=C_NAVY, line_spacing=1.18)

    add_text(s, 0.85, 3.68, 6.1, 0.85,
             "Giải thích xuyên suốt mã nguồn tamer/ và số liệu chạy thật từ checkpoint M4\ntrên duy nhất một mẫu ảnh thuộc tập huấn luyện CROHME:\nMfrDB0643  —  nhãn chuẩn:  y = x ^ { 2 }",
             size=12.6, color=C_BODY, line_spacing=1.35)

    add_line(s, 0.85, 4.92, 5.8, 0.015, C_RULE)
    add_rich_paras(s, 0.85, 5.14, 6.0, 1.55, [
        ("Học viên: ", "Phan Hoàng Khải  (MSHV: 2531308)"),
        ("Dữ liệu: ", "CROHME 2014 / 2016 / 2019  (8.832 ảnh train, 113 tokens)"),
        ("Cấu trúc bài: ", "10 giai đoạn kiến thức theo OnBai.md"),
        ("Kiểm chứng: ", "Số liệu trích trực tiếp từ M4 best_model.ckpt (epoch 96)"),
    ], size=11.8, space_after=6, line_spacing=1.2)

    # Real image on right cleanly on white
    add_pic(s, "fig01_input_sample.png", 7.15, 2.05, 5.55, 2.75)
    add_line(s, 7.15, 4.86, 5.55, 0.012, C_RULE)
    add_text(s, 7.15, 4.96, 5.55, 0.55,
             "Ảnh MfrDB0643 (79×149 px) được theo dõi từ ma trận pixel đầu vào\nđến vector 256d, đồ thị 50 nút, attention thật và kết quả LaTeX.",
             size=10.5, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.28)

    add_notes(s, (
        "Kính chào quý Thầy Cô trong Hội đồng. Để chứng minh mình nắm rõ từng dòng mã và từng phép toán trong đề án, "
        "em trình bày toàn bộ 16 slide xoay quanh duy nhất một mẫu ảnh thật trong tập huấn luyện CROHME: mã MfrDB0643, "
        "biểu thức y = x ^ { 2 }, kích thước 79×149 pixel. Mọi con số tensor, trọng số GAT, bản đồ Cross-Attention và "
        "giá trị loss trong bài đều được chạy trực tiếp từ checkpoint M4 đã huấn luyện (epoch 96), không dùng số minh họa giả định."
    ))

    # ================================================================
    # SLIDE 2 — TỔNG QUAN LỘ TRÌNH 10 GIAI ĐOẠN
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 2, "Tổng quan · OnBai.md",
               "Đường đi của biểu thức MfrDB0643 qua 10 giai đoạn",
               "Mọi khái niệm được nối theo đúng quan hệ tiên quyết trong OnBai.md và ánh xạ vào mã nguồn thực tế")

    # Clean minimal horizontal pipeline (text + thin arrows)
    pipe = [
        ("Ảnh đầu vào", "[1, 1, 79, 149]\nToTensor [0, 1]"),
        ("DenseNet + Conv1×1", "[1, 256, 5, 10]\nencoder.py"),
        ("Grid Graph + GAT", "50 nút, 8 hướng\ngat.py (1L4H)"),
        ("2D ImgPosEnc", "X (128) + Y (128)\npos_enc.py"),
        ("TAMER Decoder", "3L, ARM, StructSim\ndecoder.py"),
        ("LaTeX đầu ra", "y = x ^ { 2 }\nP = 0.9993–1.0000"),
    ]
    px = 0.65
    pw = 1.76
    gap = 0.29
    for i, (t1, t2) in enumerate(pipe):
        add_line(s, px, 1.62, pw, 0.035, C_BRICK if i in (2, 3) else C_NAVY)
        add_text(s, px, 1.72, pw, 0.30, t1, size=11.5, bold=True, color=C_BRICK if i in (2, 3) else C_NAVY, align=PP_ALIGN.CENTER)
        add_text(s, px, 2.02, pw, 0.46, t2, size=10.2, color=C_MUTED, align=PP_ALIGN.CENTER, font_name=MONO, line_spacing=1.18)
        if i < len(pipe) - 1:
            add_text(s, px + pw, 1.78, gap, 0.34, "→", size=14, color=C_MUTED, align=PP_ALIGN.CENTER)
        px += pw + gap

    add_line(s, 0.65, 2.70, 12.03, 0.012, C_RULE)

    # Clean booktabs roadmap table (instead of 10 rainbow cards)
    add_booktabs(s, 0.65, 2.92, 12.03, 3.82, [
        ["Giai đoạn", "Slide", "Nội dung chính theo OnBai.md", "Tệp mã nguồn đối chiếu"],
        ["GĐ 1. Đại số tuyến tính", "3", "Pixel [0,1], vector h(2,7) 256 chiều, tensor và phép chiếu tuyến tính", "tamer/model/encoder.py"],
        ["GĐ 2. Xác suất & Training", "4", "ce_loss + struct_loss, xác suất thật 8 bước, Adadelta (lr=1.0), epoch", "tamer/lit_tamer.py"],
        ["GĐ 3. CNN & DenseNet", "5", "4 bước ceil(x/2) → lưới 5×10 và bản đồ chuẩn L2 kích hoạt thật", "tamer/model/encoder.py"],
        ["GĐ 4. Cơ chế Attention", "6", "Q, K, V và Scaled Dot-Product Attention (Self vs Cross vs Multi-head)", "transformer/attention.py"],
        ["GĐ 5. Graph & GAT (trọng tâm)", "7–8", "Lưới 8 hướng bắt x→2; Additive Attention + rel_bias[4,9] thật từ M4", "encoder.py, gat.py"],
        ["GĐ 6. 2D PE & Rel. Bias", "9", "ImgPosEnc (X trước, Y sau); so sánh M2 (PE→GAT), M3 (GAT→PE), M4", "tamer/model/pos_enc.py"],
        ["GĐ 7. Transformer & TAMER", "10–11", "Token IDs, L2R/R2L, Cross-Attention thật, ARM Coverage, struct_out", "decoder.py, arm.py, utils.py"],
        ["GĐ 8. Dữ liệu & Thực nghiệm", "12", "CROHME 8.832 train, 3 test sets, ScaleToLimitRange, Dynamic Batching", "config/crohme.yaml, transforms.py"],
        ["GĐ 9. Đánh giá & Thống kê", "13–14", "Levenshtein trên y=x², kết quả thật M1–M5 (2014/16/19), tham số, p-value", "03_Checkpoints_Va_KetQua_M1_M5/"],
        ["GĐ 10. Bảo vệ & Phản biện", "15–16", "4 câu hỏi phản biện trung thực (M1 vs M4, M5, seed 7, M3b) & Demo CPU", "BaoVe_Lan2/"],
    ], [2.75, 0.85, 5.75, 2.68], font_size=10.5,
       aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
       highlight_row=5, highlight_color=C_BRICK, mono_cols={3})

    add_notes(s, (
        "Slide này tóm tắt đúng 10 giai đoạn ôn tập trong OnBai.md và gắn trực tiếp với từng tệp mã nguồn trong thư mục tamer/. "
        "Phía trên là đường ống tensor thật của ảnh MfrDB0643 từ kích thước 79×149 đến chuỗi LaTeX đầu ra. "
        "Trọng tâm đóng góp kỹ thuật nằm ở Giai đoạn 5–6 (tích hợp GAT 8 hướng và thứ tự 2D Positional Encoding); "
        "trọng tâm khoa học nằm ở Giai đoạn 9–10 (giải thích trung thực kết quả M1–M5 và các hạn chế)."
    ))

    # ================================================================
    # SLIDE 3 — GĐ 1: ĐẠI SỐ TUYẾN TÍNH & TENSOR THẬT
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 3, "Giai đoạn 1 · Đại số tuyến tính",
               "Kích thước tensor và giá trị số thật qua từng phép biến đổi",
               "Đầu vào MfrDB0643 sau ToTensor() không phải 'chữ x' mà là ma trận số thực trong đoạn [0, 1]")

    add_pic(s, "fig01_input_sample.png", 0.65, 1.54, 12.03, 3.30)

    # Bottom split: left booktabs tensor trace, right real vector snippet
    add_text(s, 0.65, 4.98, 7.1, 0.26, "Bảng 1. Kích thước tensor thật khi chạy M4 trên MfrDB0643 (encoder.py)",
             size=10.5, bold=True, color=C_NAVY)
    add_booktabs(s, 0.65, 5.26, 7.1, 1.58, [
        ["Bước biến đổi", "Kích thước (shape)", "Phép toán đại số"],
        ["Ảnh sau ToTensor()", "[1, 1, 79, 149]", "Chia uint8 / 255.0 → float32"],
        ["Đầu ra DenseNet", "[1, 684, 5, 10]", "Convolution + Concatenate"],
        ["feature_proj (1×1)", "[1, 256, 5, 10]", "Linear chiếu 684 → 256 kênh"],
        ["view → GAT → reshape", "[1, 50, 256] → [1, 5, 10, 256]", "Flatten 5×10 thành 50 nút"],
    ], [2.25, 2.55, 2.30], font_size=10.2, mono_cols={1})

    hv = NPZ["h_x_256"]
    hnorm = float(np.linalg.norm(hv))
    h_str = (
        f"# Nút 'x' tại ô (r=2, c=7), d = 256\n"
        f"h[2,7][:6] = [{hv[0]:+.3f}, {hv[1]:+.3f}, {hv[2]:+.3f},\n"
        f"              {hv[3]:+.3f}, {hv[4]:+.3f}, {hv[5]:+.3f}]\n"
        f"h[2,7][6:12] = [{hv[6]:+.3f}, {hv[7]:+.3f}, {hv[8]:+.3f},\n"
        f"                {hv[9]:+.3f}, {hv[10]:+.3f}, {hv[11]:+.3f}]\n"
        f"||h[2,7]||_2 = {hnorm:.2f}  (256 số thực)"
    )
    add_code(s, 8.05, 4.98, 4.63, 1.86, h_str, size=9.8,
             caption="Vector đặc trưng thật h[2,7] trích từ checkpoint M4")

    add_notes(s, (
        "Trên hình là mẫu MfrDB0643 khi phóng to vùng 8×8 pixel thực tế ngay trên nét chữ x (dòng 20–27, cột 87–94). "
        "Sau bước ToTensor(), mọi giá trị pixel được chuẩn hóa về 0.0 (nền) hoặc 1.0 (mực). "
        "Qua DenseNet, 1 ảnh [1,1,79,149] trở thành tensor [1,684,5,10], sau đó Conv 1×1 chiếu về 256 kênh. "
        "Bên phải là 12 chiều đầu tiên thật sự của vector nút x tại ô (2,7) trích trực tiếp từ checkpoint M4, với chuẩn L2 bằng 13.49."
    ))

    # ================================================================
    # SLIDE 4 — GĐ 2: XÁC SUẤT & QUÁ TRÌNH TRAINING
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 4, "Giai đoạn 2 · Xác suất & Quá trình Training",
               "Hàm mất mát thật, xác suất có điều kiện và vòng lặp cập nhật trọng số",
               "Đối chiếu trực tiếp hàm training_step() trong tamer/lit_tamer.py và xác suất suy luận thật của M4 trên MfrDB0643")

    # Left: real code from lit_tamer.py + conceptual training loop notes
    code_train = (
        "def training_step(self, batch, _):\n"
        "    tgt, out = to_bi_tgt_out(batch.indices, dev)\n"
        "    struct_out, _ = to_struct_output(batch.indices, dev)\n"
        "    out_hat, sim = self(batch.imgs, batch.mask, tgt)\n"
        "\n"
        "    loss = ce_loss(out_hat, out)\n"
        "    struct_loss = ce_loss(sim, struct_out, ignore_idx=-1)\n"
        "    return loss + struct_loss  # Adadelta, lr=1.0"
    )
    add_code(s, 0.65, 1.58, 5.85, 2.30, code_train, size=10.0,
             caption="Trích từ tamer/lit_tamer.py (dòng 94–112)")

    add_rich_paras(s, 0.65, 4.10, 5.85, 2.70, [
        ("Tại sao máy tự học được? ", "Kernel CNN, ma trận W, vector a trong GAT, Q/K/V đều khởi tạo ngẫu nhiên; Backpropagation dùng Chain Rule tính đạo hàm ∂L/∂θ rồi Adadelta cập nhật."),
        ("Xác suất có điều kiện: ", "Mô hình tối đa hóa P(y_t | ảnh, y_<t), tương đương cực tiểu hóa -log P(y_t). Khi P tiến tới 1, Cross-Entropy tiến về 0."),
        ("Loss thật trên MfrDB0643 (M4, epoch 96): ", f"ce_loss = {META['loss_tok']:.5f},  struct_loss = {META['loss_struct']:.5f},  tổng = {META['loss_tok']+META['loss_struct']:.5f}."),
        ("Quy mô huấn luyện: ", "8.832 ảnh chia batch cỡ 8; đi hết 1 lượt = 1 epoch; chạy 100 epoch."),
    ], size=11.4, space_after=8.5, line_spacing=1.24)

    # Right: REAL probabilities at all 8 steps of MfrDB0643!
    add_text(s, 6.82, 1.58, 5.86, 0.26, "Bảng 2. Xác suất thật P(token đúng) của M4 trên MfrDB0643 (L2R)",
             size=10.5, bold=True, color=C_NAVY)
    p_rows = [["Bước", "Đầu vào", "Nhãn đúng", "ID", "P(đúng)", "Dự đoán"]]
    for st in META["steps"]:
        p_rows.append([
            str(st["step"]),
            st["in_tok"],
            st["gt_tok"],
            str(st["gt_id"]),
            f"{st['p_gt']:.4f}",
            st["pred_tok"],
        ])
    add_booktabs(s, 6.82, 1.88, 5.86, 3.62, p_rows,
                 [0.62, 0.98, 1.05, 0.65, 1.28, 1.28], font_size=10.5,
                 aligns=[PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.CENTER],
                 highlight_row=6, highlight_color=C_BRICK, mono_cols={1, 2, 4, 5})

    add_text(s, 6.82, 5.66, 5.86, 1.10,
             "Lưu ý: Vì MfrDB0643 thuộc tập train và checkpoint M4 đã qua 96 epoch, xác suất ở cả 8 bước đều đạt 0.9993–1.0000. "
             "Điều này phản ánh khả năng khớp tốt trên tập train; chất lượng tổng quát hóa phải đánh giá trên 3 tập test CROHME 2014/2016/2019 (Slide 14).",
             size=10.8, italic=True, color=C_MUTED, line_spacing=1.28)

    add_notes(s, (
        "Ở Slide 4, em trích thẳng hàm training_step trong lit_tamer.py. Mô hình tối ưu tổng hai hàm Cross-Entropy: "
        "ce_loss cho chuỗi token (lẫn 2 chiều L2R và R2L) và struct_loss cho quan hệ cha-con của cây cú pháp. "
        "Trên bảng bên phải là xác suất thật khi chạy checkpoint M4 trên MfrDB0643 ở cả 8 bước — ví dụ bước 5 đoán số mũ '2' đạt 0.9995, "
        "nên tổng loss chỉ còn 0.00026. Tất nhiên em nhấn mạnh rõ với Hội đồng: vì đây là mẫu trong tập train nên loss rất thấp; "
        "năng lực thực sự phải đo trên 3 tập test độc lập ở Slide 14."
    ))

    # ================================================================
    # SLIDE 5 — GĐ 3: CNN & DENSENET ENCODER
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 5, "Giai đoạn 3 · CNN & DenseNet Encoder",
               "Từ 79×149 pixel thành lưới đặc trưng 5×10 (= 50 nút)",
               "Bốn bước giảm chiều ceil(x/2) trong encoder.py và bản đồ chuẩn L2 kích hoạt thật từ DenseNet")

    add_pic(s, "fig02_densenet_feature_grid.png", 0.65, 1.54, 12.03, 3.60)

    add_line(s, 0.65, 5.26, 12.03, 0.012, C_RULE)

    add_rich_paras(s, 0.65, 5.42, 6.2, 1.46, [
        ("DenseBlock (16 lớp, growth_rate=24): ", "Mỗi _Bottleneck dùng Conv 1×1 nén kênh (4×24=96) rồi Conv 3×3 trích nét và nối tắt Concatenate với đầu vào → giữ nguyên nét chữ mảnh."),
        ("Chuẩn hóa & điều chuẩn: ", "BatchNorm2d + ReLU + Dropout(0.2) trong từng khối; sau DenseBlock thứ 3 có post_norm rồi Conv 1×1 đưa 684 → 256 kênh."),
    ], size=11.1, space_after=8, line_spacing=1.22)

    add_booktabs(s, 7.10, 5.42, 5.58, 1.44, [
        ["Tầng giảm chiều (encoder.py)", "Cao (H)", "Rộng (W)"],
        ["conv1 (kernel=7, stride=2, pad=3)", "79 → 40", "149 → 75"],
        ["max_pool2d(2, ceil_mode=True)", "40 → 20", "75 → 38"],
        ["trans1 + trans2 avg_pool2d(2, ceil)", "20 → 10 → 5", "38 → 19 → 10"],
    ], [3.28, 1.15, 1.15], font_size=10.2,
       aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER], mono_cols={1, 2})

    add_notes(s, (
        "Hình bên trái phủ lưới 5×10 trực tiếp lên ảnh MfrDB0643; hình bên phải là chuẩn L2 thật của tensor sau lớp feature_proj Conv 1×1. "
        "Các ô chứa nét đậm như dấu '=' tại (1,3)-(2,3) đạt chuẩn 29.8–30.2, chữ 'x' tại (2,6) đạt 26.3, và số mũ '2' tại (1,8) đạt 21.5; "
        "trong khi các ô nền trống chỉ khoảng 7.8–10.5. Bên dưới là đúng 4 bước làm tròn lên ceil(x/2) trong mã nguồn encoder.py."
    ))

    # ================================================================
    # SLIDE 6 — GĐ 4: CƠ CHẾ ATTENTION (DOT-PRODUCT)
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 6, "Giai đoạn 4 · Cơ chế Attention",
               "Scaled Dot-Product Attention trong Transformer",
               "Khi sinh số mũ '2', Decoder tạo Query để chấm điểm toàn bộ 50 nút ảnh qua Key rồi lấy tổng có trọng số Value")

    # Clean equation on white (no dark navy box!)
    add_text(s, 0.65, 1.66, 12.03, 0.62,
             "Attention(Q, K, V)  =  softmax( Q · Kᵀ / √d_k ) · V",
             size=24.0, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER, font_name=MONO)
    add_text(s, 0.65, 2.30, 12.03, 0.30,
             "d_model = 256,   nhead = 8   →   d_k = 256 / 8 = 32   →   √d_k ≈ 5.66   (tránh dot-product lớn làm bão hòa Softmax)",
             size=11.0, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_line(s, 0.65, 2.74, 12.03, 0.012, C_RULE)

    # 3 clean columns (no borders/boxes)
    cols = [
        ("1. Tính điểm tương đồng", "Q = X·W_Q (câu hỏi cần tìm)\nK = X·W_K (mô tả từng ô ảnh)\n\nNhân vô hướng Q·Kᵀ / √d_k trả về ma trận điểm cho biết ô nào khớp nhất với bước giải mã hiện tại."),
        ("2. Trọng số Softmax", "Đưa điểm tương đồng qua Softmax theo chiều key để mọi trọng số α_i ≥ 0 và Σ α_i = 1.\n\nVí dụ ở bước 5 sinh số '2', ô (1,8) thực tế nhận đỉnh α = 0.283 (cao nhất toàn lưới 5×10)."),
        ("3. Tổng có trọng số Value", "Context c = Σ α_i · v_i với V = X·W_V.\n\nNút nền trống có trọng số nhỏ bị triệt tiêu; vector ngữ cảnh giữ chủ yếu đặc trưng vùng số mũ '2' để dự đoán ID 13."),
    ]
    cx = 0.65
    for idx, (hd, bd) in enumerate(cols):
        add_text(s, cx, 2.98, 3.70, 0.32, hd, size=13.0, bold=True, color=C_NAVY)
        add_line(s, cx, 3.31, 0.70, 0.025, C_BRICK if idx == 1 else C_NAVY)
        add_text(s, cx, 3.44, 3.70, 1.56, bd, size=11.4, color=C_BODY, line_spacing=1.28)
        cx += 4.16

    add_booktabs(s, 0.65, 5.20, 12.03, 1.58, [
        ["Cơ chế trong đề án", "Nguồn Q", "Nguồn K, V", "Phạm vi & chi phí", "Vị trí cài đặt"],
        ["Decoder Self-Attention", "Chuỗi token đã sinh", "Chuỗi token đã sinh", "Toàn bộ tiền tố (causal mask)", "transformer_decoder.py"],
        ["Decoder Cross-Attention", "Trạng thái Decoder", "50 nút ảnh Encoder", "Toàn cục 50 ô (+ ARM bias)", "attention.py"],
        ["GAT Attention (Slide 8)", "Nút i (Wh_i)", "Lân cận j (Wh_j)", "Cục bộ 8 hướng (Additive!)", "tamer/model/gat.py"],
    ], [2.60, 2.15, 2.15, 2.85, 2.28], font_size=10.5,
       aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
       highlight_row=3, highlight_color=C_BRICK, mono_cols={4})

    add_notes(s, (
        "Slide 6 tách bạch rõ cơ chế Scaled Dot-Product Attention trong Transformer với Additive Attention trong GAT. "
        "Ở Transformer Decoder (d_model=256, 8 đầu nên d_k=32), khi giải mã đến số mũ '2', Cross-Attention quét toàn cục cả 50 nút ảnh "
        "và trên dữ liệu thật ô (1,8) đạt đỉnh 0.283. Lưu ý hàng cuối cùng màu đỏ gạch: GAT ở Slide 8 KHÔNG dùng Q·K^T."
    ))

    # ================================================================
    # SLIDE 7 — GĐ 5A: GRID GRAPH 4 HƯỚNG VS 8 HƯỚNG
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 7, "Giai đoạn 5A · Đồ thị lưới (Grid Graph)",
               "Xây dựng đồ thị 8 hướng kèm self-loop từ lưới 5×10",
               "So sánh kết nối tại nút x (2,7) và nút số mũ 2 (1,8) trên mẫu MfrDB0643")

    add_pic(s, "fig03_grid_graph_4vs8.png", 0.65, 1.54, 12.03, 3.45)
    add_line(s, 0.65, 5.10, 12.03, 0.012, C_RULE)

    code_adj = (
        "# tamer/model/encoder.py — _build_grid_adjacency(mask)\n"
        "# 4 hướng vuông góc + 4 hướng chéo (DR, DL và đối xứng)\n"
        "adj_single[indices, indices] = 1     # self-loop mặc định\n"
        "adj.masked_fill_(padding_mask.unsqueeze(1), 0)\n"
        "adj.masked_fill_(padding_mask.unsqueeze(2), 0)\n"
        "adj[batch_idx, indices, indices] = 1 # giữ self-loop tránh NaN"
    )
    add_code(s, 0.65, 5.26, 6.75, 1.62, code_adj, size=9.6)

    add_rich_paras(s, 7.68, 5.28, 5.00, 1.60, [
        ("Tại sao cần 8 hướng? ", "Trên MfrDB0643, nút x nằm ở (2,7) còn số mũ 2 nằm ở (1,8) — lệch đúng (dy=-1, dx=+1). Đồ thị 4 hướng không có cạnh nối trực tiếp này."),
        ("Vai trò của self-loop: ", "Khi các ô padding bị cắt sạch cạnh khi dynamic batching, giữ lại cạnh tự thân đảm bảo mỗi hàng của ma trận attention có ít nhất 1 phần tử hợp lệ trước Softmax."),
    ], size=11.0, space_after=7, line_spacing=1.22)

    add_notes(s, (
        "Ở Giai đoạn 5A, hàm _build_grid_adjacency trong encoder.py biến lưới 5×10 thành đồ thị 50 nút, ma trận kề A kích thước 50×50. "
        "Hình (a) cho thấy nếu chỉ nối 4 hướng vuông góc, nút x (2,7) không nối thẳng tới số mũ 2 (1,8). "
        "Hình (b) là đồ thị thực tế đề án sử dụng: 8 hướng + self-loop. "
        "Đặc biệt khi gom batch có ô padding, mã nguồn cắt hết cạnh đi vào/ra ô padding nhưng gán lại đường chéo bằng 1 để Softmax không bị NaN."
    ))

    # ================================================================
    # SLIDE 8 — GĐ 5B: GAT ADDITIVE ATTENTION & TRỌNG SỐ THẬT M4
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 8, "Giai đoạn 5B · Graph Attention Network (GAT)",
               "GAT Additive Attention và tham số rel_bias thật từ checkpoint M4",
               "Khác với Transformer Dot-Product, gat.py tính điểm bằng vector aᵀ[Wh_i || Wh_j] cộng bias 9 hướng trước LeakyReLU")

    add_pic(s, "fig04_gat_real_weights.png", 0.65, 1.50, 12.03, 3.82)

    add_line(s, 0.65, 5.42, 12.03, 0.012, C_RULE)
    add_text(s, 0.65, 5.54, 12.03, 0.34,
             "e_ij = LeakyReLU( a₁ᵀ·Wh_i + a₂ᵀ·Wh_j + rel_bias[h, (dy+1)·3+(dx+1)] )     →     α_ij = softmax_j(e_ij)     (chỉ trên j kề i)",
             size=11.0, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER, font_name=MONO)

    add_rich_paras(s, 0.65, 5.96, 12.03, 0.96, [
        ("Kết quả thật trên MfrDB0643 (M4, Head 2): ", C_BRICK,
         "Tại nút x (2,7), trọng số attention chéo sang số mũ 2 (1,8) đạt 0.542 (54.2%), cao gấp 11 lần self-loop (0.049) và hơn 3.7 lần ô phía trên (0.147). Trung bình cả 4 head, ô (1,8) vẫn cao nhất (0.219)."),
        ("Chuyên biệt hóa của 4 head: ",
         "Head 0–2 học thiên về trục dọc và hướng số mũ (Sup idx=2 dương ở Head 1: +0.61, Head 2: +0.34); Head 3 học thiên về trục ngang (L: +0.63, R: +0.56)."),
    ], size=10.8, space_after=5, line_spacing=1.20)

    add_notes(s, (
        "Đây là hình minh chứng mạnh nhất của toàn bộ bài bảo vệ. Toàn bộ con số trên Slide 8 đều chạy trực tiếp từ checkpoint M4. "
        "Trong gat.py, em tối ưu bộ nhớ O(N) bằng cách tách vector a thành a1 và a2 để tính e_ij = a1^T Wh_i + a2^T Wh_j, "
        "cộng rel_bias[h, rel_idx] rồi mới qua LeakyReLU và Softmax trên 8 hướng + self-loop. "
        "Bốn ma trận 3×3 bên phải là giá trị thật học được sau 96 epoch — chúng tự phân công nhau: Head 1–2 mạnh về dọc và hướng mũ (idx=2), "
        "còn Head 3 mạnh về trái-phải. Kết quả trên đúng ảnh MfrDB0643, Head 2 dồn 54.2% trọng số từ chữ x sang đúng ô số mũ 2!"
    ))

    # ================================================================
    # SLIDE 9 — GĐ 6: 2D POSITIONAL ENCODING & M2–M4
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 9, "Giai đoạn 6 · 2D Positional Encoding & Relative Bias",
               "Thứ tự đặt 2D PE so với GAT: đối chiếu kiến trúc M2, M3 và M4",
               "Cả M2 lẫn M3 đều giữ đủ 2 phép LayerNorm trong encoder.py; điểm khác duy nhất là đặt PE trước hay sau GAT")

    # Note exact pos_enc.py order!
    add_text(s, 0.65, 1.56, 12.03, 0.56,
             "Cài đặt thật trong tamer/model/pos_enc.py (lớp ImgPosEnc, normalize=True, scale=2π):\n"
             "pos = cat((pos_x, pos_y), dim=3)  —  128 chiều đầu mã hóa tọa độ CỘT (X), 128 chiều sau mã hóa HÀNG (Y), tổng 256 chiều.",
             size=11.3, color=C_INK, font_name=MONO, line_spacing=1.3)
    add_line(s, 0.65, 2.22, 12.03, 0.012, C_RULE)

    # 3 clean vertical columns comparing M2, M3, M4
    cfgs = [
        ("M2 · Naive GAT (PE trước)", C_MUTED,
         ["feature  [b, 5, 10, 256]", "↓  + ImgPosEnc 2D", "↓  LayerNorm", "↓  + GAT (2L, 8H, no bias)", "↓  LayerNorm", "→  Decoder"],
         "ExpRate TB: 47.84%  (MED: 2.21)\n\nGiả thuyết: GAT trộn vector tọa độ (X,Y) giữa các ô lân cận, làm mờ thông tin vị trí tuyệt đối trước khi giải mã."),
        ("M3 · Corrected GAT (PE sau)", C_NAVY,
         ["feature  [b, 5, 10, 256]", "↓  + GAT (2L, 8H, no bias)", "↓  LayerNorm", "↓  + ImgPosEnc 2D", "↓  LayerNorm", "→  Decoder"],
         "ExpRate TB: 49.17%  (MED: 2.14)\n\nTăng +1.33% so với M2. GAT chỉ gom đặc trưng hình thái nét chữ thuần túy; tọa độ 2D giữ nguyên sắc nét."),
        ("M4 · Coord-Aware (1L4H+Bias)", C_BRICK,
         ["feature  [b, 5, 10, 256]", "↓  + GAT (1L, 4H + rel_bias)", "↓  LayerNorm", "↓  + ImgPosEnc 2D", "↓  LayerNorm", "→  Decoder"],
         "ExpRate TB: 48.98%  (MED: 2.06, tốt nhất)\n\nÍt tham số GAT hơn 1 nửa (65.7K vs 131.2K), đạt MED thấp nhất 3 năm (1.98 / 2.13 / 2.08)."),
    ]
    cx = 0.65
    for title, col, steps, desc in cfgs:
        add_line(s, cx, 2.48, 3.74, 0.04, col)
        add_text(s, cx, 2.58, 3.74, 0.34, title, size=12.5, bold=True, color=col)
        add_box(s, cx, 2.98, 3.74, 1.98, fill_c=C_CODE_BG, border_c=C_RULE, border_pt=0.6)
        add_text(s, cx + 0.16, 3.08, 3.42, 1.78, "\n".join(steps),
                 size=10.8, color=C_INK, font_name=MONO, line_spacing=1.28)
        add_text(s, cx, 5.10, 3.74, 1.15, desc, size=10.8, color=C_BODY, line_spacing=1.24)
        cx += 4.145

    add_line(s, 0.65, 6.38, 12.03, 0.012, C_RULE)
    add_text(s, 0.65, 6.46, 12.03, 0.44,
             "Lưu ý tách biến: Từ M3 (2L8H, không bias) sang M4 (1L4H, có rel_bias) thay đổi đồng thời 2 yếu tố. "
             "Vì vậy gói BaoVe_Lan2 đã tạo sẵn cấu hình M3b (1L4H, không bias, seed 7) để cô lập riêng tác dụng của Relative Position Bias.",
             size=10.8, bold=True, color=C_BRICK, line_spacing=1.2)

    add_notes(s, (
        "Một chi tiết kỹ thuật quan trọng từ mã nguồn pos_enc.py mà bản cũ viết ngược: trong ImgPosEnc, 128 chiều ĐẦU mã hóa tọa độ X (cột), "
        "128 chiều SAU mã hóa tọa độ Y (hàng), chuẩn hóa trong [0, 2π]. "
        "Khi so sánh M2 và M3, cả hai đều giữ nguyên 2 phép LayerNorm — chỉ đảo thứ tự PE trước hay sau GAT. "
        "Kết quả M3 tăng +1.33% ExpRate so với M2, ủng hộ giả thuyết tránh pha trộn tín hiệu tọa độ. "
        "Và em cũng ghi chú trung thực: muốn tách riêng đóng góp của rel_bias ở M4 thì phải chạy thêm M3b (1L4H không bias)."
    ))

    # ================================================================
    # SLIDE 10 — GĐ 7A: TOKENIZATION, BIDIRECTIONAL & DECODER
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 10, "Giai đoạn 7A · Tokenization & Transformer Decoder",
               "Ánh xạ từ vựng 113 tokens, huấn luyện 2 chiều và suy luận",
               "Dữ liệu thật từ CROHMEVocab (vocab.py) và hàm to_bi_tgt_out() cho MfrDB0643")

    # Token ID booktabs table
    add_text(s, 0.65, 1.54, 12.03, 0.26, "Bảng 3. Chuỗi đầu vào / đầu ra hai chiều thật (L2R và R2L) của MfrDB0643",
             size=10.5, bold=True, color=C_NAVY)
    add_booktabs(s, 0.65, 1.84, 12.03, 1.72, [
        ["Vị trí t", "0", "1", "2", "3", "4", "5", "6", "7"],
        ["L2R input (tgt[0])", "<sos> (1)", "y (106)", "= (22)", "x (105)", "^ (111)", "{ (109)", "2 (13)", "} (110)"],
        ["L2R target (out[0])", "y (106)", "= (22)", "x (105)", "^ (111)", "{ (109)", "2 (13)", "} (110)", "<eos> (2)"],
        ["R2L input (tgt[1])", "<eos> (2)", "} (110)", "2 (13)", "{ (109)", "^ (111)", "x (105)", "= (22)", "y (106)"],
        ["R2L target (out[1])", "} (110)", "2 (13)", "{ (109)", "^ (111)", "x (105)", "= (22)", "y (106)", "<sos> (1)"],
    ], [2.19, 1.23, 1.23, 1.23, 1.23, 1.23, 1.23, 1.23, 1.23], font_size=10.0,
       aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 8,
       mono_cols={1, 2, 3, 4, 5, 6, 7, 8})

    add_text(s, 0.65, 3.64, 12.03, 0.24,
             "Ghi chú: Tổng từ vựng = 113 tokens (<pad>=0, <sos>=1, <eos>=2 + 110 ký hiệu trong dictionary.txt).",
             size=9.8, italic=True, color=C_MUTED)

    add_line(s, 0.65, 4.02, 12.03, 0.012, C_RULE)

    # Bottom 2 columns: Decoder architecture vs Training/Inference
    add_text(s, 0.65, 4.20, 5.75, 0.30, "Kiến trúc Transformer Decoder (decoder.py)", size=12.8, bold=True, color=C_NAVY)
    add_rich_paras(s, 0.65, 4.54, 5.75, 2.26, [
        ("word_embed + WordPosEnc + Norm: ", "Nhúng token ID thành vector 256 chiều kèm mã hóa vị trí 1D trong chuỗi."),
        ("3 × TransformerDecoderLayer: ", "Masked Self-Attention (causal triu mask) → Cross-Attention nhìn 50 nút ảnh → FFN (256 → 1024 → 256), mỗi khối đều có Residual + LayerNorm."),
        ("proj (Linear 256 → 113): ", "Tạo logits cho 113 token; qua Softmax thu được xác suất bước tiếp theo."),
    ], size=11.2, space_after=8, line_spacing=1.24)

    add_text(s, 6.85, 4.20, 5.83, 0.30, "Khác biệt giữa Training và Inference", size=12.8, bold=True, color=C_NAVY)
    add_rich_paras(s, 6.85, 4.54, 5.83, 2.26, [
        ("Training (Teacher Forcing): ", "Đưa sẵn toàn bộ chuỗi đúng (L2R và R2L ghép thành batch 2B) vào Decoder để tính Loss song song cả 8 bước trong 1 lượt GPU."),
        ("Inference (Autoregressive): ", "Không có nhãn chuẩn; khởi đầu từ <sos>=1, sinh từng token nối tiếp bằng Beam Search (beam_size=10, α=1.0) đến khi gặp <eos>=2 hoặc max_len=150."),
        ("Tại sao ghép L2R + R2L? ", "Kế thừa BTTR/TAMER: ép Encoder học đặc trưng cân bằng từ cả hai phía trái→phải và phải→trái."),
    ], size=11.2, space_after=8, line_spacing=1.24)

    add_notes(s, (
        "Bảng 3 liệt kê chính xác toàn bộ token ID thật do to_bi_tgt_out sinh ra cho MfrDB0643. "
        "Lúc huấn luyện, cả hai nhánh L2R (mở bằng <sos>=1) và R2L (mở bằng <eos>=2) được ghép thành batch 2B chạy song song nhờ Teacher Forcing. "
        "Lúc kiểm thử, Decoder phải chạy tự hồi quy Autoregressive từng bước kết hợp Beam Search độ rộng 10 và length normalization α=1.0."
    ))

    # ================================================================
    # SLIDE 11 — GĐ 7B: CROSS-ATTENTION THẬT, ARM & STRUCTURAL LOSS
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 11, "Giai đoạn 7B · Cross-Attention thật, ARM & Structural Loss",
               "Minh chứng cơ chế đọc 2D: bản đồ chú ý và cây cú pháp thật",
               "Trích xuất trực tiếp từ TransformerDecoder lớp cuối và hàm to_struct_output() trên MfrDB0643")

    add_pic(s, "fig05_real_cross_attention.png", 0.65, 1.48, 12.03, 2.58)
    add_pic(s, "fig06_tamer_struct_tree.png", 0.65, 4.10, 12.03, 1.88)

    add_line(s, 0.65, 6.06, 12.03, 0.012, C_RULE)
    add_rich_paras(s, 0.65, 6.16, 12.03, 0.80, [
        ("ARM Coverage (arm.py): ",
         "Lưu tích lũy lịch sử attention qua (cumsum - curr) trên 2 tầng Decoder trước → Conv 5×5 (dc=32) → ReLU → Conv 1×1 → MaskBatchNorm2d. Kết quả trên hình trên: điểm chú ý trượt gọn từ (2,1) 'y' → (2,3) '=' → (2,5) 'x' → nhảy lên (1,8) '2' mà không lặp lại."),
        ("Structural Loss (StructSim trong decoder.py): ",
         "Tách nhánh L2R/R2L, dùng TransformerEncoder 1 lớp chấm điểm cặp (child, parent) để tối ưu song song cùng ce_loss; các token cú pháp '^', '{', '}' mang nhãn ignore (-1)."),
    ], size=10.3, space_after=4, line_spacing=1.18)

    add_notes(s, (
        "Bốn ảnh phía trên là bản đồ Cross-Attention thật của lớp Decoder cuối (trung bình 8 heads) khi chạy checkpoint M4 trên MfrDB0643: "
        "ở bước 0 mô hình nhìn vào chữ y tại (2,1); bước 1 sang dấu = tại (2,3); bước 2 sang chữ x tại (2,5); "
        "và bước 5 nhảy chính xác lên số mũ 2 tại (1,8) với giá trị lớn nhất 0.283. "
        "Phía dưới là nhãn cây cú pháp thật do hàm to_struct_output() tạo ra: struct_out = [-1, 0, 1, -1, -1, 2, -1, 6], "
        "trong đó số mũ '2' (idx=5) trỏ cha thẳng về cơ số 'x' (idx=2), còn các dấu '^', '{', '}' được gán -1 (ignore_idx)."
    ))

    # ================================================================
    # SLIDE 12 — GĐ 8: DỮ LIỆU CROHME & THIẾT LẬP THỰC NGHIỆM
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 12, "Giai đoạn 8 · Dữ liệu & Thiết lập thực nghiệm",
               "Bộ dữ liệu CROHME, tiền xử lý và cấu hình huấn luyện chuẩn",
               "Toàn bộ M1–M5 dùng chung siêu tham số từ config/crohme.yaml để đảm bảo so sánh công bằng")

    add_text(s, 0.65, 1.54, 6.25, 0.26, "Bảng 4. Cấu hình thực nghiệm chuẩn (config/crohme.yaml)",
             size=10.5, bold=True, color=C_NAVY)
    add_booktabs(s, 0.65, 1.84, 6.25, 3.60, [
        ["Thông số", "Giá trị", "Ghi chú"],
        ["Tập Train thực dùng", "8.832 ảnh", "CROHME.zip gốc 8.834 dòng"],
        ["3 tập Test chuẩn", "986 / 1.147 / 1.199", "CROHME 2014 / 2016 / 2019"],
        ["Vocabulary", "113 tokens", "3 đặc biệt + 110 ký hiệu"],
        ["Random Seed", "7", "deterministic = True"],
        ["Số Epoch", "100", "Check val mỗi 2 epoch"],
        ["Optimizer", "Adadelta (lr=1.0)", "Mixed Precision FP16"],
        ["Encoder / Decoder", "d=256, g=24, 16L", "Dec 3L, 8H, ff=1024, drop=0.3"],
        ["Beam Search", "width=10, α=1.0", "max_len = 150"],
        ["Phần cứng", "2 × Tesla T4", "Kaggle GPU environment"],
    ], [2.15, 1.75, 2.35], font_size=10.2,
       aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT], mono_cols={1})

    add_text(s, 7.20, 1.54, 5.48, 0.26, "Bài toán, tiền xử lý & kế thừa",
             size=10.5, bold=True, color=C_NAVY)
    add_rich_paras(s, 7.20, 1.86, 5.48, 3.70, [
        ("Offline HMER vs Online: ", "Online có chuỗi tọa độ bút (x,y,t); đề án làm Offline — chỉ có ảnh xám phẳng như MfrDB0643 nên khó hơn nhiều."),
        ("ScaleToLimitRange (transforms.py): ", "Co giãn giữ nguyên tỷ lệ H/W để không làm méo ký hiệu '=' hay số mũ '2'; giới hạn diện tích max_size = 320.000 px."),
        ("Dynamic Batching & Padding Mask: ", "Gom các ảnh có kích thước gần nhau vào cùng batch (train_batch_size=8) và gán mask=1 cho vùng đệm trắng."),
        ("Kế thừa từ TAMER: ", "DenseNet Encoder, Transformer Decoder 3L, ARM (dc=32), StructSim, Adadelta, Beam 10."),
        ("Thay đổi của đề án: ", C_BRICK, "Chèn GAT 8 hướng + self-loop, khảo sát thứ tự 2D PE (M2/M3), thêm Relative Position Bias 9 hướng (M4/M5), đóng gói Web App chạy CPU."),
    ], size=11.0, space_after=8.5, line_spacing=1.24)

    add_line(s, 0.65, 5.76, 12.03, 0.012, C_RULE)
    add_text(s, 0.65, 5.90, 12.03, 0.80,
             "Lưu ý về quy trình chọn checkpoint (minh bạch): Tham số data.test_folder trong config gốc trỏ vào CROHME 2014 để theo dõi val_ExpRate "
             "và lưu best_model.ckpt. Do đó kết quả CROHME 2014 có thể lạc quan nhẹ; khi đánh giá tổng quát nên đối chiếu song song CROHME 2016 và 2019 (Slide 14).",
             size=10.8, italic=True, color=C_MUTED, line_spacing=1.30)

    add_notes(s, (
        "Mọi cấu hình M1 đến M5 đều dùng chung toàn bộ siêu tham số trong Bảng 4 để đảm bảo so sánh công bằng. "
        "Tiền xử lý dùng ScaleToLimitRange trong transforms.py giúp giữ nguyên tỷ lệ ảnh, tránh biến dạng cấu trúc toán học. "
        "Em cũng nói thẳng điểm cần lưu ý ở dưới: file cấu hình gốc dùng tập 2014 để theo dõi val_ExpRate lưu checkpoint tốt nhất, "
        "nên tập 2016 và 2019 là hai thước đo khách quan hơn để đánh giá mô hình."
    ))

    # ================================================================
    # SLIDE 13 — GĐ 9A: THƯỚC ĐO EXPRATE, MED & LEVENSHTEIN
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 13, "Giai đoạn 9A · Thước đo đánh giá",
               "Tính ExpRate, ExpRate≤1/≤2 và MED bằng khoảng cách Levenshtein",
               "Ví dụ 4 kịch bản dự đoán trên đúng 7 token chuẩn của MfrDB0643:  [ y, =, x, ^, {, 2, } ]")

    add_text(s, 0.65, 1.54, 12.03, 0.26, "Bảng 5. Minh họa khoảng cách chỉnh sửa (Edit Distance) trên y = x ^ { 2 }",
             size=10.5, bold=True, color=C_NAVY)
    add_booktabs(s, 0.65, 1.84, 12.03, 2.22, [
        ["Kịch bản dự đoán", "Chuỗi token sinh ra", "Số phép sửa (ED)", "ExpRate", "≤ 1", "≤ 2"],
        ["1. Khớp hoàn toàn", "y = x ^ { 2 }", "0", "1 (Đúng)", "1", "1"],
        ["2. Nhầm số mũ 2 → 3", "y = x ^ { 3 }", "1  (thay '2' bằng '3')", "0 (Sai)", "1", "1"],
        ["3. Nhầm thứ tự y ↔ x", "x = y ^ { 2 }", "2  (thay 'y', 'x')", "0 (Sai)", "0", "1"],
        ["4. Mất cấu trúc số mũ", "y = x 2", "3  (thiếu '^', '{', '}')", "0 (Sai)", "0", "0"],
    ], [2.75, 2.55, 2.95, 1.38, 1.20, 1.20], font_size=10.8,
       aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
       highlight_row=4, highlight_color=C_BRICK, mono_cols={1, 3, 4, 5})

    add_line(s, 0.65, 4.30, 12.03, 0.012, C_RULE)

    add_rich_paras(s, 0.65, 4.48, 5.75, 2.22, [
        ("ExpRate (càng cao càng tốt): ", "Tỷ lệ biểu thức khớp tuyệt đối 100% chuỗi token (ED = 0). Sai 1 dấu ngoặc '{}' cũng bị chấm 0."),
        ("MED (càng thấp càng tốt): ", "Mean Edit Distance — trung bình số thao tác thêm/xóa/thay trên mỗi biểu thức."),
        ("Macro vs Micro Average: ", "Macro lấy trung bình cộng 3 năm (2014/16/19); Micro gộp toàn bộ 3.332 ảnh kiểm thử."),
    ], size=11.3, space_after=8.5, line_spacing=1.24)

    add_box(s, 6.80, 4.48, 5.88, 2.15, fill_c=C_CODE_BG, border_c=C_BRICK, border_pt=1.0)
    add_text(s, 7.04, 4.62, 5.40, 0.34, "Vì sao M4 có MED tốt nhất (2.06) nhưng ExpRate kém M1?",
             size=12.0, bold=True, color=C_BRICK)
    add_text(s, 7.04, 5.02, 5.40, 1.46,
             "M1 đạt ExpRate = 50.10% (MED = 2.10), trong khi M4 đạt ExpRate = 48.98% (MED = 2.06 — thấp nhất ở cả 2014 lẫn 2016: 1.98 và 2.13).\n\n"
             "Lý do: trên các biểu thức dài và phức tạp, M4 ít mắc lỗi cấu trúc nặng nên kéo tổng ED trung bình giảm xuống; "
             "nhưng nếu vẫn sai đúng 1 token nhỏ (giống Kịch bản 2) thì vẫn mất trọn 1 điểm ở thước đo nghiêm ngặt ED = 0.",
             size=10.8, color=C_INK, line_spacing=1.26)

    add_notes(s, (
        "Bảng 5 chỉ ra vì sao ExpRate rất khắc nghiệt: chỉ cần nhầm số 2 thành số 3 là bị 0 điểm ExpRate dù chỉ sai 1 phép chỉnh sửa. "
        "Tương tự, mất quan hệ 2D như Kịch bản 4 (x^2 biến thành x2) bị phạt tới ED=3. "
        "Điều này lý giải trực diện câu hỏi hay gặp: M4 có MED trung bình thấp nhất (2.06 so với M1 2.10) do hạn chế lỗi nặng trên công thức dài, "
        "dù ExpRate tuyệt đối (48.98%) vẫn còn kém M1 (50.10%)."
    ))

    # ================================================================
    # SLIDE 14 — GĐ 9B: KẾT QUẢ THẬT M1–M5 & KIỂM ĐỊNH THỐNG KÊ
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 14, "Giai đoạn 9B · Kết quả thực nghiệm M1–M5",
               "Kết quả thật trên CROHME 2014 / 2016 / 2019 và độ tin cậy thống kê",
               "Số liệu đọc trực tiếp từ 03_Checkpoints_Va_KetQua_M1_M5/ (best_model.ckpt, 2014–2019.txt, pred_*.json)")

    add_pic(s, "fig07_m1_m5_results.png", 0.65, 1.48, 12.03, 2.76)

    # Full detailed booktabs table with real per-year numbers & param counts!
    t_rows = [["Mô hình", "Tham số (GAT)", "Epoch*", "2014 (%)", "2016 (%)", "2019 (%)", "TB (%)", "MED TB"]]
    for m in META["m1_m5"]:
        e14 = m["years"]["2014"]["ExpRate"] * 100
        e16 = m["years"]["2016"]["ExpRate"] * 100
        e19 = m["years"]["2019"]["ExpRate"] * 100
        m_avg = (m["years"]["2014"]["med"] + m["years"]["2016"]["med"] + m["years"]["2019"]["med"]) / 3.0
        t_rows.append([
            f"{m['code']} ({m['desc']})",
            f"{m['total_params']/1e6:.2f}M ({m['gat_params']/1e3:.1f}K)",
            str(m["best_epoch"]),
            f"{e14:.2f}",
            f"{e16:.2f}",
            f"{e19:.2f}",
            f"{(e14+e16+e19)/3:.2f}",
            f"{m_avg:.2f}",
        ])
    add_booktabs(s, 0.65, 4.38, 12.03, 1.72, t_rows,
                 [3.15, 1.85, 0.90, 1.20, 1.20, 1.20, 1.26, 1.27], font_size=10.1,
                 aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
                 highlight_row=4, highlight_color=C_BRICK, mono_cols={1, 2, 3, 4, 5, 6, 7})

    add_text(s, 0.65, 6.20, 12.03, 0.72,
             "Lưu ý thống kê (Bootstrap 95% CI & McNemar test): Chênh lệch ExpRate giữa M1 (50.10%), M3 (49.17%) và M4 (48.98%) chỉ khoảng 0.9–1.1 điểm phần trăm trên 1 seed=7. "
             "Đáng chú ý: trên CROHME 2016, M3 đạt 50.74% (cao hơn M1 50.65%) và trên 2019 ExpRate≤2 đạt 77.98% (cao hơn M1 77.23%). "
             "Vì vậy cần chạy multi-seed và kiểm định McNemar trước khi kết luận chênh lệch có ý nghĩa thống kê.",
             size=10.5, italic=True, color=C_MUTED, line_spacing=1.24)

    add_notes(s, (
        "Bảng kết quả đầy đủ từng năm trích thẳng từ thư mục checkpoint thật cho thấy một bức tranh rất thú vị và khách quan: "
        "M1 dẫn đầu trung bình ExpRate ở 50.10% với 8.37M tham số. "
        "M2 (PE trước GAT) tụt xuống 47.84%. M3 (đưa PE ra sau GAT) hồi phục lên 49.17%, thậm chí nhỉnh hơn M1 trên CROHME 2016 (50.74% vs 50.65%). "
        "M4 chỉ thêm 65.7K tham số GAT (tổng 8.44M) đạt MED thấp nhất 2.06. "
        "Riêng M5 tụt sâu xuống 43.35%, nặng nhất trên tập khó CROHME 2019 (37.70%)."
    ))

    # ================================================================
    # SLIDE 15 — GĐ 10A: PHẢN BIỆN TRUNG THỰC
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 15, "Giai đoạn 10A · Thảo luận & Phản biện",
               "Giải trình thẳng thắn 4 vấn đề cốt lõi của kết quả thực nghiệm",
               "Nhìn nhận đúng hạn chế phương pháp luận để xác định giá trị thực sự của đề án")

    qas = [
        ("1. Tại sao bổ sung GAT nhưng ExpRate trung bình chưa vượt Baseline M1 (50.10%)?",
         "Nền tảng M1 (TAMER) đã tích hợp sẵn ARM và Structural Loss nên rất mạnh trên CROHME. "
         "M3 (49.17%) và M4 (48.98%) tiệm cận sát M1, riêng M4 giảm được MED xuống 2.06 (tốt nhất) còn M3 vượt nhẹ M1 trên tập 2016 (50.74%). "
         "Đóng góp rõ ràng nhất là phát hiện thực nghiệm về thứ tự đặt 2D Positional Encoding (M2 → M3 tăng +1.33%)."),
        ("2. Tại sao M5 nhiều tầng và nhiều head hơn (2L, 8H + rel_bias) lại tụt còn 43.35%?",
         "Hai nguyên nhân chính: (a) tăng số tham số attention và bias trên tập huấn luyện vừa phải (8.832 ảnh) làm khó hội tụ/dễ overfitting "
         "(checkpoint tốt nhất rơi sớm ở epoch 76 so với epoch 96 của M1/M4); (b) xếp 2 tầng GAT liên tiếp dễ gây Over-smoothing, "
         "làm mờ nét đặc trưng cục bộ giữa các nút lân cận — nặng nhất trên tập khó 2019 (tụt còn 37.70%)."),
        ("3. Một random seed (7) và chọn checkpoint bằng tập 2014 có đủ khách quan không?",
         "Chưa đủ. Một seed không đo được phương sai huấn luyện, và chọn checkpoint trên 2014 có thể làm số 2014 lạc quan nhẹ "
         "(nên dùng 2016 và 2019 để so sánh khách quan hơn). Trong gói Bảo vệ lần 2 đã chuẩn bị sẵn các cấu hình seed 42 và 123 để chạy bổ sung."),
        ("4. Đã chứng minh riêng lẻ được tác dụng của Relative Position Bias chưa?",
         "Chưa. So sánh từ M3 (2L8H, không bias) sang M4 (1L4H, có bias) đang đổi đồng thời 2 biến. "
         "Do đó cần chạy thực nghiệm đối chứng M3b (1L4H, không bias, seed 7) để cô lập đúng 1 biến duy nhất khi đối chiếu với M4."),
    ]
    qy = 1.60
    for q, a in qas:
        add_text(s, 0.65, qy, 12.03, 0.30, q, size=12.2, bold=True, color=C_NAVY)
        add_text(s, 0.85, qy + 0.31, 11.83, 0.78, a, size=11.0, color=C_BODY, line_spacing=1.24)
        if qy < 5.0:
            add_line(s, 0.65, qy + 1.15, 12.03, 0.01, C_RULE)
        qy += 1.28

    add_notes(s, (
        "Slide 15 trả lời thẳng 4 câu hỏi phản biện khó nhất mà không né tránh: "
        "thứ nhất, thừa nhận M1 vẫn cao nhất về ExpRate trung bình, nhưng chỉ ra điểm mạnh riêng của M3 (2016) và M4 (MED 2.06); "
        "thứ hai, giải thích M5 tụt mạnh do over-smoothing và dừng sớm ở epoch 76 trên tập 2019; "
        "thứ ba, thừa nhận hạn chế 1 seed và chọn checkpoint bằng tập 2014; "
        "thứ tư, nêu rõ lý do khoa học cần chạy thực nghiệm đối chứng M3b."
    ))

    # ================================================================
    # SLIDE 16 — GĐ 10B: KẾT LUẬN, DEMO & HƯỚNG PHÁT TRIỂN
    # ================================================================
    s = prs.slides.add_slide(blank)
    add_chrome(s, 16, "Giai đoạn 10B · Kết luận & Hướng phát triển",
               "Tổng kết đóng góp, triển khai Demo trên CPU và kế hoạch tiếp theo",
               "Từ nghiên cứu kiến trúc CNN–GAT–Transformer đến ứng dụng nhận dạng thực tế")

    add_text(s, 0.65, 1.60, 5.75, 0.30, "Kết luận chính của đề án", size=13.0, bold=True, color=C_NAVY)
    add_line(s, 0.65, 1.92, 0.9, 0.025, C_NAVY)
    add_rich_paras(s, 0.65, 2.06, 5.75, 2.55, [
        ("Tích hợp CNN–GAT–Transformer: ", "Cài đặt thành công GAT 8 hướng + self-loop + Relative Position Bias 9 hướng trên nền tảng TAMER (chỉ +65.7K tham số ở M4)."),
        ("Bằng chứng cơ chế: ", "Chứng minh trên MfrDB0643 cách GAT Head 2 dồn 54.2% trọng số từ 'x' sang số mũ '2', và Cross-Attention dịch chuyển chính xác theo chuỗi ký hiệu."),
        ("Phát hiện thiết kế: ", "Thứ tự đặt 2D PE sau GAT (M3) cải thiện +1.33% ExpRate so với đặt trước (M2); kiến trúc gọn 1L4H (M4) vượt trội 2L8H (M5) và đạt MED thấp nhất 2.06."),
    ], size=11.3, space_after=9, line_spacing=1.24)

    add_text(s, 6.85, 1.60, 5.83, 0.30, "Hướng phát triển & thực nghiệm bổ sung", size=13.0, bold=True, color=C_NAVY)
    add_line(s, 6.85, 1.92, 0.9, 0.025, C_BRICK)
    add_rich_paras(s, 6.85, 2.06, 5.83, 2.55, [
        ("Thực nghiệm đối chứng M3b: ", "Chạy 1L4H không rel_bias để tách bạch đóng góp riêng của bias vị trí tương đối."),
        ("Đa seed & tách validation: ", "Huấn luyện lại M1, M3, M4 trên các seed 7, 42, 123; tách riêng tập validation thay vì dùng CROHME 2014."),
        ("Mở rộng dữ liệu & đồ thị thưa: ", "Thử nghiệm thêm HME100K để giảm overfitting, và nghiên cứu đồ thị xây theo nét mực (stroke-based) hoặc GATv2."),
    ], size=11.3, space_after=9, line_spacing=1.24)

    # Related works concise timeline + Demo pipeline
    add_line(s, 0.65, 4.74, 12.03, 0.012, C_RULE)
    add_text(s, 0.65, 4.88, 12.03, 0.28, "Dòng nghiên cứu liên quan & luồng Demo ứng dụng (chạy CPU)",
             size=11.0, bold=True, color=C_NAVY)
    add_text(s, 0.65, 5.20, 12.03, 0.34,
             "Nghiên cứu:   WAP (2017, CNN+GRU)   →   BTTR (2021, 2 chiều)   →   CoMER (2022, ARM)   →   TAMER (2024, L_struct)   →   Đề án này (+ GAT 8 hướng & Rel.Bias)",
             size=10.6, color=C_BODY)
    add_text(s, 0.65, 5.62, 12.03, 0.34,
             "Demo App:      Ảnh chụp / nét vẽ   →   OpenCV tách nền & crop   →   PyTorch CPU (checkpoint M4)   →   Chuỗi LaTeX & hiển thị công thức",
             size=10.6, color=C_INK, bold=True)

    add_line(s, 0.65, 6.16, 12.03, 0.02, C_NAVY)
    add_text(s, 0.65, 6.32, 12.03, 0.50,
             "Trân trọng cảm ơn quý Thầy Cô trong Hội đồng. Em sẵn sàng trả lời câu hỏi và chạy kiểm chứng trực tiếp trên mã nguồn.",
             size=13.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_notes(s, (
        "Tóm lại, chỉ qua một mẫu ảnh MfrDB0643 từ tập train, em đã trình bày trọn vẹn toàn bộ luồng dữ liệu, "
        "công thức thật trong mã nguồn tamer/ và số liệu thật trích từ checkpoint M4. "
        "Em xin cảm ơn quý Thầy Cô trong Hội đồng và sẵn sàng nhận câu hỏi cũng như chạy demo kiểm chứng trực tiếp trên máy ạ."
    ))

    prs.save(OUT_PPTX)
    print(f"Saved {len(prs.slides)} slides -> {OUT_PPTX}")


if __name__ == "__main__":
    build()
