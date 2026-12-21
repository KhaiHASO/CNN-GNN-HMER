"""Builders for the 28-slide (+1 Q&A) rich presentation PDF and print-ready A4 handbooks via headless Chrome.

Presentation PDF pulls all explanatory cards from slide_content.py so PDF and PPTX stay 100% identical.
"""

from __future__ import annotations

import html
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

from slide_content import SLIDES_CARDS

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
ASSETS_DIR = Path(__file__).resolve().parents[1] / "Slide_Trinh_Chieu" / "assets"

ACCENT_HEX = {
    "navy": "#0B1F3A",
    "blue": "#1D6FA5",
    "teal": "#0D9488",
    "amber": "#D97706",
    "green": "#15803D",
    "red": "#B91C1C",
}
SOFT_HEX = {
    None: "#FFFFFF",
    "soft_blue": "#EFF6FF",
    "soft_green": "#F0FDF4",
    "soft_amber": "#FFFBEB",
    "soft_red": "#FEF2F2",
}


def _asset_uri(name: str) -> str:
    return (ASSETS_DIR / name).as_uri()


def _esc(s: str) -> str:
    return html.escape(s)


def _render_bullets_html(items: Sequence[Tuple[str, str]], font_px: float = 12.6, gap_px: float = 5.0) -> str:
    lis = []
    for lead, body in items:
        if lead:
            lis.append(
                f'<li style="font-size:{font_px}px;margin-bottom:{gap_px}px;">'
                f'<strong style="color:#0B1F3A;">{_esc(lead)}</strong> {_esc(body)}</li>'
            )
        else:
            lis.append(f'<li style="font-size:{font_px}px;margin-bottom:{gap_px}px;">{_esc(body)}</li>')
    return f'<ul class="dlist">{"".join(lis)}</ul>'


def _render_card(title: str, acc_key: str, bg_key: str | None, items: Sequence[Tuple[str, str]],
                 title_px: float = 14.0, body_px: float = 12.6, gap_px: float = 5.0, height_in: str = "100%") -> str:
    acc = ACCENT_HEX[acc_key]
    bg = SOFT_HEX[bg_key]
    return (
        f'<div class="dcard" style="border-color:{acc};background:{bg};height:{height_in};">'
        f'<div class="dbar" style="background:{acc};"></div>'
        f'<div class="dtitle" style="color:{acc};font-size:{title_px}px;">{_esc(title)}</div>'
        f'{_render_bullets_html(items, font_px=body_px, gap_px=gap_px)}'
        f'</div>'
    )


def _render_card_row(cards: Sequence[tuple], cols: int, height_in: float = 2.48,
                     title_px: float = 13.8, body_px: float = 12.4, gap_px: float = 4.5, mt_px: int = 12) -> str:
    inner = "".join(
        _render_card(t, a, b, its, title_px=title_px, body_px=body_px, gap_px=gap_px)
        for t, a, b, its in cards
    )
    return f'<div class="drow" style="grid-template-columns:repeat({cols},1fr);height:{height_in}in;margin-top:{mt_px}px;">{inner}</div>'


def _render_card_col(cards: Sequence[tuple], height_in: float = 5.80,
                     title_px: float = 14.2, body_px: float = 12.8, gap_px: float = 4.5, col_gap: int = 12) -> str:
    inner = "".join(
        _render_card(t, a, b, its, title_px=title_px, body_px=body_px, gap_px=gap_px, height_in="auto")
        for t, a, b, its in cards
    )
    return f'<div class="dcol" style="height:{height_in}in;gap:{col_gap}px;">{inner}</div>'


def render_html_to_pdf(html_content: str, pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        html_file = Path(tmpdir) / "doc.html"
        html_file.write_text(html_content, encoding="utf-8")
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_file.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(
                f"Chrome failed rendering {pdf_path.name} (code={res.returncode}): {res.stderr}"
            )


def _header(tag: str, title: str, subtitle: str) -> str:
    return f"""
    <div class="sh">
      <div class="tag-row">
        <span class="stag">{_esc(tag)}</span>
        <h2>{_esc(title)}</h2>
      </div>
      <div class="sub">{_esc(subtitle)}</div>
    </div>
    """


def _footer(label: str) -> str:
    return f"""
    <div class="sf">
      <span>Phan Hoàng Khải (2531308) &nbsp;|&nbsp; Đề án Thạc sĩ KHMT — HCMUTE 2026 &nbsp;|&nbsp; CNN–GNN cho HMER</span>
      <strong>{_esc(label)}</strong>
    </div>
    """


def _divider(part_no: str, title_html: str, subtitle_html: str, bullets_html: str, num: int) -> str:
    return f"""
    <div class="slide divider">
      <div class="accent-bar"></div>
      <div class="div-left">
        <div class="div-kicker">PHẦN {part_no} &nbsp;|&nbsp; BẢO VỆ ĐỀ ÁN THẠC SĨ</div>
        <h1>{title_html}</h1>
        <p>{subtitle_html}</p>
      </div>
      <div class="div-right">
        <div class="big-no">{part_no}</div>
        <div class="div-bullets">{bullets_html}</div>
      </div>
      <div class="div-pg">{num} / 28</div>
    </div>
    """


def build_presentation_pdf(pdf_path: Path) -> None:
    u = _asset_uri
    agenda_html = ""
    for no, tit, meta, col_key, bullets in SLIDES_CARDS["s2_agenda"]:
        col = ACCENT_HEX[col_key]
        tit_html = _esc(tit).replace("\n", "<br/>")
        agenda_html += f"""
        <div class="acard" style="border-color:{col};">
          <div class="ahead" style="background:{col};">{no}</div>
          <div class="atitle">{tit_html}</div>
          <div class="ameta" style="color:{col};">{_esc(meta)}</div>
          {_render_bullets_html(bullets, font_px=14.4, gap_px=8.0)}
        </div>"""

    s8_html = ""
    for idx, (ft, acc_key, bg_key, io_spec, fdesc) in enumerate(SLIDES_CARDS["s8_steps"]):
        acc = ACCENT_HEX[acc_key]
        bg = SOFT_HEX[bg_key]
        io_html = _esc(io_spec).replace("\n", "<br/>")
        desc_html = _esc(fdesc).replace("\n", "<br/>")
        io_color = "#15803D" if idx == 3 else "#0B1F3A"
        io_bg = "#FFFFFF" if idx == 3 else "#F1F5F9"
        bw = "2px" if idx == 3 else "1.5px"
        s8_html += f"""
        <div class="dcard" style="border-color:{acc};background:{bg};border-width:{bw};height:2.74in;">
          <div class="dbar" style="background:{acc};"></div>
          <div class="dtitle" style="color:{acc};font-size:14.4px;text-align:center;">{_esc(ft)}</div>
          <div class="iobox" style="background:{io_bg};color:{io_color};">{io_html}</div>
          <div class="s8desc">{desc_html}</div>
        </div>"""
        if idx < 4:
            s8_html += '<div class="s8arr">→</div>'

    s29_qa_html = ""
    for qq, qa in SLIDES_CARDS["s29_qas"]:
        qa_html = _esc(qa).replace("\n", "<br/>")
        s29_qa_html += f"""
        <div class="dcard" style="border-color:#1D6FA5;background:#FFFFFF;height:2.28in;">
          <div class="dbar" style="background:#1D6FA5;"></div>
          <div class="dtitle" style="color:#0B1F3A;font-size:14.8px;">{_esc(qq)}</div>
          <div style="font-size:14.0px;line-height:1.38;color:#1E293B;margin-top:4px;">{qa_html}</div>
        </div>"""

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8"/>
<style>
  @page {{ size: 13.333in 7.5in; margin: 0; }}
  * {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  body {{ margin: 0; font-family: Arial, Helvetica, sans-serif; color: #1E293B; background: #F8FAFC; }}
  .slide {{
    width: 13.333in; height: 7.5in;
    position: relative; overflow: hidden;
    page-break-after: always; break-after: page;
    background: #F8FAFC; padding: 0 0.50in;
  }}
  .slide:last-child {{ page-break-after: auto; }}
  .topbar {{ position: absolute; top: 0; left: 0; right: 0; height: 0.08in; background: #0B1F3A; }}
  .accent-bar {{ position: absolute; left: 0; top: 0; bottom: 0; width: 0.24in; background: #D97706; }}
  .sh {{ padding-top: 0.14in; padding-bottom: 0.07in; border-bottom: 1.5px solid #CBD5E1; }}
  .tag-row {{ display: flex; align-items: center; gap: 12px; }}
  .stag {{
    background: #EFF6FF; color: #1D6FA5; border: 1px solid #1D6FA5;
    padding: 4px 12px; border-radius: 999px; font-size: 12.2px; font-weight: 800; white-space: nowrap;
  }}
  .sh h2 {{ margin: 0; font-size: 25.5px; color: #0B1F3A; line-height: 1.16; }}
  .sh .sub {{ margin-top: 4px; font-size: 15.2px; color: #64748B; }}
  .sf {{
    position: absolute; left: 0.50in; right: 0.50in; bottom: 0.13in;
    border-top: 1px solid #CBD5E1; padding-top: 5px;
    display: flex; justify-content: space-between; font-size: 12.0px; color: #64748B;
  }}
  .sf strong {{ color: #0B1F3A; }}
  .pic-frame {{
    background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden; padding: 4px; margin-top: 10px;
  }}
  .pic-frame img {{ max-width: 100%; max-height: 100%; object-fit: contain; display: block; }}
  .drow {{ display: grid; gap: 16px; }}
  .dcol {{ display: flex; flex-direction: column; }}
  .dcol .dcard {{ flex: 1; }}
  .dcard {{
    position: relative; border: 1.5px solid #CBD5E1; border-radius: 10px;
    overflow: hidden; padding: 12px 14px 10px; background: #FFFFFF;
  }}
  .dbar {{ position: absolute; top: 0; left: 0; right: 0; height: 5px; }}
  .dtitle {{ font-weight: 800; margin-bottom: 6px; line-height: 1.2; }}
  .dlist {{ margin: 0; padding-left: 16px; }}
  .dlist li {{ line-height: 1.32; color: #1E293B; }}
  .agenda5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 18px; margin-top: 22px; height: 5.58in; }}
  .acard {{ border: 1.6px solid #CBD5E1; border-radius: 12px; background: #FFFFFF; overflow: hidden; display: flex; flex-direction: column; }}
  .ahead {{ color: #FFFFFF; font-size: 36px; font-weight: 800; text-align: center; padding: 18px 0; }}
  .atitle {{ font-size: 18.5px; font-weight: 800; color: #0B1F3A; text-align: center; padding: 14px 8px 8px; line-height: 1.22; }}
  .ameta {{ margin: 0 10px 12px; padding: 6px 6px; background: #F1F5F9; border: 1px solid #CBD5E1; border-radius: 8px; font-size: 13.0px; font-weight: 700; text-align: center; }}
  .acard .dlist {{ padding: 0 12px 0 26px; }}
  .s8grid {{ display: grid; grid-template-columns: 1fr 22px 1fr 22px 1fr 22px 1fr 22px 1fr; align-items: center; margin-top: 14px; }}
  .s8arr {{ text-align: center; color: #D97706; font-size: 20px; font-weight: 800; }}
  .iobox {{ border: 1px solid #CBD5E1; border-radius: 7px; padding: 6px 6px; text-align: center; font-weight: 800; font-size: 13.0px; line-height: 1.25; margin-bottom: 8px; }}
  .s8desc {{ font-size: 13.4px; line-height: 1.38; color: #1E293B; }}
  .kpi4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; margin-top: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.0px; margin-top: 12px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 7px 9px; text-align: center; }}
  th {{ background: #0B1F3A; color: #FFFFFF; }}
  td:first-child, th:first-child {{ text-align: left; font-weight: 700; }}
  tr.hl td {{ background: #EFF6FF; font-weight: 700; }}
  .navy-bar {{ background: #0B1F3A; color: #FDE68A; border-radius: 10px; padding: 14px 20px; text-align: center; font-weight: 700; font-size: 15px; line-height: 1.42; margin-top: 14px; }}
  .hero {{ background: #0B1F3A; color: #FFFFFF; padding: 0; }}
  .hero .bg {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }}
  .hero .content {{ position: relative; z-index: 2; padding: 0.50in 0.72in; width: 9.0in; }}
  .logo-wrap {{ display: flex; align-items: center; gap: 16px; }}
  .logo-circle {{ width: 0.92in; height: 0.92in; border-radius: 50%; background: #FFFFFF; border: 2px solid #38BDF8; display: flex; align-items: center; justify-content: center; padding: 6px; }}
  .logo-circle img {{ width: 100%; height: 100%; object-fit: contain; }}
  .meta-box {{ margin-top: 34px; background: rgba(21,50,91,0.92); border: 1.8px solid #38BDF8; border-radius: 12px; padding: 20px 26px; display: grid; grid-template-columns: 1fr 1fr; gap: 18px; font-size: 16px; line-height: 1.75; }}
  .divider {{ background: #0B1F3A; color: #FFFFFF; padding: 0; display: flex; align-items: center; justify-content: space-between; }}
  .div-left {{ padding-left: 0.88in; width: 7.8in; }}
  .div-kicker {{ font-size: 15px; font-weight: 800; color: #FDE68A; letter-spacing: 0.5px; }}
  .div-left h1 {{ margin: 16px 0; font-size: 42px; line-height: 1.18; }}
  .div-left p {{ font-size: 19.5px; color: #CBD5E1; line-height: 1.5; }}
  .div-right {{ width: 4.10in; height: 5.00in; margin-right: 0.58in; background: #15325B; border: 1.8px solid #38BDF8; border-radius: 16px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; padding: 24px; }}
  .big-no {{ font-size: 106px; font-weight: 800; color: #60AFE8; line-height: 1; }}
  .div-bullets {{ margin-top: 18px; font-size: 17.0px; color: #F1F5F9; line-height: 1.80; }}
  .div-pg {{ position: absolute; right: 0.50in; bottom: 0.22in; font-size: 11px; color: #94A3B8; font-weight: 700; }}
</style>
</head>
<body>

<!-- SLIDE 1 -->
<div class="slide hero">
  <img class="bg" src="{u('img_01_cover_bg.jpg')}" />
  <img class="bg" src="{u('cover_scrim_left.png')}" />
  <div class="accent-bar"></div>
  <div class="content">
    <div class="logo-wrap">
      <div class="logo-circle"><img src="{u('logo_hcmute.png')}" /></div>
      <div>
        <div style="font-size:15.5px;font-weight:800;color:#BAE6FD;">TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH (HCMUTE)</div>
        <div style="font-size:13px;font-weight:700;color:#FDE68A;margin-top:4px;">VIỆN SAU ĐẠI HỌC &nbsp;•&nbsp; NGÀNH KHOA HỌC MÁY TÍNH (8480101)</div>
      </div>
    </div>
    <h1 style="margin:44px 0 14px;font-size:35px;line-height:1.22;">NGHIÊN CỨU MÔ HÌNH LAI<br/>CNN–GNN TRONG NHẬN DẠNG<br/>BIỂU THỨC TOÁN HỌC VIẾT TAY</h1>
    <div style="font-size:16px;color:#CBD5E1;">Research on a Hybrid CNN-GNN Model for Handwritten Mathematical Expression Recognition</div>
    <div class="meta-box">
      <div><strong>Học viên:</strong> Phan Hoàng Khải<br/><strong>Mã HV:</strong> 2531308 (KMT25A)<br/><strong>QĐ giao đề tài:</strong> 1174/QĐ-ĐHCNKT</div>
      <div><strong>GVHD:</strong> TS. Bùi Mạnh Quân<br/><strong>Đợt bảo vệ:</strong> Đợt 4 / 2026<br/><strong>Ngày:</strong> 08:00 Thứ Ba, 22/12/2026</div>
    </div>
  </div>
</div>

<!-- SLIDE 2 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("LỘ TRÌNH TRÌNH BÀY", "5 Phần trọng tâm trong 12 phút báo cáo", "Mạch trình bày từ gốc vấn đề → Thiết kế kiến trúc → Thực nghiệm công bằng → Kết quả & Demo → Kết luận")}
  <div class="agenda5">{agenda_html}</div>
  {_footer("2 / 28")}
</div>

<!-- SLIDE 3 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 01 • DẪN NHẬP", "Tổng quan đề tài: Từ bài toán thực tế đến giải pháp đề xuất", "Kế thừa nền tảng TAMER (2025), kiểm chứng cầu nối đồ thị lưới GAT và phát triển ứng dụng chạy thật")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('chart_00_story_intro.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s3_cards"], 4, height_in=2.72, title_px=16.4, body_px=14.8, gap_px=7.0, mt_px=14)}
  {_footer("3 / 28")}
</div>

<!-- SLIDE 4 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 01 • BỐI CẢNH", "HMER phải hiểu cấu trúc 2D, không chỉ đọc từng ký tự", "Sai một dấu ngoặc, mũ hay chỉ số dưới là toàn bộ biểu thức LaTeX bị tính 0 điểm (Exact Match)")}
  <div style="display:grid;grid-template-columns:1.08fr 1fr;gap:18px;margin-top:12px;">
    <div class="pic-frame" style="height:5.78in;margin-top:0;"><img src="{u('ann_02_hmer_2d_to_1d.png')}" /></div>
    {_render_card_col(SLIDES_CARDS["s4_cards"], height_in=5.78, title_px=17.2, body_px=15.6, gap_px=8.0, col_gap=14)}
  </div>
  {_footer("4 / 28")}
</div>

<!-- SLIDE 5 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 01 • KHOẢNG TRỐNG", "Vì sao chọn Đồ thị lưới thay cho Đồ thị ký tự?", "Tận dụng thẳng bản đồ đặc trưng CNN thành đồ thị 8 hướng, loại bỏ hoàn toàn bước cắt từng chữ cái")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('ann_03_grid_vs_symbol.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s5_cards"], 3, height_in=2.72, title_px=16.8, body_px=15.3, gap_px=8.0, mt_px=14)}
  {_footer("5 / 28")}
</div>

<!-- SLIDE 6 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 01 • MỤC TIÊU", "Bốn câu hỏi nghiên cứu & Phạm vi đề án", "Mỗi câu hỏi gắn trực tiếp với một cặp đối chứng M1–M5 và ghi rõ thiết kế đơn biến hay tổ hợp")}
  <div style="display:grid;grid-template-columns:1.92fr 1fr;gap:20px;margin-top:14px;">
    <table style="margin-top:0;height:4.50in;font-size:14.8px;">
      <thead><tr><th>Câu hỏi nghiên cứu &amp; Mục tiêu kiểm chứng</th><th>Cặp so sánh</th><th>Thước đo</th><th>Thiết kế thử nghiệm</th></tr></thead>
      <tbody>
        <tr><td>1. Thêm GAT lên lưới 8 hướng có vượt mô hình gốc TAMER?</td><td>M1 vs M3</td><td>ExpRate, MED</td><td>M1 làm mốc đối chứng</td></tr>
        <tr class="hl"><td>2. Tọa độ 2D nên đặt TRƯỚC hay SAU bước truyền tin GAT?</td><td>M2 vs M3</td><td>ExpRate</td><td>Đổi DUY NHẤT 1 yếu tố</td></tr>
        <tr><td>3. Thêm trọng số định hướng 9 chiều có giảm lỗi sửa tay?</td><td>M3 vs M4</td><td>MED, ≤2 lỗi</td><td>Đổi tổ hợp cấu hình</td></tr>
        <tr><td>4. Tăng lên 2 lớp GAT định hướng sâu hơn có tốt hơn?</td><td>M4 vs M5</td><td>ExpRate, MED</td><td>Kiểm chứng giới hạn</td></tr>
      </tbody>
    </table>
    <div style="display:flex;flex-direction:column;gap:16px;height:4.50in;">
      {_render_card("✓  Trong phạm vi đề án", "blue", "soft_blue", [("Dữ liệu:", "Ảnh công thức viết tay tĩnh (1 kênh xám)."), ("Mô hình:", "DenseNet + Đồ thị lưới GAT + Transformer."), ("Sản phẩm:", "Đánh giá định lượng, phân tích lỗi & app Demo.")], title_px=16.5, body_px=14.6, gap_px=6.5)}
      {_render_card("✕  Ngoài phạm vi đề án", "red", "soft_red", [("Không online:", "Không xử lý chuỗi nét vẽ thời gian thực."), ("Không detect chữ:", "Không khoanh khung / gán nhãn từng ký tự."), ("Không giải toán:", "Chỉ xuất mã LaTeX, không tính kết quả.")], title_px=16.5, body_px=14.6, gap_px=6.5)}
    </div>
  </div>
  <div class="navy-bar">Nguyên tắc khoa học xuyên suốt: Mọi cấu hình M1–M5 đều chạy chung ngân sách 100 epochs / seed = 7 / LR = 1,0.<br/>Báo cáo trung thực cả kết quả tích cực lẫn những cấu hình suy giảm để tránh kết luận phóng đại.</div>
  {_footer("6 / 28")}
</div>

<!-- SLIDE 7 -->
{_divider("02", "Kiến trúc đề xuất:<br/>CNN–Đồ thị lưới GAT<br/>&amp; Bộ giải mã LaTeX", "Giải thích rõ từng mắt xích: từ ảnh xám viết tay qua DenseNet,<br/>đồ thị lưới 8 hướng, vị trí tọa độ 2D đến chuỗi mã LaTeX", "• Quy trình 5 bước (Đầu–Cuối)<br/>• Ảnh → LaTeX (không detect)<br/>• DenseNet &amp; Mặt nạ đệm<br/>• Đồ thị lưới &amp; Công thức GAT<br/>• PE trước/sau &amp; 9 hướng bias<br/>• Bộ giải mã TAMER dùng chung", 7)}

<!-- SLIDE 8 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • KIẾN TRÚC", "Quy trình 5 bước: Ảnh → DenseNet → GAT → Tọa độ → LaTeX", "Mỗi bước đều ghi rõ dạng dữ liệu và kích thước để người đọc theo dõi xuyên suốt luồng xử lý")}
  <div class="pic-frame" style="height:2.96in;"><img src="{u('ann_04_pipeline_hero.png')}" /></div>
  <div class="s8grid">{s8_html}</div>
  {_footer("8 / 28")}
</div>

<!-- SLIDE 9 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • CƠ CHẾ DỊCH ẢNH", "Từ ảnh viết tay ra LaTeX thế nào? (Không detect từng ký tự)", "Cơ chế Mã hóa – Giải mã dịch thẳng ảnh 2 chiều sang chuỗi LaTeX bằng cách sinh tuần tự từng ký hiệu")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('chart_08_img_to_latex_walkthrough.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s9_cards"], 3, height_in=2.72, title_px=16.8, body_px=15.3, gap_px=8.0, mt_px=14)}
  {_footer("9 / 28")}
</div>

<!-- SLIDE 10 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • ĐỌC ẢNH CNN", "Bước 2: Trích xuất đặc trưng ảnh với DenseNet", "Giữ trọn nét mảnh (dấu chấm, dấu trừ, mũ nhỏ) trước khi dựng đồ thị và loại bỏ nhiễu vùng nền trống")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('chart_densenet_tensor.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s10_cards"], 3, height_in=2.72, title_px=16.6, body_px=15.3, gap_px=8.0, mt_px=14)}
  {_footer("10 / 28")}
</div>

<!-- SLIDE 11 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • ĐỒ THỊ LƯỚI", "Bước 3: Đồ thị lưới 8 hướng & Cơ chế chú ý GAT", "Mỗi ô trên bản đồ đặc trưng tự học trọng số chú ý tới 8 ô lân cận — giữ an toàn bằng kết nối tắt Residual")}
  <div style="display:grid;grid-template-columns:1.02fr 1fr;gap:18px;margin-top:12px;">
    <div class="pic-frame" style="height:5.78in;margin-top:0;"><img src="{u('ann_05_grid_8neighbor.png')}" /></div>
    {_render_card_col(SLIDES_CARDS["s11_cards"], height_in=5.78, title_px=16.4, body_px=14.9, gap_px=6.5, col_gap=11)}
  </div>
  {_footer("11 / 28")}
</div>

<!-- SLIDE 12 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • PHÁT HIỆN CHÍNH", "Bước 4: Tọa độ 2D đặt trước GAT (M2) hay sau GAT (M3)?", "Thử nghiệm đối chứng đơn biến (cùng 2 lớp, 8 heads, dropout 0,1) chứng minh chênh lệch +1,33 điểm %")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('ann_06_pe_before_after.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s12_cards"], 3, height_in=2.72, title_px=16.4, body_px=15.2, gap_px=7.5, mt_px=14)}
  {_footer("12 / 28")}
</div>

<!-- SLIDE 13 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • MỞ RỘNG", "Mở rộng: Trọng số định hướng 9 chiều (M4 & M5)", "Bổ sung độ lệch học được b_h(Δy, Δx) để GAT phân biệt rõ quan hệ TRÊN / DƯỚI / TRÁI / PHẢI / CHÉO")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('ann_07_bias_oversmooth.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s13_cards"], 3, height_in=2.72, title_px=16.4, body_px=15.1, gap_px=7.5, mt_px=14)}
  {_footer("13 / 28")}
</div>

<!-- SLIDE 14 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • GIẢI MÃ", "Bước 5: Bộ giải mã Transformer TAMER dùng chung cho M1–M5", "Kế thừa trọn vẹn bộ nhớ vùng đã đọc (ARM), học 2 chiều L2R/R2L và nhánh cây cấu trúc để so sánh công bằng")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('chart_decoder_arm.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s14_cards"], 3, height_in=2.72, title_px=16.6, body_px=15.3, gap_px=8.0, mt_px=14)}
  {_footer("14 / 28")}
</div>

<!-- SLIDE 15 -->
{_divider("03", "Dữ liệu CROHME &amp;<br/>Cách thức thử nghiệm", "12.168 mẫu viết tay thật qua 3 kỳ thi quốc tế, ảnh tự chụp thực tế<br/>và bảng thiết lập công bằng cho cả 5 cấu hình M1–M5", "• Phân chia 12.168 mẫu CROHME<br/>• Khác biệt 2014 / 2016 / 2019<br/>• Đối chiếu ảnh giấy tự chụp<br/>• Bảng 5 mô hình M1–M5<br/>• Điều kiện chạy đồng nhất", 15)}

<!-- SLIDE 16 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 03 • DỮ LIỆU", "Bộ dữ liệu CROHME (12.168 mẫu) & 4 mẫu viết tay thật", "Bộ chuẩn quốc tế 113 ký hiệu — minh bạch rõ vai trò từng tập để tránh thổi phồng kết quả")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('chart_01_crohme_splits.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s16_cards"], 3, height_in=2.72, title_px=16.6, body_px=15.2, gap_px=7.5, mt_px=14)}
  {_footer("16 / 28")}
</div>

<!-- SLIDE 17 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 03 • PHÂN TÍCH DỮ LIỆU", "Vì sao đánh giá 3 tập CROHME & Dữ liệu thực tế tự chụp", "Kết hợp chuẩn quốc tế (đo khách quan, kiểm chứng độ bền) với ảnh chụp giấy thật ngoài đời")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('chart_01b_crohme_evolution_vs_real.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s17_cards"], 3, height_in=2.72, title_px=16.6, body_px=15.2, gap_px=7.5, mt_px=14)}
  {_footer("17 / 28")}
</div>

<!-- SLIDE 18 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 03 • CẤU HÌNH THỬ NGHIỆM", "Bảng tổng hợp 5 cấu hình thực nghiệm (M1–M5)", "Cố định cùng phần cứng, ngân sách huấn luyện và siêu tham số tối ưu để so sánh công bằng")}
  <div class="kpi4">
    <div style="background:#0B1F3A;color:#fff;border-radius:10px;padding:12px 10px;text-align:center;"><div style="font-size:21px;font-weight:800;">2 × T4 GPU</div><div style="font-size:12.4px;color:#E2E8F0;margin-top:4px;">Phần cứng huấn luyện (Kaggle)</div></div>
    <div style="background:#1D6FA5;color:#fff;border-radius:10px;padding:12px 10px;text-align:center;"><div style="font-size:21px;font-weight:800;">100 Epochs</div><div style="font-size:12.4px;color:#E2E8F0;margin-top:4px;">Ngân sách đồng nhất (seed = 7)</div></div>
    <div style="background:#0D9488;color:#fff;border-radius:10px;padding:12px 10px;text-align:center;"><div style="font-size:21px;font-weight:800;">Adadelta 1,0</div><div style="font-size:12.4px;color:#E2E8F0;margin-top:4px;">Cố định LR, không giảm giữa chừng</div></div>
    <div style="background:#D97706;color:#fff;border-radius:10px;padding:12px 10px;text-align:center;"><div style="font-size:21px;font-weight:800;">Chọn tốt nhất</div><div style="font-size:12.4px;color:#FFFBEB;margin-top:4px;">Theo val ExpRate (CROHME 2014)</div></div>
  </div>
  <table style="margin-top:16px;font-size:15.0px;">
    <thead><tr><th>Mã</th><th>Vai trò cấu hình</th><th>Độ sâu GAT</th><th>Vị trí tọa độ 2D</th><th>Trọng số hướng &amp; Dropout</th></tr></thead>
    <tbody>
      <tr><td>M1</td><td>Mô hình gốc TAMER (không GAT)</td><td>Không dùng</td><td>Sau DenseNet</td><td>—</td></tr>
      <tr><td>M2</td><td>GAT cơ bản (tọa độ đặt trước)</td><td>2 lớp / 8 heads</td><td>TRƯỚC GAT</td><td>Không / 0,1</td></tr>
      <tr class="hl"><td>M3</td><td>GAT chính (tọa độ đặt sau) ★</td><td>2 lớp / 8 heads</td><td>SAU GAT</td><td>Không / 0,1</td></tr>
      <tr><td>M4</td><td>GAT định hướng nhẹ (Demo mặc định)</td><td>1 lớp / 4 heads</td><td>SAU GAT</td><td>9 hướng / 0,2</td></tr>
      <tr><td>M5</td><td>GAT định hướng sâu (đối chứng)</td><td>2 lớp / 8 heads</td><td>SAU GAT</td><td>9 hướng / 0,2</td></tr>
    </tbody>
  </table>
  {_render_card_row(SLIDES_CARDS["s18_notes_cards"], 2, height_in=1.84, title_px=16.4, body_px=14.6, gap_px=6.5, mt_px=14)}
  {_footer("18 / 28")}
</div>

<!-- SLIDE 19 -->
{_divider("04", "Kết quả thực nghiệm,<br/>Phân tích lỗi &amp;<br/>Demo ứng dụng", "Đánh giá toàn diện trên 3.332 mẫu thật CROHME, giải mã ý nghĩa<br/>từng chỉ số và trình diễn ứng dụng chạy checkpoint thật", "• Tỷ lệ đúng (ExpRate)<br/>• Số bước sửa tay (MED)<br/>• Ý nghĩa MED &amp; TAMER gốc<br/>• Bậc thang M1 → M5<br/>• 4 ca thắng &amp; 625 lỗi (2019)<br/>• Demo thật M4 / M3 / KaTeX", 19)}

<!-- SLIDE 20 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • KẾT QUẢ", "Tỷ lệ đúng hoàn toàn (ExpRate) qua 3 tập CROHME", "Đánh giá đồng bộ trên 3.332 mẫu kiểm thử (2014, 2016, 2019) trong cùng ngân sách 100 epochs")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('chart_02_exprate_all_years.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s20_cards"], 3, height_in=2.72, title_px=16.6, body_px=15.3, gap_px=8.0, mt_px=14)}
  {_footer("20 / 28")}
</div>

<!-- SLIDE 21 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • SỐ BƯỚC SỬA", "Số bước cần sửa tay (MED) & Tỷ lệ gần đúng (≤1, ≤2 lỗi)", "Khi công thức chưa khớp 100%, MED cho biết trung bình người dùng cần sửa bao nhiêu bước token")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('chart_03_med_and_thresholds.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s21_cards"], 3, height_in=2.72, title_px=16.6, body_px=15.3, gap_px=8.0, mt_px=14)}
  {_footer("21 / 28")}
</div>

<!-- SLIDE 22 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • ĐỐI CHIẾU & Ý NGHĨA", "Giá trị thực tế của MED & So sánh minh bạch với bài báo gốc", "ExpRate vẫn là chỉ số số 1 — MED giải thích sâu sự khác biệt ở nhóm lỗi nặng (edit ≥ 3)")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('chart_03b_exprate_vs_med_meaning.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s22_cards"], 3, height_in=2.72, title_px=16.4, body_px=15.2, gap_px=7.5, mt_px=14)}
  {_footer("22 / 28")}
</div>

<!-- SLIDE 23 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • SO SÁNH BƯỚC", "Mức tăng giảm độ chính xác qua từng bước M1 → M5", "Tách bạch rõ ràng bước đơn biến sạch (M2 → M3) với các bước thay đổi tổ hợp (M3 → M4 → M5)")}
  <div class="pic-frame" style="height:3.02in;"><img src="{u('chart_04_ablation_waterfall.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s23_cards"], 3, height_in=2.72, title_px=16.3, body_px=15.1, gap_px=7.5, mt_px=14)}
  {_footer("23 / 28")}
</div>

<!-- SLIDE 24 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • VÍ DỤ THỰC TẾ", "4 biểu thức THẬT (2019): M3 đúng 100%, M1 & M2 đều sai", "Minh họa cụ thể trường hợp đặt tọa độ 2D sau GAT giúp xử lý chính xác cấu trúc lồng sâu")}
  <div class="pic-frame" style="height:3.58in;"><img src="{u('chart_05_real_m3_wins.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s24_cards"], 3, height_in=2.16, title_px=16.2, body_px=14.8, gap_px=6.5, mt_px=14)}
  {_footer("24 / 28")}
</div>

<!-- SLIDE 25 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • PHÂN TÍCH LỖI", "625 lỗi của M3 (2019): 57,8% là lỗi nhẹ (chỉ sửa 1–2 ký tự)", "239 mẫu sai 1 token (38,2%) + 122 mẫu sai 2 token (19,5%)  •  Trung bình nhóm sai chỉ 3,88 bước")}
  <div class="pic-frame" style="height:1.86in;margin-top:8px;"><img src="{u('chart_06_m3_error_profile.png')}" /></div>
  <div class="pic-frame" style="height:1.70in;margin-top:9px;"><img src="{u('chart_07a_real_m3_errors.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s25_cards"], 3, height_in=2.10, title_px=16.0, body_px=14.5, gap_px=6.0, mt_px=11)}
  {_footer("25 / 28")}
</div>

<!-- SLIDE 26 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • ỨNG DỤNG DEMO", "Ứng dụng thực tế: Trợ lý số hóa công thức từ trang giấy", "Chạy 100% offline bằng checkpoint thật (M4/M3/M5) • ~1–2,3s/công thức trên CPU Apple Silicon")}
  <div class="pic-frame" style="height:2.98in;"><img src="{u('chart_07b_demo_pipeline_real.png')}" /></div>
  {_render_card_row(SLIDES_CARDS["s26_cards"], 3, height_in=2.76, title_px=16.2, body_px=14.5, gap_px=6.5, mt_px=14)}
  {_footer("26 / 28")}
</div>

<!-- SLIDE 27 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 05 • TỔNG KẾT", "Tổng kết đóng góp, Hạn chế & Hướng phát triển", "Đánh giá cân bằng: 4 đóng góp thực chất, 4 hạn chế thẳng thắn và lộ trình khắc phục rõ ràng")}
  <div style="display:grid;grid-template-columns:1fr 1.03fr;gap:18px;margin-top:12px;">
    <div style="display:flex;flex-direction:column;gap:12px;height:5.80in;">
      <div class="pic-frame" style="height:3.04in;margin-top:0;"><img src="{u('ann_08_sparse_future.png')}" /></div>
      {_render_card("→  4 Hướng phát triển ưu tiên", "amber", "soft_amber", SLIDES_CARDS["s27_road"], title_px=16.0, body_px=13.8, gap_px=5.5, height_in="2.62in")}
    </div>
    <div style="display:flex;flex-direction:column;gap:14px;height:5.80in;">
      {_render_card("✓  4 Đóng góp chính của đề án", "green", "soft_green", SLIDES_CARDS["s27_con"], title_px=16.2, body_px=14.1, gap_px=6.5, height_in="2.84in")}
      {_render_card("⚠  4 Hạn chế thẳng thắn", "red", "soft_red", SLIDES_CARDS["s27_lim"], title_px=16.2, body_px=14.1, gap_px=6.0, height_in="2.82in")}
    </div>
  </div>
  {_footer("27 / 28")}
</div>

<!-- SLIDE 28 -->
<div class="slide hero">
  <img class="bg" src="{u('img_01_cover_bg.jpg')}" />
  <img class="bg" src="{u('cover_scrim_left.png')}" />
  <div class="accent-bar"></div>
  <div class="content">
    <div class="logo-wrap">
      <div class="logo-circle"><img src="{u('logo_hcmute.png')}" /></div>
      <div>
        <div style="font-size:16.5px;font-weight:800;color:#BAE6FD;">TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH</div>
        <div style="font-size:13px;font-weight:700;color:#FDE68A;margin-top:4px;">Đề án Thạc sĩ Khoa học Máy tính — Đợt 4/2026</div>
      </div>
    </div>
    <h1 style="margin:62px 0 18px;font-size:40px;line-height:1.22;">XIN TRÂN TRỌNG CẢM ƠN<br/>QUÝ THẦY CÔ TRONG HỘI ĐỒNG!</h1>
    <p style="font-size:19px;color:#E2E8F0;line-height:1.5;margin:0;">Em rất mong nhận được những ý kiến đóng góp quý báu<br/>và câu hỏi phản biện từ Hội đồng.</p>
    <div style="margin-top:40px;background:rgba(21,50,91,0.92);border:1.8px solid #D97706;border-radius:12px;padding:20px 26px;font-size:16.8px;color:#FDE68A;line-height:1.7;">
      Phan Hoàng Khải (2531308) &nbsp;•&nbsp; GVHD: TS. Bùi Mạnh Quân<br/>
      Sẵn sàng trình diễn trực tiếp ứng dụng (./App/start_demo.sh)<br/>
      và đối chiếu mã nguồn, số liệu, checkpoint khi Hội đồng yêu cầu.
    </div>
  </div>
  <div class="div-pg">28 / 28</div>
</div>

<!-- SLIDE 29 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHỤ LỤC Q&A (ẨN)", "Bảng số liệu đóng băng M1–M5 & 4 câu chốt phản biện", "Chỉ mở khi Hội đồng hỏi sâu từng năm CROHME — khớp 100% RESULTS_FREEZE.md & pred_*.json")}
  <table style="font-size:13.2px;margin-top:12px;">
    <thead><tr><th>CROHME / Metric</th><th>M1 (Baseline)</th><th>M2 (PE trước)</th><th>M3 (Chính)</th><th>M4 (1L/4H)</th><th>M5 (2L/8H)</th></tr></thead>
    <tbody>
      <tr><td>2014 (986) — ExpRate / ≤1 / ≤2</td><td><strong>51,12 / 69,98 / 77,69</strong></td><td>49,39 / 66,53 / 75,25</td><td>48,88 / 66,73 / 75,36</td><td>49,90 / 67,44 / 77,18</td><td>46,65 / 63,99 / 73,43</td></tr>
      <tr><td>2014 — MED</td><td>1,99</td><td>2,22</td><td>2,19</td><td><strong>1,98</strong></td><td>2,48</td></tr>
      <tr><td>2016 (1.147) — ExpRate / ≤1 / ≤2</td><td>50,65 / <strong>67,92 / 76,02</strong></td><td>47,43 / 64,95 / 74,72</td><td><strong>50,74</strong> / 66,96 / 75,85</td><td>49,17 / 67,13 / 75,76</td><td>45,68 / 63,03 / 73,23</td></tr>
      <tr><td>2016 — MED</td><td>2,17</td><td>2,31</td><td>2,19</td><td><strong>2,13</strong></td><td>2,53</td></tr>
      <tr><td>2019 (1.199) — ExpRate / ≤1 / ≤2</td><td><strong>48,54 / 68,14</strong> / 77,23</td><td>46,71 / 66,89 / 75,90</td><td>47,87 / 67,81 / <strong>77,98</strong></td><td>47,87 / 67,72 / 76,90</td><td>37,70 / 58,97 / 70,14</td></tr>
      <tr><td>2019 — MED</td><td>2,14</td><td>2,11</td><td><strong>2,02</strong></td><td>2,08</td><td>2,93</td></tr>
      <tr class="hl"><td>TB Macro — ExpRate / ≤1 / ≤2</td><td><strong>50,10 / 68,68 / 76,98</strong></td><td>47,84 / 66,12 / 75,29</td><td>49,17 / 67,17 / 76,40</td><td>48,98 / 67,43 / 76,61</td><td>43,35 / 62,00 / 72,27</td></tr>
      <tr class="hl"><td>TB Macro MED (Pooled MED)</td><td>2,10 (2,10)</td><td>2,21 (2,21)</td><td>2,14 (2,13)</td><td><strong>2,06 (2,06)</strong></td><td>2,65 (2,66)</td></tr>
    </tbody>
  </table>
  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:16px;">{s29_qa_html}</div>
  {_footer("Phụ lục Q&A")}
</div>

</body>
</html>
"""
    render_html_to_pdf(html_doc, pdf_path)

def build_cheat_sheet_pdf(pdf_path: Path) -> None:
    """Exact 2-page A4 (1 double-sided print sheet) Cheat Sheet."""
    html_doc = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8"/>
<style>
  @page { size: A4 portrait; margin: 9mm 11mm; }
  * { box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  body { margin: 0; font-family: Arial, Helvetica, sans-serif; color: #1E293B; font-size: 9.8pt; line-height: 1.38; }
  .page { page-break-after: always; break-after: page; }
  .page:last-child { page-break-after: auto; }
  .banner { background: #0B1F3A; color: #FFFFFF; padding: 8px 12px; border-radius: 6px; margin-bottom: 8px; }
  .banner h1 { margin: 0; font-size: 12.5pt; color: #FDE68A; }
  .banner .meta { margin-top: 3px; font-size: 8.6pt; color: #E2E8F0; }
  h2 { font-size: 10.5pt; color: #0B1F3A; border-bottom: 1.5px solid #1D6FA5; padding-bottom: 2px; margin: 9px 0 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 8.5pt; margin-bottom: 7px; }
  th, td { border: 1px solid #CBD5E1; padding: 4px 5px; text-align: center; }
  th { background: #0B1F3A; color: #FFFFFF; }
  td:first-child, th:first-child { text-align: left; font-weight: 700; }
  tr.hl td { background: #EFF6FF; }
  .best { color: #15803D; font-weight: 700; }
  .box { border: 1px solid #CBD5E1; border-radius: 6px; padding: 7px 10px; margin-bottom: 7px; background: #F8FAFC; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  ul { margin: 3px 0; padding-left: 15px; }
  li { margin-bottom: 3px; }
  code { font-family: "Courier New", monospace; font-size: 8.4pt; background: #E2E8F0; padding: 0 3px; border-radius: 3px; }
  th code { background: #1E3A5F; color: #FDE68A; }
</style>
</head>
<body>

<div class="page">
  <div class="banner">
    <h1>TỜ GHI NHỚ BẢO VỆ ĐỀ ÁN THẠC SĨ (CHEAT SHEET — MẶT 1/2)</h1>
    <div class="meta"><strong>HV:</strong> Phan Hoàng Khải (2531308) | <strong>Ngành:</strong> Khoa học máy tính (8480101) | <strong>GVHD:</strong> TS. Bùi Mạnh Quân | <strong>QĐ:</strong> 1174/QĐ-ĐHCNKT (18/03/2026) | <strong>Bảo vệ:</strong> 08:00 Thứ Ba, 22/12/2026</div>
  </div>

  <h2>1. Bảng Số Liệu Đóng Băng M1–M5 (CROHME 2014, 2016, 2019 &amp; Trung Bình Macro)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:20%;">Tập / Chỉ số</th>
        <th>M1 (Baseline)</th>
        <th>M2 (GAT, PE trước)</th>
        <th>M3 (GAT, PE sau — Chính)</th>
        <th>M4 (Coord 1L/4H)</th>
        <th>M5 (Coord 2L/8H)</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>2014 (986) ExpRate / ≤1 / ≤2</td><td class="best">51,12 / 69,98 / 77,69</td><td>49,39 / 66,53 / 75,25</td><td>48,88 / 66,73 / 75,36</td><td>49,90 / 67,44 / 77,18</td><td>46,65 / 63,99 / 73,43</td></tr>
      <tr><td>2014 MED</td><td>1,99</td><td>2,22</td><td>2,19</td><td class="best">1,98</td><td>2,48</td></tr>
      <tr><td>2016 (1.147) ExpRate / ≤1 / ≤2</td><td>50,65 / <span class="best">67,92 / 76,02</span></td><td>47,43 / 64,95 / 74,72</td><td><span class="best">50,74</span> / 66,96 / 75,85</td><td>49,17 / 67,13 / 75,76</td><td>45,68 / 63,03 / 73,23</td></tr>
      <tr><td>2016 MED</td><td>2,17</td><td>2,31</td><td>2,19</td><td class="best">2,13</td><td>2,53</td></tr>
      <tr><td>2019 (1.199) ExpRate / ≤1 / ≤2</td><td><span class="best">48,54 / 68,14</span> / 77,23</td><td>46,71 / 66,89 / 75,90</td><td>47,87 / 67,81 / <span class="best">77,98</span></td><td>47,87 / 67,72 / 76,90</td><td>37,70 / 58,97 / 70,14</td></tr>
      <tr><td>2019 MED</td><td>2,14</td><td>2,11</td><td class="best">2,02</td><td>2,08</td><td>2,93</td></tr>
      <tr class="hl"><td>TB Macro ExpRate (%)</td><td class="best">50,10</td><td>47,84</td><td class="best">49,17 (Nhất GAT)</td><td>48,98</td><td>43,35</td></tr>
      <tr class="hl"><td>TB Macro ExpRate ≤1 / ≤2</td><td class="best">68,68 / 76,98</td><td>66,12 / 75,29</td><td>67,17 / 76,40</td><td>67,43 / 76,61</td><td>62,00 / 72,27</td></tr>
      <tr class="hl"><td>TB Macro MED (Pooled)</td><td>2,10 (2,10)</td><td>2,21 (2,21)</td><td>2,14 (2,13)</td><td class="best">2,06 (2,06)</td><td>2,65 (2,66)</td></tr>
      <tr><td>Chênh Δ (ExpRate / MED)</td><td>Mốc gốc</td><td>M2–M1: -2,26 đpt / +0,11</td><td class="best">M3–M2: +1,33 đpt / -0,07</td><td>M4–M3: -0,19 đpt / -0,08</td><td>M5–M4: -5,63 đpt / +0,59</td></tr>
      <tr><td>Run ID / Commit</td><td>W&amp;B <code>8ivyzmlm</code> / <code>26318be</code></td><td><code>8b964c54...</code> / <code>c367169</code></td><td><code>defiant-mole-974</code> / <code>fd40fe7</code></td><td><code>skittish-worm-90</code> / <code>8f2af9e</code></td><td><code>welcoming-dog-350</code> / <code>29aa18b</code></td></tr>
    </tbody>
  </table>

  <div class="box">
    <strong>Phân bố lỗi M3 trên CROHME 2019 (<code>errors_2019.json</code> — 625 mẫu sai / 1.199 mẫu):</strong>
    <ul>
      <li><strong>239 mẫu</strong> sai <code>edit = 1</code> (38,2%) + <strong>122 mẫu</strong> sai <code>edit = 2</code> (19,5%) + <strong>264 mẫu</strong> sai <code>edit ≥ 3</code> (42,2%) → <strong>57,8% sai nhẹ ≤ 2 edit</strong>.</li>
      <li>MED tính riêng trên các mẫu sai: <strong>3,88</strong> (2019) &lt; 4,29 (2014) &lt; 4,45 (2016). Ví dụ thật: <code>\\Delta A</code> vs <code>A A</code> (<code>edit = 1</code>); <code>\\sqrt{-H}</code> vs <code>\\sqrt{-M}</code> (<code>edit = 1</code>).</li>
    </ul>
  </div>

  <div class="box" style="background:#EFF6FF;border-color:#1D6FA5;">
    <strong>4 Câu Trả Lời 15 Giây Cho Câu Hỏi Chắc Chắn Gặp:</strong>
    <ul>
      <li><strong>Tại sao M1 (50,10%) &gt; M3 (49,17%)?</strong> M1 kế thừa TAMER vốn rất mạnh; M3 phục hồi +1,33 đpt so với M2 khi đặt PE sau GAT, vượt M1 trên 2016 (50,74%) và tốt nhất ExpRate ≤ 2 &amp; MED trên 2019.</li>
      <li><strong>Tại sao chọn M3 thay vì M4?</strong> M3 cao nhất nhóm GAT về ExpRate (49,17% vs 48,98%) và cặp M2–M3 là đối chứng 1 biến sạch nhất; M4 đổi đồng thời 4 biến (bias, 1L, 4H, dropout 0,2).</li>
      <li><strong>2014 vừa val vừa test?</strong> Kế thừa từ <code>HMEDatamodule</code> gây selection bias trên 2014; nhưng 2016 (1.147) và 2019 (1.199) hoàn toàn độc lập.</li>
      <li><strong>Chênh 0,09 đpt trên 2016 có ý nghĩa thống kê?</strong> Không (1 seed, ~1 mẫu); đề án chỉ kết luận M3 cạnh tranh với baseline.</li>
    </ul>
  </div>
</div>

<div class="page">
  <div class="banner">
    <h1>TỜ GHI NHỚ BẢO VỆ ĐỀ ÁN THẠC SĨ (CHEAT SHEET — MẶT 2/2)</h1>
    <div class="meta">Thông số kiến trúc, dữ liệu, truy vết code nhanh &amp; Luật cấm nói nhầm trước Hội đồng</div>
  </div>

  <h2>2. Thông Số Kiến Trúc, Dữ Liệu &amp; Huấn Luyện Đã Kiểm Toán Theo Code</h2>
  <div class="box">
    <ul>
      <li><strong>Pipeline chuẩn:</strong> Ảnh xám → DenseNet (<code>k=24</code>, 3 blocks × 16 bottleneck, <code>Conv→BN→ReLU→Dropout(0.2)</code>) → Conv 1×1 (<code>d=256</code>) → Grid Graph 8 hướng + self-loop → GAT → <strong>2D PE</strong> → Transformer Decoder (3L/8H, FFN=1024, dropout=0,3, ARM 5×5 cross+self coverage, <code>vocab=113</code>) → LaTeX.</li>
      <li><strong>Chi tiết code GAT (<code>gat.py</code>, <code>encoder.py</code>):</strong> <code>self.a</code> shape <code>(2*head_dim, 1)</code> <strong>dùng chung</strong> giữa các head; <code>self.rel_bias</code> shape <code>(num_heads, 9)</code> cộng vào raw score <strong>TRƯỚC</strong> <code>LeakyReLU(0.2)</code> rồi mới mask/softmax. Bộ nhớ thực tế: <code>O(BN² + BKN²)</code>.</li>
      <li><strong>Dữ liệu &amp; Train:</strong> CROHME Train = <code>8.836</code>, Test = <code>986 + 1.147 + 1.199 = 3.332</code> (SHA-256 <code>CROHME.zip</code>: <code>bc456695...</code>). <code>ScaleToLimitRange(16..1024, 16..256)</code>, <code>scale_aug=false</code>, dynamic batch <code>max_size=320000</code> (≤ 8/GPU, ≤ 16 trên 2×T4). <code>seed=7</code>, <code>100 epochs</code>, Adadelta <code>lr=1.0</code>, <code>MultiStepLR [300,350]</code> (không giảm LR), <code>early_stopping: false</code> (cờ beam search, <code>beam=10, max_len=150</code>), loss = <code>L_token + L_struct</code>.</li>
    </ul>
  </div>

  <h2>3. Luật Bắt Buộc Khi Trả Lời Hội Đồng</h2>
  <div class="grid2">
    <div class="box" style="background:#F0FDF4;border-color:#15803D;">
      <strong style="color:#15803D;">PHẢI NÓI ĐÚNG</strong>
      <ul>
        <li>M3 (<code>defiant-mole-974</code>) là <strong>mô hình CNN-GAT chính</strong> (49,17%), cạnh tranh với M1 (50,10%).</li>
        <li>M2 → M3 là so sánh sạch nhất: tăng <strong>+1,33 điểm phần trăm</strong> ExpRate và giảm 0,07 MED.</li>
        <li>M4 đạt MED thấp nhất (<strong>2,06</strong>) nhưng đổi <strong>4 yếu tố cùng lúc</strong> (bias, 1L, 4H, dropout 0,2).</li>
        <li>Đồ thị là <strong>feature-grid graph</strong> trên feature map, không dùng bounding box / Symbol Layout Graph.</li>
        <li>M5 là <strong>negative result</strong> quan trọng (43,35%); 1 seed; CROHME 2014 vừa val vừa test.</li>
        <li>App <code>real_m4_server.py</code> dùng OpenCV cắt biểu thức <em>cấp trang giấy</em> (không phải cắt ký hiệu); mặc định M4 (MED thấp), hỗ trợ đổi sang M3 qua <code>M4_CKPT_PATH</code>.</li>
      </ul>
    </div>
    <div class="box" style="background:#FEF2F2;border-color:#B91C1C;">
      <strong style="color:#B91C1C;">TUYỆT ĐỐI TRÁNH NÓI NHẦM</strong>
      <ul>
        <li>Không nói <em>"M3 thắng M1 toàn diện / tốt nhất tuyệt đối"</em>.</li>
        <li>Không nhắc số cũ sai <strong>2,20</strong> (MED M1 đúng là <strong>2,10</strong>) hoặc số chưa kiểm chứng <strong>52,27%</strong>.</li>
        <li>Không nói <em>"Relative bias chắc chắn là nguyên nhân duy nhất giúp M4 tốt hơn"</em>.</li>
        <li>Không nói <em>"GAT phát hiện ký hiệu bằng bounding box / Symbol Layout Graph"</em>.</li>
        <li>Không nói <em>"CROHME 2019 chắc chắn khó nhất"</em> hay <em>"chênh 0,09 đpt chứng minh vượt trội thống kê"</em>.</li>
        <li>Không nói <em>"LR giảm ở epoch 300"</em> hay <em>"dừng sớm nhờ early stopping"</em>.</li>
      </ul>
    </div>
  </div>

  <h2>4. Bản Đồ Mở Code Nhanh (Khi Hội Đồng Yêu Cầu Xem Mã Nguồn)</h2>
  <table>
    <thead><tr><th style="width:36%;">Khái niệm / Công thức</th><th style="width:46%;">File trong <code>chuyende_tamer_temp/1-cnn-gnn/</code></th><th style="width:18%;">Số dòng</th></tr></thead>
    <tbody>
      <tr><td>Bottleneck <code>Conv→BN→ReLU→Dropout</code></td><td><code>tamer/model/encoder.py</code></td><td>16–38</td></tr>
      <tr><td>Grid Graph 8 hướng + xóa cạnh padding</td><td><code>tamer/model/encoder.py</code> (<code>_build_grid_adjacency</code>)</td><td>183–249</td></tr>
      <tr><td>Thứ tự <code>GAT + Residual → LN → 2D PE</code></td><td><code>tamer/model/encoder.py</code> (<code>Encoder.forward</code>)</td><td>275–293</td></tr>
      <tr><td>Shared <code>self.a</code> &amp; <code>rel_bias</code> trước LeakyReLU</td><td><code>tamer/model/gat.py</code> (<code>GATLayer</code>)</td><td>28–31, 82–127</td></tr>
      <tr><td>2014 val=test &amp; Dynamic batch <code>320000</code></td><td><code>tamer/datamodule/datamodule.py</code></td><td>21–75, 190–214</td></tr>
      <tr><td>StructSim loss + Metric <code>editdistance</code></td><td><code>tamer/lit_tamer.py</code> &amp; <code>eval/test.py</code></td><td>95–111, 191–218</td></tr>
    </tbody>
  </table>
</div>

</body>
</html>
"""
    render_html_to_pdf(html_doc, pdf_path)


def _md_inline_to_html(text: str) -> str:
    esc = html.escape(text)
    esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
    esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
    esc = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc)
    return esc


def _markdown_to_simple_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out: List[str] = []
    in_ul = False
    in_ol = False
    in_code = False
    in_table = False
    table_rows: List[List[str]] = []

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    def flush_table():
        nonlocal in_table, table_rows
        if not in_table:
            return
        out.append("<table>")
        for idx, row in enumerate(table_rows):
            tag = "th" if idx == 0 else "td"
            out.append("<tr>" + "".join(f"<{tag}>{_md_inline_to_html(c.strip())}</{tag}>" for c in row) + "</tr>")
        out.append("</table>")
        in_table = False
        table_rows = []

    for raw in lines:
        line = raw.rstrip()
        if line.strip().startswith("```"):
            close_lists()
            flush_table()
            if not in_code:
                out.append("<pre><code>")
                in_code = True
            else:
                out.append("</code></pre>")
                in_code = False
            continue
        if in_code:
            out.append(html.escape(line))
            continue

        stripped = line.strip()
        if not stripped:
            close_lists()
            flush_table()
            continue
        if stripped == "---":
            close_lists()
            flush_table()
            out.append("<hr/>")
            continue
        if stripped.startswith("|") and "|" in stripped[1:]:
            close_lists()
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                continue
            in_table = True
            table_rows.append(cells)
            continue
        flush_table()

        if stripped.startswith("# "):
            close_lists()
            out.append(f"<h1>{_md_inline_to_html(stripped[2:])}</h1>")
        elif stripped.startswith("## "):
            close_lists()
            out.append(f"<h2>{_md_inline_to_html(stripped[3:])}</h2>")
        elif stripped.startswith("### "):
            close_lists()
            out.append(f"<h3>{_md_inline_to_html(stripped[4:])}</h3>")
        elif stripped.startswith("> "):
            close_lists()
            body = stripped[2:].strip()
            if body.startswith("[!"):
                continue
            out.append(f"<blockquote>{_md_inline_to_html(body)}</blockquote>")
        elif stripped.startswith("- [ ] ") or stripped.startswith("- [x] "):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            mark = "☐ " if stripped.startswith("- [ ] ") else "☑ "
            out.append(f"<li>{mark}{_md_inline_to_html(stripped[6:])}</li>")
        elif stripped.startswith("- "):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_md_inline_to_html(stripped[2:])}</li>")
        elif re.match(r"^\d+\.\s+", stripped):
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            body = re.sub(r"^\d+\.\s+", "", stripped)
            out.append(f"<li>{_md_inline_to_html(body)}</li>")
        else:
            close_lists()
            out.append(f"<p>{_md_inline_to_html(stripped)}</p>")

    close_lists()
    flush_table()
    return "\n".join(out)


def build_a4_handbook_pdf(title: str, subtitle: str, md_paths: List[Path], pdf_path: Path) -> None:
    sections = []
    for idx, p in enumerate(md_paths):
        cls = "doc-sec" if idx == 0 else "doc-sec page-break"
        sections.append(f'<div class="{cls}">{_markdown_to_simple_html(p.read_text(encoding="utf-8"))}</div>')

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8"/>
<style>
  @page {{ size: A4 portrait; margin: 13mm 14mm; }}
  * {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  body {{ margin: 0; font-family: Arial, Helvetica, sans-serif; color: #1E293B; font-size: 10pt; line-height: 1.48; }}
  .doc-header {{ background: #0B1F3A; color: #FFFFFF; padding: 12px 16px; border-radius: 8px; margin-bottom: 14px; }}
  .doc-header h1 {{ margin: 0; font-size: 14pt; color: #FDE68A; border: none; padding: 0; }}
  .doc-header p {{ margin: 4px 0 0; font-size: 9pt; color: #E2E8F0; }}
  .page-break {{ page-break-before: always; break-before: page; }}
  h1 {{ font-size: 13.5pt; color: #0B1F3A; border-bottom: 2px solid #0B1F3A; padding-bottom: 4px; margin: 14px 0 8px; }}
  h2 {{ font-size: 11.5pt; color: #1D6FA5; border-bottom: 1px solid #CBD5E1; padding-bottom: 3px; margin: 14px 0 6px; page-break-after: avoid; }}
  h3 {{ font-size: 10.3pt; color: #0B1F3A; margin: 10px 0 4px; page-break-after: avoid; }}
  p {{ margin: 5px 0; }}
  ul, ol {{ margin: 4px 0 8px; padding-left: 18px; }}
  li {{ margin-bottom: 4px; }}
  blockquote {{ margin: 6px 0; padding: 7px 11px; background: #EFF6FF; border-left: 4px solid #1D6FA5; border-radius: 0 6px 6px 0; }}
  pre {{ background: #0F172A; color: #F8FAFC; padding: 8px 10px; border-radius: 6px; font-family: "Courier New", monospace; font-size: 8.5pt; overflow-x: auto; white-space: pre-wrap; }}
  code {{ font-family: "Courier New", monospace; font-size: 8.8pt; background: #E2E8F0; padding: 1px 4px; border-radius: 3px; color: #0B1F3A; }}
  pre code {{ background: transparent; color: #F8FAFC; padding: 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 8.8pt; margin: 8px 0 10px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 5px 7px; text-align: left; vertical-align: top; }}
  th {{ background: #0B1F3A; color: #FFFFFF; }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  hr {{ border: none; border-top: 1px solid #CBD5E1; margin: 10px 0; }}
</style>
</head>
<body>
  <div class="doc-header">
    <h1>{html.escape(title)}</h1>
    <p>{html.escape(subtitle)}</p>
  </div>
  {"".join(sections)}
</body>
</html>
"""
    render_html_to_pdf(html_doc, pdf_path)
