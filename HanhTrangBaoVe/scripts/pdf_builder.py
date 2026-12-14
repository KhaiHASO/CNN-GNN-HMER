"""Builders for presentation PDF and print-ready A4 defense handbooks via headless Chrome."""

from __future__ import annotations

import html
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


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


def _slide_header(title: str, subtitle: str, num_label: str) -> str:
    return f"""
    <div class="sh">
      <div>
        <h2>{title}</h2>
        <div class="sub">{subtitle}</div>
      </div>
      <div class="pg">{num_label}</div>
    </div>
    """


def _slide_footer(num_label: str) -> str:
    return f"""
    <div class="sf">
      <span>Phan Hoàng Khải (2531308) | Đề án Thạc sĩ KHMT — HCMUTE 2026 | Mô hình lai CNN–GNN cho HMER</span>
      <strong>{num_label}</strong>
    </div>
    """


def build_presentation_pdf(pdf_path: Path) -> None:
    # Inline SVG helper for Slide 5 Donut Chart (8836, 986, 1147, 1199 = 12168)
    # Total circumference for r=75: 2*pi*75 = 471.24
    # Train 72.62% -> 342.2 | 2014 8.10% -> 38.2 | 2016 9.43% -> 44.4 | 2019 9.85% -> 46.4
    donut_svg = """
    <svg viewBox="0 0 360 265" style="width:100%;height:265px;">
      <g transform="translate(180,112) rotate(-90)">
        <circle r="72" cx="0" cy="0" fill="none" stroke="#0F294A" stroke-width="34" stroke-dasharray="328.6 452.4" stroke-dashoffset="0"/>
        <circle r="72" cx="0" cy="0" fill="none" stroke="#D97706" stroke-width="34" stroke-dasharray="36.6 452.4" stroke-dashoffset="-328.6"/>
        <circle r="72" cx="0" cy="0" fill="none" stroke="#1D6FA5" stroke-width="34" stroke-dasharray="42.7 452.4" stroke-dashoffset="-365.2"/>
        <circle r="72" cx="0" cy="0" fill="none" stroke="#0D9488" stroke-width="34" stroke-dasharray="44.5 452.4" stroke-dashoffset="-407.9"/>
      </g>
      <text x="180" y="106" text-anchor="middle" font-size="18" font-weight="800" fill="#0F294A">12.168</text>
      <text x="180" y="126" text-anchor="middle" font-size="11" fill="#64748B">mẫu CROHME</text>
      <g font-size="11.5" fill="#1E293B">
        <rect x="20" y="216" width="12" height="12" rx="2" fill="#0F294A"/><text x="38" y="226">Train: 8.836 (72,6%)</text>
        <rect x="195" y="216" width="12" height="12" rx="2" fill="#D97706"/><text x="213" y="226">Val/Test 2014: 986 (8,1%)</text>
        <rect x="20" y="240" width="12" height="12" rx="2" fill="#1D6FA5"/><text x="38" y="250">Test 2016: 1.147 (9,4%)</text>
        <rect x="195" y="240" width="12" height="12" rx="2" fill="#0D9488"/><text x="213" y="250">Test 2019: 1.199 (9,9%)</text>
      </g>
    </svg>
    """

    # Slide 10 dual SVG charts (Macro ExpRate & Macro MED)
    def _bar_chart(items: List[Tuple[str, float, str]], min_v: float, max_v: float, fmt: str) -> str:
        w, h = 480, 225
        pad_l, pad_b, pad_t = 38, 32, 22
        plot_h = h - pad_b - pad_t
        bar_w = 54
        gap = 30
        parts = [f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:225px;">']
        parts.append(f'<line x1="{pad_l}" y1="{h-pad_b}" x2="{w-12}" y2="{h-pad_b}" stroke="#CBD5E1" stroke-width="1.5"/>')
        for idx, (lbl, val, clr) in enumerate(items):
            bh = max(8.0, (val - min_v) / (max_v - min_v) * plot_h)
            x = pad_l + 22 + idx * (bar_w + gap)
            y = h - pad_b - bh
            parts.append(f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="{clr}"/>')
            parts.append(f'<text x="{x + bar_w/2}" y="{y - 6:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0F294A">{fmt.format(val)}</text>')
            parts.append(f'<text x="{x + bar_w/2}" y="{h - 11}" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">{lbl}</text>')
        parts.append("</svg>")
        return "".join(parts)

    exp_svg = _bar_chart(
        [("M1", 50.10, "#0F294A"), ("M2", 47.84, "#64748B"), ("M3*", 49.17, "#1D6FA5"), ("M4", 48.98, "#0D9488"), ("M5", 43.35, "#B91C1C")],
        36.0, 54.0, "{:.2f}%"
    )
    med_svg = _bar_chart(
        [("M1", 2.10, "#0F294A"), ("M2", 2.21, "#64748B"), ("M3*", 2.14, "#1D6FA5"), ("M4", 2.06, "#15803D"), ("M5", 2.65, "#B91C1C")],
        1.6, 2.9, "{:.2f}"
    )

    # Slide 12 horizontal bars
    err_svg = """
    <svg viewBox="0 0 460 190" style="width:100%;height:190px;">
      <g font-size="12.5" font-weight="700" fill="#1E293B">
        <text x="8" y="34">edit = 1 (38,2%)</text>
        <rect x="148" y="16" width="217" height="26" rx="4" fill="#15803D"/>
        <text x="373" y="34" fill="#15803D">239 mẫu</text>

        <text x="8" y="88">edit = 2 (19,5%)</text>
        <rect x="148" y="70" width="111" height="26" rx="4" fill="#1D6FA5"/>
        <text x="267" y="88" fill="#1D6FA5">122 mẫu</text>

        <text x="8" y="142">edit ≥ 3 (42,2%)</text>
        <rect x="148" y="124" width="240" height="26" rx="4" fill="#D97706"/>
        <text x="396" y="142" fill="#D97706">264 mẫu</text>
      </g>
    </svg>
    """

    # Slide 7 4x3 grid SVG
    grid_cells = []
    for r in range(3):
        for c in range(4):
            x = 24 + c * 105
            y = 22 + r * 86
            is_c = (r == 1 and c == 1)
            is_p = (c == 3 and r >= 1)
            if is_c:
                fill, stroke, tcol, lbl = "#D97706", "#B45309", "#FFFFFF", f"Tâm (1,1)"
            elif is_p:
                fill, stroke, tcol, lbl = "#E2E8F0", "#94A3B8", "#64748B", "Pad (mask=1)"
            else:
                fill, stroke, tcol, lbl = "#EFF6FF", "#1D6FA5", "#0F294A", f"({r},{c}) | #{r*4+c}"
            grid_cells.append(
                f'<rect x="{x}" y="{y}" width="84" height="62" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>'
                f'<text x="{x+42}" y="{y+36}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{tcol}">{lbl}</text>'
            )
    # Arrows from center (1,1) -> (x=129+42=171, y=108+31=139) to valid 8 neighbors except padding
    arrows = []
    cx0, cy0 = 171, 139
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = 1 + dr, 1 + dc
            if nc == 3 and nr >= 1:
                continue
            nx = 24 + nc * 105 + 42
            ny = 22 + nr * 86 + 31
            mx = cx0 + (nx - cx0) * 0.62
            my = cy0 + (ny - cy0) * 0.62
            arrows.append(f'<line x1="{cx0}" y1="{cy0}" x2="{mx:.1f}" y2="{my:.1f}" stroke="#D97706" stroke-width="2.2" marker-end="url(#arr)"/>')
    grid_svg = f"""
    <svg viewBox="0 0 460 285" style="width:100%;height:285px;">
      <defs><marker id="arr" markerWidth="7" markerHeight="7" refX="5" refY="3.5" orient="auto"><polygon points="0 0, 7 3.5, 0 7" fill="#D97706"/></marker></defs>
      {"".join(arrows)}
      {"".join(grid_cells)}
    </svg>
    """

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
    background: #F8FAFC; padding: 0 0.55in;
  }}
  .slide:last-child {{ page-break-after: auto; }}
  .topbar {{ position: absolute; top: 0; left: 0; right: 0; height: 0.1in; background: #0F294A; }}
  .sh {{ padding-top: 0.24in; padding-bottom: 0.1in; border-bottom: 1.5px solid #CBD5E1; display: flex; justify-content: space-between; align-items: flex-start; }}
  .sh h2 {{ margin: 0; font-size: 23px; color: #0F294A; }}
  .sh .sub {{ margin-top: 4px; font-size: 13.5px; color: #64748B; }}
  .sh .pg {{ font-size: 12px; font-weight: 700; color: #0F294A; background: #E2E8F0; padding: 4px 10px; border-radius: 999px; white-space: nowrap; }}
  .sf {{ position: absolute; left: 0.55in; right: 0.55in; bottom: 0.18in; display: flex; justify-content: space-between; font-size: 11px; color: #64748B; }}
  .sf strong {{ color: #0F294A; }}
  .card {{ background: #FFFFFF; border: 1.2px solid #CBD5E1; border-radius: 10px; padding: 14px 16px; }}
  .soft-blue {{ background: #EFF6FF; border-color: #1D6FA5; }}
  .soft-amber {{ background: #FFFBEB; border-color: #D97706; }}
  .soft-green {{ background: #F0FDF4; border-color: #15803D; }}
  .soft-red {{ background: #FEF2F2; border-color: #B91C1C; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }}
  .grid4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 18px; }}
  ul {{ margin: 6px 0 0; padding-left: 18px; }}
  li {{ margin-bottom: 8px; line-height: 1.45; font-size: 14.5px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 13.5px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 9px 10px; text-align: center; }}
  th {{ background: #0F294A; color: #FFFFFF; font-weight: 700; }}
  td:first-child, th:first-child {{ text-align: left; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  .mono {{ font-family: "Courier New", monospace; font-weight: 700; }}
  .cover {{ background: #0F294A; color: #FFFFFF; padding: 0.7in 0.9in; }}
  .cover-bar {{ position: absolute; left: 0; top: 0; bottom: 0; width: 0.28in; background: #D97706; }}
</style>
</head>
<body>

<!-- SLIDE 1 -->
<div class="slide cover">
  <div class="cover-bar"></div>
  <div style="font-size:15px;font-weight:700;color:#BAE6FD;letter-spacing:0.4px;">TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH (HCMUTE) — VIỆN SAU ĐẠI HỌC</div>
  <div style="margin-top:16px;font-size:14px;font-weight:700;color:#FDE68A;">BẢO VỆ ĐỀ ÁN TỐT NGHIỆP THẠC SĨ | NGÀNH KHOA HỌC MÁY TÍNH (8480101)</div>
  <h1 style="margin-top:44px;font-size:38px;line-height:1.25;color:#FFFFFF;">NGHIÊN CỨU MÔ HÌNH LAI CNN–GNN TRONG NHẬN DẠNG BIỂU THỨC TOÁN HỌC VIẾT TAY</h1>
  <div style="font-size:18px;color:#CBD5E1;margin-top:8px;">Research on a Hybrid CNN-GNN Model for Handwritten Mathematical Expression Recognition</div>
  <div style="margin-top:54px;background:#17375E;border:1.5px solid #38BDF8;border-radius:12px;padding:22px 26px;display:grid;grid-template-columns:1fr 1fr;gap:20px;font-size:16px;line-height:1.75;">
    <div>
      <div><strong>Học viên thực hiện:</strong> Phan Hoàng Khải</div>
      <div><strong>Mã học viên:</strong> 2531308 (Khóa 2025–2027 / KMT25A)</div>
      <div><strong>QĐ giao đề tài:</strong> 1174/QĐ-ĐHCNKT (18/03/2026)</div>
    </div>
    <div>
      <div><strong>Giảng viên hướng dẫn:</strong> TS. Bùi Mạnh Quân</div>
      <div><strong>Đợt bảo vệ:</strong> Đợt 4 năm 2026</div>
      <div><strong>Thời gian:</strong> 08:00 Thứ Ba, 22/12/2026</div>
    </div>
  </div>
</div>

<!-- SLIDE 2 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("1. Bối cảnh: HMER đòi hỏi hiểu cấu trúc không gian 2D, không chỉ nhận dạng ký tự", "Chuyển đổi ảnh biểu thức viết tay 2D sang chuỗi LaTeX tuyến tính 1D có cấu trúc lồng nhau", "2 / 15")}
  <div style="display:grid;grid-template-columns:1fr 40px 1fr 40px 1fr;align-items:center;margin-top:18px;">
    <div class="card" style="border-color:#1D6FA5;text-align:center;height:185px;display:flex;flex-direction:column;justify-content:center;">
      <div style="font-weight:700;color:#1D6FA5;font-size:14px;">1. Ảnh biểu thức viết tay (2D)</div>
      <div style="font-size:28px;font-weight:700;margin:14px 0;">xᵢ² / (√aᵢ + b)</div>
      <div style="font-size:12.5px;color:#64748B;">Ảnh xám raster 1 kênh</div>
    </div>
    <div style="text-align:center;font-size:28px;font-weight:700;color:#D97706;">→</div>
    <div class="card soft-blue" style="text-align:center;height:185px;display:flex;flex-direction:column;justify-content:center;">
      <div style="font-weight:700;color:#0F294A;font-size:14px;">2. Mô hình CNN–GNN–Transformer</div>
      <div style="font-size:14px;line-height:1.6;margin-top:10px;">• Đặc trưng thị giác nét viết<br/>• Quan hệ không gian 2D<br/>• Ngữ pháp chuỗi LaTeX</div>
    </div>
    <div style="text-align:center;font-size:28px;font-weight:700;color:#D97706;">→</div>
    <div class="card soft-green" style="text-align:center;height:185px;display:flex;flex-direction:column;justify-content:center;">
      <div style="font-weight:700;color:#15803D;font-size:14px;">3. Chuỗi cấu trúc LaTeX (1D)</div>
      <div class="mono" style="font-size:17px;color:#0F294A;margin:14px 0;white-space:nowrap;">\\frac{{x_i^2}}{{\\sqrt{{a_i}} + b}}</div>
      <div style="font-size:12.5px;color:#15803D;">Đúng ngoặc &#123; &#125;, đúng phạm vi √aᵢ</div>
    </div>
  </div>
  <div class="card" style="margin-top:18px;">
    <div style="font-size:16px;font-weight:700;color:#0F294A;margin-bottom:8px;">Ba thách thức cốt lõi của bài toán HMER ngoại tuyến</div>
    <ul>
      <li><strong>Biến thiên nét viết tay:</strong> Cùng một ký hiệu nhưng kích thước, độ nghiêng, nét nối và khoảng cách giữa các người viết rất khác nhau.</li>
      <li><strong>Quan hệ không gian 2D đa hướng:</strong> Phân số (trên/dưới), chỉ số trên/dưới, căn thức, tích phân tạo cây cấu trúc lồng nhau phức tạp.</li>
      <li><strong>Độ nhạy cao với lỗi cấu trúc:</strong> Chỉ cần thiếu một dấu ngoặc nhọn hay sai một token là sai toàn bộ biểu thức (ExpRate = 0%).</li>
    </ul>
  </div>
  {_slide_footer("2 / 15")}
</div>

<!-- SLIDE 3 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("2. Khoảng trống nghiên cứu: Dung hòa giữa học ngầm và nhãn ký hiệu", "Định vị hướng Feature-Grid GAT so với CNN–Transformer thuần và Symbol Graph (GETD, GRN)", "3 / 15")}
  <table>
    <thead>
      <tr><th style="width:18%;">Tiêu chí so sánh</th><th style="width:27%;">CNN–Transformer (WAP, BTTR, CoMER)</th><th style="width:27%;">Symbol Layout Graph (Peng 2021, GRN, GETD)</th><th style="width:28%;">Feature-Grid GAT (Hướng đề xuất)</th></tr>
    </thead>
    <tbody>
      <tr><td>Điểm mạnh chính</td><td>Pipeline ảnh–chuỗi đơn giản, end-to-end, mạnh về đặc trưng cục bộ.</td><td>Biểu diễn quan hệ không gian giữa các ký hiệu tường minh.</td><td style="background:#EFF6FF;">Truyền tin GAT trực tiếp trên lưới đặc trưng; vẫn giữ end-to-end.</td></tr>
      <tr><td>Hạn chế / Đánh đổi</td><td>Quan hệ không gian chỉ học ngầm qua kernel tích chập và attention.</td><td>Phụ thuộc bộ phát hiện / phân đoạn ký hiệu; dễ tích tụ lỗi detector.</td><td style="background:#EFF6FF;">Nút là ô feature map (không phải ký hiệu); phụ thuộc vị trí PE &amp; độ sâu.</td></tr>
      <tr><td>Nhãn phụ yêu cầu</td><td>Không (chỉ cần ảnh + chuỗi LaTeX).</td><td>Cần bounding box hoặc nhãn quan hệ ký hiệu.</td><td style="background:#EFF6FF;font-weight:700;color:#15803D;">Không (tạo đồ thị trực tiếp từ feature map DenseNet).</td></tr>
    </tbody>
  </table>
  <div class="card soft-amber" style="margin-top:20px;font-size:14.5px;line-height:1.55;">
    <strong>Định vị Novelty trung thực:</strong> Đề án kế thừa khung TAMER (AAAI 2025) và kiểm chứng việc tích hợp <strong>Feature-Grid GAT</strong> cùng thứ tự đặt Positional Encoding — không tuyên bố thay thế Symbol Graph hay phát minh GNN đầu tiên cho HMER.
  </div>
  {_slide_footer("3 / 15")}
</div>

<!-- SLIDE 4 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("3. Mục tiêu nghiên cứu & Câu hỏi thực nghiệm", "Xây dựng và đánh giá có kiểm soát pipeline DenseNet – Grid Graph/GAT – 2D PE – Transformer Decoder", "4 / 15")}
  <div class="grid2" style="margin-top:20px;">
    <div class="card"><div style="font-size:17px;font-weight:700;color:#1D6FA5;">01. Thiết lập Grid Graph không nhãn phụ</div><p style="font-size:14.5px;">Biến feature map DenseNet thành đồ thị lưới 8 hướng kèm self-loop, xử lý mask padding đồng bộ mà không cần bounding box.</p></div>
    <div class="card"><div style="font-size:17px;font-weight:700;color:#0F294A;">02. Đối chứng vị trí PE &amp; biến thể GAT</div><p style="font-size:14.5px;">Kiểm chứng RQ1–RQ4 qua 5 cấu hình M1–M5: bật/tắt GAT, đặt PE trước hay sau GAT, relative position bias và scale-up.</p></div>
    <div class="card"><div style="font-size:17px;font-weight:700;color:#0D9488;">03. Đánh giá đa chiều ExpRate &amp; MED</div><p style="font-size:14.5px;">Đo lường đồng thời ExpRate (khớp 100%), ExpRate ≤ 1, ≤ 2 và Mean Edit Distance trên CROHME 2014, 2016, 2019.</p></div>
    <div class="card"><div style="font-size:17px;font-weight:700;color:#D97706;">04. Thiết lập hồ sơ Provenance minh bạch</div><p style="font-size:14.5px;">Đóng băng mã commit, Run ID (W&amp;B/MLflow), checkpoint và file dự đoán JSON; báo cáo trung thực cả negative results.</p></div>
  </div>
  {_slide_footer("4 / 15")}
</div>

<!-- SLIDE 5 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("4. Dữ liệu thực nghiệm CROHME (12.168 mẫu) & Phạm vi đề án", "Ảnh raster ngoại tuyến 1 kênh; minh bạch phạm vi nút đồ thị và vai trò tập CROHME 2014", "5 / 15")}
  <div class="grid2" style="grid-template-columns:1fr 1.12fr;">
    <div class="card">
      <div style="font-size:16px;font-weight:700;color:#0F294A;margin-bottom:8px;">Phân bố các split CROHME (12.168 mẫu)</div>
      {donut_svg}
    </div>
    <div style="display:flex;flex-direction:column;gap:12px;">
      <div class="card soft-blue"><strong style="color:#0F294A;">Phạm vi đầu vào &amp; biểu diễn</strong><div style="margin-top:6px;font-size:13.5px;">Chỉ xử lý ảnh raster ngoại tuyến (ảnh nền đen nét trắng trong <code>images.pkl</code>); không dùng nét bút theo thời gian (online) hay bộ giải CAS.</div></div>
      <div class="card"><strong style="color:#0F294A;">Bản chất nút đồ thị &amp; tiền xử lý</strong><div style="margin-top:6px;font-size:13.5px;">Mỗi nút là một ô trường tiếp nhận của DenseNet (không phải 1 ký hiệu). <code>ScaleToLimitRange</code> giữ ảnh 16–1024 × 16–256; tắt <code>scale_aug</code>; từ điển <code>vocab_size = 113</code>.</div></div>
      <div class="card soft-amber"><strong style="color:#B45309;">Minh bạch vai trò CROHME 2014</strong><div style="margin-top:6px;font-size:13.5px;">Kế thừa <code>HMEDatamodule</code> từ mã nguồn gốc: <code>test_folder="2014"</code> được dùng làm cả <code>val_dataset</code> (chọn checkpoint) và <code>test_dataset</code>. Hai tập 2016 &amp; 2019 hoàn toàn độc lập.</div></div>
    </div>
  </div>
  {_slide_footer("5 / 15")}
</div>

<!-- SLIDE 6 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("5. Kiến trúc tổng thể: CNN – Grid Graph / GAT – 2D PE – Transformer", "Pipeline end-to-end từ ảnh xám đến chuỗi LaTeX; điểm mấu chốt là đặt 2D Positional Encoding sau GAT", "6 / 15")}
  <div style="display:grid;grid-template-columns:1fr 24px 1fr 24px 1fr 24px 1fr 24px 1fr;align-items:center;margin-top:20px;">
    <div class="card" style="text-align:center;height:165px;"><strong style="color:#0F294A;">Ảnh xám I</strong><div style="margin-top:12px;font-size:12.5px;">B × 1 × H₀ × W₀<br/>+ padding mask</div></div>
    <div style="text-align:center;font-weight:700;font-size:20px;">→</div>
    <div class="card soft-blue" style="text-align:center;height:165px;"><strong style="color:#1D6FA5;">DenseNet</strong><div style="margin-top:10px;font-size:12.5px;">k=24, 3 blocks×16<br/>Conv-BN-ReLU-Drop<br/>Chiếu 1×1 → d=256</div></div>
    <div style="text-align:center;font-weight:700;font-size:20px;">→</div>
    <div class="card soft-amber" style="text-align:center;height:165px;"><strong style="color:#B45309;">Grid Graph &amp; GAT</strong><div style="margin-top:10px;font-size:12.5px;">N = H×W nút<br/>Kề 8 hướng + self<br/>+ Residual &amp; LN</div></div>
    <div style="text-align:center;font-weight:700;font-size:20px;">→</div>
    <div class="card soft-green" style="text-align:center;height:165px;"><strong style="color:#15803D;">2D PE</strong><div style="margin-top:10px;font-size:12.5px;">ImgPosEnc (sin/cos)<br/><strong>Cộng SAU GAT</strong><br/>+ LayerNorm</div></div>
    <div style="text-align:center;font-weight:700;font-size:20px;">→</div>
    <div class="card soft-blue" style="text-align:center;height:165px;"><strong style="color:#0F294A;">Transformer Decoder</strong><div style="margin-top:10px;font-size:12.5px;">3 lớp, 8 heads<br/>ARM 5×5 coverage<br/>Beam size = 10</div></div>
  </div>
  <div style="background:#0F294A;color:#FFFFFF;border-radius:10px;padding:14px 20px;margin-top:18px;display:flex;justify-content:space-between;align-items:center;">
    <span style="color:#FDE68A;font-weight:700;font-size:15px;">Đầu ra chuỗi token LaTeX thuần nhất (từ điển 113):</span>
    <span class="mono" style="font-size:20px;">\int _ a ^ b x ^ 2 \, d x</span>
  </div>
  <div class="card" style="margin-top:16px;">
    <ul>
      <li><strong>Kế thừa chuẩn hóa từ TAMER/CoMER:</strong> Decoder giữ nguyên Cross-Coverage &amp; Self-Coverage (ARM 5×5), huấn luyện hai chiều và loss cấu trúc StructSim (hệ số 1:1).</li>
      <li><strong>M1 Baseline tắt khối GAT:</strong> Khi tắt GAT, feature map đi thẳng từ Conv 1×1 sang 2D PE rồi vào Transformer Decoder.</li>
    </ul>
  </div>
  {_slide_footer("6 / 15")}
</div>

<!-- SLIDE 7 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("6. Chi tiết Grid Graph 8 hướng và cơ chế Graph Attention (GAT)", "Ánh xạ feature map H × W thành N nút đồ thị; cập nhật đặc trưng theo lân cận và mask padding", "7 / 15")}
  <div class="grid2" style="grid-template-columns:1fr 1.15fr;">
    <div class="card">
      <div style="font-size:15px;font-weight:700;color:#0F294A;text-align:center;">Minh họa lưới đặc trưng 4 × 3 (12 nút)</div>
      {grid_svg}
      <div style="font-size:12.5px;color:#334155;margin-top:6px;">• Tâm (1,1) kết nối 8 lân cận hợp lệ + 1 self-loop.<br/>• Cạnh tới ô Padding (mask=1) bị gán 0; giữ self-loop để tránh NaN ở Softmax.</div>
    </div>
    <div class="card">
      <div style="font-size:15.5px;font-weight:700;color:#0F294A;margin-bottom:8px;">Chi tiết cài đặt trong <code>encoder.py</code> &amp; <code>gat.py</code></div>
      <ul>
        <li><strong>Ánh xạ chỉ số nút:</strong> Vị trí (r, c) trên lưới H×W ánh xạ thành i = r·W + c (N = H·W).</li>
        <li><strong>Residual + LayerNorm:</strong> X_G = LayerNorm(X + GAT(X, A)), giữ luồng gradient ổn định.</li>
        <li><strong>Vector attention dùng chung:</strong> <code>self.a</code> có shape (2·d_k, 1) dùng chung giữa các head; tính bằng e1 + e2 để tránh nối tensor.</li>
        <li><strong>Relative Position Bias (M4/M5):</strong> Bảng B ∈ R^(K×9) mã hóa 9 hướng (Δr, Δc) ∈ &#123;-1,0,+1&#125;², cộng vào raw score TRƯỚC LeakyReLU(0.2).</li>
        <li><strong>Độ phức tạp bộ nhớ:</strong> Do vật hóa ma trận kề N×N và attention dày trước khi mask, chi phí là O(BN²) + O(BKN²).</li>
      </ul>
    </div>
  </div>
  {_slide_footer("7 / 15")}
</div>

<!-- SLIDE 8 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("7. Thiết kế 5 cấu hình đối chứng M1–M5", "Khảo sát có hệ thống từ Baseline M1 đến PE-order (M2–M3) và Coordinate-Aware GAT (M4–M5)", "8 / 15")}
  <table>
    <thead>
      <tr><th>Mã</th><th>Thư mục / Vai trò</th><th>Mô-đun đồ thị</th><th>Lớp / Head</th><th>Vị trí 2D PE</th><th>Relative Bias &amp; Dropout</th></tr>
    </thead>
    <tbody>
      <tr><td>M1</td><td><code>1_Baseline</code> (Mốc đối chứng)</td><td>Không GAT</td><td>—</td><td>Sau DenseNet</td><td>Không</td></tr>
      <tr><td>M2</td><td><code>2_Naive_GNN_PE_Before</code> (Suy giảm)</td><td>GAT chuẩn</td><td>2 lớp / 8 head</td><td>TRƯỚC GAT</td><td>Không (dropout 0,1)</td></tr>
      <tr style="background:#EFF6FF;"><td>M3</td><td><strong><code>3_Corrected_GNN_PE_After</code> (Chính)</strong></td><td>GAT chuẩn</td><td>2 lớp / 8 head</td><td><strong>SAU GAT</strong></td><td>Không (dropout 0,1)</td></tr>
      <tr><td>M4</td><td><code>4_Coord_Aware_GAT_1L_4H</code> (Mở rộng)</td><td>Coord-Aware GAT</td><td>1 lớp / 4 head</td><td>SAU GAT</td><td>9 hướng (dropout 0,2)</td></tr>
      <tr><td>M5</td><td><code>5_Coord_Aware_GAT_2L_8H</code> (Negative result)</td><td>Coord-Aware GAT</td><td>2 lớp / 8 head</td><td>SAU GAT</td><td>9 hướng (dropout 0,2)</td></tr>
    </tbody>
  </table>
  <div class="grid2" style="margin-top:20px;">
    <div class="card soft-green"><strong style="color:#15803D;">Đối chứng sạch nhất: M2 ↔ M3</strong><p style="font-size:13.5px;margin-bottom:0;">Giữ nguyên 2L/8H và GAT chuẩn, chỉ đổi vị trí 2D PE từ trước GAT (M2) sang sau GAT (M3) — cho phép đánh giá trực tiếp tác động thứ tự PE.</p></div>
    <div class="card soft-amber"><strong style="color:#B45309;">Lưu ý nhiễu biến ở M3→M4 và M4→M5</strong><p style="font-size:13.5px;margin-bottom:0;">M3→M4 đổi đồng thời 4 yếu tố (bias, 2L→1L, 8H→4H, dropout 0,1→0,2); M4→M5 đổi cùng lúc lớp &amp; head. Chỉ kết luận ở cấp cấu hình.</p></div>
  </div>
  {_slide_footer("8 / 15")}
</div>

<!-- SLIDE 9 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("8. Giao thức huấn luyện & Hồ sơ kiểm toán (Provenance)", "Khóa tham số huấn luyện trên Kaggle 2×Tesla T4, suy luận beam search và lưu vết artifact JSON", "9 / 15")}
  <div class="grid4">
    <div class="card" style="padding:0;overflow:hidden;"><div style="background:#0F294A;color:#fff;padding:10px;text-align:center;font-weight:700;">1. Huấn luyện</div><div style="padding:14px;font-size:13.5px;line-height:1.6;text-align:center;">2 × NVIDIA Tesla T4<br/>Mixed Precision 16-bit<br/>100 epochs | Seed = 7<br/>Adadelta (lr = 1,0)</div></div>
    <div class="card" style="padding:0;overflow:hidden;"><div style="background:#0F294A;color:#fff;padding:10px;text-align:center;font-weight:700;">2. Dynamic Batch</div><div style="padding:14px;font-size:13.5px;line-height:1.6;text-align:center;">Sắp xếp theo diện tích<br/>max_size = 320.000<br/>≤ 8 ảnh/GPU (≤ 16 global)<br/>Bidirectional + StructSim</div></div>
    <div class="card" style="padding:0;overflow:hidden;"><div style="background:#0F294A;color:#fff;padding:10px;text-align:center;font-weight:700;">3. Checkpoint &amp; Beam</div><div style="padding:14px;font-size:13.5px;line-height:1.6;text-align:center;">ModelCheckpoint theo<br/>val_ExpRate (mỗi 2 epoch)<br/>Beam search: beam = 10<br/>max_len = 150, α = 1,0</div></div>
    <div class="card" style="padding:0;overflow:hidden;"><div style="background:#0F294A;color:#fff;padding:10px;text-align:center;font-weight:700;">4. Provenance</div><div style="padding:14px;font-size:13.5px;line-height:1.6;text-align:center;">M1: W&amp;B 8ivyzmlm<br/>M3: defiant-mole-974<br/>Commit, ckpt (.ckpt)<br/>pred_YYYY.json &amp; errors</div></div>
  </div>
  <div class="card soft-blue" style="margin-top:20px;">
    <strong style="color:#0F294A;font-size:15px;">Các chi tiết kỹ thuật đã kiểm toán đối chiếu mã nguồn</strong>
    <ul>
      <li><strong>LR Scheduler &amp; Early Stopping:</strong> <code>MultiStepLR</code> milestones [300, 350] &gt; <code>max_epochs=100</code> nên LR giữ 1,0 suốt 100 epoch; callback early stopping không bật (<code>early_stopping: false</code> là cờ beam search).</li>
      <li><strong>Profile Local vs Train:</strong> <code>config/crohme.yaml</code> nhánh <code>main</code> đặt <code>gpus: 1</code> cho local/demo; notebook Kaggle M1–M5 đặt <code>gpus: 2</code>.</li>
      <li><strong>Kiểm toán số liệu:</strong> Mọi bảng ExpRate và MED được tính lại trực tiếp từ <code>pred_YYYY.json</code> (3.332 mẫu test mỗi mô hình).</li>
    </ul>
  </div>
  {_slide_footer("9 / 15")}
</div>

<!-- SLIDE 10 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("9. Kết quả định lượng M1–M5: Baseline mạnh về ExpRate, GAT giảm MED", "Trung bình macro trên 3 tập CROHME (2014, 2016, 2019); M3 đứng đầu nhóm GAT về ExpRate", "10 / 15")}
  <div class="grid2">
    <div class="card"><div style="text-align:center;font-weight:700;color:#0F294A;">ExpRate trung bình macro (%) — Cao hơn tốt hơn ↑</div>{exp_svg}</div>
    <div class="card"><div style="text-align:center;font-weight:700;color:#0F294A;">Mean Edit Distance (MED) macro — Thấp hơn tốt hơn ↓</div>{med_svg}</div>
  </div>
  <div class="card soft-blue" style="margin-top:16px;">
    <ul>
      <li><strong>Theo từng năm CROHME:</strong> 2014: M1 dẫn đầu ExpRate (51,12%), M4 tốt nhất MED (1,98) | 2016: <strong>M3 đạt ExpRate cao nhất (50,74% vs M1 50,65%)</strong> | 2019: <strong>M3 dẫn đầu ExpRate ≤ 2 (77,98%) và MED (2,02)</strong>.</li>
      <li><strong>Kết luận thận trọng:</strong> M1 giữ ExpRate macro cao nhất (50,10%); M3 tốt nhất nhóm GAT theo ExpRate (49,17%); M4 đạt MED macro thấp nhất (2,06). Không có mô hình thắng tuyệt đối mọi chỉ số.</li>
    </ul>
  </div>
  {_slide_footer("10 / 15")}
</div>

<!-- SLIDE 11 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("10. Vị trí Positional Encoding quyết định hiệu quả (M2 vs M3) & Kết quả âm M5", "Đặt 2D PE sau GAT giúp tách tổng hợp thị giác khỏi tọa độ tuyệt đối, phục hồi +1,33 điểm phần trăm", "11 / 15")}
  <div class="grid2">
    <div class="card soft-red">
      <div style="font-size:16px;font-weight:700;color:#B91C1C;">M2: PE đặt TRƯỚC GAT — ExpRate 47,84% | MED 2,21</div>
      <div class="mono" style="margin:14px 0;padding:10px;background:#fff;border-radius:6px;text-align:center;">[Feature F] + [2D PE] → [GAT 2L/8H] → [Decoder]</div>
      <ul>
        <li><strong>Giả thuyết nhòe tọa độ (PE blurring):</strong> Message passing lấy tổng có trọng số giữa các nút làm thông tin vị trí tuyệt đối bị trộn lẫn.</li>
        <li><strong>Suy giảm so với M1:</strong> Giảm 2,26 điểm phần trăm ExpRate và tăng +0,11 MED.</li>
      </ul>
    </div>
    <div class="card soft-green">
      <div style="font-size:16px;font-weight:700;color:#15803D;">M3: PE đặt SAU GAT — ExpRate 49,17% | MED 2,14</div>
      <div class="mono" style="margin:14px 0;padding:10px;background:#fff;border-radius:6px;text-align:center;">[Feature F] → [GAT + LN] → + [2D PE] → [Decoder]</div>
      <ul>
        <li><strong>Tách bạch nội dung và tọa độ:</strong> GAT chỉ làm giàu đặc trưng thị giác; 2D PE được cộng sắc nét ngay trước Transformer Decoder.</li>
        <li><strong>Cải thiện sạch so với M2:</strong> Tăng <strong>+1,33 điểm phần trăm</strong> ExpRate và giảm 0,07 MED trong cùng 1 seed.</li>
      </ul>
    </div>
  </div>
  <div class="card soft-amber" style="margin-top:16px;">
    <strong style="color:#B45309;font-size:15px;">Kết quả âm (Negative Result) ở M5: Scale-up Coord-Aware 1L/4H → 2L/8H</strong>
    <p style="margin:6px 0 0;font-size:13.5px;">Từ M4 (48,98%, MED 2,06) sang M5 (43,35%, MED 2,65), ExpRate giảm 5,63 điểm phần trăm. <strong>Giả thuyết kỹ thuật:</strong> xếp chồng 2 lớp GAT có relative bias cộng trước LeakyReLU với 8 head dễ gây làm trơn đặc trưng quá mức (<em>over-smoothing</em>) hoặc khó tối ưu trong 100 epoch; cần ablation tách riêng lớp và head.</p>
  </div>
  {_slide_footer("11 / 15")}
</div>

<!-- SLIDE 12 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("11. Phân tích 625 mẫu lỗi của M3 trên CROHME 2019: Hơn một nửa sai nhẹ (d ≤ 2)", "Kiểm tra artifact errors_2019.json cho thấy M3 bảo toàn khung cấu trúc tốt dù chưa khớp 100%", "12 / 15")}
  <div class="grid2" style="grid-template-columns:1fr 1.12fr;">
    <div class="card">
      <div style="font-weight:700;color:#0F294A;font-size:15px;">Phân bố 625 mẫu sai của M3 trên CROHME 2019</div>
      {err_svg}
      <div class="card soft-blue" style="margin-top:8px;font-size:13.5px;">
        • <strong>Hơn một nửa số lỗi (57,8% = 361/625)</strong> chỉ lệch ≤ 2 edit.<br/>
        • MED tính riêng trên các mẫu sai: <strong>3,88</strong> (2019) &lt; 4,29 (2014) &lt; 4,45 (2016).
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:12px;">
      <div class="card">
        <strong style="color:#0F294A;font-size:15px;">3 nhóm lỗi định tính từ <code>errors_2019.json</code></strong>
        <ul>
          <li><strong>1. Nhầm ký hiệu gần nhau:</strong> Hoa/thường (F/f), g/y, m/n. Ví dụ thật: <code>\Delta A</code> vs <code>A A</code> (<code>edit = 1</code>); <code>\sqrt&#123;-H&#125;</code> vs <code>\sqrt&#123;-M&#125;</code> (<code>edit = 1</code>).</li>
          <li><strong>2. Lỗi quan hệ không gian:</strong> Thiếu/thừa chỉ số dưới, số mũ, dấu căn, ngoặc.</li>
          <li><strong>3. Lỗi lan truyền chuỗi dài:</strong> Sai 1 cấu trúc đầu kéo theo chuỗi dài phía sau.</li>
        </ul>
      </div>
      <div class="card soft-green" style="font-size:13.5px;">
        <strong>Ý nghĩa ứng dụng thực tế:</strong> Khi làm trợ lý nhập liệu LaTeX có người hậu kiểm, sửa 1 lỗi nhỏ (<code>edit = 1</code>) trên công thức giữ đúng cấu trúc nhanh hơn rất nhiều so với gõ lại từ đầu.
      </div>
    </div>
  </div>
  {_slide_footer("12 / 15")}
</div>

<!-- SLIDE 13 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("12. Tổng kết bốn đóng góp chính của đề án", "Đóng góp đồng thời ở góc độ kiến trúc tích hợp, bằng chứng đối chứng, đánh giá đa chiều và kiểm toán", "13 / 15")}
  <div class="grid2" style="margin-top:20px;">
    <div class="card" style="border-color:#1D6FA5;"><strong style="color:#1D6FA5;font-size:16px;">1. Kiến trúc Feature-Grid GAT</strong><p style="font-size:14px;">Tích hợp GAT vào feature map DenseNet trên lân cận 8 hướng, tối ưu end-to-end không cần bounding box hay nhãn SLG, kèm ứng dụng demo Expression Page Explorer.</p></div>
    <div class="card" style="border-color:#0D9488;"><strong style="color:#0D9488;font-size:16px;">2. Bằng chứng thứ tự PE (M2–M3)</strong><p style="font-size:14px;">Thiết kế đối chứng M2–M3 chỉ ra truyền tin trên đặc trưng thị giác trước khi cộng 2D PE giúp phục hồi +1,33 điểm phần trăm ExpRate so với đặt PE trước GAT.</p></div>
    <div class="card" style="border-color:#0F294A;"><strong style="color:#0F294A;font-size:16px;">3. Đánh giá đa metric &amp; Phân tích lỗi</strong><p style="font-size:14px;">Báo cáo song song ExpRate, ExpRate ≤ 1, ≤ 2 và MED trên 3 tập CROHME; giải thích sự khác biệt giữa Exact Match và độ lệch cấu trúc từ artifact lỗi.</p></div>
    <div class="card" style="border-color:#D97706;"><strong style="color:#D97706;font-size:16px;">4. Quy trình thực nghiệm minh bạch</strong><p style="font-size:14px;">Thiết lập hồ sơ dấu vết Provenance đầy đủ (commit, run ID, checkpoint, pred_*.json), tính lại toàn bộ số liệu và báo cáo trung thực cả negative results (M2, M5).</p></div>
  </div>
  {_slide_footer("13 / 15")}
</div>

<!-- SLIDE 14 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("13. Hạn chế của nghiên cứu (Công bố minh bạch)", "Tự đánh giá các giới hạn phương pháp luận để xác định đúng phạm vi kết luận của đề án", "14 / 15")}
  <div style="display:flex;flex-direction:column;gap:12px;margin-top:16px;">
    <div class="card" style="border-left:6px solid #B91C1C;"><strong style="color:#B91C1C;">Hạn chế 1 — Chỉ có một seed (seed = 7):</strong> Do giới hạn GPU trên Kaggle, mỗi cấu hình mới chạy 1 lần. Chênh lệch nhỏ 0,09 điểm % giữa M3 và M1 trên 2016 chưa có khoảng tin cậy và không khẳng định ý nghĩa thống kê.</div>
    <div class="card" style="border-left:6px solid #D97706;"><strong style="color:#B45309;">Hạn chế 2 — Nhiễu biến ở M4 và M5 (Confounding Variables):</strong> M3→M4 đổi đồng thời 4 yếu tố (bias, 2L→1L, 8H→4H, dropout 0,1→0,2); M4→M5 đổi cả lớp và head. Do đó chưa tách được tác động đơn lẻ của relative bias.</div>
    <div class="card" style="border-left:6px solid #1D6FA5;"><strong style="color:#1D6FA5;">Hạn chế 3 — Selection Bias trên tập CROHME 2014:</strong> Do kế thừa <code>HMEDatamodule</code> gán <code>test_folder="2014"</code> cho cả val và test, riêng tập 2014 có nguy cơ thiên lệch chọn checkpoint; hai tập 2016 và 2019 hoàn toàn độc lập.</div>
    <div class="card" style="border-left:6px solid #0F294A;"><strong style="color:#0F294A;">Hạn chế 4 — Chi phí O(N²) &amp; Thiếu gán nhãn lỗi định lượng:</strong> GAT hiện tại vật hóa tensor dày [B, K, N, N]; phân tích lỗi mới dừng ở thống kê khoảng cách edit và ví dụ định tính từ <code>errors_2019.json</code>.</div>
  </div>
  {_slide_footer("14 / 15")}
</div>

<!-- SLIDE 15 -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("14. Hướng phát triển: Ưu tiên độ tin cậy trước độ phức tạp mô hình", "Lộ trình 4 giai đoạn khắc phục triệt để các giới hạn thực nghiệm và tối ưu hiệu năng", "15 / 15")}
  <div class="grid4" style="margin-top:22px;">
    <div class="card" style="padding:0;overflow:hidden;border-color:#0F294A;"><div style="background:#0F294A;color:#fff;padding:12px;text-align:center;font-weight:700;">Giai đoạn 1</div><div style="padding:14px;"><div style="font-weight:700;color:#0F294A;margin-bottom:8px;">Giao thức &amp; Đa seed</div><div style="font-size:13.5px;">Tách validation độc lập từ 8.836 mẫu train; giữ nguyên test 2014/2016/2019; chạy ≥ 3–5 seed báo cáo mean ± SD.</div></div></div>
    <div class="card" style="padding:0;overflow:hidden;border-color:#1D6FA5;"><div style="background:#1D6FA5;color:#fff;padding:12px;text-align:center;font-weight:700;">Giai đoạn 2</div><div style="padding:14px;"><div style="font-weight:700;color:#0F294A;margin-bottom:8px;">Ablation một biến</div><div style="font-size:13.5px;">Giữ nguyên cấu hình M3 (2L/8H) hoặc 1L/4H, chỉ bật/tắt riêng relative bias để kiểm chứng nguyên nhân giảm MED.</div></div></div>
    <div class="card" style="padding:0;overflow:hidden;border-color:#0D9488;"><div style="background:#0D9488;color:#fff;padding:12px;text-align:center;font-weight:700;">Giai đoạn 3</div><div style="padding:14px;"><div style="font-weight:700;color:#0F294A;margin-bottom:8px;">Sparse GAT O(N)</div><div style="font-size:13.5px;">Chuyển sang sparse <code>edge_index</code> đưa bộ nhớ về tuyến tính; thử nghiệm top-K lân cận hoặc cạnh kết nối vùng xa.</div></div></div>
    <div class="card" style="padding:0;overflow:hidden;border-color:#D97706;"><div style="background:#D97706;color:#fff;padding:12px;text-align:center;font-weight:700;">Giai đoạn 4</div><div style="padding:14px;"><div style="font-weight:700;color:#0F294A;margin-bottom:8px;">Lỗi &amp; Hậu xử lý</div><div style="font-size:13.5px;">Gán nhãn lỗi định lượng (ký hiệu, cấu trúc, ngoặc); tích hợp loss nhạy cấu trúc và tối ưu hóa hậu xử lý cú pháp LaTeX.</div></div></div>
  </div>
  <div style="background:#0F294A;color:#fff;border-radius:10px;padding:18px 24px;margin-top:26px;text-align:center;">
    <div style="font-size:18px;font-weight:700;color:#FDE68A;">Phần trình bày đề án xin được khép lại — Kính mời Quý Thầy Cô đặt câu hỏi!</div>
    <div style="font-size:13.5px;margin-top:6px;">Sẵn sàng trình diễn Demo trực tiếp Expression Page Explorer (M3/M4 trên DataDemo/) hoặc mở mã nguồn đối chiếu.</div>
  </div>
  {_slide_footer("15 / 15")}
</div>

<!-- SLIDE 16 (Appendix Q&A) -->
<div class="slide">
  <div class="topbar"></div>
  {_slide_header("Phụ lục Q&A: Giải đáp nhanh các câu hỏi trọng tâm từ Hội đồng", "Slide phụ lục dự phòng khi trả lời phản biện — khớp hoàn toàn DeAn.pdf & RESULTS_FREEZE.md", "Phụ lục")}
  <div style="display:flex;flex-direction:column;gap:12px;margin-top:14px;">
    <div class="card"><strong style="color:#0F294A;">Q1. Tại sao M3 không thắng M1 về ExpRate trung bình?</strong><div style="font-size:13px;margin-top:4px;">M1 kế thừa trọn vẹn TAMER (50,10%). GAT truyền tin cục bộ trên lưới giúp M3 phục hồi +1,33 đpt so với M2, vượt M1 trên 2016 (50,74%) và giảm MED trên tập 2019 (2,02 vs 2,14), còn M4 đạt MED macro thấp nhất (2,06 vs 2,10). Tuy nhiên M3 MED macro (2,14) vẫn cao hơn M1 (2,10) và phụ thuộc xa vẫn dựa vào cross-attention.</div></div>
    <div class="card"><strong style="color:#0F294A;">Q2. Dùng 2014 làm val/test có làm mất giá trị kết quả?</strong><div style="font-size:13px;margin-top:4px;">Có nguy cơ selection bias trên riêng tập 2014 (kế thừa từ HMEDatamodule gốc). Tuy nhiên, CROHME 2016 (1.147 mẫu) và CROHME 2019 (1.199 mẫu) hoàn toàn không tham gia chọn checkpoint nên vẫn phản ánh đánh giá độc lập.</div></div>
    <div class="card"><strong style="color:#0F294A;">Q3. Có quy kết M4 giảm MED nhờ Relative Bias không?</strong><div style="font-size:13px;margin-top:4px;">Không quy kết nhân quả đơn lẻ vì M3→M4 đổi đồng thời 4 yếu tố (relative bias, 2L→1L, 8H→4H, dropout 0,2). Đề án chỉ ghi nhận đây là kết quả ở cấp cấu hình và đề xuất ablation 1 biến ở hướng phát triển.</div></div>
    <div class="card"><strong style="color:#0F294A;">Q4. Vì sao coi trọng MED và ExpRate ≤ 2 ngang ExpRate?</strong><div style="font-size:13px;margin-top:4px;">ExpRate tính nhị phân (sai 1 token = 0 điểm). Trong trợ lý nhập liệu có người hậu kiểm, sửa 1 lỗi nhỏ (<code>edit = 1</code>) trên công thức giữ đúng cấu trúc nhanh hơn nhiều so với gõ lại từ đầu; gần 77% mẫu nằm trong ngưỡng ≤ 2 edit.</div></div>
  </div>
  {_slide_footer("Phụ lục Q&A")}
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
  .banner { background: #0F294A; color: #FFFFFF; padding: 8px 12px; border-radius: 6px; margin-bottom: 8px; }
  .banner h1 { margin: 0; font-size: 12.5pt; color: #FDE68A; }
  .banner .meta { margin-top: 3px; font-size: 8.6pt; color: #E2E8F0; }
  h2 { font-size: 10.5pt; color: #0F294A; border-bottom: 1.5px solid #1D6FA5; padding-bottom: 2px; margin: 9px 0 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 8.5pt; margin-bottom: 7px; }
  th, td { border: 1px solid #CBD5E1; padding: 4px 5px; text-align: center; }
  th { background: #0F294A; color: #FFFFFF; }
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
      <li>MED tính riêng trên các mẫu sai: <strong>3,88</strong> (2019) &lt; 4,29 (2014) &lt; 4,45 (2016). Ví dụ thật: <code>\Delta A</code> vs <code>A A</code> (<code>edit = 1</code>); <code>\sqrt{-H}</code> vs <code>\sqrt{-M}</code> (<code>edit = 1</code>).</li>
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
    """Convert structured markdown documents in HanhTrangBaoVe into clean print HTML."""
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
  .doc-header {{ background: #0F294A; color: #FFFFFF; padding: 12px 16px; border-radius: 8px; margin-bottom: 14px; }}
  .doc-header h1 {{ margin: 0; font-size: 14pt; color: #FDE68A; border: none; padding: 0; }}
  .doc-header p {{ margin: 4px 0 0; font-size: 9pt; color: #E2E8F0; }}
  .page-break {{ page-break-before: always; break-before: page; }}
  h1 {{ font-size: 13.5pt; color: #0F294A; border-bottom: 2px solid #0F294A; padding-bottom: 4px; margin: 14px 0 8px; }}
  h2 {{ font-size: 11.5pt; color: #1D6FA5; border-bottom: 1px solid #CBD5E1; padding-bottom: 3px; margin: 14px 0 6px; page-break-after: avoid; }}
  h3 {{ font-size: 10.3pt; color: #0F294A; margin: 10px 0 4px; page-break-after: avoid; }}
  p {{ margin: 5px 0; }}
  ul, ol {{ margin: 4px 0 8px; padding-left: 18px; }}
  li {{ margin-bottom: 4px; }}
  blockquote {{ margin: 6px 0; padding: 7px 11px; background: #EFF6FF; border-left: 4px solid #1D6FA5; border-radius: 0 6px 6px 0; }}
  pre {{ background: #0F172A; color: #F8FAFC; padding: 8px 10px; border-radius: 6px; font-family: "Courier New", monospace; font-size: 8.5pt; overflow-x: auto; white-space: pre-wrap; }}
  code {{ font-family: "Courier New", monospace; font-size: 8.8pt; background: #E2E8F0; padding: 1px 4px; border-radius: 3px; color: #0F294A; }}
  pre code {{ background: transparent; color: #F8FAFC; padding: 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 8.8pt; margin: 8px 0 10px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 5px 7px; text-align: left; vertical-align: top; }}
  th {{ background: #0F294A; color: #FFFFFF; }}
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
