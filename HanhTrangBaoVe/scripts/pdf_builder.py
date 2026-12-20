"""Builders for the 25-slide (+1 Q&A) presentation PDF and print-ready A4 handbooks via headless Chrome."""

from __future__ import annotations

import html
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
ASSETS_DIR = Path(__file__).resolve().parents[1] / "Slide_Trinh_Chieu" / "assets"


def _asset_uri(name: str) -> str:
    return (ASSETS_DIR / name).as_uri()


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
        <span class="stag">{tag}</span>
        <h2>{title}</h2>
      </div>
      <div class="sub">{subtitle}</div>
    </div>
    """


def _footer(label: str) -> str:
    return f"""
    <div class="sf">
      <span>Phan Hoàng Khải (2531308) &nbsp;|&nbsp; Đề án Thạc sĩ KHMT — HCMUTE 2026 &nbsp;|&nbsp; CNN–GNN cho HMER</span>
      <strong>{label}</strong>
    </div>
    """


def _divider(part_no: str, title_html: str, subtitle: str, bullets_html: str, num: int) -> str:
    return f"""
    <div class="slide divider">
      <div class="accent-bar"></div>
      <div class="div-left">
        <div class="div-kicker">PHẦN {part_no} &nbsp;|&nbsp; BẢO VỆ ĐỀ ÁN THẠC SĨ</div>
        <h1>{title_html}</h1>
        <p>{subtitle}</p>
      </div>
      <div class="div-right">
        <div class="big-no">{part_no}</div>
        <div class="div-bullets">{bullets_html}</div>
      </div>
      <div class="div-pg">{num} / 25</div>
    </div>
    """


def build_presentation_pdf(pdf_path: Path) -> None:
    u = _asset_uri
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
  .sh {{ padding-top: 0.19in; padding-bottom: 0.08in; border-bottom: 1.5px solid #CBD5E1; }}
  .tag-row {{ display: flex; align-items: center; gap: 12px; }}
  .stag {{
    background: #EFF6FF; color: #1D6FA5; border: 1px solid #1D6FA5;
    padding: 3px 10px; border-radius: 999px; font-size: 10px; font-weight: 800; white-space: nowrap;
  }}
  .sh h2 {{ margin: 0; font-size: 21px; color: #0B1F3A; line-height: 1.2; }}
  .sh .sub {{ margin-top: 4px; font-size: 12px; color: #64748B; }}
  .sf {{
    position: absolute; left: 0.50in; right: 0.50in; bottom: 0.13in;
    border-top: 1px solid #CBD5E1; padding-top: 5px;
    display: flex; justify-content: space-between; font-size: 10px; color: #64748B;
  }}
  .sf strong {{ color: #0B1F3A; }}
  .pic-frame {{
    background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden; padding: 4px; margin-top: 10px;
  }}
  .pic-frame img {{ max-width: 100%; max-height: 100%; object-fit: contain; display: block; }}
  .card {{ background: #FFFFFF; border: 1.2px solid #CBD5E1; border-radius: 10px; padding: 11px 14px; }}
  .soft-blue {{ background: #EFF6FF; border-color: #1D6FA5; }}
  .soft-amber {{ background: #FFFBEB; border-color: #D97706; }}
  .soft-green {{ background: #F0FDF4; border-color: #15803D; }}
  .soft-red {{ background: #FEF2F2; border-color: #B91C1C; }}
  .navy-bar {{ background: #0B1F3A; color: #FDE68A; border-radius: 10px; padding: 11px 16px; text-align: center; font-weight: 700; font-size: 13.5px; margin-top: 10px; }}
  .chips3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 10px; }}
  .kpi4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 12px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 12px; }}
  .agenda5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin-top: 26px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 12px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 7px 9px; text-align: center; }}
  th {{ background: #0B1F3A; color: #FFFFFF; }}
  td:first-child, th:first-child {{ text-align: left; font-weight: 700; }}
  tr.hl td {{ background: #EFF6FF; font-weight: 700; }}
  ul {{ margin: 5px 0 0; padding-left: 17px; }}
  li {{ margin-bottom: 5px; font-size: 12.2px; line-height: 1.4; }}
  .mono {{ font-family: "Courier New", monospace; }}
  /* Hero Cover / Closing */
  .hero {{ background: #0B1F3A; color: #FFFFFF; padding: 0; }}
  .hero .bg {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }}
  .hero .content {{ position: relative; z-index: 2; padding: 0.55in 0.72in; width: 8.6in; }}
  .logo-wrap {{ display: flex; align-items: center; gap: 14px; }}
  .logo-circle {{ width: 0.86in; height: 0.86in; border-radius: 50%; background: #FFFFFF; border: 2px solid #38BDF8; display: flex; align-items: center; justify-content: center; padding: 5px; }}
  .logo-circle img {{ width: 100%; height: 100%; object-fit: contain; }}
  .meta-box {{ margin-top: 34px; background: rgba(21,50,91,0.92); border: 1.5px solid #38BDF8; border-radius: 12px; padding: 16px 22px; display: grid; grid-template-columns: 1fr 1fr; gap: 14px; font-size: 14px; line-height: 1.65; }}
  /* Divider */
  .divider {{ background: #0B1F3A; color: #FFFFFF; padding: 0; display: flex; align-items: center; justify-content: space-between; }}
  .div-left {{ padding-left: 0.90in; width: 7.9in; }}
  .div-kicker {{ font-size: 13px; font-weight: 800; color: #FDE68A; letter-spacing: 0.5px; }}
  .div-left h1 {{ margin: 14px 0; font-size: 38px; line-height: 1.22; }}
  .div-left p {{ font-size: 16.5px; color: #CBD5E1; line-height: 1.5; }}
  .div-right {{ width: 3.85in; height: 4.75in; margin-right: 0.65in; background: #15325B; border: 1.5px solid #38BDF8; border-radius: 16px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; padding: 24px; }}
  .big-no {{ font-size: 102px; font-weight: 800; color: #25639B; line-height: 1; }}
  .div-bullets {{ margin-top: 18px; font-size: 14.5px; color: #E2E8F0; line-height: 1.8; }}
  .div-pg {{ position: absolute; right: 0.50in; bottom: 0.22in; font-size: 11px; color: #94A3B8; font-weight: 700; }}
</style>
</head>
<body>

<!-- SLIDE 1: Hero Cover -->
<div class="slide hero">
  <img class="bg" src="{u('img_01_cover_bg.jpg')}" />
  <div class="accent-bar"></div>
  <div class="content">
    <div class="logo-wrap">
      <div class="logo-circle"><img src="{u('logo_hcmute.png')}" /></div>
      <div>
        <div style="font-size:14.5px;font-weight:800;color:#BAE6FD;">TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH (HCMUTE)</div>
        <div style="font-size:12px;font-weight:700;color:#FDE68A;margin-top:4px;">VIỆN SAU ĐẠI HỌC &nbsp;•&nbsp; NGÀNH KHOA HỌC MÁY TÍNH (8480101)</div>
      </div>
    </div>
    <h1 style="margin:48px 0 12px;font-size:33px;line-height:1.25;">NGHIÊN CỨU MÔ HÌNH LAI<br/>CNN–GNN TRONG NHẬN DẠNG<br/>BIỂU THỨC TOÁN HỌC VIẾT TAY</h1>
    <div style="font-size:15px;color:#CBD5E1;">Research on a Hybrid CNN-GNN Model for Handwritten Mathematical Expression Recognition</div>
    <div class="meta-box">
      <div><strong>Học viên:</strong> Phan Hoàng Khải<br/><strong>Mã HV:</strong> 2531308 (KMT25A)<br/><strong>QĐ giao đề tài:</strong> 1174/QĐ-ĐHCNKT</div>
      <div><strong>GVHD:</strong> TS. Bùi Mạnh Quân<br/><strong>Đợt bảo vệ:</strong> Đợt 4 / 2026<br/><strong>Ngày:</strong> 08:00 Thứ Ba, 22/12/2026</div>
    </div>
  </div>
</div>

<!-- SLIDE 2: Visual Agenda -->
<div class="slide">
  <div class="topbar"></div>
  {_header("CẤU TRÚC TRÌNH BÀY", "Lộ trình trình bày (12 phút — 25 slide trực quan)", "Tách mạch rõ ràng: Bối cảnh → Kiến trúc CNN–GAT → Giao thức → Thực nghiệm & Demo → Kết luận")}
  <div class="agenda5">
    <div class="card" style="padding:0;overflow:hidden;border-color:#1D6FA5;height:3.75in;">
      <div style="background:#1D6FA5;color:#fff;font-size:34px;font-weight:800;text-align:center;padding:20px 0;">01</div>
      <div style="padding:14px;text-align:center;">
        <div style="font-size:17px;font-weight:800;color:#0B1F3A;">Bối cảnh &amp;<br/>Mục tiêu</div>
        <div style="margin:12px auto;padding:6px 10px;background:#F1F5F9;border-radius:8px;font-size:11.5px;font-weight:700;color:#1D6FA5;">Slide 3–6 (~1m45s)</div>
        <div style="font-size:12.5px;line-height:1.5;">HMER 2D→1D, Symbol Graph vs Grid GAT, câu hỏi RQ1–RQ4</div>
      </div>
    </div>
    <div class="card" style="padding:0;overflow:hidden;border-color:#0B1F3A;height:3.75in;">
      <div style="background:#0B1F3A;color:#fff;font-size:34px;font-weight:800;text-align:center;padding:20px 0;">02</div>
      <div style="padding:14px;text-align:center;">
        <div style="font-size:17px;font-weight:800;color:#0B1F3A;">Phương pháp<br/>CNN–GAT</div>
        <div style="margin:12px auto;padding:6px 10px;background:#F1F5F9;border-radius:8px;font-size:11.5px;font-weight:700;color:#0B1F3A;">Slide 7–13 (~3m30s)</div>
        <div style="font-size:12.5px;line-height:1.5;">Pipeline 5 khối, DenseNet, Grid 8 hướng, PE sau GAT, ARM</div>
      </div>
    </div>
    <div class="card" style="padding:0;overflow:hidden;border-color:#0D9488;height:3.75in;">
      <div style="background:#0D9488;color:#fff;font-size:34px;font-weight:800;text-align:center;padding:20px 0;">03</div>
      <div style="padding:14px;text-align:center;">
        <div style="font-size:17px;font-weight:800;color:#0B1F3A;">Dữ liệu &amp;<br/>Giao thức</div>
        <div style="margin:12px auto;padding:6px 10px;background:#F1F5F9;border-radius:8px;font-size:11.5px;font-weight:700;color:#0D9488;">Slide 14–16 (~1m20s)</div>
        <div style="font-size:12.5px;line-height:1.5;">CROHME 12.168 mẫu thật, 5 cấu hình M1–M5, 2×T4, Provenance</div>
      </div>
    </div>
    <div class="card" style="padding:0;overflow:hidden;border-color:#D97706;height:3.75in;">
      <div style="background:#D97706;color:#fff;font-size:34px;font-weight:800;text-align:center;padding:20px 0;">04</div>
      <div style="padding:14px;text-align:center;">
        <div style="font-size:17px;font-weight:800;color:#0B1F3A;">Kết quả,<br/>Lỗi &amp; Demo</div>
        <div style="margin:12px auto;padding:6px 10px;background:#F1F5F9;border-radius:8px;font-size:11.5px;font-weight:700;color:#D97706;">Slide 17–23 (~4m00s)</div>
        <div style="font-size:12.5px;line-height:1.5;">ExpRate, MED, Waterfall, Gallery thắng/lỗi thật &amp; App Demo</div>
      </div>
    </div>
    <div class="card" style="padding:0;overflow:hidden;border-color:#15803D;height:3.75in;">
      <div style="background:#15803D;color:#fff;font-size:34px;font-weight:800;text-align:center;padding:20px 0;">05</div>
      <div style="padding:14px;text-align:center;">
        <div style="font-size:17px;font-weight:800;color:#0B1F3A;">Kết luận &amp;<br/>Hướng tới</div>
        <div style="margin:12px auto;padding:6px 10px;background:#F1F5F9;border-radius:8px;font-size:11.5px;font-weight:700;color:#15803D;">Slide 24–25 (~1m15s)</div>
        <div style="font-size:12.5px;line-height:1.5;">4 đóng góp, 4 hạn chế, lộ trình Sparse GAT O(N) &amp; Q&amp;A</div>
      </div>
    </div>
  </div>
  <div class="navy-bar" style="margin-top:26px;">Tổng thời lượng chuẩn: <strong>12 phút 00 giây</strong> (Slide 1–25) &nbsp;|&nbsp; Bản rút gọn: 8 phút &nbsp;|&nbsp; Slide 26 (ẩn) dự phòng số liệu chi tiết cho Hội đồng</div>
  {_footer("2 / 25")}
</div>

<!-- SLIDE 3 -->
{_divider("01", "Bối cảnh,<br/>Khoảng trống &amp;<br/>Mục tiêu nghiên cứu", "Vì sao HMER khó hơn OCR thường và tại sao khảo sát Feature-Grid GAT?", "• Thách thức 2D → 1D<br/>• Symbol Graph vs Grid<br/>• Mục tiêu &amp; RQ1–RQ4<br/>• Phạm vi đề án", 3)}

<!-- SLIDE 4 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 01 • BỐI CẢNH", "HMER phải hiểu cấu trúc không gian 2D, không chỉ nhận dạng ký tự", "Một token sai hoặc mất dấu ngoặc nhọn làm sụp đổ ngữ nghĩa cả công thức (ExpRate = 0%)")}
  <div class="pic-frame" style="height:4.82in;"><img src="{u('ann_02_hmer_2d_to_1d.png')}" /></div>
  <div class="chips3">
    <div class="card" style="border-color:#1D6FA5;"><strong style="color:#1D6FA5;">Biến thiên nét viết</strong><div style="font-size:11.5px;margin-top:3px;">Kích thước, độ nghiêng, khoảng cách ký hiệu rất đa dạng.</div></div>
    <div class="card" style="border-color:#0D9488;"><strong style="color:#0D9488;">Quan hệ lồng ghép 2D</strong><div style="font-size:11.5px;margin-top:3px;">Phân số, chỉ số trên/dưới, căn thức, tích phân tạo cây cấu trúc sâu.</div></div>
    <div class="card" style="border-color:#D97706;"><strong style="color:#D97706;">Đánh giá khắt khe</strong><div style="font-size:11.5px;margin-top:3px;">ExpRate đòi hỏi khớp 100% chuỗi token LaTeX — cần đo thêm MED.</div></div>
  </div>
  {_footer("4 / 25")}
</div>

<!-- SLIDE 5 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 01 • KHOẢNG TRỐNG", "Symbol Layout Graph vs Feature-Grid Graph (Hướng đề xuất)", "Dung hòa giữa CNN–Transformer học ngầm và Symbol Graph phụ thuộc nhãn bounding box")}
  <div class="pic-frame" style="height:4.78in;"><img src="{u('ann_03_grid_vs_symbol.png')}" /></div>
  <div class="card soft-amber" style="margin-top:10px;font-size:12.5px;line-height:1.45;">
    <strong>Định vị Novelty trung thực (Chương 2, mục 2.4):</strong> Đề án kế thừa khung TAMER (AAAI 2025) và khảo sát cách tích hợp Feature-Grid GAT + vị trí 2D PE — không tuyên bố thay thế Symbol Graph (Peng 2021, GRN, GETD) hay là công trình GNN đầu tiên cho HMER.
  </div>
  {_footer("5 / 25")}
</div>

<!-- SLIDE 6 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 01 • MỤC TIÊU", "Bốn câu hỏi nghiên cứu (RQ1–RQ4) & Phạm vi đề án", "Ánh xạ chặt chẽ từng câu hỏi nghiên cứu tới đối chứng thực nghiệm M1–M5 và bằng chứng")}
  <div style="display:grid;grid-template-columns:2.1fr 1fr;gap:16px;margin-top:14px;">
    <table style="margin-top:0;height:4.4in;">
      <thead><tr><th>Câu hỏi nghiên cứu</th><th>Đối chứng</th><th>Metric chính</th><th>Ghi chú thiết kế</th></tr></thead>
      <tbody>
        <tr><td>RQ1: GAT có vượt baseline?</td><td>M1 vs M3</td><td>ExpRate, MED</td><td>Giữ nguyên M1 làm mốc đối chứng công bằng</td></tr>
        <tr class="hl"><td>RQ2: PE đặt trước hay sau GAT?</td><td>M2 vs M3</td><td>ExpRate macro</td><td>Đối chứng SẠCH NHẤT (chỉ đổi vị trí 2D PE)</td></tr>
        <tr><td>RQ3: Coord-Aware M4 giảm MED?</td><td>M3 vs M4</td><td>MED, ≤ 2</td><td>Đổi 4 biến đồng thời → không quy riêng bias</td></tr>
        <tr><td>RQ4: Tăng 2L/8H có cải thiện?</td><td>M4 vs M5</td><td>ExpRate, MED</td><td>Đổi cả lớp &amp; head → negative result M5</td></tr>
      </tbody>
    </table>
    <div style="display:flex;flex-direction:column;gap:12px;">
      <div class="card soft-blue"><strong style="color:#1D6FA5;">✓ Trong phạm vi đề án</strong><ul><li>HMER ngoại tuyến (raster 1 kênh → LaTeX).</li><li>DenseNet + Grid Graph 8 hướng + GAT + Transformer.</li><li>Kiểm toán Provenance &amp; phân tích lỗi JSON.</li></ul></div>
      <div class="card soft-red"><strong style="color:#B91C1C;">✕ Ngoài phạm vi đề án</strong><ul><li>Không nhận dạng nét bút online theo thời gian.</li><li>Không phát hiện bounding box cấp ký hiệu / SLG.</li><li>Không kiểm tra ngữ nghĩa toán học bằng CAS.</li></ul></div>
    </div>
  </div>
  <div class="navy-bar" style="margin-top:18px;">Mục tiêu cốt lõi: Thiết lập pipeline Feature-Grid GAT minh bạch, kiểm chứng trung thực cả kết quả thuận lợi lẫn kết quả âm (M2, M5).</div>
  {_footer("6 / 25")}
</div>

<!-- SLIDE 7 -->
{_divider("02", "Phương pháp đề xuất:<br/>CNN–Grid Graph/GAT<br/>Transformer Decoder", "Chi tiết dòng biến đổi tensor, DenseNet, GAT, thứ tự 2D PE và Decoder ARM", "• Pipeline 5 khối<br/>• DenseNet đúng code<br/>• Grid Graph 8 hướng<br/>• PE trước vs sau GAT<br/>• Relative Bias &amp; ARM", 7)}

<!-- SLIDE 8 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • KIẾN TRÚC", "Pipeline end-to-end: DenseNet → Grid Graph/GAT → 2D PE → Decoder", "Học trực tiếp từ cặp (ảnh, chuỗi LaTeX); điểm nhấn kiến trúc nằm ở bước ④ cộng 2D PE sau GAT")}
  <div class="pic-frame" style="height:4.35in;"><img src="{u('ann_04_pipeline_hero.png')}" /></div>
  <div style="display:grid;grid-template-columns:1fr 22px 1fr 22px 1fr 22px 1fr 22px 1fr;align-items:center;margin-top:14px;">
    <div class="card" style="text-align:center;border-color:#1D6FA5;"><div class="mono" style="font-size:11.5px;font-weight:700;color:#0B1F3A;">I: B×1×H₀×W₀</div><div style="font-size:11px;color:#64748B;margin-top:4px;">Ảnh xám + mask</div></div>
    <div style="text-align:center;color:#D97706;font-weight:800;">→</div>
    <div class="card" style="text-align:center;border-color:#1D6FA5;"><div class="mono" style="font-size:11.5px;font-weight:700;color:#0B1F3A;">F: B×256×H×W</div><div style="font-size:11px;color:#64748B;margin-top:4px;">H≈⌈H₀/16⌉, W≈⌈W₀/16⌉</div></div>
    <div style="text-align:center;color:#D97706;font-weight:800;">→</div>
    <div class="card" style="text-align:center;border-color:#1D6FA5;"><div class="mono" style="font-size:11.5px;font-weight:700;color:#0B1F3A;">X: B×HW×256</div><div style="font-size:11px;color:#64748B;margin-top:4px;">Flatten thành N nút</div></div>
    <div style="text-align:center;color:#D97706;font-weight:800;">→</div>
    <div class="card soft-green" style="text-align:center;"><div class="mono" style="font-size:11.5px;font-weight:700;color:#15803D;">Z: B×H×W×256</div><div style="font-size:11px;color:#15803D;margin-top:4px;">GAT+LN rồi + 2D PE</div></div>
    <div style="text-align:center;color:#D97706;font-weight:800;">→</div>
    <div class="card" style="text-align:center;border-color:#0B1F3A;"><div class="mono" style="font-size:11.5px;font-weight:700;color:#0B1F3A;">y: 2B×T×113</div><div style="font-size:11px;color:#64748B;margin-top:4px;">Logits L2R &amp; R2L</div></div>
  </div>
  {_footer("8 / 25")}
</div>

<!-- SLIDE 9 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • ENCODER CNN", "Bộ mã hóa DenseNet & Hiệu đính công thức khớp 100% mã nguồn", "Khai thác nối kênh dày đặc (k=24, 3 blocks × 16 layers) với giảm mẫu mặt nạ đồng bộ")}
  <div class="pic-frame" style="height:4.86in;"><img src="{u('chart_densenet_tensor.png')}" /></div>
  <div class="card soft-blue" style="margin-top:10px;font-size:12.5px;"><strong>Vai trò:</strong> Chiếu đặc trưng 1×1 về <code>d = 256</code> kênh trước khi trải thành đồ thị. Mặt nạ <code>out_mask</code> đảm bảo các ô padding không bao giờ tham gia message passing hay cross-attention.</div>
  {_footer("9 / 25")}
</div>

<!-- SLIDE 10 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • GRID GRAPH & GAT", "Cơ chế Grid Graph 8 hướng & Vector Attention dùng chung trong GAT", "Mỗi ô feature map là một đỉnh; cạnh nối 8 hướng + self-loop; ngắt hoàn toàn cạnh tới vùng padding")}
  <div style="display:grid;grid-template-columns:1.45fr 1fr;gap:14px;margin-top:10px;">
    <div class="pic-frame" style="height:5.52in;margin-top:0;"><img src="{u('ann_05_grid_8neighbor.png')}" /></div>
    <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;height:5.52in;">
      <div>
        <strong style="color:#0B1F3A;font-size:14.5px;">Cài đặt thực tế (<code>encoder.py</code> &amp; <code>gat.py</code>)</strong>
        <ul>
          <li><strong>Ánh xạ chỉ số:</strong> <code>i = r·W + c</code>, tổng <code>N = H·W</code> đỉnh.</li>
          <li><strong>Residual + LayerNorm:</strong> <code>X_G = LN(X + GAT(X, A))</code>.</li>
          <li><strong>Shared vector <code>self.a</code>:</strong> Shape <code>(2·d_k, 1)</code> dùng chung giữa các head; tính bằng <code>e₁ + e₂</code>.</li>
          <li><strong>ELU + Dropout:</strong> Đặt giữa các lớp GAT khi <code>num_layers &gt; 1</code> (M3, M5).</li>
        </ul>
      </div>
      <div style="background:#0F172A;color:#BAE6FD;border:1.5px solid #38BDF8;border-radius:8px;padding:12px 14px;font-family:'Courier New',monospace;font-size:11.5px;line-height:1.55;">
        # gat.py:28, 117–125<br/>
        self.a = Parameter(2*head_dim, 1)<br/>
        a1, a2 = a[:d_k], a[d_k:]<br/>
        e = (Wh @ a1) + (Wh @ a2).T<br/>
        # encoder.py:242–247<br/>
        adj.masked_fill_(pad_mask, 0)<br/>
        adj[:, idx, idx] = 1  # self-loop
      </div>
    </div>
  </div>
  {_footer("10 / 25")}
</div>

<!-- SLIDE 11 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • PHÁT HIỆN CỐT LÕI", "Thứ tự 2D Positional Encoding: PE trước GAT (M2) vs sau GAT (M3)", "Cặp đối chứng sạch nhất (cùng 2L/8H, cùng GAT chuẩn) làm rõ lý do M3 phục hồi +1,33 điểm phần trăm")}
  <div class="pic-frame" style="height:4.96in;"><img src="{u('ann_06_pe_before_after.png')}" /></div>
  <div class="card soft-green" style="margin-top:10px;text-align:center;font-size:12.8px;color:#15803D;"><strong>Bài học kiến trúc:</strong> Để GAT tổng hợp đặc trưng thị giác thuần túy trước, rồi mới cộng <code>ImgPosEnc</code> (sin/cos chuẩn hóa) ngay trước Decoder giúp giữ sắc nét tọa độ 2D.</div>
  {_footer("11 / 25")}
</div>

<!-- SLIDE 12 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • COORDINATE-AWARE GAT", "Relative Position Bias 9 hướng (M4/M5) & Giả thuyết Over-smoothing", "Bổ sung inductive bias hình học cục bộ 1 bước trên lưới 8 hướng trước LeakyReLU(0,2)")}
  <div class="pic-frame" style="height:4.96in;"><img src="{u('ann_07_bias_oversmooth.png')}" /></div>
  <div class="card soft-amber" style="margin-top:10px;text-align:center;font-size:12.4px;"><strong>Lưu ý khoa học:</strong> M3→M4 đổi đồng thời 4 yếu tố (bias, 2L→1L, 8H→4H, dropout 0,1→0,2); M4→M5 đổi 2 yếu tố (lớp &amp; head). Over-smoothing là <em>giả thuyết kỹ thuật</em> cần kiểm chứng.</div>
  {_footer("12 / 25")}
</div>

<!-- SLIDE 13 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • DECODER & LOSS", "Transformer Decoder, Coverage ARM & Huấn luyện hai chiều", "Kế thừa trọn vẹn từ CoMER & TAMER để đảm bảo so sánh công bằng giữa M1 (không GAT) và M2–M5")}
  <div class="pic-frame" style="height:4.96in;"><img src="{u('chart_decoder_arm.png')}" /></div>
  <div class="card soft-blue" style="margin-top:10px;text-align:center;font-size:12.4px;"><strong>Giải thích chi tiết code:</strong> <code>vocab_size</code> trong <code>crohme.yaml</code> = <strong>113</strong> (110 ký hiệu + <code>&lt;pad&gt;</code>, <code>&lt;sos&gt;</code>, <code>&lt;eos&gt;</code>), ghi đè default 114 trong chữ ký hàm <code>tamer.py</code>.</div>
  {_footer("13 / 25")}
</div>

<!-- SLIDE 14 -->
{_divider("03", "Dữ liệu CROHME &amp;<br/>Giao thức thực nghiệm", "Quy mô dữ liệu thật, 5 cấu hình M1–M5 và hồ sơ kiểm toán Provenance", "• 12.168 mẫu CROHME<br/>• 4 mẫu viết tay thật<br/>• Bảng M1–M5 &amp; Commit<br/>• 2×Tesla T4, 100 ep<br/>• Selection bias 2014", 14)}

<!-- SLIDE 15 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 03 • DỮ LIỆU", "Bộ dữ liệu CROHME (12.168 mẫu) & 4 mẫu viết tay thật (2019)", "Ảnh raster ngoại tuyến 1 kênh nền đen nét trắng (hiển thị đảo màu dễ đọc trên slide)")}
  <div class="pic-frame" style="height:4.96in;"><img src="{u('chart_01_crohme_splits.png')}" /></div>
  <div class="card soft-amber" style="margin-top:10px;text-align:center;font-size:12.2px;"><strong>Minh bạch dữ liệu:</strong> <code>CROHME.zip</code> SHA-256 <code>bc456695...</code> | <code>HMEDatamodule</code> gán <code>test_folder="2014"</code> cho cả val &amp; test (selection bias riêng 2014); 2016 &amp; 2019 độc lập.</div>
  {_footer("15 / 25")}
</div>

<!-- SLIDE 16 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 03 • CẤU HÌNH & PROVENANCE", "Thiết kế 5 cấu hình M1–M5 & Giao thức huấn luyện đã kiểm toán", "Đóng băng Run ID, commit huấn luyện, checkpoint và artifact pred_YYYY.json / errors_YYYY.json")}
  <div class="kpi4">
    <div style="background:#0B1F3A;color:#fff;border-radius:10px;padding:12px;text-align:center;"><div style="font-size:21px;font-weight:800;">2 × T4 GPU</div><div style="font-size:11px;color:#E2E8F0;margin-top:4px;">Kaggle train FP16 (local: 1 GPU)</div></div>
    <div style="background:#1D6FA5;color:#fff;border-radius:10px;padding:12px;text-align:center;"><div style="font-size:21px;font-weight:800;">100 Epochs</div><div style="font-size:11px;color:#E2E8F0;margin-top:4px;">Seed = 7 (1 run) | Val mỗi 2 ep</div></div>
    <div style="background:#0D9488;color:#fff;border-radius:10px;padding:12px;text-align:center;"><div style="font-size:21px;font-weight:800;">Adadelta 1.0</div><div style="font-size:11px;color:#E2E8F0;margin-top:4px;">Milestones [300,350] → LR = 1.0</div></div>
    <div style="background:#D97706;color:#fff;border-radius:10px;padding:12px;text-align:center;"><div style="font-size:21px;font-weight:800;">Max 320.000</div><div style="font-size:11px;color:#FFFBEB;margin-top:4px;">Dynamic batch ≤8/GPU | Beam 10</div></div>
  </div>
  <table style="margin-top:16px;">
    <thead><tr><th>Mã</th><th>Cấu hình / Vai trò</th><th>Lớp / Head</th><th>Vị trí PE</th><th>Bias &amp; Drop</th><th>Run Name / Commit</th></tr></thead>
    <tbody>
      <tr><td>M1</td><td><code>1_Baseline</code> (Mốc gốc)</td><td>Không GAT</td><td>Sau DenseNet</td><td>—</td><td>W&amp;B <code>8ivyzmlm</code> / <code>26318be</code></td></tr>
      <tr><td>M2</td><td><code>2_Naive_GNN_PE_Before</code></td><td>2L / 8H</td><td>TRƯỚC GAT</td><td>Không / 0,1</td><td><code>colorful-moose-173</code> / <code>c367169</code></td></tr>
      <tr class="hl"><td>M3</td><td><code>3_Corrected_GNN_PE_After</code> (Chính)</td><td>2L / 8H</td><td>SAU GAT</td><td>Không / 0,1</td><td><code>defiant-mole-974</code> / <code>fd40fe7</code></td></tr>
      <tr><td>M4</td><td><code>4_Coord_Aware_GAT_1L_4H</code></td><td>1L / 4H</td><td>SAU GAT</td><td>9 hướng / 0,2</td><td><code>skittish-worm-90</code> / <code>8f2af9e</code></td></tr>
      <tr><td>M5</td><td><code>5_Coord_Aware_GAT_2L_8H</code> (Negative)</td><td>2L / 8H</td><td>SAU GAT</td><td>9 hướng / 0,2</td><td><code>welcoming-dog-350</code> / <code>29aa18b</code></td></tr>
    </tbody>
  </table>
  <div class="card soft-blue" style="margin-top:16px;font-size:12.4px;"><strong>Kiểm toán mã nguồn:</strong> Callback early stopping KHÔNG bật (tham số <code>early_stopping: false</code> chỉ điều khiển beam search). <code>ModelCheckpoint</code> lưu <code>best_model.ckpt</code> theo <code>val_ExpRate</code> cao nhất.</div>
  {_footer("16 / 25")}
</div>

<!-- SLIDE 17 -->
{_divider("04", "Kết quả thực nghiệm,<br/>Phân tích lỗi &amp;<br/>Demo ứng dụng", "Đối chiếu định lượng M1–M5, mẫu thật CROHME 2019 và ứng dụng Expression Page Explorer", "• ExpRate 3 năm<br/>• MED &amp; Dung sai ≤2<br/>• Waterfall M1→M5<br/>• Gallery M3 thắng thật<br/>• 625 lỗi &amp; Demo thật", 17)}

<!-- SLIDE 18 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • KẾT QUẢ EXPRATE", "ExpRate qua 3 năm CROHME: M1 dẫn đầu Macro, M3 nhất nhóm GAT", "Toàn bộ con số được tính lại trực tiếp từ artifact pred_YYYY.json (3.332 mẫu test mỗi mô hình)")}
  <div class="pic-frame" style="height:4.80in;"><img src="{u('chart_02_exprate_all_years.png')}" /></div>
  <div class="chips3">
    <div class="card" style="border-color:#0B1F3A;"><strong style="color:#0B1F3A;">M1 Baseline: 50,10%</strong><div style="font-size:11.5px;margin-top:3px;">Cao nhất trung bình macro (2014: 51,12% | 2019: 48,54%).</div></div>
    <div class="card" style="border-color:#1D6FA5;"><strong style="color:#1D6FA5;">M3 Chính: 49,17%</strong><div style="font-size:11.5px;margin-top:3px;">Cao nhất nhóm GAT; nhỉnh hơn M1 ở 2016 (+0,09 đpt, 1 seed).</div></div>
    <div class="card" style="border-color:#B91C1C;"><strong style="color:#B91C1C;">M5 Negative: 43,35%</strong><div style="font-size:11.5px;margin-top:3px;">Giảm sâu ở cả 3 tập, đặc biệt CROHME 2019 còn 37,70%.</div></div>
  </div>
  {_footer("18 / 25")}
</div>

<!-- SLIDE 19 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • MED & DUNG SAI", "M4 thấp nhất MED Macro (2,06); M3 dẫn đầu CROHME 2019 (MED 2,02)", "ExpRate chỉ đo khớp 100%; MED và ngưỡng ≤ 1, ≤ 2 đo mức độ bảo toàn cấu trúc khi chưa đúng hoàn toàn")}
  <div class="pic-frame" style="height:4.86in;"><img src="{u('chart_03_med_and_thresholds.png')}" /></div>
  <div class="card soft-green" style="margin-top:10px;text-align:center;font-size:12.4px;color:#15803D;"><strong>Kiểm toán TB Macro vs TB Pooled (3.332 mẫu):</strong> Thứ hạng giống hệt nhau — M4 (2,06 / 2,06) &lt; M1 (2,10 / 2,10) &lt; M3 (2,14 / 2,13) &lt; M2 (2,21 / 2,21) &lt; M5 (2,65 / 2,66).</div>
  {_footer("19 / 25")}
</div>

<!-- SLIDE 20 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • SO SÁNH BƯỚC CHUYỂN", "Biểu đồ Waterfall: Diễn biến ExpRate & MED từ M1 đến M5", "Chỉ cặp M2 → M3 là đối chứng 1 biến sạch nhất; các bước còn lại phải đọc ở cấp độ cấu hình")}
  <div class="pic-frame" style="height:4.86in;"><img src="{u('chart_04_ablation_waterfall.png')}" /></div>
  <div class="card soft-amber" style="margin-top:10px;text-align:center;font-size:12.4px;"><strong>Kết luận khoa học:</strong> Không có 1 mô hình thắng mọi chỉ số. Đặt PE sau GAT (+1,33 đpt) là tín hiệu kiến trúc rõ nhất, cần lặp ≥ 3–5 seed để xác nhận ý nghĩa thống kê.</div>
  {_footer("20 / 25")}
</div>

<!-- SLIDE 21 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • MẪU THẬT M3 THẮNG", "Minh họa định tính: 4 biểu thức THẬT M3 khớp 100%, M2 & M1 đều sai", "Trích trực tiếp ảnh gốc CROHME 2019 & dự đoán JSON của M1, M2, M3 (dùng minh họa, không đại diện toàn tập)")}
  <div class="pic-frame" style="height:5.62in;"><img src="{u('chart_05_real_m3_wins.png')}" /></div>
  {_footer("21 / 25")}
</div>

<!-- SLIDE 22 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • PHÂN TÍCH LỖI", "Phân bố 625 mẫu sai của M3 (2019): Hơn một nửa sai nhẹ (d ≤ 2)", "Nhóm edit = 1 chiếm 38,2% và edit = 2 chiếm 19,5% (tổng 57,8% ≤ 2 edit); MED nhóm sai chỉ là 3,88")}
  <div class="pic-frame" style="height:3.00in;"><img src="{u('chart_06_m3_error_profile.png')}" /></div>
  <div class="pic-frame" style="height:2.55in;margin-top:8px;"><img src="{u('chart_07a_real_m3_errors.png')}" /></div>
  {_footer("22 / 25")}
</div>

<!-- SLIDE 23 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • ỨNG DỤNG DEMO", "Demo thực tế: Expression Page Explorer (Human-in-the-loop)", "Tiền xử lý cấp trang giấy → Chuẩn hóa nền đen nét trắng → LitTAMER (M4/M3) → KaTeX hậu kiểm")}
  <div class="pic-frame" style="height:4.28in;"><img src="{u('chart_07b_demo_pipeline_real.png')}" /></div>
  <div class="chips3">
    <div class="card" style="border-color:#1D6FA5;"><strong style="color:#1D6FA5;">Cấp trang giấy ≠ Cấp ký hiệu</strong><div style="font-size:11.3px;margin-top:3px;">OpenCV tách từng công thức đơn từ trang bài tập; model HMER KHÔNG dùng BBox ký hiệu.</div></div>
    <div class="card" style="border-color:#0D9488;"><strong style="color:#0D9488;">Vì sao mặc định M4?</strong><div style="font-size:11.3px;margin-top:3px;">M4 có MED thấp nhất (2,06), tiện sửa tay 1–2 token; đổi sang M3 qua <code>M4_CKPT_PATH</code>.</div></div>
    <div class="card" style="border-color:#D97706;"><strong style="color:#D97706;">Ứng dụng phù hợp hiện tại</strong><div style="font-size:11.3px;margin-top:3px;">Trợ lý nhập liệu LaTeX có hậu kiểm (chưa dùng chấm thi tự động hoàn toàn).</div></div>
  </div>
  {_footer("23 / 25")}
</div>

<!-- SLIDE 24 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 05 • TỔNG KẾT & LỘ TRÌNH", "Đóng góp, Hạn chế minh bạch & Lộ trình Sparse GAT tương lai", "Ưu tiên độ tin cậy thực nghiệm (val độc lập, đa seed, ablation 1 biến) trước khi tăng độ phức tạp mô hình")}
  <div class="grid2" style="grid-template-columns:1.05fr 0.95fr;margin-top:10px;">
    <div style="display:flex;flex-direction:column;gap:10px;">
      <div class="pic-frame" style="height:3.32in;margin-top:0;"><img src="{u('ann_08_sparse_future.png')}" /></div>
      <div class="card" style="border-color:#D97706;">
        <strong style="color:#D97706;font-size:13.5px;">Lộ trình 4 bước phát triển ưu tiên</strong>
        <ul>
          <li><strong>Giai đoạn 1 (Giao thức):</strong> Tách val từ train, chạy 3–5 seed (mean ± SD).</li>
          <li><strong>Giai đoạn 2 (Ablation):</strong> Giữ nguyên lớp/head, chỉ bật/tắt relative bias.</li>
          <li><strong>Giai đoạn 3 (Sparse GAT):</strong> Top-K lân cận &amp; cạnh nối cặp ngoặc tầm xa.</li>
          <li><strong>Giai đoạn 4 (Phân tích lỗi):</strong> Loss nhạy cấu trúc &amp; tối ưu hóa hậu xử lý LaTeX.</li>
        </ul>
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:12px;">
      <div class="card soft-green">
        <strong style="color:#15803D;font-size:14px;">✓ 4 Đóng góp chính của đề án</strong>
        <ul>
          <li><strong>Kiến trúc:</strong> Pipeline Feature-Grid GAT end-to-end + App Demo.</li>
          <li><strong>Đối chứng:</strong> Bằng chứng vị trí PE đặt sau GAT (M2 → M3: +1,33 đpt).</li>
          <li><strong>Đánh giá:</strong> Đa metric (ExpRate, ≤1, ≤2, MED) &amp; phân tích lỗi thật.</li>
          <li><strong>Kiểm toán:</strong> Hồ sơ dấu vết Provenance, giữ nguyên negative results.</li>
        </ul>
      </div>
      <div class="card soft-red">
        <strong style="color:#B91C1C;font-size:14px;">⚠ 4 Hạn chế công bố minh bạch</strong>
        <ul>
          <li><strong>1 seed (seed = 7):</strong> Chênh 0,09 đpt trên 2016 chưa có kiểm định thống kê.</li>
          <li><strong>Nhiễu biến M4/M5:</strong> M3→M4 đổi 4 biến; M4→M5 đổi 2 biến cùng lúc.</li>
          <li><strong>Selection bias 2014:</strong> Dùng 2014 vừa val vừa test (2016 &amp; 2019 độc lập).</li>
          <li><strong>Bộ nhớ O(N²):</strong> Attention dày chưa tối ưu thưa; lỗi mới phân tích định tính.</li>
        </ul>
      </div>
    </div>
  </div>
  {_footer("24 / 25")}
</div>

<!-- SLIDE 25: Closing Hero -->
<div class="slide hero">
  <img class="bg" src="{u('img_01_cover_bg.jpg')}" />
  <div class="accent-bar"></div>
  <div class="content">
    <div class="logo-wrap">
      <div class="logo-circle"><img src="{u('logo_hcmute.png')}" /></div>
      <div>
        <div style="font-size:14px;font-weight:800;color:#BAE6FD;">TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH</div>
        <div style="font-size:12px;font-weight:700;color:#FDE68A;margin-top:4px;">Đề án Thạc sĩ Khoa học Máy tính — Đợt 4/2026</div>
      </div>
    </div>
    <h1 style="margin:64px 0 18px;font-size:39px;line-height:1.25;">XIN TRÂN TRỌNG CẢM ƠN<br/>QUÝ THẦY CÔ TRONG HỘI ĐỒNG!</h1>
    <p style="font-size:18px;color:#E2E8F0;line-height:1.55;margin:0;">Phần trình bày xin được khép lại. Rất mong nhận được những ý kiến đóng góp và câu hỏi phản biện từ Hội đồng.</p>
    <div style="margin-top:40px;background:rgba(21,50,91,0.92);border:1.5px solid #D97706;border-radius:12px;padding:18px 22px;font-size:14.5px;color:#FDE68A;line-height:1.65;">
      Phan Hoàng Khải (2531308) &nbsp;•&nbsp; GVHD: TS. Bùi Mạnh Quân<br/>
      Sẵn sàng trình diễn Demo trực tiếp (Expression Page Explorer trên DataDemo/)<br/>
      và mở mã nguồn đối chiếu (<code>encoder.py</code>, <code>gat.py</code>, <code>datamodule.py</code>, <code>pred_*.json</code>).
    </div>
  </div>
  <div class="div-pg">25 / 25</div>
</div>

<!-- SLIDE 26: Hidden Q&A Appendix -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHỤ LỤC Q&A (ẨN)", "Bảng số liệu đóng băng đầy đủ M1–M5 & 4 câu chốt phản biện", "Chỉ mở khi Hội đồng hỏi sâu chi tiết số liệu từng năm CROHME — khớp 100% RESULTS_FREEZE.md")}
  <table style="font-size:11.5px;">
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
  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:16px;">
    <div class="card" style="border-color:#1D6FA5;"><strong style="color:#0B1F3A;">Q1. M3 giảm MED so với M1?</strong><div style="font-size:12px;margin-top:6px;">Trên 2019: M3 = 2,02 &lt; M1 = 2,14; trên Macro: M4 = 2,06 &lt; M1 = 2,10 &lt; M3 = 2,14.</div></div>
    <div class="card" style="border-color:#1D6FA5;"><strong style="color:#0B1F3A;">Q2. Tập 2014 val=test?</strong><div style="font-size:12px;margin-top:6px;">Selection bias riêng 2014; hai tập 2016 (1.147) và 2019 (1.199) hoàn toàn độc lập.</div></div>
    <div class="card" style="border-color:#1D6FA5;"><strong style="color:#0B1F3A;">Q3. M4 thắng nhờ Bias?</strong><div style="font-size:12px;margin-top:6px;">Chưa quy kết riêng vì M3→M4 đổi 4 biến đồng thời; cần ablation 1 biến.</div></div>
    <div class="card" style="border-color:#1D6FA5;"><strong style="color:#0B1F3A;">Q4. Sao coi trọng MED?</strong><div style="font-size:12px;margin-top:6px;">Hỗ trợ hậu kiểm thực tế: sửa 1 lỗi (<code>edit = 1</code>) nhanh hơn gõ lại công thức.</div></div>
  </div>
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
