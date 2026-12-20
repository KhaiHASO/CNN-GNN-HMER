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
      <div class="div-pg">{num} / 28</div>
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
  .sh {{ padding-top: 0.16in; padding-bottom: 0.08in; border-bottom: 1.5px solid #CBD5E1; }}
  .tag-row {{ display: flex; align-items: center; gap: 14px; }}
  .stag {{
    background: #EFF6FF; color: #1D6FA5; border: 1px solid #1D6FA5;
    padding: 4px 12px; border-radius: 999px; font-size: 11px; font-weight: 800; white-space: nowrap;
  }}
  .sh h2 {{ margin: 0; font-size: 24px; color: #0B1F3A; line-height: 1.18; }}
  .sh .sub {{ margin-top: 5px; font-size: 14px; color: #64748B; }}
  .sf {{
    position: absolute; left: 0.50in; right: 0.50in; bottom: 0.14in;
    border-top: 1px solid #CBD5E1; padding-top: 6px;
    display: flex; justify-content: space-between; font-size: 10.5px; color: #64748B;
  }}
  .sf strong {{ color: #0B1F3A; }}
  .pic-frame {{
    background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden; padding: 4px; margin-top: 16px;
  }}
  .pic-frame img {{ max-width: 100%; max-height: 100%; object-fit: contain; display: block; }}
  .card {{ background: #FFFFFF; border: 1.5px solid #CBD5E1; border-radius: 12px; padding: 14px 18px; }}
  .soft-blue {{ background: #EFF6FF; border-color: #1D6FA5; }}
  .soft-amber {{ background: #FFFBEB; border-color: #D97706; }}
  .soft-green {{ background: #F0FDF4; border-color: #15803D; }}
  .soft-red {{ background: #FEF2F2; border-color: #B91C1C; }}
  .navy-bar {{ background: #0B1F3A; color: #FDE68A; border-radius: 12px; padding: 14px 20px; text-align: center; font-weight: 700; font-size: 16px; margin-top: 20px; }}
  .chips3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; margin-top: 18px; }}
  .kpi4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 22px; margin-top: 16px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; margin-top: 16px; }}
  .agenda5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 22px; margin-top: 34px; }}
  .ach-top {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; margin-top: 24px; }}
  .ach-bot {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 28px; margin: 24px 0.12in 0; }}
  .ach-card {{ border-radius: 12px; border: 2px solid #0B1F3A; overflow: hidden; background: #FFFFFF; }}
  .ach-bar {{ height: 12px; }}
  .ach-body {{ padding: 16px 20px 20px; }}
  .ach-badge {{ display: inline-block; color: #FFFFFF; font-size: 14px; font-weight: 800; padding: 4px 12px; border-radius: 8px; }}
  .ach-hero {{ font-size: 30px; font-weight: 800; margin-top: 12px; line-height: 1.15; }}
  .ach-desc {{ font-size: 16px; color: #1E293B; margin-top: 10px; line-height: 1.38; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; margin-top: 16px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 9px 11px; text-align: center; }}
  th {{ background: #0B1F3A; color: #FFFFFF; }}
  td:first-child, th:first-child {{ text-align: left; font-weight: 700; }}
  tr.hl td {{ background: #EFF6FF; font-weight: 700; }}
  ul {{ margin: 8px 0 0; padding-left: 19px; }}
  li {{ margin-bottom: 8px; font-size: 15px; line-height: 1.35; }}
  .mono {{ font-family: "Courier New", monospace; }}
  /* Hero Cover / Closing */
  .hero {{ background: #0B1F3A; color: #FFFFFF; padding: 0; }}
  .hero .bg {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }}
  .hero .content {{ position: relative; z-index: 2; padding: 0.50in 0.72in; width: 9.0in; }}
  .logo-wrap {{ display: flex; align-items: center; gap: 16px; }}
  .logo-circle {{ width: 0.92in; height: 0.92in; border-radius: 50%; background: #FFFFFF; border: 2px solid #38BDF8; display: flex; align-items: center; justify-content: center; padding: 6px; }}
  .logo-circle img {{ width: 100%; height: 100%; object-fit: contain; }}
  .meta-box {{ margin-top: 34px; background: rgba(21,50,91,0.92); border: 1.8px solid #38BDF8; border-radius: 12px; padding: 20px 26px; display: grid; grid-template-columns: 1fr 1fr; gap: 18px; font-size: 16px; line-height: 1.75; }}
  /* Divider */
  .divider {{ background: #0B1F3A; color: #FFFFFF; padding: 0; display: flex; align-items: center; justify-content: space-between; }}
  .div-left {{ padding-left: 0.88in; width: 7.9in; }}
  .div-kicker {{ font-size: 15px; font-weight: 800; color: #FDE68A; letter-spacing: 0.5px; }}
  .div-left h1 {{ margin: 16px 0; font-size: 40px; line-height: 1.18; }}
  .div-left p {{ font-size: 18px; color: #CBD5E1; line-height: 1.5; }}
  .div-right {{ width: 3.95in; height: 4.90in; margin-right: 0.60in; background: #15325B; border: 1.8px solid #38BDF8; border-radius: 16px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; padding: 24px; }}
  .big-no {{ font-size: 108px; font-weight: 800; color: #60AFE8; line-height: 1; }}
  .div-bullets {{ margin-top: 20px; font-size: 16.5px; color: #F1F5F9; line-height: 1.85; }}
  .div-pg {{ position: absolute; right: 0.50in; bottom: 0.22in; font-size: 11px; color: #94A3B8; font-weight: 700; }}
</style>
</head>
<body>

<!-- SLIDE 1: Hero Cover -->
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

<!-- SLIDE 2: Tóm tắt 5 kết quả chính -->
<div class="slide">
  <div class="topbar"></div>
  {_header("TÓM TẮT KẾT QUẢ", "Tóm tắt 5 kết quả chính của đề án", "Từ thiết kế mô hình CNN–GAT, thực nghiệm trên dữ liệu CROHME đến ứng dụng hỗ trợ gõ LaTeX")}
  <div class="ach-top" style="margin-top:30px;">
    <div class="ach-card" style="border-color:#0B1F3A;height:2.42in;text-align:center;">
      <div class="ach-bar" style="background:#0B1F3A;"></div>
      <div class="ach-body" style="padding:18px 20px;">
        <span class="ach-badge" style="background:#0B1F3A;">01</span>
        <div class="ach-hero" style="color:#0B1F3A;font-size:27px;">5 Cấu hình M1–M5</div>
        <div class="ach-desc" style="font-size:16.2px;">Xây dựng trọn quy trình CNN–GAT<br/>trên 12.168 mẫu ảnh viết tay thật</div>
      </div>
    </div>
    <div class="ach-card" style="border-color:#1D6FA5;background:#EFF6FF;height:2.42in;text-align:center;">
      <div class="ach-bar" style="background:#1D6FA5;"></div>
      <div class="ach-body" style="padding:18px 20px;">
        <span class="ach-badge" style="background:#1D6FA5;">02</span>
        <div class="ach-hero" style="color:#1D6FA5;font-size:29px;">+1,33 điểm %</div>
        <div class="ach-desc" style="font-size:16.2px;">Đặt tọa độ 2D sau GAT (M2 → M3)<br/>phục hồi độ chính xác rõ rệt</div>
      </div>
    </div>
    <div class="ach-card" style="border-color:#0D9488;height:2.42in;text-align:center;">
      <div class="ach-bar" style="background:#0D9488;"></div>
      <div class="ach-body" style="padding:18px 20px;">
        <span class="ach-badge" style="background:#0D9488;">03</span>
        <div class="ach-hero" style="color:#0D9488;font-size:26px;">Nhất nhóm có GAT</div>
        <div class="ach-desc" style="font-size:16.2px;">M3 hoạt động tốt nhất nhóm GAT,<br/>ổn định trên tập kiểm thử độc lập</div>
      </div>
    </div>
  </div>
  <div class="ach-bot" style="margin-top:26px;">
    <div class="ach-card" style="border-color:#15803D;background:#F0FDF4;height:2.42in;text-align:center;">
      <div class="ach-bar" style="background:#15803D;"></div>
      <div class="ach-body" style="padding:18px 22px;">
        <span class="ach-badge" style="background:#15803D;">04</span>
        <div class="ach-hero" style="color:#15803D;font-size:26px;">Giảm công sửa tay (MED 2,06)</div>
        <div class="ach-desc" style="font-size:16.2px;">M4 đạt khoảng cách chỉnh sửa thấp nhất trung bình 3 năm<br/>Giúp người dùng sửa nhanh khi công thức chưa khớp 100%</div>
      </div>
    </div>
    <div class="ach-card" style="border-color:#D97706;background:#FFFBEB;height:2.42in;text-align:center;">
      <div class="ach-bar" style="background:#D97706;"></div>
      <div class="ach-body" style="padding:18px 22px;">
        <span class="ach-badge" style="background:#D97706;">05</span>
        <div class="ach-hero" style="color:#D97706;font-size:26px;">Ứng dụng chạy thực tế</div>
        <div class="ach-desc" style="font-size:16.2px;">Công cụ Expression Page Explorer chạy trực tiếp mô hình đã huấn luyện<br/>Lưu trữ đầy đủ kết quả đối chứng để kiểm tra lại</div>
      </div>
    </div>
  </div>
  {_footer("2 / 28")}
</div>

<!-- SLIDE 3: Lộ trình trình bày -->
<div class="slide">
  <div class="topbar"></div>
  {_header("LỘ TRÌNH TRÌNH BÀY", "5 Phần trọng tâm trong 12 phút báo cáo", "Từ bài toán 2D → Kiến trúc đề xuất → Dữ liệu & Thử nghiệm → Kết quả & Demo → Kết luận")}
  <div class="agenda5">
    <div class="card" style="padding:0;overflow:hidden;border-color:#1D6FA5;height:4.55in;">
      <div style="background:#1D6FA5;color:#fff;font-size:38px;font-weight:800;text-align:center;padding:24px 0;">01</div>
      <div style="padding:18px 14px;text-align:center;">
        <div style="font-size:18px;font-weight:800;color:#0B1F3A;">Bài toán &amp;<br/>Mục tiêu</div>
        <div style="margin:16px auto;padding:8px 10px;background:#F1F5F9;border:1px solid #CBD5E1;border-radius:8px;font-size:13.5px;font-weight:700;color:#1D6FA5;">Slide 4–6<br/>~1m 10s</div>
        <div style="font-size:14.8px;line-height:1.55;margin-top:14px;">Thách thức 2D<br/>Hướng tiếp cận<br/>4 câu hỏi nghiên cứu</div>
      </div>
    </div>
    <div class="card" style="padding:0;overflow:hidden;border-color:#0B1F3A;height:4.55in;">
      <div style="background:#0B1F3A;color:#fff;font-size:38px;font-weight:800;text-align:center;padding:24px 0;">02</div>
      <div style="padding:18px 14px;text-align:center;">
        <div style="font-size:18px;font-weight:800;color:#0B1F3A;">Kiến trúc<br/>đề xuất</div>
        <div style="margin:16px auto;padding:8px 10px;background:#F1F5F9;border:1px solid #CBD5E1;border-radius:8px;font-size:13.5px;font-weight:700;color:#0B1F3A;">Slide 7–14<br/>~3m 30s</div>
        <div style="font-size:14.8px;line-height:1.55;margin-top:14px;">Ảnh → LaTeX (không detect)<br/>Đồ thị lưới 8 hướng<br/>Vị trí tọa độ 2D</div>
      </div>
    </div>
    <div class="card" style="padding:0;overflow:hidden;border-color:#0D9488;height:4.55in;">
      <div style="background:#0D9488;color:#fff;font-size:38px;font-weight:800;text-align:center;padding:24px 0;">03</div>
      <div style="padding:18px 14px;text-align:center;">
        <div style="font-size:18px;font-weight:800;color:#0B1F3A;">Dữ liệu &amp;<br/>Thử nghiệm</div>
        <div style="margin:16px auto;padding:8px 10px;background:#F1F5F9;border:1px solid #CBD5E1;border-radius:8px;font-size:13.5px;font-weight:700;color:#0D9488;">Slide 15–18<br/>~1m 35s</div>
        <div style="font-size:14.8px;line-height:1.55;margin-top:14px;">3 tập CROHME &amp; ảnh thật<br/>5 mô hình M1–M5<br/>Điều kiện chạy</div>
      </div>
    </div>
    <div class="card" style="padding:0;overflow:hidden;border-color:#D97706;height:4.55in;">
      <div style="background:#D97706;color:#fff;font-size:38px;font-weight:800;text-align:center;padding:24px 0;">04</div>
      <div style="padding:18px 14px;text-align:center;">
        <div style="font-size:18px;font-weight:800;color:#0B1F3A;">Kết quả,<br/>Lỗi &amp; Demo</div>
        <div style="margin:16px auto;padding:8px 10px;background:#F1F5F9;border:1px solid #CBD5E1;border-radius:8px;font-size:13.5px;font-weight:700;color:#D97706;">Slide 19–26<br/>~4m 40s</div>
        <div style="font-size:14.8px;line-height:1.55;margin-top:14px;">ExpRate, MED &amp; TAMER<br/>Lỗi thường gặp<br/>Chạy thử ứng dụng</div>
      </div>
    </div>
    <div class="card" style="padding:0;overflow:hidden;border-color:#15803D;height:4.55in;">
      <div style="background:#15803D;color:#fff;font-size:38px;font-weight:800;text-align:center;padding:24px 0;">05</div>
      <div style="padding:18px 14px;text-align:center;">
        <div style="font-size:18px;font-weight:800;color:#0B1F3A;">Kết luận &amp;<br/>Mở rộng</div>
        <div style="margin:16px auto;padding:8px 10px;background:#F1F5F9;border:1px solid #CBD5E1;border-radius:8px;font-size:13.5px;font-weight:700;color:#15803D;">Slide 27–28<br/>~1m 05s</div>
        <div style="font-size:14.8px;line-height:1.55;margin-top:14px;">Đóng góp chính<br/>Hạn chế & bài học<br/>Tối ưu bộ nhớ</div>
      </div>
    </div>
  </div>
  {_footer("3 / 28")}
</div>

<!-- SLIDE 4 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 01 • BỐI CẢNH", "HMER phải hiểu cấu trúc 2D, không chỉ đọc từng ký tự", "Chỉ cần sai một dấu ngoặc hay chỉ số, toàn bộ công thức LaTeX sẽ bị tính là sai hoàn toàn")}
  <div class="pic-frame" style="height:4.44in;"><img src="{u('ann_02_hmer_2d_to_1d.png')}" /></div>
  <div class="chips3">
    <div class="card" style="border-color:#1D6FA5;"><strong style="color:#1D6FA5;font-size:16px;">Biến thiên nét viết</strong><div style="font-size:15px;margin-top:6px;line-height:1.35;">Cỡ chữ, độ nghiêng,<br/>khoảng cách rất đa dạng.</div></div>
    <div class="card" style="border-color:#0D9488;"><strong style="color:#0D9488;font-size:16px;">Quan hệ lồng ghép 2D</strong><div style="font-size:15px;margin-top:6px;line-height:1.35;">Phân số, mũ, căn thức<br/>tạo cây cấu trúc sâu.</div></div>
    <div class="card" style="border-color:#D97706;"><strong style="color:#D97706;font-size:16px;">Thước đo toàn diện</strong><div style="font-size:14.6px;margin-top:6px;line-height:1.35;">Đo cả tỷ lệ đúng 100% (ExpRate)<br/>lẫn số bước cần sửa (MED).</div></div>
  </div>
  {_footer("4 / 28")}
</div>

<!-- SLIDE 5 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 01 • KHOẢNG TRỐNG", "Vì sao chọn Đồ thị lưới thay cho Đồ thị ký tự?", "Tận dụng cấu trúc không gian ngay trên ảnh đặc trưng mà không cần khoanh khung từng chữ cái")}
  <div class="pic-frame" style="height:4.62in;"><img src="{u('ann_03_grid_vs_symbol.png')}" /></div>
  <div class="card soft-amber" style="margin-top:20px;font-size:15.8px;text-align:center;color:#0B1F3A;">
    <strong>Định vị đề tài:</strong> Kế thừa nền tảng TAMER (2025) để khảo sát việc kết hợp đồ thị lưới GAT và tọa độ 2D mà không cần nhãn khung ký tự.
  </div>
  {_footer("5 / 28")}
</div>

<!-- SLIDE 6 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 01 • MỤC TIÊU", "Bốn câu hỏi nghiên cứu & Phạm vi đề án", "Mỗi câu hỏi đều gắn trực tiếp với cặp mô hình đối chứng từ M1 đến M5")}
  <div style="display:grid;grid-template-columns:1.95fr 1fr;gap:24px;margin-top:18px;">
    <table style="margin-top:0;height:4.45in;font-size:14.2px;">
      <thead><tr><th>Câu hỏi nghiên cứu</th><th>So sánh</th><th>Thước đo</th><th>Thiết kế thử nghiệm</th></tr></thead>
      <tbody>
        <tr><td>1. Thêm GAT có vượt mô hình gốc?</td><td>M1 vs M3</td><td>ExpRate, MED</td><td>Dùng M1 làm mốc gốc</td></tr>
        <tr class="hl"><td>2. Tọa độ 2D đặt trước hay sau GAT?</td><td>M2 vs M3</td><td>ExpRate</td><td>Đổi duy nhất 1 yếu tố</td></tr>
        <tr><td>3. Thêm trọng số hướng giảm lỗi sửa?</td><td>M3 vs M4</td><td>MED, ≤2 lỗi</td><td>Đổi tổ hợp cấu hình</td></tr>
        <tr><td>4. Tăng 2 lớp định hướng tốt hơn?</td><td>M4 vs M5</td><td>ExpRate, MED</td><td>Kiểm chứng giới hạn</td></tr>
      </tbody>
    </table>
    <div style="display:flex;flex-direction:column;gap:20px;">
      <div class="card soft-blue" style="flex:1;"><strong style="color:#1D6FA5;font-size:17px;">✓ Trong phạm vi</strong><ul><li>Ảnh công thức viết tay tĩnh (1 kênh).</li><li>Kết hợp DenseNet và đồ thị lưới GAT.</li><li>Đánh giá lỗi &amp; làm ứng dụng demo.</li></ul></div>
      <div class="card soft-red" style="flex:1;"><strong style="color:#B91C1C;font-size:17px;">✕ Ngoài phạm vi</strong><ul><li>Không nhận nét vẽ thời gian thực.</li><li>Không khoanh khung từng ký tự.</li><li>Không giải kết quả phép toán.</li></ul></div>
    </div>
  </div>
  <div class="navy-bar">Mục tiêu cốt lõi: Xây dựng quy trình đồ thị lưới GAT minh bạch — báo cáo trung thực cả kết quả tốt lẫn cấu hình suy giảm.</div>
  {_footer("6 / 28")}
</div>

<!-- SLIDE 7 -->
{_divider("02", "Kiến trúc đề xuất:<br/>CNN–Đồ thị lưới GAT<br/>&amp; Bộ giải mã LaTeX", "Từ ảnh xám viết tay qua mạng đọc ảnh DenseNet,<br/>đồ thị lưới 8 hướng, tọa độ 2D đến chuỗi LaTeX", "• Quy trình 5 bước<br/>• Ảnh → LaTeX (không detect)<br/>• DenseNet &amp; Đồ thị lưới<br/>• Vị trí tọa độ 2D<br/>• Hướng định vị &amp; Giải mã", 7)}

<!-- SLIDE 8 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • KIẾN TRÚC", "Quy trình 5 bước: Ảnh xám → DenseNet → Đồ thị → Tọa độ 2D → LaTeX", "Điểm nhấn thiết kế nằm ở bước ④: gắn thông tin tọa độ 2D sau khi đồ thị GAT hoàn tất truyền tin")}
  <div class="pic-frame" style="height:4.30in;"><img src="{u('ann_04_pipeline_hero.png')}" /></div>
  <div style="display:grid;grid-template-columns:1fr 28px 1fr 28px 1fr 28px 1fr 28px 1fr;align-items:center;margin-top:20px;">
    <div class="card" style="text-align:center;border-color:#1D6FA5;padding:14px 8px;"><div style="font-size:15px;font-weight:800;color:#1D6FA5;">Bước 1</div><div style="font-size:13.8px;color:#1E293B;margin-top:6px;">Ảnh xám đầu vào<br/>+ mặt nạ nền trống</div></div>
    <div style="text-align:center;color:#D97706;font-weight:800;font-size:20px;">→</div>
    <div class="card" style="text-align:center;border-color:#1D6FA5;padding:14px 8px;"><div style="font-size:15px;font-weight:800;color:#1D6FA5;">Bước 2</div><div style="font-size:13.8px;color:#1E293B;margin-top:6px;">Trích xuất lưới<br/>đặc trưng 256 kênh</div></div>
    <div style="text-align:center;color:#D97706;font-weight:800;font-size:20px;">→</div>
    <div class="card" style="text-align:center;border-color:#1D6FA5;padding:14px 8px;"><div style="font-size:15px;font-weight:800;color:#1D6FA5;">Bước 3</div><div style="font-size:13.8px;color:#1E293B;margin-top:6px;">Truyền tin đồ thị<br/>8 hướng lân cận</div></div>
    <div style="text-align:center;color:#D97706;font-weight:800;font-size:20px;">→</div>
    <div class="card soft-green" style="text-align:center;border-width:2px;padding:14px 8px;"><div style="font-size:15px;font-weight:800;color:#15803D;">Bước 4</div><div style="font-size:13.8px;color:#15803D;font-weight:700;margin-top:6px;">Gắn tọa độ 2D<br/>(SAU bước GAT)</div></div>
    <div style="text-align:center;color:#D97706;font-weight:800;font-size:20px;">→</div>
    <div class="card" style="text-align:center;border-color:#1D6FA5;padding:14px 8px;"><div style="font-size:15px;font-weight:800;color:#1D6FA5;">Bước 5</div><div style="font-size:13.8px;color:#1E293B;margin-top:6px;">Giải mã ra<br/>chuỗi mã LaTeX</div></div>
  </div>
  {_footer("8 / 28")}
</div>

<!-- SLIDE 9 (MỚI) -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • CƠ CHẾ DỊCH ẢNH", "Từ ảnh viết tay ra LaTeX thế nào? (Không detect từng ký tự)", "Cơ chế Mã hóa – Giải mã dịch thẳng ảnh 2 chiều sang chuỗi LaTeX bằng cách sinh từng ký hiệu một")}
  <div class="pic-frame" style="height:4.46in;"><img src="{u('chart_08_img_to_latex_walkthrough.png')}" /></div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:22px;margin-top:18px;">
    <div class="card soft-green" style="padding:16px 20px;">
      <strong style="color:#15803D;font-size:16px;">✓ Bên trong mô hình (Mã hóa – Giải mã)</strong>
      <div style="font-size:14.2px;margin-top:6px;line-height:1.38;">KHÔNG khoanh khung từng chữ cái — dịch thẳng từ lưới đặc trưng ảnh 2D sang chuỗi LaTeX.</div>
    </div>
    <div class="card soft-amber" style="padding:16px 20px;">
      <strong style="color:#D97706;font-size:16px;">ℹ Vòng ngoài ứng dụng Demo (Slide 26)</strong>
      <div style="font-size:14.2px;margin-top:6px;line-height:1.38;">CHỈ dùng xử lý ảnh (OpenCV) tách riêng từng cụm công thức trên trang giấy có nhiều dòng.</div>
    </div>
  </div>
  {_footer("9 / 28")}
</div>

<!-- SLIDE 10 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • ĐỌC ẢNH CNN", "Bước 2: Trích xuất đặc trưng ảnh với DenseNet", "Đọc trọn vẹn cả nét mảnh (dấu chấm, dấu trừ) lẫn ngữ cảnh vùng rộng xung quanh ký hiệu")}
  <div class="pic-frame" style="height:4.62in;"><img src="{u('chart_densenet_tensor.png')}" /></div>
  <div class="card soft-blue" style="margin-top:20px;text-align:center;font-size:15.8px;color:#0B1F3A;"><strong>Vai trò kép:</strong> Giữ nét mảnh tầng nông + hiểu vùng rộng tầng sâu &nbsp;•&nbsp; Mặt nạ vùng đệm giúp bỏ qua phần nền trống thừa.</div>
  {_footer("10 / 28")}
</div>

<!-- SLIDE 10 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • ĐỒ THỊ LƯỚI", "Đồ thị lưới 8 hướng & Cơ chế chú ý GAT", "Mỗi ô trên bản đồ đặc trưng tự học cách ưu tiên thông tin từ những ô hàng xóm liên quan nhất")}
  <div style="display:grid;grid-template-columns:1.38fr 1fr;gap:24px;margin-top:16px;">
    <div class="pic-frame" style="height:5.52in;margin-top:0;"><img src="{u('ann_05_grid_8neighbor.png')}" /></div>
    <div style="display:flex;flex-direction:column;gap:22px;height:5.52in;justify-content:center;">
      <div class="card soft-amber" style="flex:1;padding:18px 22px;display:flex;flex-direction:column;justify-content:center;">
        <strong style="color:#D97706;font-size:18px;">1. Cấu trúc đồ thị</strong>
        <div style="font-size:15.6px;line-height:1.45;margin-top:8px;">Mỗi ô đặc trưng là 1 nút, nối với 8 ô xung quanh và chính nó để giữ lại đặc trưng gốc.</div>
      </div>
      <div class="card soft-red" style="flex:1;padding:18px 22px;display:flex;flex-direction:column;justify-content:center;">
        <strong style="color:#B91C1C;font-size:18px;">2. Xử lý vùng nền trống</strong>
        <div style="font-size:15.6px;line-height:1.45;margin-top:8px;">Ngắt hoàn toàn mọi kết nối tới vùng đệm để tránh lan truyền thông tin nhiễu.</div>
      </div>
      <div class="card soft-blue" style="flex:1;padding:18px 22px;display:flex;flex-direction:column;justify-content:center;">
        <strong style="color:#1D6FA5;font-size:18px;">3. Cơ chế chú ý (GAT)</strong>
        <div style="font-size:15.6px;line-height:1.45;margin-top:8px;">Tự học trọng số ưu tiên hàng xóm liên quan nhất (vd: tử số nối gạch phân số &amp; mẫu số).</div>
      </div>
    </div>
  </div>
  {_footer("11 / 28")}
</div>

<!-- SLIDE 11 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • PHÁT HIỆN CHÍNH", "Tọa độ 2D nên đặt trước GAT (M2) hay sau GAT (M3)?", "Thử nghiệm thay đổi duy nhất 1 yếu tố (cùng 2 lớp, 8 heads) làm rõ chênh lệch +1,33 điểm %")}
  <div class="pic-frame" style="height:4.64in;"><img src="{u('ann_06_pe_before_after.png')}" /></div>
  <div class="card soft-green" style="margin-top:20px;text-align:center;font-size:15.8px;color:#15803D;border-width:2px;"><strong>Kết luận thiết kế:</strong> Để GAT tổng hợp đặc trưng hình ảnh thuần túy trước, sau đó mới cộng tọa độ 2D ngay trước bước giải mã (+1,33 điểm %).</div>
  {_footer("12 / 28")}
</div>

<!-- SLIDE 12 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • MỞ RỘNG", "Thử nghiệm mở rộng: Thêm trọng số định hướng 9 chiều (M4 & M5)", "Gắn thêm 9 trọng số nhỏ để mô hình phân biệt rõ ô bên trên, bên dưới, trái, phải hay đường chéo")}
  <div class="pic-frame" style="height:4.64in;"><img src="{u('ann_07_bias_oversmooth.png')}" /></div>
  <div class="card soft-amber" style="margin-top:20px;text-align:center;font-size:14.8px;"><strong>Nhận xét thận trọng:</strong> M4 (1 lớp) giảm lỗi cần sửa (MED 2,06); M5 (2 lớp + hướng + dropout cao) khó hội tụ trong 100 epoch — cần tách thử nghiệm từng yếu tố.</div>
  {_footer("13 / 28")}
</div>

<!-- SLIDE 13 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 02 • GIẢI MÃ", "Bộ giải mã Transformer: Giữ cố định để so sánh công bằng", "Kế thừa trọn vẹn cơ chế giải mã từ mô hình gốc cho cả 5 cấu hình từ M1 đến M5")}
  <div class="pic-frame" style="height:4.64in;"><img src="{u('chart_decoder_arm.png')}" /></div>
  <div class="card soft-blue" style="margin-top:20px;text-align:center;font-size:15.8px;color:#0B1F3A;"><strong>3 điểm chính:</strong> Nhớ vùng đã đọc (tránh lặp/sót) &nbsp;•&nbsp; Học đọc 2 chiều &nbsp;•&nbsp; Giữ cố định cho cả M1–M5 (từ điển 113 ký hiệu).</div>
  {_footer("14 / 28")}
</div>

<!-- SLIDE 14 -->
{_divider("03", "Dữ liệu CROHME &amp;<br/>Cách thức thử nghiệm", "12.168 mẫu viết tay thật, bảng so sánh 5 mô hình M1–M5<br/>và thiết lập huấn luyện đồng nhất", "• 12.168 mẫu CROHME<br/>• 3 tập khác nhau ra sao?<br/>• Benchmark vs Ảnh tự chụp<br/>• Bảng 5 mô hình M1–M5<br/>• Thiết lập đồng nhất", 15)}

<!-- SLIDE 15 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 03 • DỮ LIỆU", "Bộ dữ liệu CROHME (12.168 mẫu) & 4 mẫu viết tay thật", "Sử dụng bộ dữ liệu chuẩn quốc tế với ảnh nét viết tay thực tế ở nhiều mức độ phức tạp")}
  <div class="pic-frame" style="height:4.64in;"><img src="{u('chart_01_crohme_splits.png')}" /></div>
  <div class="card soft-amber" style="margin-top:20px;text-align:center;font-size:15.5px;"><strong>Phân chia minh bạch:</strong> Tập 2014 dùng để chọn mô hình; hai tập 2016 (1.147 mẫu) và 2019 (1.199 mẫu) dùng để kiểm thử hoàn toàn độc lập.</div>
  {_footer("16 / 28")}
</div>

<!-- SLIDE 17 (MỚI) -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 03 • PHÂN TÍCH DỮ LIỆU", "Vì sao đánh giá 3 tập CROHME & Dữ liệu thực tế của học viên", "Kết hợp bộ chuẩn quốc tế (đo khách quan, chống ăn may) với ảnh trang giấy tự chụp ngoài đời thực")}
  <div class="pic-frame" style="height:4.62in;"><img src="{u('chart_01b_crohme_evolution_vs_real.png')}" /></div>
  <div class="card soft-blue" style="margin-top:18px;text-align:center;font-size:15.2px;color:#0B1F3A;"><strong>Kết hợp 2 lớp dữ liệu:</strong> CROHME chuẩn quốc tế để đo công bằng &amp; tổng quát hóa &nbsp;+&nbsp; Ảnh trang giấy tự chụp để chứng minh chạy được ngoài đời thực.</div>
  {_footer("17 / 28")}
</div>

<!-- SLIDE 18 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 03 • CẤU HÌNH THỬ NGHIỆM", "Bảng tổng hợp 5 cấu hình thực nghiệm (M1–M5)", "Cố định cùng ngân sách huấn luyện 100 epochs để so sánh công bằng trên cùng điểm dừng")}
  <div class="kpi4">
    <div style="background:#0B1F3A;color:#fff;border-radius:12px;padding:15px 12px;text-align:center;"><div style="font-size:22px;font-weight:800;">2 × T4 GPU</div><div style="font-size:13px;color:#E2E8F0;margin-top:6px;">Phần cứng huấn luyện (Kaggle)</div></div>
    <div style="background:#1D6FA5;color:#fff;border-radius:12px;padding:15px 12px;text-align:center;"><div style="font-size:22px;font-weight:800;">100 Epochs</div><div style="font-size:13px;color:#E2E8F0;margin-top:6px;">Ngân sách đồng nhất (1 lượt, seed = 7)</div></div>
    <div style="background:#0D9488;color:#fff;border-radius:12px;padding:15px 12px;text-align:center;"><div style="font-size:22px;font-weight:800;">Adadelta 1,0</div><div style="font-size:13px;color:#E2E8F0;margin-top:6px;">Tối ưu hóa cố định tốc độ học 1,0</div></div>
    <div style="background:#D97706;color:#fff;border-radius:12px;padding:15px 12px;text-align:center;"><div style="font-size:22px;font-weight:800;">Chọn tốt nhất</div><div style="font-size:13px;color:#FFFBEB;margin-top:6px;">Theo độ chính xác tập đánh giá</div></div>
  </div>
  <table style="margin-top:22px;font-size:14.2px;">
    <thead><tr><th>Mã</th><th>Vai trò cấu hình</th><th>Độ sâu GAT</th><th>Vị trí tọa độ 2D</th><th>Trọng số hướng &amp; Dropout</th></tr></thead>
    <tbody>
      <tr><td>M1</td><td>Mô hình gốc (không GAT)</td><td>Không dùng</td><td>Sau DenseNet</td><td>—</td></tr>
      <tr><td>M2</td><td>GAT cơ bản (tọa độ đặt trước)</td><td>2 lớp / 8 heads</td><td>TRƯỚC GAT</td><td>Không / 0,1</td></tr>
      <tr class="hl"><td>M3</td><td>GAT chính (tọa độ đặt sau)</td><td>2 lớp / 8 heads</td><td>SAU GAT</td><td>Không / 0,1</td></tr>
      <tr><td>M4</td><td>GAT định hướng nhẹ (1 lớp)</td><td>1 lớp / 4 heads</td><td>SAU GAT</td><td>9 hướng / 0,2</td></tr>
      <tr><td>M5</td><td>GAT định hướng sâu (2 lớp)</td><td>2 lớp / 8 heads</td><td>SAU GAT</td><td>9 hướng / 0,2</td></tr>
    </tbody>
  </table>
  <div class="card soft-blue" style="margin-top:20px;text-align:center;font-size:15.5px;color:#0B1F3A;">Toàn bộ mã nguồn, trọng số và tệp dự đoán của cả 5 mô hình đều được lưu trữ đầy đủ để đối chiếu khi Hội đồng yêu cầu.</div>
  {_footer("18 / 28")}
</div>

<!-- SLIDE 17 -->
{_divider("04", "Kết quả thực nghiệm,<br/>Phân tích lỗi &amp;<br/>Demo ứng dụng", "Đánh giá trên 3.332 mẫu thật CROHME và chạy thử ứng dụng<br/>số hóa công thức từ trang giấy", "• Tỷ lệ đúng (ExpRate)<br/>• Số bước sửa (MED)<br/>• Ý nghĩa chỉ số &amp; TAMER<br/>• Thay đổi từng bước M1→M5<br/>• 4 mẫu đúng, lỗi &amp; Demo", 19)}

<!-- SLIDE 18 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • KẾT QUẢ", "Tỷ lệ đúng hoàn toàn (ExpRate) qua 3 tập CROHME", "Đánh giá đồng bộ trên 3.332 mẫu kiểm thử với cùng ngân sách huấn luyện 100 epochs")}
  <div class="pic-frame" style="height:4.44in;"><img src="{u('chart_02_exprate_all_years.png')}" /></div>
  <div class="chips3">
    <div class="card" style="border-color:#0B1F3A;"><strong style="color:#0B1F3A;font-size:15.8px;">M1 (Gốc): 50,10%</strong><div style="font-size:14.2px;margin-top:6px;line-height:1.35;">Dẫn đầu trung bình 3 năm<br/>trong giới hạn 100 epoch</div></div>
    <div class="card" style="border-color:#1D6FA5;"><strong style="color:#1D6FA5;font-size:15.8px;">M3 (GAT chính): 49,17%</strong><div style="font-size:14.2px;margin-top:6px;line-height:1.35;">Tốt nhất nhóm có GAT; nhỉnh nhẹ<br/>trên tập độc lập 2016 (50,74%)</div></div>
    <div class="card" style="border-color:#B91C1C;"><strong style="color:#B91C1C;font-size:15.8px;">M5 (2 lớp hướng): 43,35%</strong><div style="font-size:14.2px;margin-top:6px;line-height:1.35;">Suy giảm rõ rệt cả 3 tập<br/>(đặc biệt tập 2019 còn 37,70%)</div></div>
  </div>
  {_footer("20 / 28")}
</div>

<!-- SLIDE 19 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • SỐ BƯỚC SỬA", "Số bước cần sửa tay (MED) & Tỷ lệ gần đúng (≤1, ≤2 lỗi)", "Khi công thức chưa khớp 100%, khoảng cách chỉnh sửa phản ánh sát công sức hậu kiểm thực tế")}
  <div class="pic-frame" style="height:4.64in;"><img src="{u('chart_03_med_and_thresholds.png')}" /></div>
  <div class="card soft-green" style="margin-top:20px;text-align:center;font-size:15.2px;color:#15803D;"><strong>Góc nhìn người dùng:</strong> Khi công thức chưa khớp 100%, M4 đạt trung bình lỗi thấp nhất (2,06 bước sửa) và M3 tốt nhất trên tập mới nhất 2019 (2,02 bước sửa).</div>
  {_footer("21 / 28")}
</div>

<!-- SLIDE 22 (MỚI) -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • ĐỐI CHIẾU & Ý NGHĨA", "Giá trị thực tế của MED & So sánh minh bạch với bài báo gốc", "ExpRate vẫn là chỉ số số 1 — MED bổ sung góc nhìn công sức sửa tay và lý giải 3 đóng góp thực chất")}
  <div class="pic-frame" style="height:4.62in;"><img src="{u('chart_03b_exprate_vs_med_meaning.png')}" /></div>
  <div class="card soft-amber" style="margin-top:18px;text-align:center;font-size:15.0px;"><strong>Thẳng thắn khoa học:</strong> ExpRate vẫn là chỉ số số 1 (M1 dẫn đầu trong 100 epoch) — đề án đóng góp ở nguyên tắc kiến trúc, giảm vỡ lỗi nặng và ứng dụng thực tế.</div>
  {_footer("22 / 28")}
</div>

<!-- SLIDE 23 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • SO SÁNH BƯỚC", "Mức tăng giảm độ chính xác khi chuyển đổi giữa các cấu hình", "Chỉ bước M2 → M3 thay đổi duy nhất 1 yếu tố; các bước còn lại thay đổi đồng thời nhiều yếu tố")}
  <div class="pic-frame" style="height:4.64in;"><img src="{u('chart_04_ablation_waterfall.png')}" /></div>
  <div class="card soft-amber" style="margin-top:20px;text-align:center;font-size:15.2px;"><strong>Thông điệp chính:</strong> Bước chuyển M2 → M3 (+1,33%) là bằng chứng rõ ràng nhất vì chỉ đổi đúng vị trí tọa độ 2D; cần lặp 3–5 lượt để kiểm định thống kê.</div>
  {_footer("23 / 28")}
</div>

<!-- SLIDE 21 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • VÍ DỤ THỰC TẾ", "4 biểu thức THẬT (2019): M3 đúng 100%, M1 & M2 đều sai", "Ví dụ điển hình cho thấy khi đặt tọa độ sau GAT, M3 xử lý tốt các cấu trúc lồng nhau")}
  <div class="pic-frame" style="height:5.52in;"><img src="{u('chart_05_real_m3_wins.png')}" /></div>
  {_footer("24 / 28")}
</div>

<!-- SLIDE 22 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • PHÂN TÍCH LỖI", "625 lỗi của M3 (2019): 57,8% là lỗi nhẹ (chỉ sửa 1–2 ký tự)", "239 mẫu sai 1 ký tự (38,2%) + 122 mẫu sai 2 ký tự (19,5%)  •  Trung bình nhóm sai chỉ 3,88 bước")}
  <div class="pic-frame" style="height:2.78in;"><img src="{u('chart_06_m3_error_profile.png')}" /></div>
  <div class="pic-frame" style="height:2.62in;margin-top:18px;"><img src="{u('chart_07a_real_m3_errors.png')}" /></div>
  {_footer("25 / 28")}
</div>

<!-- SLIDE 23 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 04 • ỨNG DỤNG DEMO", "Ứng dụng thử nghiệm: Trợ lý số hóa công thức từ trang giấy", "Chụp trang giấy → Làm sạch ảnh → Nhận dạng bằng M4/M3 → Xem trước LaTeX & sửa nhanh")}
  <div class="pic-frame" style="height:4.16in;"><img src="{u('chart_07b_demo_pipeline_real.png')}" /></div>
  <div class="chips3">
    <div class="card" style="border-color:#1D6FA5;"><strong style="color:#1D6FA5;font-size:16px;">Tách trang ≠ Tách ký tự</strong><div style="font-size:14.5px;margin-top:8px;line-height:1.38;">Chỉ tự khoanh vùng công thức<br/>trên trang giấy, không cắt chữ.</div></div>
    <div class="card" style="border-color:#0D9488;"><strong style="color:#0D9488;font-size:16px;">Vì sao mặc định M4?</strong><div style="font-size:14.5px;margin-top:8px;line-height:1.38;">Nhẹ hơn (1 lớp), chạy nhanh<br/>và ít lỗi cần sửa nhất (2,06).</div></div>
    <div class="card" style="border-color:#D97706;"><strong style="color:#D97706;font-size:16px;">Hỗ trợ sửa nhanh</strong><div style="font-size:14.5px;margin-top:8px;line-height:1.38;">Trợ lý nhập liệu LaTeX kèm<br/>khung xem trước trực quan.</div></div>
  </div>
  {_footer("26 / 28")}
</div>

<!-- SLIDE 24 -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHẦN 05 • TỔNG KẾT", "Tổng kết đóng góp, Hạn chế & Hướng phát triển", "Hoàn thiện độ tin cậy thực nghiệm trước khi mở rộng sang đồ thị thưa tiết kiệm bộ nhớ")}
  <div class="grid2" style="grid-template-columns:1.01fr 0.99fr;gap:24px;margin-top:16px;">
    <div style="display:flex;flex-direction:column;gap:20px;">
      <div class="pic-frame" style="height:3.04in;margin-top:0;"><img src="{u('ann_08_sparse_future.png')}" /></div>
      <div class="card" style="border-color:#D97706;height:2.28in;">
        <strong style="color:#D97706;font-size:16.5px;">Hướng phát triển ưu tiên</strong>
        <ul>
          <li><strong>1. Đáng tin cậy hơn:</strong> Tách tập chọn mô hình, chạy lặp 3–5 lượt.</li>
          <li><strong>2. Tách lẻ yếu tố:</strong> Thử nghiệm riêng từng thay đổi nhỏ.</li>
          <li><strong>3. Đồ thị thưa:</strong> Giảm bộ nhớ, nối cặp ngoặc ở xa.</li>
          <li><strong>4. Huấn luyện dài:</strong> Tăng epoch kèm giảm tốc độ học.</li>
        </ul>
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:20px;">
      <div class="card soft-green" style="height:2.66in;">
        <strong style="color:#15803D;font-size:17px;">✓ 4 Đóng góp chính</strong>
        <ul style="margin-top:12px;">
          <li><strong>Hệ thống:</strong> Quy trình CNN–GAT + ứng dụng thực tế.</li>
          <li><strong>Thiết kế:</strong> Đặt tọa độ 2D sau GAT (+1,33%).</li>
          <li><strong>Đánh giá:</strong> Đo cả độ đúng lẫn công sức sửa tay.</li>
          <li><strong>Minh bạch:</strong> Báo cáo cả cấu hình chưa đạt kỳ vọng.</li>
        </ul>
      </div>
      <div class="card soft-red" style="height:2.66in;">
        <strong style="color:#B91C1C;font-size:17px;">⚠ 4 Hạn chế thẳng thắn</strong>
        <ul style="margin-top:12px;">
          <li><strong>Ngân sách:</strong> Mới chạy 1 lượt trong 100 epochs.</li>
          <li><strong>Tổ hợp:</strong> M4, M5 đổi nhiều yếu tố cùng lúc.</li>
          <li><strong>Tập 2014:</strong> Dùng chung chọn mô hình và kiểm thử.</li>
          <li><strong>Bộ nhớ:</strong> Kết nối dày tốn bộ nhớ GPU với ảnh dài.</li>
        </ul>
      </div>
    </div>
  </div>
  {_footer("27 / 28")}
</div>

<!-- SLIDE 25: Closing Hero -->
<div class="slide hero">
  <img class="bg" src="{u('img_01_cover_bg.jpg')}" />
  <img class="bg" src="{u('cover_scrim_left.png')}" />
  <div class="accent-bar"></div>
  <div class="content">
    <div class="logo-wrap">
      <div class="logo-circle"><img src="{u('logo_hcmute.png')}" /></div>
      <div>
        <div style="font-size:15px;font-weight:800;color:#BAE6FD;">TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP. HỒ CHÍ MINH</div>
        <div style="font-size:13px;font-weight:700;color:#FDE68A;margin-top:4px;">Đề án Thạc sĩ Khoa học Máy tính — Đợt 4/2026</div>
      </div>
    </div>
    <h1 style="margin:62px 0 18px;font-size:40px;line-height:1.22;">XIN TRÂN TRỌNG CẢM ƠN<br/>QUÝ THẦY CÔ TRONG HỘI ĐỒNG!</h1>
    <p style="font-size:19px;color:#E2E8F0;line-height:1.5;margin:0;">Em rất mong nhận được những ý kiến đóng góp quý báu<br/>và câu hỏi phản biện từ Hội đồng.</p>
    <div style="margin-top:40px;background:rgba(21,50,91,0.92);border:1.8px solid #D97706;border-radius:12px;padding:20px 26px;font-size:15.5px;color:#FDE68A;line-height:1.7;">
      Phan Hoàng Khải (2531308) &nbsp;•&nbsp; GVHD: TS. Bùi Mạnh Quân<br/>
      Sẵn sàng trình diễn trực tiếp ứng dụng và đối chiếu<br/>
      mã nguồn, số liệu khi Hội đồng yêu cầu.
    </div>
  </div>
  <div class="div-pg">28 / 28</div>
</div>

<!-- SLIDE 26: Hidden Q&A Appendix -->
<div class="slide">
  <div class="topbar"></div>
  {_header("PHỤ LỤC Q&A (ẨN)", "Bảng số liệu đóng băng M1–M5 & 4 câu chốt phản biện", "Chỉ mở khi Hội đồng hỏi sâu từng năm CROHME — khớp 100% RESULTS_FREEZE.md & pred_*.json")}
  <table style="font-size:12.2px;margin-top:16px;">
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
  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:22px;margin-top:24px;">
    <div class="card" style="border-color:#1D6FA5;height:1.72in;"><strong style="color:#0B1F3A;font-size:14.2px;">Q1. Đối chiếu cặp M1 vs M3 (2019)?</strong><div style="font-size:13.5px;margin-top:10px;line-height:1.42;">Cùng đúng: 434 mẫu.<br/>Chỉ M3 đúng: 140 mẫu.<br/>Chỉ M1 đúng: 148 mẫu.</div></div>
    <div class="card" style="border-color:#1D6FA5;height:1.72in;"><strong style="color:#0B1F3A;font-size:14.2px;">Q2. Sao M4 MED &lt; M1 dù ≤2 thấp hơn?</strong><div style="font-size:13.5px;margin-top:10px;line-height:1.42;">Nhóm lỗi nặng (≥3) M4 ít sai<br/>kéo dài hơn M1 ở cả 3 năm<br/>(2019: 7,33 vs 7,73).</div></div>
    <div class="card" style="border-color:#1D6FA5;height:1.72in;"><strong style="color:#0B1F3A;font-size:14.2px;">Q3. Sao M3 sống khỏe còn M5 sập?</strong><div style="font-size:13.5px;margin-top:10px;line-height:1.42;">M5 thêm bias + tăng dropout<br/>0,1→0,2 trên 2 tầng, khó hội<br/>tụ trong 100 ep cố định LR.</div></div>
    <div class="card" style="border-color:#1D6FA5;height:1.72in;"><strong style="color:#0B1F3A;font-size:14.2px;">Q4. Tập 2014 val=test?</strong><div style="font-size:13.5px;margin-top:10px;line-height:1.42;">Selection bias riêng 2014;<br/>tập 2016 (1.147) và 2019<br/>(1.199) hoàn toàn độc lập.</div></div>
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
