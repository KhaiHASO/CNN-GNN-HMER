"""Orchestrator to generate all PPTX, PDF, and official thesis assets in HanhTrangBaoVe."""

from __future__ import annotations

import shutil
from pathlib import Path

from pdf_builder import build_a4_handbook_pdf, build_cheat_sheet_pdf, build_presentation_pdf
from pptx_builder import build_pptx

DRIVE_DE_AN_PDF = Path(
    "/Users/macbookprom1max/Library/CloudStorage/GoogleDrive-khaikhai331@gmail.com/"
    "My Drive/THAC-SI/LUAN VAN TOT NGHIEP/HO_SO_DANG_KY_BAO_VE_DOT_4_2026/01_DeAn/DeAn.pdf"
)


def main() -> None:
    ht_root = Path(__file__).resolve().parents[1]
    slide_dir = ht_root / "Slide_Trinh_Chieu"
    pdf_dir = ht_root / "Tai_Lieu_In_PDF"
    slide_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    pptx_out = slide_dir / "Slide_BaoVe_CNN_GNN_HMER_Chuan.pptx"
    slide_pdf_out = slide_dir / "Slide_BaoVe_CNN_GNN_HMER_Chuan.pdf"
    cheat_pdf_out = pdf_dir / "01_To_Ghi_Nho_1_Trang_CheatSheet.pdf"
    script_pdf_out = pdf_dir / "02_Kich_Ban_Thuyet_Trinh_Va_Demo.pdf"
    qa_pdf_out = pdf_dir / "03_Cam_Nang_Top_30_Cau_Hoi_Va_Truy_Vet_Code.pdf"
    thesis_pdf_out = pdf_dir / "04_DeAn_BanNop_ChinhThuc.pdf"

    print("1/5 Building editable 25-slide (+1 Q&A) PPTX with OOXML animations...")
    build_pptx(pptx_out)
    print(f"    -> {pptx_out} ({pptx_out.stat().st_size} bytes)")

    print("2/5 Building 25-slide (+1 Q&A) presentation PDF...")
    build_presentation_pdf(slide_pdf_out)
    print(f"    -> {slide_pdf_out} ({slide_pdf_out.stat().st_size} bytes)")

    print("3/5 Building 2-page A4 Cheat Sheet PDF...")
    build_cheat_sheet_pdf(cheat_pdf_out)
    print(f"    -> {cheat_pdf_out} ({cheat_pdf_out.stat().st_size} bytes)")

    print("4/5 Building print-ready A4 handbooks (Script+Demo, Top30+Code)...")
    build_a4_handbook_pdf(
        "Kịch Bản Thuyết Trình, Demo & Checklist Bảo Vệ (22/12/2026)",
        "Phan Hoàng Khải (2531308) | GVHD: TS. Bùi Mạnh Quân | Đề án Thạc sĩ KHMT — HCMUTE",
        [
            ht_root / "02_Kich_Ban_Thuyet_Trinh_12_Phut.md",
            ht_root / "06_Kich_Ban_Demo_Va_Du_Phong.md",
            ht_root / "README.md",
        ],
        script_pdf_out,
    )
    print(f"    -> {script_pdf_out} ({script_pdf_out.stat().st_size} bytes)")

    build_a4_handbook_pdf(
        "Cẩm Nang Top 30 Câu Hỏi Hội Đồng & Truy Vết Mã Nguồn",
        "Phan Hoàng Khải (2531308) | Đối chiếu trực tiếp DeAn.pdf & repo KhaiHASO/CNN-GNN-HMER",
        [
            ht_root / "04_Top_30_Cau_Hoi_Sat_Thu_Hoi_Dong.md",
            ht_root / "05_So_Tay_Truy_Vet_Code_Va_Cong_Thuc.md",
        ],
        qa_pdf_out,
    )
    print(f"    -> {qa_pdf_out} ({qa_pdf_out.stat().st_size} bytes)")

    print("5/5 Copying official submitted DeAn.pdf...")
    if DRIVE_DE_AN_PDF.exists():
        shutil.copy2(DRIVE_DE_AN_PDF, thesis_pdf_out)
        print(f"    -> {thesis_pdf_out} ({thesis_pdf_out.stat().st_size} bytes)")
    else:
        raise FileNotFoundError(f"Missing official thesis PDF: {DRIVE_DE_AN_PDF}")


if __name__ == "__main__":
    main()
