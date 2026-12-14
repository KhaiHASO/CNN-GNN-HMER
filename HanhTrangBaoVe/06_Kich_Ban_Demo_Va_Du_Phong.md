# Kịch Bản Chạy Demo Trực Tiếp & Phương Án Dự Phòng (Plan B)

> [!IMPORTANT]
> **Mục tiêu thực tế:** Demo là **điểm cộng trực quan** minh họa cách mô hình `CNN-GNN-HMER` đọc ảnh viết tay và xuất LaTeX/render KaTeX. Tuy nhiên, không bao giờ để sự cố máy chiếu/môi trường làm mất bình tĩnh — luôn chuẩn bị sẵn **Video Demo quay trước (Plan B)**.

---

## 1. Kiến trúc Demo trong `App/`

Hệ thống `Expression Page Explorer` gồm **3 tiến trình cục bộ**:
1. **Model Server (`7860`):** `App/backend/tools/real_m4_server.py` — nạp checkpoint `LitTAMER` thật (`M4` mặc định, hoặc chuyển sang `M3` qua biến môi trường `M4_CKPT_PATH`).
2. **App Backend (`8000`):** `App/backend/app/main.py` (FastAPI) — quản lý ảnh trang giấy, quét OpenCV tách bbox biểu thức, chuẩn hóa bitmap nền đen chữ trắng, gọi sang cổng `7860` để nhận LaTeX và validate cú pháp.
3. **Frontend (`5173`):** `App/frontend/` (React + Vite + Konva + KaTeX) — giao diện vẽ/chỉnh bbox, xem LaTeX và công thức render trực tiếp.

**Checkpoints sẵn có trong repo (đã tải qua Git LFS):**
- **M3 (Mô hình chính luận văn):** `chuyende_tamer_temp/KetQua/3_Corrected_GNN_PE_After/checkpoints/best_model.ckpt` (`97 MB`)
- **M4 (Mặc định của server vì MED thấp nhất `2,06`):** `chuyende_tamer_temp/KetQua/4_Coord_Aware_GAT_1L_4H/checkpoints/best_model.ckpt` (`96 MB`)

---

## 2. Lệnh cài đặt & khởi chạy trên macOS Apple Silicon (Chạy thử ngày 18–19/12)

*(Vì mới clone repo, chưa có `.venv` và `node_modules` — cần chạy bước cài đặt 1 lần trước ngày bảo vệ).*

### Bước 1: Cài môi trường Python & Node.js (chạy 1 lần)
```bash
cd /Users/macbookprom1max/Projects/CNN-GNN-HMER/App/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ../../chuyende_tamer_temp/1-cnn-gnn

cd /Users/macbookprom1max/Projects/CNN-GNN-HMER/App/frontend
npm install
```
*(Lưu ý quan trọng: vì macOS không có CUDA, khi chạy `real_m4_server.py`, `torch.cuda.is_available()` trả về `False` nên server tự động chạy trên `cpu` — đủ mượt cho từng biểu thức đơn lẻ, thường mất ~0.5–2 giây/biểu thức).*

### Bước 2: Mở 3 cửa sổ Terminal để chạy Demo

**Terminal 1 — Model Server (Cổng `7860`):**
```bash
cd /Users/macbookprom1max/Projects/CNN-GNN-HMER/App/backend
source .venv/bin/activate
# Mặc định chạy M4 (MED tốt nhất); muốn demo M3 thì bỏ comment dòng dưới:
# export M4_CKPT_PATH="/Users/macbookprom1max/Projects/CNN-GNN-HMER/chuyende_tamer_temp/KetQua/3_Corrected_GNN_PE_After/checkpoints/best_model.ckpt"
uvicorn tools.real_m4_server:app --host 127.0.0.1 --port 7860
```
Kiểm tra nhanh model đã nạp thành công:
```bash
curl http://127.0.0.1:7860/health
```
*(Phải trả về `"ok": true` và đường dẫn checkpoint).*

**Terminal 2 — App Backend (Cổng `8000`):**
```bash
cd /Users/macbookprom1max/Projects/CNN-GNN-HMER/App/backend
source .venv/bin/activate
export M4_BACKEND=local_http
export M4_API_URL=http://127.0.0.1:7860/recognize
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 3 — Frontend UI (Cổng `5173`):**
```bash
cd /Users/macbookprom1max/Projects/CNN-GNN-HMER/App/frontend
npm run dev
```
Mở trình duyệt tại `http://localhost:5173`.

---

## 3. Kịch bản trình diễn 90 giây trước Hội đồng

1. **Chọn 1 ảnh mẫu sạch đã test thành công trước từ `DataDemo/`** (`anh01.jpg`..`anh06.jpg`, hoặc `anh04_crohme_h128_black.png`).
2. **Bước 1 (15s):** Upload ảnh vào app $\rightarrow$ giải thích nhanh bước OpenCV tự động dò vùng biểu thức trên trang giấy (nhấn mạnh đây là tách biểu thức cấp trang giấy, không phải nhận diện ký hiệu).
3. **Bước 2 (20s):** Chọn 1 biểu thức đơn đã được tách $\rightarrow$ cho Hội đồng thấy ảnh sau chuẩn hóa nền đen chữ trắng chuẩn CROHME.
4. **Bước 3 (35s):** Bấm nhận dạng $\rightarrow$ hiển thị chuỗi LaTeX thô và công thức render bằng KaTeX.
5. **Bước 4 (20s — Xử lý tình huống thông minh nếu có lỗi 1 ký tự):**
   - Nếu ra đúng 100%: *"Hệ thống đã giải mã khớp hoàn toàn cấu trúc phân số/căn thức sang LaTeX."*
   - Nếu lệch 1 ký tự (ví dụ nhầm chữ hoa/thường hoặc `m/n`): *"Kính thưa Hội đồng, đây chính là ví dụ thực tế minh họa cho phần phân tích lỗi ở Chương 5: cấu trúc phân thức/căn thức được giữ nguyên và chỉ lệch 1 token (edit=1), người dùng có thể sửa trực tiếp ngay trên giao diện trong 2 giây thay vì phải gõ lại toàn bộ mã LaTeX."*

---

## 4. Phương án dự phòng (Plan B — Bắt buộc chuẩn bị trước 21/12)

1. **Quay màn hình 1 video `.mp4` dài 60–90 giây** ghi lại toàn bộ luồng chạy thành công trên `DataDemo/`, đặt tên `Demo_Backup_CNN_GNN_HMER.mp4`, lưu cả trên Desktop và trong USB.
2. **Chụp sẵn 3 ảnh màn hình** kết quả nhận dạng đẹp (kèm chuỗi LaTeX & KaTeX) và **3 ảnh các ca lỗi mẫu** trong `errors_2019.json` để mở ngay nếu không tiện chuyển cửa sổ.
3. **Trước 07:45 sáng 22/12:** Bật sẵn cả 3 terminal ở nhà/tại phòng chờ nếu có pin tốt, chạy thử 1 lượt `anh04` trước để mô hình warm-up sẵn trên RAM. Nếu mạng/máy có sự cố lúc bảo vệ, bật ngay video `Demo_Backup_CNN_GNN_HMER.mp4` và thuyết minh đè lên video — tuyệt đối không loay hoay debug terminal trước mặt Hội đồng!
