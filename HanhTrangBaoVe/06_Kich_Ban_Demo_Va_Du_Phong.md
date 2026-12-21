# Kịch bản Demo Live & Phương án Dự phòng (Đã kiểm chứng thực tế)

> Cập nhật sau khi chạy kiểm thử End-to-End **thật** trên máy Mac hiện tại với cả 3 checkpoint `.ckpt` (`M4`, `M3`, `M5`).

---

## 1. Kiến trúc Demo (`App/`)

| Thành phần | Địa chỉ | Chức năng |
| --- | --- | --- |
| **Model Server thật** | `http://127.0.0.1:7860` | Chạy `real_m4_server.py`, preload **M4** (`4_Coord_Aware_GAT_1L_4H`), lazy-load & cache **M3** (`3_Corrected_GNN_PE_After`) và **M5** (`5_Coord_Aware_GAT_2L_8H`) trên CPU ổn định (`~1s–2,3s`/công thức). |
| **Backend API** | `http://127.0.0.1:8000` | FastAPI + OpenCV: khử bóng nền (không dùng `CLAHE`), tách vùng công thức trang, chuẩn hóa CROHME (nền đen nét trắng **giữ anti-aliasing**), gọi model thật, kiểm ngoặc LaTeX, so sánh song song `M4 vs M3`, xuất dataset ZIP. |
| **Frontend UI** | `http://localhost:5173` | React + Vite + Konva + KaTeX: chọn mẫu `DataDemo` **1-click**, xem 4 lớp tiền xử lý, sửa bbox, so sánh `M4 vs M3`, hậu kiểm LaTeX tức thì với KaTeX. |

---

## 2. Cách chạy nhanh trước giờ bảo vệ (1 lệnh duy nhất)

Mở Terminal và chạy:

```bash
cd /Users/macbookprom1max/Projects/CNN-GNN-HMER
./App/start_demo.sh
```

Script tự động:
1. Kiểm tra cổng `7860`, `8000`, `5173`.
2. Khởi chạy Model Server thật (chờ `ok: true` với checkpoint `M4`).
3. Khởi chạy FastAPI Backend (`:8000`).
4. Khởi chạy React Frontend (`http://localhost:5173`).
5. Nhấn **`Ctrl+C`** để tắt sạch cả 3 dịch vụ cùng lúc.

> **Mẹo sân khấu:** Nên mở sẵn `./App/start_demo.sh` và tải `http://localhost:5173` trước khi bước vào phần demo ~2 phút. M4 đã được preload sẵn; bấm **So sánh M4 vs M3** 1 lần ở hậu trường nếu muốn M3 cũng nằm sẵn trong RAM.

---

## 3. Bảng kết quả kiểm thử thực tế trên `DataDemo/` (CPU Apple Silicon)

| Ảnh mẫu | Đặc điểm | Số vùng OpenCV | Kết quả **M4** (mặc định) | Kết quả **M3** (mô hình chính) | Xếp hạng Demo |
| --- | --- | :---: | --- | --- | --- |
| **`anh03.jpg`** | Tích phân + phân số (`∫ x² dx = x³/3 + C`) | 2 *(vùng #2 chính)* | **100% đúng** (`95,4%`, `~0,96–1,26s`) | **100% đúng** (`85,8%`, `~1,00–1,15s`) | **★ Mẫu vàng số 1** |
| **`anh04.jpg`** | Hằng đẳng thức giấy thật (`(a+b)² = a²+2ab+b²`) | 1 | **100% đúng** (`99,9%`, `~2,33s`) | **100% đúng** (`95,0%`, `~2,10s`) | **★ Mẫu vàng số 2** |
| **`anh04_crohme_h128_black.png`** | Ảnh chuẩn CROHME nền đen nét trắng | 1 | **100% đúng** (`100,0%`, `~1,89s`) | **100% đúng** (`92,3%`, `~1,79s`) | **★ Đối chứng parity** |
| **`anh05.jpg`** | Giấy in xuyên thấu chữ mặt sau (2 dòng) | 2 | Dòng 1 **100% đúng** (`99,7%`); Dòng 2 lệch đầu dòng (`39,4%`) | Dòng 1 **100% đúng** (`98,7%`); **Dòng 2 100% đúng** (`85,5%`, `~1,75s`) | **★ So sánh M3 vs M4 cực đắt** |
| **`anh02.jpg`** | Có bóng đổ đậm (`a³+b³=(a+b)(a²-ab+b²)`) | 3 *(vùng #2 chính)* | Thiếu đúng **1 dấu `(`** (`MED = 1`, tự báo `syntax_error`, `80,7%`) | Lệch đúng **1 token `\neq`** (`MED = 1`, `90,0%`) | Minh họa hậu kiểm 2 giây (`57,8%` lỗi `≤ 2` ký tự) |
| **`anh01.jpg`** | Trang 3 dòng (Nhị thức Newton + 2 tích phân) | 3 *(cần tách dòng 2–3 nếu demo)* | Nhận được cấu trúc tổng quát nhưng nhiễu với biểu thức quá dài | Tương tự | Ca khó (không nên chọn mở màn) |
| **`anh06.jpg`** | Tích phân có 2 cận phân số lồng nhau | 1 | Bị nén cận quá nhỏ ở `h=128` | Bắt được khung `\int` + cận trên gần đúng | Ca khó — dùng trả lời phản biện trung thực về giới hạn độ phân giải |

---

## 4. Kịch bản demo 90 giây trên sân khấu (gọn — đúng trọng tâm)

1. **Mở đầu (10s):** Chỉ vào thanh trên cùng — chấm xanh **`Model thật: Sẵn sàng (CPU)`** và câu phụ đề *"OpenCV tách vùng trang · DenseNet + Coord-Aware GAT + TAMER"* để khẳng định rõ ranh giới: **OpenCV chỉ tách vùng trên trang**, còn **bên trong model không cắt ký tự**.
2. **Demo chính — `anh03.jpg` (35s):**
   - Nhấp **1-click** mẫu **`Tích phân + phân số` (`anh03.jpg`)** ở cột trái → OpenCV tự khử nền và khoanh chuẩn vùng `#2`.
   - Bấm **`Nhận dạng AI (M4)`** → hiện ảnh **`4. Chuẩn CROHME`** nền đen nét trắng + công thức KaTeX **`∫ x² dx = x³/3 + C`** (`~1 giây`, độ tin cậy `95,4%`).
   - Bấm **`So sánh M4 vs M3`** → hai mô hình đều trả đúng 100% trên cùng một crop chuẩn CROHME.
3. **Demo giá trị thực tiễn — `anh05.jpg` hoặc `anh02.jpg` (30s):**
   - Bấm **`Xuyên thấu mặt sau` (`anh05.jpg`)** → OpenCV vẫn lọc sạch chữ mặt sau; ở dòng 2 cho thấy rõ **M3** nhận đúng `(a-b)(a+b)=a²-b²` trong khi **M4** lệch đầu dòng (so sánh khách quan!).
   - Hoặc bấm **`Ảnh có bóng đổ đậm` (`anh02.jpg`)** → chỉ ra mô hình chỉ lệch **1 ký tự** (`MED = 1`) và sửa trực tiếp ngay trong ô **`Sửa nhanh LaTeX`** (KaTeX cập nhật tức thì → minh chứng `57,8%` lỗi sửa trong 2 giây).
4. **Kết (15s):** Nhắc lại rằng nếu hội đồng muốn thử ảnh viết tay mới, chỉ cần bấm **`Upload ảnh`** ngay trên topbar.

---

## 5. Phương án dự phòng (khi có sự cố)

1. **Cổng `7860/8000/5173` bị chiếm:** `lsof -nP -iTCP:7860 -sTCP:LISTEN` rồi `kill <PID>` và chạy lại `./App/start_demo.sh`.
2. **Phòng thi không có Internet:** Toàn bộ font KaTeX, checkpoint `M4/M3/M5`, ảnh mẫu `DataDemo` và từ điển `dictionary.txt` đều nằm **100% offline trên máy** — không cần Wi-Fi!
3. **Phương án dự phòng cuối (nếu máy treo):** Chuyển sang Slide trình chiếu (`HanhTrangBaoVe/Slide_Trinh_Chieu/BaoVe_ThacSi_PhanHoangKhai.pptx`) có sẵn các hình/video 60 FPS của `anh03.jpg`, `anh01.jpg`, `anh05.jpg`.

---

## 6. Ghi chú kỹ thuật đã xử lý trong lần kiểm thử này

- **Lỗi môi trường:** Đã pin `pytorch-lightning>=1.9,<2.0`, `torchmetrics>=0.7,<0.12`, `setuptools<81`, `packaging<25` trong `App/backend/requirements.txt` và tự giải nén `dictionary.txt` từ `CROHME.zip`.
- **Lỗi tiền xử lý `CLAHE`:** Code cũ khuếch đại chữ mờ mặt sau và nhiễu hạt giấy (`anh01.jpg` từng ra **23 bbox nhiễu**). Đã thay bằng Gaussian background division + adaptive threshold `C=22` kết hợp Otsu mask → `anh03`, `anh04`, `anh05`, `anh06` tách sạch đúng từng biểu thức.
- **Lỗi ép ngưỡng nhị phân cứng `gray > 127`:** Code cũ biến `anh04_crohme_h128_black.png` từ chữ `a` thành chữ `x`. Đã giữ nguyên anti-aliased grayscale nền đen nét trắng → đạt lại **100,0% chính xác**.
- **Lỗi xung đột phím tắt:** Khi gõ sửa LaTeX trong `<textarea>`, trước đây các phím `a/r/s/m/Space` kích hoạt nhầm hành động. Đã chặn hoàn toàn khi focus trong `input`/`textarea`/`select`.
- **Checkpoint `M3`:** Chỉ thiếu 2 tensor `rel_bias` (khởi tạo `0.0` trong `GATLayer`, tương đương toán học 100% với bản PE sau GAT không có `rel_bias`).
