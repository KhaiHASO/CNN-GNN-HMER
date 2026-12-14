# Kiểm Toán Chi Tiết 16 Slide Hiện Có (`CNN-GNN_Handwritten_Math_Recognition.pptx`)

**Nguồn kiểm toán:** `TrinhChieu/CNN-GNN_Handwritten_Math_Recognition.pptx` (gồm 16 slide dạng ảnh PNG phẳng `ppt/media/image1.png`..`image16.png`, không có text XML chỉnh sửa trực tiếp).  
**Đối chiếu chuẩn:** `DeAn.pdf` (bản nộp 13/08/2026) và `00_Thesis_Control/RESULTS_FREEZE.md`.

---

## 1. Tin vui & Cảnh báo tổng quát

- **Tin vui:** Toàn bộ số liệu định lượng trên 16 slide **đều đã được cập nhật theo bản đóng băng mới nhất** (M1 ExpRate `50.10%` / MED `2.10`, M2 `47.84%` / `2.21`, M3 `49.17%` / `2.14`, M4 `48.98%` / `2.06`, M5 `43.35%` / `2.65`; CROHME `12,168` mẫu = `8,836 + 986 + 1,147 + 1,199`; phân bố lỗi M3 2019 = `625 = 239 + 122 + 264`). **Không bị dính các lỗi số liệu cũ** đã nêu trong đợt rà soát trước đó.
- **Cảnh báo:** Vì slide được xuất từ ảnh (có watermark `Gemini Notebook` ở trang bìa), xuất hiện **3 lỗi hiển thị/chính tả bắt buộc phải sửa** (Slide 2, Slide 6, Slide 15) và **5 điểm cần lưu ý khi thuyết trình** (Slide 1, 3, 11, 12, 16).

---

## 2. Bảng tổng hợp kết quả kiểm toán từng Slide (1 $\rightarrow$ 16)

| Slide | Tiêu đề chính trên Slide | Trạng thái | Vấn đề phát hiện khi đối chiếu `DeAn.pdf` |
| :-: | :--- | :---: | :--- |
| **01** | *NGHIÊN CỨU MÔ HÌNH LAI CNN-GNN TRONG NHẬN DẠNG BIỂU THỨC TOÁN HỌC VIẾT TAY* | `LƯU Ý` | Thông tin hành chính (Phan Hoàng Khải, `2531308`, TS. Bùi Mạnh Quân, HCMUTE, 2026) **khớp 100%**. Có watermark nhỏ `Gemini Notebook` ở góc dưới phải (nên che/cắt đi cho chuyên nghiệp). |
| **02** | *Nhận dạng biểu thức toán học (HMER) đòi hỏi xử lý cấu trúc lồng ghép phức tạp...* | **`LỖI CẦN SỬA`** | Khung `Chuỗi cấu trúc 1D` bị lỗi sinh ảnh LaTeX: ghi `\frac{x_i^}}` và `\sqrt{a_i+b}}` (thiếu số mũ `2`, thừa/sai dấu ngoặc, sai phạm vi căn) trong khi ảnh gốc viết $\frac{x_i^2}{\sqrt{a_i}+b}$. Rất phản cảm vì gạch đầu dòng số 3 ngay dưới lại nhấn mạnh *"sai 1 token/mất ngoặc làm hỏng cú pháp"*. |
| **03** | *Các mô hình hiện tại gặp hạn chế giữa việc học ngầm quan hệ không gian và phụ thuộc vào nhãn chú thích* | `LƯU Ý` | Nội dung bảng đúng (tách biệt Grid Graph trên Feature Map khỏi Symbol Graph/bounding box). Lỗi trình bày nhỏ: hàng `Điểm yếu` ở cột `Hướng đề xuất: Grid Graph` lại đặt dấu tick xanh ✓ để nêu ưu điểm. |
| **04** | *Mục tiêu: Xây dựng và đánh giá pipeline tích hợp GAT vào mạng DenseNet...* | `OK` | Khớp 4 mục tiêu trọng tâm trong Chương 1 (`DeAn.pdf`). |
| **05** | *Tập trung vào nhận dạng ngoại tuyến (Offline) trên chuẩn dữ liệu CROHME* | `OK` | Biểu đồ tròn `12.168 Mẫu` (`8.836` Train `72.6%`, `986` Val/Test 2014, `1.147` Test 2016, `1.199` Test 2019) và giới hạn đồ thị đặc trưng **chính xác tuyệt đối**. |
| **06** | *Luồng xử lý CNN-GAT-Transformer học end-to-end không yêu cầu nhãn phân đoạn ký hiệu* | **`LỖI CẦN SỬA`** | Sơ đồ luồng pipeline (`Ảnh xám -> DenseNet -> GAT/Grid Graph -> 2D PE -> Transformer Decoder -> LaTeX`) đúng hoàn toàn, nhưng hộp đầu ra `Chuỗi LaTeX` bên phải bị lỗi hiển thị hỗn hợp `\int` + biểu thức đã render $\int_a^b x^2 dx$. Cần sửa thành chuỗi LaTeX thuần `\int_a^b x^2 dx`. |
| **07** | *Biến mỗi ô đặc trưng thành một đỉnh đồ thị với lân cận 8 hướng để truyền thông điệp* | `OK` | Minh họa lưới 8 hướng + self-loop + xóa cạnh padding + Residual/LayerNorm **chính xác**. |
| **08** | *5 cấu hình thực nghiệm bóc tách tác động của GAT, vị trí PE và Relative Bias* | `OK` | Bảng M1–M5 khớp hoàn toàn (`2L/8H`, `1L/4H`, `9 quan hệ`, khoanh khung đối chứng M2–M3). Lưu ý nhỏ: viết `Coor-aware GAT` thay vì `Coord-aware GAT` trong luận văn. |
| **09** | *Môi trường huấn luyện tuân thủ nghiêm ngặt nguyên tắc lưu trữ dấu vết (Provenance)* | `OK` | Đúng thông số (`2 GPU Tesla T4`, `16-bit`, `100 Epoch`, `beam=10`, Dynamic Batching, Structural Loss, minh bạch 1 seed và Selection Bias 2014). |
| **10** | *Baseline (M1) dẫn đầu về khớp hoàn toàn, nhưng GAT (M4) giảm tối đa lỗi khoảng cách (MED)* | `OK` | Toàn bộ 10 con số ExpRate & MED macro khớp 100% với bảng đóng băng; nhận định M3 trên tập 2019 chuẩn xác. |
| **11** | *Vị trí của Positional Encoding quyết định hiệu quả: Đặt PE sau GAT (M3) giúp cải thiện rõ rệt* | `LƯU Ý` | Số liệu `47.84%`, `+1.33%`, `43.35%` đúng. Khi nói cần diễn đạt chính xác là **`+1.33 điểm phần trăm`** (tránh nói "tăng vọt" vì chỉ là 1.33 đpt trên 1 seed), và nêu rõ M5 thay đổi đồng thời lớp/head nên over-smoothing là *giả thuyết*. |
| **12** | *Hệ thống có cấu trúc tốt sẽ giảm mức độ sai sót ngay cả khi không khớp hoàn toàn 100%* | `LƯU Ý` | Số đếm `625 = 239 (38.2%) + 122 (19.5%) + 264 (42.2%)` chuẩn. Lưu ý: (1) câu *"Phần lớn các lỗi là lỗi nhẹ"* dễ bị bắt bẻ vì $d \ge 3$ chiếm `42.2%` — khi nói hãy phát biểu *"Hơn một nửa số lỗi (57,8%) nằm ở mức nhẹ $d \le 2$"*; (2) ký hiệu `(MED=1)` trên slide cho 1 mẫu đơn lẻ nên đọc là *sai 1 edit* (`edit=1`), vì MED là trung bình cả tập. |
| **13** | *Cung cấp đường ống thực nghiệm minh bạch cho mô hình HMER Feature-Grid GAT* | `OK` | 4 đóng góp khớp hoàn toàn Chương 1 & Chương 6. Khi nói nên dùng cụm tiếng Việt tự nhiên *"quy trình thực nghiệm"* thay vì *"đường ống thực nghiệm"*. |
| **14** | *Kết quả cần được lý giải cẩn trọng do giới hạn về nhiễu biến số và tài nguyên* | `OK` | Nêu rất trung thực 3 hạn chế cốt lõi: Single Seed, Confounding Variables (M4/M5 đổi nhiều yếu tố), Selection Bias (2014). |
| **15** | *Lộ trình ưu tiên độ tin cậy thực nghiệm trước khi tăng độ phức tạp mô hình* | **`LỖI CẦN SỬA`** | Lỗi chính tả ở **Giai đoạn 4**: lặp từ `"tối ưu hóa hóa hậu xử lý"` (dư một chữ `"hóa"`). |
| **16** | *Câu hỏi dự phòng từ Hội đồng chuyên môn* | `LƯU Ý` | Đây là **slide phụ lục cho Q&A** (nên đặt làm slide ẩn/chỉ mở khi được hỏi). Lưu ý ở Q1: câu *"GAT học tốt đặc trưng cục bộ (giúp giảm lỗi MED)"* phải nói rõ là **giảm MED trên 2019 (`2.02` vs `2.14`) và M4 macro (`2.06` vs `2.10`)**, chứ M3 macro (`2.14`) vẫn cao hơn M1 (`2.10`). Ở Q4: đọc `(MED=1)` thành `edit=1`. |

---

## 3. Hướng xử lý thực tế trước Thứ Ba 22/12/2026

Vì toàn bộ 16 slide trong file `.pptx` đang là **16 ảnh PNG**, bạn có 2 cách xử lý nhanh:

### Cách A — Vá trực tiếp 3 ảnh lỗi bằng PowerPoint (nhanh nhất, mất ~15 phút)
1. **Slide 1:** Chèn 1 hình chữ nhật trắng không viền che góc dưới phải chữ `Gemini Notebook`.
2. **Slide 2:** Chèn 1 hộp chữ nền trắng/xám khớp màu nền đè lên ô `Chuỗi cấu trúc 1D`, gõ lại đúng font monospace: `\frac{x_i^2}{\sqrt{a_i}+b}`.
3. **Slide 6:** Chèn hộp chữ đè lên ô `Chuỗi LaTeX` ở góc phải, gõ sạch lại: `\int_a^b x^2 dx`.
4. **Slide 15:** Chèn hộp chữ nền khớp màu đè lên chữ `"tối ưu hóa hóa hậu xử lý"`, gõ lại: `"tối ưu hóa hậu xử lý"`.
5. **Slide 16:** Đặt trạng thái *Hide Slide* (ẩn khỏi mạch trình chiếu 12 phút), chỉ nhảy tới khi trả lời Q&A nếu cần.

### Cách B — Dựng lại slide vector sạch hoàn toàn (nếu có thời gian ngày 16–17/12)
Nếu muốn chữ sắc nét trên mọi máy chiếu và chèn thêm được ảnh demo/bảng số liệu chi tiết hơn, có thể giữ nguyên đúng cấu trúc 15 slide chính + 1 slide phụ lục như trên và xuất lại thành `.pptx` có text thật (kèm xuất bản `.pdf` dự phòng).
