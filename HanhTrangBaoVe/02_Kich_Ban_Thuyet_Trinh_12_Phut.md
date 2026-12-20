# Kịch Bản Thuyết Trình Bảo Vệ Đề Án Thạc Sĩ (Bộ 25+1 Slide Dễ Nói, Đã Gọn Thuật Ngữ)

**Đề tài:** *Nghiên cứu mô hình lai CNN–GNN trong nhận dạng biểu thức toán học viết tay*  
**Mục tiêu thời lượng:** **12 phút 00 giây** *(khớp chính xác 25 slide chính + Slide 26 Phụ lục Q&A ẩn; lướt nhanh các slide chuyển tiếp để dành ≥ 5 phút rưỡi cho trọng tâm Slide 10–11 & Phần 04)*.

---

## BẢN CHUẨN 12 PHÚT (Slide 1 → Slide 25)

| Slide | Khung giờ | Thời lượng | Nhịp bấm & lời dẫn tự nhiên, khiêm tốn, dễ nói |
| :-: | :---: | :-: | :--- |
| **1** | `00:00–00:20` | 20s | **Trang bìa** (`[Click 1]` hộp thông tin): Kính thưa Chủ tịch Hội đồng và Quý Thầy Cô. Em là **Phan Hoàng Khải** (`2531308`), lớp KMT25A. Xin phép trình bày đề án *"Nghiên cứu mô hình lai CNN–GNN trong nhận dạng biểu thức toán học viết tay"*, GVHD **TS. Bùi Mạnh Quân**. |
| **2** | `00:20–00:45` | 25s | **Tóm tắt 5 kết quả chính** (`[Click 1→5]` lướt nhanh 5s/thẻ): (1) 5 cấu hình M1–M5 trên 12.168 mẫu thật; (2) Đặt tọa độ 2D sau GAT phục hồi `+1,33%` (M2→M3); (3) M3 tốt nhất nhóm có GAT và ổn định trên tập độc lập; (4) M4 đạt khoảng cách sửa tay thấp nhất (`MED 2,06`); (5) Ứng dụng chạy thực tế từ ảnh trang giấy. |
| **3** | `00:45–00:55` | 10s | **Lộ trình 5 phần** (`[Click 1]` Phần 01–03, `[Click 2]` Phần 04–05): Điểm nhanh 5 phần; dành trọng tâm cho Slide 10–11 và Phần 04. |
| **4** | `00:55–01:20` | 25s | **Bối cảnh HMER** (`[Click 1→3]`): Khác OCR thường, sai 1 dấu ngoặc là cả công thức LaTeX tính sai hoàn toàn — nên em đo cả tỷ lệ đúng 100% (`ExpRate`) lẫn số bước cần sửa (`MED`). |
| **5** | `01:20–01:50` | 30s | **Đồ thị lưới vs Đồ thị ký tự** (`[Click 1]` dải định vị): Trên ảnh CROHME thật, bên trái phải cắt/khoanh từng chữ cái (dễ lỗi dây chuyền); bên phải chia thẳng ảnh đặc trưng thành lưới 8 hướng — không cần khoanh khung ký tự. |
| **6** | `01:50–02:15` | 25s | **4 câu hỏi & Phạm vi** (`[Click 1→3]`): Nhấn mạnh câu hỏi 2 (`M2 vs M3`) chỉ thay đổi duy nhất 1 yếu tố; câu 3–4 đổi tổ hợp để kiểm chứng giới hạn. |
| **7** | `02:15–02:20` | 5s | *Chuyển phần 02* (`push`, `[Click 1]`): Kiến trúc đề xuất 5 bước. |
| **8** | `02:20–02:55` | 35s | **Quy trình 5 bước** (`[Click 1]` bước 1–3, `[Click 2]` bước 4–5): Ảnh xám → DenseNet 256 kênh → Đồ thị lưới 8 hướng → **Gắn tọa độ 2D SAU GAT** → Giải mã ra LaTeX. |
| **9** | `02:55–03:15` | 20s | **Bước 1 — DenseNet** (`[Click 1]`): Chỉ nói 2 ý: kết nối dày đặc giúp giữ nét mảnh (dấu chấm, dấu trừ) + hiểu vùng rộng; mặt nạ vùng đệm bỏ qua nền trống thừa. |
| **10** | `03:15–04:00` | 45s | **Đồ thị lưới 8 hướng & GAT** *(trọng tâm!)* (`[Click 1→3]`): 3 thẻ lớn trực quan — (1) mỗi ô nối 8 ô xung quanh + chính nó; (2) ngắt kết nối tới nền trống; (3) tự học trọng số ưu tiên (vd: tử số nối gạch phân số & mẫu số). |
| **11** | `04:00–04:50` | 50s | **Tọa độ 2D trước (M2) hay sau (M3)?** *(đắt giá nhất!)* (`[Click 1]`): M2 cộng tọa độ trước GAT làm trộn lẫn thông tin vị trí (`47,84%`); M3 để GAT gom đặc trưng hình ảnh thuần túy trước rồi mới cộng tọa độ 2D (`49,17%`, **`+1,33%`**). |
| **12** | `04:50–05:15` | 25s | **Trọng số định hướng 9 chiều** (`[Click 1]`): M4 (1 lớp) giảm lỗi sửa (`MED 2,06`); M5 (2 lớp + hướng + dropout cao) khó hội tụ trong 100 epoch — cần tách thử nghiệm từng yếu tố. |
| **13** | `05:15–05:40` | 25s | **Bộ giải mã cố định** (`[Click 1]`): 3 ý gọn: nhớ vùng đã đọc (tránh lặp/sót), học đọc 2 chiều cho ổn định, giữ nguyên cho cả M1–M5 (từ điển 113 ký hiệu). |
| **14** | `05:40–05:45` | 5s | *Chuyển phần 03* (`push`, `[Click 1]`): Dữ liệu & Thử nghiệm. |
| **15** | `05:45–06:15` | 30s | **Dữ liệu CROHME (12.168 mẫu)** (`[Click 1]`): Nêu minh bạch tập 2014 dùng để chọn mô hình; 2016 (`1.147`) và 2019 (`1.199`) kiểm thử hoàn toàn độc lập. |
| **16** | `06:15–06:55` | 40s | **Bảng 5 cấu hình M1–M5** (`[Click 1→2]`): **Chủ động đón đầu:** *"Do giới hạn tài nguyên GPU, em cố định 100 epoch đồng nhất cho cả 5 mô hình để so sánh công bằng trên cùng điểm dừng."* |
| **17** | `06:55–07:00` | 5s | *Chuyển phần 04* (`push`, `[Click 1]`): Kết quả, Lỗi & Demo. |
| **18** | `07:00–07:45` | 45s | **Tỷ lệ đúng hoàn toàn (ExpRate)** (`[Click 1→3]`): Thừa nhận thẳng M1 gốc dẫn đầu trung bình 3 năm (`50,10%`); M3 nhất nhóm GAT (`49,17%`, nhỉnh nhẹ 2016: `50,74%` vs `50,65%` — 1 mẫu); M5 suy giảm (`43,35%`). |
| **19** | `07:45–08:25` | 40s | **Số bước sửa tay (MED)** (`[Click 1]`): M4 thấp nhất trung bình 3 năm (`2,06 bước sửa`), M3 tốt nhất tập 2019 (`2,02 bước`). *(Nhớ: M4 ít sai kéo dài dây chuyền ở nhóm lỗi nặng ≥3!)* |
| **20** | `08:25–08:55` | 30s | **Tăng giảm từng bước** (`[Click 1]`): Nhấn 1 thông điệp: bước `M2 → M3 (+1,33%)` là bằng chứng rõ nhất vì chỉ đổi vị trí tọa độ 2D; cần lặp 3–5 lượt. |
| **21** | `08:55–09:25` | 30s | **4 biểu thức THẬT M3 đúng**: Ví dụ điển hình cấu trúc lồng nhau. *(Ghi nhớ đối ứng 2019: cùng đúng `434`, chỉ M3 `140`, chỉ M1 `148`.)* |
| **22** | `09:25–09:55` | 30s | **625 lỗi M3 (2019)**: **57,8% chỉ sai nhẹ 1–2 ký tự** (`239` sai 1 + `122` sai 2), chủ yếu nhầm chữ giống nhau (`ΔA`/`AA`, `H`/`M`, `F`/`f`). |
| **23** | `09:55–11:00` | 65s | **Ứng dụng Demo** (`[Click 1→3]` + demo nhanh nếu chạy live): Tách trang ≠ tách ký tự; mặc định M4 (nhẹ 1 lớp, chạy nhanh, `MED 2,06`), có thể chuyển M3; khung xem trước LaTeX giúp sửa nhanh. *(Chuẩn bị sẵn 1 ảnh phân số/căn thức!)* |
| **24** | `11:00–11:45` | 45s | **Tổng kết & Hướng phát triển** (`[Click 1→3]`): 4 đóng góp chính, 4 hạn chế thẳng thắn (1 lượt 100 ep, đổi nhiều yếu tố M4/M5, tập 2014 dùng chung, RAM khi ảnh dài) → lặp nhiều lượt, tách yếu tố, đồ thị thưa nối ngoặc xa. |
| **25** | `11:45–12:00` | 15s | **Cảm ơn Hội đồng** (`[Click 1]`): Xin trân trọng cảm ơn Quý Thầy Cô; sẵn sàng trình diễn ứng dụng và đối chiếu mã nguồn, số liệu khi Hội đồng yêu cầu. |

---

## BA MẸO TRÌNH BÀY "MIỄN NHIỄM BẪY THUẬT NGỮ" (Theo `CapNhat.txt`)
1. **Dịch sang đời thường khi nói miệng:** Nói *"gắn 9 trọng số nhỏ để phân biệt trên, dưới, trái, phải"* thay vì *"Relative Position Bias 9 hướng"*; nói *"trộn lẫn tọa độ khi truyền tin"* thay vì *"PE blurring"*.
2. **Chủ động đón đầu điểm yếu bằng giọng chân thành:** Nêu thẳng ở Slide 16 & 18 rằng ngân sách **100 epoch đồng nhất** giúp so sánh công bằng M1–M5, và M1 gốc vẫn dẫn đầu độ đúng tuyệt đối.
3. **Bịt kín 2 câu hỏi sắc nhất:** (a) *M4 MED thấp hơn M1 dù ≤2 thấp hơn* → vì ở nhóm lỗi nặng (≥3), M4 ít sai kéo dài dây chuyền hơn (2019: `7,33` vs `7,73`); (b) *Cùng 2 lớp sao M3 sống khỏe còn M5 sập* → vì M5 thêm trọng số hướng + tăng dropout `0,1→0,2` khó hội tụ trong 100 ep cố định tốc độ học.

---

## BẢN RÚT GỌN 8 PHÚT (Khi Hội đồng yêu cầu trình bày nhanh)
- **00:00–01:10 (Slide 1, 4, 5):** Chào Hội đồng, bài toán 2D→1D, lý do chọn Đồ thị lưới không cần khoanh khung ký tự.
- **01:10–03:00 (Slide 8, 10, 11):** Quy trình 5 bước, đồ thị 8 hướng + ngắt vùng trống, **điểm nhấn tọa độ 2D đặt sau GAT (`+1,33%`)**.
- **03:00–04:00 (Slide 15, 16):** 12.168 mẫu CROHME (2014 chọn mô hình; 2016/2019 độc lập), cố định 100 epoch công bằng cho M1–M5.
- **04:00–06:30 (Slide 18, 19, 20, 22):** M1 (`50,10%`), M3 (`49,17%`, tốt nhất 2019 MED `2,02`), M4 (MED `2,06`), M5 suy giảm (`43,35%`), 57,8% lỗi M3 chỉ sai nhẹ 1–2 ký tự.
- **06:30–08:00 (Slide 23, 24, 25):** Demo trợ lý số hóa công thức, 4 đóng góp, 4 hạn chế, hướng đồ thị thưa & Cảm ơn.
