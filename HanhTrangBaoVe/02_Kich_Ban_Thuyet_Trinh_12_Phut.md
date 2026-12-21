# Kịch Bản Thuyết Trình Bảo Vệ Đề Án Thạc Sĩ (Bộ 28+1 Slide Dễ Nói, Đã Gia Cố Phản Biện)

**Đề tài:** *Nghiên cứu mô hình lai CNN–GNN trong nhận dạng biểu thức toán học viết tay*  
**Mục tiêu thời lượng:** **12 phút 00 giây** *(khớp chính xác 28 slide chính + Slide 29 Phụ lục Q&A ẩn; bổ sung 3 slide "lá chắn thép": **Slide 9** Ảnh → LaTeX không detect, **Slide 17** 3 tập CROHME vs ảnh tự chụp, **Slide 22** MED vs ExpRate & đối chiếu 2 mức với bài báo gốc TAMER)*.

---

## BẢN CHUẨN 12 PHÚT (Slide 1 → Slide 28)

| Slide | Khung giờ | Thời lượng | Nhịp bấm & lời dẫn tự nhiên, khiêm tốn, dễ nói |
| :-: | :---: | :-: | :--- |
| **1** | `00:00–00:20` | 20s | **Trang bìa** (`[Click 1]`): Kính thưa Chủ tịch Hội đồng và Quý Thầy Cô. Em là **Phan Hoàng Khải** (`2531308`), lớp KMT25A. Xin trình bày đề án *"Nghiên cứu mô hình lai CNN–GNN trong nhận dạng biểu thức toán học viết tay"*, GVHD **TS. Bùi Mạnh Quân**. |
| **2** | `00:20–00:35` | 15s | **Lộ trình 5 phần** (`[Click 1→2]`): Mở khung bài trình bày mạch lạc từ đầu đến đuôi; nhấn trọng tâm ở Slide 3, 9, 11–12 và Phần 04 (Slide 20–26). |
| **3** | `00:35–01:10` | 35s | **Dẫn nhập — Tổng quan đề tài (MỚI)** (`[Click 1]`): Kể đúng 4 mắt xích: **(1) Bài toán:** ảnh công thức 2D → LaTeX dùng ngay; **(2) Bài báo gốc TAMER (2025):** DenseNet → Transformer (M1) rất mạnh nhưng chưa có GNN; **(3) Vấn đề đặt ra:** đồ thị ký tự cũ cắt từng chữ dễ sai dây chuyền, còn ghép GAT lên lưới chưa rõ tọa độ 2D & độ sâu; **(4) Giải pháp của em:** đồ thị lưới 8 hướng + GAT không cắt chữ, đối chứng 5 cấu hình M1–M5 và app trang giấy chạy thật. |
| **4** | `01:10–01:30` | 20s | **Bối cảnh HMER** (`[Click 1→3]`): Khác OCR thường, sai 1 dấu ngoặc là cả công thức LaTeX tính sai `0%` — nên em đo song hành `ExpRate` lẫn `MED`. |
| **5** | `01:30–01:50` | 20s | **Đồ thị lưới vs Đồ thị ký tự** (`[Click 1]`): Trên ảnh CROHME thật, bên trái cắt từng chữ cái (dễ lỗi dây chuyền); bên phải chia ảnh đặc trưng thành lưới 8 hướng — không cần khoanh khung ký tự. |
| **6** | `01:50–02:10` | 20s | **4 câu hỏi & Phạm vi** (`[Click 1→3]`): Câu hỏi 2 (`M2 vs M3`) chỉ đổi duy nhất 1 yếu tố; câu 3–4 đổi tổ hợp kiểm chứng giới hạn. |
| **7** | `02:10–02:15` | 5s | *Chuyển phần 02* (`push`, `[Click 1]`): Kiến trúc đề xuất. |
| **8** | `02:15–02:45` | 30s | **Quy trình 5 bước** (`[Click 1→2]`): Ảnh xám → DenseNet 256 kênh → Đồ thị lưới 8 hướng → **Gắn tọa độ 2D SAU GAT** → Giải mã LaTeX. |
| **9** | `02:45–03:15` | 30s | **Ảnh → LaTeX thế nào? (MỚI — 60 FPS)** (`[Click 1→2]`): **Khẳng định rõ:** bên trong mô hình **KHÔNG detect từng chữ cái** mà dùng Mã hóa – Giải mã dịch thẳng từ lưới đặc trưng (`anh03.jpg`) sang từng token LaTeX; bước OpenCV ở Slide 26 CHỈ tách từng cụm công thức trên trang nhiều dòng. |
| **10** | `03:15–03:35` | 20s | **Bước 2 — DenseNet** (`[Click 1]`): 2 ý: kết nối dày đặc giữ nét mảnh (dấu chấm, dấu trừ) + hiểu vùng rộng; mặt nạ vùng đệm bỏ qua nền trống thừa. |
| **11** | `03:35–04:15` | 40s | **Đồ thị lưới 8 hướng & GAT** *(trọng tâm!)* (`[Click 1→3]`): (1) mỗi ô nối 8 ô xung quanh + chính nó; (2) ngắt kết nối tới nền trống; (3) tự học trọng số ưu tiên (tử số nối gạch phân số & mẫu số). |
| **12** | `04:15–05:00` | 45s | **Tọa độ 2D trước (M2) hay sau (M3)?** *(đắt giá nhất!)* (`[Click 1]`): M2 cộng tọa độ trước GAT làm trộn lẫn vị trí (`47,84%`); M3 để GAT gom đặc trưng ảnh thuần túy trước rồi mới cộng tọa độ 2D (`49,17%`, **`+1,33%`**). |
| **13** | `05:00–05:20` | 20s | **Trọng số định hướng 9 chiều** (`[Click 1]`): M4 (1 lớp) giảm lỗi sửa (`MED 2,06`); M5 (2 lớp + hướng + dropout cao) khó hội tụ trong 100 ep — cần tách biến. |
| **14** | `05:20–05:40` | 20s | **Bộ giải mã cố định** (`[Click 1]`): Nhớ vùng đã đọc, học đọc 2 chiều, giữ nguyên cho cả M1–M5 (từ điển 113 ký hiệu). |
| **15** | `05:40–05:45` | 5s | *Chuyển phần 03* (`push`, `[Click 1]`): Dữ liệu & Thử nghiệm. |
| **16** | `05:45–06:10` | 25s | **CROHME (12.168 mẫu)** (`[Click 1]`): Minh bạch tập 2014 dùng chọn mô hình; 2016 (`1.147`) và 2019 (`1.199`) kiểm thử độc lập. |
| **17** | `06:10–06:35` | 25s | **3 tập CROHME vs Ảnh tự chụp (MỚI)** (`[Click 1]`): Giải thích 3 tập có người viết khác nhau, độ khó tăng dần (`2014 → 2016 → 2019`) để chống ăn may; benchmark quốc tế giúp đo khách quan, còn ở Demo em **tự chụp ảnh trang giấy thật** nhiều dòng, bóng & in hằn. |
| **18** | `06:35–07:10` | 35s | **Bảng 5 cấu hình M1–M5** (`[Click 1→2]`): **Đón đầu:** *"Do giới hạn GPU Kaggle, em cố định 100 epoch đồng nhất cho cả 5 mô hình để so sánh công bằng trên cùng điểm dừng."* |
| **19** | `07:10–07:15` | 5s | *Chuyển phần 04* (`push`, `[Click 1]`): Kết quả, Lỗi & Demo. |
| **20** | `07:15–07:50` | 35s | **Tỷ lệ đúng hoàn toàn (ExpRate)** (`[Click 1→3]`): Thừa nhận thẳng M1 dẫn đầu (`50,10%`); M3 nhất nhóm GAT (`49,17%`, ngang ngửa 2016: `50,74%` vs `50,65%`); M5 suy giảm (`43,35%`). |
| **21** | `07:50–08:20` | 30s | **Số bước sửa tay (MED)** (`[Click 1]`): M4 thấp nhất TB 3 năm (`2,06`), M3 tốt nhất tập 2019 (`2,02`, `≤2` lỗi `77,98%`). |
| **22** | `08:20–08:50` | 30s | **Giá trị MED & So sánh TAMER (MỚI)** (`[Click 1]`): **Chốt thẳng:** *"Chưa vượt bài báo gốc về ExpRate!"* — tách 2 mức (`300–400 ep` vs `100 ep`); `ExpRate` vẫn số 1, nhưng ở nhóm lỗi nặng `≥3`, M4 ít vỡ cấu trúc hơn M1 cả 3 năm (`−0,31 → −0,40`); chốt 3 đóng góp thực chất của đề án ứng dụng. |
| **23** | `08:50–09:15` | 25s | **Tăng giảm từng bước** (`[Click 1]`): Bước `M2 → M3 (+1,33%)` sạch nhất vì chỉ đổi vị trí tọa độ 2D; cần lặp 3–5 lượt. |
| **24** | `09:15–09:40` | 25s | **4 biểu thức THẬT M3 đúng**: Minh họa cấu trúc lồng nhau. *(Đối ứng 2019: cùng đúng `434`, chỉ M3 `140`, chỉ M1 `148`.)* |
| **25** | `09:40–10:05` | 25s | **625 lỗi M3 (2019)**: **57,8% chỉ sai nhẹ 1–2 ký tự** (`239` sai 1 + `122` sai 2). |
| **26** | `10:05–10:55` | 50s | **Ứng dụng Demo** (`[Click 1→3]` + demo nhanh): Tách trang ≠ tách ký tự; mặc định M4 (nhẹ 1 lớp, `MED 2,06`), có thể chuyển M3. |
| **27** | `10:55–11:45` | 50s | **Tổng kết & Hướng phát triển** (`[Click 1→3]`): 4 đóng góp chính, 4 hạn chế thẳng thắn → lặp nhiều lượt, tách yếu tố, đồ thị thưa nối ngoặc xa. |
| **28** | `11:45–12:00` | 15s | **Cảm ơn Hội đồng** (`[Click 1]`): Sẵn sàng trình diễn trực tiếp ứng dụng và đối chiếu mã nguồn, số liệu khi Hội đồng yêu cầu. |

---

## BA MẸO TRÌNH BÀY "MIỄN NHIỄM BẪY THUẬT NGỮ"
1. **Dịch sang đời thường khi nói miệng:** Nói *"gắn 9 trọng số nhỏ để phân biệt trên, dưới, trái, phải"* thay vì *"Relative Position Bias 9 hướng"*; nói *"trộn lẫn tọa độ khi truyền tin"* thay vì *"PE blurring"*; nói *"Mã hóa – Giải mã dịch thẳng"* thay vì *"auto-regressive cross-attention"*.
2. **Chủ động đón đầu 4 câu hỏi gắt nhất:** (a) *"Chưa vượt bài báo gốc về ExpRate"* (Slide 22); (b) *"100 epoch đồng nhất cho công bằng"* (Slide 18); (c) *"Không detect từng ký tự — chỉ tách trang ở vòng ngoài Demo"* (Slide 9 & 26); (d) *"CROHME chuẩn quốc tế + ảnh giấy tự chụp ngoài đời"* (Slide 17).
3. **Bịt kín 2 bẫy số liệu:** (a) *M4 MED < M1 dù ≤2 thấp hơn* → vì nhóm lỗi nặng `≥3`, M4 ít vỡ dây chuyền hơn (2019: `7,33` vs `7,73`); (b) *Cùng 2 lớp sao M3 sống khỏe còn M5 sập* → vì M5 thêm bias + dropout `0,1→0,2` khó hội tụ trong 100 ep cố định LR.

---

## BẢN RÚT GỌN 8 PHÚT (Khi Hội đồng yêu cầu trình bày nhanh)
- **00:00–01:05 (Slide 1, 4–5):** Chào Hội đồng, bài toán 2D→1D, Đồ thị lưới không cần khoanh khung ký tự.
- **01:05–03:00 (Slide 8–9, 11–12):** Ảnh → LaTeX (không detect), đồ thị 8 hướng, **tọa độ 2D đặt sau GAT (`+1,33%`)**.
- **03:00–04:00 (Slide 16–18):** 3 tập CROHME + ảnh tự chụp; cố định 100 epoch công bằng cho M1–M5.
- **04:00–06:30 (Slide 20–23, 25):** M1 (`50,10%`), M3 (`49,17%`, tốt nhất 2019 MED `2,02`), M4 (MED `2,06`, lỗi nặng thấp hơn M1 cả 3 năm), M5 suy giảm (`43,35%`), 57,8% lỗi nhẹ 1–2 ký tự.
- **06:30–08:00 (Slide 26–28):** Demo trợ lý số hóa trang giấy, 4 đóng góp, 4 hạn chế, hướng đồ thị thưa & Cảm ơn.
