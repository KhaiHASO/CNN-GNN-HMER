# Kịch Bản Thuyết Trình Bảo Vệ Đề Án Thạc Sĩ (Bộ 25+1 Slide Có Hiệu Ứng & Speaker Notes)

**Đề tài:** *Nghiên cứu mô hình lai CNN–GNN trong nhận dạng biểu thức toán học viết tay*  
**Mục tiêu thời lượng:** **12 phút 00 giây** (khớp chính xác 25 slide chính kèm ký hiệu nhịp click `[Click X]`; Slide 26 là Phụ lục Q&A đặt ẩn chỉ mở khi Hội đồng hỏi sâu).

---

## BẢN CHUẨN 12 PHÚT (Slide 1 $\rightarrow$ Slide 25)

| Slide | Khung giờ | Thời lượng | Nhịp bấm & lời dẫn ngắn gọn, tự tin |
| :-: | :---: | :-: | :--- |
| **1** | `00:00–00:25` | 25s | **Trang bìa** (`[Click 1]` hiện hộp thông tin): Kính thưa Chủ tịch Hội đồng, Quý Thầy Cô. Em là **Phan Hoàng Khải** (`2531308`), lớp KMT25A. Xin trình bày đề án *"Nghiên cứu mô hình lai CNN–GNN trong nhận dạng biểu thức toán học viết tay"*, GVHD **TS. Bùi Mạnh Quân**. |
| **2** | `00:25–00:55` | 30s | **5 Thành quả Tự hào** (`[Click 1→5]` từng thẻ): (1) Hoàn thiện 5 mô hình M1–M5 trên 12.168 mẫu CROHME thật; (2) Phát hiện sạch nhất M2→M3: đặt 2D PE sau GAT (+1,33 đpt); (3) M3 đạt 50,74% (2016) & 77,98% ≤2 lỗi, MED 2,02 (2019); (4) M4 giảm MED Macro thấp nhất 2,06; (5) Ứng dụng *Expression Page Explorer* chạy checkpoint thật + 100% Provenance. |
| **3** | `00:55–01:10` | 15s | **Lộ trình 5 phần** (`[Click 1]` Phần 01–03, `[Click 2]` Phần 04–05): Điểm nhanh 5 phần trong đúng 12 phút — Bối cảnh → Kiến trúc → Giao thức → Kết quả & Demo → Kết luận & Sparse GAT. |
| **4** | `01:10–01:40` | 30s | **HMER 2D→1D** (`[Click 1→3]` 3 thẻ dưới): Chỉ hình 3 bước 2D → cây → LaTeX 1D. Nét viết biến thiên, quan hệ lồng sâu; ExpRate đòi khớp 100% nên cần đo thêm MED. |
| **5** | `01:40–02:10` | 30s | **Symbol Graph vs Grid Graph** (`[Click 1]` dải định vị): Trái là ảnh CROHME thật `i/(k+i)=1-k/(k+i)` gắn bounding box (cần detector); phải tạo lưới 8 hướng + self-loop trực tiếp trên feature map DenseNet, không cần BBox phụ. |
| **6** | `02:10–02:40` | 30s | **RQ1–RQ4 & Phạm vi** (`[Click 1→3]` Trong / Ngoài / Mục tiêu): Nhấn mạnh **RQ2 (M2 vs M3)** là đối chứng 1 biến sạch nhất; RQ3/RQ4 so sánh cấp cấu hình. Nêu rõ ngoài phạm vi: online stroke, symbol BBox, CAS. |
| **7** | `02:40–02:45` | 5s | *Chuyển phần 02* (`push`, `[Click 1]` danh mục): Kiến trúc đề xuất CNN–GAT–Transformer. |
| **8** | `02:45–03:25` | 40s | **Pipeline 5 khối** (`[Click 1]` tensor 1–3, `[Click 2]` tensor 4–5): Ảnh xám → DenseNet (`d=256`) → Grid Graph & GAT → **GAT → cộng 2D PE** → Decoder ARM (`beam=10`) → LaTeX. |
| **9** | `03:25–03:55` | 30s | **DenseNet Encoder** (`[Click 1]` dải chốt): Code chạy `Conv → BN → ReLU → Dropout(0.2)`, đã hiệu đính đúng Phương trình (3.2)–(3.4); `out_mask` chặn tuyệt đối ô padding. |
| **10** | `03:55–04:35` | 40s | **Grid Graph 8 hướng & GAT** (`[Click 1]` thẻ thiết kế, `[Click 2]` hộp code lớn): Chỉ hình 3D 8 hướng + self-loop + padding xám; nêu `self.a` dùng chung giữa các head (`gat.py:28`) và `adj.masked_fill_` (`encoder.py:242`). |
| **11** | `04:35–05:15` | 40s | **PE trước (M2) vs PE sau (M3)** (`[Click 1]` dải bài học vàng): Trái (M2): tọa độ bị trộn nhòe (`47,84%`, `-2,26 đpt`). Phải (M3): tổng hợp thị giác trước rồi cộng 2D PE (`49,17%`, `+1,33 đpt`). |
| **12** | `05:15–05:50` | 35s | **Relative Bias & Over-smoothing** (`[Click 1]` dải thận trọng): Bảng la bàn 9 hướng cộng trước `LeakyReLU(0,2)`. Nêu giả thuyết làm trơn ở M5 (`2L/8H`) và nhắc rõ M3→M4 đổi 4 biến. |
| **13** | `05:50–06:15` | 25s | **Decoder ARM & Bidirectional** (`[Click 1]` dải config): Giữ nguyên cho cả M1–M5 để so sánh công bằng; `vocab_size = 113` trong YAML ghi đè default `114`. |
| **14** | `06:15–06:20` | 5s | *Chuyển phần 03* (`push`, `[Click 1]` danh mục): Dữ liệu & Giao thức thực nghiệm. |
| **15** | `06:20–06:50` | 30s | **CROHME 12.168 mẫu** (`[Click 1]` dải minh bạch): Donut chart + 4 ảnh viết tay THẬT từ `CROHME.zip` (SHA-256 `bc456695...`). Nhắc minh bạch `2014` vừa val vừa test; 2016 & 2019 độc lập. |
| **16** | `06:50–07:35` | 45s | **M1–M5 & Provenance** (`[Click 1]` 4 thẻ KPI, `[Click 2]` dải kiểm toán): `2×T4`, `100 ep`, `Adadelta 1,0` (milestones `[300,350]`), `max 320.000`, run M3 `defiant-mole-974`, `early_stopping: false` là cờ beam search. |
| **17** | `07:35–07:40` | 5s | *Chuyển phần 04* (`push`, `[Click 1]` danh mục): Kết quả, Phân tích lỗi & Demo. |
| **18** | `07:40–08:25` | 45s | **ExpRate 3 năm** (`[Click 1→3]` 3 thẻ M1/M3/M5): M1 macro `50,10%`; M3 nhất nhóm GAT (`49,17%`), nhỉnh M1 trên 2016 (`50,74%`, `+0,09 đpt`, 1 seed); M5 tụt mạnh 2019 (`37,70%`). |
| **19** | `08:25–09:00` | 35s | **MED & Dung sai ≤2** (`[Click 1]` dải Macro/Pooled): M4 MED macro thấp nhất (`2,06`); **M3 tốt nhất 2019 cả MED (`2,02`) lẫn `≤2` (`77,98%`)**. Thứ hạng Macro & Pooled giống hệt nhau. |
| **20** | `09:00–09:30` | 30s | **Waterfall M1→M5** (`[Click 1]` dải kết luận): `-2,26` → **`+1,33` (cặp sạch)** → `-0,19` (đổi 4 biến) → `-5,63` (negative result). |
| **21** | `09:30–10:05` | 35s | **Gallery M3 thắng THẬT**: 4 ảnh viết tay CROHME 2019 thật — M3 khớp 100%, trong khi cả M2 và M1 đều sai (`edit = 3..5`). |
| **22** | `10:05–10:45` | 40s | **625 lỗi M3-2019**: **57,8% sai nhẹ ≤2 edit** (`239` `edit=1` + `122` `edit=2`); MED nhóm sai chỉ `3,88`. Chỉ 4 ảnh lỗi thật (`\Delta A`, `H/M`, `F/f`, thiếu chỉ số). |
| **23** | `10:45–11:10` | 25s | **Demo Expression Page Explorer** (`[Click 1→3]` 3 thẻ dưới): OpenCV tách công thức *cấp trang giấy* → bitmap đen-trắng → `M4/M3` → KaTeX hậu kiểm (chạy cục bộ `0,5–2 s/công thức`). |
| **24** | `11:10–11:45` | 35s | **Đóng góp, Hạn chế & Sparse GAT** (`[Click 1→3]` Đóng góp / Hạn chế / Lộ trình): 4 đóng góp nổi bật, 4 hạn chế minh bạch (1 seed, nhiễu biến, 2014 val=test, $O(N^2)$), lộ trình 4 bước tiến lên Sparse GAT $O(N)$. |
| **25** | `11:45–12:00` | 15s | **Lời cảm ơn** (`[Click 1]` hộp sẵn sàng Demo & code): Xin trân trọng cảm ơn Quý Thầy Cô đã lắng nghe và kính mời Hội đồng đặt câu hỏi phản biện! *(Slide 26 ẩn sẵn sàng cho câu hỏi chi tiết).* |

---

## BẢN RÚT GỌN 8 PHÚT (Khi Hội đồng yêu cầu trình bày nhanh)
- **00:00–01:10 (Slide 1, 4, 5):** Chào Hội đồng, HMER 2D→1D, lý do dùng Feature-Grid GAT không BBox.
- **01:10–03:00 (Slide 8, 10, 11):** Pipeline 5 khối, lưới 8 hướng + padding mask, **điểm nhấn PE đặt sau GAT (M2→M3)**.
- **03:00–04:00 (Slide 15, 16):** CROHME `12.168` mẫu (nêu rõ 2014 val=test), M1–M5 & `2×T4`, `100 ep`.
- **04:00–06:30 (Slide 18, 19, 20, 22):** Số liệu đinh M1 (`50,10%`), M3 (`49,17%`, nhất 2016 ExpRate & 2019 MED/`≤2`), M4 (MED `2,06`), M5 (`43,35%`), 57,8% lỗi M3-2019 là `d ≤ 2`.
- **06:30–08:00 (Slide 23, 24, 25):** Nhắc Demo hậu kiểm, 4 đóng góp, 4 hạn chế, lộ trình Sparse GAT & Cảm ơn.
