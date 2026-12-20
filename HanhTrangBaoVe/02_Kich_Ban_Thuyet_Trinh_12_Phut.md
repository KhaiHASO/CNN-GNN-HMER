# Kịch Bản Thuyết Trình Bảo Vệ Đề Án Thạc Sĩ (Bộ 25 Slide Chuẩn PPTAgent)

**Đề tài:** *Nghiên cứu mô hình lai CNN–GNN trong nhận dạng biểu thức toán học viết tay*  
**Mục tiêu thời lượng:** **12 phút 00 giây** (khớp chính xác 25 slide chính; Slide 26 là Phụ lục Q&A đặt ẩn chỉ mở khi Hội đồng hỏi sâu).

---

## BẢN CHUẨN 12 PHÚT (Slide 1 $\rightarrow$ Slide 25)

| Slide | Khung giờ | Thời lượng | Lời dẫn ngắn gọn & điểm nhấn cần nói |
| :-: | :---: | :-: | :--- |
| **1** | `00:00–00:25` | 25s | **Trang bìa:** Kính thưa Chủ tịch Hội đồng, Quý Thầy Cô. Em là **Phan Hoàng Khải** (`2531308`), lớp KMT25A. Xin trình bày đề án *"Nghiên cứu mô hình lai CNN–GNN trong nhận dạng biểu thức toán học viết tay"*, GVHD **TS. Bùi Mạnh Quân**. |
| **2** | `00:25–00:45` | 20s | **Lộ trình:** Điểm nhanh 5 phần trình bày trong 12 phút (Bối cảnh → Phương pháp → Giao thức → Kết quả & Demo → Kết luận). |
| **3** | `00:45–00:50` | 5s | *Chuyển phần 01:* Bối cảnh, Khoảng trống & Mục tiêu. |
| **4** | `00:50–01:25` | 35s | **HMER 2D→1D:** Chỉ hình 3 bước: ảnh viết tay 2D → cấu trúc cây không gian → chuỗi LaTeX 1D (`\frac{x_i^2}{\sqrt{a_i}+b}`). Sai 1 token/mất ngoặc = ExpRate 0%. |
| **5** | `01:25–02:00` | 35s | **Symbol Graph vs Grid Graph:** Trái cần BBox/phân đoạn (Peng 2021, GRN, GETD); phải tạo lưới 8 hướng trực tiếp trên feature map DenseNet, không cần nhãn phụ. |
| **6** | `02:00–02:35` | 35s | **RQ1–RQ4 & Phạm vi:** Nhấn mạnh **RQ2 (M2 vs M3)** là đối chứng 1 biến sạch nhất; RQ3/RQ4 so sánh cấp cấu hình. Nêu rõ ngoài phạm vi: online stroke, symbol BBox, CAS. |
| **7** | `02:35–02:40` | 5s | *Chuyển phần 02:* Phương pháp đề xuất CNN–GAT–Transformer. |
| **8** | `02:40–03:20` | 40s | **Pipeline 5 khối:** Đi từ trái qua phải ① Ảnh xám → ② DenseNet (`d=256`) → ③ Grid Graph & GAT → ④ **2D PE sau GAT** → ⑤ Decoder ARM (`beam=10`) → LaTeX. |
| **9** | `03:20–03:50` | 30s | **DenseNet Encoder:** Nêu chi tiết kiểm toán: code chạy `Conv → BN → ReLU → Dropout(0.2)`, đã sửa đúng Phương trình (3.2)–(3.4); `out_mask` giảm mẫu đồng bộ. |
| **10** | `03:50–04:30` | 40s | **Grid Graph 8 hướng & GAT:** Trỏ hình lưới 3D: tâm `(r,c)` nối 8 lân cận + self-loop, cắt cạnh ô padding; nêu `self.a` dùng chung giữa các head trong `gat.py`. |
| **11** | `04:30–05:10` | 40s | **PE trước (M2) vs PE sau (M3):** Cặp đối chứng cốt lõi! Trái (M2): tọa độ bị trộn nhòe (`47,84%`, `-2,26 đpt`). Phải (M3): giữ sắc nét tọa độ (`49,17%`, `+1,33 đpt`). |
| **12** | `05:10–05:45` | 35s | **Relative Bias & Over-smoothing:** Bảng la bàn 9 hướng cộng trước `LeakyReLU(0,2)`. Nêu giả thuyết làm trơn ở M5 (`2L/8H`) và nhắc rõ M3→M4 đổi 4 biến. |
| **13** | `05:45–06:10` | 25s | **Decoder ARM & Bidirectional:** Giữ nguyên cho cả M1–M5 để so sánh công bằng; `vocab_size = 113` trong YAML ghi đè default `114` trong code. |
| **14** | `06:10–06:15` | 5s | *Chuyển phần 03:* Dữ liệu & Giao thức thực nghiệm. |
| **15** | `06:15–06:45` | 30s | **CROHME 12.168 mẫu:** Donut chart + 4 ảnh viết tay THẬT từ `CROHME.zip`. Nhắc minh bạch `test_folder='2014'` vừa val vừa test; 2016 & 2019 độc lập. |
| **16** | `06:45–07:30` | 45s | **M1–M5 & Provenance:** Điểm 4 KPI (`2×T4`, `100 ep`, `Adadelta 1.0`, `max 320.000`), run M3 `defiant-mole-974`, lưu ý `milestones [300,350]` & `early_stopping: false` là cờ beam search. |
| **17** | `07:30–07:35` | 5s | *Chuyển phần 04:* Kết quả, Phân tích lỗi & Demo. |
| **18** | `07:35–08:20` | 45s | **ExpRate 3 năm:** M1 macro cao nhất `50,10%`; M3 nhất nhóm GAT (`49,17%`), nhỉnh M1 trên 2016 (`50,74%`, `+0,09 đpt`, 1 seed); M5 tụt mạnh 2019 (`37,70%`). |
| **19** | `08:20–09:00` | 40s | **MED & Dung sai ≤ 2:** M4 MED macro thấp nhất (`2,06`); **M3 tốt nhất 2019 cả MED (`2,02`) lẫn `ExpRate ≤ 2` (`77,98%`)**. Thứ hạng Macro & Pooled giống hệt nhau. |
| **20** | `09:00–09:35` | 35s | **Waterfall M1→M5:** Bậc thang trực quan: `-2,26` → **`+1,33` (cặp sạch)** → `-0,19` (đổi 4 biến) → `-5,63` (negative result). |
| **21** | `09:35–10:10` | 35s | **Gallery M3 thắng THẬT:** 4 ảnh viết tay CROHME 2019 thật — M3 khớp 100%, trong khi cả M2 và M1 đều sai (`edit = 3..5`). |
| **22** | `10:10–10:50` | 40s | **625 lỗi M3-2019:** **Hơn một nửa (57,8%) sai nhẹ ≤ 2 edit** (`239` `edit=1` + `122` `edit=2`); MED nhóm sai chỉ `3,88`. Chỉ 4 ảnh lỗi thật (`\Delta A`, `H/M`, `F/f`, thiếu chỉ số). |
| **23** | `10:50–11:15` | 25s | **Demo Expression Page Explorer:** Giải thích OpenCV tách biểu thức *cấp trang giấy* → bitmap đen-trắng → `M4/M3` → KaTeX hậu kiểm (mời demo trực tiếp nếu Hội đồng muốn). |
| **24** | `11:15–11:50` | 35s | **Đóng góp, Hạn chế & Sparse GAT:** Tóm tắt 4 đóng góp, thừa nhận thẳng 4 hạn chế (1 seed, nhiễu biến, 2014 val=test, $O(N^2)$), chỉ sang hình lộ trình Sparse $O(BKN)$. |
| **25** | `11:50–12:00` | 10s | **Lời cảm ơn:** Xin cảm ơn Quý Thầy Cô đã lắng nghe và kính mời Hội đồng đặt câu hỏi phản biện! *(Slide 26 ẩn sẵn sàng mở khi hỏi số liệu chi tiết).* |

---

## BẢN RÚT GỌN 8 PHÚT (Khi Hội đồng yêu cầu trình bày nhanh)
- **00:00–01:10 (Slide 1, 4, 5):** Chào Hội đồng, HMER 2D→1D, lý do dùng Feature-Grid GAT không BBox.
- **01:10–03:00 (Slide 8, 10, 11):** Pipeline 5 khối, lưới 8 hướng + padding mask, **điểm nhấn PE đặt sau GAT (M2→M3)**.
- **03:00–04:00 (Slide 15, 16):** CROHME `12.168` mẫu (nêu rõ 2014 val=test), M1–M5 & `2×T4`, `100 ep`.
- **04:00–06:30 (Slide 18, 19, 20, 22):** Số liệu đinh M1 (`50,10%`), M3 (`49,17%`, nhất 2016 ExpRate & 2019 MED/`≤2`), M4 (MED `2,06`), M5 (`43,35%`), 57,8% lỗi M3-2019 là `d ≤ 2`.
- **06:30–08:00 (Slide 23, 24, 25):** Nhắc Demo hậu kiểm, 4 đóng góp, 4 hạn chế, lộ trình Sparse GAT & Cảm ơn.
