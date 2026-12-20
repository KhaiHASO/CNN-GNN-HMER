# Top 30 Câu Hỏi "Sát Thủ" Của Hội Đồng & Cách Trả Lời 4 Tầng

> **Cách dùng:** Khi Hội đồng hỏi, luôn trả lời phần **Chốt nhanh (15s)** ngay câu đầu tiên để đánh trúng trọng tâm, sau đó mới triển khai **Trả lời đầy đủ (45–60s)** và dẫn **Bằng chứng**. Tuyệt đối tránh phần **Bẫy cần né**.

---

## Bảng tra nhanh phản biện sắc bén (Cập nhật theo `CapNhat.txt`)

### A. Đối chiếu cặp M1 vs M3 (tính trực tiếp từ `pred_YYYY.json`)
| Tập CROHME | Số mẫu | Cùng đúng | Chỉ M1 đúng | Chỉ M3 đúng | Cùng sai | Tổng đúng M1 / M3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2014 (`val=test`) | 986 | 387 | 117 | 95 | 387 | 504 / 482 |
| 2016 (độc lập) | 1.147 | 478 | 103 | 104 | 462 | 581 / 582 |
| 2019 (độc lập) | 1.199 | 434 | 148 | 140 | 477 | 582 / 574 |

### B. Nhóm lỗi nặng (`edit ≥ 3`): Vì sao MED của M4 (2,06) thấp hơn M1 (2,10)?
| Tập CROHME | M1: số mẫu `edit ≥ 3` | M1: MED nhóm lỗi nặng | M4: số mẫu `edit ≥ 3` | M4: MED nhóm lỗi nặng | Chênh (M4 − M1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 2014 | 220 | **7,37** | 225 | **7,06** | −0,31 |
| 2016 | 275 | **7,65** | 278 | **7,32** | −0,33 |
| 2019 | 273 | **7,73** | 277 | **7,33** | −0,40 |

> **Ý nghĩa:** M1 nhỉnh nhẹ ở nhóm đúng tuyệt đối và `≤2` lỗi, nhưng ở nhóm lỗi nặng (`edit ≥ 3`), M4 ít bị "vỡ cấu trúc dây chuyền" hơn M1 trên cả 3 tập (−0,31 đến −0,40 bước sửa), kéo MED trung bình của M4 xuống thấp nhất (**2,06**).

### C. Top 8 câu hỏi "xương" nhất Hội đồng dễ hỏi & Chốt hạ 15 giây (Đã tích hợp Slide 9, 17, 22)
1. **"Kết quả của em có hơn được bài báo gốc không?"** — *(Slide 22)* Trả lời thẳng: **Chưa vượt được về ExpRate.** Tách 2 mức: bản gốc TAMER train 300–400 ep + giảm LR nên không so trực tiếp; trong cùng 100 ep công bằng, M1 cài lại vẫn dẫn đầu (`50,10%`). Đóng góp nằm ở quy tắc tọa độ 2D sau GAT (`+1,33%`), giảm vỡ lỗi nặng (`MED 2,06`) và ứng dụng thực tế.
2. **"MED sao giá trị bằng ExpRate được? Đóng góp thực sự ở đâu?"** — *(Slide 22)* Đồng ý ngay: **ExpRate vẫn là chỉ số số 1, MED không thay thế ExpRate.** Nhưng sai 1 ký tự (sửa 2 giây) khác hẳn vỡ phân số (gõ lại từ đầu); chính CROHME/CoMER/TAMER cũng báo cáo song song `≤1`, `≤2`. Với Đề án ứng dụng, 3 đóng góp thực chất là: nguyên tắc kiến trúc + cảnh báo độ sâu M5; phân rã 625 lỗi & giảm vỡ lỗi nặng; và app số hóa trang giấy chạy thật.
3. **"Mấy bộ CROHME khác gì nhau? Sao dùng nhiều bộ? Mà data của người ta chứ đâu phải của em?"** — *(Slide 17)* 3 tập là 3 kỳ thi với người viết khác nhau, độ khó tăng dần (`2014` gọn nhất/chọn checkpoint → `2016` độc lập → `2019` khó nhất, cả 5 mô hình đều tụt). Dùng cả 3 tập để chống ăn may vào 1 nhóm người viết. Benchmark quốc tế (~9.000 mẫu train chuẩn 113 ký hiệu) giúp so sánh khách quan; còn ở ứng dụng Demo em **tự chụp ảnh trang giấy thật** nhiều dòng có bóng & mực in hằn để kiểm chứng ngoài đời.
4. **"Quy trình từ ảnh ra LaTeX là sao? Em dùng detect ký tự hay gì?"** — *(Slide 9 & 26)* Bên trong mô hình chính **KHÔNG detect/khoanh từng chữ cái**, mà dùng **Mã hóa – Giải mã (Encoder–Decoder)** dịch thẳng lưới đặc trưng 2D thành chuỗi token LaTeX từng bước (nhớ vùng đã đọc để không lặp/sót). OpenCV khoanh vùng ở Slide 26 CHỈ dùng vòng ngoài để tách rời từng công thức trên trang giấy chụp nhiều dòng.
5. **"Tại sao chỉ train 100 epoch mà mốc giảm tốc độ học lại để [300, 350]?"** — *(Slide 18)* Trung thực giới hạn GPU (Kaggle 2×T4); cố định **ngân sách 100 epoch đồng nhất** cho cả M1–M5 để so sánh công bằng trên cùng điểm dừng, không lấy số bài báo khác so trực tiếp.
6. **"Cùng 2 lớp / 8 head sao M3 đạt 49,17% còn M5 tụt còn 43,35%? Sao gọi là over-smoothing?"** — *(Slide 13)* Không khăng khăng chỉ do *over-smoothing*. Nêu rõ M3 cũng 2L/8H nhưng không tụt; khả năng cao là **tương tác bất lợi giữa dropout tăng 0,1→0,2 + trọng số định hướng 9 chiều trên 2 tầng** dưới điều kiện 100 epoch tốc độ học cố định.
7. **"M1 vẫn thắng M4 ở cả 0 lỗi, ≤1 lỗi và ≤2 lỗi, sao MED của M4 lại thấp hơn M1?"** — *(Slide 22 & Bảng B)* Vì MED tính trên toàn bộ 3.332 mẫu: ở **nhóm lỗi nặng (`edit ≥ 3`)**, M4 trung bình thấp hơn M1 từ **0,31 đến 0,40 bước sửa** trên cả 3 năm (2014: `7,06 vs 7,37`; 2016: `7,32 vs 7,65`; 2019: `7,33 vs 7,73`).
8. **"Tại sao chưa dùng đồ thị thưa (Sparse GAT) ngay từ đầu?"** — *(Slide 27)* Mã nguồn nền xử lý ảnh theo batch 4D kèm mặt nạ đệm động; dùng ma trận kề có mask trên PyTorch thuần giúp tích hợp gọn, tránh xung đột thư viện và dễ tái lập. Hướng Sparse `edge_index` đã đưa vào lộ trình phát triển khi mở rộng sang ảnh lớn.

---

## NHÓM A — Động Cơ, Đóng Góp & Lựa Chọn Mô Hình (Câu 1–6)

### Câu 1: Tại sao Baseline M1 (50,10%) cao hơn mô hình chính M3 (49,17%) về ExpRate trung bình? Vậy thêm GAT có giá trị gì?
- **Chốt nhanh:** Thưa Thầy/Cô, M1 đã là baseline rất mạnh kế thừa trực tiếp TAMER; đề án không nhằm ép bằng mọi giá GAT phải thắng M1 trên mọi chỉ số, mà khảo sát có kiểm chứng điều kiện tích hợp GAT vào feature map. Kết quả cho thấy khi đặt đúng vị trí (PE sau GAT ở M3), mô hình phục hồi rõ so với M2 (+1,33 đpt), vượt nhẹ M1 trên CROHME 2016 (50,74% vs 50,65%) và đạt ExpRate$\le 2$ (77,98%) cùng MED (2,02) tốt nhất trên CROHME 2019.
- **Trả lời đầy đủ:** Nếu chỉ chạy theo một con số cao nhất, người nghiên cứu có thể bỏ M1 hoặc giấu M2/M5. Ở đây, đề án giữ nguyên M1 để chứng minh một sự thật khoa học quan trọng: việc ghép thêm GAT lên lưới đặc trưng không tự động cải thiện Exact Match trên mọi tập, đặc biệt khi baseline đã có DenseNet sâu, Coverage ARM và huấn luyện hai chiều. Tuy nhiên, phân tích đa metric cho thấy M3 và M4 giảm được mức độ sai sót (tốt nhất về MED và ExpRate$\le 2$ trên 2019 đối với M3; MED macro tốt nhất 2,06 đối với M4), đồng thời cặp M2–M3 rút ra nguyên tắc kiến trúc quan trọng về việc không làm nhòe positional encoding qua message passing.
- **Bằng chứng:** `DeAn.pdf` Chương 5 (Bảng 5.1–5.2, Mục 5.6) & Chương 6 (Bảng 6.1).
- **Bẫy cần né:** Không được nói *"M3 tốt hơn M1"* hay *"GAT luôn cải thiện ExpRate"*.

### Câu 2: Đóng góp khoa học thực sự của đề án là gì, khi kiến trúc nền kế thừa từ TAMER?
- **Chốt nhanh:** Đề án có bốn đóng góp ở cấp độ khảo sát kiến trúc và kiểm chứng thực nghiệm: (1) tích hợp feature-grid GAT vào pipeline DenseNet–Transformer không cần nhãn bounding box; (2) cung cấp bằng chứng đối chứng M2–M3 về thứ tự đặt PE sau GAT; (3) đánh giá đa metric kèm phân tích lỗi từ artifact JSON; và (4) thiết lập hồ sơ provenance minh bạch, báo cáo cả negative results.
- **Trả lời đầy đủ:** Về phần kế thừa, đề án giữ nguyên khung TAMER (DenseNet, Transformer Decoder với ARM, huấn luyện hai chiều và structural similarity loss) để làm nền đối chứng công bằng. Phần đóng góp mới của tác giả nằm ở việc xây dựng cầu nối `grid graph 8 hướng + GAT + relative position bias` ngay trên feature map (trong `encoder.py` và `gat.py`), phát hiện hiện tượng suy giảm khi đặt PE trước GAT (M2) và phục hồi khi đưa PE sau GAT (M3), cùng ứng dụng demo tiền xử lý trang giấy thực tế.
- **Bằng chứng:** `DeAn.pdf` Mục 1.7 & 2.4 (`chapter-02-background.tex` dòng 279); `encoder.py` & `gat.py`.
- **Bẫy cần né:** Không nhận vơ Coverage ARM hay Bidirectional training là sáng tạo của mình; không tuyên bố GNN lần đầu dùng cho HMER.

### Câu 3: Tại sao chọn M3 (ExpRate 49,17%, MED 2,14) làm mô hình chính thay vì M4 (MED 2,06, ExpRate 2014 cao hơn M3)?
- **Chốt nhanh:** Có ba lý do: (1) M3 đạt **ExpRate trung bình cao nhất trong nhóm có GAT** (49,17% so với 48,98% của M4); (2) cặp **M2–M3 là đối chứng một biến sạch nhất** (chỉ thay đổi vị trí PE), cho phép rút ra kết luận kiến trúc rõ ràng, trong khi M3$\rightarrow$M4 đổi cùng lúc 4 yếu tố nên bị nhiễu biến; và (3) M3 vượt M1 về ExpRate trên 2016 và dẫn đầu cả ExpRate$\le 2$ lẫn MED trên 2019.
- **Trả lời đầy đủ:** M4 thực sự có MED trung bình macro tốt nhất (2,06) và được đề án ghi nhận minh bạch ở Chương 5 và Chương 6 (thậm chí được chọn mặc định trong demo backend vì MED thấp có lợi khi hậu kiểm). Tuy nhiên, để làm mô hình đại diện cho luận điểm kiến trúc chính của đề án ("đặt PE sau GAT"), M3 có cơ sở đối chứng chặt chẽ hơn M4.
- **Bằng chứng:** `DeAn.pdf` Mục 5.6 ("Vì sao chọn M3 làm mô hình trọng tâm") & Bảng 5.3.
- **Bẫy cần né:** Không hạ thấp M4 và không gán thành tích MED 2,06 của M4 cho M3.

### Câu 4: Tại sao M5 (Coordinate-Aware 2L/8H) lại tụt thê thảm xuống 43,35% ExpRate? Đưa kết quả âm vào đề án có làm yếu đề án không?
- **Chốt nhanh:** Ngược lại, giữ M5 là điểm mạnh về liêm chính khoa học. Từ M4 (1L/4H) nâng lên M5 (2L/8H), ExpRate giảm 5,63 đpt và MED tăng +0,59. **Lưu ý quan trọng:** M3 cũng dùng 2L/8H nhưng vẫn đạt **49,17%**, nên không thể đổ lỗi duy nhất cho *over-smoothing*. Khả năng cao là sự tương tác bất lợi giữa **dropout tăng 0,1→0,2 + relative bias 9 hướng trên 2 tầng** trong điều kiện 100 epoch tốc độ học cố định.
- **Trả lời đầy đủ:** Về mặt khoa học thực nghiệm, M5 bác bỏ trực tiếp giả định ngây thơ rằng "cứ tăng số lớp và số head GAT thì mô hình sẽ mạnh hơn". Vì M4$\rightarrow$M5 đổi đồng thời `num_layers` (1$\to$2) và `num_heads` (4$\to$8), còn M3$\rightarrow$M5 đổi cả `rel_bias` lẫn `dropout` (0,1$\to$0,2), đề án kết luận thận trọng đây là kết quả âm của cấu hình 2L/8H cụ thể và cần tách thử nghiệm từng biến độc lập để kiểm chứng.
- **Bằng chứng:** `DeAn.pdf` Bảng 5.3, Mục 5.4 và Mục 6.1.
- **Bẫy cần né:** Không khẳng định chắc chắn 100% nguyên nhân duy nhất là *over-smoothing* mà phải đối chiếu ngay với M3 (cũng 2L/8H).

### Câu 5: M3 chỉ hơn M1 có 0,09 điểm % trên CROHME 2016 (50,74% vs 50,65%), liệu đó có phải là ngẫu nhiên?
- **Chốt nhanh:** Đúng ạ, với 1 seed (`seed=7`), chênh lệch 0,09 đpt trên 1.147 mẫu (tương đương đúng 1 mẫu) **không có ý nghĩa thống kê** và hoàn toàn có thể nằm trong dao động ngẫu nhiên. Vì vậy đề án không dùng con số này để tuyên bố M3 thắng M1.
- **Trả lời đầy đủ:** Trong bản nộp chính thức `DeAn.pdf`, Mục 5.7 ("Hạn chế của kết quả") đã chỉ rõ điều này: chênh lệch 0,09 đpt chỉ cho thấy M3 đạt mức cạnh tranh tương đương baseline trên tập 2016 ở run hiện có, chứ chưa đủ cơ sở bác bỏ giả thuyết không nếu chưa chạy nhiều seed.
- **Bằng chứng:** `DeAn.pdf` Mục 5.7 (dòng 140 `chapter-05-results.tex`).
- **Bẫy cần né:** Tuyệt đối không nói *"M3 vượt trội M1 trên CROHME 2016"*.

### Câu 6: Nếu không dùng GAT, chỉ tinh chỉnh DenseNet hoặc Transformer Decoder có khi nào còn tốt hơn không?
- **Chốt nhanh:** Có thể, và điều đó không mâu thuẫn với đề án. Mục tiêu của đề án không phải tìm mô hình SOTA cao điểm nhất bằng mọi giá, mà kiểm chứng câu hỏi cụ thể: *việc bổ sung inductive bias đồ thị lưới (GAT) lên feature map DenseNet hoạt động ra sao và phụ thuộc yếu tố nào (như vị trí PE)*.
- **Trả lời đầy đủ:** Kết quả M1 đạt 50,10% cho thấy cặp DenseNet–Transformer Decoder kết hợp ARM và structural loss vốn đã xử lý tốt phần lớn thông tin cục bộ và toàn cục. Do đó, hướng phát triển ở Chương 6 không khuyên tiếp tục làm sâu GAT dày đặc, mà đề xuất chuyển sang sparse graph / kết nối vùng xa hoặc các mất mát nhạy cấu trúc.
- **Bằng chứng:** `DeAn.pdf` Mục 6.4 & 6.5.
- **Bẫy cần né:** Không phủ nhận vai trò của các cải tiến CNN/Transformer khác.

---

## NHÓM B — Kiến Trúc & Công Thức Toán Học (Câu 7–12)

### Câu 7: Tại sao chọn Grid Graph trên feature map thay vì Symbol Layout Graph (SLG) như các bài báo GNN-HMER (GETD, GRN)?
- **Chốt nhanh:** Vì xây Symbol Layout Graph đòi hỏi phải phát hiện/phân đoạn từng ký hiệu (cần nhãn bounding box hoặc nhãn quan hệ cấp ký hiệu), làm pipeline phức tạp và dễ bị tích tụ lỗi từ bước phát hiện. Grid graph tạo trực tiếp từ mọi ô feature map $H \times W$ nên **không cần nhãn phụ** và giữ trọn vẹn tính chất end-to-end ảnh–chuỗi.
- **Trả lời đầy đủ:** Trong Chương 2 (`chapter-02-background.tex`), đề án đã đối chiếu trực tiếp với Peng et al. (2021), GRN (2022) và GETD (2024). Ba công trình đó mạnh về ngữ nghĩa ký hiệu tường minh nhưng phụ thuộc detector/segmentation. Grid graph đánh đổi: mỗi đỉnh chỉ biểu diễn một ô trường tiếp nhận (*receptive field*) của DenseNet chứ không phải một ký hiệu hoàn chỉnh, đổi lại mô hình train thẳng từ `(ảnh, chuỗi LaTeX)` trên CROHME.
- **Bằng chứng:** `DeAn.pdf` Mục 1.5, 2.4 và `encoder.py` (`_build_grid_adjacency`, dòng 183–249).
- **Bẫy cần né:** Không bao giờ mô tả nút trên Grid Graph là "một ký hiệu toán học".

### Câu 8: Giải thích cơ chế kỹ thuật vì sao đặt PE trước GAT (M2) bị giảm hiệu năng còn đặt PE sau GAT (M3) lại phục hồi?
- **Chốt nhanh:** Khi đặt PE trước GAT (M2), mỗi vector nút là tổng $\text{Visual} + \text{PE}$. Trong quá trình message passing, GAT nhân các vector này với ma trận $W$ và lấy trung bình có trọng số theo $\alpha_{ij}$ từ 8 lân cận, làm **trộn lẫn và làm nhòe thông tin tọa độ 2D** (*PE blurring*), khiến cross-attention của decoder khó định vị chính xác từng vùng ảnh. Đặt PE sau GAT (M3) giúp GAT chỉ làm giàu ngữ cảnh thị giác thuần túy rồi mới gắn tọa độ sắc nét trước khi vào decoder.
- **Trả lời đầy đủ:** Trong `encoder.py` (dòng 276–290), ở M3 luồng đi là: `DenseNet -> Conv1x1 -> GAT + Residual -> LayerNorm -> ImgPosEnc -> LayerNorm`. Nhờ có bước `LayerNorm` sau GAT và cộng `ImgPosEnc` ngay trước decoder, thành phần tọa độ không bị biến dạng qua phép chiếu tuyến tính $W$ hay phép trộn lân cận của GAT. Thực nghiệm M2$\to$M3 ghi nhận tăng +1,33 đpt ExpRate và giảm 0,07 MED.
- **Bằng chứng:** `encoder.py` dòng 275–290; `DeAn.pdf` Hình 3.4 & Mục 3.4.
- **Bẫy cần né:** Nên gọi đây là giả thuyết cơ chế nhất quán với thực nghiệm M2–M3 (chưa có probe đo trực tiếp độ giữ tọa độ ở tầng ẩn).

### Câu 9: Công thức DenseNet trong sách giáo khoa là `BN -> ReLU -> Conv`, tại sao Chương 3 lại viết `Conv -> BN -> ReLU -> Dropout`?
- **Chốt nhanh:** Vì mã nguồn thực tế (`encoder.py`, lớp `_Bottleneck` dòng 30–38) cài đặt chính xác theo thứ tự `Conv -> BN -> ReLU -> Dropout` (kế thừa từ code gốc TAMER/CoMER). Đề án đã rà soát và sửa công thức Chương 3 khớp 100% với code chạy thật thay vì chép lý thuyết chung chung.
- **Trả lời đầy đủ:** Cụ thể tại `encoder.py:31-36`, đầu ra là `self.dropout(F.relu(self.bn1(self.conv1(x))))` cho nhánh $1\times 1$ ($4k$ kênh) và tương tự cho nhánh $3\times 3$ ($k=24$ kênh) với `Dropout(p=0.2)` cả trong `_Bottleneck` lẫn `_Transition`. Việc viết đúng công thức theo code là nguyên tắc kiểm toán của đề án.
- **Bằng chứng:** `encoder.py` dòng 16–38 & 61–75; `DeAn.pdf` Phương trình (3.2)–(3.4).
- **Bẫy cần né:** Không lúng túng bảo "để em kiểm tra lại", hãy mở thẳng `encoder.py:30-38`.

### Câu 10: Trong Multi-head GAT, vector attention $\vec{a}$ có tách riêng cho từng head không?
- **Chốt nhanh:** Không, theo cài đặt thực tế trong `gat.py` (dòng 28), `self.a` có kích thước `(2 * head_dim, 1)`, tức **dùng chung vector attention $\vec{a}$ giữa tất cả các head**; điểm khác biệt giữa các head đến từ phép tách đầu ra của phép chiếu `self.W` thành `num_heads` phần và ở M4/M5 còn có thêm bảng `self.rel_bias` kích thước `(num_heads, 9)` riêng cho từng head.
- **Trả lời đầy đủ:** Trong `_compute_attention_scores` (`gat.py:114-127`), tác giả áp dụng mẹo tối ưu tính $e_{ij} = (W h_i)^T a_1 + (W h_j)^T a_2$ bằng broadcast thay vì nối tensor `[Wh_i || Wh_j]` kích thước $N \times N \times 2d_k$. Việc dùng chung `self.a` giúp giảm nhẹ tham số nhưng cũng giới hạn độ đa dạng của hàm tính điểm giữa các head.
- **Bằng chứng:** `gat.py` dòng 28, 31, 114–127; `DeAn.pdf` Mục 3.4.
- **Bẫy cần né:** Không nói nhầm là mỗi head có một vector $a^{(k)}$ độc lập.

### Câu 11: Relative Position Bias trong M4/M5 hoạt động thế nào? Nó được cộng trước hay sau `LeakyReLU`?
- **Chốt nhanh:** `self.rel_bias` là bảng tham số học được kích thước `(num_heads, 9)` khởi tạo bằng 0, ứng với 9 hướng dịch chuyển $(\Delta r, \Delta c) \in \{-1, 0, +1\}^2$ (8 hướng kề + self-loop). Trong `gat.py` (dòng 95–101), bias được cộng vào raw attention score **trước** `LeakyReLU`, sau đó mới áp `adj_mask` (`-inf`) và `softmax`.
- **Trả lời đầy đủ:** Vì khởi tạo bằng 0, ở bước 0 mô hình tương đương GAT chuẩn, sau đó từng head tự học thiên hướng ưu tiên theo phương ngang, phương dọc hoặc chéo. Cần lưu ý rằng bias này chỉ mã hóa hướng cục bộ 1 bước trên lưới, không mã hóa quan hệ cú pháp tầm xa như tử số–mẫu số hay chỉ số mũ.
- **Bằng chứng:** `gat.py` dòng 31, 82–104; `DeAn.pdf` Bảng 3.3 & Phương trình (3.11)–(3.13).
- **Bẫy cần né:** Nhớ rõ thứ tự: `raw score + bias -> LeakyReLU -> mask(-inf) -> softmax`.

### Câu 12: Độ phức tạp bộ nhớ của GAT hiện tại là bao nhiêu? Có phải tuyến tính theo số cạnh $O(N)$ không?
- **Chốt nhanh:** Về mặt lý thuyết đồ thị lưới 8 hướng chỉ có tối đa $9N$ cạnh ($O(N)$), nhưng **cài đặt hiện tại chưa tối ưu thưa**: nó vật hóa ma trận kề $N \times N$ và tensor điểm attention dày `[B, K, N, N]`, nên độ phức tạp bộ nhớ là **$O(BN^2) + O(BKN^2)$** với $N = HW$.
- **Trả lời đầy đủ:** Vì ảnh CROHME sau giảm mẫu $\sim 16\times$ (từ tối đa $256 \times 1024$ xuống tối đa $\sim 16 \times 64 = 1024$ nút) vẫn còn chấp nhận được trên GPU T4 16GB khi giới hạn `max_size=320000`. Tuy nhiên nếu đưa vào ảnh trang lớn hoặc độ phân giải cao hơn, $O(N^2)$ sẽ tràn VRAM — đó là lý do Chương 6 đề xuất chuyển sang cài đặt thưa (`edge_index` / sparse attention) để đưa về $O(BKN)$.
- **Bằng chứng:** `gat.py` dòng 79–105 & `encoder.py` dòng 223–237; `DeAn.pdf` Mục 3.8.
- **Bẫy cần né:** Không được nói *"cài đặt hiện tại đã đạt độ phức tạp $O(N)$"* (chú thích trong code ghi `_compute_attention_scores` tránh nối tensor 2D, nhưng kết quả vẫn tạo tensor `[b, num_heads, n, n]`).

---

## NHÓM C — Giao Thức Thực Nghiệm & Tính Hợp Lệ Khoa Học (Câu 13–18)

### Câu 13: Tại sao lại dùng CROHME 2014 làm tập validation chọn checkpoint rồi báo cáo luôn trong bảng test? Có mất công bằng không?
- **Chốt nhanh:** Thưa Thầy/Cô, đây là **hạn chế thiết kế kế thừa từ `HMEDatamodule` của mã nguồn gốc TAMER** (gán `test_folder="2014"` cho cả `val_dataset` và `test_dataset`), gây nguy cơ *selection bias* trên riêng tập 2014. Đề án đã công bố minh bạch rủi ro này; đồng thời nhấn mạnh **hai tập CROHME 2016 (1.147 mẫu) và CROHME 2019 (1.199 mẫu) hoàn toàn không tham gia chọn checkpoint**, nên đánh giá trên 2016 và 2019 vẫn là kiểm thử độc lập.
- **Trả lời đầy đủ:** Cần lưu ý thêm rằng tại commit thực nghiệm, cả M1 lẫn M2–M5 đều chạy cùng một `HMEDatamodule` như nhau, nên phép so sánh tương đối giữ nguyên điều kiện giống nhau. Tuy nhiên về mặt chuẩn mực khoa học, khi chạy lại quy mô đầy đủ trong tương lai bắt buộc phải tách tập validation nội bộ từ 8.836 mẫu `train` và giữ nguyên 2014 làm test thuần túy.
- **Bằng chứng:** `datamodule.py` dòng 190–214; `DeAn.pdf` Mục 4.2, 5.7, 6.4.
- **Bẫy cần né:** Không nói *"ba tập 2014, 2016, 2019 đều là tập kiểm thử độc lập hoàn toàn"*.

### Câu 14: Vì sao M3$\rightarrow$M4 lại thay đổi nhiều tham số cùng lúc như vậy? Đó có phải là ablation study đúng chuẩn không?
- **Chốt nhanh:** Không, và đề án chủ động **không gọi M3$\rightarrow$M4 là ablation một biến**, mà gọi là **so sánh cấu hình**. Từ M3 sang M4 có bốn thay đổi đồng thời: thêm `relative bias`, giảm GAT từ `2 lớp` xuống `1 lớp`, giảm `8 head` xuống `4 head`, và tăng `gat_dropout` từ `0,1` lên `0,2`.
- **Trả lời đầy đủ:** Vì thay đổi bốn biến cùng lúc, kết quả M4 đạt MED tốt nhất (2,06) không thể quy kết riêng cho `relative bias` — có thể nó đến từ việc mô hình 1L/4H gọn hơn, ít bị over-smoothing hơn, hoặc do dropout 0,2. Chỉ cặp **M2–M3** mới là đối chứng gần một biến sạch nhất về thứ tự PE. Trong hướng phát triển, đề án đề xuất giữ cố định 1L/4H hoặc 2L/8H để bật/tắt riêng relative bias.
- **Bằng chứng:** `DeAn.pdf` Bảng 3.5, Mục 4.6, Mục 5.4.
- **Bẫy cần né:** Tuyệt đối không kết luận *"Relative bias giúp giảm MED xuống 2,06"*.

### Câu 15: Trong repo `config/crohme.yaml` ghi `gpus: 1`, nhưng báo cáo lại ghi huấn luyện `2 GPU Tesla T4`? Có mâu thuẫn không?
- **Chốt nhanh:** Không mâu thuẫn ạ. File `config/crohme.yaml` trên nhánh chính hiện tại là profile cấu hình chạy local/demo (1 GPU), còn các notebook huấn luyện Kaggle tại đúng các commit chạy M1–M5 đều cấu hình `gpus: 2` trên hai card Tesla T4 (riêng M1 còn có metadata CLI `--trainer.gpus=2`).
- **Trả lời đầy đủ:** Ở bước test/suy luận (và khi chạy demo), việc dùng 1 GPU hay CPU chỉ chạy qua trọng số đã đóng băng từ checkpoint, không làm thay đổi kết quả dự đoán hay metric. Đề án đã ghi rõ sự khác nhau giữa profile train (2×T4) và profile local/eval (1 GPU) trong Bảng 4.2.
- **Bằng chứng:** `config/crohme.yaml:18` vs `DeAn.pdf` Bảng 4.2 & Mục 4.5.
- **Bẫy cần né:** Không đoán mò; nêu rõ sự khác biệt giữa config local hiện tại và commit huấn luyện trên Kaggle.

### Câu 16: Trong `config/crohme.yaml` có `milestones: [300, 350]` và `patience: 20` nhưng `max_epochs: 100`. Vậy learning rate có giảm không và early stopping có chạy không?
- **Chốt nhanh:** Không cả hai ạ. Vì `max_epochs = 100` nhỏ hơn mốc `300` của `MultiStepLR`, learning rate trong 100 epoch giữ nguyên giá trị `1,0` (với Adadelta tự điều chỉnh bước cập nhật nội tại). Đồng thời, `EarlyStopping` callback **không được đăng ký** trong trainer; còn tham số `early_stopping: false` trong config là cờ điều khiển giải mã **beam search**, không phải dừng huấn luyện.
- **Trả lời đầy đủ:** Việc đọc kỹ code `lit_tamer.py` (dòng 236–265) và `config/crohme.yaml` (dòng 8–21, 48–55) giúp đề án tránh lỗi diễn giải nhầm rất hay gặp: thấy có `patience: 20` và `early_stopping: false` lại tưởng là có early stopping khi train. Thực tế việc chọn mô hình hoàn toàn dựa vào `ModelCheckpoint(monitor="val_ExpRate", mode="max")` chạy mỗi 2 epoch.
- **Bằng chứng:** `config/crohme.yaml` dòng 8–21, 48–55; `lit_tamer.py` dòng 236–265; `DeAn.pdf` Mục 4.5 & 4.7.
- **Bẫy cần né:** Không bao giờ nói *"mô hình giảm learning rate ở epoch 300"* hay *"dừng sớm nhờ early stopping"*.

### Câu 17: Batch size thực tế khi huấn luyện là bao nhiêu khi dùng `data_iterator`?
- **Chốt nhanh:** Mỗi tiến trình GPU đặt giới hạn tối đa `train_batch_size = 8` ảnh (nên với 2 GPU, global batch danh nghĩa tối đa là **16 mẫu/step**), nhưng **số ảnh thực tế trong mỗi batch biến thiên động** vì `data_iterator` gom ảnh theo diện tích tích lũy không vượt quá `max_size = 320.000`.
- **Trả lời đầy đủ:** Trong `datamodule.py` (dòng 36–51), các ảnh được sắp xếp theo diện tích $H \times W$; khi thêm ảnh vào batch, nếu `biggest_image_size * (i + 1) > 320000` hoặc `i == 8`, batch được đóng lại. Cách này tránh tràn VRAM với ảnh công thức quá dài, nhưng làm số mẫu mỗi gradient step thay đổi theo độ lớn của ảnh.
- **Bằng chứng:** `datamodule.py` dòng 21–75; `DeAn.pdf` Mục 4.4.
- **Bẫy cần né:** Không khẳng định *"mỗi step luôn có đúng 16 ảnh"*.

### Câu 18: Với M2, tại sao checkpoint tốt nhất lại nằm ở epoch 77 (49,39%) trong khi epoch 99 lại tụt xuống 46,15%?
- **Chốt nhanh:** Đó chính là lý do giao thức không lấy epoch cuối (`last.ckpt`) mà dùng `ModelCheckpoint` lưu trọng số có `val_ExpRate` cao nhất. Ở cuối quá trình train với `lr=1.0` không giảm theo scheduler, mô hình có dấu hiệu dao động/overfitting nhẹ trên validation ở những epoch cuối.
- **Trả lời đầy đủ:** Hiện tượng này minh họa rõ tại sao đường cong huấn luyện đẹp hay metric ở epoch cuối không thay thế được quy tắc chọn checkpoint nhất quán đã định trước trong `ModelCheckpoint`.
- **Bằng chứng:** `DeAn.pdf` Mục 5.6 (dòng 128 `chapter-05-results.tex`).
- **Bẫy cần né:** Không nói *"M2 hội tụ ổn định tại 49,39% đến hết epoch 100"*.

---

## NHÓM D — Dữ Liệu, Metric, Phân Tích Lỗi & So Sánh Nghiên Cứu (Câu 19–24)

### Câu 19: Vì sao phải dùng cả `ExpRate`, `ExpRate <= 1`, `ExpRate <= 2` và `MED`? Một chỉ số `ExpRate` không đủ sao?
- **Chốt nhanh:** `ExpRate` là thước đo "tất cả hoặc không có gì" (khớp 100% chuỗi token): chỉ sai 1 ký tự như `a` thành `o` trong công thức dài 30 token cũng bị tính là 0 điểm. Ngược lại, **MED** (Mean Edit Distance ở cấp token LaTeX) và các ngưỡng `≤ 1`, `≤ 2` đo mức độ sai lệch gần đúng — rất quan trọng trong thực tế hỗ trợ người dùng sửa nhanh công thức.
- **Trả lời đầy đủ:** Ví dụ rõ nhất nằm ở CROHME 2019: M3 có ExpRate (47,87%) thấp hơn M1 (48,54%), nhưng trên chính tập này M3 lại đạt `ExpRate ≤ 2` cao nhất (77,98%) và MED thấp nhất (2,02). Phân tích `errors_2019.json` chứng minh trên các mẫu sai của M3, MED chỉ là 3,88 (thấp hơn 2014 là 4,29 và 2016 là 4,45) và 57,8% số mẫu sai chỉ lệch 1–2 edit.
- **Bằng chứng:** `lit_tamer.py:202` (`editdistance.eval(pred, gt)` ở mức danh sách token); `DeAn.pdf` Bảng 5.1–5.2 & Hình 5.3.
- **Bẫy cần né:** Nhớ rõ `editdistance` tính ở **cấp token LaTeX** (như `\frac`, `{`, `x`), không phải cấp ký tự ASCII; và `MED` là trung bình trên toàn bộ tập (cả mẫu đúng `dist=0`), còn `3,88` là trung bình chỉ tính trên 625 mẫu sai.

### Câu 20: Sự khác nhau giữa `TB Macro` và `TB Pooled` trong MED là gì? Tại sao bảng chính dùng `TB Macro`?
- **Chốt nhanh:** `TB Macro` là trung bình cộng không trọng số của 3 năm (mỗi tập 2014, 2016, 2019 có trọng số $1/3$), còn `TB Pooled` là tổng khoảng cách trên cả 3.332 mẫu chia cho 3.332 (các tập nhiều mẫu hơn như 2019 có trọng số lớn hơn). Bảng chính dùng `TB Macro` để đối xứng với cách tính trung bình 3 năm của ExpRate, đồng thời đối chiếu thêm `TB Pooled` cho thấy kết quả gần như trùng khớp (M1 `2,10`, M3 `2,13`, M4 `2,06`).
- **Trả lời đầy đủ:** Tổng số mẫu kiểm thử là $986 + 1.147 + 1.199 = 3.332$ mẫu. Hai cách tính cho cùng một thứ tự xếp hạng: M4 (2,06) < M1 (2,10) < M3 (2,14/2,13) < M2 (2,21) < M5 (2,65/2,66).
- **Bằng chứng:** `RESULTS_FREEZE.md` Mục 4; `Ra_soat_DeAn_Phan_Hoang_Khai.docx` Mục 3.1.
- **Bẫy cần né:** Không nhầm lẫn giữa hai cột khi bị hỏi công thức tính trung bình.

### Câu 21: Có thể kết luận "CROHME 2019 là tập khó nhất" vì ExpRate của mọi mô hình đều thấp nhất trên 2019 không?
- **Chốt nhanh:** Không nên kết luận đơn giản như vậy. Dù ExpRate trên 2019 thấp hơn 2014 và 2016, **MED trên nhóm mẫu sai của M3 ở tập 2019 lại thấp nhất** (3,88 so với 4,29 và 4,45) và `ExpRate ≤ 2` của M3 lại cao nhất (77,98%). Vì chưa kiểm toán phân bố độ dài và cấu trúc từng năm, đề án chỉ kết luận các năm có đặc trưng phân bố khác nhau.
- **Trả lời đầy đủ:** Một tập có nhiều biểu thức dài hơn chút hoặc có một vài ký hiệu dễ nhầm hoa/thường (`H/M`, `F/f`, `g/y`) sẽ kéo ExpRate xuống, nhưng không đồng nghĩa mô hình "sụp đổ" về cấu trúc. Đây là phát hiện tinh tế từ việc đọc song song `ExpRate` và `errors_2019.json`.
- **Bằng chứng:** `DeAn.pdf` Mục 5.5 (`chapter-05-results.tex` dòng 92–104).
- **Bẫy cần né:** Tránh phát biểu *"2019 khó nhất"*.

### Câu 22: Các lỗi chính của M3 trong `errors_2019.json` là gì? Tại sao GAT chưa giải quyết hết các lỗi này?
- **Chốt nhanh:** Phân tích 625 mẫu sai của M3 trên 2019 cho thấy 3 nhóm lỗi: (1) **nhầm hình dạng ký hiệu gần nhau** (như `\Delta A` vs `A A`, `H/M`, `F/f`, `g/y`); (2) **lỗi quan hệ không gian** (chỉ số trên/dưới, căn, ngoặc); và (3) **lỗi lan truyền chuỗi dài**. GAT trên feature-grid chỉ giúp tổng hợp ngữ cảnh cục bộ 8 hướng, chứ không tăng độ phân giải nét chữ để phân biệt ký tự giống nhau, cũng không có cơ chế ràng buộc ngữ pháp LaTeX tường minh.
- **Trả lời đầy đủ:** Ví dụ thực tế trong `errors_2019.json`: mẫu `UN19_1010_em_142` dự đoán `\Delta A` thay vì `A A` (`dist=1`), hay `ISICal19_1207_em_840` dự đoán `\sqrt{- H}` thay vì `\sqrt{- M}` (`dist=1`). Những lỗi 1-edit này thuộc về nhận dạng thị giác tinh và nhập nhằng nét viết tay, cần đặc trưng độ phân giải cao hơn hoặc mô hình ngôn ngữ/hậu xử lý.
- **Bằng chứng:** `errors_2019.json`; `DeAn.pdf` Bảng 5.4 & Mục 5.5.
- **Bẫy cần né:** Cần nói rõ nhóm 3 kiểu lỗi là **phân loại định tính** từ quan sát artifact, chưa phải thống kê phần trăm tự động cho từng loại lỗi.

### Câu 23: So sánh mô hình của đề án với TAMER (AAAI 2025) và CoMER (IJCAI 2022) — cái gì giữ nguyên, cái gì mới?
- **Chốt nhanh:** Đề án kế thừa nguyên vẹn **DenseNet encoder**, **Transformer Decoder với ARM (cross & self coverage)** của CoMER và **huấn luyện hai chiều + đầu StructSim loss** của TAMER (giữ ở M1 Baseline). Điểm mới khảo sát thêm ở M2–M5 là chèn **Grid Graph 8 hướng + GAT** (và **relative position bias** 9 hướng ở M4/M5) vào giữa DenseNet và 2D Positional Encoding.
- **Trả lời đầy đủ:** Nhờ giữ nguyên toàn bộ bộ giải mã và hàm mất mát của TAMER từ M1 sang M2–M5, mọi khác biệt đo được giữa M1 và M2/M3 đều phản ánh trực tiếp tác động của khối GAT và vị trí đặt PE, chứ không bị lẫn với việc thay đổi decoder hay hàm loss.
- **Bằng chứng:** `tamer.py`, `decoder.py`, `arm.py`; `DeAn.pdf` Mục 3.5 & 2.4.
- **Bẫy cần né:** Không được nói mất cân đối rằng hệ thống không có `StructSim` hay `ARM` chỉ có ở M3.

### Câu 24: Vì sao có `vocab_size: 113` trong `crohme.yaml` nhưng trong `tamer.py` và `decoder.py` lại thấy default `vocab_size = 114`?
- **Chốt nhanh:** Trong code, `114` chỉ là giá trị default trong chữ ký hàm Python (`tamer.py:26`, `decoder.py:110`), còn khi chạy thực tế bằng `crohme.yaml` (dòng 35) hoặc `LitTAMER` (dòng 42) giá trị được truyền vào là **`113`** (`110` ký hiệu trong `dictionary.txt` cộng 3 token đặc biệt `<pad>=0`, `<sos>=1`, `<eos>=2`).
- **Trả lời đầy đủ:** Khi `LitTAMER` khởi tạo `TAMER`, nó truyền `vocab_size=113` từ hyperparameters của file YAML đè lên default `114` của lớp `TAMER` và `Decoder`. Đây là chi tiết rất thực tế nếu Hội đồng mở file `tamer.py` và thắc mắc sự lệch số `113` vs `114`.
- **Bằng chứng:** `config/crohme.yaml:35`, `lit_tamer.py:42`, `tamer.py:26`.
- **Bẫy cần né:** Không trả lời nhầm rằng từ điển có 114 token khi dùng `crohme.yaml`.

---

## NHÓM E — Demo Thực Tế, Khả Năng Ứng Dụng & Hướng Phát Triển (Câu 25–30)

### Câu 25: Trong `App` demo thấy có bước OpenCV dò bounding box — vậy có mâu thuẫn với tuyên bố "không dùng bounding box" không?
- **Chốt nhanh:** Hoàn toàn không mâu thuẫn ạ. Bước OpenCV trong `Expression Page Explorer` thực hiện ở **cấp trang giấy** (tách một trang bài tập chứa nhiều dòng/nhiều công thức thành từng ảnh crop chứa **1 biểu thức đơn lẻ**). Còn mô hình CNN-GAT bên trong nhận vào ảnh của 1 biểu thức đơn đó và **không dùng bounding box để tách từng ký hiệu** bên trong biểu thức.
- **Trả lời đầy đủ:** Bộ dữ liệu CROHME gồm các ảnh đã cắt sẵn một biểu thức đơn lẻ, còn ảnh chụp bài tập thực tế chứa cả trang giấy. Do đó ứng dụng demo bổ sung tầng tiền xử lý phát hiện/sắp xếp vùng biểu thức (`detector.py`) và chuẩn hóa nền đen chữ trắng (`CROHME-like bitmap`) trước khi gọi model nhận dạng.
- **Bằng chứng:** `App/CROHME_M4_NEXT_PHASE_SPEC.md` Mục 1; `App/backend/tools/real_m4_server.py`.
- **Bẫy cần né:** Phân biệt rạch ròi: **Page-level expression cropping** (trong App) vs **Symbol-level bounding box** (không có trong mô hình HMER).

### Câu 26: Tại sao trong thư mục `App` server suy luận lại đặt tên `real_m4_server.py`? Có chạy được checkpoint M3 không?
- **Chốt nhanh:** Có ạ. `real_m4_server.py` mặc định trỏ tới checkpoint của **M4** vì M4 đạt **MED trung bình thấp nhất (2,06)** — phù hợp nhất cho ứng dụng trợ lý nhập liệu có người dùng sửa lỗi nhanh. Tuy nhiên, kiến trúc API hoàn toàn giống nhau và server hỗ trợ đổi trực tiếp sang checkpoint **M3** bằng biến môi trường `M4_CKPT_PATH`.
- **Trả lời đầy đủ:** Việc dùng M4 làm mặc định ở tầng ứng dụng hoàn toàn nhất quán với kết luận Chương 6 (`chapter-06-conclusion.tex` dòng 42): *"Khi triển khai thực tế, lựa chọn mô hình phải phụ thuộc yêu cầu: ưu tiên công thức chính xác tuyệt đối hay ưu tiên đầu ra gần đúng để hậu xử lý."*
- **Bằng chứng:** `App/backend/tools/real_m4_server.py:17,50`; `DeAn.pdf` Mục 6.3.
- **Bẫy cần né:** Không nói M4 được chọn mặc định vì M4 "mạnh hơn M3 về mọi mặt".

### Câu 27: Ảnh thực tế chụp từ giấy trắng mực đen khác gì với ảnh CROHME khi đưa vào mô hình?
- **Chốt nhanh:** Ảnh CROHME là **nền đen (`0`), nét trắng (`255`)** sạch từ dữ liệu stroke; còn ảnh chụp ngoài thực tế là nền trắng, nét tối, có bóng đổ, độ dày nét không đều và kích thước tự do. Nếu đưa thẳng vào mô hình mà không nghịch đảo màu và nhị phân hóa, mô hình sẽ dự đoán sai hoàn toàn.
- **Trả lời đầy đủ:** Trong `real_m4_server.py` (dòng 118–131), ảnh đầu vào được chuyển mức xám, kiểm tra nếu nền trắng nhiều hơn nền đen thì nghịch đảo (`255 - gray`), phân ngưỡng về `0/255`, rồi đưa qua `ScaleToLimitRange(16..1024, 16..256)` giống hệt lúc huấn luyện.
- **Bằng chứng:** `real_m4_server.py` dòng 118–131; `transforms.py` dòng 9–43.
- **Bẫy cần né:** Thẳng thắn thừa nhận **domain gap** (nhiễu giấy, bóng đổ, nét viết liền) là nguyên nhân chính khiến độ chính xác thực tế thấp hơn trên CROHME chuẩn.

### Câu 28: Với ExpRate khoảng ~50% trên CROHME, hệ thống này đã dùng vào thực tế được chưa và nên dùng theo kịch bản nào?
- **Chốt nhanh:** Chưa phù hợp để **chấm điểm tự động hoàn toàn không có con người**, nhưng **phù hợp làm công cụ trợ lý nhập liệu LaTeX có hậu kiểm (human-in-the-loop)**, vì gần 77% số mẫu (ExpRate$\le 2$) đúng hoàn toàn hoặc chỉ sai tối đa 1–2 token — sửa nhanh hơn nhiều so với gõ LaTeX từ đầu.
- **Trả lời đầy đủ:** Giao diện `Expression Page Explorer` được thiết kế đúng theo triết lý này: quét cả trang, nhận dạng ra LaTeX, render ngay bằng KaTeX để người dùng nhìn trực quan và sửa tay 1–2 chỗ sai trước khi export.
- **Bằng chứng:** `DeAn.pdf` Mục 5.5 & 6.3; `App/IMPLEMENTATION_REPORT.md`.
- **Bẫy cần né:** Không thổi phồng thành *"đã sẵn sàng thay thế hoàn toàn việc chấm thi tự động"*.

### Câu 29: Để một nhóm nghiên cứu khác tái lập (reproduce) kết quả của đề án, cần những gì và hiện tại còn thiếu gì?
- **Chốt nhanh:** Repo hiện đã có mã nguồn phân nhánh, commit huấn luyện, run ID, file cấu hình, checkpoint M3–M5 và các file `pred_*.json` / `errors_*.json` để kiểm toán lại số liệu. Tuy nhiên, tái lập hoàn chỉnh 100% vẫn còn thiếu: **dependency lock file đầy đủ** cho môi trường Kaggle cũ, **checksum cho mọi checkpoint (kể cả M1/M2)**, và **lặp nhiều seed**.
- **Trả lời đầy đủ:** Đây là lý do đề án phân biệt rõ giữa *khả năng kiểm toán số liệu* (auditability — đã đạt từ `pred_*.json`) và *tái lập huấn luyện bit-exact* (full reproducibility — còn giới hạn cần hoàn thiện).
- **Bằng chứng:** `DeAn.pdf` Mục 4.6, 4.8 & 6.2.
- **Bẫy cần né:** Không khẳng định *"bấm 1 lệnh là train lại ra y hệt từng chữ số thập phân"*.

### Câu 30: Nếu có thêm 3 tháng để phát triển tiếp đề tài này, bạn sẽ ưu tiên làm gì trước?
- **Chốt nhanh:** Em sẽ đi theo đúng lộ trình 4 bước của Chương 6, **ưu tiên độ tin cậy thực nghiệm trước khi tăng độ phức tạp mô hình**: (1) tách validation set nội bộ khỏi train và chạy tối thiểu 3 seed để có `mean ± SD`; (2) chạy ablation 1 biến chuẩn cho relative bias và số lớp/head; (3) tối ưu GAT sang dạng thưa `O(N)` hoặc thử kết nối vùng xa; và (4) chuẩn hóa bộ phân tích lỗi định lượng kết hợp hậu xử lý cú pháp LaTeX.
- **Trả lời đầy đủ:** Việc đưa ra thứ tự ưu tiên rõ ràng (sửa giao thức $\rightarrow$ ablation sạch $\rightarrow$ tối ưu sparse graph $\rightarrow$ error taxonomy & post-processing) cho thấy tư duy nghiên cứu bài bản, biết cái gì là nền tảng phải sửa trước thay vì chạy theo mô hình phức tạp hơn một cách mù quáng.
- **Bằng chứng:** `DeAn.pdf` Mục 6.5 & Hình 6.1.
- **Bẫy cần né:** Không hứa *"sẽ train thêm 1.000 epoch hay gom tất cả mọi bộ dữ liệu trên thế giới"*.
