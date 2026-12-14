# Kịch Bản Thuyết Trình Bảo Vệ Đề Án Thạc Sĩ

**Đề tài:** *Nghiên cứu mô hình lai CNN-GNN trong nhận dạng biểu thức toán học viết tay*  
**Mục tiêu thời lượng:** Bản chuẩn **11 phút 30 giây** (an toàn tuyệt đối trong khung 12–15 phút). Có kèm **Bản rút gọn 8 phút** ở cuối file.

> [!TIP]
> **Quy tắc trình bày:** Không đọc nguyên văn từng chữ trên slide. Hãy nói bằng giọng tự nhiên, nhìn Hội đồng nhiều hơn nhìn màn hình, và dùng chính những câu "nắn dòng" bên dưới để chủ động khóa các điểm Hội đồng hay bắt bẻ.

---

## PHẦN 1 — BẢN CHUẨN 11 PHÚT 30 GIÂY (Slide 1 $\rightarrow$ Slide 15)

### Slide 1 — Trang bìa `[00:00 – 00:25 | 25s]`
> Kính thưa Chủ tịch Hội đồng, kính thưa Quý Thầy Cô trong Hội đồng chấm đề án tốt nghiệp. Em tên là **Phan Hoàng Khải**, mã học viên **2531308**, lớp KMT25A. Hôm nay em xin phép trình bày đề án tốt nghiệp thạc sĩ ngành Khoa học máy tính với đề tài: *"Nghiên cứu mô hình lai CNN-GNN trong nhận dạng biểu thức toán học viết tay"*, dưới sự hướng dẫn khoa học của **TS. Bùi Mạnh Quân**.

### Slide 2 — Bối cảnh & Tính cấp thiết `[00:25 – 01:10 | 45s]`
> Bài toán Nhận dạng Biểu thức Toán học Viết tay (HMER) có nhiệm vụ chuyển một ảnh biểu thức 2D thành chuỗi mã cấu trúc LaTeX 1D. Khác với OCR chữ viết thông thường, HMER không chỉ nhận đúng từng ký hiệu mà còn phải nắm bắt **quan hệ không gian lồng ghép** như tử số–mẫu số, chỉ số trên–dưới hay dấu căn. Chỉ cần sai một token hoặc mất một cặp ngoặc nhọn là toàn bộ biểu thức mất đi ý nghĩa toán học đúng.
> *(Đã sửa lỗi hiển thị `\frac{x_i^2}{\sqrt{a_i}+b}` trên bộ slide chuẩn mới).*

### Slide 3 — Khoảng trống nghiên cứu & Định vị hướng tiếp cận `[01:10 – 01:55 | 45s]`
> Hiện nay có hai hướng phổ biến. Hướng **CNN–Transformer** học đặc trưng cục bộ tốt nhưng quan hệ không gian vẫn chỉ được học ngầm qua tích chập và attention. Hướng **Symbol Graph** mô hình hóa quan hệ ký hiệu tường minh nhưng lại phụ thuộc vào bộ phát hiện bounding box hoặc nhãn phân đoạn ký hiệu rất tốn kém.
>
> Vì vậy, đề án khảo sát một hướng dung hòa: **xây dựng Grid Graph trực tiếp trên feature map của CNN rồi dùng GAT truyền thông điệp**, giữ nguyên tính chất end-to-end ảnh–chuỗi mà **không cần nhãn bounding box hay Symbol Layout Graph**.

### Slide 4 — Mục tiêu nghiên cứu `[01:55 – 02:30 | 35s]`
> Đề án đặt ra bốn mục tiêu cụ thể:
> 1. Thiết lập grid graph trực tiếp trên feature map DenseNet không cần nhãn phụ.
> 2. Thiết kế chuỗi đối chứng có kiểm soát để bóc tách tác động của GAT và **vị trí đặt Positional Encoding (PE)**.
> 3. Đánh giá đa chiều bằng cả **ExpRate** (khớp 100%), ngưỡng sai số $\le 1, \le 2$ và **Mean Edit Distance (MED)** trên chuẩn CROHME.
> 4. Thiết lập hồ sơ **provenance** đầy đủ gồm mã commit, cấu hình, checkpoint và artifact dự đoán để đảm bảo khả năng kiểm toán lại kết quả.

### Slide 5 — Dữ liệu CROHME & Phạm vi `[02:30 – 03:10 | 40s]`
> Thực nghiệm sử dụng bộ dữ liệu chuẩn **CROHME** ở dạng ảnh raster offline, tổng cộng **12.168 mẫu**, gồm 8.836 mẫu huấn luyện và ba tập đánh giá năm 2014 (986 mẫu), 2016 (1.147 mẫu) và 2019 (1.199 mẫu).
>
> Em xin nhấn mạnh rõ phạm vi: mỗi đỉnh trong đồ thị biểu diễn vùng đặc trưng của một ô feature map, chứ không giả định là từng ký hiệu toán học riêng lẻ; và theo cấu hình kế thừa từ mã nguồn gốc, tập **2014** vừa làm validation chọn checkpoint vừa xuất hiện ở bảng đánh giá — đây là điểm hạn chế mà đề án sẽ trình bày minh bạch ở phần sau.

### Slide 6 — Kiến trúc tổng thể Pipeline `[03:10 – 04:05 | 55s]`
> Luồng xử lý tổng quát đi theo năm bước: ảnh xám đầu vào qua **DenseNet** để trích xuất đặc trưng và chiếu về chiều $d = 256$; tiếp theo, feature map được trải thành **Grid Graph** đi qua mô-đun **GAT**; sau khi truyền tin đồ thị, mô hình mới cộng **2D Positional Encoding**; và cuối cùng **Transformer Decoder** tích hợp cơ chế Coverage Refinement (ARM) sẽ sinh chuỗi LaTeX.
>
> Điểm kỹ thuật cốt lõi nằm ở vị trí bước số 3 và số 4: **cộng 2D PE sau GAT** thay vì trước GAT.

### Slide 7 — Cơ chế Grid Graph 8 hướng & GAT `[04:05 – 04:55 | 50s]`
> Cụ thể, với feature map kích thước $H \times W$, mỗi ô $(r,c)$ trở thành một đỉnh trong đồ thị gồm $N = HW$ nút. Mỗi nút kết nối với **8 nút lân cận** (ngang, dọc, hai đường chéo) cộng thêm **1 self-loop** để ổn định softmax, đồng thời **ngắt mọi cạnh nối tới vùng padding** dựa theo mask giảm mẫu từ ảnh gốc.
>
> Các lớp GAT sử dụng multi-head attention với vector attention dùng chung cho các head, kết hợp kết nối tắt **residual và LayerNorm** để cập nhật đặc trưng cục bộ theo nội dung ảnh.

### Slide 8 — Thiết kế 5 cấu hình đối chứng M1–M5 `[04:55 – 05:50 | 55s]`
> Để kiểm chứng giả thuyết, đề án khảo sát năm cấu hình:
> - **M1** là Baseline DenseNet–Transformer kế thừa khung TAMER, không có GAT.
> - **M2** và **M3** cùng dùng GAT 2 lớp, 8 head, nhưng **M2 đặt PE trước GAT**, còn **M3 chuyển PE ra sau GAT** — đây là **cặp đối chứng sạch nhất** về thứ tự kiến trúc.
> - **M4** thử nghiệm cấu hình Coordinate-Aware GAT gọn hơn (1 lớp, 4 head, dropout 0.2) bổ sung **9 tham số relative position bias** ứng với 9 hướng lân cận.
> - **M5** giữ relative bias nhưng tăng quy mô lên 2 lớp, 8 head để kiểm tra khả năng mở rộng.

### Slide 9 — Giao thức huấn luyện & Provenance `[05:50 – 06:30 | 40s]`
> Tất cả các mô hình được huấn luyện trên Kaggle với **2 GPU Tesla T4**, mixed precision 16-bit, tối đa **100 epoch**, optimizer Adadelta (`lr=1.0`), dynamic batching theo tổng diện tích ảnh, kết hợp huấn luyện hai chiều và structural similarity loss từ baseline. Khi suy luận sử dụng beam search với **beam size = 10**.
>
> Toàn bộ mã commit huấn luyện, MLflow/W&B run ID, checkpoint và file `pred_YYYY.json` / `errors_YYYY.json` đều được đóng băng trong repository để kiểm tra lại từng con số.

### Slide 10 — Kết quả định lượng M1–M5 `[06:30 – 07:35 | 65s]`
> Bảng và biểu đồ thể hiện kết quả tính lại trực tiếp từ artifact dự đoán trên cả ba tập CROHME:
> - Về **ExpRate trung bình macro**, Baseline **M1** giữ mức cao nhất là **50,10%**. Mô hình chính **M3** đạt **49,17%**, đứng đầu nhóm có GAT, đặc biệt vượt nhẹ M1 trên tập 2016 (**50,74%** so với 50,65%) và đạt `ExpRate ≤ 2` (**77,98%**) cùng MED (**2,02**) tốt nhất trên tập 2019.
> - Về **Mean Edit Distance (MED)**, **M4** đạt mức thấp nhất toàn bộ là **2,06** (so với 2,10 của M1 và 2,14 của M3).
> - Như vậy, đề án báo cáo trung thực rằng **GAT chưa thắng baseline tuyệt đối trên mọi chỉ số**, mà mang lại ưu thế cạnh tranh theo từng tập dữ liệu và giúp giảm mức độ sai lệch trên tập 2019 (M3) cũng như MED trung bình (M4).

### Slide 11 — Tác động vị trí PE (M2 vs M3) & Kết quả âm M5 `[07:35 – 08:25 | 50s]`
> Khi so sánh cặp sạch nhất **M2 và M3**: đặt PE trước GAT ở M2 làm ExpRate tụt xuống **47,84%** (-2,26 điểm phần trăm so với M1), nguyên nhân là phép tổng hợp có trọng số trong GAT làm nhòe thông tin tọa độ tuyệt đối. Khi đưa PE ra sau GAT ở **M3**, kết quả phục hồi **+1,33 điểm phần trăm** ExpRate lên **49,17%** và giảm MED từ 2,21 xuống 2,14.
>
> Ngược lại, khi mở rộng lên 2 lớp 8 head ở **M5**, ExpRate giảm mạnh còn **43,35%** — cho thấy việc xếp chồng nhiều lớp GAT cùng bias trên đồ thị lưới hẹp dễ gây hiện tượng làm trơn đặc trưng hoặc khó tối ưu trong 100 epoch; đề án giữ M5 như một **negative result** có giá trị cảnh báo.

### Slide 12 — Phân tích lỗi định tính của M3 trên CROHME 2019 `[08:25 – 09:15 | 50s]`
> Để hiểu vì sao M3 đạt MED và `ExpRate ≤ 2` tốt nhất trên CROHME 2019 dù ExpRate chưa vượt M1, em kiểm tra **625 mẫu sai** trong `errors_2019.json`. Có **239 mẫu sai đúng 1 edit** (38,2%) và **122 mẫu sai 2 edit** (19,5%) — tức **hơn một nửa số lỗi (57,8%) chỉ lệch 1 đến 2 thao tác chỉnh sửa**, với MED tính riêng trên nhóm sai chỉ là **3,88** (thấp hơn mức 4,29 ở 2014 và 4,45 ở 2016).
>
> Ba nhóm lỗi phổ biến gồm: nhầm ký hiệu tương đồng hình dạng ($g/y$, $m/n$, hoa/thường), nhầm quan hệ chỉ số/căn thức, và sai lan truyền trên chuỗi dài. Trong ứng dụng thực tế có người dùng rà soát, sửa 1–2 token trên biểu thức giữ đúng khung cấu trúc tiết kiệm công sức hơn rất nhiều so với nhập lại từ đầu.

### Slide 13 — Tổng kết đóng góp chính `[09:15 – 09:50 | 35s]`
> Tóm lại, đề án có bốn đóng góp chính:
> 1. Triển khai hoàn chỉnh pipeline **Feature-Grid GAT** tích hợp vào DenseNet–Transformer không cần nhãn phụ, kèm ứng dụng demo thực nghiệm.
> 2. Chỉ ra bằng chứng đối chứng về vai trò sống còn của thứ tự **PE đặt sau GAT** (cặp M2–M3).
> 3. Đánh giá đa metric (`ExpRate`, `≤ 1`, `≤ 2`, `MED`) và phân tích lỗi từ artifact thực tế.
> 4. Thiết lập hồ sơ provenance minh bạch và báo cáo trung thực cả các kết quả âm (M2, M5).

### Slide 14 — Hạn chế của nghiên cứu `[09:50 – 10:35 | 45s]`
> Đề án tự đánh giá thẳng thắn ba hạn chế còn tồn tại:
> 1. **Một seed/cấu hình (`seed=7`):** Do giới hạn GPU, chưa có nhiều seed để kiểm định ý nghĩa thống kê cho các chênh lệch nhỏ như 0,09 điểm % trên tập 2016.
> 2. **Nhiễu biến ở M4 và M5:** Từ M3 sang M4 thay đổi đồng thời bốn yếu tố (bias, số lớp, số head, dropout); từ M4 sang M5 đổi đồng thời lớp và head — nên chỉ kết luận ở cấp độ cấu hình, chưa tách được đóng góp riêng lẻ của relative bias.
> 3. **Selection bias trên tập 2014:** Do kế thừa `HMEDatamodule` dùng 2014 chọn checkpoint, riêng tập 2014 không phải test thuần túy; tuy nhiên hai tập 2016 và 2019 vẫn hoàn toàn độc lập.

### Slide 15 — Hướng phát triển `[10:35 – 11:20 | 45s]`
> Từ các hạn chế trên, lộ trình phát triển tiếp theo ưu tiên **độ tin cậy thực nghiệm trước độ phức tạp kiến trúc**:
> - **Bước 1:** Tách tập validation độc lập từ tập train và chạy tối thiểu 3–5 seed để có khoảng tin cậy.
> - **Bước 2:** Chạy ablation một biến chuẩn (giữ nguyên 2L/8H hoặc 1L/4H, chỉ bật/tắt relative bias).
> - **Bước 3:** Tối ưu đồ thị sang **sparse attention** để hạ chi phí bộ nhớ từ $O(BN^2)$ xuống tuyến tính theo số cạnh, hoặc thử nghiệm kết nối đa tỉ lệ.
> - **Bước 4:** Chuẩn hóa bộ gán nhãn lỗi định lượng và hoàn thiện hậu xử lý cú pháp LaTeX cho hệ thống trợ lý nhập công thức.
> *(Đã sửa typo lặp chữ ở Giai đoạn 4 thành `"tối ưu hóa hậu xử lý"` trong bộ slide chuẩn mới).*

### Lời kết `[11:20 – 11:30 | 10s]`
> Phần trình bày của em đến đây là kết thúc. *(Nếu có demo ngắn thì chuyển sang demo 60–90s tại đây nếu được phép).* Em xin trân trọng cảm ơn Quý Thầy Cô trong Hội đồng đã lắng nghe và rất mong nhận được các câu hỏi, nhận xét đóng góp từ Hội đồng.

---

## PHẦN 2 — BẢN RÚT GỌN 8 PHÚT (Dự phòng khi Hội đồng yêu cầu nói nhanh)

| Khung giờ | Slide | Ý bắt buộc phải giữ khi cắt ngắn |
| :---: | :---: | :--- |
| `00:00 – 00:50` | 1, 2, 3 | Chào Hội đồng, nêu bài toán HMER (cấu trúc 2D $\rightarrow$ 1D LaTeX) và lý do chọn **Feature-Grid GAT** (không cần bounding box / SLG như Symbol Graph). |
| `00:50 – 02:10` | 4, 5, 6, 7 | Lướt nhanh mục tiêu & bộ CROHME `12.168` mẫu. Tập trung vào pipeline `DenseNet -> 8-neighbor Grid Graph + GAT -> 2D PE -> Transformer Decoder` và điểm nhấn **PE đặt sau GAT**. |
| `02:10 – 03:20` | 8, 9 | Giới thiệu bảng 5 cấu hình M1–M5 (nhấn cặp đối chứng sạch M2–M3) và thiết lập 2xT4, 100 epoch, provenance lưu JSON/ckpt. |
| `03:20 – 05:30` | 10, 11, 12 | Đọc thẳng các con số đinh: M1 (`50.10%` / MED `2.10`), M2 (`47.84%`), M3 (`49.17%`, vượt M1 trên 2016 = `50.74%`, tốt nhất `<=2` & MED trên 2019), M4 (MED tốt nhất `2.06`), M5 (`43.35%` negative result). Giải thích bài học PE sau GAT (+1.33 đpt) và phân bố 625 lỗi M3-2019 (57,8% sai $\le 2$ edit). |
| `05:30 – 07:30` | 13, 14, 15 | Đọc 4 đóng góp + **thẳng thắn thừa nhận 3 hạn chế** (1 seed, M4 đổi 4 biến, 2014 val=test) + 4 bước hướng phát triển. Cảm ơn Hội đồng. |
