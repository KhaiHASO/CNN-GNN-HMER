# Tờ Ghi Nhớ Bảo Vệ 1 Trang (Cheat Sheet — In Cầm Tay 22/12/2026)

**HV:** Phan Hoàng Khải (`2531308`) | **Ngành:** Khoa học máy tính (`8480101`) | **GVHD:** TS. Bùi Mạnh Quân | **QĐ:** `1174/QĐ-ĐHCNKT` (18/03/2026)  
**Tên đề tài:** *Nghiên cứu mô hình lai CNN-GNN trong nhận dạng biểu thức toán học viết tay*

---

## 1. Bảng Số Liệu Đóng Băng M1–M5 (`RESULTS_FREEZE.md` & `DeAn.pdf`)

| Tập / Chỉ số | M1 (Baseline) | M2 (PE trước) | **M3 (PE sau — Chính)** | M4 (Coord 1L/4H) | M5 (Coord 2L/8H) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **2014** *(986)*: ExpRate / $\le 1$ / $\le 2$ / **MED** | **51,12** / **69,98** / **77,69** / 1,99 | 49,39 / 66,53 / 75,25 / 2,22 | 48,88 / 66,73 / 75,36 / 2,19 | 49,90 / 67,44 / 77,18 / **1,98** | 46,65 / 63,99 / 73,43 / 2,48 |
| **2016** *(1.147)*: ExpRate / $\le 1$ / $\le 2$ / **MED** | 50,65 / **67,92** / **76,02** / 2,17 | 47,43 / 64,95 / 74,72 / 2,31 | **50,74** / 66,96 / 75,85 / 2,19 | 49,17 / 67,13 / 75,76 / **2,13** | 45,68 / 63,03 / 73,23 / 2,53 |
| **2019** *(1.199)*: ExpRate / $\le 1$ / $\le 2$ / **MED** | **48,54** / **68,14** / 77,23 / 2,14 | 46,71 / 66,89 / 75,90 / 2,11 | 47,87 / 67,81 / **77,98** / **2,02** | 47,87 / 67,72 / 76,90 / 2,08 | 37,70 / 58,97 / 70,14 / 2,93 |
| **TB Macro**: **ExpRate** / $\le 1$ / $\le 2$ / **MED** | **50,10** / **68,68** / **76,98** / 2,10 | 47,84 / 66,12 / 75,29 / 2,21 | **49,17** / 67,17 / 76,40 / 2,14 | 48,98 / 67,43 / 76,61 / **2,06** | 43,35 / 62,00 / 72,27 / 2,65 |
| **Chênh lệch bước chuyển ($\Delta$)** | Mốc gốc | M2–M1: `-2,26 đpt` / `+0,11` | **M3–M2: `+1,33 đpt` / `-0,07`** | M4–M3: `-0,19 đpt` / `-0,08` | M5–M4: `-5,63 đpt` / `+0,59` |
| **Run ID / Commit** | W&B `8ivyzmlm` / `26318be` | `8b964c54...` / `c367169` | **`defiant-mole-974`** `2e261118...` / `fd40fe7` | `skittish-worm-90` `c861d5eb...` / `8f2af9e` | `welcoming-dog-350` `e44ee129...` / `29aa18b` |

- **Lỗi M3 trên CROHME 2019 (625 mẫu sai):** `239` edit=1 (`38,2%`) + `122` edit=2 (`19,5%`) + `264` edit $\ge 3$ (`42,2%`) $\Rightarrow$ **57,8% sai $\le 2$ edit**. MED tính riêng trên các mẫu sai: `4,29` (2014), `4,45` (2016), **`3,88` (2019)**.
- **TB Pooled (trên 3.332 mẫu test):** M1=`2,10`, M2=`2,21`, M3=`2,13`, M4=`2,06`, M5=`2,66`.

---

## 2. Thông Số Kiến Trúc & Huấn Luyện Cốt Lõi

- **Pipeline:** `Ảnh xám` $\rightarrow$ `DenseNet (k=24, 3 blocks × 16 bottleneck, Conv-BN-ReLU-Dropout 0.2)` $\rightarrow$ `Conv 1×1 (d=256)` $\rightarrow$ `Grid Graph 8 hướng + self-loop` $\rightarrow$ `GAT` $\rightarrow$ `2D PE` $\rightarrow$ `Transformer Decoder (3L/8H, FFN=1024, dropout=0.3, vocab=113, ARM 5×5 cross+self coverage)` $\rightarrow$ `LaTeX`.
- **Chi tiết GAT trong code (`gat.py`, `encoder.py`):**
  - `self.a` shape `(2 * head_dim, 1)` **dùng chung giữa các head**; `self.rel_bias` shape `(num_heads, 9)` cộng vào raw score **trước** `LeakyReLU(0.2)` rồi mới mask và `softmax`.
  - Độ phức tạp bộ nhớ thực tế: $O(BN^2) + O(BKN^2)$ (do vật hóa ma trận kề & attention dày trước khi mask).
- **Dữ liệu & Train:** CROHME Train = `8.836`, Test 2014 = `986` (`val_dataset = test_folder = 2014`), Test 2016 = `1.147`, Test 2019 = `1.199` (SHA-256 `CROHME.zip`: `bc456695...`). `scale_to_limit=true` (`W: 16..1024`, `H: 16..256`), `scale_aug=false`, dynamic batch `max_size=320000`, `train_batch_size=8`/GPU ($\le 16$ trên 2×Tesla T4), `seed=7`, `100 epochs`, `Adadelta lr=1.0`, `MultiStepLR milestones=[300, 350]` (không kích hoạt trong 100 epoch), `early_stopping: false` là tham số beam search (`beam=10, max_len=150, alpha=1.0`), loss = $\mathcal L_{\text{token}} + \mathcal L_{\text{struct}}$.

---

## 3. Luật Cấm Nói Nhầm Trước Hội Đồng

| PHẢI NÓI ĐÚNG | TUYỆT ĐỐI KHÔNG NÓI NHẦM |
| :--- | :--- |
| M3 là **mô hình CNN-GAT chính** (`49,17%`), cạnh tranh với M1 (`50,10%`). | *"M3 thắng M1 toàn diện / tốt nhất tuyệt đối."* |
| MED macro của M1 là **`2,10`** (đứng sau M4 `2,06`, tốt hơn M3 `2,14`). | Con số cũ sai **`2,20`** hay con số chưa kiểm chứng **`52,27%`**. |
| M4 có MED thấp nhất (`2,06`), nhưng đổi **4 yếu tố cùng lúc** (bias, 1L, 4H, dropout 0.2). | *"Relative bias chắc chắn là nguyên nhân duy nhất giúp M4 tốt hơn."* |
| Đồ thị là **feature-grid graph** trên feature map, không cần bbox/SLG. | *"GAT phát hiện ký hiệu bằng bounding box / Symbol Layout Graph."* |
| Tập 2014 vừa dùng chọn checkpoint (`val=test`); 2016 & 2019 độc lập; chạy 1 seed. | *"Ba tập test hoàn toàn độc lập và chênh 0,09 đpt có ý nghĩa thống kê."* |
