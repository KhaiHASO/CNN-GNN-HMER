# Sổ Tay Truy Vết Nhanh: Công Thức / Luận Điểm $\leftrightarrow$ Mã Nguồn

> **Mục đích:** Khi Hội đồng yêu cầu *"Em mở code ra cho Hội đồng xem chỗ đó cài đặt thế nào"*, mở đúng file và đúng số dòng trong bảng dưới đây.

---

## 1. Bảng ánh xạ nhanh (`DeAn.pdf` $\leftrightarrow$ `CNN-GNN-HMER`)

| Nội dung / Công thức trong `DeAn.pdf` | File mã nguồn (từ gốc repo) | Vị trí dòng | Chi tiết cần chỉ cho Hội đồng |
| :--- | :--- | :---: | :--- |
| **Bottleneck DenseNet: `Conv -> BN -> ReLU -> Dropout(0.2)`** | `chuyende_tamer_temp/1-cnn-gnn/tamer/model/encoder.py` | **16–38** | Lớp `_Bottleneck`: `dropout(relu(bn1(conv1(x))))` rồi `conv2`, nối kênh `torch.cat((x, out), 1)`. |
| **Transition & Downsampling** | `chuyende_tamer_temp/1-cnn-gnn/tamer/model/encoder.py` | **61–75, 130–145** | `avg_pool2d(..., ceil_mode=True)` và `out_mask = out_mask[:, 0::2, 0::2]` giảm mẫu mặt nạ đồng bộ. |
| **Chiếu đặc trưng $d=256$ & Tạo Grid Graph 8 hướng** | `chuyende_tamer_temp/1-cnn-gnn/tamer/model/encoder.py` | **164–165, 183–249** | `feature_proj` chiếu về `d_model=256`. `_build_grid_adjacency` nối phải, xuống, chéo xuống-phải, chéo xuống-trái (đối xứng thành 8 hướng), thêm self-loop, xóa cạnh nối tới ô padding (`mask==1`). |
| **Thứ tự `GAT + Residual -> LayerNorm -> 2D PE`** | `chuyende_tamer_temp/1-cnn-gnn/tamer/model/encoder.py` | **275–293** | Phần lõi tạo nên khác biệt **M3** so với **M2**: GAT chạy trên `feature_flat` thuần túy trước, sau đó mới gọi `self.pos_enc_2d(feature, mask)`. |
| **Vector attention $\vec{a}$ dùng chung các head** | `chuyende_tamer_temp/1-cnn-gnn/tamer/model/gat.py` | **27–28, 114–127** | `self.a` shape `(2 * head_dim, 1)`, tách `a1`, `a2` để tính $e_{ij}$ không tạo tensor ghép `2*head_dim`. |
| **Relative Position Bias 9 hướng cộng trước LeakyReLU** | `chuyende_tamer_temp/1-cnn-gnn/tamer/model/gat.py` | **31, 82–105** | `self.rel_bias` shape `(num_heads, 9)`, tính `rel_indices = (dy + 1) * 3 + (dx + 1)`, cộng `bias` trước `self.leaky_relu(e)`, rồi `masked_fill(..., -inf)` và `softmax`. |
| **ELU + Dropout giữa nhiều lớp GAT** | `chuyende_tamer_temp/1-cnn-gnn/tamer/model/gat.py` | **192–197** | Nếu `num_layers > 1` (như M3, M5), đầu ra các lớp trước lớp cuối qua `F.elu(h)` và `self.dropout(h)`. |
| **2D Positional Encoding chuẩn hóa** | `chuyende_tamer_temp/1-cnn-gnn/tamer/model/pos_enc.py` | **45–105** | Lớp `ImgPosEnc`: dùng `cumsum` trên `~mask`, chuẩn hóa về $[0, 2\pi]$, ghép sin/cos theo trục $x$ và $y$. |
| **Attention Refinement Module (ARM $5\times 5$)** | `chuyende_tamer_temp/1-cnn-gnn/tamer/model/transformer/arm.py` | **41–100** | Tích lũy lịch sử attention `cumsum - attns`, ghép `cross_coverage` & `self_coverage`, chạy `Conv2d(5x5) -> ReLU -> Conv2d(1x1) -> MaskBatchNorm2d`. |
| **Huấn luyện hai chiều & Structural Loss** | `chuyende_tamer_temp/1-cnn-gnn/tamer/model/tamer.py` & `decoder.py` & `lit_tamer.py` | **77–81 / 31–70 / 95–111** | Nhân đôi batch feature map cho L2R và R2L; `StructSim` (1 lớp Transformer Encoder) tính `struct_loss`; tổng loss `loss + struct_loss`. |
| **2014 vừa làm `val_dataset` vừa làm `test_dataset`** | `chuyende_tamer_temp/1-cnn-gnn/tamer/datamodule/datamodule.py` | **157, 190–214** | `HMEDatamodule.setup`: truyền cùng `self.test_folder` (`"2014"`) vào cả `val_dataset` (`fit`) và `test_dataset` (`test`). |
| **Dynamic Batching `max_size=320000`** | `chuyende_tamer_temp/1-cnn-gnn/tamer/datamodule/datamodule.py` | **21–75** | Hàm `data_iterator`: sắp xếp theo diện tích ảnh, đóng batch khi `biggest_image_size * (i + 1) > max_size` hoặc `i == batch_size`. |
| **ScaleToLimitRange (16–1024 × 16–256)** | `chuyende_tamer_temp/1-cnn-gnn/tamer/datamodule/transforms.py` | **9–43** | Phóng to/thu nhỏ đồng tỷ lệ bằng `cv2.INTER_LINEAR` khi vượt ngoài khung giới hạn. |
| **Adadelta, MultiStepLR `[300, 350]`, `early_stopping: false`** | `chuyende_tamer_temp/1-cnn-gnn/config/crohme.yaml` & `lit_tamer.py` | **18–55 / 236–265** | `max_epochs: 100` nên `[300, 350]` không kích hoạt; `early_stopping: false` truyền vào `beam_search`. |
| **Tính `ExpRate`, `ExpRate<=1`, `ExpRate<=2` và lưu JSON lỗi** | `chuyende_tamer_temp/1-cnn-gnn/tamer/lit_tamer.py` & `eval/test.py` | **191–218 / 58–76** | `editdistance.eval(pred, gt)` ở mức token; lưu `errors_YYYY.json` và `pred_YYYY.json`. |
| **Inference Server cho Demo (`M4` / đổi sang `M3`)** | `App/backend/tools/real_m4_server.py` | **17, 50–65, 118–131** | Nạp `LitTAMER.load_from_checkpoint(..., weights_only=False)`, hỗ trợ `M4_CKPT_PATH`, nghịch đảo nền trắng thành nền đen chuẩn CROHME. |

---

## 2. Trích đoạn cốt lõi dễ được hỏi trực tiếp

### A. Thứ tự `GAT -> PE` trong `encoder.py` (dòng 275–291)
```python
# Apply GAT if enabled (on pure visual features, before adding positional encoding)
if self.use_gat:
    b, h, w, d = feature.shape
    feature_flat = feature.view(b, h * w, d)
    adj = self._build_grid_adjacency(mask)
    feature_flat = feature_flat + self.gat(feature_flat, adj, h, w)
    feature = feature_flat.view(b, h, w, d)
    feature = self.norm(feature)

# positional encoding (added after GAT to keep coordinates sharp and unblurred)
feature = self.pos_enc_2d(feature, mask)
feature = self.norm(feature)
```

### B. Relative Position Bias trong `gat.py` (dòng 82–104)
```python
dy = torch.clamp(y.unsqueeze(0) - y.unsqueeze(1), -1, 1)
dx = torch.clamp(x.unsqueeze(0) - x.unsqueeze(1), -1, 1)
rel_indices = (dy + 1) * 3 + (dx + 1)          # 0..8 ứng với 9 hướng
bias = self.rel_bias[:, rel_indices]            # [num_heads, n, n]
e = e + bias.unsqueeze(0)
e = self.leaky_relu(e)                          # LeakyReLU sau khi cộng bias
e = e.masked_fill(adj_mask.unsqueeze(1) == 0, float('-inf'))
attention = F.softmax(e, dim=-1)
```
*(Ghi chú kiểm toán: Nhánh M3 trên commit huấn luyện `fd40fe7` dùng GAT chuẩn chưa có `rel_bias`, còn nhánh `main` hiện tại chứa lớp `GATLayer` phiên bản M4/M5 có `rel_bias` khởi tạo bằng 0).*
