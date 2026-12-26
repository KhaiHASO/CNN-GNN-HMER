# CNN–GAT–Transformer for Offline Handwritten Mathematical Expression Recognition (HMER)

Repository gọn sạch, chỉ tập trung vào **hai mô hình cốt lõi** của đề án Thạc sĩ:
- **Baseline (M1):** `DenseNet Encoder + 2D Sinusoidal PE + Transformer/TAMER Decoder` (không GAT).
- **M4 (Mô hình đề xuất):** `DenseNet Encoder + GAT 1 tầng, 4 heads (8 hướng + self-loop + Relative Position Bias 9 hướng) + 2D Sinusoidal PE + Transformer/TAMER Decoder`.

> Toàn bộ tài liệu báo cáo cũ, các biến thể trung gian (`M2`, `M3`, `M5`) và video ôn tập vẫn được lưu trữ an toàn trong lịch sử Git (trước commit tái cấu trúc này) và kho lưu trữ cá nhân.

---

## Cấu trúc thư mục

```text
CNN-GNN-HMER/
├── 0-baseline-tamer/          # Mã nguồn Baseline M1 (TAMER gốc)
├── 1-m4-cnn-gat/              # Mã nguồn M4 (mặc định trong config/crohme.yaml: 1L, 4H, rel_bias=true)
│   ├── config/
│   │   ├── crohme.yaml        # Cấu hình chuẩn M4 (seed 7)
│   │   └── bo_sung_ablation/  # Cấu hình multi-seed cho M1 & M4 (seed 42, 123)
│   └── tamer/                 # encoder.py, gat.py, pos_enc.py, decoder.py, arm.py, lit_tamer.py
├── results/
│   ├── M1_Baseline/           # best_model.ckpt (Git LFS) + 2014/2016/2019.txt + pred_*.json + errors_*.json
│   └── M4_GAT_1L4H_RelBias/   # best_model.ckpt (Git LFS) + 2014/2016/2019.txt + pred_*.json + errors_*.json
├── data/
│   ├── CROHME.zip             # Tập dữ liệu CROHME (train 8.832, test 2014/2016/2019)
│   └── DataDemo/              # 6 ảnh viết tay mẫu kiểm thử
├── notebooks/                 # Kaggle notebooks (2 × Tesla T4)
├── App/                       # Demo Web App (chạy suy luận CPU với checkpoint M4)
└── docs/
    ├── OnBai.md               # Lộ trình ôn tập 10 giai đoạn
    └── Slide_BaoVe_OneExpression/  # Slide 16 trang học thuật theo 1 mẫu MfrDB0643 + script trích số thật M4
```

---

## Kết quả thực nghiệm (Seed 7, 100 Epoch, Adadelta, Beam Search = 10)

| Mô hình | Tham số (GAT) | Epoch tốt nhất | CROHME 2014 (%) | CROHME 2016 (%) | CROHME 2019 (%) | ExpRate TB (%) | MED TB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M1 (Baseline)** | 8.37M (0) | 96 | 51.12 | 50.65 | 48.54 | **50.10** | 2.10 |
| **M4 (GAT 1L-4H + RelBias)** | 8.44M (+65.7K) | 96 | 49.90 | 49.17 | 47.87 | 48.98 | **2.06** |

### Ghi chú kỹ thuật chính của M4
- **Đồ thị lưới 8 hướng + self-loop** (`1-m4-cnn-gat/tamer/model/encoder.py`): giữ cạnh chéo trực tiếp cho số mũ (`Sup`) / chỉ số dưới (`Sub`) và giữ self-loop tránh `NaN` khi `Softmax` ở ô padding.
- **Additive Attention + Relative Position Bias 3×3** (`1-m4-cnn-gat/tamer/model/gat.py`): khác với Dot-Product Attention của Transformer; học 9 tham số bias cho từng hướng trên mỗi head (`4 × 9 = 36` tham số).
- **Thứ tự 2D PE:** cộng `ImgPosEnc` (`pos_x` 128d + `pos_y` 128d) **sau** GAT để giữ tọa độ không gian sắc nét trước khi vào Decoder.

---

## Kiểm tra nhanh trên máy

```bash
# Đánh giá / chạy với cấu hình M4 mặc định
cd 1-m4-cnn-gat
python train.py --config config/crohme.yaml

# Chạy suy luận thật M4 trên mẫu MfrDB0643 để tái tạo toàn bộ số liệu slide
python ../docs/Slide_BaoVe_OneExpression/extract_real_trace.py
```

*Lưu ý: 2 file checkpoint `results/*/best_model.ckpt` được quản lý qua **Git LFS** (cần cài `git-lfs` trước khi clone).*
