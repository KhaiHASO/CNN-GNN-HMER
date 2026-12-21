"""Single source of truth for rich, self-explanatory content across all 29 slides (28 main + 1 hidden Q&A).

Every slide pairs sharp visuals/60-FPS video with structured explanation cards so that
both a reader (PDF) and a defense committee member (live PPTX) understand the full story,
mechanisms, formulas, evidence, and limitations without guessing.
"""

from __future__ import annotations

# Card tuple format: (title, accent_key, soft_bg_key_or_None, [(bold_lead, body), ...])
# accent_key in {"navy", "blue", "teal", "amber", "green", "red"}

SLIDES_CARDS = {
    # SLIDE 2: Agenda (5 parts) — rich description for each part
    "s2_agenda": [
        (
            "01",
            "Dẫn nhập &\nMục tiêu",
            "Slide 3–6 • ~1m 45s",
            "blue",
            [
                ("Bài toán:", "Nhận dạng ảnh toán viết tay 2D → mã LaTeX."),
                ("Kế thừa:", "Bài báo gốc TAMER (2025) & 2 nút thắt GNN."),
                ("Định hướng:", "4 câu hỏi nghiên cứu & phạm vi đề án."),
            ],
        ),
        (
            "02",
            "Kiến trúc\nđề xuất",
            "Slide 7–14 • ~3m 20s",
            "navy",
            [
                ("Luồng chạy:", "5 bước từ ảnh xám → DenseNet → GAT → LaTeX."),
                ("Bản chất:", "Mã hóa–Giải mã, không cắt từng ký tự."),
                ("Trọng tâm:", "Đồ thị lưới 8 hướng, PE sau GAT, 9 hướng bias."),
            ],
        ),
        (
            "03",
            "Dữ liệu &\nThử nghiệm",
            "Slide 15–18 • ~1m 30s",
            "teal",
            [
                ("Dữ liệu:", "12.168 mẫu CROHME (3 tập) + ảnh giấy thật."),
                ("Mô hình:", "Bảng đối chứng 5 cấu hình M1–M5."),
                ("Công bằng:", "Cùng 100 ep, seed=7, Adadelta LR=1,0."),
            ],
        ),
        (
            "04",
            "Kết quả,\nLỗi & Demo",
            "Slide 19–26 • ~4m 20s",
            "amber",
            [
                ("Định lượng:", "ExpRate, MED, ≤1/≤2 lỗi & so TAMER gốc."),
                ("Phân tích:", "4 ca M3 thắng & mổ xẻ 625 lỗi (2019)."),
                ("Thực tế:", "Chạy thật app Demo M4/M3 & sửa nhanh KaTeX."),
            ],
        ),
        (
            "05",
            "Kết luận &\nMở rộng",
            "Slide 27–28 • ~1m 05s",
            "green",
            [
                ("Đóng góp:", "4 kết quả thực chất về kiến trúc & ứng dụng."),
                ("Minh bạch:", "4 hạn chế thẳng thắn & cách đọc thận trọng."),
                ("Tiếp theo:", "Đồ thị thưa, tách lẻ yếu tố, nhiều seed."),
            ],
        ),
    ],

    # SLIDE 3: Story Intro — 4 cards directly below chart_00_story_intro.png
    "s3_cards": [
        (
            "① Bài toán thực tế",
            "blue",
            "soft_blue",
            [
                ("Đầu vào:", "Ảnh chụp công thức viết tay 2D (tích phân, phân số, mũ, căn)."),
                ("Đầu ra:", "Chuỗi mã LaTeX chính xác để chèn ngay vào Word/LaTeX."),
                ("Ý nghĩa:", "Giảm gõ tay học liệu STEM, bài giảng, ngân hàng đề."),
            ],
        ),
        (
            "② Nền tảng TAMER (2025)",
            "navy",
            None,
            [
                ("Kiến trúc gốc (M1):", "DenseNet rút đặc trưng → PE 2D → Transformer giải mã."),
                ("Điểm mạnh:", "Học cả 2 chiều L2R/R2L, nhớ vùng đã đọc, cây cấu trúc."),
                ("Khoảng trống:", "Chưa có tầng đồ thị GNN trao đổi ngữ cảnh có trọng số."),
            ],
        ),
        (
            "③ Hai nút thắt đặt ra",
            "amber",
            "soft_amber",
            [
                ("GNN theo ký tự:", "Phải cắt từng chữ trước → sai 1 nét là lỗi dây chuyền."),
                ("Ghép GAT lên lưới:", "Chưa rõ tọa độ 2D nên đặt trước hay sau khi truyền tin."),
                ("Mở rộng độ sâu:", "Thêm trọng số hướng & 2 tầng GAT có luôn tốt hơn không?"),
            ],
        ),
        (
            "④ Giải pháp của đề án",
            "green",
            "soft_green",
            [
                ("Cầu nối lai:", "Đồ thị lưới 8 hướng + GAT không cần nhãn khung ký tự."),
                ("Thực nghiệm:", "Đối chứng 5 cấu hình M1–M5 trên 12.168 mẫu CROHME."),
                ("Sản phẩm:", "Ứng dụng web số hóa trang giấy chạy thật bằng M4/M3."),
            ],
        ),
    ],

    # SLIDE 4: HMER 2D -> 1D (Left video + Right 3 rich cards)
    "s4_cards": [
        (
            "1. Vì sao OCR đọc chữ thường thất bại?",
            "blue",
            "soft_blue",
            [
                ("OCR văn bản:", "Chỉ đọc tuyến tính 1 dòng từ trái sang phải."),
                ("Toán học 2D:", "Phân số xếp dọc, mũ/chỉ số lệch chéo, căn thức bọc lồng nhau."),
                ("Biến thiên nét:", "Cỡ chữ, độ nghiêng, khoảng cách và nét nối rất khác nhau."),
            ],
        ),
        (
            "2. Độ nhạy cấu trúc cực cao khi xuất LaTeX",
            "teal",
            None,
            [
                ("Cây → Chuỗi:", "Phải hiểu đúng cây quan hệ 2D rồi mới trải phẳng thành LaTeX 1D."),
                ("Sai 1 = sai hết:", "Chỉ thiếu 1 dấu '{', '}' hoặc nhầm '_' thành '^' là hỏng cả công thức."),
                ("Hệ quả:", "Không thể chỉ đếm từng chữ đúng mà phải đánh giá toàn biểu thức."),
            ],
        ),
        (
            "3. Hai thước đo bổ trợ xuyên suốt đề án",
            "amber",
            "soft_amber",
            [
                ("ExpRate (số 1):", "Tỷ lệ công thức khớp ĐÚNG 100% chuỗi LaTeX (càng cao càng tốt)."),
                ("MED (bổ trợ):", "Số bước thêm/xóa/thay token tối thiểu để sửa thành đúng (càng thấp càng tốt)."),
                ("≤1, ≤2 lỗi:", "Tỷ lệ công thức người dùng sửa xong chỉ trong vài giây."),
            ],
        ),
    ],

    # SLIDE 5: Grid Graph vs Symbol Graph (3 rich cards)
    "s5_cards": [
        (
            "Hướng cũ: Đồ thị ký tự (Symbol Graph)",
            "red",
            "soft_red",
            [
                ("Bước cắt chữ:", "Phải khoanh khung / tách rời từng ký hiệu trước khi dựng đồ thị."),
                ("Lỗi dây chuyền:", "Hai nét dính (vd: '2x', phân số) bị cắt sai → tầng GNN đoán sai theo."),
                ("Tốn chi phí nhãn:", "Phụ thuộc dữ liệu bounding-box ký tự mà nhiều bộ ảnh không có."),
            ],
        ),
        (
            "Hướng chọn: Đồ thị lưới 8 hướng (Grid Graph)",
            "green",
            "soft_green",
            [
                ("End-to-End:", "Biến thẳng lưới ô đặc trưng CNN thành các nút của đồ thị."),
                ("Không cần bbox chữ:", "Chỉ cần ảnh đầu vào và chuỗi LaTeX gốc để huấn luyện."),
                ("Bảo toàn ngữ cảnh:", "Mỗi ô nối 8 ô xung quanh + tự nối → giữ cả nét liền lẫn khoảng trống."),
            ],
        ),
        (
            "Vì sao thêm GAT ngay sau DenseNet?",
            "blue",
            "soft_blue",
            [
                ("CNN (DenseNet):", "Áp bộ lọc không gian CỐ ĐỊNH, gom nét cục bộ đều nhau."),
                ("GAT (Graph Attention):", "Tự học trọng số chú ý ĐỘNG tùy nội dung từng ô."),
                ("Ví dụ trực quan:", "Ô tử số ưu tiên chú ý gạch phân số & mẫu số thay vì nền trắng bên cạnh."),
            ],
        ),
    ],

    # SLIDE 8: 5-step pipeline (5 compact-yet-thorough cards)
    "s8_steps": [
        (
            "Bước 1 • Đầu vào",
            "blue",
            None,
            "Ảnh xám viết tay\n[1, H, W]",
            "Chuẩn CROHME: nền đen, nét trắng.\nKèm mặt nạ mask đánh dấu vùng đệm padding (0=thật, 1=đệm).",
        ),
        (
            "Bước 2 • DenseNet",
            "blue",
            None,
            "Bản đồ đặc trưng\n[H/16, W/16, 256]",
            "Trích nét mảnh (tầng nông) + ngữ cảnh (tầng sâu).\nChiếu 1×1 về 256 kênh, giảm 16× kích thước.",
        ),
        (
            "Bước 3 • Đồ thị GAT",
            "navy",
            None,
            "Lưới 8 hướng\n+ Tự nối (9 cạnh)",
            "Các ô trao đổi ngữ cảnh hình ảnh thuần túy có trọng số.\nNgắt hoàn toàn cạnh vùng đệm padding.",
        ),
        (
            "Bước 4 • Tọa độ 2D ★",
            "green",
            "soft_green",
            "Đặt SAU GAT\n(M3, M4, M5)",
            "Gắn mã hóa vị trí 2D (ImgPosEnc) khi đặc trưng đã giàu ngữ cảnh.\nTránh làm nhòe tọa độ (+1,33 đpt so M2).",
        ),
        (
            "Bước 5 • Giải mã",
            "teal",
            None,
            "Transformer TAMER\n113 token LaTeX",
            "Sinh từng token tự hồi quy kết hợp bộ nhớ vùng đã đọc (ARM), học 2 chiều L2R/R2L & beam=10.",
        ),
    ],

    # SLIDE 9: Image -> LaTeX Walkthrough (NO character detection!)
    "s9_cards": [
        (
            "① Mã hóa ảnh 2D (Encoder)",
            "blue",
            "soft_blue",
            [
                ("Không cắt chữ:", "Không chạy YOLO/box detection cho từng ký hiệu '∫', 'x', '2'."),
                ("Biểu diễn lưới:", "Toàn ảnh được nén thành lưới ô đặc trưng 256 chiều (mỗi ô là 1 vùng nét)."),
                ("Gắn ngữ cảnh:", "GAT cho các ô trao đổi thông tin rồi mới cộng tọa độ 2D chính xác."),
            ],
        ),
        (
            "② Giải mã sinh từng ký hiệu (Decoder)",
            "green",
            "soft_green",
            [
                ("Cơ chế gõ nối tiếp:", "Như người nhìn ảnh chép công thức: '∫' → 'x' → '^' → '{' → '2' → '}'."),
                ("Tự động chú ý:", "Mỗi bước decoder tập trung (cross-attention) vào đúng vùng tương ứng trên lưới."),
                ("Chống lặp/sót:", "Bộ nhớ ARM ghi nhận vùng nào đã đọc rồi để tiếp tục đúng vị trí."),
            ],
        ),
        (
            "③ Phân biệt rõ với OpenCV của Demo",
            "amber",
            "soft_amber",
            [
                ("Vòng ngoài (Demo):", "OpenCV CHỈ dùng khi chụp trang giấy nhiều dòng để cắt riêng từng công thức."),
                ("Bên trong (AI):", "Mỗi ảnh công thức đơn đi thẳng vào mạng Encoder–Decoder hoàn toàn End-to-End."),
                ("Gợi nhớ nhanh:", "Tách dòng trên trang ≠ khoanh khung từng ký tự."),
            ],
        ),
    ],

    # SLIDE 10: DenseNet details
    "s10_cards": [
        (
            "1. Kết nối dày đặc giữ trọn nét mảnh",
            "blue",
            "soft_blue",
            [
                ("Đặc thù ảnh toán:", "Dấu chấm, dấu trừ, gạch phân số hay mũ nhỏ rất dễ biến mất qua CNN sâu."),
                ("Giải pháp DenseNet:", "Mỗi lớp nhận lại toàn bộ bản đồ đặc trưng của các lớp trước (concatenation)."),
                ("Lợi ích kép:", "Giữ nét mảnh sắc ở tầng nông đồng thời hiểu ngữ cảnh rộng ở tầng sâu."),
            ],
        ),
        (
            "2. Giảm 16× kích thước & chiếu về 256 kênh",
            "navy",
            None,
            [
                ("Giảm chiều chuẩn:", "Qua conv stride-2, max-pool và 2 lớp transition → kích thước còn H/16 × W/16."),
                ("Chiếu kênh 1×1:", "Chuyển số kênh đầu ra DenseNet về d_model = 256 để khớp với GAT & Decoder."),
                ("Cân bằng chi phí:", "Đủ thô để GAT chạy vừa bộ nhớ GPU, đủ mịn để phân biệt ký hiệu nhỏ."),
            ],
        ),
        (
            "3. Mặt nạ vùng đệm (Padding Mask)",
            "teal",
            None,
            [
                ("Bài toán thực tế:", "Các công thức có tỷ lệ dài/ngắn rất khác nhau khi ghép chung 1 batch."),
                ("Quy ước mask:", "mask = 0 đánh dấu vùng ảnh thật; mask = 1 đánh dấu phần nền đen đệm thêm."),
                ("Tác dụng:", "Truyền xuyên suốt qua DenseNet → GAT → Decoder để mô hình bỏ qua hoàn toàn nền thừa."),
            ],
        ),
    ],

    # SLIDE 11: Grid Graph 8-neighbor + GAT (Left video + Right 4 cards with formulas)
    "s11_cards": [
        (
            "1. Đồ thị lưới 8 hướng + tự nối (9 quan hệ)",
            "amber",
            "soft_amber",
            [
                ("Cấu trúc nút:", "Lưới H×W duỗi thành N = H·W nút, mỗi nút mang vector đặc trưng 256 chiều."),
                ("Cạnh nối:", "Nối trái, phải, trên, dưới, 4 đường chéo và chính nó (9 vị trí tương đối)."),
            ],
        ),
        (
            "2. Ngắt cạnh vùng đệm (tránh nhiễu & NaN)",
            "red",
            "soft_red",
            [
                ("Khóa kết nối:", "Gán adj = 0 với mọi hàng/cột có mask padding = 1."),
                ("Giữ tự nối:", "Gán lại adj[i, i] = 1 cho mọi nút (kể cả đệm) để Softmax không bao giờ ra NaN."),
            ],
        ),
        (
            "3. Chú ý đồ thị đa đầu (Multi-head GAT)",
            "blue",
            "soft_blue",
            [
                ("Điểm chú ý:", "e_ij = LeakyReLU(aᵀ [Wh_i ‖ Wh_j]), chuẩn hóa Softmax trên các láng giềng."),
                ("Ý nghĩa:", "Các head tự chuyên môn hóa hướng đọc ngang, dọc hoặc đường chéo."),
            ],
        ),
        (
            "4. Kết nối tắt Residual + LayerNorm",
            "green",
            "soft_green",
            [
                ("Công thức:", "h' = LayerNorm(h_CNN + GAT(h_CNN, adj)) — giữ an toàn đặc trưng gốc."),
                ("Độ ổn định:", "Ngay cả khi GAT chưa hội tụ, tín hiệu hình ảnh từ DenseNet không bị mất."),
            ],
        ),
    ],

    # SLIDE 12: Core finding PE Before vs After GAT
    "s12_cards": [
        (
            "M2: Đặt tọa độ 2D TRƯỚC GAT (47,84%)",
            "red",
            "soft_red",
            [
                ("Thao tác:", "Cộng mã hóa vị trí 2D (ImgPosEnc) ngay sau DenseNet rồi mới đưa vào GAT."),
                ("Hệ quả:", "Mỗi bước truyền tin GAT trộn lẫn cả đặc trưng hình ảnh lẫn tọa độ của 8 ô lân cận."),
                ("Hậu quả:", "Tọa độ (x, y) bị nhòe → giảm 2,26 đpt so với M1 gốc (50,10%)."),
            ],
        ),
        (
            "M3: Đặt tọa độ 2D SAU GAT (49,17% • +1,33 đpt)",
            "green",
            "soft_green",
            [
                ("Thao tác:", "Để GAT chỉ xử lý đặc trưng hình ảnh thuần túy, SAU ĐÓ mới cộng ImgPosEnc."),
                ("Cơ chế:", "Bộ giải mã nhận được vector vừa giàu ngữ cảnh lân cận vừa giữ nguyên tọa độ gốc sắc nét."),
                ("Phục hồi:", "Tăng +1,33 đpt trung bình 3 tập (+3,31 đpt riêng trên tập độc lập 2016)."),
            ],
        ),
        (
            "Vì sao đây là bằng chứng sạch nhất đề án?",
            "blue",
            "soft_blue",
            [
                ("Đối chứng đơn biến:", "M2 và M3 cùng 2 lớp GAT, 8 heads, dropout 0,1, không bias, 100 ep, seed=7."),
                ("Khác biệt duy nhất:", "Đúng 1 vị trí đặt ImgPosEnc (trước hay sau GAT)."),
                ("Quy tắc rút ra:", "Với mô hình lai CNN–GAT–Transformer, luôn gắn PE sau bước truyền tin đồ thị."),
            ],
        ),
    ],

    # SLIDE 13: Coordinate-Aware GAT (M4 & M5)
    "s13_cards": [
        (
            "1. Trọng số định hướng 9 chiều (rel_bias)",
            "blue",
            "soft_blue",
            [
                ("Công thức:", "e_ij^(h) = LeakyReLU(aᵀ[Wh_i ‖ Wh_j] + b_h(Δy, Δx)), Δy, Δx ∈ {−1, 0, +1}."),
                ("Tham số nhẹ:", "Chỉ thêm 9 × H tham số mỗi lớp (M4: 36 số; M5: 72 số/lớp)."),
                ("Mục tiêu:", "Phân biệt rõ quan hệ TRÊN (mũ/tử số), DƯỚI (chỉ số/mẫu số) và TRÁI–PHẢI."),
            ],
        ),
        (
            "2. M4 nhẹ 1 lớp / 4 heads (MED tốt nhất)",
            "green",
            "soft_green",
            [
                ("Hiệu quả:", "ExpRate TB 48,98% nhưng đạt MED thấp nhất cả 3 năm (2,06 < M1 2,10)."),
                ("Nhóm lỗi nặng:", "Với các công thức sai ≥3 ký tự, M4 ít bị vỡ cấu trúc dài hơn M1 ở cả 3 tập."),
                ("Ứng dụng:", "Nhẹ, nhanh (~1–2,3s trên CPU) nên được chọn làm mặc định trong Demo."),
            ],
        ),
        (
            "3. M5 2 lớp / 8 heads (Suy giảm còn 43,35%)",
            "amber",
            "soft_amber",
            [
                ("Kết quả:", "Tụt mạnh ở cả 3 tập, đặc biệt CROHME 2019 chỉ còn 37,70% (MED 2,93)."),
                ("Đọc thận trọng:", "M5 đổi đồng thời rel_bias + tăng dropout 0,1 → 0,2 trên 2 tầng sâu."),
                ("Giả thuyết:", "Tương tác khó hội tụ trong 100 ep cố định LR=1,0 (cần tách thử nghiệm lẻ)."),
            ],
        ),
    ],

    # SLIDE 14: Shared Decoder (TAMER + ARM)
    "s14_cards": [
        (
            "1. Bộ nhớ vùng đã đọc (ARM Coverage)",
            "blue",
            "soft_blue",
            [
                ("Vấn đề thường gặp:", "Decoder dễ lặp lại một cụm hoặc bỏ quên một ký hiệu khi công thức dài."),
                ("Cơ chế ARM:", "Tích lũy bản đồ chú ý của các bước trước qua tích chập để nhắc vùng đã đọc."),
                ("Lợi ích:", "Giảm rõ rệt lỗi lặp chữ (over-translation) và sót chữ (under-translation)."),
            ],
        ),
        (
            "2. Học 2 chiều & Nhánh cấu trúc cây (TAMER)",
            "teal",
            None,
            [
                ("Song hướng L2R / R2L:", "Huấn luyện đọc cả Trái→Phải lẫn Phải→Trái, đồng bộ bằng beam search."),
                ("Mất mát cấu trúc:", "Cộng struct_loss học quan hệ cha–con của cây cú pháp LaTeX (tử/mẫu, mũ/cơ số)."),
                ("Từ điển cố định:", "113 ký hiệu toán học chuẩn CROHME (cộng SOS/EOS/PAD)."),
            ],
        ),
        (
            "3. Giữ nguyên hoàn toàn cho cả M1–M5",
            "navy",
            None,
            [
                ("Thiết kế công bằng:", "Cả 5 mô hình dùng chung y hệt Decoder, beam_size=10, max_len=150, alpha=1,0."),
                ("Ý nghĩa khoa học:", "Loại bỏ hoàn toàn nhiễu từ bộ giải mã — mọi chênh lệch chỉ đến từ khối Encoder."),
            ],
        ),
    ],

    # SLIDE 16: CROHME dataset splits
    "s16_cards": [
        (
            "1. Quy mô chuẩn quốc tế: 12.168 mẫu",
            "navy",
            None,
            [
                ("Tập huấn luyện:", "8.836 biểu thức viết tay thật (từ bộ chuẩn CROHME)."),
                ("Tập kiểm thử:", "Tổng cộng 3.332 mẫu qua 3 kỳ thi: 2014 (986), 2016 (1.147), 2019 (1.199)."),
                ("Từ điển:", "113 token gồm chữ, số, toán tử, tích phân, tổng sigma, căn, ngoặc."),
            ],
        ),
        (
            "2. Định dạng ảnh chuẩn hóa đồng nhất",
            "blue",
            "soft_blue",
            [
                ("Ảnh đầu vào:", "Ảnh xám 1 kênh nền đen (0) – nét trắng (255), giữ độ mượt nét anti-aliasing."),
                ("Giới hạn kích thước:", "Chiều cao chuẩn ~128px, co giãn tỷ lệ trong khung [16..1024] × [16..256]."),
                ("Lợi ích:", "Bảo toàn trọn vẹn hình dáng chữ và tỷ lệ phân số/chỉ số."),
            ],
        ),
        (
            "3. Minh bạch vai trò từng tập (chống thổi phồng)",
            "amber",
            "soft_amber",
            [
                ("CROHME 2014 (986):", "Dùng theo dõi & chọn checkpoint tốt nhất (có selection bias nhẹ)."),
                ("CROHME 2016 (1.147):", "Tập kiểm thử ĐỘC LẬP hoàn toàn — chưa từng chạm lúc chọn mô hình."),
                ("CROHME 2019 (1.199):", "Tập kiểm thử ĐỘC LẬP & khó nhất — kiểm chứng tổng quát hóa."),
            ],
        ),
    ],

    # SLIDE 17: 3 CROHME sets vs real self-captured DataDemo
    "s17_cards": [
        (
            "1. Khác biệt & độ khó tăng dần 2014 → 2019",
            "blue",
            "soft_blue",
            [
                ("CROHME 2014 (986):", "Tập cổ điển, nét gọn và ít biểu thức quá phức tạp nhất."),
                ("CROHME 2016 (1.147):", "Đa dạng người viết mới, thêm nhiều cấu trúc lồng ghép khó hơn."),
                ("CROHME 2019 (1.199):", "Khó nhất — toàn bộ 5 mô hình đều đạt điểm thấp nhất tại đây."),
            ],
        ),
        (
            "2. Vì sao không tự thu thập thay cho CROHME?",
            "navy",
            None,
            [
                ("So sánh công bằng:", "Cộng đồng quốc tế đều đo trên CROHME để đối chiếu khách quan."),
                ("Quy mô đủ lớn:", "Tự viết và gán nhãn gần 9.000 mẫu đa dạng kiểu chữ không khả thi trong đề án."),
                ("Chống 'ăn may':", "Kiểm tra cả 3 năm chứng minh kết quả không chỉ hên trên 1 nhóm người viết."),
            ],
        ),
        (
            "3. Dữ liệu thực tế tự chụp (DataDemo/)",
            "green",
            "soft_green",
            [
                ("Môi trường thật:", "7 ảnh chụp giấy vở bằng điện thoại (nhiều dòng, bóng đổ, chữ xuyên thấu)."),
                ("Vai trò:", "Kiểm chứng khả năng vận hành ngoài đời ở Demo (khử bóng, chuẩn hóa, sửa nhanh)."),
                ("Giới hạn rõ ràng:", "Đã ghi nhận ca khó anh06.jpg (tích phân 2 cận phân số bị nén ở h=128)."),
            ],
        ),
    ],

    # SLIDE 18: 2 explanation cards under the M1-M5 table
    "s18_notes_cards": [
        (
            "Vì sao cố định 100 epochs, seed=7, LR=1,0 (không giảm LR)?",
            "blue",
            "soft_blue",
            [
                ("Giới hạn tài nguyên:", "Huấn luyện trên Kaggle 2×T4 GPU (mỗi lượt mất nhiều giờ) nên chưa chạy 300–400 ep như bài báo gốc."),
                ("Công bằng tuyệt đối:", "Cố định cùng điểm dừng 100 ep & cùng tham số tối ưu cho cả M1–M5 để so sánh trực tiếp công bằng, không chép số bài báo khác."),
            ],
        ),
        (
            "Tính minh bạch & khả năng tái lập toàn vẹn",
            "green",
            "soft_green",
            [
                ("Lưu trữ đầy đủ:", "Repo GitHub giữ trọn mã nguồn, 3 trọng số thật (M3, M4, M5), log huấn luyện và tệp dự đoán pred_*.json của cả 5 mô hình."),
                ("Kiểm định rõ ràng:", "Mọi con số trên slide khớp 100% với RESULTS_FREEZE.md và có thể chạy lại kiểm chứng ngay trên máy."),
            ],
        ),
    ],

    # SLIDE 20: ExpRate results across 3 CROHME sets
    "s20_cards": [
        (
            "M1 (Gốc — không GAT): 50,10% TB",
            "navy",
            None,
            [
                ("Đứng đầu TB 3 năm:", "2014: 51,12% • 2016: 50,65% • 2019: 48,54%."),
                ("Lý do:", "Kiến trúc gọn nhẹ nên hội tụ rất nhanh trong ngân sách 100 epoch."),
                ("Nhận xét:", "Giữ đúng chuẩn khoa học — không phóng đại GAT vượt trội."),
            ],
        ),
        (
            "M3 (GAT chính — PE sau): 49,17% TB",
            "blue",
            "soft_blue",
            [
                ("Tốt nhất nhóm GAT:", "2014: 48,88% • 2016: 50,74% • 2019: 47,87%."),
                ("Điểm sáng 2016:", "Nhỉnh nhẹ +0,09 đpt so với M1 trên tập độc lập (hơn đúng 1 mẫu)."),
                ("Thận trọng:", "Chỉ 1 seed nên em không tuyên bố vượt trội có ý nghĩa thống kê."),
            ],
        ),
        (
            "M4 (48,98%) & M5 (43,35% — tụt mạnh)",
            "red",
            "soft_red",
            [
                ("M4 (1L/4H + bias):", "Sát nút M3 (48,98%), đặc biệt ổn định ở tập 2014 (49,90%)."),
                ("M5 (2L/8H + bias):", "Suy giảm nặng cả 3 năm, riêng tập khó 2019 tụt còn 37,70%."),
                ("Bài học:", "Thêm độ sâu + bias + dropout cao cùng lúc gây khó hội tụ ở 100 ep."),
            ],
        ),
    ],

    # SLIDE 21: MED & <=1, <=2 thresholds
    "s21_cards": [
        (
            "MED đo công sức người dùng thực tế",
            "blue",
            "soft_blue",
            [
                ("Định nghĩa:", "Khoảng cách chỉnh sửa Levenshtein trung bình trên mức token LaTeX."),
                ("So với ExpRate:", "ExpRate phạt như nhau cho sai 1 dấu ngoặc lẫn vỡ nát cả công thức."),
                ("Giá trị thực:", "Cho biết trung bình người dùng phải gõ sửa mấy bước để dùng được."),
            ],
        ),
        (
            "M4 đạt MED thấp nhất cả 3 năm (2,06)",
            "green",
            "soft_green",
            [
                ("So sánh Macro MED:", "M4: 2,06  <  M1: 2,10  <  M3: 2,14  <  M2: 2,21  <  M5: 2,65."),
                ("Từng năm:", "M4 tốt nhất ở 2014 (1,98) và 2016 (2,13), giảm lỗi kéo dài."),
                ("Tỷ lệ ≤2 lỗi:", "Đạt 76,61% (cứ 4 công thức có ~3 công thức đúng hoặc sửa ≤2 ký tự)."),
            ],
        ),
        (
            "M3 xuất sắc nhất trên tập khó 2019",
            "amber",
            "soft_amber",
            [
                ("MED năm 2019:", "M3 đạt 2,02 — thấp nhất trong tất cả 5 mô hình (M1: 2,14)."),
                ("Tỷ lệ gần đúng:", "≤2 lỗi đạt 77,98% — cao nhất trên tập kiểm thử độc lập khó nhất."),
                ("Ý nghĩa:", "Lợi thế ngữ cảnh đồ thị lộ rõ hơn khi cấu trúc 2D phức tạp."),
            ],
        ),
    ],

    # SLIDE 22: ExpRate vs MED meaning & honest comparison with original TAMER
    "s22_cards": [
        (
            "1. Trả lời thẳng: Có hơn bài báo gốc?",
            "amber",
            "soft_amber",
            [
                ("Chưa vượt ExpRate gốc:", "Bài báo gốc TAMER train 300–400 ep có giảm LR nên khác ngân sách."),
                ("Trong cùng 100 ep:", "M1 gốc vẫn nhỉnh hơn về ExpRate TB (50,10% vs M3 49,17%)."),
                ("Tinh thần khoa học:", "Công bố trung thực đúng điều kiện thử nghiệm, không so khập khiễng."),
            ],
        ),
        (
            "2. Bằng chứng MED ở nhóm lỗi nặng (edit ≥ 3)",
            "green",
            "soft_green",
            [
                ("Khác biệt thực chất:", "Nhầm 1 ký tự sửa 2 giây; vỡ cả phân số phải gõ lại từ đầu."),
                ("Số liệu (M4 vs M1):", "2014: 7,06 vs 7,37 • 2016: 7,32 vs 7,65 • 2019: 7,33 vs 7,73."),
                ("Kết luận:", "M4 giảm vỡ cấu trúc nặng (−0,31 đến −0,40 bước) đều trên cả 3 tập."),
            ],
        ),
        (
            "3. Ba đóng góp thực chất của đề án",
            "blue",
            "soft_blue",
            [
                ("Kiến trúc:", "Quy tắc đặt tọa độ 2D SAU GAT (+1,33 đpt) & cảnh báo tổ hợp M5."),
                ("Đánh giá:", "Góc nhìn kép ExpRate + MED + phân tích nhóm lỗi nặng & lỗi nhẹ."),
                ("Ứng dụng:", "Sản phẩm web số hóa trang giấy chạy thật, sửa nhanh 2 giây."),
            ],
        ),
    ],

    # SLIDE 23: Ablation waterfall M1 -> M5
    "s23_cards": [
        (
            "Bước M1 → M2 (−2,26 đpt) & M2 → M3 (+1,33 đpt)",
            "green",
            "soft_green",
            [
                ("M1 → M2:", "Thêm GAT 2L/8H nhưng để PE trước GAT → tụt xuống 47,84% do nhòe tọa độ."),
                ("M2 → M3 (Đơn biến):", "Chỉ chuyển PE ra SAU GAT → bật lại +1,33 đpt lên 49,17%."),
                ("Độ tin cậy:", "Đây là kết luận thiết kế sạch nhất và trực tiếp nhất của đề án."),
            ],
        ),
        (
            "Bước M3 → M4 (−0,19 đpt) & M4 → M5 (−5,63 đpt)",
            "amber",
            "soft_amber",
            [
                ("Thay đổi tổ hợp:", "Cả hai bước đều đổi đồng thời nhiều yếu tố (lớp, heads, bias, dropout)."),
                ("Đọc đúng mức độ:", "M4 là cấu hình cân bằng gọn nhẹ (MED 2,06); M5 là cảnh báo giới hạn."),
                ("Lưu ý:", "Chưa đủ để quy toàn bộ mức giảm M5 cho riêng 1 tham số duy nhất."),
            ],
        ),
        (
            "Kiểm định thống kê cần làm tiếp",
            "blue",
            "soft_blue",
            [
                ("Hiện tại:", "Chạy 1 lượt (seed=7) trong giới hạn thời gian & GPU đề án."),
                ("Bước kế tiếp:", "Lặp 3–5 seed khác nhau để tính độ lệch chuẩn & kiểm định p-value."),
                ("Tách nhân tố:", "Giữ nguyên dropout 0,1 khi thử riêng rel_bias trên 2 tầng."),
            ],
        ),
    ],

    # SLIDE 24: 4 real CROHME 2019 wins (M3 vs M1/M2)
    "s24_cards": [
        (
            "1. Điểm chung của 4 ca thực tế",
            "blue",
            "soft_blue",
            [
                ("Cấu trúc sâu 2D:", "Chứa phân số kép, căn bậc hai trong phân số, tổng sigma kèm cận trên/dưới."),
                ("Thách thức:", "Cần định vị chính xác cả quan hệ dọc lẫn phạm vi ngoặc dài."),
            ],
        ),
        (
            "2. Vì sao M3 đúng 100%, M1 & M2 sai?",
            "green",
            "soft_green",
            [
                ("M3 (PE sau GAT):", "Hiểu rõ liên kết cục bộ qua đồ thị rồi giữ tọa độ sắc nét → khớp 100%."),
                ("M1 / M2:", "Bị mất ngữ cảnh hoặc nhòe tọa độ → sai lệch 3–5 bước token."),
            ],
        ),
        (
            "3. Đối chiếu công bằng trên tập 2019 (1.199 mẫu)",
            "navy",
            None,
            [
                ("Cả M1 & M3 đúng:", "434 mẫu (nền tảng vững chung)."),
                ("Khác biệt bù trừ:", "Chỉ M3 đúng: 140 mẫu • Chỉ M1 đúng: 148 mẫu (tổng 574 vs 582)."),
            ],
        ),
    ],

    # SLIDE 25: 625 errors of M3 (2019)
    "s25_cards": [
        (
            "1. Đa số là lỗi rất nhẹ (57,8%)",
            "green",
            "soft_green",
            [
                ("Sai đúng 1 token:", "239 / 625 mẫu (38,2%) — sửa trong 1–2 giây."),
                ("Sai đúng 2 token:", "122 / 625 mẫu (19,5%) — vẫn giữ trọn khung công thức."),
                ("TB nhóm sai:", "Chỉ 3,88 bước sửa (chứng tỏ mô hình hiếm khi 'đoán bậy')."),
            ],
        ),
        (
            "2. Ba nguyên nhân nhầm lẫn phổ biến",
            "amber",
            "soft_amber",
            [
                ("Mặt chữ giống nhau:", "Nhầm ΔA ↔ AA, H ↔ M, x ↔ a khi nét viết nhanh."),
                ("Hoa / thường:", "Nhầm F ↔ f, C ↔ c, P ↔ p do hình dạng gần giống nhau."),
                ("Đóng ngoặc dài:", "Lệch phạm vi dấu ngoặc hoặc thiếu chỉ số ở biểu thức nhiều tầng."),
            ],
        ),
        (
            "3. Cầu nối trực tiếp sang ứng dụng thực tế",
            "blue",
            "soft_blue",
            [
                ("Tư duy sản phẩm:", "Thay vì chờ AI đúng 100%, thiết kế luồng hậu kiểm cực nhanh."),
                ("Trải nghiệm thật:", "Hiện ảnh gốc + ảnh chuẩn CROHME + render KaTeX tức thì khi sửa."),
                ("Hiệu quả:", "Giúp giáo viên/học viên số hóa công thức nhanh gấp nhiều lần gõ tay."),
            ],
        ),
    ],

    # SLIDE 26: Live Demo App (UPDATED with REAL test results from commit b473933!)
    "s26_cards": [
        (
            "1. Kiến trúc 3 tầng chạy 100% Offline",
            "blue",
            "soft_blue",
            [
                ("OpenCV vòng ngoài:", "Khử bóng nền (không CLAHE) & tách vùng trang — KHÔNG cắt ký tự."),
                ("Model Server (:7860):", "Chạy checkpoint thật M4/M3/M5, giữ ảnh anti-aliased nền đen nét trắng."),
                ("Web UI (:5173):", "React + Konva + KaTeX: chọn mẫu 1-click, sửa bbox, so sánh M4 vs M3."),
            ],
        ),
        (
            "2. Kết quả kiểm thử THẬT trên CPU (~1–2,3s)",
            "green",
            "soft_green",
            [
                ("anh03.jpg (∫x²dx):", "M4 & M3 đúng 100% (M4: 95,4% / ~1,0s; M3: 85,8% / ~1,0s)."),
                ("anh04.jpg & CROHME:", "M4 đúng 100% (99,9%–100,0%); M3 đúng 100% (92,3%–95,0%)."),
                ("anh05.jpg (xuyên thấu):", "Lọc sạch chữ mặt sau; dòng 2 M3 đúng 100% (85,5%) vs M4 lệch."),
            ],
        ),
        (
            "3. Hậu kiểm tức thì & Ca khó trung thực",
            "amber",
            "soft_amber",
            [
                ("anh02.jpg (bóng đậm):", "M4 chỉ thiếu 1 dấu '(' (MED=1, tự báo syntax_error) → sửa 2 giây."),
                ("anh01 & anh06 (ca khó):", "Tích phân 2 cận phân số bị nén nhỏ ở h=128 → giới hạn độ phân giải."),
                ("Khởi động 1 lệnh:", "./App/start_demo.sh — sẵn sàng tải ảnh mới của Hội đồng."),
            ],
        ),
    ],

    # SLIDE 27: Summary (4 contribs, 4 limitations, 4 roadmap)
    "s27_con": [
        ("Hệ thống lai:", "Quy trình DenseNet + Đồ thị lưới GAT + TAMER kèm web demo chạy thật M4/M3/M5."),
        ("Nguyên tắc thiết kế:", "Đặt tọa độ 2D SAU GAT (+1,33 đpt trên M2→M3 đối chứng đơn biến)."),
        ("Đánh giá toàn diện:", "Kết hợp ExpRate, MED, ≤1/≤2 lỗi và phân tích nhóm lỗi nặng (edit ≥ 3)."),
        ("Minh bạch khoa học:", "Công bố cả kết quả chưa vượt M1 và cấu hình suy giảm M5."),
    ],
    "s27_lim": [
        ("Ngân sách chạy:", "Mới chạy 1 lượt (seed=7) trong 100 epochs, chưa giảm LR nên chưa đạt ngưỡng TAMER gốc."),
        ("Thay đổi tổ hợp:", "M4 và M5 đổi đồng thời độ sâu/heads, rel_bias và dropout (0,1→0,2)."),
        ("Tập 2014:", "Dùng chung chọn checkpoint và kiểm thử (2016 & 2019 độc lập hoàn toàn)."),
        ("Chi phí & độ phân giải:", "Đồ thị dày tốn bộ nhớ GPU; cận phân số quá nhỏ bị nén ở h=128."),
    ],
    "s27_road": [
        ("1. Đáng tin cậy hơn:", "Tách riêng tập val/test 2014, chạy lặp 3–5 seed để kiểm định thống kê."),
        ("2. Tách lẻ yếu tố:", "Thử nghiệm độc lập từng thay đổi (rel_bias, dropout, số lớp/heads)."),
        ("3. Đồ thị thưa:", "Chuyển sang sparse graph để giảm bộ nhớ & nối cặp ngoặc/cận ở xa."),
        ("4. Huấn luyện đầy đủ:", "Chạy 300–400 epochs có giảm LR & tăng cường ảnh chụp thực tế."),
    ],

    # SLIDE 29: Hidden Q&A Appendix (4 cards)
    "s29_qas": [
        (
            "Q1. Đối chiếu cặp M1 vs M3 (2019)?",
            "Trên 1.199 mẫu:\n• Cùng đúng: 434 mẫu\n• Chỉ M3 đúng: 140 mẫu\n• Chỉ M1 đúng: 148 mẫu\n(Tổng: 574 vs 582; 1 seed)",
        ),
        (
            "Q2. Sao M4 MED < M1 dù ≤2 thấp hơn?",
            "Vì nhóm lỗi nặng (edit ≥ 3) của M4 ít sai kéo dài hơn M1 ở cả 3 năm:\n• 2014: 7,06 vs 7,37\n• 2016: 7,32 vs 7,65\n• 2019: 7,33 vs 7,73",
        ),
        (
            "Q3. Sao M3 ổn định còn M5 tụt sâu?",
            "M5 thay đổi tổ hợp: thêm 9 hướng rel_bias + tăng dropout 0,1→0,2 trên 2 tầng sâu nên khó hội tụ trong 100 ep cố định LR=1,0. Cần tách lẻ từng yếu tố.",
        ),
        (
            "Q4. Vì sao tập 2014 có selection bias?",
            "Vì 2014 được dùng chọn checkpoint tốt nhất. Bù lại, 2 tập 2016 (1.147 mẫu) và 2019 (1.199 mẫu) hoàn toàn ĐỘC LẬP để kiểm chứng khách quan.",
        ),
    ],
}
