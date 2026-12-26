Chưa đủ đâu bro. Tôi vừa đối chiếu lại với bản đề án mới nhất tôi tìm thấy trong Library: [DeAn_ThacSi_PhanHoangKhai_2531308_ChuanWord(3).docx]\(https\://chatgpt.com/library?file_id=libfile_a3087d0b9a3881918b92be92ca87807e&account_id=2ea898c8-c3e8-4846-adda-ce89df1c5b1e&utm_source=chatgpt.com), gồm 6 chương, 63 trang.

Lộ trình trước mới tập trung vào kiến trúc Deep Learning, còn bỏ sót một số kiến thức rất quan trọng:

- Xác suất có điều kiện và cách mô hình sinh chuỗi.
- Tokenization và Embedding.
- Residual Connection, LayerNorm và các hàm kích hoạt.
- Coverage Refinement (ARM).
- Huấn luyện hai chiều của TAMER.
- Structural Loss — hàm mất mát cấu trúc cây.
- Padding Mask và Dynamic Batching.
- Kiểm định thống kê Bootstrap, McNemar.
- Thiết kế thực nghiệm, tách biến và phân tích nguyên nhân thất bại.

Đặc biệt, **cơ chế Attention trong GAT của đề án không hoàn toàn giống Dot-Product Attention trong Transformer.** Chỗ này phải học riêng.

Tôi sẽ chốt lại một lộ trình tổng thể, sắp xếp theo quan hệ kiến thức tiên quyết thay vì theo thứ tự chương trong báo cáo.

# **Lộ trình học toàn bộ đề án từ mất căn bản đến bảo vệ**

Lộ trình đề xuất · 10 giai đoạn

01

**Đại số tuyến tính**

Hiểu cách biểu diễn và biến đổi dữ liệu

3/6

02

**Xác suất và Training**

Hiểu cách mô hình tự học

0/15

03

**CNN và DenseNet**

Hiểu cách trích xuất đặc trưng

0/8

04

**Attention**

Hiểu cách lựa chọn và tổng hợp thông tin

0/8

05

**Graph và GAT**

Hiểu phần kiến trúc đề xuất

0/10

06

**Positional Encoding**

Hiểu thông tin vị trí hai chiều

0/6

07

**Transformer và TAMER**

Hiểu cách sinh chuỗi LaTeX

0/13

08

**Dữ liệu và thực nghiệm**

Hiểu cách triển khai nghiên cứu

0/10

09

**Đánh giá và thống kê**

Hiểu ý nghĩa kết quả thực nghiệm

0/10

10

**Bảo vệ đề án**

Kết nối toàn bộ nghiên cứu

0/10

Tiến độ tạm tính dựa trên những bài ông đã hoàn thành.

## **Giai đoạn 1. Đại số tuyến tính**

Nền tảng để hiểu toàn bộ phép toán trong mạng Neural Network.

- Scalar và Feature Vector.
- Matrix và Tensor.
- Dot Product.
- Matrix Multiplication và Transpose.
- Linear Transformation và Linear Projection.
- Reshape, Flatten, Concatenate, Broadcasting.

**Mục tiêu:** Nhìn vào kích thước Tensor và công thức biến đổi, biết ngay đầu vào, đầu ra và phép toán đang thực hiện.

Không cần học sâu trị riêng, vector riêng, SVD hay chứng minh định lý đại số tuyến tính.

## **Giai đoạn 2. Xác suất và quá trình Training**

Bắt buộc hiểu rõ

Đây chính là phần tôi đã bỏ sót khi dạy ông lúc trước.

- Parameter, Weight và Bias.
- Neuron và Neural Network.
- Forward Propagation.
- Activation Function.
- Prediction và Ground Truth.
- Xác suất và xác suất có điều kiện.
- Logits và Softmax.
- Logarithm trong xác suất.
- Loss Function và Cross-Entropy.
- Đạo hàm riêng, Gradient và Chain Rule.
- Gradient Descent.
- Backpropagation.
- Learning Rate, Optimizer và Adadelta.
- Batch, Iteration và Epoch.
- Training, Validation, Testing, Overfitting và Underfitting.

Dữ liệu đầu vào

Ảnh viết tay và nhãn LaTeX

↓

Forward Propagation

Mô hình thực hiện dự đoán

↓

Loss Function

Đo mức sai lệch so với nhãn chuẩn

↓

Backpropagation

Tính gradient của các tham số

↓

Optimizer

Cập nhật Weight và Bias

↻ Lặp lại trên dữ liệu huấn luyện

**Mục tiêu:** Hiểu tại sao máy có thể học được kernel, Feature Vector, Query, Key và các trọng số Attention mà không cần con người trực tiếp thiết lập giá trị cho chúng.

## **Giai đoạn 3. CNN và DenseNet Encoder**

- Ảnh số, Pixel và Channel.
- Kernel và Filter.
- Convolution, Stride và Padding.
- Feature Map và Receptive Field.
- Pooling và Downsampling.
- DenseBlock, Growth Rate và Dense Connection.
- Batch Normalization, ReLU và Dropout.
- Bottleneck, Transition Layer và Conv 1×1.

**Mục tiêu:** Giải thích được tại sao một ảnh đầu vào có thể biến đổi thành Tensor kích thước \\(8\times32\times256\\).

Không cần tính bằng tay toàn bộ DenseNet. Chỉ cần hiểu từng loại phép biến đổi và vai trò của nó.

## **Giai đoạn 4. Cơ chế Attention**

Bắt buộc hiểu rõ

- Weighted Sum — tổng có trọng số.
- Query, Key và Value.
- Các ma trận tham số \\(W_Q,W_K,W_V\\).
- Attention Score.
- Scaled Dot-Product Attention.
- Attention Weight sau Softmax.
- Self-Attention và Cross-Attention.
- Multi-head Attention.

Công thức cuối cùng phải hiểu được:

\\[ \operatorname{Attention}(Q,K,V) = \operatorname{softmax} \left(\frac{QK^T}{\sqrt{d_k}}\right)V \\]

Không học thuộc công thức nguyên khối. Phải hiểu từng phép toán, tại sao phải thực hiện và kích thước dữ liệu thay đổi như thế nào.

## **Giai đoạn 5. Graph Neural Network và GAT**

Trọng tâm đề xuất của đề án

- Graph, Node và Edge.
- Adjacency Matrix — ma trận kề.
- Grid Graph.
- Đồ thị lưới 4 hướng và 8 hướng.
- Self-loop.
- Message Passing.
- Aggregation và GCN.
- GAT: Linear Projection, Additive Attention, LeakyReLU và Softmax.
- Multi-head GAT, Residual Connection và LayerNorm.
- Receptive Field trên đồ thị và Over-smoothing.

GAT cho phép một node tiếp nhận thông tin từ các node lân cận với mức trọng số khác nhau.

**Mục tiêu:** Có thể tự vẽ một đồ thị lưới, xác định các cạnh và tính toán một lượt cập nhật Feature Vector bằng GAT.

Phần này phải học rất chắc vì đây là thành phần chính mà ông bổ sung vào mô hình cơ sở.

## **Giai đoạn 6. Positional Encoding và Relative Position Bias**

Trọng tâm so sánh M1–M5

- Tại sao cần thông tin vị trí?
- Sinusoidal Positional Encoding.
- 2D Positional Encoding.
- Absolute Position và Relative Position.
- PE trước GAT và PE sau GAT.
- Learnable Relative Position Bias trên lân cận 8 hướng.

**M2**

Feature Vector

↓

2D PE

↓

GAT

↓

Decoder

**M3**

Feature Vector

↓

GAT

↓

2D PE

↓

Decoder

Sơ đồ giản lược, chưa thể hiện các bước chuẩn hóa.

**Mục tiêu:** Giải thích được giả thuyết vì sao đặt PE trước GAT có thể pha trộn tín hiệu vị trí, đồng thời phân biệt giả thuyết này với kết quả đã được thực nghiệm xác nhận.

## **Giai đoạn 7. Transformer Decoder và TAMER**

Bắt buộc hiểu rõ

Đây là phần lộ trình trước còn thiếu khá nhiều.

- Tokenization và Vocabulary.
- Token ID và Embedding.
- SOS, EOS và PAD Token.
- Encoder–Decoder Architecture.
- Masked Self-Attention.
- Cross-Attention.
- Feed-forward Network.
- Residual Connection và LayerNorm.
- Output Projection và xác suất token tiếp theo.
- Teacher Forcing và Autoregressive Decoding.
- Coverage Refinement (ARM).
- Bidirectional Training và Structural Loss của TAMER.
- Greedy Search, Beam Search và Length Normalization.

Đặc biệt, ông phải hiểu tại sao đề án có hàm mất mát kết hợp:

\\[ \mathcal{L}=\mathcal{L}\_{token}+\mathcal{L}\_{struct} \\]

Và tại sao mô hình được huấn luyện theo cả hai chiều trái sang phải và phải sang trái.

**Mục tiêu:** Tự mô tả được toàn bộ quá trình mô hình nhận một ảnh \\(x^2\\), bắt đầu từ SOS và sinh ra chuỗi LaTeX cho đến EOS; phân biệt quá trình Training với Inference.

## **Giai đoạn 8. Dữ liệu và thiết lập thực nghiệm**

- Bản chất bài toán HMER, phân biệt Online và Offline.
- Bộ dữ liệu CROHME.
- Biểu diễn dữ liệu ảnh và nhãn LaTeX.
- Resize và tiền xử lý giữ tỷ lệ ảnh.
- Dynamic Batching.
- Padding Mask.
- GPU, VRAM và Mixed Precision.
- Hyperparameter và Random Seed.
- Checkpoint và tiêu chí chọn mô hình.
- Những điểm kế thừa và những điểm thay đổi so với TAMER.

Phải nhớ và hiểu các thông số thực nghiệm của chính đề án:

| Thông số                     | Giá trị      |
| ---------------------------- | ------------ |
| Số ảnh thực dùng để training | 8.832        |
| CROHME 2014                  | 986          |
| CROHME 2016                  | 1.147        |
| CROHME 2019                  | 1.199        |
| Số token trong Vocabulary    | 113          |
| Random seed                  | 7            |
| Epoch                        | 100          |
| Optimizer                    | Adadelta     |
| Beam width                   | 10           |
| GPU                          | 2 × Tesla T4 |

Không chỉ nhớ số lượng mà phải biết tại sao lại chọn thiết lập đó, đâu là lựa chọn kế thừa, đâu là hạn chế.

## **Giai đoạn 9. Đánh giá kết quả và thống kê**

Rất quan trọng khi bảo vệ

- ExpRate — độ chính xác toàn biểu thức.
- Levenshtein Edit Distance.
- MED — Mean Edit Distance.
- ExpRate ≤ 1 và ExpRate ≤ 2.
- Macro Average và Micro Average.
- Phân tích lỗi theo độ dài biểu thức.
- Đọc biểu đồ Training Loss và Validation ExpRate.
- Bootstrap và khoảng tin cậy 95%.
- McNemar Test và p-value.
- Số lượng tham số, độ phức tạp tính toán và độ trễ suy luận.

Ví dụ, ông phải trả lời được câu hỏi: **Tại sao M4 có MED tốt nhất nhưng ExpRate lại không cao nhất?**

### **ExpRate trung bình — càng cao càng tốt**

M1

50.10%

M2

47.84%

M3

49.17%

M4

48.98%

M5

43.35%

### **MED trung bình — càng thấp càng tốt**

M1

2.10

M2

2.21

M3

2.14

M4

2.06

M5

2.65

## **Giai đoạn 10. Bảo vệ đề án và tư duy nghiên cứu**

- Bối cảnh và vấn đề nghiên cứu.
- Research Gap — khoảng trống nghiên cứu.
- Các công trình liên quan: WAP, BTTR, CoMER, TAMER.
- Đóng góp của đề án so với mô hình cơ sở.
- Bốn câu hỏi nghiên cứu RQ1–RQ4.
- Mục đích của từng cấu hình M1–M5.
- Ablation Study và kiểm soát biến thực nghiệm.
- Hạn chế của kết quả thực nghiệm.
- Ứng dụng demo, tiền xử lý OpenCV và suy luận trên CPU.
- Hướng phát triển và luyện tập phản biện hội đồng.

Ông phải đủ khả năng giải thích một cách trung thực những vấn đề như:

- Tại sao đề xuất GAT mà kết quả chưa vượt được Baseline?
- Tại sao M5 nhiều layer và attention head hơn nhưng kết quả lại kém?
- Có chứng minh được Relative Position Bias giúp cải thiện kết quả không?
- Tại sao cần thực nghiệm bổ sung M3b?
- Một random seed có đủ để đưa ra kết luận tổng quát không?
- Tại sao dùng CROHME 2014 vừa chọn checkpoint vừa đánh giá lại là hạn chế?
- Nếu kết quả không có ý nghĩa thống kê thì đóng góp của đề án nằm ở đâu?

# **Mức độ ưu tiên của từng chương**

| Chương                   | Mức độ ưu tiên | Nội dung cần nắm                  |
| ------------------------ | -------------- | --------------------------------- |
| 1. Tổng quan             | ★★★★☆          | Lý do nghiên cứu và đóng góp      |
| 2. Cơ sở lý thuyết       | ★★★★★          | Nền tảng để hiểu kiến trúc        |
| 3. Phương pháp đề xuất   | ★★★★★          | Toàn bộ CNN–GAT–Transformer       |
| 4. Thiết lập thực nghiệm | ★★★★☆          | Dữ liệu, training, tính công bằng |
| 5. Kết quả và thảo luận  | ★★★★★          | Phân tích và bảo vệ kết quả       |
| 6. Kết luận              | ★★★★☆          | Giới hạn và hướng phát triển      |

**Chương 3 quan trọng nhất về mặt kỹ thuật, nhưng Chương 5 quan trọng không kém khi bảo vệ về mặt khoa học.**

# **Phương pháp học từ giờ**

Mỗi khái niệm sẽ được giảng theo cùng một quy trình:

1. Tại sao cần khái niệm này?
2. Nó bắt nguồn từ kiến thức toán học nào?
3. Bản chất của nó là gì?
4. Ví dụ tính toán bằng tay.
5. Trực quan hóa có tương tác.
6. Liên hệ trực tiếp với đề án.
7. Kiểm tra trắc nghiệm.
8. Kiểm tra tự luận.
9. Câu hỏi phản biện hội đồng.

Chưa hiểu thì không chuyển bài. Nếu xuất hiện kiến thức tiên quyết chưa học, tôi sẽ giải thích trước thay vì mặc định ông đã biết.

**Lộ trình này gồm 96 nội dung, bao phủ các phần kiến thức chính của cả sáu chương trong bản đề án đã đối chiếu.** Tôi chưa kiểm tra mã nguồn và nhật ký thực nghiệm gốc trong lượt này nên chưa thể bảo đảm bao phủ mọi chi tiết cài đặt.

Tuy nhiên, ông không cần trở thành chuyên gia về toàn bộ Deep Learning để bảo vệ đề án. Chỉ cần thực sự hiểu kiến trúc mình sử dụng, phương pháp nghiên cứu của mình và giới hạn của những kết quả mình công bố.

Bây giờ cứ bắt đầu với **Parameter, Weight và Bias**, sau đó học toàn bộ cơ chế Training. Không nhảy cóc nữa.