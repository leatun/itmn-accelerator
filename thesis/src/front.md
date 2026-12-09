#! LỜI CẢM ƠN
<!-- BẢN NHÁP: nhóm tự sửa lời văn cho phù hợp. -->
Lời đầu tiên, nhóm xin gửi lời cảm ơn sâu sắc tới cô hướng dẫn, TS. Trần Thị Điểm. Cô đã tận tình định hướng đề tài, cung cấp board Kria KV260 cùng các tài liệu cần thiết, và dành nhiều thời gian góp ý cho nhóm trong suốt quá trình thực hiện khóa luận.

Nhóm xin cảm ơn quý thầy cô Khoa Kỹ thuật Máy tính nói riêng và Trường Đại học Công nghệ Thông tin – ĐHQG TP. Hồ Chí Minh nói chung. Những kiến thức thầy cô truyền đạt trong những năm học tập là nền tảng để nhóm thực hiện đề tài này. Nhóm cũng cảm ơn các bạn đã đồng hành và giúp đỡ trong quá trình làm khóa luận.

Cuối cùng, nhóm xin bày tỏ lòng biết ơn tới gia đình, chỗ dựa tinh thần vững chắc luôn động viên và tạo điều kiện tốt nhất để nhóm hoàn thành việc học tập.

Dù đã cố gắng, khóa luận khó tránh khỏi thiếu sót do kiến thức và thời gian còn hạn chế. Nhóm rất mong nhận được ý kiến đóng góp của quý thầy cô để hoàn thiện đề tài.

TP. Hồ Chí Minh, ngày … tháng … năm 2027

Sinh viên thực hiện: Lê Anh Tuấn – Nguyễn Hoàng Hải Văn

#! DANH MỤC TỪ VIẾT TẮT
| Viết tắt | Tên đầy đủ | Ý nghĩa |
|---|---|---|
| ADP | Area–Delay Product | Tích diện tích – độ trễ |
| AUC | Area Under the ROC Curve | Diện tích dưới đường cong ROC |
| AXI | Advanced eXtensible Interface | Giao thức bus mở rộng nâng cao của họ AMBA |
| BN | Batch Normalization | Chuẩn hóa theo lô |
| BRAM | Block RAM | Bộ nhớ khối trên FPGA |
| DMA | Direct Memory Access | Truy cập bộ nhớ trực tiếp |
| DSP | Digital Signal Processing (slice) | Khối xử lý số học chuyên dụng trên FPGA |
| ECG | Electrocardiogram | Điện tâm đồ |
| FC | Fully Connected | Lớp kết nối đầy đủ |
| FF | Flip-Flop | Phần tử nhớ một bit |
| FPGA | Field-Programmable Gate Array | Mảng cổng lập trình được |
| FSM | Finite State Machine | Máy trạng thái hữu hạn |
| GOPS | Giga Operations Per Second | Tỷ phép tính mỗi giây (1 MAC = 2 phép tính) |
| GAP | Global Average Pooling | Gộp trung bình toàn cục |
| IP | Intellectual Property (core) | Khối thiết kế đóng gói, tái sử dụng được |
| ITM | Inception-Time Mamba (block) | Khối kết hợp Inception và Mamba |
| ITMN | Inception-Time Mamba Network | Mạng Inception-Time Mamba |
| LUT | Look-Up Table | Bảng tra (phần tử logic của FPGA) |
| MAC | Multiply–Accumulate | Phép nhân – cộng dồn |
| MMIO | Memory-Mapped I/O | Vào/ra ánh xạ bộ nhớ |
| OOC | Out-of-Context | Tổng hợp/hiện thực ngoài ngữ cảnh hệ thống |
| PTQ | Post-Training Quantization | Lượng tử hóa sau huấn luyện |
| PE | Processing Element | Phần tử xử lý |
| PL | Programmable Logic | Phần logic khả trình |
| PS | Processing System | Hệ thống xử lý (cụm CPU ARM) |
| RMSNorm | Root Mean Square Normalization | Chuẩn hóa theo căn trung bình bình phương |
| RTL | Register-Transfer Level | Mức truyền thanh ghi |
| SiLU | Sigmoid Linear Unit | Hàm kích hoạt x·σ(x) |
| TPR | True Positive Rate | Độ nhạy |
| SoC | System on Chip | Hệ thống trên chip |
| SOM | System on Module | Mô-đun hệ thống |
| SSM | State Space Model | Mô hình không gian trạng thái |
| URAM | UltraRAM | Bộ nhớ dung lượng lớn trên FPGA UltraScale+ |
| WHS | Worst Hold Slack | Độ dư định thời hold xấu nhất |
| WNS | Worst Negative Slack | Độ dư định thời setup xấu nhất |

#! TÓM TẮT KHÓA LUẬN
Phân loại tự động tín hiệu điện tâm đồ (ECG) 12 đạo trình trên thiết bị biên cần mô hình vừa chính xác vừa gọn nhẹ, kèm phần cứng thực thi hiệu quả. Mạng ITMN (Inception-Time Mamba Network) kết hợp khối Inception trích xuất đặc trưng cục bộ đa tỉ lệ với khối Mamba mô hình hóa phụ thuộc dài hạn. Khóa luận dùng ITMN cho tác vụ nhịp điệu (rhythm) của tập PTB-XL: 12 nhãn nhịp điệu trên bản ghi 12 đạo trình dài 10 giây, với 1.625.996 tham số. Khác với phần lớn bộ phân loại ECG trên phần cứng vốn phân loại từng nhịp tim, hay chỉ phân biệt rung nhĩ trên một hoặc hai đạo trình, bài toán ở đây cần quan hệ giữa các nhịp trên cả bản ghi. Khóa luận hiện thực bộ tăng tốc ITMN trên board AMD Kria KV260.

Nhóm xây dựng mô hình tham chiếu fixed-point Q4.11 bằng Python, dùng làm chuẩn khi thiết kế và gỡ lỗi phần cứng, và khảo sát độ nhạy lượng tử theo từng khâu; vì các khâu dùng chung mảng PE, thiết kế dùng một định dạng Q4.11 thống nhất. Trên tập kiểm thử rhythm (2.098 bản ghi), mô hình fixed-point đạt macro AUC 0,8928 (số thực: 0,9243); với rung nhĩ, AUC 0,9765, độ nhạy 88,8 % và độ đặc hiệu 98,7 %. Khảo sát lượng tử cho thấy nhánh Inception và encoder cần đủ phạm vi của Q4.11, các khâu Mamba chịu được INT8 và FP8, còn khâu SSM scan không dùng được INT4. Bộ tăng tốc RTL gồm hai cụm, số cụm được chọn bằng khảo sát không gian thiết kế; mỗi cụm có mảng 16 PE (mỗi PE dùng hai DSP), bộ nhớ và bộ điều khiển riêng, trao đổi dữ liệu qua ghi mirror và điểm đồng bộ. Toàn bộ mạng chạy trên phần logic khả trình: encoder, năm khối ITM với cả nhánh Inception và nhánh Mamba, MaxPool, Global Average Pooling (GAP) và lớp Fully Connected (FC). Lõi đạt định thời 250 MHz sau routing, out-of-context, trên thiết bị XCK26 với 54.642 LUT, 122 BRAM, 56 URAM và 76 DSP. Mô phỏng RTL toàn mạng, từ ECG thô tới 12 logit, khớp từng bit với mô hình fixed-point; một lần suy luận chạy 22.884.921 chu kỳ, tức 91,5 ms ở 250 MHz.

[CẦN BỔ SUNG: hệ thống SoC với AXI DMA và luồng lệnh; kết quả trên board KV260: số bản ghi khớp từng bit, thời gian đầu-cuối, công suất và năng lượng mỗi lần suy luận; ứng dụng demo.]

#! ABSTRACT
Automatic classification of 12-lead electrocardiograms (ECG) on edge devices needs models that are both accurate and compact, together with efficient hardware. The Inception-Time Mamba Network (ITMN) combines Inception blocks, which extract multi-scale local features, with Mamba blocks, which capture long-range dependencies. This thesis uses ITMN for the rhythm task of the PTB-XL dataset: 12 rhythm labels on 12-lead, 10-second records, with 1,625,996 parameters. Unlike most ECG classifiers in hardware, which work on single heartbeats or only separate atrial fibrillation from other rhythms on one or two leads, this task needs the relation between beats across the whole record. The thesis implements an ITMN accelerator on the AMD Kria KV260 board.

We built a Q4.11 fixed-point reference model in Python, used as the golden for designing and debugging the hardware, and surveyed the quantisation sensitivity of every stage; since all stages share one processing-element array, the design keeps a single Q4.11 format. On the rhythm test set (2,098 records), the fixed-point model reaches a macro AUC of 0.8928 (floating point: 0.9243); for atrial fibrillation it reaches an AUC of 0.9765, a sensitivity of 88.8 % and a specificity of 98.7 %. The quantisation survey shows that the Inception branch and the encoder need the full Q4.11 range, the Mamba stages tolerate INT8 and FP8, and the SSM scan cannot use INT4. The RTL accelerator has two clusters, a number chosen by a design-space exploration, each with a 16-lane array of processing elements using two DSP slices each, its own memories and controller; the clusters exchange data through mirrored writes and meet at barriers. The whole network runs in programmable logic: the encoder, five ITM blocks with both the Inception and the Mamba branch, max-pooling, global average pooling and the fully connected head. The core meets timing at 250 MHz post-route, out of context, on the XCK26 device with 54,642 LUTs, 122 BRAMs, 56 URAMs and 76 DSP slices. The RTL simulation of the whole network, from the raw ECG to the 12 logits, is bit-exact with the fixed-point model; one inference runs 22,884,921 cycles, or 91.5 ms at 250 MHz.

[TO BE ADDED: SoC with AXI DMA and command stream; results on the KV260 board: bit-exact records, end-to-end latency, power and energy per inference; demo application.]
