# Cơ sở lý thuyết

## Tín hiệu ECG, tập PTB-XL và bài toán phân loại

### Tín hiệu điện tâm đồ

Mỗi chu kỳ co bóp của tim bắt đầu bằng một xung điện phát ra từ nút xoang. Xung lan qua tâm nhĩ, nút nhĩ thất, bó His và mạng Purkinje tới tâm thất. Điện tâm đồ ghi lại hiệu điện thế do quá trình khử cực và tái cực này tạo ra trên bề mặt cơ thể.

Một nhịp tim bình thường gồm sóng P (khử cực tâm nhĩ), phức bộ QRS (khử cực tâm thất) và sóng T (tái cực tâm thất), cùng các khoảng PR, QT và đoạn ST. Bệnh lý tim mạch làm thay đổi hình dạng, biên độ và khoảng thời gian của các thành phần này. Ví dụ, nhồi máu cơ tim gây biến đổi đoạn ST và sóng Q bệnh lý; rối loạn dẫn truyền làm phức bộ QRS rộng ra.

ECG 12 đạo trình quan sát hoạt động điện của tim từ 12 hướng:

- Ba đạo trình chi chuẩn (I, II, III).
- Ba đạo trình chi tăng cường (aVR, aVL, aVF).
- Sáu đạo trình trước tim (V1–V6).

Mỗi bản ghi vì thế là một chuỗi thời gian 12 kênh (@fig:ecg12). Đối với bộ tăng tốc, mỗi bản ghi là một đầu vào gồm 12 kênh × T mẫu.

![fig:ecg12](figures/png/fig_ecg12.png) Một bản ghi ECG 12 đạo trình của tập kiểm thử PTB-XL (bản ghi số 133, 10 giây, 100 Hz, đã chuẩn hóa), mang hai nhãn rối loạn dẫn truyền (CD) và nhồi máu cơ tim (MI)

### Tập dữ liệu PTB-XL

PTB-XL [@ptbxl] gồm 21.799 bản ghi ECG 12 đạo trình dài 10 giây của 18.869 bệnh nhân, lấy mẫu ở 500 Hz và 100 Hz. Mỗi bản ghi được bác sĩ gán một hoặc nhiều nhãn theo chuẩn SCP-ECG, tổ chức thành nhiều tác vụ: all, diag, sub-diag, super-diag, form và rhythm [@strodthoff].

Khóa luận dùng tác vụ **rhythm** với 12 nhãn nhịp điệu: SR (nhịp xoang), AFIB (rung nhĩ), STACH (nhịp nhanh xoang), SARRH (loạn nhịp xoang), SBRAD (nhịp chậm xoang), PACE (nhịp máy tạo nhịp), SVARR (loạn nhịp trên thất), BIGU (nhịp đôi), AFLT (cuồng nhĩ), SVTAC (nhịp nhanh trên thất), PSVT (nhịp nhanh kịch phát trên thất) và TRIGU (nhịp ba). Bài toán được đặt dưới dạng phân loại **đa nhãn** với một đầu ra sigmoid cho mỗi nhãn, dù phần lớn bản ghi chỉ mang một nhãn. Dữ liệu được chia theo các fold chuẩn của PTB-XL; tập kiểm thử của tác vụ có **2.098 bản ghi**. Đầu vào của mạng là tín hiệu 100 Hz, tức 12 × 1.000 mẫu.

### Các mức phân loại ECG

Bài toán phân loại ECG thường được đặt ở ba mức (@tab:ecg-levels) [@silva-review].

Table: tab:ecg-levels Các mức của bài toán phân loại ECG
| | Mức nhịp (beat) | Mức nhịp điệu (rhythm) | Mức chẩn đoán bản ghi |
|---|---|---|---|
| Đầu vào | Một nhịp cắt quanh đỉnh R, khoảng 0,6–1 s, thường 1 đạo trình | Một đoạn nhiều nhịp (10 s tới vài phút), 1 hoặc nhiều đạo trình | Cả bản ghi 12 đạo trình, 10 s |
| Nhãn | Loại của nhịp: 5 lớp AAMI (N, S, V, F, Q) | Nhịp điệu của cả đoạn: nhịp xoang, rung nhĩ, cuồng nhĩ, nhịp nhanh, nhịp chậm… | Các chẩn đoán của bản ghi: nhồi máu, rối loạn dẫn truyền, phì đại, biến đổi ST/T; thường đa nhãn |
| Thông tin cần dùng | Hình thái một phức bộ QRS và các khoảng RR liền trước, liền sau | Quan hệ giữa các nhịp: khoảng RR có đều không, có sóng P không | Hình thái trên nhiều đạo trình và quan hệ giữa các nhịp |
| Tiền xử lý | Cần phát hiện đỉnh R và cắt nhịp | Không cần cắt nhịp | Không cần cắt nhịp |
| Tập dữ liệu tiêu biểu | MIT-BIH Arrhythmia | PhysioNet/CinC 2017; PTB-XL tác vụ rhythm; CPSC 2018 | PTB-XL tác vụ super-diag, sub-diag, diag, form; CPSC 2018 |

Mức nhịp điệu và mức chẩn đoán bản ghi có cùng loại đầu vào, một đoạn dài nhiều nhịp không cần cắt nhịp; khóa luận gọi chung hai mức này là **mức bản ghi**. So với mức nhịp, mức bản ghi có ba ưu điểm: gần với cách bác sĩ đọc ECG; phát hiện được rối loạn nhịp điệu như rung nhĩ, vốn chỉ thấy được qua nhiều nhịp; và không phụ thuộc vào bộ phát hiện đỉnh R. Đổi lại, mức bản ghi có ba khó khăn:

- **Đầu vào dài, phụ thuộc xa.** Ở 100 Hz, một khoảng RR dài 60–100 mẫu; để so sánh các khoảng RR với nhau, mô hình phải nhìn xa hàng trăm mẫu.
- **Khối lượng tính và bộ nhớ lớn.** ITMN cần khoảng 865 triệu MAC mỗi bản ghi (mục 2.2.5), và dữ liệu trung gian của cả bản ghi phải được giữ giữa các tầng.
- **Nhãn mất cân bằng mạnh.** Trong tập huấn luyện của tác vụ rhythm, SR có 13.404 bản ghi còn nhãn ít nhất chỉ có 16, chênh khoảng 838 lần.

Tác vụ rhythm của khóa luận thuộc mức nhịp điệu: 15 / 2.098 bản ghi kiểm thử (0,7 %) có từ hai nhãn trở lên. Nhãn mất cân bằng cả trên tập kiểm thử: SR có 1.674 bản ghi, AFIB 152, trong khi SVTAC chỉ có 3, PSVT và TRIGU mỗi nhãn 2 bản ghi dương; AUC của các nhãn này vì vậy dao động mạnh giữa các lần huấn luyện.

### Chỉ số đánh giá

Với bài toán đa nhãn và mất cân bằng lớp, chỉ số chính là **macro ROC-AUC**: diện tích dưới đường cong ROC tính riêng cho từng lớp, rồi lấy trung bình không trọng số của 12 nhãn [@strodthoff]. AUC đo khả năng xếp hạng: xác suất một bản ghi dương tính được chấm điểm cao hơn một bản ghi âm tính ngẫu nhiên. Vì vậy, AUC không phụ thuộc ngưỡng quyết định và có thể tính trực tiếp từ logit.

Hai chỉ số phụ phụ thuộc ngưỡng (thường là 0,5 trên xác suất):

- **TPR** (độ nhạy) = TP / (TP + FN) là tỉ lệ mẫu dương được phát hiện.
- **F1** = 2·P·R / (P + R) là trung bình điều hòa của độ chính xác P và độ nhạy R. F1-macro là trung bình F1 của các lớp.

Khi kiểm chứng phần cứng, khóa luận còn dùng tiêu chí **khớp từng bit** (bit-exact): đầu ra của phần cứng phải bằng đúng giá trị của mô hình tham chiếu fixed-point.

## Mạng ITMN

### Kiến trúc tổng thể

Mạng ITMN [@itmn] (@fig:itmn-net) gồm ba phần:

- **Encoder:** tích chập kernel 1 kèm Batch Normalization (BN), đưa 12 đạo trình lên 128 kênh.
- **Thân:** năm khối ITM nối tiếp (B0–B4). Sau B1 và B3 có MaxPool kernel 2, stride 2, giảm độ dài chuỗi từ 1.000 xuống 500 rồi 250. Khối B4 tăng số kênh lên 256.
- **Đầu phân loại:** GAP theo thời gian, FC 256 → 12 và hàm sigmoid cho từng nhãn.

![fig:itmn-net](figures/png/fig_itmn_net.png) Kiến trúc tổng thể của mạng ITMN với kích thước tại từng khối

@tab:itmn-dims tóm tắt kích thước các khối.

Table: tab:itmn-dims Kích thước các khối ITM trong ITMN (tác vụ rhythm)
| Khối | Độ dài T | Kênh vào → ra | d_{model} | d_{inner} | d_{state} | dt_rank | Mỗi nhánh Inception (C/4) |
|---|---|---|---|---|---|---|---|
| B0 | 1.000 | 128 → 128 | 128 | 256 | 16 | 8 | 32 |
| B1 | 1.000 | 128 → 128 | 128 | 256 | 16 | 8 | 32 |
| B2 | 500 | 128 → 128 | 128 | 256 | 16 | 8 | 32 |
| B3 | 500 | 128 → 128 | 128 | 256 | 16 | 8 | 32 |
| B4 | 250 | 128 → 256 | 256 | 512 | 16 | 16 | 64 |

@tab:notation giải thích các ký hiệu kích thước dùng trong khóa luận.

Table: tab:notation Ký hiệu kích thước
| Ký hiệu | Ý nghĩa | Giá trị trong ITMN |
|---|---|---|
| T | Độ dài chuỗi (số bước thời gian) | 1.000 / 500 / 250 |
| C | Số kênh của feature map | 128 (B4: 256) |
| K | Kích thước kernel tích chập | 1, 9, 19, 39 |
| d_{model} | Số kênh vào và ra của khối Mamba | 128 (B4: 256) |
| d_{inner} | Số kênh bên trong khối Mamba, bằng 2·d_{model} | 256 (B4: 512) |
| d_{state} (N) | Số phần tử trạng thái ẩn của mỗi kênh | 16 |
| d_{conv} | Số tap của tích chập nhân quả | 4 |
| dt_rank | Số phần tử của Δ trước phép chiếu dt_proj | 8 (B4: 16) |

### Các tầng cơ bản

**Tích chập một chiều** với C_{in} kênh vào, C_{out} kênh ra, kernel size K và padding p mẫu mỗi phía:

$$ y[o, t] = b[o] + Σ_{i=0}^{C_{in}−1} Σ_{k=0}^{K−1} W[o, i, k] · x[i, t + k − p] $$ {#eq:conv1d}

Với K = 1, tích chập trở thành phép nhân ma trận tại từng thời điểm; mọi phép chiếu trong ITMN đều có dạng này.

**Batch Normalization** (BN) [@batchnorm] ở chế độ suy luận dùng trung bình μ và phương sai σ^{2} thống kê khi huấn luyện, cùng hai tham số học γ, β:

$$ BN(x) = γ · (x − μ) / √(σ^{2} + ε) + β = s · x + b $$ {#eq:bn}

BN vì vậy là một phép nhân và một phép cộng theo từng kênh, với s = γ/√(σ^{2} + ε) và b = β − s·μ. Khi BN đứng ngay sau một tích chập, s được **fuse** vào trọng số và b vào bias của tích chập.

**MaxPool** lấy giá trị lớn nhất trong một cửa sổ trượt. ITMN dùng MaxPool kernel 3, stride 1 trong nhánh Inception (giữ nguyên độ dài chuỗi) và kernel 2, stride 2 giữa các khối. **Global Average Pooling** (GAP) lấy trung bình của mỗi kênh trên toàn trục thời gian, biến feature map C × T thành vectơ C phần tử. Lớp **Fully Connected** (FC) là phép nhân ma trận cộng bias. Hàm **ReLU** giữ phần dương: ReLU(x) = max(x, 0).

### Khối Inception

Khối Inception [@googlenet] cho nhiều nhánh tích chập có kích thước kernel khác nhau chạy song song trên cùng một đầu vào, rồi ghép kết quả theo chiều kênh, nên học được đặc trưng ở nhiều tỉ lệ cùng lúc. InceptionTime [@inceptiontime] đưa ý tưởng này vào chuỗi thời gian, thêm tích chập 1 × 1 (bottleneck) để giảm số kênh trước các kernel dài.

Khối Inception trong ITMN (@fig:inception-block) với đầu vào C kênh gồm bốn nhánh, mỗi nhánh ra C/4 kênh:

- Nhánh 1: MaxPool kernel 3, rồi tích chập kernel 1.
- Nhánh 2, 3 và 4: bottleneck C → C/4, sau đó lần lượt là tích chập kernel 9, 19 và 39.

Bốn nhánh được ghép thành C kênh, qua BN và ReLU. Ở 100 Hz, các kernel dài 9, 19 và 39 mẫu tương ứng 0,09 s, 0,19 s và 0,39 s, tức khoảng từ độ rộng phức bộ QRS tới độ dài một đoạn ST–T.

![fig:inception-block](figures/png/fig_inception.png) Khối Inception của ITMN: bottleneck, ba tích chập k = 9/19/39, nhánh MaxPool + tích chập k = 1, ghép kênh, BN và ReLU

### Khối ITM

Mỗi khối ITM (@fig:itm-block) nhận đầu vào x và tính:

$$ P = BN(Conv_{1×1}(x)) $$

$$ I = ReLU(BN(Inception(P))) $$

$$ M = ReLU(Mamba(RMSNorm(P))) $$

$$ ITM(x) = I + M $$ {#eq:itm}

Tầng chiếu đầu khối, gọi là P1, đưa số kênh về d_{model}. Hai nhánh cùng đọc P và không phụ thuộc dữ liệu của nhau: nhánh Inception khai thác ngữ cảnh cục bộ theo thời gian trên mọi kênh, còn nhánh Mamba khai thác toàn bộ quá khứ của chuỗi qua trạng thái ẩn. Trong khóa luận, các bước của nhánh Mamba được đặt tên RN, M1A, M1B, M2, …, M8 như trên hình; bước cộng hai nhánh gọi là FIN.

![fig:itm-block](figures/kit/fig_itm_block.png) Khối ITM: tầng chiếu P1, nhánh Inception và nhánh Mamba (các bước RN, M1A..M8), cộng sau ReLU (FIN)

### Số tham số và khối lượng tính toán

Checkpoint ITMN của tác vụ rhythm huấn luyện với DB loss có **1.625.996 tham số**. @tab:mac-share cho số phép nhân-cộng (MAC) **ước lượng** của một lần suy luận, đếm theo kích thước các tầng.

Table: tab:mac-share Số phép nhân-cộng ước lượng của một lần suy luận ITMN (12 × 1.000 mẫu)
| Thành phần | Số MAC (triệu) | Tỉ lệ |
|---|---|---|
| Encoder | 1,54 | 0,2 % |
| Inception: tầng chiếu P1 | 57,34 | 6,6 % |
| Inception: bottleneck và nhánh k = 1 | 32,77 | 3,8 % |
| Inception: tích chập k = 9/19/39 | 274,43 | 31,7 % |
| **Ngoài bộ trộn Mamba (kể cả FC)** | **366,09** | **42,3 %** |
| Mamba: chiếu vào (in_proj) | 262,14 | 30,3 % |
| Mamba: chiếu ra (out_proj) | 131,07 | 15,1 % |
| Mamba: tích chập, x_proj, dt_proj | 48,64 | 5,6 % |
| **Các phép tuyến tính của Mamba** | **441,86** | **51,1 %** |
| Khâu SSM scan: 14,336 triệu phần tử trạng thái × khoảng 4 phép nhân | ≈ 57,3 | 6,6 % |
| **Tổng** | **≈ 865** | 100 % |

Với quy ước 1 MAC = 2 phép tính, một lần suy luận cần khoảng **1,73 GOP** (ước lượng). Các phép toán theo phần tử (BN, ReLU, RMSNorm, SiLU, MaxPool) không được đếm.

Khối lượng tính toán chia tương đối đều giữa phần tích chập (khoảng 42 %) và phần Mamba (khoảng 58 %). Khâu SSM scan chỉ chiếm khoảng 7 % số MAC nhưng có tính hồi quy và cần hàm mũ. Vì vậy, một bộ tăng tốc chỉ cho Mamba hoặc chỉ cho tích chập đều không đủ; phần cứng phải xử lý tốt cả phép nhân ma trận lẫn phép SSM scan.

### Vai trò của hai nhánh

**Trường nhìn của nhánh Inception.** Trường nhìn (receptive field) của một CNN là số mẫu đầu vào mà một đầu ra phụ thuộc vào. Nhánh Inception có kernel dài nhất k = 39; sau hai lớp MaxPool 2/2, bước thời gian của năm khối lần lượt là 1, 1, 2, 2 và 4 mẫu. Nếu bỏ nhánh Mamba, mỗi đầu ra của khối cuối chỉ phụ thuộc vào 1 + 38 × (1 + 1 + 2 + 2 + 4) + 3 = **384 mẫu, tức 3,84 s** của bản ghi 10 s, khoảng 4–6 nhịp. GAP ở cuối chỉ lấy trung bình các đặc trưng cục bộ này, nên không so sánh được nhịp đầu với nhịp cuối. Muốn thấy cả 10 s, CNN phải sâu hơn, dùng kernel dài hơn hoặc dilation, tức là thêm tham số và phép tính.

**Nhánh Mamba bổ sung ngữ cảnh dài.** Khâu SSM scan mang trạng thái ẩn (16 giá trị mỗi kênh) từ thời điểm 0 tới thời điểm t (mục 2.3), nên mỗi đầu ra của nhánh Mamba phụ thuộc vào toàn bộ đoạn tín hiệu trước nó; chi phí tăng tuyến tính theo độ dài, còn bộ nhớ trạng thái không phụ thuộc độ dài. Transformer cũng mô hình hóa được ngữ cảnh dài, nhưng ma trận chú ý có L × L phần tử, tức một triệu phần tử cho mỗi đầu và mỗi tầng ở L = 1.000, khó giữ trên chip của một FPGA nhỏ.

**Bằng chứng từ bài báo ITMN.** Bài báo ITMN so sánh ITMN với hai biến thể chỉ giữ một nhánh: O-Inception (chỉ nhánh Inception, tức một CNN thuần) và O-Mamba (chỉ nhánh Mamba), cùng kiến trúc còn lại và cùng DB loss (@tab:itmn-ablation).

Table: tab:itmn-ablation AUC và TPR (%) của ITMN và hai biến thể một nhánh trên PTB-XL và CPSC 2018, huấn luyện với DB loss (Bảng 6 của [@itmn])
| Tác vụ | O-Inception (CNN thuần) | O-Mamba | ITMN | ITMN so với CNN thuần |
|---|---|---|---|---|
| all (71 nhãn), AUC | 97,22 | 95,07 | 97,63 | +0,41 |
| diag (44 nhãn), AUC | 95,13 | 92,58 | 95,64 | +0,51 |
| sub-diag (23 nhãn), AUC | 95,07 | 94,78 | 96,65 | +1,58 |
| super-diag (5 nhãn), AUC | 92,87 | 92,25 | 93,64 | +0,77 |
| form (19 nhãn), AUC | 80,09 | 70,92 | 91,75 | +11,66 |
| **rhythm (12 nhãn), AUC** | **89,81** | 71,23 | **97,08** | **+7,27** |
| rhythm (12 nhãn), TPR | 91,61 | 90,28 | 92,37 | +0,76 |
| CPSC 2018 (9 nhãn), AUC | 93,89 | 93,57 | 95,98 | +2,09 |

ITMN đạt AUC cao nhất ở mọi tác vụ. Mức tăng so với CNN thuần lớn nhất ở form (+11,66 điểm) và rhythm (+7,27 điểm), là hai tác vụ mà O-Mamba cũng kém nhất; theo bài báo, ITMN hơn O-Inception trung bình 3,38 điểm AUC và 1,27 điểm TPR, hơn O-Mamba 4,62 và 2,93 điểm [@itmn]. Hai nhánh vì vậy bổ sung cho nhau: nhánh Inception cho đặc trưng cục bộ, nhánh Mamba cho ngữ cảnh của cả bản ghi, và chỉ khi kết hợp mới đạt kết quả của ITMN. Đây là lý do khóa luận chọn ITMN và hiện thực cả hai nhánh trên phần cứng.

**Ablation của nhóm.** Nhóm huấn luyện lại ITMN và bản bỏ nhánh Mamba (tương ứng O-Inception) trên tác vụ rhythm với cùng quy trình, DB loss và cách chia dữ liệu, ba lần với ba seed, rồi chọn checkpoint theo AUC trên tập validation (@tab:rhythm-ablation). Chỉ số ở đây là macro AUC của 12 nhãn; bài báo tính AUC theo hàm trong mã nguồn công bố [@itmn-code], nên hai bảng không so trực tiếp với nhau.

Table: tab:rhythm-ablation Macro AUC trên tập kiểm thử rhythm (2.098 bản ghi) của ITMN và bản bỏ nhánh Mamba, huấn luyện lại bởi nhóm (số thực)
| Mô hình | Seed 42 | Seed 43 | Seed 44 | Trung bình ± độ lệch chuẩn | Số tham số |
|---|---|---|---|---|---|
| ITMN | 0,9471 | 0,9257 | 0,9271 | 0,9333 ± 0,0120 | 1.625.996 |
| Bỏ nhánh Mamba | 0,9444 | 0,9364 | 0,9256 | 0,9355 ± 0,0094 | 721.548 |

Với macro AUC, chênh lệch giữa hai mô hình (−0,002) nhỏ hơn độ lệch chuẩn giữa các lần huấn luyện, nên ablation của nhóm không phân biệt được hai mô hình trên tác vụ rhythm. Khóa luận hiện thực ITMN đúng như mô hình đã công bố, gồm cả hai nhánh; phần cứng chạy được mạng dị thể này là mục tiêu của đề tài.

## Mô hình không gian trạng thái và Mamba

### Mô hình không gian trạng thái

Mô hình không gian trạng thái (State Space Model – SSM) tuyến tính ánh xạ tín hiệu vào x(t) thành tín hiệu ra y(t) qua một trạng thái ẩn h(t) có N chiều [@s4]:

$$ h′(t) = A·h(t) + B·x(t),    y(t) = C·h(t) + D·x(t) $$ {#eq:ssm-cont}

Để xử lý tín hiệu rời rạc, mô hình được rời rạc hóa với bước Δ theo phương pháp zero-order hold (ZOH), với xấp xỉ bậc nhất cho B như trong Mamba [@mamba]:

$$ Ā = exp(Δ·A),    B̄ ≈ Δ·B $$ {#eq:zoh}

$$ h_{t} = Ā·h_{t−1} + B̄·x_{t},    y_{t} = C·h_{t} + D·x_{t} $$ {#eq:ssm-disc}

Khi A, B, C và Δ không đổi theo thời gian, @eq:ssm-disc có thể viết thành một tích chập dài và tính song song. Tuy vậy, mô hình khi đó không "chọn" được thông tin nào cần nhớ dựa trên nội dung đầu vào.

### Mô hình không gian trạng thái chọn lọc

Mamba [@mamba] cho Δ, B và C **phụ thuộc vào đầu vào** tại từng bước thời gian. Δ_{t} lớn thì trạng thái cũ bị quên nhanh và đầu vào hiện tại được ghi mạnh; Δ_{t} nhỏ thì trạng thái được giữ. Ma trận A là đường chéo, nên mỗi kênh c và mỗi phần tử trạng thái n được cập nhật độc lập:

$$ h_{t}[c, n] = exp(Δ_{t}[c]·A[c, n])·h_{t−1}[c, n] + Δ_{t}[c]·B_{t}[n]·u_{t}[c] $$ {#eq:scan}

$$ y_{t}[c] = Σ_{n=0}^{N−1} C_{t}[n]·h_{t}[c, n] + D[c]·u_{t}[c] $$ {#eq:scan-out}

Khi đó phép tính không còn viết được dưới dạng tích chập mà phải thực hiện bằng **SSM scan** (selective scan) tuần tự theo t. Trên phần cứng xử lý từng bước thời gian, mỗi bước cần một hàm mũ, các phép nhân và cộng cho từng cặp (c, n), rồi một phép cộng dồn N phần tử cho mỗi kênh.

### Khối Mamba

Khối Mamba trong ITMN (@fig:mamba-block) được mô tả ở Algorithm 1 của [@itmn], trình bày lại dưới đây. Đầu vào x gồm T bước thời gian, mỗi bước d_{model} kênh.

**Thuật toán 2.1.** Khối Mamba (theo Algorithm 1 của [@itmn])

```
Input: x ∈ R^(T × d_model)            Output: y ∈ R^(T × d_model)
 1: x = RMSNorm(x)
 2: // Primary pathway
 3: x = Linear(x)                                    ▷ in_proj, d_model → d_inner
 4: x = SiLU(Conv1D(x))                              ▷ causal depthwise, d_conv = 4
 5: A = Parameter(d_inner, N)
 6: B = Linear(x)                                    ▷ x_proj
 7: C = Linear(x)                                    ▷ x_proj
 8: Δ = Softplus(Parameter + Broadcast(Linear(x)))   ▷ x_proj, dt_proj
 9: Ā, B̄ = discretize(Δ, A, B)
10: x = SelectiveSSM(Ā, B̄, C)(x)
11: // Second pathway
12: z = SiLU(Linear(x))                              ▷ in_proj
13: // Merge and return output
14: y = x ⊙ z
15: y = Linear(y)                                    ▷ out_proj, d_inner → d_model
```

B, C và Δ thô (dt_rank phần tử) do cùng một phép chiếu x_proj tạo ra; Δ còn qua phép chiếu dt_proj lên d_{inner} phần tử trước hàm softplus(x) = ln(1 + e^{x}). Bước 9 rời rạc hóa theo @eq:zoh, bước 10 là khâu SSM scan theo @eq:scan và @eq:scan-out. Tích chập ở bước 4 là causal depthwise convolution 4 tap có bias, với SiLU(x) = x·σ(x) [@silu]. RMSNorm ở bước 1 tính theo [@rmsnorm]:

$$ RMSNorm(x) = x / √( (1/d)·Σ_{i} x_{i}^{2} + ε ) ⊙ w $$ {#eq:rmsnorm}

Trong ITMN: d_{state} = 16, d_{conv} = 4, d_{inner} = 2·d_{model}, dt_rank = 8 (B4: 16).

![fig:mamba-block](figures/png/fig_mamba.png) Khối Mamba: RMSNorm, chiếu vào x/z, tích chập nhân quả 4 tap, SiLU, x_proj, dt_proj + softplus, khâu SSM scan, cổng SiLU(z), chiếu ra

## Số học fixed-point và lượng tử hóa

### Định dạng Q4.11

Bộ tăng tốc biểu diễn mọi giá trị bằng số nguyên có dấu 16 bit theo định dạng **Q4.11**: 1 bit dấu, 4 bit phần nguyên và 11 bit phần phân số (@fig:q411). Một số nguyên v biểu diễn giá trị thực v/2^{11}, với miền [−16; 16) và bước 2^{−11} ≈ 4,9·10^{−4}. Chuyển số thực sang Q4.11 dùng phép làm tròn xuống:

$$ q(x) = clip( ⌊x·2^{11}⌋, −32768, 32767 ) $$ {#eq:quant}

Tích của hai số Q4.11 là số Q8.22. Phép nhân – cộng dồn cộng các tích vào **accumulator** rộng (40 bit trong thiết kế), rồi dịch phải 11 bit và **bão hòa** về 16 bit:

$$ out = sat_{16}( (Σ_{k} w_{k}·x_{k}) >> 11 ) $$ {#eq:mac-q}

![fig:q411](figures/png/fig_q411.png) Định dạng số Q4.11 (16 bit) và accumulator 40 bit

### Lượng tử hóa sau huấn luyện

Lượng tử hóa sau huấn luyện (post-training quantization – PTQ) đổi trọng số và giá trị kích hoạt của một mô hình đã huấn luyện sang định dạng ít bit hơn mà không huấn luyện lại. Các định dạng thường dùng trong các bộ tăng tốc Mamba:

- **INT8 / INT4 đối xứng:** x ≈ s·q với q nguyên 8 hoặc 4 bit có dấu và hệ số tỉ lệ s chọn theo giá trị tuyệt đối lớn nhất của tensor. Với INT4 chỉ có 16 mức, các outlier làm s lớn và các giá trị nhỏ bị làm tròn về 0.
- **Phép xoay Hadamard:** nhân tensor với một ma trận Hadamard trực chuẩn trước khi lượng tử, rồi xoay ngược sau đó [@quarot]. Phép xoay trải đều năng lượng của các outlier sang mọi phần tử, nhờ vậy INT4 giữ được độ chính xác cho các phép tuyến tính. LightMamba và FastMamba dùng ý tưởng này.
- **FP8 E4M3:** số floating-point 8 bit với 4 bit mũ và 3 bit định trị [@fp8]. Miền động rộng nhưng độ phân giải tương đối không đổi, phù hợp với các đại lượng trải trên nhiều bậc độ lớn.

Mỗi khâu của mạng có độ nhạy khác nhau với sai số lượng tử. Chương 3 khảo sát độ nhạy này cho từng khâu của ITMN để chọn định dạng cho phần cứng.

## Nền tảng phần cứng

### Zynq UltraScale+ MPSoC và board Kria KV260

Board Kria KV260 [@ug1089] gồm một mô-đun SOM K26 gắn trên board mang. SOM chứa chip Zynq UltraScale+ MPSoC XCK26 (xck26-sfvc784-2LV-c) và 4 GB DDR4. Chip chia làm hai phần (@fig:zynq) [@ug1085]:

- **PS (Processing System):** 4 lõi ARM Cortex-A53, 2 lõi thời gian thực Cortex-R5F, bộ điều khiển DDR, các ngoại vi và mạng kết nối AXI bên trong.
- **PL (Programmable Logic):** tài nguyên FPGA họ UltraScale+ (@tab:xck26).

PS và PL nối với nhau qua các cổng AXI:

- **M_AXI_HPM0/1_FPD** và **M_AXI_HPM0_LPD:** cổng chủ từ PS ra PL, để PS truy cập thanh ghi và bộ nhớ của IP.
- **S_AXI_HP0–3_FPD:** cổng tớ để PL (ví dụ khối DMA) truy cập DDR.

Ngoài ra còn có các xung clock PL (pl_clk0–3) sinh từ các PLL của PS, tín hiệu reset và đường ngắt từ PL vào PS.

![fig:zynq](figures/png/fig_zynq.png) Kiến trúc Zynq UltraScale+ MPSoC: PS (APU, RPU, AXI interconnect, DDR controller) và các cổng AXI nối với PL (góc trên bên phải). Nguồn: [@ug1085]

### Tài nguyên FPGA

Table: tab:xck26 Tài nguyên PL của thiết bị XCK26
| Tài nguyên | Số lượng | Ghi chú |
|---|---|---|
| CLB LUT | 117.120 | 57.600 LUT dùng được làm LUTRAM |
| CLB flip-flop (FF) | 234.240 | |
| Block RAM 36 Kb | 144 | True dual-port, tới 72 bit mỗi cổng |
| UltraRAM 288 Kb | 64 | Mỗi khối 4K × 72 bit |
| DSP48E2 | 1.248 | Multiplier 27 × 18 bit, pre-adder, ALU 48 bit |

**LUT** là phần tử logic tổ hợp; **FF** là flip-flop lưu một bit. **DSP48E2** [@ug579] gồm multiplier có dấu 27 × 18 bit, pre-adder 27 bit, ALU 48 bit và các pipeline register tùy chọn ở đầu vào, sau multiplier (MREG) và ở đầu ra. Một phép nhân 16 × 16 bit nằm gọn trong một DSP; DSP chỉ đạt tần số tối đa khi bật đủ các pipeline register.

Bộ nhớ trên chip gồm ba loại [@ug573]:

- **Block RAM (BRAM):** khối 36 Kb, true dual-port, có output register.
- **UltraRAM (URAM):** khối 288 Kb, dung lượng lớn gấp 8 lần BRAM; chỉ infer được từ HDL khi không có giá trị khởi tạo và cổng đọc/ghi theo đúng mẫu quy định.
- **LUTRAM:** dựng từ LUT, đọc tổ hợp, phù hợp với bảng nhỏ cần nhiều cổng đọc.

Kết quả định thời được báo bằng **slack** xấu nhất: WNS cho ràng buộc setup và WHS cho ràng buộc hold; cả hai không âm thì thiết kế đạt tần số yêu cầu. Hiện thực **out-of-context** (OOC) là chạy placement và routing cho một khối như một IP riêng, không có chân vào/ra và không có phần còn lại của hệ thống.

### Giao thức AXI

AXI (Advanced eXtensible Interface) thuộc họ AMBA [@axi], gồm năm kênh độc lập (@fig:axi): ghi địa chỉ (AW), ghi dữ liệu (W), phản hồi ghi (B), đọc địa chỉ (AR) và đọc dữ liệu (R). Dữ liệu trên mỗi kênh được truyền khi cả VALID (bên gửi) và READY (bên nhận) cùng ở mức cao tại một sườn clock.

- **AXI4** hỗ trợ burst tới 256 nhịp với các kiểu INCR, FIXED và WRAP; WSTRB cho biết byte nào trong một nhịp được ghi.
- **AXI4-Lite** là tập con không có burst, mỗi giao dịch một nhịp 32 hoặc 64 bit, dùng cho thanh ghi điều khiển.
- **AXI4-Stream** chỉ có một kênh dữ liệu (TDATA, TVALID, TREADY, TLAST), không có địa chỉ, dùng cho luồng dữ liệu từ khối DMA.

Trong Vivado, **AXI DMA** chuyển dữ liệu giữa DDR và một luồng AXI4-Stream mà không cần CPU ghi từng word; **AXI SmartConnect** và **AXI Interconnect** nối các cổng chủ với nhiều cổng tớ, có chuyển đổi độ rộng và giao thức khi cần.

![fig:axi](figures/png/fig_axi.png) Năm kênh của giao thức AXI và quy tắc bắt tay VALID/READY

### Nền tảng Kria-PYNQ

PYNQ [@pynq] là khung phần mềm mã nguồn mở của AMD, cho phép điều khiển phần cứng trên PL bằng Python. Một **overlay** gồm tệp bitstream (.bit) và tệp mô tả phần cứng (.hwh). Khi nạp overlay, PYNQ cấu hình PL, đặt tần số clock và tạo các đối tượng truy cập thanh ghi (MMIO), khối DMA và bộ đệm liên tục trong DDR. Kria-PYNQ [@kria-pynq] là bản dành cho KV260, chạy trên Ubuntu 22.04 với giao diện Jupyter.

## Kết luận chương

Chương này đã trình bày các kiến thức nền của khóa luận: tín hiệu ECG 12 đạo trình và tác vụ phân loại nhịp điệu (rhythm) của PTB-XL, kiến trúc mạng ITMN và vai trò của hai nhánh, mô hình không gian trạng thái chọn lọc Mamba, số học fixed-point Q4.11 cùng các kỹ thuật lượng tử hóa, và nền tảng Zynq UltraScale+ trên board Kria KV260.

Về mặt tính toán, ITMN gồm hai nhóm phép toán có đặc điểm khác nhau:

- Nhóm phép nhân ma trận và tích chập, gồm encoder, tầng chiếu P1, các nhánh Inception, các phép chiếu của Mamba và lớp FC. Nhóm này chiếm khoảng 93 % số MAC và song song hóa tốt theo kênh.
- Nhóm khâu SSM scan hồi quy cùng các hàm phi tuyến của Mamba. Nhóm này chỉ chiếm khoảng 7 % số MAC nhưng phải tính tuần tự theo thời gian và cần hàm mũ.

Mọi phép toán đều được biểu diễn bằng số fixed-point 16 bit Q4.11. Chương 3 xây dựng mô hình tham chiếu fixed-point của ITMN và khảo sát độ nhạy lượng tử để kiểm tra lựa chọn Q4.11. Chương 4 trình bày bộ tăng tốc thực hiện cả hai nhóm phép toán trên cùng một mảng PE.
