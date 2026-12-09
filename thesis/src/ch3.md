# Mô hình tham chiếu fixed-point và khảo sát lượng tử hóa

Phần cứng cần một chuẩn để so sánh trong quá trình thiết kế và gỡ lỗi. Chương này trình bày chuẩn đó: mô hình tham chiếu fixed-point Q4.11 viết bằng Python, quy định cách phần cứng làm tròn, bão hòa và tra bảng, cùng dữ liệu golden cho mọi khâu. Chương cũng trình bày khảo sát độ nhạy lượng tử theo từng khâu, là cơ sở để chọn một định dạng Q4.11 thống nhất, và độ chính xác của mô hình fixed-point trên toàn bộ tập kiểm thử.

## Luồng sinh dữ liệu golden

### Tiền xử lý đầu vào

Đầu vào của mạng phải được tiền xử lý giống hệt lúc huấn luyện. Nhóm đã tái tạo chuỗi tiền xử lý từ mã nguồn công bố của ITMN [@itmn-code] và kiểm tra kết quả trùng với dữ liệu đầu vào của tập kiểm thử:

1. Đọc bản ghi PTB-XL 100 Hz, đổi sang mV.
2. Lọc thông dải Butterworth bậc 5, 0,5–45 Hz, lọc hai chiều (zero-phase) theo trục thời gian.
3. Lượng tử sang Q4.11 bằng @eq:quant, tức ⌊x·2^{11}⌋ rồi kẹp về 16 bit.
4. Xếp theo kênh trước: 12 đạo trình × 1.000 mẫu.

Không có bước chuẩn hóa biên độ. Thông số bộ lọc lấy theo mã nguồn, vì đó là cách dữ liệu huấn luyện được tạo ra. Phép lượng tử phải làm tròn xuống, không làm tròn tới số gần nhất; làm tròn tới số gần nhất lệch 1 LSB ở một số mẫu.

### Từ checkpoint tới golden

Luồng sinh golden đi từ checkpoint PyTorch tới các tệp dữ liệu cho testbench:

1. Nạp checkpoint đã huấn luyện, gắn hook vào từng tầng để lấy giá trị trung gian.
2. Lượng tử trọng số sang Q4.11; fuse BN của encoder và P1 vào trọng số và bias của tích chập đứng trước.
3. Chạy chuỗi tính **fixed-point** trên một bản ghi kiểm thử, dùng đúng phép làm tròn, bão hòa và bảng tra của phần cứng (mục 3.2).
4. Ghi ra tệp hex cho mọi khâu: đầu vào, trọng số, giá trị trung gian từng bước của Mamba, đầu ra từng nhánh Inception, đầu ra khối, vectơ GAP và 12 logit.

Golden được tổ chức theo khối (encoder, B0–B4, GAP và FC). Đầu ra của khâu trước chính là đầu vào của khâu sau, nên mỗi khâu có thể được kiểm tra riêng với đúng đầu vào của nó.

### Mô hình tham chiếu độc lập

Golden sinh từ PyTorch có thể lệch với cách phần cứng thực sự tính, ví dụ ở thứ tự cộng dồn hay điểm làm tròn. Vì vậy nhóm viết thêm một mô hình tham chiếu độc lập, tính lại toàn bộ chuỗi trừ bộ trộn Mamba, từ tín hiệu ECG thô tới 12 logit, bằng đúng phép toán fixed-point của phần cứng. Khi RTL lệch golden, mô hình này chỉ ra khâu đầu tiên bị lệch. Hai nguồn golden khớp nhau ở mọi khâu.

## Mô hình fixed-point

Mô hình fixed-point quy định chính xác cách phần cứng tính. Các quy tắc chung:

- **Định dạng:** mọi giá trị lưu trong bộ nhớ là Q4.11 16 bit.
- **Nhân-cộng:** tích 32 bit được cộng dồn vào accumulator rộng (40 bit), không làm tròn giữa chừng. Kết thúc mỗi tích vô hướng, kết quả được dịch phải số học 11 bit (làm tròn về −∞) rồi bão hòa về 16 bit, @eq:mac-q.
- **Cộng có bão hòa:** cộng bias, cộng hai nhánh của khối ITM và cộng trong khâu SSM scan đều bão hòa về miền 16 bit.
- **BN:** BN của encoder và P1 được fuse vào trọng số. BN của nhánh Inception đứng sau phép ghép kênh nên được giữ dưới dạng một phép nhân hệ số (scale) và cộng (shift) theo kênh, áp dụng ở bước FIN.
- **RMSNorm:** tổng bình phương được tích lũy chính xác, chia cho d_{model} bằng phép dịch (d_{model} là lũy thừa của 2). Hằng ε rất nhỏ so với bước Q4.11 nên được bỏ.
- **GAP:** tổng theo thời gian của mỗi kênh được nhân với hằng ⌊2^{15}/T⌉ (131 khi T = 250), dịch phải 15 bit và bão hòa.

**Hàm phi tuyến.** Hàm mũ, SiLU và softplus được hiện thực bằng **bảng tra 256 mục** trên miền đầu vào [−8; 8), bước 1/16; chỉ số bảng lấy từ các bit cao của đầu vào Q4.11. Ngoài miền này, giá trị lấy theo tiệm cận của hàm: khi x < −8, cả ba hàm trả về 0; khi x ≥ 8, SiLU và softplus trả về chính x, còn hàm mũ bão hòa. Trong khâu SSM scan, đầu vào hàm mũ là Δ·A ≤ 0 (A âm) nên trường hợp bão hòa không xảy ra. Căn nghịch đảo 1/√m của RMSNorm lấy từ một bảng **8.192 mục**. Nội dung các bảng được sinh từ mô hình tham chiếu và nạp cố định vào phần cứng.

Mô hình fixed-point dùng để đánh giá độ chính xác (mục 3.4) là cùng chuỗi tính sinh ra golden, chạy trên mọi bản ghi của tập kiểm thử. Nhóm đã kiểm tra lại: xác suất mô hình tính cho bản ghi kiểm thử số 0 trùng với sigmoid của 12 logit golden.

## Khảo sát độ nhạy lượng tử theo từng khâu

### Phương pháp

Câu hỏi đặt ra là có cần 16 bit ở mọi khâu không, và các định dạng ít bit mà các bộ tăng tốc Mamba khác dùng (mục 2.4.2) có áp dụng được cho ITMN không. Nhóm mô phỏng lượng tử bằng Python trên toàn bộ 2.098 bản ghi kiểm thử của tác vụ rhythm:

- Mốc so sánh: mọi khâu Q4.11, macro ROC-AUC **0,8928** (@tab:rhythm).
- Mỗi lần chỉ đổi định dạng của **một khâu**, các khâu khác giữ Q4.11, rồi đo ΔAUC so với mốc.
- Hai loại thay đổi được thử. **Giảm số bit:** kết quả của khâu được bão hòa về 14 bit (phạm vi ±4) hoặc 12 bit (phạm vi ±1) và làm tròn xuống còn 9, 10 hoặc 11 bit phân số; mỗi ô của @tab:ptq-bits là kết quả xấu nhất qua các số bit phân số. **Đổi định dạng:** các khâu Mamba được lượng tử sang INT8, INT4, INT4 có xoay Hadamard và FP8 E4M3 (mục 2.4.2).

### Kết quả

@tab:ptq-bits và @fig:ptq cho kết quả khi giảm số bit.

Table: tab:ptq-bits ΔAUC (macro, 2.098 bản ghi) xấu nhất khi giảm số bit của một khâu, các khâu khác giữ Q4.11; mốc 0,8928
| Khâu | 14 bit (±4) | 12 bit (±1) |
|---|---|---|
| Encoder | +0,0033 | −0,1101 |
| Inception | −0,1621 | −0,2886 |
| Đầu ra khối (FIN) | +0,0074 | −0,0422 |
| RMSNorm | +0,0005 | +0,0278 |
| in_proj (M1) | +0,0087 | +0,0031 |
| Tích chập, x_proj, dt_proj (M2, M4, M5) | −0,0003 | +0,0080 |
| Khâu SSM scan (M6) | −0,0005 | −0,0013 |
| out_proj (M8) | +0,0036 | +0,0292 |

@tab:ptq-formats cho kết quả khi đổi định dạng các khâu Mamba.

Table: tab:ptq-formats ΔAUC (macro, 2.098 bản ghi) khi đổi định dạng một khâu của nhánh Mamba
| Khâu | INT8 | INT4 | INT4 + Hadamard | FP8 E4M3 |
|---|---|---|---|---|
| RMSNorm | +0,0005 | +0,0017 | +0,0060 | +0,0006 |
| in_proj (M1) | +0,0005 | −0,0009 | +0,0086 | −0,0010 |
| Tích chập (M2) | +0,0002 | +0,0044 | +0,0031 | −0,0011 |
| x_proj (M4) | −0,0001 | 0,0000 | +0,0010 | −0,0003 |
| dt_proj (M5) | −0,0001 | −0,0004 | −0,0002 | −0,0003 |
| Khâu SSM scan (M6) | 0,0000 | −0,2281 | −0,3365 | +0,0013 |
| out_proj (M8) | +0,0001 | −0,0059 | +0,0026 | +0,0002 |
| Cả bảy khâu trên, cùng lúc | +0,0008 | −0,1863 | −0,3662 | −0,0033 |

![fig:ptq](figures/kit/fig_ptq_dauc.png) ΔAUC so với mọi khâu Q4.11: (a) một khâu ở 14 hoặc 12 bit; (b) các khâu Mamba ở INT8, INT4, INT4 + Hadamard và FP8 E4M3

### Nhận xét

- **Phạm vi quan trọng hơn số bit phân số.** Ở mỗi khâu, các mức 9, 10 và 11 bit phân số cho macro AUC chênh nhau không quá 0,0012; mức giảm đến từ bão hòa khi phạm vi bị thu hẹp.
- **Nhánh Inception, encoder và đầu ra khối cần đủ phạm vi của Q4.11.** Nhánh Inception giảm 0,1621 khi phạm vi còn ±4 và 0,2886 khi còn ±1. Encoder và đầu ra khối giữ được ở ±4 (+0,0033 và +0,0074) nhưng giảm 0,1101 và 0,0422 ở ±1.
- **Các khâu Mamba chịu được 12 bit.** ΔAUC của RMSNorm và mọi khâu M1–M8 ở 14 và 12 bit nằm trong khoảng −0,0013 tới +0,0292. Các giá trị dương không được dùng để chọn định dạng, vì khảo sát chỉ dùng một checkpoint và một tập kiểm thử.
- **INT8 và FP8 E4M3 dùng được cho mọi khâu Mamba.** Đổi riêng từng khâu, ΔAUC nằm trong khoảng −0,0001 tới +0,0005 với INT8 và −0,0011 tới +0,0013 với FP8; đổi cả bảy khâu cùng lúc, ΔAUC là +0,0008 với INT8 và −0,0033 với FP8.
- **Khâu SSM scan không dùng được INT4.** Ở INT4, macro AUC của mô hình còn 0,6647 (−0,2281); thêm phép xoay Hadamard còn giảm nhiều hơn (ΔAUC −0,3365). Các khâu còn lại của nhánh Mamba ở INT4, có hoặc không có Hadamard, thay đổi trong khoảng −0,0059 tới +0,0086; khi cả bảy khâu cùng ở INT4, macro AUC còn 0,7066 (−0,1863); INT4 + Hadamard cho cả bảy khâu giảm 0,3662. Đây là khác biệt với các bộ tăng tốc Mamba dùng INT4 cho trạng thái hoặc scan (mục 2.4.2): với ITMN trên tác vụ rhythm, khâu scan cần ít nhất 8 bit.

Phần cứng của đề tài giữ **một định dạng Q4.11 thống nhất**. Các khâu dùng chung mảng PE, nên một đường dữ liệu 16 bit duy nhất giữ PE đơn giản và dễ kiểm chứng với mô hình tham chiếu. Lượng tử hỗn hợp theo kết quả khảo sát này là một hướng phát triển (Chương 6).

## Độ chính xác của mô hình số thực và mô hình fixed-point

@tab:rhythm cho macro ROC-AUC và AUC từng nhãn trên tập kiểm thử rhythm (2.098 bản ghi) của mô hình số thực và mô hình fixed-point Q4.11 mà phần cứng tính. Checkpoint là mô hình ITMN công bố cho tác vụ rhythm, huấn luyện với DB loss, 1.625.996 tham số.

Table: tab:rhythm Macro ROC-AUC và AUC từng nhãn trên tác vụ rhythm của PTB-XL (2.098 bản ghi kiểm thử)
| Nhãn | Số mẫu dương | Số thực (FP32) | Fixed-point Q4.11 (phần cứng) | Chênh lệch |
|---|---|---|---|---|
| **Macro (12 nhãn)** | | **0,9243** | **0,8928** | **−0,0315** |
| SR (nhịp xoang) | 1.674 | 0,9268 | 0,9171 | −0,0097 |
| AFIB (rung nhĩ) | 152 | 0,9770 | 0,9765 | −0,0005 |
| STACH (nhịp nhanh xoang) | 82 | 0,9888 | 0,9920 | +0,0032 |
| SARRH (loạn nhịp xoang) | 77 | 0,8679 | 0,7410 | −0,1269 |
| SBRAD (nhịp chậm xoang) | 64 | 0,9582 | 0,9521 | −0,0061 |
| PACE (nhịp máy tạo nhịp) | 28 | 0,9293 | 0,9321 | +0,0028 |
| SVARR (loạn nhịp trên thất) | 14 | 0,8240 | 0,8497 | +0,0257 |
| BIGU (nhịp đôi) | 8 | 0,9413 | 0,8835 | −0,0578 |
| AFLT (cuồng nhĩ) | 7 | 0,7314 | 0,7334 | +0,0020 |
| SVTAC (nhịp nhanh trên thất) | 3 | 0,9881 | 0,9375 | −0,0506 |
| PSVT (nhịp nhanh kịch phát trên thất) | 2 | 0,9928 | 0,9888 | −0,0040 |
| TRIGU (nhịp ba) | 2 | 0,9666 | 0,8101 | −0,1565 |

Chỉ số là **macro AUC**, tức trung bình ROC-AUC của 12 nhãn.

Nhận xét:

- Các nhịp điệu thường gặp thay đổi AUC dưới 0,01 sau lượng tử hóa: nhịp xoang (−0,0097), rung nhĩ (0,9770 → 0,9765), nhịp nhanh xoang (+0,0032) và nhịp chậm xoang (−0,0061).
- Hai nhãn chiếm 75 % tổng mức giảm: TRIGU (−0,157, 41 %) và loạn nhịp xoang SARRH (−0,127, 34 %). TRIGU chỉ có 2 mẫu dương, và toàn bộ mức giảm của nhãn này đến từ một bản ghi, có thứ hạng tụt từ 135 xuống 798 trong 2.098 bản ghi. SARRH là loạn nhịp mà khoảng RR thay đổi nhẹ theo nhịp thở.
- Trên 7 nhãn có ít nhất 14 mẫu dương, macro AUC giảm từ 0,9246 xuống 0,9086 (−0,016). Khoảng tin cậy 95 % (bootstrap 1.000 lần trên các bản ghi) của mức giảm macro là từ 0,0097 tới 0,0538, của SARRH là từ 0,086 tới 0,171, còn của rung nhĩ là từ −0,0018 tới 0,0033; khoảng này chứa 0, nên rung nhĩ không giảm có ý nghĩa thống kê.

Để kiểm tra mức giảm này có phải đặc thù của tác vụ rhythm hay không, nhóm áp dụng cùng chuỗi tính fixed-point cho checkpoint ITMN của các tác vụ PTB-XL khác (@tab:acc-tasks).

Table: tab:acc-tasks Macro ROC-AUC của mô hình số thực và fixed-point Q4.11 trên các tác vụ PTB-XL (checkpoint riêng của từng tác vụ)
| Tác vụ | Số nhãn | Số thực | Fixed-point | Chênh lệch |
|---|---|---|---|---|
| **rhythm** | **12** | **0,9243** | **0,8928** | **−0,0315** |
| super-diag | 5 | 0,9256 | 0,9094 | −0,0162 |
| sub-diag | 23 | 0,9223 | 0,9165 | −0,0058 |
| diag | 44 | 0,9247 | 0,9255 | +0,0008 |
| form | 19 | 0,8585 | 0,8508 | −0,0077 |
| all | 71 | 0,9080 | 0,9060 | −0,0020 |

Ở các tác vụ khác, chênh lệch nhỏ hơn (từ −0,0162 tới +0,0008); mức giảm lớn nhất của rhythm đến từ hai nhãn SARRH và TRIGU như trên. Q4.11 vì vậy phù hợp cho cả họ mô hình ITMN trên PTB-XL.

## Kết luận chương

- Mô hình fixed-point Q4.11 quy định chính xác từng phép làm tròn, bão hòa và bảng tra; golden cho mọi khâu được sinh từ checkpoint, và một mô hình tham chiếu độc lập xác nhận mọi mắt xích golden khớp nhau.
- Khảo sát lượng tử trên tác vụ rhythm: nhánh Inception, encoder và đầu ra khối cần đủ phạm vi của Q4.11 (nhánh Inception giảm 0,1621 macro AUC khi phạm vi còn ±4); các khâu Mamba chịu được 12 bit, INT8 và FP8 (cả bảy khâu INT8 cùng lúc: +0,0008); riêng khâu SSM scan không dùng được INT4 (−0,2281); vì các khâu dùng chung mảng PE, khóa luận chọn Q4.11 thống nhất.
- Trên tác vụ rhythm (12 nhãn, 2.098 bản ghi), mô hình fixed-point đạt macro AUC 0,8928, so với 0,9243 của mô hình số thực; AUC của rung nhĩ giảm 0,0005, còn phần giảm tập trung ở loạn nhịp xoang và nhãn TRIGU.

Chương 4 trình bày phần cứng hiện thực mô hình fixed-point này; Chương 5 kiểm chứng kết quả của phần cứng so với nó.
