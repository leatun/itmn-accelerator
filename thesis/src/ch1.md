# Tổng quan

## Đặt vấn đề

Bệnh tim mạch là nguyên nhân gây tử vong hàng đầu thế giới, với khoảng 17,9 triệu ca tử vong mỗi năm [@who-cvd]. Điện tâm đồ (electrocardiogram – ECG) ghi lại hoạt động điện của tim. ECG 12 đạo trình là phương pháp tiêu chuẩn: không xâm lấn, chi phí thấp, được dùng rộng rãi để sàng lọc và chẩn đoán nhồi máu cơ tim, rối loạn dẫn truyền, phì đại cơ tim hay biến đổi đoạn ST/T.

Số bản ghi ECG trong thực tế rất lớn, trong khi số bác sĩ chuyên khoa có hạn. Vì vậy, các hệ thống phân loại ECG tự động, nhất là các hệ thống chạy ngay trên thiết bị đặt gần bệnh nhân (thiết bị biên), đang được quan tâm nhiều. Thiết bị biên cần độ trễ thấp, công suất nhỏ và không phụ thuộc kết nối mạng.

Phân loại ECG tự động được nghiên cứu ở hai mức (mục 2.1.3). Ở **mức nhịp** (beat), đầu vào là một nhịp tim cắt quanh đỉnh R của một đạo trình, và nhãn là loại của nhịp đó, thường theo 5 lớp AAMI trên tập MIT-BIH. Ở **mức bản ghi**, gồm bài toán **nhịp điệu** (rhythm) mà khóa luận giải, đầu vào là một đoạn dài nhiều nhịp, thường là bản ghi 12 đạo trình dài 10 giây, và nhãn là nhịp điệu của cả đoạn. Nhịp điệu chỉ nhận biết được qua nhiều nhịp liên tiếp: rung nhĩ thể hiện qua khoảng RR không đều và sự mất sóng P, loạn nhịp xoang qua khoảng RR thay đổi theo nhịp thở, nhịp đôi và nhịp ba qua cách các ngoại tâm thu lặp lại.

Mức bản ghi cũng khó hơn nhiều. Mỗi bản ghi có 12 × 1.000 mẫu ở 100 Hz, gấp 37,5 lần một nhịp 320 mẫu của MINA [@mina]. Mô hình phải vừa trích xuất được hình thái cục bộ (phức bộ QRS, sóng T), vừa so sánh được các nhịp cách nhau hàng trăm mẫu. Mạng tích chập (CNN) có trường nhìn hữu hạn; Transformer [@vaswani] nắm được ngữ cảnh dài nhưng ma trận chú ý tăng theo bình phương độ dài chuỗi. Các mô hình học sâu đã đạt độ chính xác cao trên PTB-XL [@strodthoff]. Trong số đó, mạng ITMN (Inception-Time Mamba Network) [@itmn] kết hợp hai thành phần bổ trợ cho nhau:

- Khối Inception [@inceptiontime] dùng nhiều kernel tích chập có kích thước khác nhau để trích xuất đặc trưng cục bộ ở nhiều tỉ lệ thời gian.
- Khối Mamba [@mamba] là một mô hình không gian trạng thái chọn lọc (selective State Space Model), mô hình hóa được phụ thuộc dài hạn với độ phức tạp tăng tuyến tính theo chiều dài chuỗi.

Với tác vụ phân loại 12 nhãn nhịp điệu (rhythm) của tập PTB-XL [@ptbxl], checkpoint ITMN mà đề tài sử dụng có 1.625.996 tham số (3,25 MB ở 16 bit), đủ nhỏ để triển khai trên thiết bị biên.

Tuy vậy, CPU nhúng không đủ nhanh để chạy mô hình này, còn GPU tiêu thụ nhiều năng lượng và có giá thành cao. SoC FPGA là lựa chọn phù hợp hơn: chip kết hợp bộ xử lý ARM (Processing System – PS) với phần logic khả trình (Programmable Logic – PL), cho phép đưa phần tính toán nặng xuống phần cứng chuyên dụng với độ trễ xác định, trong khi phần mềm trên PS đảm nhận việc điều khiển.

Đưa ITMN lên một SoC FPGA giá thấp đặt ra **bốn vấn đề**. Mỗi vấn đề ứng với một điểm yếu của các nghiên cứu trước (mục 1.2), một giải pháp của khóa luận và một kết quả kiểm chứng (@tab:problems):

1. **Bài toán nhịp điệu mức bản ghi** cần cả hình thái cục bộ lẫn quan hệ giữa các nhịp trên cả 10 giây. Các bộ phân loại ECG trên phần cứng chủ yếu hoạt động ở mức nhịp; các công trình mức nhịp điệu dùng CNN nhỏ trên một hoặc hai đạo trình và chỉ phân biệt rung nhĩ với các nhịp còn lại.
2. **Khâu SSM scan** (selective scan) có tính hồi quy: bước thời gian sau phụ thuộc kết quả của bước trước, nên không song song hóa được theo thời gian. Khối Mamba còn có nhiều hàm phi tuyến (exp, softplus, SiLU) và phép chuẩn hóa RMSNorm, và trạng thái ẩn phải được lưu trên chip, cập nhật ở mọi bước.
3. **Mạng dị thể trên một FPGA nhỏ.** Nhánh Inception dùng tích chập một chiều với kernel dài tới 39 mẫu, nhánh Mamba dùng phép chiếu và SSM scan. Một bộ tăng tốc chỉ dành cho Mamba hay chỉ dành cho CNN không chạy trọn được mạng, còn hai khối tính riêng cho hai nhánh thì khó nằm gọn trong tài nguyên của XCK26.
4. **Giữ độ chính xác và chạy trọn hệ thống.** Lượng tử hóa làm giảm độ chính xác; để một phần mạng trên CPU hoặc chuyển dữ liệu nhiều lần giữa PS và PL làm mất lợi ích của phần cứng.

Table: tab:problems Bốn vấn đề của khóa luận: điểm yếu của các nghiên cứu trước, giải pháp và nơi kiểm chứng
| Vấn đề | Điểm yếu của các nghiên cứu trước | Giải pháp của khóa luận | Kiểm chứng |
|---|---|---|---|
| 1. Bài toán nhịp điệu mức bản ghi | Phần cứng chủ yếu phân loại từng nhịp trên MIT-BIH [@mina; @ecgldc]; các công trình mức nhịp điệu dùng CNN nhỏ, một hoặc hai đạo trình, chỉ phân biệt rung nhĩ [@loroch; @einhaus; @rawal] | Chọn ITMN: nhánh Inception (cục bộ, nhiều tỉ lệ) song song với nhánh Mamba (cả chuỗi, chi phí tuyến tính); 12 nhãn nhịp điệu trên 12 đạo trình | Trường nhìn, ablation của bài báo ITMN và ablation của nhóm (mục 2.2.6); độ chính xác của mô hình fixed-point (mục 3.4) |
| 2. Khâu SSM scan | Bộ tăng tốc Mamba hướng tới mô hình ngôn ngữ hoặc thị giác trên FPGA lớn hay ASIC, và phải sửa đổi mô hình gốc [@fastmamba; @lightmamba; @emamba] | PE hai DSP, trạng thái SSM nằm trong mảng PE, bảng tra hàm phi tuyến; song song theo kênh; pipeline lại khâu scan | 34 → 15 chu kỳ mỗi kênh, giảm 27 % tổng chu kỳ (mục 4.7.1) |
| 3. Mạng dị thể trên FPGA nhỏ | Bộ tăng tốc chỉ hỗ trợ Mamba [@marca; @fastmamba] hoặc chỉ hỗ trợ CNN [@mina] | Một mảng 16 PE dùng chung cho mọi tầng; hai cụm, chia theo nhóm kênh ở pha Mamba và theo thời điểm ở pha Inception | Khảo sát số cụm và số DSP mỗi PE (mục 4.1.4); 94 % bộ nhân được dùng ở pha Inception (mục 5.7.5) |
| 4. Độ chính xác và hệ thống | Độ chính xác giảm khi triển khai lên FPGA, như từ 90,80 % xuống 86,37 % [@rawal]; nhiều thiết kế giữ một phần mạng trên CPU | Q4.11 với khảo sát độ nhạy từng khâu; RTL khớp từng bit với mô hình tham chiếu; toàn mạng trên PL, một lần chuyển DMA | RTL khớp từng bit với mô hình fixed-point trên toàn mạng; macro AUC 0,8928 của mô hình fixed-point; 22.884.921 chu kỳ mỗi bản ghi (mục 5.2, 5.4, 5.5); [CẦN BỔ SUNG: kết quả trên board] |

## Các công trình liên quan

### Mô hình học sâu phân loại ECG

Trên PTB-XL, nhiều kiến trúc đã được đánh giá cho bài toán phân loại đa nhãn [@strodthoff]: mạng tích chập một chiều (FCN, ResNet1D, XResNet1D, InceptionTime), mạng hồi quy (LSTM, BiLSTM [@hochreiter-lstm]) và các mô hình dựa trên Transformer [@vaswani]. Mạng tích chập trích xuất tốt đặc trưng hình thái cục bộ như phức bộ QRS hay sóng T, nhưng trường nhìn bị giới hạn bởi kích thước kernel. Mạng hồi quy và Transformer nắm được ngữ cảnh dài nhưng tốn tài nguyên: chi phí tự chú ý tăng theo bình phương độ dài chuỗi.

ITMN đặt khối Inception và khối Mamba song song trong cùng một khối ITM, kết hợp với hàm mất mát cân bằng phân phối (Distribution-Balanced Loss, DB loss) [@dbloss] để xử lý mất cân bằng nhãn. Trên tác vụ rhythm của PTB-XL, bài báo ITMN công bố AUC 97,08 % và TPR 92,37 % (Bảng 3 của [@itmn]).

### Bộ tăng tốc phần cứng cho Mamba

Kể từ khi Mamba được công bố năm 2023, nhiều bộ tăng tốc phần cứng cho mô hình này đã được đề xuất. @tab:rw-intro tóm tắt bốn công trình tiêu biểu được dùng để đối chiếu trong khóa luận.

Table: tab:rw-intro Các bộ tăng tốc Mamba liên quan (số liệu do các tác giả công bố)
| Công trình | Nền tảng, tần số | Mô hình, tác vụ | Định dạng số | Kỹ thuật chính |
|---|---|---|---|---|
| MARCA [@marca] | ASIC 28 nm, 1 GHz | Mamba1 130M–2,8B, mô hình ngôn ngữ | không báo cáo | Kiến trúc tái cấu hình, PE dùng chung cho phép toán tuyến tính và theo phần tử |
| FastMamba [@fastmamba] | VC709 (28 nm), 250 MHz | Mamba2-2,7B, sinh token | W8A8; SSM lượng tử lũy thừa 2 | Lượng tử hóa có biến đổi Hadamard, xấp xỉ tuyến tính hàm phi tuyến |
| LightMamba [@lightmamba] | VCK190 (7 nm), 400 MHz | Mamba2-2,7B, sinh token | W4A4 | Đồng thiết kế lượng tử hóa có phép xoay và kiến trúc |
| eMamba [@emamba] | ZCU102 (16 nm), 100 MHz | Mamba, đám mây điểm (MARS) | INT8 | Thay RMSNorm, SiLU bằng phép toán thân thiện phần cứng |

Các công trình trên hướng tới mô hình ngôn ngữ lớn hoặc dữ liệu thị giác, chạy trên FPGA cao cấp hoặc ASIC với tài nguyên lớn, hoặc phải sửa đổi kiến trúc của mô hình gốc. Ngoài ra, các công trình này chỉ tăng tốc khối Mamba; không công trình nào xử lý thêm các tầng tích chập như nhánh Inception của ITMN.

### Bộ phân loại ECG trên phần cứng

@tab:rw-ecg-hw liệt kê các bộ phân loại ECG trên phần cứng tiêu biểu, theo mức của bài toán. Bài tổng quan [@silva-review] xét 122 công trình phân loại loạn nhịp giai đoạn 2017–2024: 96 công trình (78,7 %) dùng MIT-BIH, chỉ 38 công trình (31,1 %) xét tới khả năng chạy trên thiết bị nhúng, và chỉ 30,3 % chia dữ liệu theo bệnh nhân.

Table: tab:rw-ecg-hw Các bộ phân loại ECG trên phần cứng (số liệu do các tác giả công bố)
| Công trình | Mức bài toán, dữ liệu | Đầu vào | Mô hình | Nền tảng | Kết quả công bố |
|---|---|---|---|---|---|
| MINA [@mina] | Nhịp, MIT-BIH, 5 lớp | 1 đạo trình, 320 mẫu | CNN 1-D, 6,5 nghìn tham số | ZCU102 | Accuracy 99,37 %; 34,45 µs mỗi nhịp |
| ECG-LDC [@ecgldc] | Nhịp, MIT-BIH, 5 lớp | 1 đạo trình, 1 nhịp | Siêu vectơ | Pynq-Z2 | Accuracy 97,18 %; 23,9 µs mỗi nhịp |
| Rawal và cs. [@rawal] (1) | Nhịp điệu, PhysioNet 2017 (AF), 4 lớp | 1 đạo trình, đoạn dài | 1D-CNN đã tỉa | Zynq UltraScale+ | Accuracy 90,80 % (phần mềm), 86,37 % (FPGA); 628 mW |
| Ran và cs. [@ran] (1) | Nhịp điệu, 26 loại, đa nhãn | 12 đạo trình | CNN sâu, tỉa kênh, INT8 | FPGA | F1 0,913; 2,895 s mỗi mẫu; 2,81 W |
| Lu và cs. [@lu-sparse] (1) | PTB-XL | không nêu trong [@silva-review] | CNN thưa 70 % | Bộ tăng tốc chuyên dụng | 3,93 µJ mỗi lần phân loại |
| Loroch và cs. [@loroch] | Nhịp điệu, AF / không AF | 2 kênh, cửa sổ 120 s | CNN tách sâu, 7,3 nghìn tham số | Lattice iCE40UP5K | Độ nhạy và độ đặc hiệu 95,8 %; 3,81 mW (cả thiết bị) |
| Einhaus và cs. [@einhaus] | Nhịp điệu, MIT-BIH AF, AF / nhịp xoang | 1 đạo trình, cửa sổ 42 s, 125 Hz | CNN nhị phân hóa, tính sẵn vào LUT | Spartan-7 S15 | F1 95,6 %; 51 µs; 2.844 LUT, 0 DSP |
| Tianyi và cs. [@tianyi] (2) | Nhịp điệu, MIT-BIH AF | không nêu trong [@einhaus] | 1D-CNN | FPGA của AMD | Accuracy 96,4 %, F1 93,5 %; 66 µs; 8.752 LUT, 77 DSP |

Ghi chú: (1) Số liệu theo bài tổng quan [@silva-review]. (2) Số liệu theo Bảng IV của [@einhaus].

Từ bảng có thể rút ra hai nhận xét. Thứ nhất, phần lớn bộ phân loại trên phần cứng hoạt động ở **mức nhịp**: mô hình rất nhỏ và độ chính xác cao, nhưng bài toán đơn giản hơn nhiều so với phân loại nhịp điệu trên bản ghi 12 đạo trình dài 10 giây. Thứ hai, các công trình **mức nhịp điệu** đều dùng **CNN** nhỏ trên một hoặc hai đạo trình và chỉ phân biệt rung nhĩ với phần còn lại (riêng Ran và cs. phân loại 26 loại nhưng mất 2,9 s mỗi mẫu), và phải sửa mô hình (tỉa, nhị phân hóa, INT8) để vừa với phần cứng, và phải đánh đổi độ chính xác (Rawal và cs. giảm từ 90,80 % xuống 86,37 %). Chương 5 so sánh chi tiết với các công trình này và với MINA, ECG-LDC ở mức nhịp.

### Khoảng trống nghiên cứu

Theo khảo sát của nhóm, chưa có bộ phân loại ECG trên phần cứng nào dùng mô hình không gian trạng thái như Mamba: các công trình mức nhịp điệu đều dùng CNN, còn các bộ tăng tốc Mamba chỉ tăng tốc khối Mamba và hướng tới mô hình ngôn ngữ hoặc thị giác. Việc tăng tốc **toàn bộ** một mạng kết hợp Inception và Mamba như ITMN cho phân loại ECG 12 đạo trình mức bản ghi trên SoC FPGA giá thành thấp, mà vẫn giữ nguyên các phép toán của mô hình gốc, vì vậy còn bỏ ngỏ. Bốn vấn đề ở mục 1.1 nằm trong khoảng trống này.

## Mục tiêu và phạm vi

### Mục tiêu

Mục tiêu tổng quát là hiện thực hệ thống SoC trên board AMD Kria KV260 để suy luận mạng ITMN, phân loại nhịp điệu của tín hiệu ECG 12 đạo trình. Phần tính toán nặng chạy trên PL, phần điều khiển chạy trên PS. Các mục tiêu cụ thể:

- Xây dựng mô hình tham chiếu fixed-point Q4.11 của mạng ITMN bằng Python, dùng làm chuẩn (golden) trong quá trình viết và gỡ lỗi phần cứng.
- Thiết kế bộ tăng tốc cho mạng ITMN bằng Verilog, cho kết quả khớp với mô hình tham chiếu, đạt tần số tối thiểu 100 MHz trên thiết bị XCK26.
- Đóng gói bộ tăng tốc thành IP có giao tiếp AXI, xây dựng hệ thống PS–PL trên KV260 và phần mềm điều khiển.
- Kiểm chứng trên board, đánh giá độ chính xác, độ trễ, tài nguyên và công suất, so sánh với các công trình liên quan; xây dựng ứng dụng minh họa (demo).

### Đối tượng và phạm vi

**Đối tượng:** mạng ITMN đã huấn luyện cho tác vụ rhythm của PTB-XL (12 nhãn nhịp điệu: SR, AFIB, STACH, SARRH, SBRAD, PACE, SVARR, BIGU, AFLT, SVTAC, PSVT, TRIGU) với DB loss; bộ tăng tốc mô tả bằng Verilog; hệ thống SoC trên Kria KV260.

**Phạm vi và giới hạn:**

- Hệ thống chỉ thực hiện suy luận; mô hình đã được huấn luyện trước bằng PyTorch.
- Đầu vào là bản ghi PTB-XL 100 Hz dài 10 giây (12 × 1.000 mẫu), nạp từ tệp; hệ thống không thu tín hiệu trực tiếp từ cảm biến.
- Toàn bộ mạng, từ tín hiệu ECG thô tới 12 logit đầu ra, chạy trên phần cứng với số fixed-point 16 bit Q4.11.

@fig:sys-overview minh họa hệ thống hướng tới.

![fig:sys-overview](figures/png/fig_overview.png) Tổng quan hệ thống: phần mềm trên PS nạp trọng số và tín hiệu ECG vào bộ tăng tốc trên PL, bộ tăng tốc tính toàn mạng ITMN và trả về 12 logit

## Phương pháp thực hiện

Đề tài theo phương pháp đồng thiết kế phần cứng – phần mềm:

- **Mô hình tham chiếu:** từ checkpoint PyTorch, nhóm xây dựng mô hình fixed-point Q4.11 bằng Python, sinh dữ liệu golden cho mọi khâu để làm chuẩn khi viết và gỡ lỗi RTL, đồng thời khảo sát độ nhạy lượng tử của từng khâu để chọn định dạng số.
- **Thiết kế phần cứng:** mô tả bằng Verilog; mô phỏng bằng ModelSim và Vivado Simulator; tổng hợp và hiện thực bằng Vivado 2022.1 cho thiết bị xck26-sfvc784-2LV-c. Kết quả mô phỏng của từng khâu được so sánh với golden để gỡ lỗi, từ từng bước bên trong khối tới toàn mạng.
- **Tích hợp SoC:** bọc bộ tăng tốc bằng giao tiếp AXI4-Lite (điều khiển), AXI4 (bộ nhớ) và AXI4-Stream (luồng lệnh từ AXI DMA), dựng Block Design với khối Zynq UltraScale+ MPSoC trong Vivado IP Integrator.
- **Phần mềm và kiểm chứng trên board:** chương trình Python trên máy tính đóng gói trọng số, đầu vào và lệnh chạy thành một bộ đệm DMA; chương trình Python trên Kria-PYNQ [@kria-pynq] nạp overlay, điều khiển DMA và IP, so sánh kết quả với mô hình fixed-point trên toàn bộ tập kiểm thử, đo thời gian và công suất.

## Đóng góp của khóa luận

Bốn đóng góp của khóa luận ứng với bốn vấn đề ở mục 1.1:

1. **Mô hình cho bài toán nhịp điệu mức bản ghi (vấn đề 1).** Phân tích trường nhìn cho thấy nếu chỉ giữ nhánh Inception, mỗi đầu ra của mạng chỉ phụ thuộc vào 3,84 s của bản ghi 10 s; nhánh Mamba bổ sung phần ngữ cảnh dài này. Theo ablation của bài báo ITMN, kết hợp hai nhánh tăng AUC của tác vụ rhythm 7,27 điểm so với CNN thuần cùng kiến trúc (mục 2.2.6). Mô hình fixed-point Q4.11 (cùng phép tính với phần cứng) đạt macro AUC 0,8928, so với 0,9243 của mô hình số thực; AUC của rung nhĩ là 0,9765, so với 0,9770.
2. **Khâu SSM scan trên mảng PE (vấn đề 2).** PE hai DSP, trạng thái SSM nằm ngay trong mảng PE và bảng tra hàm phi tuyến; khâu scan được pipeline lại từ 34 xuống 15 chu kỳ mỗi kênh, giảm 27 % tổng chu kỳ.
3. **Toàn bộ mạng ITMN trên PL với một mảng PE dùng chung (vấn đề 3)**, từ ECG thô tới 12 logit: encoder, năm khối ITM (cả nhánh Inception và nhánh Mamba), MaxPool, gộp trung bình toàn cục (GAP) và lớp kết nối đầy đủ (FC). Đề cương ban đầu dự kiến để encoder và lớp phân loại chạy trên ARM; khóa luận đã đưa cả hai phần này lên PL. Số cụm và số DSP mỗi PE được chọn bằng khảo sát không gian thiết kế. Lõi đạt định thời 250 MHz sau routing trên XCK26, với 54.642 LUT, 122 BRAM, 56 URAM và 76 DSP; pha Inception dùng 94 % số bộ nhân của mảng PE.
4. **Độ chính xác và hệ thống trên board (vấn đề 4).** Khảo sát độ nhạy lượng tử theo từng khâu trên tác vụ rhythm cho biết khâu nào cần 16 bit và khâu nào chịu được 8 bit (mục 3.3): nhánh Inception, encoder và đầu ra khối cần đủ phạm vi của Q4.11 (nhánh Inception giảm 0,1621 macro AUC khi phạm vi còn ±4); các khâu Mamba chịu được 12 bit, INT8 và FP8 (cả bảy khâu INT8 cùng lúc: +0,0008); riêng khâu SSM scan không dùng được INT4 (−0,2281). Mô phỏng RTL toàn mạng, từ ECG thô tới 12 logit, khớp từng bit với mô hình fixed-point; một lần suy luận chạy 22.884.921 chu kỳ, tức 91,5 ms ở 250 MHz. [CẦN BỔ SUNG: kết quả trên board KV260: số bản ghi khớp từng bit, thời gian đầu-cuối.]

## Bố cục khóa luận

Khóa luận gồm sáu chương:

- **Chương 1** giới thiệu bài toán, các công trình liên quan, mục tiêu, phạm vi và đóng góp.
- **Chương 2** trình bày cơ sở lý thuyết: ECG, PTB-XL và các mức phân loại ECG, mạng ITMN và vai trò của hai nhánh, Mamba và mô hình không gian trạng thái chọn lọc, số học fixed-point và lượng tử hóa, nền tảng Zynq UltraScale+ và giao thức AXI.
- **Chương 3** trình bày mô hình tham chiếu fixed-point, khảo sát lượng tử hóa và độ chính xác của mô hình fixed-point trên tác vụ rhythm.
- **Chương 4** trình bày thiết kế bộ tăng tốc ITMN (kiến trúc hai cụm và khảo sát không gian thiết kế, phần tử xử lý, bộ nhớ, bộ điều khiển, ánh xạ từng lớp và các tối ưu) và hệ thống SoC trên KV260 (IP bọc AXI, luồng lệnh, AXI DMA, Block Design, phần mềm điều khiển và ứng dụng demo).
- **Chương 5** trình bày phương pháp kiểm chứng và kết quả: khớp từng bit, tài nguyên, độ trễ, độ chính xác, công suất và so sánh.
- **Chương 6** kết luận, nêu hạn chế và hướng phát triển.
