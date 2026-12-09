# Kiểm chứng và đánh giá

Kết quả trong chương thuộc ba mức, ghi rõ ở mỗi bảng:

- **Lõi:** mô phỏng RTL; tài nguyên và định thời sau routing, out-of-context, trên xck26-sfvc784-2LV-c ở 250 MHz.
- **Hệ thống SoC:** lõi trong hệ thống của Chương 4; mô phỏng mức hệ thống và bitstream.
- **Trên board:** hệ thống SoC chạy trên board KV260.

Các mục của chương kiểm chứng giải pháp cho các vấn đề 2–4 ở @tab:problems: khâu SSM scan qua số chu kỳ (mục 5.4); mảng PE dùng chung qua tài nguyên và phép so sánh với MINA (mục 5.3, 5.7.5); độ chính xác và hệ thống qua kết quả khớp từng bit, thời gian và AUC (mục 5.2, 5.4, 5.5). Vấn đề 1 được kiểm chứng ở mục 2.2.6 và 3.4.

Môi trường board: SOM SMK-K26-XCL2G, firmware K26 1.06, Ubuntu 22.04.4 (nhân 5.15.0-1027-xilinx-zynqmp), Kria-PYNQ (pynq 3.0.1). Công cụ: Vivado 2022.1, ModelSim và Vivado Simulator.

## Phương pháp kiểm chứng

### Kiểm chứng phân tầng

Quy trình kiểm chứng (@fig:verif) đi từ checkpoint tới board. Mỗi testbench nạp golden đầu vào của đúng khâu cần kiểm tra và chỉ in PASS khi **mọi** giá trị được kiểm tra đều bằng đúng golden. Nhờ vậy, khi có lỗi, có thể khoanh vùng ngay tới một khối và một bước, không phải dò qua cả mạng. Các mức kiểm tra đi từ nhỏ tới lớn: một bước (DBG) → pha Mamba năm khối (VERIFY) → pha Inception (INC) → một khối ITM (BLOCK) → toàn mạng (E2E) → lớp bọc AXI → hệ thống → board.

Các kiểm thử không dừng ở thời điểm t = 0. Ở t = 0, trạng thái SSM bằng 0 và bộ đệm vòng của tích chập còn rỗng, nên các lỗi chỉ xuất hiện từ bước thứ hai trở đi, như đọc nhầm trạng thái cũ hay nhầm khe bộ đệm, sẽ không lộ ra. Vì vậy mỗi lần sửa RTL được kiểm tra ít nhất tới t = 2, mỗi commit được kiểm tra qua 17–20 thời điểm, và lần kiểm tra cuối chạy toàn bộ chuỗi thời điểm. Các bước DBG được chạy ở cả kích thước của B0–B3 (d_{inner} = 256) và của B4 (d_{inner} = 512).

![fig:verif](figures/png/fig_verif.png) Quy trình kiểm chứng phân tầng: checkpoint → golden Q4.11 → mô hình tham chiếu fixed-point → testbench theo bước, theo khối, toàn mạng → hệ thống → board

@tab:gates liệt kê các cổng kiểm tra của lõi cùng số chu kỳ kỳ vọng.

Table: tab:gates Các cổng kiểm tra của lõi (mô phỏng)
| Mức | Nội dung | Số chu kỳ kỳ vọng |
|---|---|---|
| Bước (DBG) | Pha Mamba B0, mọi bước của thời điểm 0–1 | 9.297 |
| Bước (DBG) | Như trên, tới thời điểm 16 | 77.097 |
| Pha Mamba (VERIFY) | Pha Mamba năm khối, 20 thời điểm đầu | 90.657 mỗi khối (B4: 244.113) |
| Pha Inception (INC) | Pha Inception B0 và B4, 60 thời điểm, cả 6 bước | mỗi t: 1.552 (B4: 5.504) |
| Khối (BLOCK) | Một khối ITM đủ hai pha, 20 thời điểm | mỗi t: Inception 1.617, Mamba 4.585 (B4: 5.505 / 12.324) |
| Toàn mạng (E2E) | ECG thô → 12 logit, đủ độ dài, kiểm tra đầu ra mọi khối | 22.884.921 |

Ở mức hệ thống, lớp bọc được kiểm tra bằng AXI Verification IP (giao thức, thanh ghi, cửa sổ bộ nhớ ở cả 5 đích, luồng lệnh với đích 6 và 4 loại lỗi, giữ luồng khi lõi chạy, start liên tiếp, ngắt, SOFT_RST). Mô phỏng hệ thống chạy trọn một lần suy luận chỉ qua luồng lệnh, dùng đúng tệp sẽ nạp vào bộ đệm DMA trên board, với nguồn AXI4-Stream ngắt quãng ngẫu nhiên 10 %.

### Lập luận về độ chính xác của phần cứng

Phần cứng fixed-point không cần đánh giá lại độ chính xác từ đầu; độ chính xác được xác lập theo bốn bước:

1. Mô hình fixed-point Q4.11 tái hiện đúng từng bit phép tính của phần cứng: cùng cách làm tròn, bão hòa và bảng tra (Chương 3).
2. Mô phỏng RTL khớp từng bit với mô hình này.
3. Mô hình được đánh giá trên toàn bộ tập kiểm thử; AUC của nó là AUC của phần cứng.
4. Trên board, chạy lại toàn bộ tập kiểm thử và xác nhận đầu ra trùng với mô hình. Bước này khép lại lập luận.

Mô phỏng RTL toàn mạng chạy 22,9 triệu chu kỳ cho một bản ghi, nên không thể mô phỏng cả 2.098 bản ghi; bước 4 thay cho việc đó.

## Kết quả khớp từng bit

@tab:func-results tổng hợp kết quả kiểm chứng chức năng.

Table: tab:func-results Kết quả kiểm chứng chức năng
| Kiểm tra | Mức | Kết quả |
|---|---|---|
| ECG thô → 12 logit, đủ độ dài, đầu ra mọi khối, GAP | Lõi (mô phỏng) | Khớp từng bit: đầu ra năm khối 0 / 352.000 sai, GAP 0 / 256, logit 0 / 12; logit (2207, −2678, −4162, −1612, −998, −3293, −1581, −2669, −2725, −3924, −2347, −2296) ở Q4.11 |
| Pha Mamba năm khối, đủ độ dài | Lõi (mô phỏng) | 0 sai lệch trên 448.000 word |
| Mô hình tham chiếu độc lập | Phần mềm | Khớp golden ở mọi khâu |
| Mô hình fixed-point so sánh với logit golden, bản ghi 0 | Phần mềm | Trùng khớp |
| Lớp bọc AXI với AXI VIP | Hệ thống (mô phỏng) | [CẦN BỔ SUNG] |
| Một lần suy luận qua luồng lệnh | Hệ thống (mô phỏng) | [CẦN BỔ SUNG] |
| Thanh ghi và bộ nhớ | Trên board | [CẦN BỔ SUNG] |
| Một lần suy luận | Trên board | [CẦN BỔ SUNG] |
| **Toàn bộ tập kiểm thử rhythm của PTB-XL** | **Trên board** | **[CẦN BỔ SUNG: số bản ghi / 2.098 có 12 logit khớp từng bit với mô hình fixed-point]** |

Ở mức lõi, bước 1–3 của lập luận ở mục 5.1.2 đã hoàn tất: lõi tính đúng toàn bộ mạng trong mô phỏng. [CẦN BỔ SUNG: kết quả của hệ thống và trên board.]

## Tài nguyên và định thời

@tab:resources cho tài nguyên, định thời và công suất ước lượng.

Table: tab:resources Tài nguyên, định thời và công suất ước lượng trên XCK26 (Vivado 2022.1, sau routing)
| Thiết kế | Clock | WNS / WHS (ns) | LUT | FF | BRAM | URAM | DSP | Công suất ước lượng |
|---|---|---|---|---|---|---|---|---|
| Lõi (out-of-context) | 250 MHz | +0,031 / +0,029 | 54.642 (46,7 %) | 42.148 (18,0 %) | 122 / 144 | 56 / 64 | 76 / 1.248 | 1,917 W (PL) |
| Hệ thống SoC (bitstream) | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] |

**Lõi.** Lõi dùng 46,7 % LUT nhưng chỉ 6,1 % DSP: 32 PE × 2 DSP cộng một số DSP của bộ điều khiển. Tài nguyên giới hạn là **bộ nhớ**: 84,7 % Block RAM và 87,5 % UltraRAM. Số LUT lớn chủ yếu đến từ các multiplexer 256 bit và bộ phân xử ghi của bộ nhớ, đặc thù của đường dữ liệu rộng.

Kết quả của lõi là **out-of-context**: không có lớp bọc AXI và chân vào/ra; cổng DMA và các đầu vào cấu hình được khai báo false path, vì các tín hiệu này không đổi trong lúc lõi tính và hệ thống phải bảo đảm điều đó. Kết quả này cho thấy **lõi** chạy được ở 250 MHz; tần số của toàn hệ thống được xác định riêng.

**Hệ thống SoC.** [CẦN BỔ SUNG: tài nguyên theo phân cấp sau routing (lõi, lớp bọc, AXI DMA, AXI Interconnect), tần số đạt định thời, WNS/WHS và critical path.]

## Độ trễ và phân bố chu kỳ

### Số chu kỳ của lõi

@tab:cycles cho số chu kỳ của một lần suy luận, đo bằng testbench toàn mạng.

Table: tab:cycles Số chu kỳ một lần suy luận ITMN [lõi, mô phỏng]
| Khối | T | Pha Inception | Pha Mamba (+ FIN, MaxPool, GAP/FC) | Tổng |
|---|---|---|---|---|
| B0 (có encoder) | 1.000 | 1.616.017 | 4.572.259 | 6.188.276 |
| B1 | 1.000 | 1.552.015 | 4.572.259 | 6.124.274 |
| B2 | 500 | 776.015 | 2.286.259 | 3.062.274 |
| B3 | 500 | 776.015 | 2.286.259 | 3.062.274 |
| B4 (Inception hai lần nạp; có GAP, FC) | 250 | 1.376.017 (748.013 + 628.004) | 3.071.806 | 4.447.823 |
| **Tổng** | | **6.096.079 (26,6 %)** | **16.788.842 (73,4 %)** | **22.884.921** |

![fig:cycles-blocks](figures/kit/fig_cycles_blocks.png) Số chu kỳ theo khối, tách pha Inception và pha Mamba [lõi, mô phỏng]

Ở 250 MHz, tần số mà lõi đạt định thời, thời gian tính một bản ghi là **91,5 ms**; ở 187,5 MHz, tần số mà board chạy hệ thống SoC (mục 4.11.1), là 122,1 ms. Số này chỉ gồm thời gian tính, chưa gồm nạp trọng số cho 11 lần chạy.

**Pha Mamba chiếm 73,4 %** số chu kỳ, dù chỉ chiếm khoảng 58 % số MAC (@tab:mac-share). Hai nguyên nhân: khâu SSM scan mất 15 chu kỳ mỗi kênh trên 16 làn và chiếm khoảng 47 % thời gian mỗi thời điểm (mục 4.5.3), và các phép chiếu của Mamba nằm trong vòng lặp thời gian nên mỗi thời điểm phải đọc lại toàn bộ trọng số (@fig:timeline).

### Thông lượng hiệu dụng

Với khoảng 1,73 GOP mỗi bản ghi (ước lượng, mục 2.2.5), thông lượng hiệu dụng của lõi ở 250 MHz là 1,73 GOP / 91,5 ms ≈ **18,9 GOPS**. Đỉnh lý thuyết là 2 cụm × 16 PE × 2 phép nhân = 64 MAC/chu kỳ, tức 32 GOPS ở 250 MHz; lõi thực hiện trung bình 37,8 MAC mỗi chu kỳ, tức mức sử dụng khoảng 59 %. Tích diện tích – độ trễ (ADP) là 54,6 kLUT × 91,5 ms ≈ 5.000 kLUT·ms, hay 76 DSP × 91,5 ms ≈ 6,96 DSP·s.

### Thời gian nạp dữ liệu và kết quả trên board

Bộ đệm luồng lệnh của một lần suy luận gồm 103.242 word 256 bit (3,30 MB), tức 206.484 nhịp AXI4-Stream 128 bit. [CẦN BỔ SUNG: số chu kỳ từ nhịp đầu tiên của luồng tới khi có logit trong mô phỏng hệ thống và phần nạp không chồng với tính toán; thông lượng AXI DMA đo trên board (@tab:dma).]

Table: tab:dma Thời gian nạp bộ đệm của một lần suy luận
| Cách nạp | Thông lượng | Thời gian nạp | Nguồn số liệu |
|---|---|---|---|
| AXI4-Stream 128 bit, một nhịp mỗi chu kỳ | 4,0 GB/s ở 250 MHz | 0,83 ms (206.484 chu kỳ) | Đỉnh lý thuyết |
| Nguồn AXI4-Stream ngắt quãng 10 % | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] | Mô phỏng hệ thống |
| AXI DMA đọc DDR | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] | Trên board |

Table: tab:board-e2e Một lần suy luận trên board KV260; cột "Kỳ vọng" lấy từ mô phỏng hệ thống
| Đại lượng | Kỳ vọng | Đo trên board |
|---|---|---|
| ID; kiểm tra cửa sổ bộ nhớ | 0x49544D45; 0 sai | [CẦN BỔ SUNG] |
| Logit (Q4.11) | 2207, −2678, −4162, −1612, −998, −3293, −1581, −2669, −2725, −3924, −2347, −2296 | [CẦN BỔ SUNG] |
| Vectơ GAP sai | 0 / 256 | [CẦN BỔ SUNG] |
| RUN_CNT; STRM_ERR | 11; 0 | [CẦN BỔ SUNG] |
| CYC_TOTAL (chu kỳ lõi chạy) | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] |
| Thời gian đầu-cuối đo từ PS | thời gian tính + nạp + phần mềm | [CẦN BỔ SUNG] |

![fig:board-photo](figures/png/fig_board_photo.jpg) Board KV260 (phải) chạy hệ thống SoC; máy tính truy cập notebook demo trên board qua JupyterLab [CẦN BỔ SUNG: ảnh chụp với mô hình rhythm]

## Độ chính xác

### Trên tập kiểm thử rhythm của PTB-XL

Mô hình fixed-point Q4.11 tái hiện chính xác từng bit phép tính của phần cứng; kết quả mô phỏng RTL của toàn mạng khớp từng bit với mô hình này (bản ghi kiểm thử số 0, toàn bộ đầu ra của 5 khối, GAP và 12 logit). Trên toàn bộ 2.098 bản ghi của tập kiểm thử rhythm, mô hình fixed-point đạt macro ROC-AUC 0,8928, so với 0,9243 của mô hình số thực (@tab:auc).

Table: tab:auc Macro ROC-AUC trên tập kiểm thử rhythm của PTB-XL (2.098 bản ghi)
| Mô hình | Macro AUC | Ghi chú |
|---|---|---|
| ITMN + DB loss, bài báo gốc | 97,08 % | Bảng 3 của [@itmn] |
| Số thực, checkpoint của khóa luận | 0,9243 | |
| Fixed-point Q4.11 (phần cứng tính) | 0,8928 | Từng nhãn ở @tab:rhythm |
| **Hệ thống SoC trên board KV260** | **[CẦN BỔ SUNG]** | [CẦN BỔ SUNG: số bản ghi có logit trùng mô hình fixed-point] |

### Phát hiện rung nhĩ

Các bộ phân loại nhịp điệu trên phần cứng (mục 1.2) chỉ phân biệt rung nhĩ với phần còn lại, nên nhóm tính thêm các chỉ số nhị phân của riêng nhãn AFIB từ đầu ra của mô hình fixed-point, ở ngưỡng 0,5 (@tab:afib).

Table: tab:afib Chỉ số nhị phân của nhãn AFIB trên tập kiểm thử rhythm (152 bản ghi dương, 1.946 bản ghi âm), ngưỡng 0,5
| Mô hình | AUC | Độ nhạy | Độ đặc hiệu | Accuracy | F1 |
|---|---|---|---|---|---|
| Số thực (FP32) | 0,9770 | 90,1 % | 98,8 % | 98,1 % | 87,5 % |
| Fixed-point Q4.11 (phần cứng tính) | 0,9765 | 88,8 % | 98,7 % | 97,9 % | 86,3 % |

Lượng tử hóa chỉ giảm AUC của rung nhĩ 0,0005: với mô hình fixed-point, 135 / 152 bản ghi rung nhĩ được phát hiện, 26 / 1.946 bản ghi khác bị báo nhầm, so với 137 và 24 của mô hình số thực. Ngưỡng 0,5 không được tinh chỉnh; ở ngưỡng cân bằng độ nhạy và độ đặc hiệu (0,385), mô hình fixed-point đạt độ nhạy 94,1 % và độ đặc hiệu 97,7 %.

## Công suất và năng lượng

**Ước lượng bằng Vivado** (vectorless, độ tin cậy Medium): lõi (out-of-context, 250 MHz, chỉ PL) 1,917 W. Đây là ước lượng ở tần số định thời của lõi, khi Vivado gán mức hoạt động mặc định cho mọi cổng vào của lõi; năng lượng mỗi lần suy luận lấy từ số đo trên board.

**Đo trên board.** [CẦN BỔ SUNG: công suất SOM đo bằng cảm biến INA260 lúc lõi đứng yên, lúc chạy suy luận liên tục và trong phép đo đối chứng chỉ chạy CPU; phần của PL, DMA và DDR; năng lượng mỗi lần suy luận.]

## So sánh

Phép so sánh theo thông lệ của các bài báo về bộ tăng tốc: lấy số liệu công bố của các công trình khác, đặt cạnh số liệu của đề tài, và dùng các chỉ số chuẩn hóa khi mô hình và tác vụ khác nhau. Phép so sánh công bằng nhất là cùng mô hình trên các nền tảng khác nhau (mục 5.7.1).

### Cùng mô hình trên các nền tảng

@tab:cmp-platform so sánh suy luận một bản ghi (batch 1) của cùng mô hình ITMN rhythm.

Table: tab:cmp-platform Suy luận một bản ghi của cùng mô hình ITMN rhythm trên các nền tảng
| Nền tảng | Định dạng | Độ trễ (ms) | Công suất (W) | Năng lượng (mJ) |
|---|---|---|---|---|
| Intel Core i5-12500H, 8 luồng (1) | FP32 | 223,3 | không đo | không đo |
| GeForce RTX 3050 Laptop (2) | FP32 | 7,17 | 23,3 | 167 |
| Lõi, 250 MHz (3) | Q4.11 | 91,5 (chỉ tính) | 1,917 (Vivado, PL) | 175 |
| **Hệ thống SoC trên board KV260** | **Q4.11** | **[CẦN BỔ SUNG]** | **[CẦN BỔ SUNG]** | **[CẦN BỔ SUNG]** |

Ghi chú: (1) PyTorch; khâu SSM scan dùng bản tham chiếu PyTorch thuần vì kernel CUDA không chạy trên CPU; trung vị của 50 lần chạy. (2) PyTorch eager với kernel CUDA của mamba_ssm; trung vị của 200 lần chạy; công suất board GPU là trung bình theo nvidia-smi trong lúc đo. (3) Mô phỏng RTL và ước lượng công suất của Vivado, chưa gồm nạp trọng số.

### Các bộ phân loại nhịp điệu trên phần cứng

@tab:cmp-rhythm đặt đề tài cạnh các công trình phân loại nhịp điệu ECG trên phần cứng (mục 1.2), với số liệu do từng bài công bố.

Table: tab:cmp-rhythm Các bộ phân loại nhịp điệu ECG trên phần cứng (số liệu công bố của từng bài)
| Công trình | Tác vụ, dữ liệu | Đầu vào | Mô hình | Nền tảng | Tài nguyên | Độ trễ | Công suất | Độ chính xác |
|---|---|---|---|---|---|---|---|---|
| Loroch và cs. [@loroch] | AF / không AF | 2 kênh, 120 s | CNN tách sâu, 7,3 nghìn tham số | Lattice iCE40UP5K | không nêu (thiết bị có 5.280 LUT) | không nêu | 3,81 mW (cả thiết bị) | Độ nhạy / độ đặc hiệu 95,8 / 95,8 % |
| Einhaus và cs. [@einhaus] | AF / nhịp xoang, MIT-BIH AF | 1 đạo trình, 42 s, 125 Hz | CNN nhị phân hóa, tính sẵn vào LUT | Spartan-7 S15 | 2.844 LUT, 871 FF, 0 DSP | 51 µs | 42–65 mW (ước lượng của Vivado) | Accuracy 95,8 %, F1 95,6 % |
| Tianyi và cs. [@tianyi] (1) | AF, MIT-BIH AF | không nêu | 1D-CNN | FPGA của AMD | 8.752 LUT, 77 DSP | 66 µs | không nêu | Accuracy 96,4 %, F1 93,5 % |
| Rawal và cs. [@rawal] (2) | 4 lớp, PhysioNet 2017 | 1 đạo trình, đoạn dài | 1D-CNN đã tỉa | Zynq UltraScale+ (ZCU106) | không nêu | không nêu | 628 mW | Accuracy 86,37 % |
| Ran và cs. [@ran] (2) | 26 loại, đa nhãn | 12 đạo trình | CNN sâu, tỉa kênh, INT8 | FPGA | không nêu | 2,895 s | 2,81 W | F1 0,913 |
| **Đề tài** | **12 nhãn nhịp điệu, PTB-XL** | **12 đạo trình, 10 s, 100 Hz** | **ITMN, 1.625.996 tham số, Q4.11** | **KV260 (XCK26)** | **54.642 LUT, 42.148 FF, 76 DSP, 122 BRAM, 56 URAM (lõi)** | **91,5 ms (lõi, 250 MHz); [CẦN BỔ SUNG: board]** | **1,917 W (Vivado, lõi); [CẦN BỔ SUNG: board]** | **Macro AUC 0,8928; AFIB: AUC 0,9765, độ nhạy / độ đặc hiệu 88,8 / 98,7 %** |

Ghi chú: (1) Theo Bảng IV của [@einhaus]. (2) Theo bài tổng quan [@silva-review].

Các công trình phát hiện rung nhĩ nhỏ và tiết kiệm năng lượng hơn nhiều bậc, nhưng giải bài toán hẹp hơn: một hoặc hai đạo trình, một quyết định nhị phân, và dữ liệu khác nhau (MIT-BIH AF, PhysioNet 2017), nên độ chính xác không so trực tiếp được với các chỉ số trên PTB-XL. Đề tài xử lý cả 12 đạo trình và đưa ra 12 nhãn nhịp điệu cùng lúc; riêng nhãn AFIB đạt độ đặc hiệu 98,7 % và độ nhạy 88,8 % ở ngưỡng 0,5 không tinh chỉnh (94,1 / 97,7 % ở ngưỡng cân bằng). So với Ran và cs., công trình duy nhất cũng phân loại nhiều loại nhịp điệu trên 12 đạo trình, độ trễ tính toán của lõi ngắn hơn khoảng 32 lần.

### Các bộ tăng tốc Mamba

@tab:cmp-mamba đặt đề tài cạnh các bộ tăng tốc Mamba của @tab:rw-intro, với số liệu do từng bài công bố.

Table: tab:cmp-mamba Các bộ tăng tốc Mamba liên quan (số liệu công bố của từng bài)
| Công trình | Nền tảng | Mô hình, tác vụ | Định dạng | Tần số | LUT | DSP | Thông lượng / độ trễ | Công suất |
|---|---|---|---|---|---|---|---|---|
| MARCA [@marca] | ASIC 28 nm, 221,9 mm² | Mamba1 130M–2,8B, LM | không báo cáo | 1 GHz | – | – | chỉ báo cáo tăng tốc so với CPU/GPU | 10,44 W |
| FastMamba [@fastmamba] | VC709 (28 nm) | Mamba2-2,7B, sinh token | W8A8 | 250 MHz | 334,8k | 3.333 | 5,68 token/s | 9,3 W (1) |
| LightMamba [@lightmamba] | VCK190 (7 nm) | Mamba2-2,7B, sinh token | W4A4 | 400 MHz | 107k | 228 | 7,21 token/s | 3,2 W (1) |
| eMamba [@emamba] | ZCU102 (16 nm) | Mamba, đám mây điểm | INT8 | 100 MHz | ≈ 188k (2) | ≈ 297 (2) | 16,4 µs/khung | không báo cáo |
| **Đề tài, lõi** | **KV260 (16 nm)** | **ITMN, nhịp điệu ECG 12 đạo trình** | **Q4.11** | **250 MHz** | **54.642** | **76** | **91,5 ms/bản ghi (chỉ tính)** | **1,917 W (Vivado)** |

Ghi chú: LM là mô hình ngôn ngữ. Mô hình và tác vụ khác nhau nên thông lượng gốc không so trực tiếp được. (1) Suy ra từ hiệu suất năng lượng công bố: FastMamba 0,61 token/(s·W); LightMamba 0,44 J/token, đo trên board. (2) Từ tỉ lệ sử dụng công bố: 68,5 % LUT và 11,8 % DSP của ZCU102.

@tab:cmp-norm dùng các chỉ số chuẩn hóa, chỉ tính cho các bài công bố đủ dữ liệu đầu vào.

Table: tab:cmp-norm Chỉ số chuẩn hóa
| Công trình | GOPS (1) | GOPS/W | GOPS/DSP | GOPS/kLUT | Năng lượng |
|---|---|---|---|---|---|
| FastMamba | 30,7 | 3,3 | 0,009 | 0,092 | 1,64 J/token |
| LightMamba | 38,9 | 12,3 | 0,171 | 0,364 | 0,44 J/token |
| **Đề tài, lõi (2)** | **18,9** | **9,9 (Vivado)** | **0,249** | **0,346** | **175 mJ (Vivado)** |

Ghi chú: (1) Với FastMamba và LightMamba (mô hình ngôn ngữ): số phép tính mỗi token lấy bằng 2 lần số tham số (5,4 GOP/token với Mamba2-2,7B), nhân với thông lượng công bố. Khi sinh token với batch 1, tốc độ bị giới hạn bởi băng thông bộ nhớ, nên đây là lượng công việc thực tế làm được, không phải năng lực tính đỉnh. (2) 1,73 GOP / 91,5 ms thời gian tính ở 250 MHz; LUT và công suất ước lượng của lõi, out-of-context; chưa gồm nạp trọng số.

Tính trên mỗi DSP, lõi đạt 0,249 GOPS/DSP ở 250 MHz, cao hơn LightMamba (0,171 GOPS/DSP ở 400 MHz) dù dùng số 16 bit thay vì W4A4. Số của đề tài là của lõi, chưa gồm hệ thống và phần nạp trọng số; số của LightMamba đo trên board. Kết quả của đề tài cho thấy chạy được trọn mạng ITMN, gồm cả nhánh Inception và nhánh Mamba, trên một FPGA giá thấp; mục tiêu không phải là đạt hiệu năng đỉnh cao nhất.

### Các bộ phân loại ECG mức nhịp trên FPGA

@tab:cmp-ecg so sánh với hai bộ phân loại ECG mức nhịp trên FPGA.

Table: tab:cmp-ecg So sánh với các bộ phân loại ECG mức nhịp trên FPGA
| | MINA [@mina] | ECG-LDC [@ecgldc] | Đề tài |
|---|---|---|---|
| Dữ liệu, đầu vào | MIT-BIH, một nhịp | MIT-BIH, một nhịp | PTB-XL, 12 đạo trình, 10 s |
| Tác vụ | 5 lớp nhịp | 5 lớp nhịp | 12 nhãn nhịp điệu |
| Mô hình | CNN 1-D | Siêu vectơ | Inception + Mamba |
| Số tham số | 6,5k | mô hình 3,86 kB | 1.625.996 |
| Nền tảng, tần số | ZCU102, 250 MHz | Pynq-Z2, 50 MHz (1) | KV260, 250 MHz (lõi) |
| LUT / FF | 24,7k / 11,2k | 5,7k / 4,8k | 54,6k / 42,1k (lõi) |
| BRAM / DSP | 4,5 / 40 | 4 / 0 | 122 (+56 URAM) / 76 |
| Độ trễ | 34,45 µs/nhịp | 23,9 µs/nhịp | 91,5 ms/bản ghi (chỉ tính) |
| Thông lượng | 9,85 GMAC/s (2) | không báo cáo | 9,45 GMAC/s, tức 18,9 GOPS |
| Công suất | 0,83 W | 0,14 W (ước lượng) | 1,917 W (Vivado) |
| Độ chính xác | 99,37 % (accuracy) | 97,18 % (accuracy) | macro ROC-AUC 0,8928 |

Ghi chú: (1) Lõi tăng tốc; cả hệ thống (bộ xử lý và AXI): 8,3k LUT, 4,20 ms/nhịp, 1,71 W. (2) MINA tính một MAC là một phép (mục 5.7.5), nên GOP/s của bài báo tương ứng GMAC/s.

MINA [@mina] và ECG-LDC [@ecgldc] nhỏ và nhanh hơn nhiều tính theo từng nhịp, nhưng giải bài toán đơn giản hơn: một nhịp, một đạo trình, 5 lớp nhịp loại trừ nhau. Đề tài xử lý cả bản ghi 12 đạo trình 10 giây cho 12 nhãn nhịp điệu, với mô hình lớn hơn khoảng 250 lần về số tham số so với MINA [@mina].

### Phần Inception so với MINA

MINA [@mina] là bộ tăng tốc cho một mạng InceptionNet nhỏ (Mini-InceptionNet), nên phần Inception của đề tài được đo riêng để so sánh với MINA. Lõi chạy được riêng pha Inception của một khối (P1 và nhánh Inception), với số thời điểm T đặt lúc chạy. Một nhịp của MINA dài 320 mẫu (159 mẫu trước và 160 mẫu sau đỉnh R), nên phép đo dùng hai độ dài đầu vào L = 250 và L = 320 mẫu.

Mạng được đo là ITMN rhythm bỏ nhánh Mamba: encoder, rồi năm khối ITM với đầu ra khối I = ReLU(BN(Inception(P))), tức @eq:itm với M = 0; MaxPool 2/2 trước B2 và B4. Đầu vào là tín hiệu ECG 12 đạo trình tổng hợp: các sóng P, QRS và T lặp lại ở 72 nhịp/phút, cộng trôi đường nền và nhiễu, theo biên độ của dữ liệu thật. Trọng số là trọng số đã huấn luyện của ITMN rhythm. Mô hình tham chiếu fixed-point (Chương 3) tính đầu vào và golden của từng khối; testbench nạp đầu vào của khối, chạy pha Inception trên RTL rồi so sánh mọi đầu ra: P1, bottleneck và bốn nhánh. @tab:inc-synth cho kết quả.

Table: tab:inc-synth Pha Inception của năm khối trên đầu vào tổng hợp dài L mẫu [lõi, mô phỏng; thời gian ở 250 MHz]
| Khối | Số kênh ra | T (L = 250) | Chu kỳ (L = 250) | T (L = 320) | Chu kỳ (L = 320) |
|---|---|---|---|---|---|
| B0 | 128 | 250 | 388.015 | 320 | 496.655 |
| B1 | 128 | 250 | 388.015 | 320 | 496.655 |
| B2 | 128 | 125 | 195.567 | 160 | 248.335 |
| B3 | 128 | 125 | 195.567 | 160 | 248.335 |
| B4 | 256 | 62 | 341.265 | 80 | 440.337 |
| **Tổng** | | | **1.508.429 (6,03 ms)** | | **1.930.317 (7,72 ms)** |
| Số giá trị được so sánh | | | 251.712, khớp từng bit | | 322.560, khớp từng bit |

Phép đo gồm P1 và nhánh Inception của năm khối, phần chiếm gần hết khối lượng tính của mạng này (90,97 triệu MAC ở L = 250). Encoder, BN–ReLU ở đầu ra khối, MaxPool 2/2 và GAP/FC không được tính. Số chu kỳ tăng tuyến tính theo độ dài đầu vào: khoảng 6.033 chu kỳ mỗi mẫu ở cả hai độ dài. @tab:cmp-mina so sánh với MINA.

Table: tab:cmp-mina Phần Inception của đề tài so với MINA
| | MINA [@mina] | Đề tài, L = 250 | Đề tài, L = 320 |
|---|---|---|---|
| Mạng | Mini-InceptionNet (CNN 1-D) | Phần Inception của ITMN rhythm (5 khối) | Phần Inception của ITMN rhythm (5 khối) |
| Đầu vào | 1 đạo trình × 320 mẫu (một nhịp MIT-BIH, 360 Hz) | 128 kênh × 250 mẫu (sau encoder; ECG tổng hợp, 100 Hz) | 128 kênh × 320 mẫu |
| Số tham số | 6.457 | 713.472 | 713.472 |
| Khối lượng tính | 0,32 triệu MAC (1) | 90,97 triệu MAC | 116,65 triệu MAC |
| Định dạng | Fixed-point 16 bit | Q4.11 (16 bit) | Q4.11 (16 bit) |
| Nền tảng, tần số | ZCU102, 250 MHz | XCK26, 250 MHz (2) | XCK26, 250 MHz (2) |
| LUT / FF | 24.685 / 11.180 | 54.642 / 42.148 (cả lõi) | 54.642 / 42.148 (cả lõi) |
| BRAM / DSP | 4,5 / 40 | 122 (+56 URAM) / 76 (cả lõi) | 122 (+56 URAM) / 76 (cả lõi) |
| Thời gian | 34,45 µs | 6,03 ms | 7,72 ms |
| MAC mỗi chu kỳ | 39,4 | 60,3 | 60,4 |
| Thông lượng | 9,85 GMAC/s (1) | 15,08 GMAC/s | 15,11 GMAC/s |
| Mức sử dụng bộ nhân | gần 100 % (3) | 94,2 % | 94,4 % |
| GMAC/s mỗi DSP | 0,246 | 0,198 | 0,199 |
| GMAC/s mỗi nghìn LUT | 0,399 | 0,276 | 0,276 |
| Công suất | 0,83 W | 1,917 W (Vivado, cả lõi) | 1,917 W (Vivado, cả lõi) |

Ghi chú: (1) MINA tính một MAC là một phép: bảng chu kỳ của bài báo cho số phép của mỗi lớp bằng N × Y × K × J và số chu kỳ xấp xỉ số phép chia cho 40 PE; GOP/s của bài báo vì vậy tương ứng GMAC/s ở đây. (2) Mô phỏng RTL, mọi đầu ra khớp từng bit; tài nguyên và công suất (ước lượng của Vivado) là của cả lõi, vì pha Inception và pha Mamba dùng chung mảng PE và bộ nhớ nên không tách được phần riêng của Inception. (3) Theo bài báo.

Nhận xét:

- **Khối lượng tính khác nhau nhiều.** Ở L = 250, phần Inception của đề tài cần khoảng 284 lần số MAC và 110 lần số tham số của MINA; thời gian dài hơn khoảng 175 lần (6,03 ms so với 34,45 µs).
- **Thông lượng.** Cùng tần số 250 MHz, lõi thực hiện khoảng 60 MAC mỗi chu kỳ, gấp khoảng 1,53 lần MINA (39,4), với 94 % số bộ nhân của mảng PE (64 phép nhân mỗi chu kỳ) được dùng; thông lượng 15,1 GMAC/s so với 9,85 GMAC/s. Các tích chập dài k = 9/19/39 được ánh xạ thành tích vô hướng (mục 4.6.2); đó là lý do mức sử dụng bộ nhân đạt 94 %.
- **Hiệu quả trên tài nguyên.** Tính trên mỗi DSP hay mỗi nghìn LUT, MINA cao hơn (0,246 so với 0,198 GMAC/s mỗi DSP). Lõi của đề tài dùng 76 DSP cho 64 bộ nhân của mảng PE và còn chứa bộ nhớ, logic của nhánh Mamba mà pha Inception không dùng; MINA được thiết kế riêng cho một CNN nhỏ, còn lõi của đề tài phải chạy cả hai nhánh của ITMN.

## Kết luận chương

- **Khớp từng bit:** lõi khớp với mô hình fixed-point trong mô phỏng, từ ECG thô tới 12 logit, trên đủ độ dài của cả năm khối. Macro ROC-AUC trên tập kiểm thử rhythm (2.098 bản ghi) của mô hình fixed-point mà lõi tính là 0,8928 (mô hình số thực: 0,9243); riêng rung nhĩ, AUC 0,9765, độ nhạy 88,8 % và độ đặc hiệu 98,7 %. [CẦN BỔ SUNG: kết quả trên board.]
- **Tài nguyên và định thời:** lõi đạt 250 MHz sau routing, out-of-context, với 54.642 LUT, 122 BRAM, 56 URAM và 76 DSP; bộ nhớ là tài nguyên giới hạn.
- **Độ trễ:** lõi chạy 22.884.921 chu kỳ cho một bản ghi, tức 91,5 ms ở 250 MHz; pha Mamba chiếm 73,4 %. [CẦN BỔ SUNG: thời gian đầu-cuối trên board.]
- **Phần Inception so với MINA:** trên đầu vào tổng hợp dài 250 và 320 mẫu, pha Inception của năm khối khớp từng bit và mất 6,03 ms và 7,72 ms ở 250 MHz; lõi thực hiện khoảng 60 MAC mỗi chu kỳ với 94 % bộ nhân được dùng, gấp 1,53 lần MINA, nhưng hiệu quả trên mỗi DSP thấp hơn.
- **So sánh:** các bộ phát hiện rung nhĩ trên FPGA nhỏ hơn nhiều nhưng chỉ dùng một hoặc hai đạo trình cho một quyết định nhị phân; đề tài là bộ tăng tốc chạy trọn một mạng Inception + Mamba cho 12 nhãn nhịp điệu trên 12 đạo trình, và đạt 0,249 GOPS/DSP.
