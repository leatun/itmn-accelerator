#! PHỤ LỤC

# Bảng thanh ghi và bản đồ bộ nhớ của IP

@tab:regs-e2e liệt kê các thanh ghi điều khiển của IP; @tab:phasecfg cho cấu hình của 11 lệnh RUN trong một lần suy luận.

Table: tab:regs-e2e Thanh ghi điều khiển của IP itmn_e2e_axi (cổng AXI4-Lite, base 0x8000_0000)
| Offset | Tên | R/W | Bit | Ý nghĩa |
|---|---|---|---|---|
| 0x00 | CTRL | RW | [0] START | Ghi 1 phát một xung start (bỏ qua nếu đang bận hoặc SOFT_RST); đọc luôn bằng 0 |
| | | | [1] SOFT_RST | 1 = giữ lõi và bộ phân tích luồng trong reset |
| | | | [2] IRQ_EN | 1 = bật ngắt khi xong |
| 0x04 | STATUS | R / W1C | [0] BUSY | 1 từ lúc start tới sườn lên của tín hiệu xong cộng 32 chu kỳ xả |
| | | | [1] DONE | Ghi 1 để xóa |
| | | | [2] DONE_ALL | Tín hiệu xong của lõi (mức, trực tiếp) |
| | | | [3] ERR | Có lỗi truy cập bộ nhớ hoặc lỗi luồng; ghi 1 để xóa cùng các bộ đếm lỗi |
| | | | [4] STRM_IDLE | Bộ phân tích luồng đang chờ header, không còn word treo |
| | | | [11:8] | Trạng thái bộ phân tích luồng |
| 0x08 | T_MAX | RW | [9:0] | Số thời điểm |
| 0x0C | DIMS | RW | [8:0], [24:16] | Số nhóm 16 kênh của d_{model} và d_{inner} |
| 0x10 | MODE | RW | [7:0] DT_RANK; [11:8] số word trạng thái/kênh; [12] có dt_proj; [20:16] số nhóm ra của x_proj | Mặc định 0x0003_1100 |
| 0x14 | CYCLES | R | [31:0] | Số chu kỳ của lần chạy gần nhất |
| 0x18 | REJECT_CNT | R | [31:0] | Word bị bỏ vì ghi lúc lõi đang chạy |
| 0x1C | ID | R | [31:0] | 0x49544D45 ("ITME") |
| 0x20 | PARTIAL_CNT | R | [31:0] | Word bị bỏ vì ghi thiếu byte |
| 0x24 | ADDR_ERR_CNT | R | [31:0] | Truy cập đích không tồn tại hoặc vượt độ sâu |
| 0x28 | PHASE | RW | [0] PHASE_INC; [1] FIN_EN; [2] POOL_OUT; [3] ENC_EN; [4] GAP_EN; [6:5] INC_SPLIT; [24:16] CH_IN | Pha Inception; gộp đầu ra khối; MaxPool đầu ra; encoder; GAP và FC; phần của pha Inception B4 (0 cả pha, 1 P1 đến nhánh 3, 2 nhánh 4); số nhóm kênh vào. Mặc định 0x0004_0000 |
| 0x2C | GAP_INV | RW | [15:0] | round(2^{15}/T) |
| 0x30 | RUN_CNT | R / ghi để xóa | [31:0] | Số lần chạy đã xong |
| 0x34 | CYC_TOTAL | R / ghi để xóa | [31:0] | Tổng chu kỳ BUSY của mọi lần chạy |
| 0x38 | STRM_WORDS | R / ghi để xóa | [31:0] | Số word luồng đã ghi vào bộ nhớ (word đích 6 tính một lần) |
| 0x3C | STRM_ERR | R | [15:0] số lỗi; [19:16] mã lỗi gần nhất | 1 sai hằng kiểm tra hoặc mã lệnh; 2 đích không tồn tại hoặc count = 0; 3 vùng ghi vượt RAM; 4 gói kết thúc giữa bản ghi |

Table: tab:phasecfg Cấu hình của 11 lệnh RUN trong một lần suy luận
| Khối | Pha | T_MAX | DIMS | MODE | PHASE | GAP_INV |
|---|---|---|---|---|---|---|
| B0 | Inception (encoder) | 1.000 | 0x00100008 | 0x00031108 | 0x00080009 | 131 |
| B0 | Mamba | 1.000 | 0x00100008 | 0x00031108 | 0x00080002 | 131 |
| B1 | Inception | 1.000 | 0x00100008 | 0x00031108 | 0x00080001 | 131 |
| B1 | Mamba (MaxPool) | 1.000 | 0x00100008 | 0x00031108 | 0x00080006 | 131 |
| B2 | Inception | 500 | 0x00100008 | 0x00031108 | 0x00080001 | 131 |
| B2 | Mamba | 500 | 0x00100008 | 0x00031108 | 0x00080002 | 131 |
| B3 | Inception | 500 | 0x00100008 | 0x00031108 | 0x00080001 | 131 |
| B3 | Mamba (MaxPool) | 500 | 0x00100008 | 0x00031108 | 0x00080006 | 131 |
| B4 | Inception, lần 1 (P1 đến nhánh 3) | 250 | 0x00200010 | 0x00031110 | 0x00080021 | 131 |
| B4 | Inception, lần 2 (nhánh 4) | 250 | 0x00200010 | 0x00031110 | 0x00080041 | 131 |
| B4 | Mamba (GAP, FC) | 250 | 0x00200010 | 0x00031110 | 0x00080012 | 131 |

Cửa sổ bộ nhớ (base 0xA000_0000, 8 MB) có các đích như @tab:memtargets. Logit nằm ở đích 0, word 16.272, làn 0–11; vectơ GAP ở word 16.256–16.271.

# Tái tạo kết quả

@tab:repro liệt kê lệnh tái tạo các kết quả chính.

Table: tab:repro Lệnh tái tạo các kết quả chính (chạy trong thư mục thiết kế của lõi)
| Kết quả | Lệnh | Kỳ vọng |
|---|---|---|
| Pha Mamba khối 0, mọi bước tại t = 1 | `vsim -c -do "set DBG_T 2; do run_dbg_sim.do"` | 9.297 chu kỳ, 0 sai |
| Như trên, ở kích thước khối 4 | `vsim -c -do "set DBG_T 17; do run_dbg_b4_sim.do"` | 0 sai ở mọi bước |
| Pha Mamba năm khối, 20 thời điểm đầu | `vsim -c -do "set VERIFY_T 20; do run_5block_verify_sim.do"` | Mỗi khối 90.657 chu kỳ (khối 4: 244.113), 0 sai |
| Pha Inception một khối | `vsim -c -do "set ITM_BK 0; set INC_T 60; do run_itm_inc_sim.do"` | 1.552 chu kỳ/t, 6 bước PASS |
| Một khối ITM | `vsim -c -do "set ITM_BK 0; set BLK_T 20; do run_itm_block_sim.do"` | Inception 32.337, Mamba 91.699 chu kỳ |
| Toàn mạng | `vsim -c -do "do run_itm_e2e_sim.do"` | 22.884.921 chu kỳ; logit 2207, −2678, −4162, −1612, −998, −3293, −1581, −2669, −2725, −3924, −2347, −2296 |
| Định thời và tài nguyên | `vivado -mode batch -source run_synth_kv260.tcl` | Xem @tab:resources |
| Mô hình tham chiếu fixed-point | `python itmn_e2e_ref.py` với golden của mô hình rhythm | Mọi mắt xích khớp golden |
| Luồng lệnh của một lần suy luận | `python build_stream.py stream_dump.txt <thư mục ra>` | 103.242 word (3,30 MB); nội dung bộ nhớ tại 11 lệnh RUN trùng mô phỏng toàn mạng |
| Mô phỏng hệ thống, bitstream, board, công suất | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] |

# Khảo sát lượng tử hóa: bảng đầy đủ

@tab:ptq-full cho kết quả mô phỏng Python trên 2.098 bản ghi kiểm thử của tác vụ rhythm; mốc: mọi khâu Q4.11, macro ROC-AUC 0,8928. Mỗi dòng đổi định dạng một khâu (hoặc một tổ hợp), các khâu khác giữ Q4.11.

Table: tab:ptq-full Macro ROC-AUC, TPR, F1-macro và ΔAUC khi đổi định dạng (2.098 bản ghi); khảo sát số bit không tính F1-macro
| Khâu | Định dạng | AUC | TPR | F1-macro | ΔAUC |
|---|---|---|---|---|---|
| Mọi khâu Q4.11 (mốc) | 16 bit, 11 bit phân số | 0,8929 | 0,9173 | 0,4246 | 0 |
| Encoder | 14 bit (±4), 11 bit phân số | 0,8967 | 0,9183 | – | +0,0039 |
| Encoder | 14 bit (±4), 10 bit phân số | 0,8961 | 0,9183 | – | +0,0033 |
| Encoder | 14 bit (±4), 9 bit phân số | 0,8964 | 0,9183 | – | +0,0035 |
| Encoder | 12 bit (±1), 10 bit phân số | 0,7835 | 0,8870 | – | −0,1094 |
| Encoder | 12 bit (±1), 9 bit phân số | 0,7828 | 0,8861 | – | −0,1101 |
| Inception | 14 bit (±4), 11 bit phân số | 0,7316 | 0,8272 | – | −0,1612 |
| Inception | 14 bit (±4), 10 bit phân số | 0,7320 | 0,8277 | – | −0,1609 |
| Inception | 14 bit (±4), 9 bit phân số | 0,7308 | 0,8272 | – | −0,1621 |
| Inception | 12 bit (±1), 10 bit phân số | 0,6045 | 0,8263 | – | −0,2884 |
| Inception | 12 bit (±1), 9 bit phân số | 0,6043 | 0,8263 | – | −0,2886 |
| Đầu ra khối (FIN) | 14 bit (±4), 11 bit phân số | 0,9005 | 0,9178 | – | +0,0077 |
| Đầu ra khối (FIN) | 14 bit (±4), 10 bit phân số | 0,9005 | 0,9178 | – | +0,0076 |
| Đầu ra khối (FIN) | 14 bit (±4), 9 bit phân số | 0,9003 | 0,9178 | – | +0,0074 |
| Đầu ra khối (FIN) | 12 bit (±1), 10 bit phân số | 0,8509 | 0,8787 | – | −0,0420 |
| Đầu ra khối (FIN) | 12 bit (±1), 9 bit phân số | 0,8507 | 0,8782 | – | −0,0422 |
| RMSNorm | 14 bit (±4), 11 bit phân số | 0,8934 | 0,9183 | – | +0,0005 |
| RMSNorm | 14 bit (±4), 10 bit phân số | 0,8934 | 0,9183 | – | +0,0005 |
| RMSNorm | 14 bit (±4), 9 bit phân số | 0,8936 | 0,9187 | – | +0,0007 |
| RMSNorm | 12 bit (±1), 10 bit phân số | 0,9207 | 0,9264 | – | +0,0278 |
| RMSNorm | 12 bit (±1), 9 bit phân số | 0,9208 | 0,9264 | – | +0,0279 |
| in_proj (M1) | 14 bit (±4), 11 bit phân số | 0,9016 | 0,9197 | – | +0,0087 |
| in_proj (M1) | 14 bit (±4), 10 bit phân số | 0,9018 | 0,9197 | – | +0,0089 |
| in_proj (M1) | 14 bit (±4), 9 bit phân số | 0,9016 | 0,9197 | – | +0,0088 |
| in_proj (M1) | 12 bit (±1), 10 bit phân số | 0,8960 | 0,9218 | – | +0,0031 |
| in_proj (M1) | 12 bit (±1), 9 bit phân số | 0,8960 | 0,9218 | – | +0,0032 |
| Tích chập, x_proj, dt_proj (M2, M4, M5) | 14 bit (±4), 11 bit phân số | 0,8926 | 0,9178 | – | −0,0003 |
| Tích chập, x_proj, dt_proj (M2, M4, M5) | 14 bit (±4), 10 bit phân số | 0,8927 | 0,9178 | – | −0,0002 |
| Tích chập, x_proj, dt_proj (M2, M4, M5) | 14 bit (±4), 9 bit phân số | 0,8927 | 0,9187 | – | −0,0002 |
| Tích chập, x_proj, dt_proj (M2, M4, M5) | 12 bit (±1), 10 bit phân số | 0,9011 | 0,9216 | – | +0,0082 |
| Tích chập, x_proj, dt_proj (M2, M4, M5) | 12 bit (±1), 9 bit phân số | 0,9009 | 0,9216 | – | +0,0080 |
| Khâu SSM scan (M6) | 14 bit (±4), 11 bit phân số | 0,8924 | 0,9183 | – | −0,0005 |
| Khâu SSM scan (M6) | 14 bit (±4), 10 bit phân số | 0,8926 | 0,9173 | – | −0,0003 |
| Khâu SSM scan (M6) | 14 bit (±4), 9 bit phân số | 0,8929 | 0,9173 | – | +0,0001 |
| Khâu SSM scan (M6) | 12 bit (±1), 10 bit phân số | 0,8916 | 0,9197 | – | −0,0013 |
| Khâu SSM scan (M6) | 12 bit (±1), 9 bit phân số | 0,8922 | 0,9197 | – | −0,0007 |
| out_proj (M8) | 14 bit (±4), 11 bit phân số | 0,8965 | 0,9168 | – | +0,0036 |
| out_proj (M8) | 14 bit (±4), 10 bit phân số | 0,8965 | 0,9168 | – | +0,0036 |
| out_proj (M8) | 14 bit (±4), 9 bit phân số | 0,8966 | 0,9168 | – | +0,0038 |
| out_proj (M8) | 12 bit (±1), 10 bit phân số | 0,9220 | 0,9249 | – | +0,0292 |
| out_proj (M8) | 12 bit (±1), 9 bit phân số | 0,9221 | 0,9249 | – | +0,0293 |
| RMSNorm | INT8 | 0,8933 | 0,9178 | 0,4256 | +0,0005 |
| RMSNorm | INT4 | 0,8946 | 0,9168 | 0,4063 | +0,0017 |
| RMSNorm | INT4 + Hadamard | 0,8989 | 0,9159 | 0,4032 | +0,0060 |
| RMSNorm | FP8 E4M3 | 0,8935 | 0,9183 | 0,4269 | +0,0006 |
| in_proj (M1) | INT8 | 0,8934 | 0,9183 | 0,4278 | +0,0005 |
| in_proj (M1) | INT4 | 0,8920 | 0,9197 | 0,4088 | −0,0009 |
| in_proj (M1) | INT4 + Hadamard | 0,9014 | 0,9178 | 0,4030 | +0,0086 |
| in_proj (M1) | FP8 E4M3 | 0,8919 | 0,9173 | 0,4270 | −0,0010 |
| Tích chập (M2) | INT8 | 0,8930 | 0,9183 | 0,4265 | +0,0002 |
| Tích chập (M2) | INT4 | 0,8973 | 0,9178 | 0,4265 | +0,0044 |
| Tích chập (M2) | INT4 + Hadamard | 0,8960 | 0,9183 | 0,4263 | +0,0031 |
| Tích chập (M2) | FP8 E4M3 | 0,8917 | 0,9178 | 0,4262 | −0,0011 |
| x_proj (M4) | INT8 | 0,8928 | 0,9183 | 0,4259 | −0,0001 |
| x_proj (M4) | INT4 | 0,8929 | 0,9183 | 0,4259 | 0,0000 |
| x_proj (M4) | INT4 + Hadamard | 0,8938 | 0,9178 | 0,4252 | +0,0010 |
| x_proj (M4) | FP8 E4M3 | 0,8926 | 0,9173 | 0,4250 | −0,0003 |
| dt_proj (M5) | INT8 | 0,8928 | 0,9183 | 0,4265 | −0,0001 |
| dt_proj (M5) | INT4 | 0,8925 | 0,9178 | 0,4318 | −0,0004 |
| dt_proj (M5) | INT4 + Hadamard | 0,8927 | 0,9183 | 0,4328 | −0,0002 |
| dt_proj (M5) | FP8 E4M3 | 0,8926 | 0,9183 | 0,4328 | −0,0003 |
| Khâu SSM scan (M6) | INT8 | 0,8928 | 0,9178 | 0,4256 | 0,0000 |
| Khâu SSM scan (M6) | INT4 | 0,6647 | 0,0934 | 0,0610 | −0,2281 |
| Khâu SSM scan (M6) | INT4 + Hadamard | 0,5564 | 0,3103 | 0,0647 | −0,3365 |
| Khâu SSM scan (M6) | FP8 E4M3 | 0,8942 | 0,9183 | 0,4319 | +0,0013 |
| out_proj (M8) | INT8 | 0,8930 | 0,9173 | 0,4246 | +0,0001 |
| out_proj (M8) | INT4 | 0,8870 | 0,9168 | 0,4256 | −0,0059 |
| out_proj (M8) | INT4 + Hadamard | 0,8955 | 0,9178 | 0,4342 | +0,0026 |
| out_proj (M8) | FP8 E4M3 | 0,8931 | 0,9178 | 0,4251 | +0,0002 |
| Cả bảy khâu trên, cùng lúc | INT8 | 0,8937 | 0,9178 | 0,4245 | +0,0008 |
| Cả bảy khâu trên, cùng lúc | INT4 | 0,7066 | 0,1337 | 0,0794 | −0,1863 |
| Cả bảy khâu trên, cùng lúc | INT4 + Hadamard | 0,5266 | 0,3439 | 0,0677 | −0,3662 |
| Cả bảy khâu trên, cùng lúc | FP8 E4M3 | 0,8896 | 0,9168 | 0,4255 | −0,0033 |
