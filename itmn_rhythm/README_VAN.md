# Gói chạy board cho lõi rhythm (09/12/2026)

Lõi `itmn_rhythm` đã xong phần mô phỏng và tổng hợp. Gói này có đủ những gì cần để ghép lõi mới vào hệ thống SoC của Văn và chạy trên KV260. Mọi số liệu board/SoC trong khóa luận hiện đang để `[CẦN BỔ SUNG]` và chờ kết quả từ gói này.

## Trạng thái lõi (RTL commit `ac1cec1`, repo DoAn1)

- Mô phỏng toàn mạng (ECG thô → 5 khối → GAP → FC): khớp từng bit với golden, 0/352.000 lỗi ở đầu ra các khối, 0/256 ở GAP, 0/12 ở logit.
- Tổng 22.884.921 chu kỳ tính toán = 91,5 ms ở 250 MHz, **122,1 ms ở 187,5 MHz** (chưa tính thời gian nạp).
- Tổng hợp out-of-context ở 4,0 ns: WNS +0,031 ns, WHS +0,029 ns. LUT 54.642 (46,7 %), FF 42.148, **BRAM 122/144 (84,7 %)**, **URAM 56/64 (87,5 %)**, DSP 76.

## Nội dung

| Thư mục / tệp | Nội dung |
|---|---|
| `rtl/src/{common,mamba,top}` | RTL lõi; top là `Mamba_Top` như itmn_e2e |
| `rtl/luts/` | 4 bảng tra (`exp_lut.txt`, `silu_lut.txt`, `softplus_lut.txt`, `rsqrt_q97.txt`). RTL đọc chúng bằng `$readmemh({`GOLDEN_ROOT, "/..."})`: khi tổng hợp đặt define `GOLDEN_ROOT` trỏ tới thư mục này (giống cách đã làm với itmn_e2e) |
| `stream/stream.bin` | Luồng lệnh của một lần suy luận cho bản ghi 0: 103.242 word 256 bit = 3,30 MB (110 header WRITE, 11 header RUN, 103.121 word dữ liệu) |
| `stream/stream_index.json` | Vị trí của 1.000 word ECG thô trong luồng (word 1, ngay sau header đầu tiên), cấu hình 11 lệnh RUN, kích thước từng pha |
| `stream/tb_STREAM_DUMP.v`, `make_dump_tb.py`, `stream_dump.txt`, `build_stream.py` | Cách tạo luồng: testbench toàn mạng của lõi được chạy với các tác vụ nạp giữ nguyên, in ra mọi lần ghi DMA và mọi lệnh start; `build_stream.py` đóng gói thành luồng và tự kiểm tra rằng nội dung bộ nhớ tại mỗi lệnh RUN trùng với lần mô phỏng khớp từng bit |
| `board_testset/` | 2.098 bản ghi kiểm thử rhythm: `inputs_q411.bin` (int16 LE, 2098 × 12 × 1000, giống bộ super-diag cũ), `logits_int.csv` (12 logit kỳ vọng mỗi bản ghi), `labels.csv`, `summary.txt`, script tạo |
| `board/run_rhythm_board.py` | Vòng lặp tham khảo trên PS (PYNQ): thay ECG trong bộ đệm, một lần DMA, chờ RUN_CNT = 11, đọc 12 logit, so với `logits_int.csv`. **Chưa chạy trên board**: ghép vào `itmn_e2e_pynq.py` của Văn |

Định dạng luồng giữ nguyên như hệ thống itmn_e2e (header WRITE/RUN 256 bit, hằng kiểm tra 0xA5, đích 6 = cả hai RAM trọng số; mỗi word lưu 32 byte little-endian, nhịp 128 bit thấp trước). Nếu bộ đóng gói của Văn khác chi tiết nào, báo Tuấn để sửa `build_stream.py`.

## Lớp bọc AXI cần sửa so với itmn_e2e

1. **Cổng mới `INC_SPLIT[1:0]`** của `Mamba_Top` (pha Inception của B4 chạy hai lần vì trọng số nhánh 4 không vừa cùng lúc với các nhánh khác). Đề xuất đặt ở **PHASE[6:5]** (hai bit đang trống); `stream.bin` đã mã hóa như vậy: 0 = cả pha, 1 = P1 đến nhánh 3, 2 = chỉ nhánh 4. Chốt giá trị này khi lõi bắt đầu chạy, như các trường khác của PHASE.
2. **Độ sâu bộ nhớ** dùng để kiểm tra "vùng ghi vượt RAM" và lỗi địa chỉ: RAM chính 20.256 word (cũ 12.128), RAM trọng số 16.384 (cũ 8.192), RAM hằng 256 (cũ 128). Chỉ số word trong cửa sổ bộ nhớ vẫn là bit [19:5], đủ cho 20.256.
3. **11 lệnh RUN** mỗi lần suy luận (cũ 10): chờ RUN_CNT = 11.
4. **Logit** ở đích 0, word **16.272**, làn 0–11 (12 logit); GAP ở word 16.256–16.271.
5. Bộ đệm DMA **3,30 MB** (cũ 0,912 MB).
6. Tài nguyên: lõi đã dùng 122/144 BRAM và 56/64 URAM. FIFO của AXI DMA, interconnect và lớp bọc nên dùng LUTRAM hoặc độ sâu nhỏ; nếu thiếu BRAM khi implement, báo Tuấn (có thể chuyển một phần RAM trọng số sang URAM).

Các cổng khác của `Mamba_Top` và độ rộng bus (DMA 256 bit, địa chỉ 15 bit) giữ nguyên.

## Kết quả kỳ vọng

- Bản ghi 0: 12 logit = `2207 -2678 -4162 -1612 -998 -3293 -1581 -2669 -2725 -3924 -2347 -2296`.
- Cả 2.098 bản ghi: 2.098/2.098 khớp từng bit với `logits_int.csv`; macro AUC của logit = 0,8928 (AFIB 0,9765).
- Chu kỳ tính của từng lệnh RUN trong mô phỏng lõi (thanh ghi CYCLES; số đo trên hệ thống có thể chênh vài chục chu kỳ do phần xả):

| Lệnh | Pha | Chu kỳ |
|---|---|---|
| 1, 2 | B0 Inception, Mamba | 1.616.017; 4.572.259 |
| 3, 4 | B1 Inception, Mamba | 1.552.015; 4.572.259 |
| 5, 6 | B2 Inception, Mamba | 776.015; 2.286.259 |
| 7, 8 | B3 Inception, Mamba | 776.015; 2.286.259 |
| 9, 10, 11 | B4 Inception lần 1, lần 2, Mamba | 748.013; 628.004; 3.071.806 |
| | **Tổng (CYC_TOTAL)** | **22.884.921** |

## Cần Văn gửi lại (điền vào khóa luận)

1. **Hệ thống**: tần số đạt định thời (ràng buộc 200 MHz), WNS/WHS, critical path; tài nguyên sau routing theo phân cấp (lõi, lớp bọc, AXI DMA, AXI Interconnect). → ch5 bảng tài nguyên hệ thống, ch6.
2. **Mô phỏng hệ thống** (nếu có testbench mức hệ thống): số chu kỳ từ nhịp đầu tiên của luồng tới khi có logit; phần nạp không chồng với tính toán. → ch5 mục thời gian nạp.
3. **Board**: số bản ghi khớp từng bit / 2.098; thời gian đầu-cuối mỗi bản ghi (trung vị, min, max) và pl_clk0 thực tế; RUN_CNT, STRM_ERR; thông lượng AXI DMA. → ch5 các bảng board, ch1, ch6, tóm tắt.
4. **Công suất** (cùng cách đo cũ với INA260): lõi đứng yên, chạy suy luận liên tục, đối chứng chỉ CPU; năng lượng mỗi lần suy luận. Thêm thời gian chạy mô hình trên CPU ARM để so sánh.
5. **Demo**: bản ghi kiểm thử số **41** (chỉ có nhãn AFIB; mô hình fixed-point đúng cả 12 nhãn), bố cục cột Software / Hardware như góp ý lần trước; ảnh chụp board đang chạy (khóa luận đã ghi số 41 ở ch4).
6. Thư mục `soc/` đã sửa (block design, Tcl, lớp bọc, script PYNQ), bitstream/.hwh dùng để đo.
