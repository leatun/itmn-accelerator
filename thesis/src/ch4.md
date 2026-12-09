# Thiết kế bộ tăng tốc ITMN và hệ thống SoC

Chương này trình bày bộ tăng tốc chạy toàn bộ mạng ITMN của tác vụ rhythm trên PL, từ 12 × 1.000 mẫu ECG thô tới 12 logit, và hệ thống SoC tích hợp bộ tăng tốc này trên board Kria KV260. Các mục 4.1–4.6 mô tả kiến trúc lõi; mục 4.7 trình bày các bước tối ưu đã dẫn tới thiết kế này; các mục 4.8–4.11 trình bày hệ thống SoC: IP bọc AXI, khối AXI DMA, Block Design, phần mềm Python trên Kria-PYNQ và ứng dụng demo. Các số chu kỳ trong chương này được đo bằng mô phỏng RTL.

## Kiến trúc tổng thể

### Yêu cầu thiết kế

Từ phân tích ở Chương 2 và Chương 3, bộ tăng tốc phải đáp ứng các yêu cầu sau.

1. **Chạy trọn mạng trên chip.** Phần tích chập chiếm khoảng 42 % số MAC (@tab:mac-share). Nếu giao phần này cho ARM, mỗi khối phải chuyển dữ liệu qua lại giữa PS và PL. Vì vậy, encoder, năm khối ITM, MaxPool, GAP và FC đều được đưa lên PL; dữ liệu trung gian giữa các khối được giữ trong bộ nhớ trên chip.
2. **Một mảng tính toán dùng chung cho mọi loại tầng.** Phép chiếu và tích chập đều quy về **tích vô hướng** giữa một hàng trọng số và một đoạn đầu vào; khâu SSM scan cần phép nhân theo phần tử và phép cộng dồn 16 phần tử. Thiết kế dùng **một mảng 16 làn** có các chế độ phép toán chọn được.
3. **Mức song song phù hợp với XCK26.** Mạng nhỏ (d_{model} = 128, khối cuối 256). Thiết kế dùng **hai cụm giống nhau** chạy song song, tăng gần gấp đôi thông lượng trong khi vectơ dữ liệu vẫn chỉ rộng 256 bit (16 × 16 bit); số cụm được chọn bằng khảo sát ở mục 4.1.4.
4. **Giữ nguyên phép toán của mô hình:** phần cứng tính đúng như mô hình tham chiếu fixed-point Q4.11 (Chương 3).
5. **Tần số cao:** mục tiêu 250 MHz (chu kỳ 4 ns), cần pipeline sâu trong PE và register ở mọi cổng đọc bộ nhớ.

### Hai cụm và đường dữ liệu

@fig:datapath là đường dữ liệu của lõi. Thiết kế gồm **hai cụm** (cluster) giống hệt nhau. Mỗi cụm có:

- Một **bộ điều khiển cụm** (`Mamba_Cluster`): máy trạng thái điều khiển mọi bước của cả hai pha, sinh địa chỉ bộ nhớ và lệnh cho mảng xử lý.
- Một **mảng xử lý 16 làn** (`M_Cluster`) với bộ nhớ trạng thái SSM, cây cộng 16 làn (`Reduce16Wide`) và bảng tra hàm phi tuyến (`LUT_Bank`).
- Một **hệ thống bộ nhớ riêng** (`Memory_Cluster`): RAM chính, RAM trọng số, RAM hằng và hàng đợi ghi mirror.

![fig:datapath](figures/kit/datapath.png) Đường dữ liệu của lõi: hai cụm, mỗi cụm có multiplexer và register toán hạng, mảng 16 PE (mỗi làn hai DSP, bộ cộng và accumulator), bộ nhớ trạng thái, cây cộng, bảng tra, khối FIN/MaxPool/GAP và multiplexer ghi; ghi mirror giữa hai RAM chính; điểm đồng bộ sau mỗi bước; cổng DMA 256 bit; phía dưới là chuỗi bước của pha Mamba và pha Inception

Mỗi cụm có bộ nhớ riêng để mảng xử lý đọc được một vectơ 256 bit mỗi chu kỳ từ RAM của chính nó, không tranh chấp cổng đọc. Đổi lại, dữ liệu mà cụm này tính ra và cụm kia cần đọc phải được **ghi mirror** (mirror write): mỗi lần một cụm ghi vào **vùng dùng chung** của RAM chính, khối cấp cao nhất của lõi ghi đồng thời giá trị đó vào RAM chính của cụm kia. Vùng dùng chung gồm các địa chỉ nhỏ hơn 64 (vectơ mà bước sau đọc toàn bộ kênh, như đầu ra RMSNorm, x_proj, SiLU) và các địa chỉ từ 256 trở lên (dữ liệu của khối). Các địa chỉ [64, 256) là vùng nháp riêng của mỗi cụm (Δ, z, bộ đệm vòng của tích chập nhân quả) và không cần ghi mirror.

Hai cụm chạy cùng một chuỗi bước. Cụm làm xong bước hiện tại thì chờ ở **điểm đồng bộ** (barrier) cho tới khi cụm kia cũng xong, rồi cả hai cùng sang bước tiếp theo. Điểm đồng bộ bảo đảm mọi giá trị mà bước sau đọc đã được ghi xong, kể cả các lần ghi mirror.

**Cổng nạp dữ liệu** (cổng DMA của lõi) rộng 256 bit. Host ghi vào lõi qua bốn đích: 0 (RAM chính của cả hai cụm), 2 (RAM trọng số cụm 0), 3 (RAM hằng của cả hai cụm) và 4 (RAM trọng số cụm 1); và đọc qua các đích 0/5 (RAM chính cụm 0/1), 2, 3, 4. Các thông số của khối (T, số nhóm kênh, dt_rank) và các cờ pha (Inception hay Mamba, có encoder, có gộp đầu ra khối, có MaxPool, có GAP và FC) được đưa vào qua các cổng cấu hình và giữ nguyên trong suốt một pha.

### Chia việc giữa hai cụm

Hai cụm chia việc theo hai cách tùy loại bước (@fig:split).

- **Chia theo nhóm kênh đầu ra (pha Mamba):** cụm 0 tính các nhóm 16 kênh chẵn, cụm 1 tính các nhóm lẻ. Mỗi cụm chỉ giữ trọng số của các nhóm mình tính, nên RAM trọng số chỉ cần chứa một nửa các ma trận lớn (in_proj, out_proj); các ma trận nhỏ được lưu ở cả hai cụm.
- **Chia theo thời điểm (pha Inception):** cụm 0 tính các thời điểm chẵn, cụm 1 tính các thời điểm lẻ, mỗi cụm tính mọi nhóm kênh của thời điểm mình. Ở pha Inception, các thời điểm độc lập nhau, nên hai cụm không phải chờ nhau trong cả một bước dài như tích chập k = 39. Đổi lại, cả hai cụm phải giữ toàn bộ trọng số Inception.

![fig:split](figures/kit/fig_split.png) Hai cách chia việc giữa hai cụm: theo nhóm kênh đầu ra chẵn/lẻ (pha Mamba) và theo thời điểm chẵn/lẻ (pha Inception)

### Chọn số cụm và số DSP mỗi PE

Số cụm và số DSP mỗi PE được chọn bằng một khảo sát không gian thiết kế trên đường dữ liệu Mamba, phần chiếm phần lớn số chu kỳ của thiết kế cuối (mục 5.4). Khảo sát được thực hiện ở kích thước d_{model} = 64 (B4: 128), trước khi lõi được mở rộng cho mô hình rhythm; tỉ lệ giữa các cấu hình không phụ thuộc kích thước vì mọi bước đều chia theo nhóm 16 kênh. Ba cấu hình trong @tab:dse dùng cùng bộ điều khiển và cùng cách chia việc, chỉ khác số cụm và số phép nhân mỗi PE. Số chu kỳ đo bằng mô phỏng RTL năm khối (T = 1.000, 1.000, 500, 500 và 250); tài nguyên lấy từ hiện thực ở 100 MHz trên thiết bị xczu7ev, cùng họ Zynq UltraScale+ với XCK26.

Table: tab:dse Khảo sát số cụm và số DSP mỗi PE trên đường dữ liệu Mamba ở d_{model} = 64 (số chu kỳ: mô phỏng RTL năm khối; tài nguyên: hiện thực ở 100 MHz trên xczu7ev)
| Cấu hình | Số chu kỳ | Tăng tốc | LUT | DSP | BRAM / URAM |
|---|---|---|---|---|---|
| 1 cụm, 1 DSP mỗi PE | 16.332.804 | 1,00× | 13.097 | 35 | 57 / 12 |
| 2 cụm, 1 DSP mỗi PE | 9.150.804 | 1,78× | 21.854 | 69 | 85,5 / 24 |
| **2 cụm, 2 DSP mỗi PE (chọn)** | **6.677.304** | **2,45×** | 27.706 (1) | 99 (1) | 85,5 / 24 (1) |

Ghi chú: (1) Tài nguyên của bản hiện thực có cùng đường dữ liệu hai cụm, hai DSP mỗi PE nhưng bộ điều khiển khác; bản có bộ điều khiển giống hai dòng trên chỉ được mô phỏng. Bản một cụm, hai DSP mỗi PE dùng bộ điều khiển khác nên không đưa vào so sánh.

Nhận xét:

- **Tốc độ tăng gần tuyến tính theo số cụm.** So với một cụm, hai cụm nhanh hơn 1,78 lần, với số LUT gấp 1,67 lần và số DSP gấp 1,97 lần; tích LUT × chu kỳ giảm khoảng 7 %. Lý do là việc chia dữ liệu không tạo phụ thuộc giữa hai cụm: ở khâu SSM scan, các kênh độc lập nhau; ở tích chập Inception, các thời điểm độc lập nhau (mục 4.1.3). Hai cụm vì vậy hầu như không phải chờ nhau.
- **DSP thứ hai mỗi PE** cho phép PE nhân hai cặp số mỗi chu kỳ (chế độ MAC2, mục 4.2), giảm thêm 27 % số chu kỳ, đổi lại tăng 27 % LUT và 43 % DSP. XCK26 có 1.248 DSP nên DSP không phải tài nguyên giới hạn.
- **Bộ nhớ giới hạn số cụm ở mức hai.** Ở kích thước rhythm, mỗi cụm có RAM trọng số riêng 16.384 × 256 bit (57 BRAM và 8 URAM) và RAM chính trong 20 URAM. RAM trọng số không nhỏ đi khi thêm cụm, vì ở pha Inception mỗi cụm phải giữ toàn bộ trọng số Inception của khối đang chạy. Lõi cuối dùng 122 / 144 BRAM và 56 / 64 URAM (mục 5.3); bốn cụm cần 112 URAM, vượt 64 URAM của XCK26. Thêm cụm cũng làm tăng số lần ghi mirror, vì mỗi lần ghi vào vùng dùng chung phải chép sang mọi cụm khác.

Hai cụm, mỗi PE hai DSP, vì vậy là cấu hình nhanh nhất mà vẫn vừa với bộ nhớ của XCK26.

## Phần tử xử lý

Mỗi làn của mảng là một **phần tử xử lý** (processing element – PE, `Mamba_PE`) tính toán trên số Q4.11 (@fig:pe). PE có bốn toán hạng 16 bit (W1, H, W2, X), dùng **hai khối DSP48E2** cho hai phép nhân song song và cộng dồn vào accumulator 40 bit. PE có năm chế độ (@tab:pe-modes).

Table: tab:pe-modes Các chế độ phép toán của PE
| Chế độ | Phép toán trên accumulator | Đầu ra | Dùng cho |
|---|---|---|---|
| MAC | acc ← acc + W1·H | sat_{16}(acc >> 11) | Tích vô hướng, một số hạng mỗi chu kỳ |
| MAC2 | acc ← acc + W1·H + W2·X | sat_{16}(acc >> 11) | Tích vô hướng, hai số hạng mỗi chu kỳ (mọi phép chiếu, tích chập) |
| MUL | acc ← W1·H | sat_{16}(acc >> 11) | Nhân theo phần tử (RMSNorm, cổng, BN của Inception) |
| MUL2 | hai tích độc lập W1·H và W2·X | hai đầu ra sat_{16}(· >> 11) | Δ·A và Δ·B trong khâu SSM scan; h·C song song D·u |
| ADD | W1 + H | sat_{16}(W1 + H) | Cộng bias, cộng có bão hòa |

PE có **5 tầng pipeline**:

- **A:** chốt toán hạng.
- **M:** chốt tích, nằm gọn trong register MREG của DSP.
- **B1:** chọn và cộng hai tích.
- **B2:** cộng vào accumulator 40 bit, đặt ngoài DSP (bằng logic thường) để đường tích lũy không bị ràng buộc bởi vị trí DSP.
- **C:** dịch, bão hòa và xuất kết quả.

Kết quả có sau 5 chu kỳ kể từ khi toán hạng vào PE; bộ điều khiển xếp lịch theo đúng độ trễ này. Tín hiệu xóa (clear) đánh dấu số hạng đầu tiên của một tích vô hướng: accumulator bắt đầu lại từ 0.

![fig:pe](figures/kit/pe.png) Một PE: tầng A, M (hai DSP48E2), B1, B2 (cộng dồn 40 bit trong logic thường), C (dịch, bão hòa); năm chế độ phép toán

## Cụm PE

Mảng xử lý (`M_Cluster`, @fig:cluster) ghép 16 PE nhận chung chế độ phép toán và tín hiệu xóa. Mỗi vectơ toán hạng 256 bit được chia cho 16 làn: làn i nhận các bit [16i + 15 : 16i]. Mảng có thêm ba khối phụ.

**Bộ nhớ trạng thái SSM** (`H_RegFile`) lưu trạng thái ẩn h. Mỗi word 256 bit chứa 16 phần tử trạng thái (d_{state} = 16) của một kênh, nên một kênh vừa đúng một word. Mỗi cụm chỉ giữ kênh của các nhóm mình tính; ở B4 (d_{inner} = 512), mỗi cụm cần 256 word; bộ nhớ là một RAM 512 × 256 bit đặt trong 4 BRAM, vì UltraRAM đã dành hết cho RAM chính và RAM trọng số. Toán hạng H của PE lấy từ bộ nhớ trạng thái (đọc trước ba chu kỳ) hoặc từ bộ điều khiển; trạng thái mới từ đầu ra PE được ghi thẳng về bộ nhớ. Bộ điều khiển xóa trạng thái về 0 trước mỗi khối.

**Cây cộng 16 làn** (`Reduce16Wide`) cộng chính xác 16 giá trị 40 bit, có một tầng register ở giữa. Cây này tính Σ_{n} C_{t}[n]·h_{t}[c, n] của @eq:scan-out và tổng bình phương của RMSNorm.

**Bảng tra hàm phi tuyến** (`LUT_Bank`) có 16 bản sao của mỗi bảng SiLU, softplus và hàm mũ (mỗi làn một cổng đọc riêng), cùng bảng căn nghịch đảo của RMSNorm.

![fig:cluster](figures/kit/cluster.png) Cụm PE: 16 làn dùng chung chế độ phép toán, toán hạng H từ bộ nhớ trạng thái SSM (đọc 3 chu kỳ) hoặc từ ngoài, ghi lại trạng thái, cây cộng Reduce16Wide

## Hệ thống bộ nhớ

Mỗi cụm có ba bộ nhớ, tất cả rộng 256 bit (@tab:mem, @fig:memory).

Table: tab:mem Bộ nhớ của một cụm
| Bộ nhớ | Tài nguyên | Kích thước | Cổng | Nội dung |
|---|---|---|---|---|
| RAM chính | UltraRAM (20) | 20.256 word × 256 bit | 1 ghi, 1 đọc | Dữ liệu khối, giá trị trung gian, đầu ra |
| RAM trọng số | Block RAM (57) + UltraRAM (8) | 16.384 word × 256 bit: [0, 8.192) BRAM, [8.192, 16.384) URAM | 2 đọc (cho MAC2) + nạp | Trọng số của pha hiện tại |
| RAM hằng | LUTRAM | 256 word × 256 bit | 1 đọc | Trọng số RMSNorm, bias, D, hệ số BN của Inception, bias của encoder và FC |
| Bộ nhớ trạng thái SSM | Block RAM (4) | 512 word × 256 bit | 1 đọc, 1 ghi | Trạng thái h |
| Hàng đợi ghi mirror | register | 16 mục | | Ghi mirror chờ cổng rảnh |

![fig:memory](figures/kit/memory.png) Hệ thống bộ nhớ của một cụm: RAM chính (URAM) với bộ phân xử ghi và hàng đợi ghi mirror, RAM trọng số (BRAM) hai cổng đọc, RAM hằng (LUTRAM)

**RAM chính** dùng UltraRAM vì là bộ nhớ lớn nhất: feature map 1.000 × 128 kênh của một khối đã chiếm 8.000 word. Để Vivado suy ra (infer) được UltraRAM, cổng A chỉ ghi, cổng B chỉ đọc. Cổng ghi có ba nguồn: chính cụm, ghi mirror từ cụm kia và host. Bộ phân xử ghi ưu tiên theo thứ tự: ghi của chính cụm; ghi mirror đang chờ trong hàng đợi; ghi mirror mới đến; ghi của host. Ghi mirror trùng chu kỳ với ghi của chính cụm được đưa vào hàng đợi 16 mục và ghi vào các chu kỳ sau. Độ sâu 16 vừa đúng bằng đợt ghi liên tiếp dài nhất: là d_{inner}/2 / 16 = 16 word ở bước M3 của B4. Dữ liệu đọc đi qua output register của RAM và thêm một register nữa, dùng được sau 3 chu kỳ.

**RAM trọng số** dùng Block RAM hai cổng để chế độ MAC2 đọc được **hai** word trọng số mỗi chu kỳ (hàng k và k + 1). Host nạp lại RAM này cho mỗi pha của mỗi khối, nên trọng số của hai pha dùng chung các địa chỉ. Trọng số pha Inception của B4 không vừa trong một lần nạp, nên pha này chạy hai lần: lần đầu tính P1, bottleneck và ba nhánh đầu; lần sau nạp riêng trọng số nhánh k = 39 rồi tính nhánh này. Mỗi word chứa trọng số của 16 kênh đầu ra tại một chỉ số đầu vào k, nên đọc một word là có toán hạng cho cả 16 làn.

**Bản đồ RAM chính** (@fig:mainmap). Các vùng được dùng lại theo vòng đời dữ liệu:

- Bốn khe nháp 32 word ([0, 128)) cho giá trị trung gian của một thời điểm ở pha Mamba; khe nháp rộng bằng d_{inner}/16 của B4.
- Bộ đệm vòng 128 word ([128, 256)) giữ bốn thời điểm gần nhất của x cho tích chập nhân quả 4 tap.
- Vùng [256, 8.256): đầu vào của pha Mamba (đầu ra P1), dùng chung với đầu ra pha Mamba.
- Vùng [8.256, 16.256): đầu vào của khối, bị ghi đè dần bởi đầu ra bốn nhánh Inception, rồi đầu ra khối, và trở thành đầu vào của khối sau.
- Vùng [16.256, 20.256): kết quả MaxPool3 và bottleneck, ECG thô của B0, vectơ GAP và 12 logit.

Nhờ dùng lại vùng nhớ, toàn bộ dữ liệu của mạng vừa trong 20.256 word, tức năm hàng UltraRAM mỗi cụm.

![fig:mainmap](figures/kit/fig_mainmap.png) Bản đồ RAM chính (20.256 word × 256 bit)

## Bộ điều khiển

Bộ điều khiển cụm là một máy trạng thái hữu hạn đi lần lượt qua các **bước** (stage) của pha hiện tại; trong mỗi bước, nó lặp qua các nhóm kênh, chỉ số đầu vào và thời điểm.

### Bảng tham số MAC

Mọi bước có dạng tích vô hướng (encoder, P1, bottleneck, bốn nhánh Inception, in_proj, x_proj, out_proj và FC) chạy trên **cùng một chuỗi trạng thái MAC** thay vì mỗi bước một máy trạng thái riêng. Các bước này chỉ khác nhau ở tham số: độ dài tích vô hướng, số nhóm kênh đầu ra, địa chỉ cơ sở của đầu vào, đầu ra và trọng số, bias, padding nếu là tích chập, cách chia theo thời điểm, và bước kế tiếp. Bộ điều khiển giữ các tham số này trong một **bảng tham số MAC**, mỗi bước một hàng. Hàng của bước sau được nạp sẵn trong lúc chờ ở điểm đồng bộ, nên việc giải mã bước không nằm trên critical path. Nhờ vậy, thêm một phép chiếu hay tích chập mới chỉ cần thêm một hàng, không cần thêm trạng thái.

Trong chuỗi MAC, mỗi chu kỳ đọc hai word trọng số (hàng k và k + 1) từ hai cổng RAM trọng số. Hai phần tử đầu vào tương ứng được lấy từ RAM chính và **broadcast** tới cả 16 làn. PE chạy ở chế độ MAC2, nên mỗi chu kỳ xử lý hai số hạng của tích vô hướng cho 16 kênh đầu ra cùng lúc. Địa chỉ được tính trước ba chu kỳ để bù độ trễ đọc RAM.

### Đồng bộ giữa hai cụm

Mỗi cụm báo cho cụm kia khi xong bước hiện tại, và chỉ rời điểm đồng bộ khi cụm kia cũng đã báo xong. Bên trong một bước, các nhóm kênh của cùng một cụm nối tiếp nhau mà không cần đồng bộ. Hai cụm có lượng việc gần bằng nhau ở mỗi bước (cùng số nhóm hoặc cùng số thời điểm), nên thời gian chờ ngắn.

### Trình tự bước của một khối ITM

Mỗi khối chạy hai pha, mỗi pha bắt đầu bằng một lệnh start từ host: **pha Inception** rồi **pha Mamba**; chuỗi bước của hai pha được vẽ ở phần dưới @fig:datapath. @fig:timeline thể hiện phân bố chu kỳ đo được của B0: pha Inception 1.616.017 chu kỳ, pha Mamba 4.572.259 chu kỳ. Trong một thời điểm của pha Mamba (cụm 0, trung bình 17 thời điểm, mỗi bước tính cả thời gian chờ đồng bộ), các bước chiếm: RN 75, M1A 578, M1B 578, M2 146, M3 12, M4 274, M5 174, M6 + M7 2.152 và M8 546 chu kỳ, tổng khoảng 4.535. Khâu SSM scan và cổng chiếm khoảng 47 % thời gian một thời điểm; ba phép chiếu lớn (in_proj x, z và out_proj) chiếm khoảng 37 %.


![fig:timeline](figures/kit/fig_stage_timeline.png) Phân bố chu kỳ của B0: pha Inception và pha Mamba (trên); một thời điểm của pha Mamba chia theo bước (dưới) [mô phỏng]

## Ánh xạ các lớp lên phần cứng

### Encoder, P1, bottleneck và FC

Đây là các tích chập k = 1 (hoặc phép nhân ma trận), chạy trực tiếp trên chuỗi MAC:

- **Encoder** (chỉ ở B0): 12 đạo trình → 128 kênh, BN đã được fuse. Mỗi thời điểm, tín hiệu thô chiếm một word (12 làn dữ liệu, 4 làn bằng 0).
- **P1:** kênh vào → d_{model} kênh, BN đã được fuse; là đầu vào chung của hai nhánh.
- **Bottleneck (BOT)** và nhánh 1 (**B1**, sau MaxPool3): d_{model} → d_{model}/4.
- **FC** (sau B4): 256 → 12, cộng bias, ghi 12 logit vào làn 0–11 của một word.

### Tích chập k = 9/19/39

Một tích chập k tap với C_{in} kênh vào được xem là một tích vô hướng độ dài k·C_{in} (@fig:convmap). Phần tử thứ j ứng với tap ⌊j/C_{in}⌋ và kênh vào j mod C_{in}, nên địa chỉ word đầu vào là (địa chỉ của t − padding) cộng ⌊j/16⌋. Vì vậy, tích chập dùng lại nguyên chuỗi MAC. Các word nằm ngoài vùng dữ liệu của khối (trước t = 0 hoặc sau t = T − 1) được thay bằng 0, đóng vai trò padding. Đầu ra bốn nhánh được ghi thẳng vào bốn phần liên tiếp của mỗi word đầu ra, tức phép **ghép kênh** được thực hiện bằng cách chọn địa chỉ ghi, không tốn chu kỳ.

![fig:convmap](figures/kit/fig_convmap.png) Ánh xạ tích chập k tap lên mảng 16 làn: tích vô hướng độ dài k·C_{in}, mỗi word trọng số chứa 16 kênh đầu ra

### MaxPool3

**MP3** là MaxPool kernel 3, stride 1 trên đầu ra P1. Ở hai biên, giá trị biên được lặp lại, tương đương padding bằng −∞.

### Nhánh Mamba

Pha Mamba xử lý tuần tự từng thời điểm t = 0, …, T − 1. Với mỗi t:

- **RN – RMSNorm.** Mỗi cụm tính tổng bình phương 16 làn bằng cây cộng; trung bình lấy bằng phép dịch; căn nghịch đảo tra bảng; nhân với trọng số chuẩn hóa ở chế độ MUL.
- **M1A, M1B – in_proj x và z.** Hai tích vô hướng độ dài d_{model}, chia theo nhóm. x được ghi vào bộ đệm vòng tại khe t mod 4; z được giữ ở vùng nháp riêng tới bước cổng.
- **M2, M3 – tích chập nhân quả 4 tap, cộng bias, SiLU.** Tích chập đọc bốn khe của bộ đệm vòng; các tap trước t = 0 bằng 0. SiLU được tra bảng trên 16 làn.
- **M4 – x_proj.** Tích vô hướng độ dài d_{inner}, ra Δ thô, B và C. Bước này đọc mọi kênh của u, nên u thuộc vùng dùng chung và được ghi mirror.
- **M5 – dt_proj và softplus.** Tích vô hướng độ dài dt_rank, cộng bias, tra bảng softplus.
- **M6, M7 – khâu SSM scan và cổng**, xen kẽ theo nhóm.
- **M8 – out_proj.** Tích vô hướng độ dài d_{inner}; bước ghi kết quả đồng thời hoàn tất đầu ra khối.

**Khâu SSM scan** được thực hiện lần lượt từng kênh c; 16 làn ứng với 16 phần tử trạng thái n. Với mỗi kênh:

1. Ở chế độ MUL2, tính đồng thời Δ_{t}[c]·A[c, n] và Δ_{t}[c]·B_{t}[n].
2. Tra bảng hàm mũ để có Ā = exp(Δ·A).
3. Cập nhật h ← Ā·h + (Δ·B)·u; h cũ đọc từ bộ nhớ trạng thái, h mới ghi ngược lại.
4. Tính h·C; cây cộng 16 làn cho Σ_{n} C_{t}[n]·h_{t}[c, n], cộng D·u để ra y_{t}[c].

Sau 16 kênh của một nhóm, bước cổng M7 tính y ⊙ SiLU(z) cho cả nhóm, rồi quay lại M6 cho nhóm kế tiếp. Nhờ các tối ưu ở mục 4.7.1, mỗi kênh chỉ mất **15 chu kỳ**.

### Đầu ra khối, MaxPool 2/2 và GAP

Đầu ra khối theo @eq:itm (bước FIN) được tính ngay trong **bước ghi kết quả của out_proj** (M8), không cần bước riêng. Khi kết quả out_proj của nhóm g tại thời điểm t sẵn sàng, bộ điều khiển:

1. Đọc đầu ra Inception tại (t, g) và hệ số BN (scale, shift) của nhóm.
2. Tính BN bằng một phép MUL, cộng shift và lấy ReLU.
3. Cộng với ReLU của kết quả out_proj (có bão hòa).
4. Ghi đè vào vị trí đầu ra Inception, cũng chính là đầu vào của khối sau.

Phần việc thêm này mất khoảng 52 chu kỳ mỗi thời điểm ở B0: pha Mamba của B0 có FIN mất 4.572.259 chu kỳ, so với 4.520.257 chu kỳ của riêng bộ trộn Mamba.

Sau B1 và B3, **MaxPool kernel 2, stride 2** cũng được thực hiện ngay trong bước ghi: ở thời điểm chẵn, kết quả lưu vào ô t; ở thời điểm lẻ, bộ điều khiển đọc lại ô t − 1, lấy giá trị lớn hơn và ghi vào ô t/2.

Ở B4, **GAP** được tích lũy dần trong bước ghi: mỗi cụm cộng đầu ra khối của các nhóm kênh của mình theo t vào register 25 bit mỗi làn. Sau thời điểm cuối, tổng được nhân với hằng ⌊2^{15}/T⌉, dịch phải 15 bit và bão hòa. Cuối cùng, FC chạy trên chuỗi MAC và ghi ra 12 logit.

## Tối ưu hóa

### Pipeline lại khâu SSM scan

Nếu xếp lịch khâu SSM scan tuần tự đơn thuần (phát một phép trên PE, chờ kết quả rồi mới phát phép sau), mỗi phép có độ trễ 5 chu kỳ nên một kênh mất **34 chu kỳ**. Khâu SSM scan được tối ưu qua hai bước, đo trên lõi ở kích thước d_{model} = 64 (@fig:scanopt):

1. **Chuyển phép cộng ra logic thường và gộp bước chốt.** Hai phép cộng cập nhật h_{new} và y_{ssm} được chuyển từ PE (vốn tốn một lượt đi-về 5 chu kỳ) sang logic thường ngay sau PE; việc chốt dA/dB được gộp vào lần phát SSM; việc đọc z cho bước cổng M7 được phát sớm. Khâu SSM scan giảm từ 34 xuống **21 chu kỳ/kênh**; mỗi thời điểm của pha Mamba B0 giảm từ 3.124 xuống 2.282 chu kỳ.
2. **Chồng lấp kênh kế tiếp.** ITMN chỉ có một word trạng thái mỗi kênh, nên trong lúc kênh c đang chờ cây cộng, bộ điều khiển đã phát phép Δ·A, Δ·B của **kênh c + 1** vào khoảng xả của phép tính y. Khâu SSM scan giảm còn **15 chu kỳ/kênh**; mỗi thời điểm còn 1.922 chu kỳ.

![fig:scanopt](figures/kit/fig_scan_opt.png) Tối ưu khâu SSM scan: (a) số chu kỳ mỗi kênh 34 → 21 → 15; (b) số chu kỳ mỗi thời điểm của pha Mamba B0 3.124 → 2.282 → 1.922, ở d_{model} = 64 [mô phỏng]

Ở kích thước đó, mỗi cụm xử lý d_{inner}/2 = 64 kênh mỗi thời điểm, nên giảm 19 chu kỳ/kênh tiết kiệm 64 × 19 = 1.216 chu kỳ mỗi thời điểm, khớp với mức giảm đo được (3.124 → 1.922, tức 1.202) với sai khác khoảng 1 %. Với mô hình rhythm, mỗi cụm xử lý 128 kênh mỗi thời điểm ở B0–B3 (3.000 thời điểm) và 256 kênh ở B4 (250 thời điểm), nên khâu scan 15 chu kỳ/kênh tiết kiệm 19 × (128 × 3.000 + 256 × 250) = 8.512.000 chu kỳ: một lần suy luận mất **22.884.921 chu kỳ** thay vì khoảng 31,4 triệu (**−27 %**).

### Đạt định thời 250 MHz

Sau khi tăng tốc khâu SSM scan và mở rộng lõi cho mô hình rhythm, một số đường tổ hợp vi phạm định thời 4 ns. Ba kỹ thuật được dùng:

- **Register các tín hiệu chỉ phụ thuộc cấu hình.** Các giới hạn padding của tích chập, địa chỉ cơ sở của dt_proj, độ dài và địa chỉ trọng số của các phép MAC (bảng tham số MAC) được tính một lần từ cấu hình khối rồi chốt vào register, thay vì tính tổ hợp ở mỗi chu kỳ. Cấu hình không đổi trong một pha, nên kết quả không đổi. Theo cùng cách, bộ chọn tổng theo làn của GAP cũng được register, và bước ghi kết quả của đầu ra khối (FIN) được tách thành hai chu kỳ.
- **Giảm fanout** của các tín hiệu điều khiển đi tới nhiều làn, bằng thuộc tính `MAX_FANOUT` của Vivado (công cụ tự nhân bản register): giới hạn 50 cho register trạng thái và register bước hiện tại, giới hạn 30 cho các bộ đếm vòng lặp, bộ đếm tap của tích chập và con trỏ ghi của MaxPool3.
- **Thêm một tầng register trên các đường dài do kích thước rhythm tạo ra**, không thêm chu kỳ: t + 1 dùng trong địa chỉ của RMSNorm được tính trước một chu kỳ; RAM trọng số hai nửa (BRAM và URAM) có thêm một tầng đọc riêng cho mỗi nửa trước bộ chọn nửa; địa chỉ cơ sở của các khe trong bộ đệm vòng được register.

**Giảm số UltraRAM.** Nếu vùng MaxPool3 cũng được ghi mirror, RAM chính cần 24.256 word và lõi dùng 64 / 64 URAM, không place được. Kết quả MaxPool3 chỉ được đọc bởi chính cụm tính ra nó (pha Inception chia theo thời điểm), nên vùng này được thu gọn về các thời điểm của cụm và không ghi mirror; RAM chính còn 20.256 word, lõi dùng 56 / 64 URAM, số chu kỳ không đổi.

Lõi đạt WNS +0,031 ns, WHS +0,029 ns ở 250 MHz sau routing (Chương 5).

## Hệ thống SoC

### Trình tự điều khiển từ host

Với mỗi khối, host thực hiện (@fig:hostseq):

1. Nạp trọng số pha Inception vào RAM trọng số của cả hai cụm và các hằng tương ứng; ở B0 nạp thêm ECG thô và trọng số encoder. Phát start với cờ pha Inception (và cờ encoder ở B0). Ở B4, pha Inception gồm hai lần nạp và hai lệnh start (mục 4.4).
2. Khi xong, nạp trọng số pha Mamba (chia nhóm chẵn/lẻ cho hai cụm), các hằng và hệ số BN của Inception; ở B4 nạp thêm FC. Phát start với cờ pha Mamba, cờ FIN, cờ MaxPool (B1, B3) và cờ GAP (B4).
3. Đầu ra khối nằm sẵn ở đúng vùng đầu vào của khối sau, nên host **không** phải đọc ra rồi ghi lại. Sau B4, host đọc một word chứa 12 logit.

Dữ liệu trao đổi giữa host và lõi vì vậy chỉ gồm trọng số, tín hiệu ECG đầu vào (1.000 word) và một word kết quả. Hệ thống SoC dưới đây gói toàn bộ trình tự này, cả 11 lệnh start, vào một lần chuyển DMA.

![fig:hostseq](figures/kit/fig_hostseq.png) Trình tự điều khiển từ host cho mỗi khối: nạp trọng số pha Inception, start, nạp trọng số pha Mamba, start; đọc logit sau khối cuối

### Yêu cầu đối với hệ thống

Một lần suy luận gồm **10 pha** (pha Inception và pha Mamba của năm khối; pha Inception của B4 chạy hai lần, nên có 11 lệnh start), mỗi pha cần trọng số và cấu hình riêng; tổng dữ liệu nạp cho một lần suy luận khoảng 3,30 MB. Nếu PS tự ghi từng word qua MMIO và điều khiển từng pha (nạp, ghi START, chờ DONE rồi mới nạp tiếp), CPU phải tham gia vào mọi lần ghi và mọi bước chuyển pha. Nhóm đặt ra bốn yêu cầu:

1. Dữ liệu đi từ DDR vào lõi bằng **truyền khối (DMA)**, không qua lệnh ghi của CPU.
2. **Một lần chuyển DMA cho cả lần suy luận:** PS chỉ chuẩn bị bộ đệm, khởi động DMA một lần và chờ kết quả.
3. **Không dùng SmartConnect trên đường dữ liệu:** mỗi đường dữ liệu nối thẳng một cổng chủ với một cổng tớ.
4. **Không sửa lõi:** lõi đã được kiểm chứng từng bit, mọi thay đổi chỉ nằm trong lớp bọc.

### Kiến trúc tổng thể

@fig:soc-e2e là hệ thống SoC. Có ba đường nối giữa PS và PL:

- **Đường dữ liệu chính.** Khối AXI DMA của AMD (chế độ đơn giản, chỉ kênh MM2S) đọc bộ đệm trong DDR qua cổng S_AXI_HP0_FPD rộng 128 bit, rồi đẩy dữ liệu ra một luồng AXI4-Stream 128 bit vào IP.
- **Cửa sổ bộ nhớ.** Cổng chủ M_AXI_HPM0_FPD rộng 128 bit nối thẳng tới cổng AXI4 của IP. PS dùng cửa sổ này để đọc logit, gỡ lỗi và kiểm tra bộ nhớ.
- **Đường điều khiển.** Cổng chủ M_AXI_HPM0_LPD rộng 32 bit đi qua một AXI Interconnect nhỏ (một vào, hai ra) tới thanh ghi của IP và thanh ghi của DMA. Đây là khối kết nối duy nhất, và chỉ mang giao dịch AXI4-Lite.

Toàn bộ PL chạy trên một clock pl_clk0, không cần mạch chuyển miền clock. Hệ thống được hiện thực với ràng buộc 200 MHz: lõi khi hiện thực riêng đạt 250 MHz nhưng slack chỉ +0,031 ns, nên 200 MHz để dư biên cho lớp bọc, DMA và routing. Trên board, pl_clk0 bằng 187,5 MHz (mục 4.11.1).

![fig:soc-e2e](figures/kit/fig_soc_e2e.png) Hệ thống SoC trên KV260: PS (4 × Cortex-A53, DDR4); AXI DMA đọc DDR qua S_AXI_HP0_FPD và đẩy luồng AXI4-Stream 128 bit vào IP; cửa sổ bộ nhớ nối thẳng M_AXI_HPM0_FPD; đường điều khiển AXI4-Lite qua M_AXI_HPM0_LPD và AXI Interconnect; pl_clk0 = 187,5 MHz trên board; ngắt về pl_ps_irq0

## IP bọc AXI

Lớp bọc (`itmn_e2e_axi`) có ba cổng tớ: thanh ghi AXI4-Lite, cửa sổ bộ nhớ AXI4 128 bit và luồng lệnh AXI4-Stream 128 bit (@fig:ipwrap-e2e). Cửa sổ bộ nhớ và luồng lệnh dùng chung cổng nạp 256 bit của lõi; khi cả hai cùng ghi trong một chu kỳ, cửa sổ bộ nhớ được ưu tiên và word của luồng chờ thêm một chu kỳ.

![fig:ipwrap-e2e](figures/kit/fig_ipwrap_e2e.png) Cấu trúc IP itmn_e2e_axi: khối thanh ghi (AXI4-Lite), cửa sổ bộ nhớ (AXI4 128 bit) với bộ ghép word theo mặt nạ byte, bộ phân tích luồng lệnh (AXI4-Stream 128 bit), bộ chọn cổng nạp và lõi

### Thanh ghi điều khiển

Cổng điều khiển rộng 32 bit gồm 16 thanh ghi (@tab:regs; bảng đầy đủ ở @tab:regs-e2e, Phụ lục A). Mười thanh ghi đầu dùng cho điều khiển, trạng thái và các bộ đếm lỗi; sáu thanh ghi sau phục vụ cấu hình pha và luồng lệnh.

Table: tab:regs Thanh ghi điều khiển của IP itmn_e2e_axi
| Offset | Tên | Truy cập | Ý nghĩa |
|---|---|---|---|
| 0x00 | CTRL | RW | START, SOFT_RST (giữ lõi và bộ phân tích luồng trong reset), IRQ_EN |
| 0x04 | STATUS | R/W1C | BUSY, DONE, ERR, trạng thái của bộ phân tích luồng |
| 0x08 | T_MAX | RW | Số thời điểm của khối |
| 0x0C | DIMS | RW | Số nhóm 16 kênh của d_{model} và d_{inner} |
| 0x10 | MODE | RW | dt_rank và các tùy chọn của nhánh Mamba |
| 0x14 | CYCLES | R | Số chu kỳ của lần chạy gần nhất |
| 0x18 | REJECT_CNT | R | Số word bị bỏ vì PS ghi khi lõi đang chạy |
| 0x1C | ID | R | Hằng 0x49544D45 ("ITME") |
| 0x20 | PARTIAL_CNT | R | Số word bị bỏ vì ghi chưa đủ byte |
| 0x24 | ADDR_ERR_CNT | R | Số lần truy cập ngoài vùng nhớ |
| 0x28 | PHASE | RW | Cờ pha Inception, FIN, MaxPool, encoder, GAP; phần của pha Inception B4; số nhóm kênh vào |
| 0x2C | GAP_INV | RW | Hằng 2^{15}/T của GAP |
| 0x30 | RUN_CNT | R | Số lần chạy đã xong (ghi để xóa) |
| 0x34 | CYC_TOTAL | R | Tổng số chu kỳ BUSY của mọi lần chạy (ghi để xóa) |
| 0x38 | STRM_WORDS | R | Số word luồng lệnh đã ghi vào bộ nhớ (ghi để xóa) |
| 0x3C | STRM_ERR | R | Số lỗi luồng lệnh và mã lỗi gần nhất |

Các thanh ghi cấu hình không nhận ghi khi lõi đang chạy, nên một lệnh ghi nhầm không thể đổi cấu hình giữa chừng một pha. RUN_CNT và CYC_TOTAL cho phép đo cả một lần suy luận 11 lần chạy mà PS không phải đọc thanh ghi sau mỗi pha.

### Cửa sổ bộ nhớ

Cửa sổ bộ nhớ là cổng AXI4 128 bit, rộng 8 MB; địa chỉ byte được tách thành ba trường (@fig:addrmap): bit [22:20] là **đích**, bit [19:5] là chỉ số **word** 256 bit, bit [4:0] là **byte** trong word. Các đích được ánh xạ như @tab:memtargets.

Table: tab:memtargets Các đích của cửa sổ bộ nhớ
| Đích | Ghi | Đọc | Độ sâu (word) |
|---|---|---|---|
| 0 | RAM chính của cả hai cụm | RAM chính cụm 0 | 20.256 |
| 2 | RAM trọng số cụm 0 | RAM trọng số cụm 0 | 16.384 |
| 3 | RAM hằng của cả hai cụm | RAM hằng cụm 0 | 256 |
| 4 | RAM trọng số cụm 1 | RAM trọng số cụm 1 | 16.384 |
| 5 | Không ghi được | RAM chính cụm 1 | 20.256 |

![fig:addrmap](figures/kit/fig_addrmap.png) Không gian địa chỉ của hệ thống SoC và cách tách trường bit của cửa sổ bộ nhớ

Bus rộng 128 bit, còn một word của lõi rộng 256 bit. Lớp bọc **ghép word theo mặt nạ byte**: mỗi nhịp ghi đưa các byte có WSTRB = 1 vào bộ đệm và đánh dấu vào mặt nạ 32 bit; khi đủ 32 byte, lớp bọc phát đúng một lệnh ghi vào lõi. Cách ghép này không phụ thuộc thứ tự hay độ rộng của các lần ghi và hỗ trợ đủ ba kiểu burst. Khi đọc, lớp bọc lấy một word 256 bit từ lõi rồi trả về hai nhịp.

Mọi truy cập sai đều bị chặn và được ghi nhận, nên dữ liệu của lõi **không thể bị hỏng mà host không biết**. Nếu host ghi khi lõi đang chạy, word đó bị bỏ và REJECT_CNT tăng. Nếu host chuyển sang word khác khi word đang ghép còn thiếu byte, PARTIAL_CNT tăng. Nếu host truy cập một đích không tồn tại hoặc vượt độ sâu, ADDR_ERR_CNT tăng. Cả ba trường hợp đều bật bit ERR. Lớp bọc **không** trả phản hồi lỗi SLVERR, vì trên Linux phản hồi này gây ngắt lỗi hệ thống và làm treo nhân.

### Luồng lệnh AXI4-Stream

Dữ liệu của một pha nằm rải rác ở nhiều vùng của hai RAM trọng số, RAM hằng và RAM chính. Nếu mỗi vùng là một lần chuyển DMA riêng, PS phải khởi động DMA hơn một trăm lần cho mỗi lần suy luận và phải chờ lõi giữa các pha. Để đáp ứng yêu cầu "một lần chuyển DMA", nhóm thiết kế một **luồng lệnh**: chính dữ liệu trong DDR mang theo thông tin đích và lệnh chạy.

Đơn vị của luồng là một word 256 bit (hai nhịp 128 bit, nhịp thấp trước). Luồng là một dãy bản ghi, mỗi bản ghi mở đầu bằng một **header** dài một word (@fig:stream, @tab:stream-hdr):

- **WRITE:** count word dữ liệu theo sau được ghi vào đích đã chọn, từ word base;
- **RUN:** chờ lõi rảnh, nạp năm thanh ghi cấu hình từ header, rồi phát xung start.

Table: tab:stream-hdr Định dạng header của luồng lệnh
| Bit | WRITE | RUN |
|---|---|---|
| [7:0] | Mã lệnh 0x01 | Mã lệnh 0x02 |
| [15:8] | Hằng kiểm tra 0xA5 | Hằng kiểm tra 0xA5 |
| [18:16] | Đích: 0, 2, 3, 4 hoặc 6 (cả hai RAM trọng số) | — |
| [46:32] | Word bắt đầu (base) | — |
| [79:64] | Số word dữ liệu (count) | — |
| [63:32] … [191:160] | — | T_MAX, DIMS, MODE, PHASE, GAP_INV |

![fig:stream](figures/kit/fig_stream.png) Bố cục bộ đệm DMA cho một lần suy luận: với mỗi pha, các bản ghi WRITE (trọng số, hằng, đầu vào) rồi một bản ghi RUN; tổng cộng 10 pha, 11 bản ghi RUN

Ba điểm thiết kế chính:

- **Giữ luồng khi lõi đang chạy.** Bộ phân tích luồng hạ TREADY ở word dữ liệu hoặc header RUN kế tiếp; dữ liệu không mất, DMA chỉ tạm dừng. Nhờ vậy, cả 10 pha nằm trong một bộ đệm và một lần chuyển DMA: phần cứng tự đồng bộ giữa nạp và tính.
- **Đích 6 cho trọng số dùng chung.** Nhiều tensor trọng số được nạp giống nhau vào cả hai cụm. Lớp bọc nhận word một lần rồi ghi hai lần liên tiếp vào đích 2 và 4, xen giữa hai nhịp của word kế tiếp nên thông lượng không đổi. Nhờ vậy, các trọng số dùng chung chỉ có một bản trong bộ đệm.
- **Phát hiện lỗi.** Header bị từ chối nếu sai hằng kiểm tra hoặc mã lệnh, đích không tồn tại, count = 0, vùng ghi vượt độ sâu RAM, hoặc gói (TLAST) kết thúc giữa một bản ghi. Mã lỗi được lưu vào STRM_ERR, phần còn lại của gói bị bỏ tới TLAST. Một bộ đệm sai vì vậy không thể ghi đè vùng nhớ ngoài ý muốn.

Bộ đệm của một lần suy luận gồm 103.121 word dữ liệu, 110 header WRITE và 11 header RUN, tổng 103.242 word (3,30 MB) (@tab:stream-phases). Thứ tự và nội dung dữ liệu giống hệt testbench toàn mạng của lõi, nên kết quả mô phỏng của lõi là tham chiếu trực tiếp cho hệ thống.

Table: tab:stream-phases Kích thước luồng lệnh theo pha
| Khối | Pha Inception (word) | Pha Mamba (word) |
|---|---|---|
| B0 (thêm encoder và ECG thô) | 6.978 | 7.450 |
| B1, B2, B3 (mỗi khối) | 5.840 | 7.450 |
| B4 (hai lần nạp; thêm FC) | 11.283 + 9.986 | 27.675 |
| **Tổng** | 45.767 | 57.475 |

### Xác định thời điểm lõi chạy xong

Tín hiệu báo xong của lõi là tín hiệu **mức** (level): giữ mức cao từ khi lõi xong tới lần start sau. Nếu lớp bọc dùng thẳng mức này, một lệnh RUN ngay sau lần chạy trước sẽ thấy tín hiệu xong còn cao từ lần trước và kết thúc trạng thái BUSY gần như ngay lập tức. Một bài kiểm tra gồm hai lệnh START liên tiếp cho thấy hiện tượng này: lần thứ hai bị báo xong sau 1 chu kỳ.

Lớp bọc vì vậy kết thúc một lần chạy theo **sườn lên** của tín hiệu xong, rồi chờ thêm **32 chu kỳ xả** để các ghi mirror cuối cùng giữa hai cụm hoàn tất trước khi pha sau ghi vào RAM chính. Hệ thống tốn thêm 32 chu kỳ cho mỗi lần chạy, tức 352 chu kỳ cho 11 lần chạy.

## Thiết kế Block Design

Block Design được dựng bằng Vivado IP Integrator (@fig:bd), gồm:

- **Zynq UltraScale+ MPSoC** theo board file KV260: M_AXI_HPM0_FPD 128 bit, M_AXI_HPM0_LPD 32 bit, S_AXI_HP0_FPD 128 bit, pl_clk0 (ràng buộc 200 MHz), ngắt pl_ps_irq0;
- **AXI DMA:** chỉ kênh MM2S, không dùng scatter-gather, dữ liệu 128 bit, burst 256 nhịp, thanh ghi độ dài 26 bit (một lần chuyển tối đa 64 MB);
- **IP itmn_e2e_axi**, đưa vào dưới dạng module reference của RTL;
- **AXI Interconnect** một vào, hai ra, chỉ cho đường điều khiển;
- **Concat** gom ngắt của IP và DMA; **Processor System Reset** tạo reset đồng bộ với pl_clk0.

@tab:addr là bản đồ địa chỉ phía PS.

Table: tab:addr Bản đồ địa chỉ của hệ thống SoC
| Vùng | Cổng PS | Địa chỉ | Kích thước |
|---|---|---|---|
| Thanh ghi IP | M_AXI_HPM0_LPD → Interconnect | 0x8000_0000 | 4 KB |
| Thanh ghi AXI DMA | M_AXI_HPM0_LPD → Interconnect | 0x8001_0000 | 64 KB |
| Cửa sổ bộ nhớ IP | M_AXI_HPM0_FPD (nối thẳng) | 0xA000_0000 | 8 MB |
| DDR (DMA đọc) | S_AXI_HP0_FPD | Vùng DDR thấp và cao | 4 GB |

Hệ thống không dùng SmartConnect. Đường điều khiển chỉ cần một AXI Interconnect, vì giao dịch AXI4-Lite 32 bit không cần đổi độ rộng; khối này chỉ chuyển giao thức AXI4 của cổng HPM0_LPD sang AXI4-Lite.

![fig:bd](figures/png/fig_bd.png) Block Design của hệ thống SoC trong Vivado IP Integrator

Toàn bộ quy trình được viết thành script, chạy lại được từ đầu: sinh luồng lệnh từ golden; mô phỏng lớp bọc với AXI Verification IP và mô phỏng một lần suy luận qua luồng lệnh; dựng Block Design, tổng hợp, hiện thực và sinh bitstream cùng tệp .hwh cho PYNQ (@tab:repro, Phụ lục B). Bảng tra của lõi được đọc từ tệp golden lúc tổng hợp; script dừng ngay nếu nhật ký tổng hợp báo không đọc được tệp, nên một bitstream có bảng tra rỗng không thể lọt xuống board.

## Phần mềm và ứng dụng demo

### Phần mềm

Phần mềm gồm hai chương trình dùng chung một bộ đệm luồng lệnh.

**Bộ sinh luồng lệnh** (`itmn_stream.py`, chạy trên máy tính) đọc golden của năm khối và tạo bộ đệm cho một lần suy luận: tệp nhị phân cho DMA, tệp hex cho mô phỏng, và tệp mô tả vị trí từng pha, vị trí đầu vào, logit và vectơ GAP kỳ vọng. Các word giống nhau ở hai RAM trọng số được gộp thành bản ghi đích 6. Muốn suy luận bản ghi khác, chỉ cần thay 1.000 word đầu vào, vì trọng số không đổi. Chính tệp hex này được nạp vào mô phỏng hệ thống (Chương 5), nên bộ đệm DMA trên board là dữ liệu đã được kiểm chứng trong mô phỏng.

**Chương trình điều khiển** (`itmn_e2e_pynq.py`, chạy trên board) gồm bảy bước (@fig:swflow):

1. **smoke:** nạp overlay, đặt clock, đọc ID, in cấu hình các cổng AXI giữa PS và PL.
2. **mem:** ghi rồi đọc lại qua cửa sổ bộ nhớ ở mọi đích.
3. **load:** gửi bộ đệm đã bỏ các lệnh RUN, để đo riêng thông lượng DMA.
4. **run:** một lần suy luận: xóa bộ đếm, khởi động một lần chuyển DMA, chờ RUN_CNT = 11, đọc logit và GAP qua cửa sổ bộ nhớ, so sánh với golden, tính xác suất 12 nhãn bằng sigmoid.
5. **bench:** lặp lại bước run 20 lần, ghi thời gian lõi (CYC_TOTAL) và thời gian đầu-cuối đo từ PS.
6. **testset:** chạy cả tập kiểm thử. Với mỗi bản ghi, chỉ thay phần ECG trong bộ đệm, chạy, so sánh 12 logit với mô hình fixed-point, rồi tính macro ROC-AUC từ logit đo trên board và nhãn thật.
7. **power:** đọc cảm biến công suất INA260 của SOM khoảng 20 lần mỗi giây, lúc lõi đứng yên và lúc chạy suy luận liên tục.

![fig:swflow](figures/kit/fig_swflow.png) Luồng phần mềm trên PS: nạp overlay và đặt clock, cấp phát bộ đệm DMA, một lần chuyển DMA, chờ RUN_CNT, đọc logit và GAP, so sánh với mô hình fixed-point

**Clock.** PYNQ chỉ đổi được hệ số chia của pl_clk0, còn firmware K26 đặt bộ tạo xung IOPLL khoảng 1.500 MHz, không chia được đúng 200 MHz. Chương trình yêu cầu 200 MHz, chấp nhận tần số gần nhất **không vượt** 200 MHz (chia 8, 187,498 MHz) và dùng tần số thực tế đó để đổi chu kỳ ra thời gian. Nếu chỉ dùng hệ số chia chép từ tệp .hwh, pl_clk0 sẽ sai vì IOPLL của firmware khác với giá trị Vivado giả định; chương trình vì thế luôn đặt lại clock sau khi nạp overlay.

### Ứng dụng demo

Ứng dụng demo là một notebook Jupyter chạy trên board (`demo_ecg.ipynb`, dùng mô-đun `demo_ecg.py`). Overlay được nạp một lần khi mở notebook. Với mỗi bản ghi người dùng chọn trong 2.098 bản ghi của tập kiểm thử rhythm của PTB-XL (nhập số thứ tự hoặc bấm chọn ngẫu nhiên), chương trình:

1. chép tín hiệu ECG của bản ghi vào bộ đệm luồng lệnh và chạy một lần suy luận trên phần cứng;
2. vẽ 12 đạo trình, mỗi đạo trình 10 giây;
3. tính xác suất 12 nhãn bằng sigmoid trên 12 logit, đặt cạnh nhãn thật và xác suất của mô hình số thực, và in thời gian, tần số và kết quả so sánh logit với mô hình fixed-point (@fig:demo).

@fig:demo là kết quả cho bản ghi kiểm thử số 41, có nhãn rung nhĩ (AFIB); mô hình fixed-point dự đoán đúng cả 12 nhãn của bản ghi này. Bên trái là 12 đạo trình. Bảng bên phải đặt cạnh nhau ba cột: nhãn thật, xác suất của mô hình số thực chạy trên máy tính (Software FP32) và xác suất tính từ logit của phần cứng (Hardware KV260 Q4.11). Ô xác suất được tô khi xác suất từ 0,5 trở lên, tức mô hình dự đoán có nhãn đó; cột cuối so sánh dự đoán của phần cứng với nhãn thật.

![fig:demo](figures/png/fig_demo_133.png) [CẦN BỔ SUNG: ảnh demo bản ghi rung nhĩ] 12 đạo trình (trái); nhãn thật, xác suất của mô hình số thực và xác suất do phần cứng KV260 tính (phải)

Notebook còn có chế độ chạy liên tiếp nhiều bản ghi ngẫu nhiên để kiểm tra độ ổn định; kết quả ở mục 5.2.

## Kết luận chương

- Hai cụm giống nhau, mỗi cụm có mảng 16 PE (32 DSP) và bộ nhớ riêng, trao đổi dữ liệu qua ghi mirror và điểm đồng bộ. Khảo sát không gian thiết kế cho thấy hai cụm nhanh hơn một cụm 1,78 lần với tài nguyên tăng gần tương ứng, và hai cụm là số lớn nhất vừa với bộ nhớ của XCK26.
- Một bảng tham số MAC dùng chung cho mọi phép chiếu và tích chập; tích chập dài được ánh xạ thành tích vô hướng.
- Khâu SSM scan chỉ mất 15 chu kỳ mỗi kênh nhờ tách phép cộng ra logic thường và chồng lấp hai kênh liên tiếp; với mô hình rhythm, tổng chu kỳ giảm 27 %.
- Lõi được mở rộng cho mô hình rhythm (d_{model} = 128, khối cuối 256) mà vẫn vừa với tài nguyên của XCK26: RAM trọng số chia đôi giữa BRAM và URAM, pha Inception của B4 chạy hai lần nạp, kết quả MaxPool3 giữ riêng ở mỗi cụm; lõi đạt 250 MHz với 122 BRAM và 56 URAM.
- Đầu ra khối, MaxPool và GAP được thực hiện ngay trong bước ghi của out_proj.
- Hệ thống SoC dùng AXI DMA và một luồng lệnh, để cả 10 pha (11 lần chạy) của một lần suy luận nằm trong một lần chuyển DMA; phần cứng tự giữ luồng khi lõi đang chạy.
- Đường dữ liệu nối thẳng, không dùng SmartConnect; lõi giữ nguyên, mọi thay đổi nằm trong lớp bọc.

Chương 5 trình bày kết quả kiểm chứng của lõi và hệ thống trong mô phỏng và trên board.
