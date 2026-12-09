# Kết luận và hướng phát triển

## Kết luận

Khóa luận đã hiện thực bộ tăng tốc cho mạng ITMN trên thiết bị XCK26 của board Kria KV260, phân loại 12 nhãn nhịp điệu của tín hiệu ECG 12 đạo trình ở mức bản ghi. Các kết quả chính, theo bốn vấn đề ở mục 1.1:

- **Mô hình cho bài toán nhịp điệu mức bản ghi.** Nếu chỉ giữ nhánh Inception, mỗi đầu ra của mạng chỉ phụ thuộc vào 3,84 s của bản ghi 10 s; nhánh Mamba bổ sung ngữ cảnh dài. Theo ablation của bài báo ITMN, kết hợp hai nhánh tăng AUC của tác vụ rhythm 7,27 điểm so với CNN thuần cùng kiến trúc. Khóa luận hiện thực đúng mô hình ITMN đã công bố, gồm cả hai nhánh. Mô hình fixed-point Q4.11 đạt macro AUC 0,8928 (số thực 0,9243); AUC của rung nhĩ là 0,9765 (số thực 0,9770).
- **Mô hình tham chiếu fixed-point và khảo sát lượng tử.** Mô hình fixed-point Q4.11 quy định chính xác từng phép làm tròn, bão hòa và bảng tra, kèm golden cho mọi khâu. Khảo sát độ nhạy lượng tử theo từng khâu trên tác vụ rhythm: nhánh Inception, encoder và đầu ra khối cần đủ phạm vi của Q4.11 (nhánh Inception giảm 0,1621 macro AUC khi phạm vi còn ±4); các khâu Mamba chịu được 12 bit, INT8 và FP8 (cả bảy khâu INT8 cùng lúc: +0,0008); riêng khâu SSM scan không dùng được INT4 (−0,2281).
- **Bộ tăng tốc toàn mạng.** Bộ tăng tốc hai cụm, mỗi cụm 16 phần tử xử lý hai DSP, chạy toàn bộ mạng ITMN trên PL: encoder, năm khối ITM với cả nhánh Inception và nhánh Mamba, MaxPool, GAP và FC. Lõi được mở rộng cho mô hình rhythm (d_{model} = 128, khối cuối 256, 1.625.996 tham số) mà vẫn vừa với tài nguyên của XCK26 và đạt định thời 250 MHz sau routing, out-of-context, với 54.642 LUT, 122 BRAM, 56 URAM và 76 DSP. Mô phỏng RTL toàn mạng, từ ECG thô tới 12 logit, khớp từng bit với mô hình fixed-point; một lần suy luận chạy 22.884.921 chu kỳ, tức 91,5 ms ở 250 MHz. Khâu SSM scan được rút ngắn từ 34 xuống 15 chu kỳ mỗi kênh, giảm 27 % tổng chu kỳ.
- **Hệ thống SoC và kiểm chứng trên board.** [CẦN BỔ SUNG: tần số và tài nguyên của hệ thống; số bản ghi khớp từng bit trên board; thời gian đầu-cuối; công suất và năng lượng mỗi lần suy luận; demo.]

@tab:criteria đối chiếu kết quả với các tiêu chí đánh giá của đề cương.

Table: tab:criteria Đối chiếu kết quả với tiêu chí đánh giá của đề cương
| Tiêu chí | Mức đạt | Bằng chứng |
|---|---|---|
| Kết quả trên board khớp từng bit với mô hình fixed-point | [CẦN BỔ SUNG] | Lõi khớp từng bit trong mô phỏng toàn mạng (mục 5.2); [CẦN BỔ SUNG: board] |
| AUC của hệ thống bằng AUC của mô hình fixed-point | [CẦN BỔ SUNG] | Mô hình fixed-point: macro AUC 0,8928 (mục 5.5); [CẦN BỔ SUNG: board] |
| Định thời tối thiểu 100 MHz trên KV260 | **Đạt** | Lõi 250 MHz (out-of-context), WNS +0,031 ns (mục 5.3); [CẦN BỔ SUNG: hệ thống] |
| Độ trễ nhỏ hơn 10 s và nhanh hơn ARM | [CẦN BỔ SUNG] | Lõi 91,5 ms ở 250 MHz, chỉ tính (mục 5.4); [CẦN BỔ SUNG: board, ARM] |
| Bảng so sánh tài nguyên, độ trễ, ADP, hiệu quả năng lượng | **Đạt** | Mục 5.7: bộ phân loại nhịp điệu trên phần cứng, bộ tăng tốc Mamba, chỉ số chuẩn hóa, bộ phân loại ECG mức nhịp, phần Inception so với MINA |
| Hệ thống demo chạy ổn định | [CẦN BỔ SUNG] | [CẦN BỔ SUNG] |

## Hạn chế

- **Mô hình fixed-point giảm macro AUC 0,0315** so với mô hình số thực, chủ yếu ở loạn nhịp xoang (SARRH) và TRIGU (một bản ghi); AUC của rung nhĩ chỉ giảm 0,0005.
- **Thời gian tính chưa gồm nạp trọng số.** Lõi giữ trọng số của một pha; mỗi lần suy luận phải nạp lại trọng số 11 lần và phần nạp không chồng lấp với tính toán.
- **Pha Mamba chiếm 73,4 % số chu kỳ**, vì khâu SSM scan còn 15 chu kỳ mỗi kênh và các phép chiếu nằm trong vòng lặp thời gian.
- **Bộ nhớ gần hết:** lõi dùng 84,7 % BRAM và 87,5 % URAM của XCK26, nên không còn chỗ cho mô hình lớn hơn hay cụm thứ ba.
- **Khảo sát số cụm thực hiện trên đường dữ liệu Mamba ở d_{model} = 64**, với tài nguyên hiện thực ở 100 MHz trên xczu7ev; chưa hiện thực lại bản một cụm ở kích thước rhythm.
- **Các bộ phát hiện rung nhĩ trên FPGA** dùng dữ liệu và chỉ số khác (MIT-BIH AF, PhysioNet 2017), nên độ chính xác ở mục 5.7.2 không so sánh trực tiếp được.
- [CẦN BỔ SUNG: hạn chế của hệ thống trên board: tần số pl_clk0, phạm vi đo công suất, so sánh với ARM.]

## Hướng phát triển

- **Chạy hệ thống ở 250 MHz**, tần số mà lõi đạt: IOPLL 1.500 MHz chia 6 cho đúng 250 MHz. [CẦN BỔ SUNG: critical path của hệ thống và cách xử lý.]
- **Pipeline đầy đủ khâu SSM scan:** xen kẽ nhiều kênh hơn để tiến tới một kênh mỗi vài chu kỳ, vì khâu SSM scan vẫn chiếm khoảng 47 % thời gian mỗi thời điểm của pha Mamba.
- **Đưa các phép chiếu ra ngoài vòng lặp thời gian:** in_proj, x_proj và out_proj không phụ thuộc hồi quy, có thể tính theo khối nhiều thời điểm để dùng mảng PE hiệu quả hơn.
- **Giảm phần AUC mất ở loạn nhịp xoang** bằng cách mở rộng phạm vi cho nhánh Inception và encoder, hai khâu nhạy nhất theo khảo sát ở Chương 3, hoặc huấn luyện có lượng tử hóa (quantization-aware training).
- **Đánh giá trên dữ liệu khác nguồn có nhãn rung nhĩ**, như CPSC 2018 hoặc PhysioNet 2017, để so sánh trực tiếp với các bộ phát hiện rung nhĩ trên FPGA.
- **Lượng tử hỗn hợp** theo kết quả khảo sát ở Chương 3, để giảm bộ nhớ trọng số và số DSP của các khâu chịu được ít bit.
- **Chồng lấp nạp và tính** bằng bộ đệm đôi cho trọng số; cách này cần thêm bộ nhớ trọng số mà XCK26 không còn, nên phù hợp với thiết bị lớn hơn. Viết trình điều khiển bằng C hoặc bare-metal để giảm chi phí phần mềm.
- **Đo trên ARM và đo riêng công suất PL** để hoàn thiện so sánh năng lượng.
