"""Derive tb_STREAM_DUMP.v from the rhythm core's tb_ITM_E2E.v.

The dump TB keeps the e2e TB's load tasks word for word, but has no DUT: every DMA write is printed as
  W <target> <addr> <256-bit hex>
and every start as
  R <T_MAX> <CH_OUT> <CH_M> <DT_RANK> <N_STATE_GRP> <USE_M5> <XP_OUT_GRP_IN> <GAP_INV>
    <PHASE_INC> <FIN_EN> <POOL_OUT> <ENC_EN> <GAP_EN> <CH_IN> <INC_SPLIT>
so the list is exactly what the simulated (byte-exact) run loaded, in the same order.

  python make_dump_tb.py <itmn_rhythm>/tb/tb_ITM_E2E.v tb_STREAM_DUMP.v
"""
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()


def cut(text, start, end, repl):
    a = text.index(start)
    b = text.index(end, a) + len(end)
    return text[:a] + repl + text[b:]


s = s.replace("module tb_ITM_E2E;", "module tb_STREAM_DUMP;\n    integer fd;")
s = cut(s, "    Mamba_Top dut (", "    );\n", "")
s = s.replace("    wire         done_stage, done_all;\n", "")
s = s.replace("    wire [255:0] dma_rdata;\n", "")
s = cut(s, "    task dma_wr;", "    endtask\n", """    task dma_wr;
        input [2:0] target; input [14:0] addr; input [255:0] data;
        $fwrite(fd, "W %0d %0d %064h\\n", target, addr, data);
    endtask
""")
s = cut(s, "    task run_phase;", "    endtask\n", """    task run_phase;
        output integer cycles;
        begin
            $fwrite(fd, "R %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d\\n",
                    T_MAX, CH_OUT, CH_M, DT_RANK, N_STATE_GRP, USE_M5, XP_OUT_GRP_IN, GAP_INV,
                    PHASE_INC, FIN_EN, POOL_OUT, ENC_EN, GAP_EN, CH_IN, INC_SPLIT);
            cycles = 0;
        end
    endtask
""")
s = cut(s, "    task check_block_out;", "    endtask\n", "")
s = s.replace("            check_block_out;\n", "")
s = s.replace("    always @(posedge clk) cyc = cyc + 1;\n", "")
# open the dump file first; drop the reset wait and everything after the block loop
s = s.replace("        cyc = 0; total_errs = 0;", '        fd = $fopen("stream_dump.txt", "w");')
s = s.replace("        repeat (4) @(negedge clk); rst = 0;\n", "")
s = cut(s, "        if (LAST == 4) begin\n            errs = 0;", "        $finish;\n",
        '        $fclose(fd);\n        $display("[DUMP] done");\n        $finish;\n')
# GAP_INV is set at declaration; keep it, but it must be known before the first R line (it is)
assert "dut" not in s and "dma_rdata" not in s, "leftover DUT references"
open(dst, "w", encoding="utf-8", newline="\n").write(s)
print("wrote", dst)
