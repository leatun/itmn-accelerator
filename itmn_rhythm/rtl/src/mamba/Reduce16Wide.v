`include "_parameter.v"

// ============================================================================
// Reduce16Wide — sum 16 x 40-bit signed values. Pipelined 1-stage (F3f).
//
// Used for RMSNorm sum-of-squares and M6 Y_MAC lane-reduce.
// Bit growth: 16 x signed40 -> signed44 worst-case. Output extended to 45-bit.
//
// Latency: 1 cycle (F3f pipeline reg at stage 1 split).
//   stage0 (comb) : 16 in40 -> 8 in41
//   stage1 (comb) : 8 in41  -> 4 in42
//   >>> REGISTER s1_*_r <<<
//   stage2 (comb) : 4 in42  -> 2 in43
//   stage3 (comb) : 2 in43  -> 1 in44  (sign-extended -> 45-bit out)
//
// Pre-F3f the whole tree was combinational (0-cyc). The 4-level 40..44-bit
// CARRY8 cascade was the post-F3e critical path (4.153 ns on xck26-2LV at
// 4.0 ns target). Breaking it after stage 1 halves comb depth to ~2 levels
// each side, enabling 250 MHz closure.
//
// FSM cost: drains that feed `sum_d_wide` (S_RN4, S_M6_12) must wait +1 cyc.
// All other PE drains read `cl_out_vec` (per-lane, bypasses Reduce) and are
// unaffected.
// ============================================================================
module Reduce16Wide (
    input  wire                                clk,
    input  wire                                rst,
    input  wire signed [`NUM_LANES*`ACC_W-1:0] in_vec,
    output wire signed [`ACC_W+4:0]            out_sum     // 45-bit signed
);

    wire signed [`ACC_W-1:0] lane [0:`NUM_LANES-1];
    genvar i;
    generate
        for (i = 0; i < `NUM_LANES; i = i + 1) begin : UNPACK
            assign lane[i] = in_vec[i*`ACC_W +: `ACC_W];
        end
    endgenerate

    // ------------------------------------------------------------------------
    // Stage 0 (comb): 16 -> 8
    // ------------------------------------------------------------------------
    wire signed [`ACC_W:0]   s0_0 = lane[0]  + lane[1];
    wire signed [`ACC_W:0]   s0_1 = lane[2]  + lane[3];
    wire signed [`ACC_W:0]   s0_2 = lane[4]  + lane[5];
    wire signed [`ACC_W:0]   s0_3 = lane[6]  + lane[7];
    wire signed [`ACC_W:0]   s0_4 = lane[8]  + lane[9];
    wire signed [`ACC_W:0]   s0_5 = lane[10] + lane[11];
    wire signed [`ACC_W:0]   s0_6 = lane[12] + lane[13];
    wire signed [`ACC_W:0]   s0_7 = lane[14] + lane[15];

    // ------------------------------------------------------------------------
    // Stage 1 (comb) + pipeline register (F3f cut)
    // ------------------------------------------------------------------------
    wire signed [`ACC_W+1:0] s1_0 = s0_0 + s0_1;
    wire signed [`ACC_W+1:0] s1_1 = s0_2 + s0_3;
    wire signed [`ACC_W+1:0] s1_2 = s0_4 + s0_5;
    wire signed [`ACC_W+1:0] s1_3 = s0_6 + s0_7;

    reg  signed [`ACC_W+1:0] s1_0_r, s1_1_r, s1_2_r, s1_3_r;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            s1_0_r <= {(`ACC_W+2){1'b0}};
            s1_1_r <= {(`ACC_W+2){1'b0}};
            s1_2_r <= {(`ACC_W+2){1'b0}};
            s1_3_r <= {(`ACC_W+2){1'b0}};
        end else begin
            s1_0_r <= s1_0;
            s1_1_r <= s1_1;
            s1_2_r <= s1_2;
            s1_3_r <= s1_3;
        end
    end

    // ------------------------------------------------------------------------
    // Stage 2 + 3 (comb)
    // ------------------------------------------------------------------------
    wire signed [`ACC_W+2:0] s2_0 = s1_0_r + s1_1_r;
    wire signed [`ACC_W+2:0] s2_1 = s1_2_r + s1_3_r;

    wire signed [`ACC_W+3:0] s3_0 = s2_0 + s2_1;

    assign out_sum = {s3_0[`ACC_W+3], s3_0};

endmodule
