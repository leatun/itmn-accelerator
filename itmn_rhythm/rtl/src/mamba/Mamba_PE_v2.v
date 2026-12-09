`include "_parameter.v"

// ============================================================================
// Mamba_PE_v2 — 5-stage pipelined PE (F3c — fmax target 280+ MHz).
//
// Port interface IDENTICAL to Mamba_PE v1 → drop-in replacement at M_Cluster.
//
// Pipeline (input @ cyc N → out_val @ cyc N+5):
//   Stage A  (edge N  →N+1): register inputs. Feeds DSP48E2 A/B input regs.
//   Stage M  (edge N+1→N+2): register m1, m2, wh_sum.  Multiplier regs are
//                            promoted into DSP48E2's internal MREG by Vivado.
//   Stage B1 (edge N+2→N+3): compute m12_sum + dual_sum mux (fabric CARRY8 at
//                            this stage, isolated from the DSP MULT delay).
//   Stage B2 (edge N+3→N+4): fabric mac_acc adder (acc_raw += addend_b1).
//                            Capture acc_raw + forward sat sources to stage C.
//   Stage C  (edge N+4→N+5): sat16 + mode mux. Final out_val / out_val2 reg.
//
//   F3c motivation: post-F3b critical path 4.735 ns = full DSP cascade
//   (A_B_DATA + MULT + ALU×2 + OUTPUT×2 + …) from Stage A reg → Stage B1
//   reg. Adding an M-register stage splits the DSP MULT delay from the ALU
//   (now in fabric at B1) — Vivado absorbs m1_m/m2_m into DSP48E2 MREG.
//
// Latency differences vs Mamba_PE v1:
//   out_val , out_val2 : v1 = 1 cyc  →  v2(F3c) = 5 cyc   (+4)
//   acc_raw            : v1 = 1 cyc  →  v2(F3c) = 4 cyc   (+3)
//
// --- MAC pipeline — no hazard for back-to-back issues ---
//   Each cycle one addend_b1 enters B2's fabric adder; one addend departs
//   from Stage M. The M+B1 register pair absorbs the pipeline depth; issue
//   rate stays at 1/cycle. clear_acc flows M→B1→B2 so the "clear-at-first-
//   fire" semantic is preserved at the B2 mac_acc edge.
//
// --- FSM impact (F3c) ---
//   Every PE-drain state in Mamba_Cluster.v extends by +1 cyc: wait_cnt
//   compares 2'd3 → 3'd4.  wait_cnt widened from [1:0] to [2:0]. ~15 states.
//
// --- MUL2 secondary output ---
//   out_val2 follows Stage A → M (m2 captured) → B1 (m2_ext forwarded) →
//   B2 → sat16 C. Same 5-cyc latency as out_val.
//
// Byte-exact: all arithmetic ops preserved from v1. Register placement only.
// ============================================================================
module Mamba_PE_v2 (
    input  wire                     clk,
    input  wire                     rst,
    input  wire [2:0]               op_mode,
    input  wire                     clear_acc,
    input  wire signed [`DATA_W-1:0] in_W1,
    input  wire signed [`DATA_W-1:0] in_H,
    input  wire signed [`DATA_W-1:0] in_W2,
    input  wire signed [`DATA_W-1:0] in_X,
    output reg  signed [`DATA_W-1:0] out_val,
    output reg  signed [`ACC_W-1:0]  acc_raw,
    output wire signed [`DATA_W-1:0] out_next_exp,
    output reg  signed [`DATA_W-1:0] out_val2,
    output wire signed [`DATA_W-1:0] out_next2_exp
);

    // =========================================================================
    // Stage A — input register (feeds DSP48E2 A/B input regs)
    // =========================================================================
    reg [2:0]                 op_mode_a;
    reg                       clear_acc_a;
    reg signed [`DATA_W-1:0]  in_W1_a, in_H_a, in_W2_a, in_X_a;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            op_mode_a   <= `MAMBA_PE_IDLE;
            clear_acc_a <= 1'b0;
            in_W1_a     <= {`DATA_W{1'b0}};
            in_H_a      <= {`DATA_W{1'b0}};
            in_W2_a     <= {`DATA_W{1'b0}};
            in_X_a      <= {`DATA_W{1'b0}};
        end else begin
            op_mode_a   <= op_mode;
            clear_acc_a <= clear_acc;
            in_W1_a     <= in_W1;
            in_H_a      <= in_H;
            in_W2_a     <= in_W2;
            in_X_a      <= in_X;
        end
    end

    // =========================================================================
    // Stage M — register the multiplier outputs (F3c).
    // Vivado should absorb m1_m / m2_m into DSP48E2's internal MREG so the
    // DSP cell delay is split between the MULT (A→M reg) and the ALU side
    // (M reg → ALU → OUT) across two cycles.
    // =========================================================================
    reg [2:0]                   op_mode_m;
    reg                         clear_acc_m;
    reg signed [2*`DATA_W-1:0]  m1_m, m2_m;
    reg signed [`DATA_W:0]      wh_sum_m;

    (* use_dsp = "yes" *)
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            op_mode_m   <= `MAMBA_PE_IDLE;
            clear_acc_m <= 1'b0;
            m1_m        <= {2*`DATA_W{1'b0}};
            m2_m        <= {2*`DATA_W{1'b0}};
            wh_sum_m    <= {(`DATA_W+1){1'b0}};
        end else begin
            op_mode_m   <= op_mode_a;
            clear_acc_m <= clear_acc_a;
            m1_m        <= in_W1_a * in_H_a;
            m2_m        <= in_W2_a * in_X_a;
            wh_sum_m    <= {in_W1_a[`DATA_W-1], in_W1_a} + {in_H_a[`DATA_W-1], in_H_a};
        end
    end

    // =========================================================================
    // Stage B1 compute (combinational: m12_sum CARRY8 + dual_sum mux).
    // Fabric adder — isolated from DSP MULT by Stage M.
    // =========================================================================
    wire is_mac2_m  = (op_mode_m == `MAMBA_PE_MAC2);
    wire is_ssm_m   = (op_mode_m == `MAMBA_PE_SSM );
    wire dual_sum_m = is_mac2_m | is_ssm_m;

    wire signed [2*`DATA_W  :0] m12_sum_m =
        {m1_m[2*`DATA_W-1], m1_m} + {m2_m[2*`DATA_W-1], m2_m};

    wire signed [`ACC_W-1:0] m1_ext_m  = {{(`ACC_W-2*`DATA_W){m1_m[2*`DATA_W-1]}}, m1_m};
    wire signed [`ACC_W-1:0] m2_ext_m  = {{(`ACC_W-2*`DATA_W){m2_m[2*`DATA_W-1]}}, m2_m};
    wire signed [`ACC_W-1:0] m12_ext_m = {{(`ACC_W-(2*`DATA_W+1)){m12_sum_m[2*`DATA_W]}}, m12_sum_m};
    wire signed [`ACC_W-1:0] wh_ext_m  = {{(`ACC_W-(`DATA_W+1)){wh_sum_m[`DATA_W]}}, wh_sum_m};

    wire signed [`ACC_W-1:0] addend_m  = dual_sum_m ? m12_ext_m : m1_ext_m;

    // =========================================================================
    // Stage B1 register — captures Stage M + fabric-m12_sum output.
    // =========================================================================
    reg [2:0]                op_mode_b1;
    reg                      clear_acc_b1;
    reg signed [`ACC_W-1:0]  addend_b1;      // post-dual_sum mux
    reg signed [`ACC_W-1:0]  wh_ext_b1;      // wh_sum extended for ADD path
    reg signed [`ACC_W-1:0]  m2_ext_b1;      // m2 extended for MUL2 secondary

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            op_mode_b1   <= `MAMBA_PE_IDLE;
            clear_acc_b1 <= 1'b0;
            addend_b1    <= {`ACC_W{1'b0}};
            wh_ext_b1    <= {`ACC_W{1'b0}};
            m2_ext_b1    <= {`ACC_W{1'b0}};
        end else begin
            op_mode_b1   <= op_mode_m;
            clear_acc_b1 <= clear_acc_m;
            addend_b1    <= addend_m;
            wh_ext_b1    <= wh_ext_m;
            m2_ext_b1    <= m2_ext_m;
        end
    end

    // =========================================================================
    // Stage B2 compute — fabric mac_acc + mode mux  (CARRY8 chain lives here)
    // =========================================================================
    wire is_mac_b1   = (op_mode_b1 == `MAMBA_PE_MAC );
    wire is_mac2_b1  = (op_mode_b1 == `MAMBA_PE_MAC2);
    wire is_mul_b1   = (op_mode_b1 == `MAMBA_PE_MUL );
    wire is_mul2_b1  = (op_mode_b1 == `MAMBA_PE_MUL2);
    wire is_ssm_b1   = (op_mode_b1 == `MAMBA_PE_SSM );
    wire is_add_b1   = (op_mode_b1 == `MAMBA_PE_ADD );
    wire mac_en_b1   = is_mac_b1  | is_mac2_b1;
    wire load_en_b1  = is_mul_b1  | is_mul2_b1 | is_ssm_b1;

    wire signed [`ACC_W-1:0] mac_acc_b1  = (clear_acc_b1 ? {`ACC_W{1'b0}} : acc_raw) + addend_b1;

    wire signed [`ACC_W-1:0] acc_next_b1 =
        mac_en_b1  ? mac_acc_b1 :
        load_en_b1 ? addend_b1  :
        is_add_b1  ? wh_ext_b1  :
                     acc_raw;

    // =========================================================================
    // Stage B2 register — acc_raw + sat sources forwarded to stage C
    // =========================================================================
    reg [2:0]                op_mode_b;
    reg signed [`ACC_W-1:0]  acc_sat_src_b;   // src for sat16(acc_next >> FB) in MAC path
    reg signed [`ACC_W-1:0]  mul_sat_src_b;   // src for sat16(addend >> FB) in MUL/SSM path
    reg signed [`ACC_W-1:0]  add_sat_src_b;   // src for sat16(wh_ext) in ADD path (no shift)
    reg signed [`ACC_W-1:0]  mul2_sat_src_b;  // src for sat16(m2 >> FB) in MUL2 secondary path

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            acc_raw         <= {`ACC_W{1'b0}};
            op_mode_b       <= `MAMBA_PE_IDLE;
            acc_sat_src_b   <= {`ACC_W{1'b0}};
            mul_sat_src_b   <= {`ACC_W{1'b0}};
            add_sat_src_b   <= {`ACC_W{1'b0}};
            mul2_sat_src_b  <= {`ACC_W{1'b0}};
        end else begin
            acc_raw         <= acc_next_b1;
            op_mode_b       <= op_mode_b1;
            acc_sat_src_b   <= acc_next_b1;
            mul_sat_src_b   <= addend_b1;
            add_sat_src_b   <= wh_ext_b1;
            mul2_sat_src_b  <= m2_ext_b1;
        end
    end

    // =========================================================================
    // Stage C — sat16 + mode mux + output register
    // =========================================================================
    wire is_mac_b   = (op_mode_b == `MAMBA_PE_MAC );
    wire is_mac2_b  = (op_mode_b == `MAMBA_PE_MAC2);
    wire is_mul_b   = (op_mode_b == `MAMBA_PE_MUL );
    wire is_mul2_b  = (op_mode_b == `MAMBA_PE_MUL2);
    wire is_ssm_b   = (op_mode_b == `MAMBA_PE_SSM );
    wire is_add_b   = (op_mode_b == `MAMBA_PE_ADD );
    wire mac_en_b   = is_mac_b  | is_mac2_b;
    wire load_en_b  = is_mul_b  | is_mul2_b | is_ssm_b;

    // F1b sign-fold sat16 (same as v1)
    function automatic signed [`DATA_W-1:0] sat16;
        input signed [`ACC_W-1:0] v;
        reg sign;
        reg overflow;
        begin
            sign     = v[`ACC_W-1];
            overflow = (v[`ACC_W-1:`DATA_W-1] != {(`ACC_W-`DATA_W+1){sign}});
            sat16    = overflow ? (sign ? `SAT16_MIN : `SAT16_MAX) : v[`DATA_W-1:0];
        end
    endfunction

    wire signed [`DATA_W-1:0] out_next_c =
        mac_en_b  ? sat16(acc_sat_src_b >>> `FRAC_BITS) :
        load_en_b ? sat16(mul_sat_src_b >>> `FRAC_BITS) :
        is_add_b  ? sat16(add_sat_src_b) :
                    {`DATA_W{1'b0}};

    wire signed [`DATA_W-1:0] out_next2_c =
        is_mul2_b ? sat16(mul2_sat_src_b >>> `FRAC_BITS) : {`DATA_W{1'b0}};

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            out_val  <= {`DATA_W{1'b0}};
            out_val2 <= {`DATA_W{1'b0}};
        end else begin
            out_val  <= out_next_c;
            out_val2 <= out_next2_c;
        end
    end

    // out_next_exp / out_next2_exp — v1 exposed these as combinational "next"
    // outputs used by some M_Cluster paths. In v2 they are driven from stage C
    // combinational logic (same cycle as out_val register update).
    assign out_next_exp  = out_next_c;
    assign out_next2_exp = out_next2_c;

endmodule
