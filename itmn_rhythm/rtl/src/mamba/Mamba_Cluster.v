`include "_parameter.v"

// ============================================================================
// Mamba_Cluster — self-contained per-cluster Mamba S6 FSM.
//
// Decouple architecture: two instances at top-level. Each cluster owns its PE
// array (M_Cluster), H_RegFile (inside M_Cluster), LUT_Bank, Reduce16Wide, and
// FSM. Memory is exposed as module ports — top-level wires each cluster to a
// Memory_Cluster instance and routes mirror writes between the two.
//
// Group iteration:
//   CLUSTER_ID = 0 → even groups (ctr_g = 0, 2, 4, ...)
//   CLUSTER_ID = 1 → odd  groups (ctr_g = 1, 3, 5, ...)
//   Both clusters step ctr_g += 2. Each handles its half.
//
// Stage barrier:
//   Each stage's last group → S_BARRIER (combinational done_stage=1).
//   S_BARRIER waits for peer_done_stage=1, then transitions to next stage's
//   first state on the same edge both clusters observe peer done.
//
// Preserved F1/F2 optimizations:
//   F1a : MAX_FANOUT on state/cur_stage, counters.
//   F2b : wait_cnt extends PE-wait states to 3-cyc for PE_v2 drain.
//   F2d : Reduce16Wide output registered (sum_d_wide).
//   F2g : m_rd_data pipeline reg (external m_rd_data_c → internal m_rd_data).
//   F2h : KEEP on y_broadcast / y_broadcast2.
//
// Stage order per timestep: RN -> M1A -> M1B -> M2 -> M3 -> M4 -> M5 -> M6/M7
// -> M8, all ported. Byte-exact vs _goldens_itmn over all T of all 5 ITMN
// blocks (tb_Mamba_Top_5BLOCK_VERIFY).
// ============================================================================
module Mamba_Cluster #(
    parameter CLUSTER_ID = 0,
    parameter H_ADDR_W   = `H_ADDR_W,
    parameter H_DEPTH    = `H_DEPTH
)(
    input  wire         clk,
    input  wire         rst,
    input  wire         start,

    // Peer-done barrier handshake
    input  wire         peer_done_stage,
    output wire         done_stage,
    output wire         done_all,

    // Workload shape
    input  wire [9:0]   T_MAX,
    input  wire [8:0]   CH_OUT,
    input  wire [8:0]   CH_M,
    input  wire [7:0]   DT_RANK,
    input  wire [3:0]   N_STATE_GRP,
    input  wire         USE_M5,
    input  wire [4:0]   XP_OUT_GRP_IN,
    input  wire         PHASE_INC,      // sampled on start: 1 = INC phase (P1 + inception), 0 = Mamba t-loop
    input  wire [8:0]   CH_IN,          // block input channel groups (d_in/16) for P1
    input  wire         FIN_EN,         // Mamba phase: fuse FIN into M8 (ITM block output -> INC_OUT)
    input  wire         POOL_OUT,       // with FIN_EN: MaxPool1d(2,2) the block output in place
    input  wire         ENC_EN,         // INC phase starts with the encoder (block 0)
    input  wire [1:0]   INC_SPLIT,      // INC phase: 0 whole, 1 = P1..branch 3, 2 = branch 4 only
    input  wire         GAP_EN,         // with FIN_EN: GAP over T, then FC head (block 4)
    input  wire [15:0]  GAP_INV,        // round(2^15 / T) for the GAP mean

    // --- Memory interface (top-level routes to local Memory_Cluster) ---
    // Main-RAM read (port_b). Data comes back combinationally; cluster's
    // internal F2g pipeline reg registers it before FSM consumes.
    output reg  [14:0]  m_rd_addr,
    input  wire [`NUM_LANES*`DATA_W-1:0] m_rd_data_c,

    // Main-RAM write (local). Top-level fans this out as xc mirror to peer.
    output reg          m_we,
    output reg  [14:0]  m_wr_addr,
    output reg  [`NUM_LANES*`DATA_W-1:0] m_wr_data,
    output reg          m_local,    // this write is not mirrored to the peer (MP3)

    // Weight bank 2R
    output reg  [14:0]  w_rd_addr,
    output reg  [14:0]  w_rd_addr2,
    input  wire [`NUM_LANES*`DATA_W-1:0] w_rd_data,
    input  wire [`NUM_LANES*`DATA_W-1:0] w_rd_data2,

    // Const RAM
    output reg  [14:0]  const_rd_addr,
    input  wire [`NUM_LANES*`DATA_W-1:0] const_rd_data
);

    // ------------------------------------------------------------------------
    // Workload-derived wires
    // ------------------------------------------------------------------------
    wire [9:0]  ch_m_act = (CH_M == 9'd0) ? 8'd128 : CH_M;
    wire [13:0] d_inner  = {ch_m_act, 4'b0};
    // h_init_limit: zero every H address M6 can read (see m6_c). This
    // cluster owns d_inner/2 channels: dense {g_bank_idx, ctr_l} when
    // N_STATE_GRP==1, else {g_bank_idx, ctr_l, ctr_s}. Bounds are rounded up
    // to d_inner and d_inner*8 so an odd group count is still covered.
    wire [17:0] h_init_limit = (N_STATE_GRP == 4'd1) ? {4'b0, d_inner}
                                                     : {d_inner, 3'b0};
    wire [12:0] d_model  = {CH_OUT, 4'b0};
    wire [9:0]  t_last   = T_MAX - 10'd1;
    // log2(CH_OUT) for RMSNorm's mean shift; d_model must be a power of 2.
    wire [3:0]  log2_dm  =
        (CH_OUT == 9'd4)   ? 4'd2  :
        (CH_OUT == 9'd8)   ? 4'd3  :
        (CH_OUT == 9'd16)  ? 4'd4  :
        (CH_OUT == 9'd32)  ? 4'd5  :
        (CH_OUT == 9'd64)  ? 4'd6  :
        (CH_OUT == 9'd128) ? 4'd7  :
                             4'd8;
    wire [5:0]  rn_total_shift = {2'b0, log2_dm} + 6'd19;
    wire [4:0]  XP_OUT_GRP = (XP_OUT_GRP_IN == 5'd0) ? 5'd3 : XP_OUT_GRP_IN;

    localparam [14:0] PT_X_NORM        = `PT_X_NORM;
    localparam [14:0] PT_X_PROJ        = `PT_X_PROJ;
    localparam [14:0] PT_Y_GATED       = `PT_Y_GATED;
    localparam [14:0] PT_X_CONV        = `PT_X_CONV;
    localparam [14:0] PT_U             = `PT_U;
    localparam [14:0] PT_Y_SSM         = `PT_Y_SSM;
    localparam [14:0] PT_DELTA         = `PT_DELTA;
    localparam [14:0] PT_Z_GATE        = `PT_Z_GATE;
    localparam [14:0] PT_X_INNER_CIRC  = `PT_X_INNER_CIRC;
    localparam [14:0] PT_INPUT         = `PT_INPUT;
    localparam [14:0] PT_MAMBA_OUT     = `PT_MAMBA_OUT;
    localparam [14:0] PT_X_IN          = `PT_X_IN;
    localparam [14:0] PT_INC_OUT       = `PT_INC_OUT;
    localparam [14:0] PT_MP3           = `PT_MP3;
    localparam [14:0] PT_BOT           = `PT_BOT;
    localparam [14:0] W_BOT_BASE       = `W_BOT_BASE;
    localparam [14:0] W_B1_BASE        = `W_B1_BASE;
    localparam [14:0] W_B2_BASE        = `W_B2_BASE;
    localparam [14:0] W_B3_BASE        = `W_B3_BASE;
    localparam [14:0] W_B4_BASE        = `W_B4_BASE;
    localparam [14:0] W_B4_SPLIT_BASE  = `W_B4_SPLIT_BASE;
    localparam [14:0] W_ENC_BASE       = `W_ENC_BASE;
    localparam [14:0] PT_ENC_IN        = `PT_ENC_IN;
    localparam [14:0] PT_GAP           = `PT_GAP;
    localparam [14:0] PT_LOGITS        = `PT_LOGITS;
    localparam [14:0] W_FC_BASE        = `W_FC_BASE;
    localparam [14:0] C_FC_BIAS_BASE   = `C_FC_BIAS_BASE;
    localparam [14:0] C_ENC_BIAS_BASE  = `C_ENC_BIAS_BASE;
    localparam [14:0] W_P1_BASE        = `W_P1_BASE;
    localparam [14:0] C_P1_BIAS_BASE   = `C_P1_BIAS_BASE;
    localparam [14:0] C_INC_SCALE_BASE = `C_INC_SCALE_BASE;
    localparam [14:0] C_INC_SHIFT_BASE = `C_INC_SHIFT_BASE;
    localparam [14:0] W_INPROJ_X_BASE  = `W_INPROJ_X_BASE;
    localparam [14:0] W_INPROJ_Z_BASE  = `W_INPROJ_Z_BASE;
    localparam [14:0] W_OUTPROJ_BASE   = `W_OUTPROJ_BASE;
    localparam [14:0] W_DW_BASE        = `W_DW_BASE;
    localparam [14:0] W_XPROJ_BASE     = `W_XPROJ_BASE;
    localparam [14:0] W_DTPROJ_BASE    = `W_DTPROJ_BASE;
    localparam [14:0] W_A_BASE         = `W_A_BASE;
    localparam [14:0] C_W_NORM_BASE    = `C_W_NORM_BASE;
    localparam [14:0] C_B_DW_BASE      = `C_B_DW_BASE;
    localparam [14:0] C_B_DT_BASE      = `C_B_DT_BASE;
    localparam [14:0] C_D_PARAM_BASE   = `C_D_PARAM_BASE;

    // ModelSim doesn't accept bit-select on macro expansions
    // (`LANE_MAX = `NUM_LANES-1 = integer expr).  Mirror it as a sized
    // localparam so FSM comparisons stay portable.
    localparam [3:0] LANE_LAST = `LANE_MAX;

    localparam [4:0] STG_M1A = `STG_M1A;
    localparam [4:0] STG_M1B = `STG_M1B;
    localparam [4:0] STG_M2  = `STG_M2;
    localparam [4:0] STG_M3  = `STG_M3;
    localparam [4:0] STG_M4  = `STG_M4;
    localparam [4:0] STG_M5  = `STG_M5;
    localparam [4:0] STG_M6  = `STG_M6;
    localparam [4:0] STG_M7  = `STG_M7;
    localparam [4:0] STG_M8  = `STG_M8;
    localparam [4:0] STG_RN  = `STG_RN;
    localparam [4:0] STG_P1  = `STG_P1;
    localparam [4:0] STG_MP3 = `STG_MP3;
    localparam [4:0] STG_B1  = `STG_B1;
    localparam [4:0] STG_BOT = `STG_BOT;
    localparam [4:0] STG_B2  = `STG_B2;
    localparam [4:0] STG_B3  = `STG_B3;
    localparam [4:0] STG_B4  = `STG_B4;
    localparam [4:0] STG_ENC = `STG_ENC;
    localparam [4:0] STG_GAP = `STG_GAP;
    localparam [4:0] STG_FC  = `STG_FC;

    // ------------------------------------------------------------------------
    // State constants (preserve numbering from Mamba_Top for diff-friendliness).
    // S_BARRIER (7'd120) is new (per-cluster stage synchronization).
    // ------------------------------------------------------------------------
    localparam [6:0] S_IDLE      = 7'd0;
    localparam [6:0] S_H_INIT    = 7'd1;
    localparam [6:0] S_MAC1      = 7'd2;
    localparam [6:0] S_MAC2      = 7'd3;
    localparam [6:0] S_MAC4      = 7'd4;
    localparam [6:0] S_RN1       = 7'd6;
    localparam [6:0] S_RN2       = 7'd7;
    localparam [6:0] S_RN3       = 7'd8;
    localparam [6:0] S_RN4       = 7'd9;
    localparam [6:0] S_RN5       = 7'd10;
    localparam [6:0] S_RN6       = 7'd12;
    localparam [6:0] S_RN7       = 7'd13;
    localparam [6:0] S_RN8       = 7'd14;
    localparam [6:0] S_RN9       = 7'd15;
    localparam [6:0] S_RN10      = 7'd16;
    localparam [6:0] S_RN11      = 7'd17;
    localparam [6:0] S_RN12      = 7'd18;
    localparam [6:0] S_RN13      = 7'd19;
    localparam [6:0] S_M2_1      = 7'd21;
    localparam [6:0] S_M2_2      = 7'd22;
    localparam [6:0] S_M2_3      = 7'd23;
    localparam [6:0] S_M2_4      = 7'd24;
    localparam [6:0] S_M2_5      = 7'd27;
    localparam [6:0] S_M2_6      = 7'd28;
    localparam [6:0] S_M2_7      = 7'd29;
    localparam [6:0] S_M3_1      = 7'd31;
    localparam [6:0] S_M5_1      = 7'd36;
    localparam [6:0] S_M5_2      = 7'd37;
    localparam [6:0] S_M5_3      = 7'd38;
    localparam [6:0] S_M5_4      = 7'd39;
    localparam [6:0] S_M5_5      = 7'd40;
    localparam [6:0] S_M5_6      = 7'd41;
    localparam [6:0] S_M5_DT_R1  = 7'd42;
    localparam [6:0] S_M5_DT_R2  = 7'd43;
    localparam [6:0] S_M5_7      = 7'd44;
    localparam [6:0] S_M5_8      = 7'd45;
    localparam [6:0] S_M5_9      = 7'd46;
    localparam [6:0] S_M6_1      = 7'd58;
    localparam [6:0] S_M6_2      = 7'd59;
    localparam [6:0] S_M6_3      = 7'd60;
    localparam [6:0] S_M6_4      = 7'd74;
    localparam [6:0] S_M6_5      = 7'd75;
    // M6 fast-path per channel: S_M6_4 DAB → S_M6_5 drain → S_M6_6 SSM fire
    // → S_M6_8 drain → S_M6_9 h_new + Y_MAC fire → S_M6_12 drain → S_M6_13
    // → S_M6_18 y_ssm store (21 cyc; S_M6_7/10/11/16/17 and S_M7_1/2/4 were
    // removed when the h_new and y_ssm adds moved into fabric).
    localparam [6:0] S_M6_6      = 7'd76;
    localparam [6:0] S_M6_8      = 7'd99;
    localparam [6:0] S_M6_9      = 7'd82;
    localparam [6:0] S_M6_12     = 7'd87;
    localparam [6:0] S_M6_13     = 7'd88;
    localparam [6:0] S_M6_14     = 7'd89;
    localparam [6:0] S_M6_15     = 7'd101;
    localparam [6:0] S_M6_18     = 7'd92;
    localparam [6:0] S_M7_3      = 7'd50;
    localparam [6:0] S_M7_5      = 7'd53;
    localparam [6:0] S_M7_6      = 7'd54;
    localparam [6:0] S_M7_7      = 7'd55;
    localparam [6:0] S_MAC5      = 7'd98;
    localparam [6:0] S_MAC3      = 7'd102;
    localparam [6:0] S_MP_RUN    = 7'd110;   // INC: maxpool3 elementwise pass
    localparam [6:0] S_FIN       = 7'd111;   // M8 + FIN_EN: ITM block combine
    localparam [6:0] S_GAP_RUN   = 7'd112;   // block 4: GAP finalize
    localparam [6:0] S_BARRIER   = 7'd120;
    localparam [6:0] S_DONE      = 7'd127;

    // ------------------------------------------------------------------------
    // Registers
    // ------------------------------------------------------------------------
    (* MAX_FANOUT = 50 *) reg [6:0]   state;
    (* MAX_FANOUT = 50 *) reg [4:0]   cur_stage;
    reg [9:0]   t_cnt;
    reg [2:0]   wait_cnt;    // F3c: widened [1:0]→[2:0] for 5-stage PE drain
    (* MAX_FANOUT = 30 *) reg [8:0]   ctr_g;
    (* MAX_FANOUT = 30 *) reg [12:0]  ctr_k;
    (* MAX_FANOUT = 30 *) reg [1:0]   tap_cnt;
    (* MAX_FANOUT = 30 *) reg [7:0]   ctr_r;
    (* MAX_FANOUT = 30 *) reg [8:0]   m3_wr_ptr;
    reg [2:0]   ctr_load;
    (* MAX_FANOUT = 30 *) reg [2:0]   ctr_s;
    (* MAX_FANOUT = 30 *) reg [3:0]   ctr_l;
    reg [15:0]  S_reg;
    reg [15:0]  h_init_cnt;

    // After-barrier next-state latch. S_BARRIER samples what-stage-comes-next
    // decided at the previous stage's last-iter branch, then applies it on
    // the cycle peer_done_stage=1 goes high.
    reg [4:0]   next_stage_q;
    reg [6:0]   next_state_q;

    // M5/M7 latches
    reg [`NUM_LANES*`DATA_W-1:0] m5_dt_word_reg;
    reg [`NUM_LANES*`DATA_W-1:0] silu_z_reg;
    // M6 per-group y_ssm accumulator (populated per-lane in S_M6_18; consumed by M7).
    reg [`NUM_LANES*`DATA_W-1:0] m6_ssm_grp_acc;
    // M6 load registers (Mamba2 remap: w0=B[s], w1=C[s], w2=A[s]).
    reg [`NUM_LANES*`DATA_W-1:0] m6_delta_word, m6_u_word, m6_D_word;
    reg [`NUM_LANES*`DATA_W-1:0] m6_w0_reg, m6_w1_reg, m6_w2_reg;
    // Mamba1 N_STATE_GRP==1 extra PT_X_PROJ word (= ram[2]) for packed-layout
    // B/C extraction. See m6_B_word / m6_C_word wires below.
    reg [`NUM_LANES*`DATA_W-1:0] m6_w3_reg;
    // Mamba1 only: B/C are shared across all channel groups within a timestep
    // (M4 produces them once; they depend on position, not channel). Cache
    // after first-group full LOAD so later groups skip the B/C re-reads —
    // essential because M7 overwrites PT_X_PROJ (= Slot 0 alias for Y_GATED)
    // and corrupts B/C before next group's M6 would read it. Reset at every
    // timestep barrier so t>0 reloads fresh M4 output.
    reg m6_bc_cached;
    reg signed [23:0]            m6_y_ch_reg;    // widened for 8-s external accumulation
    reg signed [15:0]            m6_du_reg;      // Opt B fusion: D·u latched from MUL2
    reg                          m6_pref_c_valid; // guard for C latch at S_M6_4

    // PE cluster drive
    reg  [2:0]                        cl_op_mode;
    reg                               cl_clear_acc;
    reg  [`NUM_LANES*`DATA_W-1:0]     cl_in_W1_vec, cl_in_H_ext, cl_in_W2_vec, cl_in_X_vec;
    wire [`NUM_LANES*`DATA_W-1:0]     cl_out_vec, cl_out_next_vec;
    wire [`NUM_LANES*`DATA_W-1:0]     cl_out_vec2, cl_out_next_vec2;
    wire [`NUM_LANES*`ACC_W-1:0]      cl_acc_raw_vec;
    wire [`DATA_W+4:0]                cl_y_reduce_out;

    // H_RegFile control (inside M_Cluster via HAS_H=1)
    reg                               m6_h_from_rf_r;
    reg  [H_ADDR_W-1:0]               m6_h_rd_addr_r;
    reg                               m6_h_wr_en_r;
    reg  [H_ADDR_W-1:0]               m6_h_wr_addr_r;
    reg                               m6_h_wr_from_pe_r;
    reg  [`NUM_LANES*`DATA_W-1:0]     m6_h_wr_data_ext_r;

    // F2g pipeline reg on main-RAM read
    reg  [`NUM_LANES*`DATA_W-1:0]     m_rd_data;
    // Weight read data, 2 cycles after the address (second stage in Memory_Cluster).
    wire [`NUM_LANES*`DATA_W-1:0]     w_rd_data_r  = w_rd_data;
    wire [`NUM_LANES*`DATA_W-1:0]     w_rd_data2_r = w_rd_data2;
    // F3d.1 pipeline regs on weight-base address calc.
    reg  [14:0]                       w_grp_base_r;
    reg  [14:0]                       w_grp_base_next_r;
    // Forward declarations — defined later next to other address wires.
    wire [14:0]                       w_grp_base_next_comb;
    wire [14:0]                       barrier_mac_w_base;
    // F3e pipeline reg on t_cnt × CH_OUT multiplier for RN address path.
    reg  [14:0]                       rn_t_offset_x_r;
    wire [14:0]                       rn_t_offset_x_comb;
    wire [14:0]                       rn_t_offset_x_comb_next;
    // Forward-declare mac_last_iter_fwd for use in S_MAC5 w_grp_base_r
    // override (actual mac_last_iter wire defined later near mac_grp_count).
    wire                              mac_last_iter_fwd;

    // ------------------------------------------------------------------------
    // y-bus broadcast — scalar lane of m_rd_data replicated 16× for MAC2.
    // F2h: KEEP on broadcast prevents Vivado sharing the mux LUT across uses.
    // ------------------------------------------------------------------------
    wire [3:0]   y_lane_sel  = ctr_k[3:0];
    wire [15:0]  y_scalar    = m_rd_data[y_lane_sel*`DATA_W +: `DATA_W];
    (* keep = "true" *) wire [`NUM_LANES*`DATA_W-1:0] y_broadcast = {`NUM_LANES{y_scalar}};
    wire [3:0]   y_lane_sel2 = ctr_k[3:0] + 4'd1;
    wire [15:0]  y_scalar2   = m_rd_data[y_lane_sel2*`DATA_W +: `DATA_W];
    (* keep = "true" *) wire [`NUM_LANES*`DATA_W-1:0] y_broadcast2 = {`NUM_LANES{y_scalar2}};

    // ------------------------------------------------------------------------
    // F2g: register the external combinational main-RAM read data.
    // Effective BRAM latency becomes 2 cyc; all BRAM-wait states built for that.
    // ------------------------------------------------------------------------
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            m_rd_data         <= {`NUM_LANES*`DATA_W{1'b0}};
            w_grp_base_r      <= 15'd0;
            w_grp_base_next_r <= 15'd0;
            rn_t_offset_x_r   <= 15'd0;
        end else begin
            m_rd_data         <= m_rd_data_c;
            // F3d.1: default track combinational.  BARRIER override below.
            w_grp_base_next_r <= w_grp_base_next_comb;   // w_grp_base_r holds (see F3d.1 revised)
            // F3e: default track t_cnt*rn_x_per_t_ext.  BARRIER override on
            // M8→RN pre-computes with (t_cnt+1), matching the barrier's own
            // t_cnt<=t_cnt+1 so RN1 at next cycle sees the correct offset.
            rn_t_offset_x_r   <= rn_t_offset_x_comb;
            if (state == S_BARRIER && peer_done_stage) begin
                w_grp_base_r <= barrier_mac_w_base;
                if (cur_stage == STG_M8 && next_stage_q == STG_RN) begin
                    rn_t_offset_x_r <= rn_t_offset_x_comb_next;
                end
            end
            // Group-loopback override: at S_MAC5 write cycle when ctr_g
            // advances to ctr_g_p2, w_grp_base_r must become the next
            // group's base in the SAME cycle (not 1-cycle lag via the
            // default track).  Otherwise S_MAC2's `w_rd_addr <= mac_w_addr_k2`
            // the next cycle uses stale w_grp_base_r = previous group's base,
            // reading wrong-group weights (~22..454 LSB delta on ctr_g>0
            // M1A outputs).
            // Group-loopback override at S_MAC5 write cycle.
            // Condition: mac_last_iter signal (forward-wire aliased below).
            if (state == S_MAC5 && wait_cnt == 3'd4 && !mac_last_iter_fwd) begin
                w_grp_base_r <= w_grp_base_next_r;
            end
        end
    end

    // ------------------------------------------------------------------------
    // LUT_Bank — per-cluster (decoupled). Drives tied low until the stage
    // that uses the activation is ported.
    // ------------------------------------------------------------------------
    reg  [12:0]  rsqrt_idx_r;
    wire [15:0]  rsqrt_data;
    wire [`NUM_LANES*`DATA_W-1:0] silu_out_w, sp_out_w, exp_out_w;
    wire [`NUM_LANES*`DATA_W-1:0] silu_in_drv, sp_in_drv, exp_in_drv;

    assign silu_in_drv = (state == S_M3_1) ? m_rd_data :
                         (state == S_M7_3) ? m_rd_data :
                                              {`NUM_LANES*`DATA_W{1'b0}};
    assign sp_in_drv   = (state == S_M5_9) ? cl_out_vec : {`NUM_LANES*`DATA_W{1'b0}};
    assign exp_in_drv  = (state == S_M6_6) ? cl_out_vec : {`NUM_LANES*`DATA_W{1'b0}};

    LUT_Bank u_lut (
        .silu_in_flat  (silu_in_drv),
        .sp_in_flat    (sp_in_drv),
        .exp_in_flat   (exp_in_drv),
        .silu_out_flat (silu_out_w),
        .sp_out_flat   (sp_out_w),
        .exp_out_flat  (exp_out_w),
        .rsqrt_idx     (rsqrt_idx_r),
        .rsqrt_data    (rsqrt_data)
    );

    // ------------------------------------------------------------------------
    // H_RegFile control gating — M_Cluster drives H only during STG_M6/H_INIT.
    // ------------------------------------------------------------------------
    wire h_ctrl_active = (cur_stage == STG_M6) || (state == S_H_INIT);
    wire                              cl_h_from_rf_w     = h_ctrl_active ? m6_h_from_rf_r     : 1'b0;
    wire [H_ADDR_W-1:0]               cl_h_rd_addr_w     = h_ctrl_active ? m6_h_rd_addr_r     : {H_ADDR_W{1'b0}};
    wire                              cl_h_wr_en_w       = h_ctrl_active ? m6_h_wr_en_r       : 1'b0;
    wire [H_ADDR_W-1:0]               cl_h_wr_addr_w     = h_ctrl_active ? m6_h_wr_addr_r     : {H_ADDR_W{1'b0}};
    wire                              cl_h_wr_from_pe_w  = h_ctrl_active ? m6_h_wr_from_pe_r  : 1'b0;
    wire [`NUM_LANES*`DATA_W-1:0]     cl_h_wr_data_ext_w = h_ctrl_active ? m6_h_wr_data_ext_r : {`NUM_LANES*`DATA_W{1'b0}};

    // ------------------------------------------------------------------------
    // Single M_Cluster per Mamba_Cluster (decoupled: no mirror aux cluster).
    // ------------------------------------------------------------------------
    M_Cluster #(.H_ADDR_W(H_ADDR_W), .H_DEPTH(H_DEPTH), .HAS_H(1)) u_mc (
        .clk          (clk),
        .rst          (rst),
        .op_mode      (cl_op_mode),
        .clear_acc    (cl_clear_acc),
        .in_W1_vec    (cl_in_W1_vec),
        .in_H_ext     (cl_in_H_ext),
        .in_W2_vec    (cl_in_W2_vec),
        .in_X_vec     (cl_in_X_vec),
        .h_from_rf    (cl_h_from_rf_w),
        .h_rd_addr    (cl_h_rd_addr_w),
        .h_wr_en      (cl_h_wr_en_w),
        .h_wr_addr    (cl_h_wr_addr_w),
        .h_wr_from_pe (cl_h_wr_from_pe_w),
        .h_wr_data_ext(cl_h_wr_data_ext_w),
        .out_vec      (cl_out_vec),
        .acc_raw_vec  (cl_acc_raw_vec),
        .y_reduce_out (cl_y_reduce_out),
        .out_next_vec (cl_out_next_vec),
        .out_vec2     (cl_out_vec2),
        .out_next_vec2(cl_out_next_vec2)
    );

    // ------------------------------------------------------------------------
    // F2d + F3f: Reduce16Wide pipelined (internal stage-1 reg) + sum_d_wide
    // output reg. Total latency acc_raw_vec -> sum_d_wide = 2 cyc.
    // Drains feeding sum_d_wide (S_RN4, S_M6_12) use wait_cnt == 3'd5.
    // ------------------------------------------------------------------------
    wire signed [`ACC_W+4:0] sum_d_wide_c;
    reg  signed [`ACC_W+4:0] sum_d_wide;
    Reduce16Wide u_rw (
        .clk    (clk),
        .rst    (rst),
        .in_vec (cl_acc_raw_vec),
        .out_sum(sum_d_wide_c)
    );
    always @(posedge clk or posedge rst) begin
        if (rst) sum_d_wide <= {(`ACC_W+5){1'b0}};
        else     sum_d_wide <= sum_d_wide_c;
    end

    wire signed [`ACC_W+4:0] mean_i_signed = sum_d_wide >>> rn_total_shift;
    wire [12:0] mean_i_clip =
        (mean_i_signed < 0)         ? 13'd0    :
        (mean_i_signed > 45'sd8191) ? 13'd8191 :
                                       mean_i_signed[12:0];
    wire [`NUM_LANES*`DATA_W-1:0] S_broadcast = {`NUM_LANES{S_reg}};

    // ------------------------------------------------------------------------
    // MAC job table. Every MAC-shaped stage runs the shared S_MAC1..5 chain
    // (y[g] = W[g] . x over len inputs, 16 outputs per group, ctr_g += 2 per
    // cluster from CLUSTER_ID[0]); a stage is fully described by one row here:
    //   len        input length (x elements)
    //   grp_count  output groups of 16
    //   in_base    ram_main word holding x[0..15]
    //   w_base     ram_weight base (group stride = len, per-cluster compacted)
    //   wr_base    ram_main word for output group 0 (+ ctr_g)
    //   next stage/state after the last group (via S_BARRIER)
    //   bias       optional per-output-group bias word in ram_const, added
    //              with saturation at writeback (sat_add(sat16(acc>>11), b))
    // mac_w_base_of() is a function so S_BARRIER can pre-compute the next
    // stage's weight base from next_stage_q (F3d.1).
    //
    // Time-split (tsplit) stages are whole-sequence passes (INC phase): each
    // cluster takes t = CLUSTER_ID, +2, ... over all T and computes every
    // output group for its t, with full (uncompacted) weights. Their input and
    // output move per t by in_wpt / out_wpt words; tin_r / tout_r hold the
    // current t's bases (set at barrier release, stepped at t advance) so no
    // t multiply sits on the address path.
    // ------------------------------------------------------------------------
    function [14:0] mac_w_base_of;
        input [4:0] stg;
        case (stg)
            STG_M1A: mac_w_base_of = W_INPROJ_X_BASE;
            STG_M1B: mac_w_base_of = W_INPROJ_Z_BASE;
            STG_M4:  mac_w_base_of = W_XPROJ_BASE;
            STG_P1:  mac_w_base_of = W_P1_BASE;
            STG_B1:  mac_w_base_of = W_B1_BASE;
            STG_BOT: mac_w_base_of = W_BOT_BASE;
            STG_B2:  mac_w_base_of = W_B2_BASE;
            STG_B3:  mac_w_base_of = W_B3_BASE;
            STG_B4:  mac_w_base_of = (INC_SPLIT == `INC_SPLIT_PART2) ? W_B4_SPLIT_BASE : W_B4_BASE;
            STG_ENC: mac_w_base_of = W_ENC_BASE;
            STG_FC:  mac_w_base_of = W_FC_BASE;
            default: mac_w_base_of = W_OUTPROJ_BASE;     // STG_M8
        endcase
    endfunction

    function mac_tsplit_of;
        input [4:0] stg;
        mac_tsplit_of = (stg == STG_P1) || (stg == STG_MP3) || (stg == STG_B1) || (stg == STG_BOT) ||
                        (stg == STG_B2) || (stg == STG_B3) || (stg == STG_B4) || (stg == STG_ENC);
    endfunction

    // tsplit stages: t=0 input / output bases and words per t
    function [14:0] tsplit_in_base_of;
        input [4:0] stg;
        case (stg)
            STG_MP3: tsplit_in_base_of = PT_INPUT;       // P1 output
            STG_B1:  tsplit_in_base_of = PT_MP3;
            STG_BOT: tsplit_in_base_of = PT_INPUT;       // P1 output
            STG_B2, STG_B3, STG_B4: tsplit_in_base_of = PT_BOT;
            STG_ENC: tsplit_in_base_of = PT_ENC_IN;
            default: tsplit_in_base_of = PT_X_IN;        // STG_P1
        endcase
    endfunction
    function [14:0] tsplit_out_base_of;
        input [4:0] stg; input [8:0] ch_out;   // branch b -> words b*dim/16 of each t
        case (stg)
            STG_MP3: tsplit_out_base_of = PT_MP3;
            STG_B1:  tsplit_out_base_of = PT_INC_OUT;    // branch 1 = word 0..dim/16-1 of each t
            STG_BOT: tsplit_out_base_of = PT_BOT;
            STG_ENC: tsplit_out_base_of = PT_X_IN;
            STG_B2:  tsplit_out_base_of = PT_INC_OUT + {8'b0, ch_out[8:2]};
            STG_B3:  tsplit_out_base_of = PT_INC_OUT + {7'b0, ch_out[8:2], 1'b0};
            STG_B4:  tsplit_out_base_of = PT_INC_OUT + {7'b0, ch_out[8:2], 1'b0} + {8'b0, ch_out[8:2]};
            default: tsplit_out_base_of = PT_INPUT;      // STG_P1 -> Mamba input
        endcase
    endfunction
    function [8:0] tsplit_in_wpt_of;
        input [4:0] stg; input [8:0] ch_in; input [8:0] ch_out;
        tsplit_in_wpt_of = (stg == STG_ENC) ? 9'd1 :
                           (stg == STG_P1) ? ch_in :
                           (stg == STG_B2 || stg == STG_B3 || stg == STG_B4) ? {2'b0, ch_out[8:2]} : ch_out;
    endfunction
    function [8:0] tsplit_out_wpt_of;
        input [4:0] stg; input [8:0] ch_in; input [8:0] ch_out;
        tsplit_out_wpt_of = (stg == STG_BOT) ? {2'b0, ch_out[8:2]} :         // BOT: d_out/4 channels
                            (stg == STG_ENC) ? ch_in : ch_out;               // ENC writes the P1 input
    endfunction

    // Job table. Every field is a function of the stage (plus slow-moving
    // counters), so job_r tracks job_of(cur_stage) with a 1-cycle lag and is
    // preloaded with job_of(next_stage_q) at the barrier release, so the
    // first state of a stage already sees its row. This keeps the 20-way
    // stage decode (and the conv K*dim multiply) off every FSM path.
    // mac_w_base is kept separately below with the same preload.
    reg  [14:0] mac_w_base;
    always @(posedge clk or posedge rst)
        if (rst) mac_w_base <= 15'd0;
        else     mac_w_base <= (state == S_BARRIER && peer_done_stage) ? mac_w_base_of(next_stage_q)
                                                                   : mac_w_base_of(cur_stage);
    localparam JOB_W = 117;
    function [JOB_W-1:0] job_of;
        input [4:0] stg;
        reg [13:0] len; reg [9:0] grp; reg [14:0] inb, wrb; reg [4:0] nstg; reg [6:0] nst;
        reg ben; reg [14:0] bbase; reg conv; reg [14:0] pad; reg tsp; reg [8:0] iwpt, owpt;
        begin
            ben = 1'b0; bbase = 15'd0; conv = 1'b0; pad = 15'd0;
            tsp  = mac_tsplit_of(stg);
            iwpt = tsplit_in_wpt_of (stg, CH_IN, CH_OUT);
            owpt = tsplit_out_wpt_of(stg, CH_IN, CH_OUT);
            case (stg)
                STG_ENC: begin      // INC phase, block 0: encoder = sat_add(W_enc . raw, bias) -> X_IN
                    len   = 14'd16;           // 12 leads, zero-padded to one word
                    grp   = {1'b0, CH_IN};
                    inb   = PT_ENC_IN;
                    wrb   = PT_X_IN;
                    ben   = 1'b1;
                    bbase = C_ENC_BIAS_BASE;
                    nstg  = STG_P1;
                    nst   = S_MAC1;
                end
                STG_P1: begin       // INC phase: P1 = sat_add(W_p1 . x_in, bias) -> Mamba input
                    len   = {1'b0, CH_IN, 4'b0};
                    grp   = {1'b0, CH_OUT};
                    inb   = PT_X_IN;
                    wrb   = PT_INPUT;
                    ben   = 1'b1;
                    bbase = C_P1_BIAS_BASE;
                    nstg  = STG_MP3;
                    nst   = S_MP_RUN;
                end
                STG_MP3: begin      // elementwise pass (S_MP_RUN); only grp_count is used
                    len   = {1'b0, CH_OUT, 4'b0};
                    grp   = {1'b0, CH_OUT};
                    inb   = PT_INPUT;
                    wrb   = PT_MP3;
                    nstg  = STG_B1;
                    nst   = S_MAC1;
                end
                STG_B1: begin       // branch 1 = W_b1 . maxpool3(P1) -> INC_OUT words 0..dim/16-1
                    len   = {1'b0, CH_OUT, 4'b0};
                    grp   = {3'b0, CH_OUT[8:2]};
                    inb   = PT_MP3;
                    wrb   = PT_INC_OUT;
                    nstg  = STG_BOT;
                    nst   = S_MAC1;
                end
                STG_BOT: begin      // bottleneck = W_bot . P1 -> PT_BOT (d_out/4 channels)
                    len   = {1'b0, CH_OUT, 4'b0};
                    grp   = {3'b0, CH_OUT[8:2]};
                    inb   = PT_INPUT;
                    wrb   = PT_BOT;
                    nstg  = STG_B2;
                    nst   = S_MAC1;
                end
                // Branches 2..4: K-tap convs over BOT (dim = d_out/4 = 4*CH_OUT channels),
                // one accumulation over k = tap*dim + ci, zero outside [0, T).
                STG_B2: begin
                    len   = {CH_OUT, 2'b0} * 14'd9;   // K * dim
                    grp   = {3'b0, CH_OUT[8:2]};
                    inb   = PT_BOT;
                    wrb   = PT_INC_OUT;
                    pad   = {CH_OUT, 2'b0} * 15'd4  / 15'd16;
                    conv  = 1'b1;
                    nstg  = STG_B3;
                    nst   = S_MAC1;
                end
                STG_B3: begin
                    len   = {CH_OUT, 2'b0} * 14'd19;   // K * dim
                    grp   = {3'b0, CH_OUT[8:2]};
                    inb   = PT_BOT;
                    wrb   = PT_INC_OUT;
                    pad   = {CH_OUT, 2'b0} * 15'd9  / 15'd16;
                    conv  = 1'b1;
                    nstg  = (INC_SPLIT == `INC_SPLIT_PART1) ? stg    : STG_B4;
                    nst   = (INC_SPLIT == `INC_SPLIT_PART1) ? S_DONE : S_MAC1;
                end
                STG_B4: begin
                    len   = {CH_OUT, 2'b0} * 14'd39;   // K * dim
                    grp   = {3'b0, CH_OUT[8:2]};
                    inb   = PT_BOT;
                    wrb   = PT_INC_OUT;
                    pad   = {CH_OUT, 2'b0} * 15'd19 / 15'd16;
                    conv  = 1'b1;
                    nstg  = stg;
                    nst   = S_DONE;
                end
                STG_M1A: begin      // x_inner = W_x . x_norm -> 4-deep circular slot
                    len   = {1'b0, d_model};
                    grp   = ch_m_act;
                    inb   = PT_X_NORM;
                    wrb   = PT_X_INNER_CIRC + ({13'b0, t_cnt[1:0]} * {5'b0, ch_m_act});
                    nstg  = STG_M1B;
                    nst   = S_MAC1;
                end
                STG_M1B: begin      // z_gate = W_z . x_norm
                    len   = {1'b0, d_model};
                    grp   = ch_m_act;
                    inb   = PT_X_NORM;
                    wrb   = PT_Z_GATE;
                    nstg  = STG_M2;
                    nst   = S_M2_1;
                end
                STG_M4: begin       // x_proj = W_xp . u -> [dt, B, C, pad]
                    len   = d_inner;
                    grp   = {5'b0, XP_OUT_GRP};
                    inb   = PT_U;
                    wrb   = PT_X_PROJ;
                    nstg  = USE_M5 ? STG_M5 : STG_M6;
                    nst   = USE_M5 ? S_M5_1 : S_M6_1;
                end
                STG_M8: begin       // mamba_out = W_out . y_gated
                    len   = d_inner;
                    grp   = {1'b0, CH_OUT};
                    inb   = PT_Y_GATED;
                    // F3h: rn_t_offset_x_r (= t_cnt * CH_OUT, registered) instead
                    // of a fresh t_cnt multiply on the m_wr_addr path. It tracks
                    // the current t_cnt during M8; the BARRIER override to
                    // (t_cnt+1)*CH_OUT fires only at M8->RN exit, after the writes.
                    wrb   = PT_MAMBA_OUT + rn_t_offset_x_r;
                    nstg  = (t_cnt != t_last) ? STG_RN : GAP_EN ? STG_GAP   : stg;
                    nst   = (t_cnt != t_last) ? S_RN1  : GAP_EN ? S_GAP_RUN : S_DONE;
                end
                STG_FC: begin       // block 4 head: logits = sat_add(W_fc . gap >> 11, bias), 1 group
                    len   = {1'b0, CH_OUT, 4'b0};
                    grp   = 10'd1;           // c1 runs one dummy group into PT_LOGITS+1
                    inb   = PT_GAP;
                    wrb   = PT_LOGITS;
                    ben   = 1'b1;
                    bbase = C_FC_BIAS_BASE;
                    nstg  = stg;
                    nst   = S_DONE;
                end
                default: begin      // non-MAC stages: values unused by the chain
                    len   = {1'b0, d_model};
                    grp   = ch_m_act;
                    inb   = PT_X_NORM;
                    wrb   = PT_MAMBA_OUT + rn_t_offset_x_r;
                    nstg  = stg;
                    nst   = S_IDLE;
                end
            endcase
            job_of = {len, grp, inb, wrb, nstg, nst, ben, bbase, conv, pad, tsp, iwpt, owpt};
        end
    endfunction
    reg  [JOB_W-1:0] job_r;
    always @(posedge clk or posedge rst)
        if (rst) job_r <= {JOB_W{1'b0}};
        else     job_r <= (state == S_BARRIER && peer_done_stage) ? job_of(next_stage_q)
                                                               : job_of(cur_stage);
    wire [13:0] mac_len        = job_r[116:103];
    wire [9:0]  mac_grp_count  = job_r[102:93];
    wire [14:0] mac_in_base    = job_r[92:78];
    wire [14:0] mac_wr_base    = job_r[77:63];
    wire [4:0]  mac_next_stage = job_r[62:58];
    wire [6:0]  mac_next_state = job_r[57:51];
    wire        mac_bias_en    = job_r[50];
    wire [14:0] mac_bias_base  = job_r[49:35];
    wire        mac_conv       = job_r[34];
    wire [14:0] mac_pad_words  = job_r[33:19];
    wire        mac_tsplit     = job_r[18];
    wire [8:0]  mac_in_wpt     = job_r[17:9];
    wire [8:0]  mac_out_wpt    = job_r[8:0];
    reg  [14:0] tin_r, tout_r;           // tsplit: current t's input / output base
    // maxpool3 pass: x[t-1], x[t], x[t+1] with edges clamped (= -inf pad)
    reg  [2:0]  mp_ph;
    reg  [`NUM_LANES*`DATA_W-1:0] mp_acc;
    wire [14:0] mp_cur_addr  = tin_r + {6'b0, ctr_g};
    wire [14:0] mp_prev_addr = (t_cnt == 10'd0)            ? mp_cur_addr : mp_cur_addr - {6'b0, CH_OUT};
    wire [14:0] mp_next_addr = ({1'b0, t_cnt} + 11'd1 >= {1'b0, T_MAX}) ? mp_cur_addr : mp_cur_addr + {6'b0, CH_OUT};
    function [`NUM_LANES*`DATA_W-1:0] max_vec;
        input [`NUM_LANES*`DATA_W-1:0] a, b;
        integer i;
        for (i = 0; i < `NUM_LANES; i = i + 1)
            max_vec[i*`DATA_W +: `DATA_W] =
                ($signed(a[i*`DATA_W +: `DATA_W]) > $signed(b[i*`DATA_W +: `DATA_W]))
                ? a[i*`DATA_W +: `DATA_W] : b[i*`DATA_W +: `DATA_W];
    endfunction
    function [`NUM_LANES*`DATA_W-1:0] relu_vec;
        input [`NUM_LANES*`DATA_W-1:0] a;
        integer i;
        for (i = 0; i < `NUM_LANES; i = i + 1)
            relu_vec[i*`DATA_W +: `DATA_W] = a[(i+1)*`DATA_W-1] ? {`DATA_W{1'b0}} : a[i*`DATA_W +: `DATA_W];
    endfunction

    // FIN (ITM block output), fused into M8's writeback when FIN_EN:
    //   final = sat_add(relu(sat_add(sat16(inc*scale>>11), shift)), relu(m8))
    // written over INC_OUT[t][g]. rn_t_offset_x_r = t_cnt*CH_OUT during M8 (F3e).
    wire        fin_mode = FIN_EN && (cur_stage == STG_M8);
    wire [14:0] fin_addr = PT_INC_OUT + rn_t_offset_x_r + {6'b0, ctr_g};
    // MaxPool2 (POOL_OUT): even t stores final[t] in slot t; odd t reads
    // final[t-1] back and stores max(final[t-1], final[t]) in slot t>>1.
    // Slot t>>1 <= t-1 is always consumed already, and future inc[t'] slots
    // (t' > t) are never touched, so the compaction is safe in place.
    wire        fin_pool_odd = POOL_OUT && t_cnt[0];
    wire [14:0] fin_prev_t   = rn_t_offset_x_r - {6'b0, CH_OUT};           // (t-1)*CH_OUT
    wire [14:0] fin_prev_addr = PT_INC_OUT + fin_prev_t + {6'b0, ctr_g};
    wire [14:0] fin_pool_addr = PT_INC_OUT + {1'b0, fin_prev_t[14:1]} + {6'b0, ctr_g};
    reg  [3:0]  fin_ph;
    reg         fin_ready;
    reg  [`NUM_LANES*`DATA_W-1:0] fin_m8, fin_inc, fin_scale, fin_shift, fin_res, fin_prev, fin_a;

    // GAP (GAP_EN): each cluster sums its own groups' FIN outputs over T in
    // 25-bit lanes (|sum| <= T*32767 < 2^24 for T <= 512), indexed by ctr_g/2.
    // S_GAP_RUN then emits sat16((sum * GAP_INV) >>> 15) one lane per cycle
    // through a registered product (keeps the 25x17 multiply off the 4 ns path).
    localparam GAP_W = 25;
    reg  [`NUM_LANES*GAP_W-1:0] gap_acc [0:7];
    reg  [4:0]  gap_lane;
    reg  signed [GAP_W+17-1:0] gap_prod;
    reg  [`NUM_LANES*`DATA_W-1:0] gap_word;
    wire [GAP_W-1:0] gap_lane_sum = gap_acc[ctr_g[3:1]][gap_lane[3:0]*GAP_W +: GAP_W];   // ctr_g/2 = own group index
    reg  [GAP_W-1:0] gap_sum_r;   // registered lane-sum mux (keeps the 8:1 x 16:1 mux off the DSP input path)
    wire signed [GAP_W+17-1:0] gap_shifted = gap_prod >>> 15;
    wire [`DATA_W-1:0] gap_sat16 =
        (gap_shifted > 32767)  ? 16'h7FFF :
        (gap_shifted < -32768) ? 16'h8000 : gap_shifted[`DATA_W-1:0];
    function [`NUM_LANES*GAP_W-1:0] gap_add;
        input [`NUM_LANES*GAP_W-1:0] acc;
        input [`NUM_LANES*`DATA_W-1:0] x;
        integer i;
        for (i = 0; i < `NUM_LANES; i = i + 1)
            gap_add[i*GAP_W +: GAP_W] = acc[i*GAP_W +: GAP_W] +
                {{(GAP_W-`DATA_W){x[(i+1)*`DATA_W-1]}}, x[i*`DATA_W +: `DATA_W]};
    endfunction
    // Two-stage epilogue: ph10 registers fin_a = relu(sat(inc*scale>>11 + shift)),
    // ph11 adds relu(m8) (+ pooling max) into fin_res.
    wire [`NUM_LANES*`DATA_W-1:0] fin_a_next = relu_vec(sat_add_vec(cl_out_vec, fin_shift));
    wire [`NUM_LANES*`DATA_W-1:0] fin_final  = sat_add_vec(fin_a, relu_vec(fin_m8));
    // t + 2, except the per-cluster MP3 buffer (MP3 output, B1 input): t/2 + 1
    reg         in_compact_r, out_compact_r;
    always @(posedge clk or posedge rst)
        if (rst) begin
            in_compact_r  <= 1'b0;
            out_compact_r <= 1'b0;
        end else begin
            in_compact_r  <= (cur_stage == STG_B1);
            out_compact_r <= (cur_stage == STG_MP3);
        end
    wire [14:0] tin_next  = tin_r  + (in_compact_r  ? {6'b0, mac_in_wpt}  : {5'b0, mac_in_wpt,  1'b0});
    wire [14:0] tout_next = tout_r + (out_compact_r ? {6'b0, mac_out_wpt} : {5'b0, mac_out_wpt, 1'b0});
    // conv: element k reads word tin_r - pad*wpt + (k>>4); words outside
    // [in_base, in_base + T*wpt) are the zero padding (wpt = d_out/64: 1, 2 or 4).
    wire [14:0] mac_in_base_eff = mac_tsplit ? tin_r - mac_pad_words : mac_in_base;
    wire [14:0] conv_region_end = mac_in_base + ((mac_in_wpt == 9'd4) ? {3'b0, T_MAX, 2'b0} :
                                                 (mac_in_wpt == 9'd2) ? {4'b0, T_MAX, 1'b0} : {5'b0, T_MAX});
    wire [14:0] mac_wr_addr = (mac_tsplit ? tout_r : mac_wr_base) + {6'b0, ctr_g};

    // tsplit loop position: last group of this t, last t of this cluster
    wire        mac_g_last_in_t = ({1'b0, ctr_g} + 10'd1 >= mac_grp_count);
    wire        mac_t_last      = ({1'b0, t_cnt} + 11'd2 >= {1'b0, T_MAX});

    // Bias post-op: lane-wise saturating add of the bias word (ram_const).
    function [`NUM_LANES*`DATA_W-1:0] sat_add_vec;
        input [`NUM_LANES*`DATA_W-1:0] a, b;
        integer i;
        reg signed [`DATA_W:0] s;
        begin
            for (i = 0; i < `NUM_LANES; i = i + 1) begin
                s = $signed(a[i*`DATA_W +: `DATA_W]) + $signed(b[i*`DATA_W +: `DATA_W]);
                sat_add_vec[i*`DATA_W +: `DATA_W] =
                    (s > 17'sd32767)  ? 16'h7FFF :
                    (s < -17'sd32768) ? 16'h8000 : s[`DATA_W-1:0];
            end
        end
    endfunction

    wire [9:0]  mac_grp_last = mac_grp_count - 10'd1;
    wire [14:0] mac_len_ext  = {1'b0, mac_len};

    // Decouple: weight bank is sized per-cluster (odd/even halves). Each cluster
    // addresses its half by ctr_g/2 — same formula as shared-architecture PP mode.
    // tsplit stages hold full weights, so they index by ctr_g directly.
    wire [8:0]  g_bank_idx    = {1'b0, ctr_g[8:1]};

    // F3d.1 (revised): w_grp_base_r is event-driven. It is loaded with the
    // next stage's base at the barrier release and with w_grp_base_next_r at
    // the S_MAC5 group loopback, and holds otherwise (ctr_g is stable inside
    // the MAC2..5 loop). w_grp_base_next_r is a registered product of the
    // registered next-group index; it is first consumed >= 16 cycles after
    // any ctr_g / stage change, so the 2-cycle lag is safe.
    wire [12:0] ctr_k_p2 = ctr_k + 13'd2;
    wire [12:0] ctr_k_p4 = ctr_k + 13'd4;
    // F3b: +6 variant used by weight prefetch (shifted +1 cyc earlier so
    // w_rd_data_r — now 2-cyc latency — arrives at the same sampling edge
    // as w_rd_data did pre-F3b with 1-cyc latency).
    wire [12:0] ctr_k_p6 = ctr_k + 13'd6;

    wire [14:0] mac_rd_addr_k0 = mac_in_base_eff + {6'b0, ctr_k[12:4]};
    // The word being consumed now (ctr_k, ctr_k+1) is mac_rd_addr_k0; conv
    // zero padding = that word lies outside [in_base, region_end). Rewritten
    // as limits on the word index kw = ctr_k>>4:
    //   zero  <=>  kw < in_base - base_eff  ||  kw >= region_end - base_eff
    // base_eff is taken signed (tin_r - pad may go below 0, where the old
    // 15-bit sum wrapped above region_end: zero either way). The limits only
    // move with tin_r / the stage (barrier or S_MAC5), and the first MAC fire
    // (S_MAC3) is >= 2 cycles after either, so they are registered: the
    // per-cycle test is one 9-bit compare instead of add + two 15-bit compares
    // (post-route critical path at cf8b198).
    wire signed [16:0] conv_base_s = mac_tsplit
        ? $signed({2'b0, tin_r}) - $signed({2'b0, mac_pad_words})
        : $signed({2'b0, mac_in_base});
    reg  signed [16:0] conv_lo_r, conv_hi_r;
    always @(posedge clk or posedge rst)
        if (rst) begin
            conv_lo_r <= 17'sd0;
            conv_hi_r <= 17'sd0;
        end else begin
            conv_lo_r <= $signed({2'b0, mac_in_base})     - conv_base_s;
            conv_hi_r <= $signed({2'b0, conv_region_end}) - conv_base_s;
        end
    wire signed [16:0] conv_kw  = $signed({8'b0, ctr_k[12:4]});
    wire        conv_zero      = mac_conv && ((conv_kw < conv_lo_r) ||
                                              (conv_kw >= conv_hi_r));
    wire [`NUM_LANES*`DATA_W-1:0] mac_y1 = conv_zero ? {`NUM_LANES*`DATA_W{1'b0}} : y_broadcast;
    wire [`NUM_LANES*`DATA_W-1:0] mac_y2 = conv_zero ? {`NUM_LANES*`DATA_W{1'b0}} : y_broadcast2;
    wire [14:0] mac_rd_addr_k2 = mac_in_base_eff + {6'b0, ctr_k_p2[12:4]};
    wire [14:0] mac_rd_addr_k4 = mac_in_base_eff + {6'b0, ctr_k_p4[12:4]};
    // F2g-compat: m_rd_data is 2-cyc staged (BRAM port B reg + staging reg
    // in Mamba_Cluster). MAC loop body must look +6 ahead on m_rd_addr so
    // the fetched word is available when ctr_k[3:0] wraps. k4 lookahead was
    // sized for 1-cyc BRAM; with 2-cyc it causes iter 8/16/24 to read the
    // previous x_norm word (observed as +216 LSB M1A delta).
    wire [14:0] mac_rd_addr_k6 = mac_in_base_eff + {6'b0, ctr_k_p6[12:4]};
    wire [14:0] mac_w_addr_k0  = w_grp_base_r + {2'b0, ctr_k};
    wire [14:0] mac_w_addr_k2  = w_grp_base_r + {2'b0, ctr_k_p2};
    wire [14:0] mac_w_addr_k4  = w_grp_base_r + {2'b0, ctr_k_p4};
    wire [14:0] mac_w_addr_k6  = w_grp_base_r + {2'b0, ctr_k_p6};

    wire [8:0]  ctr_g_p2       = ctr_g + 9'd2;
    wire [8:0]  g_bank_idx_next = {1'b0, ctr_g_p2[8:1]};
    // tsplit: next group is ctr_g+1, wrapping to 0 when t advances.
    wire [8:0]  w_grp_idx_next  = mac_tsplit ? (mac_g_last_in_t ? 9'd0 : ctr_g + 9'd1)
                                             : g_bank_idx_next;
    reg  [8:0]  w_grp_idx_next_r;
    always @(posedge clk or posedge rst)
        if (rst) w_grp_idx_next_r <= 9'd0;
        else     w_grp_idx_next_r <= w_grp_idx_next;
    assign      w_grp_base_next_comb = mac_w_base + ({6'b0, w_grp_idx_next_r} * mac_len_ext);
    wire [14:0] mac_w_addr_gnext = w_grp_base_next_r;

    // BARRIER-release value: next stage's base with group index 0 (ctr_g resets
    // to CLUSTER_ID[0], or 0 for tsplit; index 0 either way).  Just the base lookup.
    assign      barrier_mac_w_base = mac_w_base_of(next_stage_q);
    // Loopback input base: same t (next group), or the next t's base.
    wire [14:0] mac_rd_addr_g0   = (mac_tsplit && mac_g_last_in_t) ? tin_next - mac_pad_words : mac_in_base_eff;

    // Last-iter check: if next step would exceed last group, we're done.
    // Covers even/odd mac_grp_count for both CLUSTER_ID values.
    //   CLUSTER_ID=0, mac_grp_count=48: last valid ctr_g=46, +2=48 >= 48 ✓
    //   CLUSTER_ID=1, mac_grp_count=48: last valid ctr_g=47, +2=49 >= 48 ✓
    //   CLUSTER_ID=0, mac_grp_count=3:  last valid ctr_g=2,  +2=4  >= 3  ✓
    //   CLUSTER_ID=1, mac_grp_count=3:  last valid ctr_g=1,  +2=3  >= 3  ✓
    //   tsplit: last group of this cluster's last t.
    wire mac_last_iter = mac_tsplit ? (mac_g_last_in_t && mac_t_last)
                                    : (ctr_g_p2 >= {1'b0, mac_grp_count[8:0]});
    assign mac_last_iter_fwd = mac_last_iter;

    // ------------------------------------------------------------------------
    // RN stage address wires.
    //   SQ loop: iterates ctr_k over d_model/16 input words. NOT group-sensitive —
    //           each cluster independently sums the full d_model, producing the
    //           same mean (both read mirrored ram_main).
    //   AP loop: per-group x·g·S write to PT_X_NORM. Each cluster handles its half.
    // ------------------------------------------------------------------------
    wire [12:0] ctr_k_p1 = ctr_k + 13'd1;
    wire [9:0]  rn_x_per_t     = CH_OUT;
    wire [9:0]  rn_x_grp_last  = rn_x_per_t - 10'd1;
    wire [14:0] rn_x_per_t_ext = {5'b0, rn_x_per_t};
    // F3e: register t_cnt * rn_x_per_t_ext to split the critical path
    //   t_cnt → DSP mult → + offsets → state-mux → m_rd_addr (post-F3d.1 ~4.1 ns)
    // into:
    //   t_cnt → DSP mult → rn_t_offset_x_r D   (~2.5 ns)
    //   rn_t_offset_x_r → + offsets → state-mux → m_rd_addr (~1.5 ns)
    // Default track rn_t_offset_x_comb; BARRIER pre-computes for next t_cnt on
    // M8→RN transition (same condition that already increments t_cnt).
    assign      rn_t_offset_x_comb      = t_cnt           * rn_x_per_t_ext;
    // t_cnt + 1 registered: t_cnt last moved a whole time step before the
    // M8->RN barrier that uses this, so the DSP sees no pre-adder.
    reg  [9:0]  t_cnt_p1_r;
    always @(posedge clk or posedge rst)
        if (rst) t_cnt_p1_r <= 10'd1;
        else     t_cnt_p1_r <= t_cnt + 10'd1;
    assign      rn_t_offset_x_comb_next = t_cnt_p1_r * rn_x_per_t_ext;
    wire [14:0] rn_t_offset_x = rn_t_offset_x_r;    // alias to registered form
    // SQ (loops ctr_k = 0..rn_sq_last by +1)
    wire [14:0] rn_sq_rd_addr_k0 = PT_INPUT + rn_t_offset_x + {8'b0, ctr_k[6:0]};
    wire [14:0] rn_sq_rd_addr_k1 = PT_INPUT + rn_t_offset_x + {8'b0, ctr_k_p1[6:0]};
    wire [14:0] rn_sq_rd_addr_k2 = PT_INPUT + rn_t_offset_x + {8'b0, ctr_k_p2[6:0]};
    wire [12:0] ctr_k_p3         = ctr_k + 13'd3;
    wire [14:0] rn_sq_rd_addr_k3 = PT_INPUT + rn_t_offset_x + {8'b0, ctr_k_p3[6:0]};
    wire [10:0] rn_sq_last       = {1'b0, rn_x_grp_last};
    // AP (per-cluster step +2)
    wire [14:0] rn_ap_rd_addr_g0 = PT_INPUT + rn_t_offset_x + {6'b0, ctr_g};
    wire [14:0] rn_ap_rd_addr_g2 = PT_INPUT + rn_t_offset_x + {6'b0, ctr_g_p2};
    wire [14:0] rn_ap_c_addr_g0  = C_W_NORM_BASE + {6'b0, ctr_g};
    wire [14:0] rn_ap_c_addr_g2  = C_W_NORM_BASE + {6'b0, ctr_g_p2};
    wire [14:0] rn_wr_addr       = PT_X_NORM + {6'b0, ctr_g};
    // Last-iter: next cluster group step exceeds the full count.
    wire        rn_last_iter     = (ctr_g_p2 >= {1'b0, rn_x_per_t[8:0]});

    // ------------------------------------------------------------------------
    // M2 stage address wires — depthwise 4-tap conv per channel-group.
    // ------------------------------------------------------------------------
    wire [9:0]         inner_grp_last    = ch_m_act - 10'd1;
    wire signed [10:0] eff_t_for_tap     = {1'b0, t_cnt} - 11'd3 + {9'b0, tap_cnt};
    wire               m2_pad            = (eff_t_for_tap < 0);
    wire [1:0]         eff_t_slot        = eff_t_for_tap[1:0];
    wire [2:0]         tap_p1            = {1'b0, tap_cnt} + 3'd1;
    wire [2:0]         tap_p2            = {1'b0, tap_cnt} + 3'd2;
    wire [2:0]         tap_p3            = {1'b0, tap_cnt} + 3'd3;
    wire signed [11:0] eff_t_p1          = $signed({2'b0, t_cnt}) - 12'sd3 + $signed({9'b0, tap_p1});
    wire signed [11:0] eff_t_p2          = $signed({2'b0, t_cnt}) - 12'sd3 + $signed({9'b0, tap_p2});
    wire signed [11:0] eff_t_p3          = $signed({2'b0, t_cnt}) - 12'sd3 + $signed({9'b0, tap_p3});
    wire [1:0]         eff_t_slot_p1     = eff_t_p1[1:0];
    wire [1:0]         eff_t_slot_p2     = eff_t_p2[1:0];
    wire [1:0]         eff_t_slot_p3     = eff_t_p3[1:0];
    // Slot bases PT_X_INNER_CIRC + s*ch_m_act depend only on the configuration.
    reg  [14:0] circ_base_r [0:3];
    always @(posedge clk) begin
        circ_base_r[0] <= PT_X_INNER_CIRC;
        circ_base_r[1] <= PT_X_INNER_CIRC + {5'b0, ch_m_act};
        circ_base_r[2] <= PT_X_INNER_CIRC + {4'b0, ch_m_act, 1'b0};
        circ_base_r[3] <= PT_X_INNER_CIRC + {4'b0, ch_m_act, 1'b0} + {5'b0, ch_m_act};
    end
    wire [14:0] m2_rd_addr_tap0 = circ_base_r[eff_t_slot]    + {6'b0, ctr_g};
    wire [14:0] m2_rd_addr_tap1 = circ_base_r[eff_t_slot_p1] + {6'b0, ctr_g};
    wire [14:0] m2_rd_addr_tap2 = circ_base_r[eff_t_slot_p2] + {6'b0, ctr_g};
    wire [14:0] m2_rd_addr_tap3 = circ_base_r[eff_t_slot_p3] + {6'b0, ctr_g};
    wire [14:0] m2_w_addr_tap0 = W_DW_BASE + ({5'b0, ctr_g} * `M2_WEIGHT_STRIDE) + {13'b0, tap_cnt};
    wire [14:0] m2_w_addr_tap1 = W_DW_BASE + ({5'b0, ctr_g} * `M2_WEIGHT_STRIDE) + {12'b0, tap_p1};
    wire [14:0] m2_w_addr_tap2 = W_DW_BASE + ({5'b0, ctr_g} * `M2_WEIGHT_STRIDE) + {12'b0, tap_p2};
    wire [14:0] m2_w_addr_tap3 = W_DW_BASE + ({5'b0, ctr_g} * `M2_WEIGHT_STRIDE) + {12'b0, tap_p3};
    wire [14:0] m2_c_addr      = C_B_DW_BASE + {6'b0, ctr_g};
    wire [14:0] m2_wr_addr     = PT_X_CONV   + {6'b0, ctr_g};
    // Next-group tap-0 prefetch (decouple: step +2, so g2 variants).
    wire signed [10:0] eff_t_tap0      = {1'b0, t_cnt} - 11'd3;
    wire [1:0]         eff_t_slot_tap0 = eff_t_tap0[1:0];
    wire [14:0] m2_rd_addr_g2 = circ_base_r[eff_t_slot_tap0] + {6'b0, ctr_g_p2};
    wire [14:0] m2_w_addr_g2  = W_DW_BASE   + ({5'b0, ctr_g_p2} * `M2_WEIGHT_STRIDE);
    wire [14:0] m2_c_addr_g2  = C_B_DW_BASE + {6'b0, ctr_g_p2};
    wire        m2_last_iter  = (ctr_g_p2 >= {1'b0, ch_m_act[8:0]});

    // ------------------------------------------------------------------------
    // M3 stage addresses (streamed silu). Each cluster writes its half of
    // PT_U (even/odd positions) with 2-cyc warmup pipeline fill.
    // ------------------------------------------------------------------------
    wire [14:0] m3_rd_addr    = PT_X_CONV + {6'b0, ctr_g};
    wire [14:0] m3_wr_addr    = PT_U      + {6'b0, m3_wr_ptr};
    wire        m3_last_write = ((m3_wr_ptr + 9'd2) >= {1'b0, ch_m_act[8:0]});

    // ------------------------------------------------------------------------
    // M5 stage address wires — dt-proj MAC (ctr_r 0..DT_RANK-1) × ctr_l (16 lanes).
    //   dt_word is reloaded via S_M5_DT_R1/R2 when ctr_l wraps.
    //   Each cluster handles its half of groups (step +2).
    // ------------------------------------------------------------------------
    wire [7:0]  dt_rank_last = DT_RANK - 8'd1;
    wire [7:0]  ctr_r_p1     = ctr_r + 8'd1;
    wire [7:0]  ctr_r_p2     = ctr_r + 8'd2;
    wire [7:0]  ctr_r_p3     = ctr_r + 8'd3;
    wire [14:0] m5_dt_addr   = PT_X_PROJ + 15'd0;
    wire [15:0] m5_dt_scalar = m5_dt_word_reg[ctr_l*`DATA_W +: `DATA_W];
    wire [`NUM_LANES*`DATA_W-1:0] m5_dt_broadcast = {`NUM_LANES{m5_dt_scalar}};
    // Group weight bases W_DTPROJ_BASE + g*DT_RANK for g = ctr_g and ctr_g+2,
    // registered (the ctr_g x DT_RANK product was on the post-route critical
    // path at cf8b198). Both track their combinational value; at the S_M5_9
    // group step m5_base_r takes m5_base_g2_r in the same edge as ctr_g
    // advances, so it is never stale. After a barrier ctr_g is stable for
    // >= 3 cycles before S_M5_3 first uses m5_base_r.
    wire        m5_last_iter = (ctr_g_p2 >= {1'b0, ch_m_act[8:0]});
    wire [14:0] m5_base_c    = W_DTPROJ_BASE + ({6'b0, ctr_g}    * {7'b0, DT_RANK});
    wire [14:0] m5_base_g2_c = W_DTPROJ_BASE + ({6'b0, ctr_g_p2} * {7'b0, DT_RANK});
    reg  [14:0] m5_base_r, m5_base_g2_r;
    always @(posedge clk or posedge rst)
        if (rst) begin
            m5_base_r    <= 15'd0;
            m5_base_g2_r <= 15'd0;
        end else begin
            m5_base_g2_r <= m5_base_g2_c;
            m5_base_r    <= (state == S_M5_9 && !m5_last_iter) ? m5_base_g2_r : m5_base_c;
        end
    wire [14:0] m5_w_addr_r0 = m5_base_r + {7'b0, ctr_r};
    wire [14:0] m5_w_addr_r1 = m5_base_r + {7'b0, ctr_r_p1};
    wire [14:0] m5_w_addr_r2 = m5_base_r + {7'b0, ctr_r_p2};
    wire [14:0] m5_w_addr_r3 = m5_base_r + {7'b0, ctr_r_p3};
    wire [14:0] m5_c_addr    = C_B_DT_BASE + {6'b0, ctr_g};
    wire [14:0] m5_wr_addr   = PT_DELTA    + {6'b0, ctr_g};
    // Next-group prefetch (step +2 for decouple).
    wire [14:0] m5_w_addr_g2_r0 = m5_base_g2_r;
    wire [14:0] m5_w_addr_g2_r1 = m5_w_addr_g2_r0 + 15'd1;
    wire [14:0] m5_c_addr_g2    = C_B_DT_BASE   + {6'b0, ctr_g_p2};

    // ------------------------------------------------------------------------
    // M6 stage address wires — SSM scan with H_RegFile.
    //   LOAD slots: 0=B[s], 1=C[s], 3=delta+D, 4=u. Slot 0 also parallel-issues
    //   A[s] on weight port and h[l,s] read on H_RegFile.
    //   ctr_s inner loop (0..N_STATE_GRP-1), ctr_l mid loop (0..15).
    // ------------------------------------------------------------------------
    wire [2:0]   n_state_grp_max_w = N_STATE_GRP[2:0] - 3'd1;
    wire [10:0]  m6_channel        = {ctr_g, ctr_l};
    // H address, compact per cluster: each cluster only owns every other group,
    // so index by g_bank_idx = ctr_g/2 rather than ctr_g, and drop the stride-8
    // ctr_s field when there is one state word per channel. ITMN B4 then needs
    // 8 groups x 16 lanes = 128 words, inside the synth default H_DEPTH=256
    // (the old {ctr_g, ctr_l, ctr_s} form reached ~1016 and aliased at 9 bits).
    wire         m6_ns1            = (N_STATE_GRP == 4'd1);
    wire [2:0]   ctr_s_p1_pref     = ctr_s + 3'd1;
    wire [15:0]  m6_c              = m6_ns1 ? {4'b0, g_bank_idx[7:0], ctr_l}
                                            : {1'b0, g_bank_idx[7:0], ctr_l, ctr_s};
    wire [15:0]  m6_c_next         = m6_ns1 ? {4'b0, g_bank_idx[7:0], ctr_l}
                                            : {1'b0, g_bank_idx[7:0], ctr_l, ctr_s_p1_pref};
    wire [15:0]  m6_c_next_lane    = {4'b0, g_bank_idx[7:0], (ctr_l + 4'd1)};  // N_STATE_GRP==1 only
    // Memory layout: PT_X_PROJ holds B[0..N-1], C[0..N-1] interleaved (size = 2*N_STATE_GRP words).
    wire [14:0]  m6_B_addr_s       = PT_X_PROJ + {12'b0, ctr_s};
    wire [14:0]  m6_C_addr_s       = PT_X_PROJ + {11'b0, N_STATE_GRP} + {12'b0, ctr_s};
    // Fix #21: A address stride matches N_STATE_GRP (not hardcoded stride-8).
    // For Mamba1 (N_STATE_GRP=1), each channel has 1 state-group word => stride 1.
    // For Mamba2 (N_STATE_GRP=8), stride 8 (8 state-group words per channel).
    // Previously: hardcoded stride-8 => channels >= 32 read outside W_A region
    // for ITMN (d_inner=128, W_A fits 256 addrs). First 32 chs worked by luck.
    wire [14:0]  m6_A_stride_offset = (N_STATE_GRP == 4'd1)
                                      ? {4'b0,  m6_channel}
                                      : {1'b0,  m6_channel, 3'b0};
    wire [14:0]  m6_A_addr_s       = W_A_BASE  + m6_A_stride_offset + {12'b0, ctr_s};
    // Fix #23c: next-channel A address (for N_STATE_GRP=1 fast-reload pre-fire).
    // Only valid in the branch where N_STATE_GRP==1 and ctr_l != LANE_LAST.
    wire [10:0]  m6_channel_next_l    = {ctr_g, (ctr_l + 4'd1)};
    wire [14:0]  m6_A_addr_next_l_s0  = W_A_BASE + {4'b0, m6_channel_next_l};
    wire [14:0]  m6_B_addr_s_next  = PT_X_PROJ + {12'b0, ctr_s_p1_pref};
    wire [14:0]  m6_C_addr_s_next  = PT_X_PROJ + {11'b0, N_STATE_GRP} + {12'b0, ctr_s_p1_pref};
    wire [14:0]  m6_A_addr_s_next  = W_A_BASE  + m6_A_stride_offset + {12'b0, ctr_s_p1_pref};
    wire [14:0]  m6_delta_addr     = PT_DELTA        + {6'b0, ctr_g};
    wire [14:0]  m6_u_addr         = PT_U            + {6'b0, ctr_g};
    wire [14:0]  m6_D_addr_const   = C_D_PARAM_BASE  + {6'b0, ctr_g};

    // Packed-layout B/C extraction for Mamba1 (N_STATE_GRP==1, DT_RANK>0).
    // M4 writes x_proj as [dt(DT_RANK), B(N_STATE), C(N_STATE), pad] packed
    // across ram[0..2] (16 lanes per word). B straddles the dt_rank boundary:
    //   B[0..NUM_LANES-DT_RANK-1] = m6_w0_reg lanes DT_RANK..15
    //   B[NUM_LANES-DT_RANK..15]  = m6_w1_reg lanes 0..DT_RANK-1
    // Combined via shift: B = (w1 << (256 - dt_shift)) | (w0 >> dt_shift).
    // Same for C from (w1, w3=ram[2]). For N_STATE_GRP > 1 (Mamba2), each
    // ctr_s loads its own clean B/C word → fall back to direct m6_w0_reg.
    wire [8:0]   m6_dt_shift     = {1'b0, DT_RANK} << 4;             // DT_RANK * 16
    wire [8:0]   m6_dt_comp      = 9'd256 - m6_dt_shift;             // 256 - DT_RANK*16
    wire [`NUM_LANES*`DATA_W-1:0] m6_B_shifted =
        (m6_w1_reg << m6_dt_comp) | (m6_w0_reg >> m6_dt_shift);
    wire [`NUM_LANES*`DATA_W-1:0] m6_C_shifted =
        (m6_w3_reg << m6_dt_comp) | (m6_w1_reg >> m6_dt_shift);
    wire m6_pack_mode = (N_STATE_GRP == 4'd1) && (DT_RANK != 8'd0);
    wire [`NUM_LANES*`DATA_W-1:0] m6_B_word = m6_pack_mode ? m6_B_shifted : m6_w0_reg;
    wire [`NUM_LANES*`DATA_W-1:0] m6_C_word = m6_pack_mode ? m6_C_shifted : m6_w1_reg;

    wire [15:0]  m6_dt_scalar    = m6_delta_word[ctr_l*`DATA_W +: `DATA_W];
    wire [`NUM_LANES*`DATA_W-1:0] m6_dt_broadcast = {`NUM_LANES{m6_dt_scalar}};
    // dt of channel c+1, for the DAB overlapped into channel c's Y_MAC drain.
    wire [3:0]   ctr_l_p1        = ctr_l + 4'd1;
    wire [15:0]  m6_dt_next_scalar = m6_delta_word[ctr_l_p1*`DATA_W +: `DATA_W];
    wire [`NUM_LANES*`DATA_W-1:0] m6_dt_next_broadcast = {`NUM_LANES{m6_dt_next_scalar}};
    wire [15:0]  m6_u_scalar     = m6_u_word[ctr_l*`DATA_W +: `DATA_W];
    wire [`NUM_LANES*`DATA_W-1:0] m6_u_broadcast  = {`NUM_LANES{m6_u_scalar}};
    wire [15:0]  m6_D_scalar     = m6_D_word[ctr_l*`DATA_W +: `DATA_W];
    wire [`NUM_LANES*`DATA_W-1:0] m6_D_broadcast  = {`NUM_LANES{m6_D_scalar}};

    wire signed [`ACC_W+4:0] m6_y_ch_full = sum_d_wide >>> `FRAC_BITS;
    wire signed [15:0] m6_y_ch_sat =
        (m6_y_ch_full >  45'sd32767)  ? 16'sh7FFF :
        (m6_y_ch_full < -45'sd32768)  ? 16'sh8000 :
                                         m6_y_ch_full[15:0];
    wire signed [15:0] m6_y_ch_reg_sat =
        (m6_y_ch_reg >  24'sd32767)  ? 16'sh7FFF :
        (m6_y_ch_reg < -24'sd32768)  ? 16'sh8000 :
                                        m6_y_ch_reg[15:0];

    // Fabric replacements for two PE ADD round-trips (each was issue + 5-cyc
    // drain). Both reproduce Mamba_PE_v2 ADD exactly: 17-bit sum, sat16, no
    // shift.
    //   h_new  = sat16(T1 + T2), T1 = dA*h (out_vec), T2 = dB*u (out_vec2)
    //   y_ssm  = sat16(y_ch + D*u)
    function automatic [`DATA_W-1:0] sat_add16;
        input [`DATA_W-1:0] a, b;
        reg   [`DATA_W:0]   s;
        begin
            s = {a[`DATA_W-1], a} + {b[`DATA_W-1], b};
            sat_add16 = (s[`DATA_W] != s[`DATA_W-1])
                      ? (s[`DATA_W] ? `SAT16_MIN : `SAT16_MAX)
                      : s[`DATA_W-1:0];
        end
    endfunction

    wire [`NUM_LANES*`DATA_W-1:0] m6_h_new_w;
    genvar m6_hl;
    generate
        for (m6_hl = 0; m6_hl < `NUM_LANES; m6_hl = m6_hl + 1) begin : M6_HNEW
            assign m6_h_new_w[m6_hl*`DATA_W +: `DATA_W] =
                sat_add16(cl_out_vec [m6_hl*`DATA_W +: `DATA_W],
                          cl_out_vec2[m6_hl*`DATA_W +: `DATA_W]);
        end
    endgenerate

    // D*u: fast path latched in S_M6_12; slow path is the S_M6_14 MUL output.
    wire [15:0] m6_du_sel  = (N_STATE_GRP == 4'd1) ? m6_du_reg : cl_out_vec[15:0];
    wire [15:0] m6_y_ssm_w = sat_add16(m6_y_ch_reg_sat, m6_du_sel);

    // ------------------------------------------------------------------------
    // M7 stage address wires — per-group gate: y_gated[g] = y_ssm[g] * silu(z[g]).
    // ------------------------------------------------------------------------
    wire [14:0] m7_z_addr    = PT_Z_GATE  + {6'b0, ctr_g};
    wire [14:0] m7_y_addr    = PT_Y_SSM   + {6'b0, ctr_g};
    wire [14:0] m7_wr_addr   = PT_Y_GATED + {6'b0, ctr_g};
    wire        m7_last_iter = (ctr_g_p2 >= {1'b0, ch_m_act[8:0]});

    // ------------------------------------------------------------------------
    // Done signals: combinational from state → no handshake race.
    // ------------------------------------------------------------------------
    assign done_stage = (state == S_BARRIER);
    assign done_all   = (state == S_DONE);

    // ------------------------------------------------------------------------
    // Main FSM.
    // ------------------------------------------------------------------------
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state              <= S_IDLE;
            cur_stage          <= 5'd0;
            t_cnt              <= 10'd0;
            wait_cnt           <= 2'd0;
            ctr_g              <= 9'd0;
            ctr_k              <= 13'd0;
            tap_cnt            <= 2'd0;
            ctr_r              <= 8'd0;
            m3_wr_ptr          <= 9'd0;
            ctr_l              <= 4'd0;
            ctr_load           <= 3'd0;
            ctr_s              <= 3'd0;
            m5_dt_word_reg     <= {`NUM_LANES*`DATA_W{1'b0}};
            silu_z_reg         <= {`NUM_LANES*`DATA_W{1'b0}};
            m_rd_addr          <= 15'd0;
            m_we               <= 1'b0;
            m_local            <= 1'b0;
            m_wr_addr          <= 15'd0;
            m_wr_data          <= {`NUM_LANES*`DATA_W{1'b0}};
            w_rd_addr          <= 15'd0;
            w_rd_addr2         <= 15'd0;
            const_rd_addr      <= 15'd0;
            cl_op_mode         <= `MAMBA_PE_IDLE;
            cl_clear_acc       <= 1'b0;
            cl_in_W1_vec       <= {`NUM_LANES*`DATA_W{1'b0}};
            cl_in_H_ext        <= {`NUM_LANES*`DATA_W{1'b0}};
            cl_in_W2_vec       <= {`NUM_LANES*`DATA_W{1'b0}};
            cl_in_X_vec        <= {`NUM_LANES*`DATA_W{1'b0}};
            rsqrt_idx_r        <= 13'd0;
            S_reg              <= 16'd0;
            h_init_cnt         <= 16'd0;
            m6_h_from_rf_r     <= 1'b0;
            m6_h_rd_addr_r     <= {H_ADDR_W{1'b0}};
            m6_h_wr_en_r       <= 1'b0;
            m6_h_wr_addr_r     <= {H_ADDR_W{1'b0}};
            m6_h_wr_from_pe_r  <= 1'b0;
            m6_h_wr_data_ext_r <= {`NUM_LANES*`DATA_W{1'b0}};
            m6_ssm_grp_acc     <= {`NUM_LANES*`DATA_W{1'b0}};
            m6_delta_word      <= {`NUM_LANES*`DATA_W{1'b0}};
            m6_u_word          <= {`NUM_LANES*`DATA_W{1'b0}};
            m6_D_word          <= {`NUM_LANES*`DATA_W{1'b0}};
            m6_w0_reg          <= {`NUM_LANES*`DATA_W{1'b0}};
            m6_w1_reg          <= {`NUM_LANES*`DATA_W{1'b0}};
            m6_w3_reg          <= {`NUM_LANES*`DATA_W{1'b0}};
            m6_bc_cached       <= 1'b0;
            m6_w2_reg          <= {`NUM_LANES*`DATA_W{1'b0}};
            m6_y_ch_reg        <= 24'sd0;
            m6_du_reg          <= 16'sd0;
            m6_pref_c_valid    <= 1'b0;
            next_stage_q       <= 5'd0;
            next_state_q       <= S_IDLE;
            tin_r              <= 15'd0;
            tout_r             <= 15'd0;
            mp_ph              <= 3'd0;
            fin_ph             <= 4'd0;
            fin_ready          <= 1'b0;
            fin_m8             <= {`NUM_LANES*`DATA_W{1'b0}};
            fin_inc            <= {`NUM_LANES*`DATA_W{1'b0}};
            fin_scale          <= {`NUM_LANES*`DATA_W{1'b0}};
            fin_shift          <= {`NUM_LANES*`DATA_W{1'b0}};
            fin_res            <= {`NUM_LANES*`DATA_W{1'b0}};
            fin_prev           <= {`NUM_LANES*`DATA_W{1'b0}};
            fin_a              <= {`NUM_LANES*`DATA_W{1'b0}};
            gap_acc[0]         <= {`NUM_LANES*GAP_W{1'b0}};
            gap_acc[1]         <= {`NUM_LANES*GAP_W{1'b0}};
            gap_acc[2]         <= {`NUM_LANES*GAP_W{1'b0}};
            gap_acc[3]         <= {`NUM_LANES*GAP_W{1'b0}};
            gap_acc[4]         <= {`NUM_LANES*GAP_W{1'b0}};
            gap_acc[5]         <= {`NUM_LANES*GAP_W{1'b0}};
            gap_acc[6]         <= {`NUM_LANES*GAP_W{1'b0}};
            gap_acc[7]         <= {`NUM_LANES*GAP_W{1'b0}};
            gap_lane           <= 5'd0;
            gap_prod           <= {(GAP_W+17){1'b0}};
            gap_sum_r          <= {GAP_W{1'b0}};
            gap_word           <= {`NUM_LANES*`DATA_W{1'b0}};
            mp_acc             <= {`NUM_LANES*`DATA_W{1'b0}};
        end else begin
            // Defaults: PE idle unless a state asserts, write enable pulses low.
            cl_op_mode   <= `MAMBA_PE_IDLE;
            cl_clear_acc <= 1'b0;
            m_we         <= 1'b0;
            m_local      <= 1'b0;
            m6_h_wr_en_r <= 1'b0;

            case (state)
                // ------------------------------------------------------------
                S_IDLE: begin
                    if (start) begin
                        t_cnt      <= 10'd0;
                        ctr_g      <= {8'd0, CLUSTER_ID[0]};
                        ctr_k      <= 13'd0;
                        tap_cnt    <= 2'd0;
                        ctr_r      <= 8'd0;
                        ctr_l      <= 4'd0;
                        ctr_s      <= 3'd0;
                        h_init_cnt <= 16'd0;
                        m6_bc_cached <= 1'b0;         // new block: B/C not loaded yet
                        gap_acc[0] <= {`NUM_LANES*GAP_W{1'b0}}; gap_acc[1] <= {`NUM_LANES*GAP_W{1'b0}};
                        gap_acc[2] <= {`NUM_LANES*GAP_W{1'b0}}; gap_acc[3] <= {`NUM_LANES*GAP_W{1'b0}};
                        gap_acc[4] <= {`NUM_LANES*GAP_W{1'b0}}; gap_acc[5] <= {`NUM_LANES*GAP_W{1'b0}};
                        gap_acc[6] <= {`NUM_LANES*GAP_W{1'b0}}; gap_acc[7] <= {`NUM_LANES*GAP_W{1'b0}};
                        if (PHASE_INC) begin
                            // INC phase enters via the barrier so its release
                            // sets the tsplit counters/bases and the F3d.1
                            // weight base exactly as for any stage change.
                            next_stage_q <= ENC_EN ? STG_ENC :
                                            (INC_SPLIT == `INC_SPLIT_PART2) ? STG_B4 : STG_P1;
                            next_state_q <= S_MAC1;
                            state        <= S_BARRIER;
                        end else begin
                            cur_stage  <= STG_M6;     // tag only — H_INIT uses this gating
                            state      <= S_H_INIT;
                        end
                    end
                end

                // ------------------------------------------------------------
                // H_INIT — zero-fill local H_RegFile (per-cluster; no peer sync
                // needed since each cluster has its own H).
                S_H_INIT: begin
                    if ({2'b0, h_init_cnt} < h_init_limit) begin
                        m6_h_wr_en_r       <= 1'b1;
                        m6_h_wr_addr_r     <= h_init_cnt[H_ADDR_W-1:0];
                        m6_h_wr_from_pe_r  <= 1'b0;
                        m6_h_wr_data_ext_r <= {`NUM_LANES*`DATA_W{1'b0}};
                        h_init_cnt         <= h_init_cnt + 16'd1;
                    end else begin
                        h_init_cnt   <= 16'd0;
                        // Barrier to first stage. Mamba_Top flow:
                        //   first inference stage is RN (compute RMSNorm of input).
                        next_stage_q <= STG_RN;
                        next_state_q <= S_RN1;
                        state        <= S_BARRIER;
                    end
                end

                // ------------------------------------------------------------
                // MAC pipeline (shared by M1A/M1B/M4/M8).
                // Addresses mux on cur_stage. ctr_g iterates in +2 steps.
                S_MAC1: begin
                    m_rd_addr  <= mac_rd_addr_k0;
                    w_rd_addr  <= mac_w_addr_k0;
                    w_rd_addr2 <= mac_w_addr_k0 + 15'd1;
                    if (mac_bias_en)
                        const_rd_addr <= mac_bias_base + {6'b0, ctr_g};
                    state      <= S_MAC2;
                end

                // F3b: S_MAC2 wc=1 ALSO issues w_rd_addr <= k4 so the weight
                // pipeline is pre-filled by the time S_MAC3 reads w_rd_data_r.
                // Pre-F3b, wc=1 didn't update w_rd_addr; the extra cycle was pure
                // main-RAM wait. Post-F3b, we re-use that cycle to advance weight.
                S_MAC2: begin
                    if (wait_cnt == 2'd0) begin
                        wait_cnt   <= 2'd1;
                        w_rd_addr  <= mac_w_addr_k2;
                        w_rd_addr2 <= mac_w_addr_k2 + 15'd1;
                        m_rd_addr  <= mac_rd_addr_k2;
                        ctr_k      <= 13'd0;
                    end else begin
                        wait_cnt   <= 2'd0;
                        w_rd_addr  <= mac_w_addr_k4;             // F3b bootstrap
                        w_rd_addr2 <= mac_w_addr_k4 + 15'd1;
                        state      <= S_MAC3;
                    end
                end

                // F3b: shift weight addr from k_p4 to k_p6 to compensate for the
                // added staging-reg cycle on w_rd_data → w_rd_data_r.
                S_MAC3: begin
                    cl_in_W1_vec <= w_rd_data_r;
                    cl_in_W2_vec <= w_rd_data2_r;
                    cl_in_H_ext  <= mac_y1;
                    cl_in_X_vec  <= mac_y2;
                    cl_op_mode   <= `MAMBA_PE_MAC2;
                    cl_clear_acc <= 1'b1;
                    m_rd_addr    <= mac_rd_addr_k6;              // F2g-compat +6 lookahead
                    w_rd_addr    <= mac_w_addr_k6;               // F3b shift
                    w_rd_addr2   <= mac_w_addr_k6 + 15'd1;
                    ctr_k        <= ctr_k_p2;
                    state        <= S_MAC4;
                end

                S_MAC4: begin
                    // On exit iter (ctr_k==mac_len), suppress the MAC2 fire —
                    // F3b look-ahead reads 6 ahead which, for non-last groups,
                    // lands in the NEXT group's valid weight data (not OOR
                    // zeros). Firing another MAC2 with those wrong weights
                    // pollutes the accumulator (seen as +216 LSB delta vs
                    // golden on M1A output). Default cl_op_mode<=IDLE applies.
                    if (ctr_k != mac_len) begin
                        cl_op_mode   <= `MAMBA_PE_MAC2;
                        cl_in_W1_vec <= w_rd_data_r;
                        cl_in_W2_vec <= w_rd_data2_r;
                        cl_in_H_ext  <= mac_y1;
                        cl_in_X_vec  <= mac_y2;
                    end
                    m_rd_addr    <= mac_rd_addr_k6;              // F2g-compat +6 lookahead
                    w_rd_addr    <= mac_w_addr_k6;               // F3b shift
                    w_rd_addr2   <= mac_w_addr_k6 + 15'd1;
                    ctr_k        <= ctr_k_p2;
                    if (ctr_k == mac_len) begin
                        state <= S_MAC5;
                    end
                end

                // S_MAC5: drain PE, commit write, branch to next group or barrier.
                // F2b: 3-cyc wait for PE_v2 pipeline drain before cl_out_vec valid.
                S_MAC5: begin
                    if (wait_cnt != 3'd4) begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end else if (fin_mode && !fin_ready) begin
                        // M8 result ready: compute FIN first, then come back
                        // here (wait_cnt = 4) to commit it and branch.
                        fin_m8   <= cl_out_vec;
                        fin_ph   <= 4'd0;
                        wait_cnt <= 2'd0;
                        state    <= S_FIN;
                    end else begin
                        wait_cnt  <= 2'd0;
                        fin_ready <= 1'b0;
                        m_we      <= 1'b1;
                        m_wr_addr <= !fin_mode   ? mac_wr_addr  :
                                     fin_pool_odd ? fin_pool_addr : fin_addr;
                        if (fin_mode && GAP_EN)
                            gap_acc[g_bank_idx[2:0]] <= gap_add(gap_acc[g_bank_idx[2:0]], fin_res);
                        m_wr_data <= fin_mode    ? fin_res :
                                     mac_bias_en ? sat_add_vec(cl_out_vec, const_rd_data)
                                                 : cl_out_vec;
                        if (mac_last_iter) begin
                            // Reset counters to this cluster's start for next stage.
                            ctr_g <= {8'd0, CLUSTER_ID[0]};
                            ctr_k <= 13'd0;
                            // Next stage comes from the MAC job table; the
                            // transition happens in S_BARRIER once peer catches up.
                            next_stage_q <= mac_next_stage;
                            next_state_q <= mac_next_state;
                            state        <= S_BARRIER;
                        end else begin
                            if (mac_tsplit) begin
                                // Next group of this t, or group 0 of t+2.
                                ctr_g <= mac_g_last_in_t ? 9'd0 : ctr_g + 9'd1;
                                if (mac_g_last_in_t) begin
                                    t_cnt  <= t_cnt + 10'd2;
                                    tin_r  <= tin_next;
                                    tout_r <= tout_next;
                                end
                                if (mac_bias_en)
                                    const_rd_addr <= mac_bias_base +
                                        (mac_g_last_in_t ? 15'd0 : {6'b0, ctr_g} + 15'd1);
                            end else begin
                                ctr_g      <= ctr_g_p2;
                            end
                            ctr_k      <= 13'd0;
                            m_rd_addr  <= mac_rd_addr_g0;
                            w_rd_addr  <= mac_w_addr_gnext;
                            w_rd_addr2 <= mac_w_addr_gnext + 15'd1;
                            state      <= S_MAC2;
                        end
                    end
                end

                // ------------------------------------------------------------
                // GAP finalize (block 4): for each own group (ctr_g from
                // CLUSTER_ID, +2), lanes 0..15: gap_prod <= sum*INV (registered),
                // next cycle sat16(>>>15) into gap_word; after lane 15 write
                // PT_GAP + ctr_g. Then barrier -> FC.
                S_GAP_RUN: begin
                    gap_lane <= gap_lane + 5'd1;
                    gap_sum_r <= gap_lane_sum;                       // stage 1: select lane
                    if (gap_lane >= 5'd1 && gap_lane <= 5'd16)
                        gap_prod <= $signed(gap_sum_r) * $signed({1'b0, GAP_INV});   // stage 2
                    if (gap_lane >= 5'd2)
                        gap_word[(gap_lane - 5'd2)*`DATA_W +: `DATA_W] <= gap_sat16; // stage 3
                    if (gap_lane == 5'd18) begin
                        gap_lane  <= 5'd0;
                        m_we      <= 1'b1;
                        m_wr_addr <= PT_GAP + {6'b0, ctr_g};
                        m_wr_data <= gap_word;
                        if (ctr_g_p2 >= {1'b0, CH_OUT[8:0]}) begin
                            next_stage_q <= STG_FC;
                            next_state_q <= S_MAC1;
                            state        <= S_BARRIER;
                        end else begin
                            ctr_g <= ctr_g_p2;
                        end
                    end
                end

                // ------------------------------------------------------------
                // FIN: reads return 3 cyc (main) / 2 cyc (const) after issue.
                //   ph0 issue INC_OUT[t][g] + scale[g]; ph1 issue shift[g]
                //   ph2 latch scale; ph3 latch shift + inc; ph4 PE MUL inc*scale
                //   ph5..9 PE drain; ph10 fabric +shift/relu/+relu(m8) -> fin_res,
                //   then back to S_MAC5 (wait_cnt = 4) to commit and branch.
                S_FIN: begin
                    fin_ph <= fin_ph + 4'd1;
                    case (fin_ph)
                        4'd0: begin
                            m_rd_addr     <= fin_addr;
                            const_rd_addr <= C_INC_SCALE_BASE + {6'b0, ctr_g};
                        end
                        4'd1: const_rd_addr <= C_INC_SHIFT_BASE + {6'b0, ctr_g};
                        4'd2: begin
                            fin_scale <= const_rd_data;
                            if (fin_pool_odd) m_rd_addr <= fin_prev_addr;   // final[t-1]
                        end
                        4'd3: begin
                            fin_shift <= const_rd_data;
                            fin_inc   <= m_rd_data;
                        end
                        4'd5: fin_prev <= m_rd_data;                 // issued at ph2
                        4'd4: begin
                            cl_op_mode   <= `MAMBA_PE_MUL;
                            cl_in_W1_vec <= fin_inc;
                            cl_in_H_ext  <= fin_scale;
                        end
                        4'd10: fin_a <= fin_a_next;
                        4'd11: begin
                            fin_res   <= fin_pool_odd ? max_vec(fin_prev, fin_final) : fin_final;
                            fin_ready <= 1'b1;
                            fin_ph    <= 4'd0;
                            wait_cnt  <= 3'd4;
                            state     <= S_MAC5;
                        end
                        default: ;
                    endcase
                end

                // ------------------------------------------------------------
                // MP3 (INC): out[t][g] = max(x[t-1], x[t], x[t+1]) lane-wise,
                // edges clamped. Reads return 3 cycles after issue, so phases
                // 0-2 issue t-1, t, t+1 and phases 3-5 fold them; phase 5
                // writes and steps (g, t) like a tsplit MAC loopback.
                S_MP_RUN: begin
                    mp_ph <= mp_ph + 3'd1;
                    case (mp_ph)
                        3'd0: m_rd_addr <= mp_prev_addr;
                        3'd1: m_rd_addr <= mp_cur_addr;
                        3'd2: m_rd_addr <= mp_next_addr;
                        3'd3: mp_acc    <= m_rd_data;
                        3'd4: mp_acc    <= max_vec(mp_acc, m_rd_data);
                        default: begin
                            mp_ph     <= 3'd0;
                            m_we      <= 1'b1;
                            m_local   <= 1'b1;
                            m_wr_addr <= tout_r + {6'b0, ctr_g};
                            m_wr_data <= max_vec(mp_acc, m_rd_data);
                            if (mac_g_last_in_t) begin
                                ctr_g <= 9'd0;
                                if (mac_t_last) begin
                                    next_stage_q <= mac_next_stage;
                                    next_state_q <= mac_next_state;
                                    state        <= S_BARRIER;
                                end else begin
                                    t_cnt  <= t_cnt + 10'd2;
                                    tin_r  <= tin_next;
                                    tout_r <= tout_next;
                                end
                            end else begin
                                ctr_g <= ctr_g + 9'd1;
                            end
                        end
                    endcase
                end

                // ------------------------------------------------------------
                // S_BARRIER — assert done_stage (combinational) and wait for
                // peer. On peer_done_stage=1, apply the next_stage_q/next_state_q
                // transition. If next_state_q is S_DONE, special-case: both
                // clusters go to DONE together, carrying t_cnt+1 if not last-t.
                S_BARRIER: begin
                    if (peer_done_stage) begin
                        cur_stage <= next_stage_q;
                        state     <= next_state_q;
                        // STG_M8 → STG_RN implies t_cnt++ (new timestep).
                        // Also clear m6_bc_cached so next timestep's M6 reloads
                        // fresh B/C from the new M4 output.
                        if (next_stage_q == STG_RN && cur_stage == STG_M8) begin
                            t_cnt        <= t_cnt + 10'd1;
                            m6_bc_cached <= 1'b0;
                        end
                        // Pre-issue addresses for stages that need data on their
                        // first state (vs mid-flow stages that issue in state 1).
                        //   S_M5_1 needs dt word already in BRAM pipe.
                        if (next_state_q == S_M5_1) begin
                            m_rd_addr <= m5_dt_addr;
                        end
                        // Reset per-stage counters.
                        ctr_g    <= {8'd0, CLUSTER_ID[0]};
                        ctr_k    <= 13'd0;
                        ctr_l    <= 4'd0;
                        ctr_s    <= 3'd0;
                        ctr_r    <= 8'd0;
                        tap_cnt  <= 2'd0;
                        ctr_load <= 3'd0;
                        wait_cnt <= 2'd0;
                        // tsplit stage: all groups from 0, t from CLUSTER_ID,
                        // and the t bases for this cluster's first t.
                        if (mac_tsplit_of(next_stage_q)) begin
                            ctr_g  <= 9'd0;
                            t_cnt  <= {9'd0, CLUSTER_ID[0]};
                            tin_r  <= tsplit_in_base_of(next_stage_q) +
                                      ((CLUSTER_ID[0] && next_stage_q != STG_B1) ?
                                       {6'b0, tsplit_in_wpt_of(next_stage_q, CH_IN, CH_OUT)} : 15'd0);
                            tout_r <= tsplit_out_base_of(next_stage_q, CH_OUT) +
                                      ((CLUSTER_ID[0] && next_stage_q != STG_MP3) ?
                                       {6'b0, tsplit_out_wpt_of(next_stage_q, CH_IN, CH_OUT)} : 15'd0);
                        end
                    end
                end

                // ------------------------------------------------------------
                // Terminal: inference complete. On next `start` pulse, jump
                // DIRECTLY to S_H_INIT (bypass IDLE) so a 1-cyc start pulse
                // from the TB restarts cleanly without a 2nd setup cycle.
                S_DONE: begin
                    if (start) begin
                        t_cnt      <= 10'd0;
                        ctr_g      <= {8'd0, CLUSTER_ID[0]};
                        ctr_k      <= 13'd0;
                        tap_cnt    <= 2'd0;
                        ctr_r      <= 8'd0;
                        ctr_l      <= 4'd0;
                        ctr_s      <= 3'd0;
                        h_init_cnt <= 16'd0;
                        // The last timestep of the previous block left this set
                        // (it is only cleared on the M8->RN barrier), so block
                        // b+1's t=0 skipped the B/C load and reused block b's.
                        m6_bc_cached <= 1'b0;
                        gap_acc[0] <= {`NUM_LANES*GAP_W{1'b0}}; gap_acc[1] <= {`NUM_LANES*GAP_W{1'b0}};
                        gap_acc[2] <= {`NUM_LANES*GAP_W{1'b0}}; gap_acc[3] <= {`NUM_LANES*GAP_W{1'b0}};
                        gap_acc[4] <= {`NUM_LANES*GAP_W{1'b0}}; gap_acc[5] <= {`NUM_LANES*GAP_W{1'b0}};
                        gap_acc[6] <= {`NUM_LANES*GAP_W{1'b0}}; gap_acc[7] <= {`NUM_LANES*GAP_W{1'b0}};
                        if (PHASE_INC) begin
                            next_stage_q <= ENC_EN ? STG_ENC :
                                            (INC_SPLIT == `INC_SPLIT_PART2) ? STG_B4 : STG_P1;
                            next_state_q <= S_MAC1;
                            state        <= S_BARRIER;
                        end else begin
                            cur_stage  <= STG_M6;
                            state      <= S_H_INIT;
                        end
                    end
                end

                // ------------------------------------------------------------
                // RN — RMSNorm. SQ (sum of squares) → SCALE (rsqrt) → AP (x*g*S).
                //   Both clusters compute SQ independently over the full input
                //   (same mirrored data → same mean). AP splits groups by cluster.
                S_RN1: begin
                    ctr_k     <= 13'd0;
                    m_rd_addr <= rn_sq_rd_addr_k0;
                    state     <= S_RN2;
                end

                // Read data arrives 3 cyc after the address (BRAM OREG + F2g
                // staging reg), so words 0,1,2 are issued in RN1, RN2, RN2 and
                // RN3 keeps the address 3 words ahead of the word it consumes.
                // The hold cycle must advance the address: re-issuing word 1
                // summed {0,1,1,2} instead of {0,1,2,3}, which the >>21 floor
                // hid at t=0 but gave a ~7% wrong rsqrt from t=1 onward.
                S_RN2: begin
                    if (wait_cnt != 3'd1) begin
                        wait_cnt  <= wait_cnt + 3'd1;
                        m_rd_addr <= rn_sq_rd_addr_k1;
                    end else begin
                        wait_cnt  <= 3'd0;
                        m_rd_addr <= rn_sq_rd_addr_k2;
                        state     <= S_RN3;
                    end
                end

                S_RN3: begin
                    cl_op_mode   <= `MAMBA_PE_MAC;
                    cl_clear_acc <= (ctr_k == 13'd0);
                    cl_in_W1_vec <= m_rd_data;
                    cl_in_H_ext  <= m_rd_data;
                    m_rd_addr    <= rn_sq_rd_addr_k3;
                    ctr_k        <= ctr_k_p1;
                    if (ctr_k == rn_sq_last) state <= S_RN4;
                end

                // F2b/F3a drain + F3f: +1 cyc for Reduce16Wide pipeline reg.
                // S_RN5 reads mean_i_clip (sum_d_wide) which is now 2-cyc latency.
                S_RN4: begin
                    if (wait_cnt == 3'd5) begin
                        wait_cnt <= 2'd0;
                        state    <= S_RN5;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                S_RN5: begin
                    rsqrt_idx_r <= mean_i_clip;
                    state       <= S_RN6;
                end

                S_RN6: begin
                    S_reg <= rsqrt_data;
                    ctr_g <= {8'd0, CLUSTER_ID[0]};
                    state <= S_RN7;
                end

                S_RN7: begin
                    m_rd_addr     <= rn_ap_rd_addr_g0;
                    const_rd_addr <= rn_ap_c_addr_g0;
                    state         <= S_RN8;
                end

                // F2g fix: m_rd_data is 2-cyc latency (BRAM port B reg +
                // staging reg in Mamba_Cluster).  S_RN8 must hold 1 extra
                // cycle so S_RN9 reads valid x.  Matches the S_RN2 pattern
                // used in the SQ phase.
                S_RN8: begin
                    if (wait_cnt != 2'd1) begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end else begin
                        wait_cnt <= 2'd0;
                        state    <= S_RN9;
                    end
                end

                // S_RN9 fires PE MUL(x, g). Output (x*g) goes to S_RN11 for *S.
                S_RN9: begin
                    cl_op_mode   <= `MAMBA_PE_MUL;
                    cl_in_W1_vec <= m_rd_data;
                    cl_in_H_ext  <= const_rd_data;
                    state        <= S_RN10;
                end

                // F2b: PE_v2 drain before cl_out_vec valid.
                S_RN10: begin
                    if (wait_cnt == 3'd4) begin
                        wait_cnt <= 2'd0;
                        state    <= S_RN11;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                // S_RN11 fires PE MUL((x*g), S). Prefetches next-group x and g
                // concurrently (unless this is the cluster's last group).
                S_RN11: begin
                    cl_op_mode   <= `MAMBA_PE_MUL;
                    cl_in_W1_vec <= cl_out_vec;
                    cl_in_H_ext  <= S_broadcast;
                    if (!rn_last_iter) begin
                        m_rd_addr     <= rn_ap_rd_addr_g2;
                        const_rd_addr <= rn_ap_c_addr_g2;
                    end
                    state <= S_RN12;
                end

                S_RN12: begin
                    if (wait_cnt == 3'd4) begin
                        wait_cnt <= 2'd0;
                        state    <= S_RN13;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                // S_RN13: commit x_norm[g] = x*g*S. Last iter → barrier → M1A.
                S_RN13: begin
                    m_we      <= 1'b1;
                    m_wr_addr <= rn_wr_addr;
                    m_wr_data <= cl_out_vec;
                    if (rn_last_iter) begin
                        ctr_g        <= {8'd0, CLUSTER_ID[0]};
                        ctr_k        <= 13'd0;
                        next_stage_q <= STG_M1A;
                        next_state_q <= S_MAC1;
                        state        <= S_BARRIER;
                    end else begin
                        ctr_g <= ctr_g_p2;
                        state <= S_RN9;
                    end
                end
                // ------------------------------------------------------------
                // M2 — depthwise 4-tap conv. Per channel-group independent.
                // Each cluster iterates its half (ctr_g += 2, start at CLUSTER_ID[0]).
                S_M2_1: begin
                    tap_cnt       <= 2'd0;
                    m_rd_addr     <= m2_rd_addr_tap0;
                    w_rd_addr     <= m2_w_addr_tap0;
                    const_rd_addr <= m2_c_addr;      // bias prefetch — held through MAC
                    state         <= S_M2_2;
                end

                // F2g + F3b: S_M2_2 wc=1 pre-fires main-RAM tap2 AND weight tap2
                // so iter 2 of S_M2_3 sees the right data via the 3-cycle
                // pipeline. (Previously fired mac_w_addr_k4, a MAC-stage macro
                // that was a copy-paste miss; harmless at t=0 because m2_pad=1
                // zeros cl_in_H_ext for iter 2, but wrong for t≥4.)
                S_M2_2: begin
                    if (wait_cnt == 2'd0) begin
                        wait_cnt  <= 2'd1;
                        m_rd_addr <= m2_rd_addr_tap1;
                        w_rd_addr <= m2_w_addr_tap1;
                    end else begin
                        wait_cnt  <= 2'd0;
                        m_rd_addr <= m2_rd_addr_tap2;       // F2g bootstrap: iter 2 reads this
                        w_rd_addr <= m2_w_addr_tap2;        // F3b bootstrap: iter 2 reads this
                        state     <= S_M2_3;
                    end
                end

                // 4-tap MAC loop (one MAC per cycle; tap_cnt rolls over at 3).
                // F2g: main-RAM and weight pipelines are both 3-cycle visible
                // latency (BRAM 1-cyc + staging reg 1-cyc + 1-cyc NBA settle).
                // Each iter fires the addr for +3 iters ahead so iter N sees
                // the data N-ago's fire. The last 3 fires (iter 1,2,3 → iter
                // 4,5,6 look-ahead) overflow the 4-tap range; weight RAM at
                // those slots is either 0 or stale, not sampled (iter beyond
                // 3 don't exist). Main-RAM circular-slot wraparound is fine.
                S_M2_3: begin
                    cl_op_mode   <= `MAMBA_PE_MAC;
                    cl_clear_acc <= (tap_cnt == 2'd0);
                    cl_in_W1_vec <= w_rd_data_r;
                    cl_in_H_ext  <= m2_pad ? {`NUM_LANES*`DATA_W{1'b0}} : m_rd_data;
                    m_rd_addr    <= m2_rd_addr_tap3;        // F2g: +3 lookahead
                    w_rd_addr    <= m2_w_addr_tap3;         // F3b: +3 lookahead
                    tap_cnt      <= tap_p1[1:0];
                    if (tap_cnt == 2'd3) state <= S_M2_4;
                end

                // F2b: PE_v2 drain (bias already on const bus).
                S_M2_4: begin
                    if (wait_cnt == 3'd4) begin
                        wait_cnt <= 2'd0;
                        state    <= S_M2_5;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                // Bias add: conv_sum + bias via PE ADD.
                S_M2_5: begin
                    cl_op_mode   <= `MAMBA_PE_ADD;
                    cl_in_W1_vec <= cl_out_vec;
                    cl_in_H_ext  <= const_rd_data;
                    state        <= S_M2_6;
                end

                S_M2_6: begin
                    if (wait_cnt == 3'd4) begin
                        wait_cnt <= 2'd0;
                        state    <= S_M2_7;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                // S_M2_7: commit x_conv[g]. Fuse next-group prefetch; last iter → barrier → M3.
                S_M2_7: begin
                    m_we      <= 1'b1;
                    m_wr_addr <= m2_wr_addr;
                    m_wr_data <= cl_out_vec;
                    if (m2_last_iter) begin
                        ctr_g        <= {8'd0, CLUSTER_ID[0]};
                        m3_wr_ptr    <= {8'd0, CLUSTER_ID[0]};
                        next_stage_q <= STG_M3;
                        next_state_q <= S_M3_1;
                        state        <= S_BARRIER;
                    end else begin
                        ctr_g         <= ctr_g_p2;
                        tap_cnt       <= 2'd0;
                        m_rd_addr     <= m2_rd_addr_g2;
                        w_rd_addr     <= m2_w_addr_g2;
                        const_rd_addr <= m2_c_addr_g2;
                        state         <= S_M2_2;
                    end
                end

                // ------------------------------------------------------------
                // M3 — streaming SiLU over PT_X_CONV → PT_U.
                //   Decouple: each cluster handles its half (even/odd slots).
                //   ctr_g = read ptr (+2 step), m3_wr_ptr = write ptr (+2 step,
                //   3-cyc lag behind ctr_g through BRAM dout_b + F2g m_rd_data
                //   staging reg + silu LUT (combinational).
                //   wait_cnt doubles as warmup counter (3 cyc) before writes start:
                //     cyc 0 fire read@g=0, cyc 1 fire read@g=2, cyc 2 fire read@g=4,
                //     cyc 3 main loop: m_rd_data = ram[g=0] → write silu(ram[g=0])
                //     to m3_wr_ptr=0. Without F2g this was 2-cyc; adding the
                //     m_rd_data pipeline reg bumped visible latency by 1.
                S_M3_1: begin
                    if (wait_cnt < 3'd3) begin
                        // Warmup: issue first three reads, no write yet.
                        if (ctr_g < {1'b0, ch_m_act[8:0]}) begin
                            m_rd_addr <= m3_rd_addr;
                            ctr_g     <= ctr_g_p2;
                        end
                        wait_cnt <= wait_cnt + 3'd1;
                    end else begin
                        // Main loop: write current silu, issue next read.
                        if (ctr_g < {1'b0, ch_m_act[8:0]}) begin
                            m_rd_addr <= m3_rd_addr;
                            ctr_g     <= ctr_g_p2;
                        end
                        m_we      <= 1'b1;
                        m_wr_addr <= m3_wr_addr;
                        m_wr_data <= silu_out_w;
                        if (m3_last_write) begin
                            ctr_g        <= {8'd0, CLUSTER_ID[0]};
                            ctr_k        <= 13'd0;
                            m3_wr_ptr    <= 9'd0;
                            wait_cnt     <= 2'd0;
                            next_stage_q <= STG_M4;
                            next_state_q <= S_MAC1;
                            state        <= S_BARRIER;
                        end else begin
                            m3_wr_ptr <= m3_wr_ptr + 9'd2;
                        end
                    end
                end
                // ------------------------------------------------------------
                // M5 — dt-proj MAC. per-group: MAC over DT_RANK ranks × 16 lanes
                // → ADD bias → write softplus(result) as delta[g].
                //   S_M5_1 entered after M4's barrier; m_rd_addr was set to m5_dt_addr
                //   in the pre-barrier latch at S_MAC5 (via next_state_q).
                S_M5_1: begin
                    if (wait_cnt == 2'd1) begin
                        wait_cnt <= 2'd0;
                        state    <= S_M5_2;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                S_M5_2: begin
                    m5_dt_word_reg <= m_rd_data;
                    ctr_l          <= 4'd0;
                    ctr_r          <= 8'd0;
                    state          <= S_M5_3;
                end

                S_M5_3: begin
                    w_rd_addr     <= m5_w_addr_r0;
                    const_rd_addr <= m5_c_addr;    // bias prefetch — held through MAC
                    state         <= S_M5_4;
                end

                // F3b-compat fix: w_rd_data_r is 2-cyc staged. Need 3 addresses
                // pre-fetched (r0, r1, r2) so that iter 0..3 of S_M5_5 reads
                // ram[r0..r3] from the pipeline. S_M5_3 fires r0, S_M5_4 wc=0
                // fires r1, S_M5_4 wc=1 ADVANCES to r2 (not hold r1 — that was
                // the lane-swap bug). S_M5_5 iter body uses +3 lookahead
                // (ctr_r_p3), so iter 0 fires r3, iter 1 r4, etc.
                S_M5_4: begin
                    if (wait_cnt != 2'd1) begin
                        wait_cnt  <= wait_cnt + 2'd1;
                        w_rd_addr <= m5_w_addr_r1;
                    end else begin
                        wait_cnt  <= 2'd0;
                        w_rd_addr <= m5_w_addr_r2;
                        state     <= S_M5_5;
                    end
                end

                // MAC loop: 1 cycle per rank. ctr_l tracks lane within dt word
                // (0..15), ctr_r tracks rank. When ctr_l wraps and ctr_r still
                // not done → reload dt word via S_M5_DT_R1/R2.
                S_M5_5: begin
                    cl_op_mode   <= `MAMBA_PE_MAC;
                    cl_clear_acc <= (ctr_r == 8'd0);
                    cl_in_W1_vec <= w_rd_data_r;
                    cl_in_H_ext  <= m5_dt_broadcast;
                    w_rd_addr    <= m5_w_addr_r3;
                    ctr_l        <= ctr_l + 4'd1;
                    ctr_r        <= ctr_r_p1;
                    if (ctr_r == dt_rank_last)
                        state <= S_M5_6;
                    else if (ctr_l == 4'd15) begin
                        m_rd_addr <= PT_X_PROJ + {11'b0, ctr_r_p1[7:4]};
                        w_rd_addr <= m5_w_addr_r1;
                        state     <= S_M5_DT_R1;
                    end
                end

                // F2g: +1 cyc for pipelined m_rd_data (dt-reload path).
                S_M5_DT_R1: begin
                    if (wait_cnt != 2'd1) begin
                        wait_cnt  <= wait_cnt + 2'd1;
                        w_rd_addr <= m5_w_addr_r1;
                    end else begin
                        wait_cnt <= 2'd0;
                        state    <= S_M5_DT_R2;
                    end
                end

                S_M5_DT_R2: begin
                    m5_dt_word_reg <= m_rd_data;
                    state          <= S_M5_5;
                end

                // F2b: PE drain + skip BIAS_PREF/WAIT (bias on const bus already).
                S_M5_6: begin
                    if (wait_cnt == 3'd4) begin
                        wait_cnt <= 2'd0;
                        state    <= S_M5_7;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                // BIAS ADD: proj_sum + bias.
                S_M5_7: begin
                    cl_op_mode   <= `MAMBA_PE_ADD;
                    cl_in_W1_vec <= cl_out_vec;
                    cl_in_H_ext  <= const_rd_data;
                    state        <= S_M5_8;
                end

                // Drain + prefetch next-group W[0] (if not last cluster-iter).
                S_M5_8: begin
                    if (wait_cnt != 3'd4) begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end else begin
                        wait_cnt <= 2'd0;
                        if (!m5_last_iter) begin
                            w_rd_addr <= m5_w_addr_g2_r0;
                        end
                        state <= S_M5_9;
                    end
                end

                // Write delta[g] = softplus(cl_out_vec). Branch to barrier (last)
                // or redirect to S_M5_4 wait=1 for next group so the 3rd address
                // (g2_r2) gets issued before iter 0 fires. g2_r0 was prefetched
                // in S_M5_8 last cyc, g2_r1 is prefetched here, g2_r2 will be
                // issued in S_M5_4. This matches the first-group 3-address
                // pre-fetch pattern (r0 S_M5_3, r1 S_M5_4 wc=0, r2 S_M5_4 wc=1).
                S_M5_9: begin
                    m_we      <= 1'b1;
                    m_wr_addr <= m5_wr_addr;
                    m_wr_data <= sp_out_w;
                    ctr_l     <= 4'd0;
                    ctr_r     <= 8'd0;
                    if (m5_last_iter) begin
                        ctr_g        <= {8'd0, CLUSTER_ID[0]};
                        ctr_s        <= 3'd0;
                        ctr_load     <= 3'd0;
                        next_stage_q <= STG_M6;
                        next_state_q <= S_M6_1;
                        state        <= S_BARRIER;
                    end else begin
                        ctr_g         <= ctr_g_p2;
                        w_rd_addr     <= m5_w_addr_g2_r1;
                        const_rd_addr <= m5_c_addr_g2;
                        wait_cnt      <= 2'd1;        // enter S_M5_4 at wc=1 so
                                                      // it fires r2 next cycle
                        state         <= S_M5_4;
                    end
                end
                // ============================================================
                // M6 — SSM scan with H_RegFile.
                //   Per group g: outer loop ctr_l (0..15), inner loop ctr_s
                //   (0..N_STATE_GRP-1). Full LOAD on (ctr_l=0, ctr_s=0); short
                //   LOAD per (l,s). DAB → SSM(dA·h + dB·u → h_new) → Y_MAC
                //   (y += C·h) → DU_MUL + YSUM → per-lane accumulate.
                //   Last lane fires the M7 z read in S_M6_9 and enters S_M7_3.
                // ============================================================

                // LOAD slot issue. slot 0 also fires A[s] on weight port and
                // h[l,s] read on H_RegFile. slot 2 only taken when
                // m6_pack_mode==1 (Mamba1 packed layout) to read ram[2] into
                // m6_w3_reg (= [C(DT_RANK..15), pad(0..DT_RANK-1)]). Mamba2
                // path skips slot 2 (A loaded in parallel with slot 0).
                S_M6_1: begin
                    case (ctr_load)
                        3'd0: begin
                            m_rd_addr      <= m6_B_addr_s;
                            m6_h_rd_addr_r <= m6_c;
                            w_rd_addr      <= m6_A_addr_s;
                        end
                        3'd1: m_rd_addr <= m6_C_addr_s;
                        3'd2: m_rd_addr <= PT_X_PROJ + 15'd2;    // Mamba1 only
                        3'd3: begin
                            m_rd_addr     <= m6_delta_addr;
                            const_rd_addr <= m6_D_addr_const;
                        end
                        3'd4: m_rd_addr <= m6_u_addr;
                        default: ;
                    endcase
                    state <= S_M6_2;
                end

                S_M6_2: begin   // F2g BRAM wait +1 cyc
                    if (wait_cnt == 2'd1) begin
                        wait_cnt <= 2'd0;
                        state    <= S_M6_3;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                // Latch slot data. Exit → S_M6_4 at slot 1 (short LOAD) or slot 4
                // (full LOAD). m6_pref_c_valid flags whether C was last read.
                // Mamba1 packed layout (m6_pack_mode==1) adds slot 2 to read
                // ram[2] into m6_w3_reg so m6_C_word can combine ram[1]+ram[2].
                S_M6_3: begin
                    case (ctr_load)
                        3'd0: begin
                            // Fix #22: only latch B when NOT cached. Mamba1 cached
                            // path still fires m_rd_addr=PT_X_PROJ at S_M6_1 but
                            // ram[0] has been overwritten by M7 Y_GATED (PT_Y_GATED
                            // aliases PT_X_PROJ). Latching m_rd_data would corrupt
                            // m6_w0_reg with y_gated bytes for groups 2+.
                            if (!(m6_pack_mode && m6_bc_cached))
                                m6_w0_reg <= m_rd_data;     // B[s]  (or packed [dt,B[0..11]] for Mamba1)
                            m6_w2_reg <= w_rd_data_r;   // A[s] parallel (F3b staged)
                        end
                        3'd1: m6_w1_reg <= m_rd_data;   // C[s]  (or packed [B[12..15],C[0..11]] for Mamba1)
                        3'd2: begin
                            m6_w3_reg    <= m_rd_data;  // Mamba1 packed-C high word
                            m6_bc_cached <= 1'b1;       // B/C/w3 now valid for rest of timestep
                        end
                        3'd3: begin
                            m6_delta_word <= m_rd_data;
                            m6_D_word     <= const_rd_data;
                        end
                        3'd4: m6_u_word <= m_rd_data;
                        default: ;
                    endcase
                    if (ctr_load == 3'd4) begin
                        m6_pref_c_valid <= 1'b0;        // last read = u_word
                        state           <= S_M6_4;
                    end else if (ctr_load == 3'd0 && m6_pack_mode && m6_bc_cached) begin
                        // Mamba1 cached: skip slot 1 and 2 (B/C/w3 held from first group).
                        // A was loaded in parallel this cycle so just advance to delta.
                        ctr_load <= 3'd3;
                        state    <= S_M6_1;
                    end else if (ctr_load == 3'd1 &&
                                 !(ctr_l == 4'd0 && ctr_s == 3'd0)) begin
                        m6_pref_c_valid <= 1'b1;        // short LOAD exit — last read = C
                        state           <= S_M6_4;
                    end else if (ctr_load == 3'd1 && m6_pack_mode) begin
                        ctr_load <= 3'd2;               // Mamba1 first group: load ram[2] next
                        state    <= S_M6_1;
                    end else if (ctr_load == 3'd1) begin
                        ctr_load <= 3'd3;               // Mamba2 full LOAD: skip slot 2
                        state    <= S_M6_1;
                    end else if (ctr_load == 3'd2) begin
                        ctr_load <= 3'd3;               // Mamba1: advance after ram[2]
                        state    <= S_M6_1;
                    end else begin
                        ctr_load <= ctr_load + 3'd1;
                        state    <= S_M6_1;
                    end
                end

                // DAB: MUL2(dt, A) + (dt, B). Latch C if pending prefetch.
                S_M6_4: begin
                    cl_op_mode   <= `MAMBA_PE_MUL2;
                    cl_in_W1_vec <= m6_dt_broadcast;
                    cl_in_H_ext  <= m6_w2_reg;          // A[s]
                    cl_in_W2_vec <= m6_dt_broadcast;
                    cl_in_X_vec  <= m6_B_word;          // B[s] (packed-aware)
                    if (m6_pref_c_valid)
                        m6_w1_reg <= m_rd_data;         // C[s]
                    state <= S_M6_5;
                end

                S_M6_5: begin   // F2b PE_v2 drain after DAB MUL2
                    if (wait_cnt == 3'd4) begin
                        wait_cnt <= 2'd0;
                        state    <= S_M6_6;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                // dA = exp(dt·A), dB = dt·B arrive this cycle; fire the SSM
                // MUL2(dA, h_old) + (dB, u) → T1, T2 directly from them (the
                // old separate capture state cost 1 cyc/channel). h_from_rf_r
                // rises here, so PE stage A sees h_rd_data_r next cycle.
                S_M6_6: begin
                    cl_op_mode     <= `MAMBA_PE_MUL2;
                    cl_in_W1_vec   <= exp_out_w;          // dA
                    cl_in_W2_vec   <= cl_out_vec2;        // dB
                    cl_in_X_vec    <= m6_u_broadcast;
                    m6_h_from_rf_r <= 1'b1;
                    // Fast path: A[c] is already in the PE, so read A[c+1]
                    // now for the overlapped DAB in S_M6_12 (9 cyc later).
                    if (N_STATE_GRP == 4'd1 && ctr_l != LANE_LAST)
                        w_rd_addr <= m6_A_addr_next_l_s0;
                    state          <= S_M6_8;
                end

                S_M6_8: begin   // F2b PE_v2 drain
                    if (wait_cnt == 3'd4) begin
                        wait_cnt <= 2'd0;
                        state    <= S_M6_9;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                // h_new = sat16(T1 + T2) in fabric (m6_h_new_w), bit-identical to
                // the PE ADD it replaces (17-bit sum, sat16, no shift); saves the
                // ADD issue + 5-cyc drain per channel. Same cycle: write h_new to
                // H_RegFile via the ext-data port and fire Y_MAC with it.
                // Y_MAC: fast path (N_STATE_GRP==1) fires MUL2 (y_ch=h·C on m1,
                // D·u on m2) in parallel; slow path fires MAC accumulate.
                // Prefetch next-s LOAD data (orthogonal ports) if not last-s.
                S_M6_9: begin
                    m6_h_from_rf_r     <= 1'b0;
                    m6_h_wr_en_r       <= 1'b1;
                    m6_h_wr_addr_r     <= m6_c;
                    m6_h_wr_from_pe_r  <= 1'b0;
                    m6_h_wr_data_ext_r <= m6_h_new_w;
                    if (N_STATE_GRP == 4'd1) begin
                        cl_op_mode   <= `MAMBA_PE_MUL2;
                        cl_in_W1_vec <= m6_h_new_w;         // h_new
                        cl_in_H_ext  <= m6_C_word;          // C (packed-aware)
                        cl_in_W2_vec <= m6_D_broadcast;     // D
                        cl_in_X_vec  <= m6_u_broadcast;     // u
                    end else begin
                        cl_op_mode   <= `MAMBA_PE_MAC;
                        cl_clear_acc <= 1'b1;
                        cl_in_W1_vec <= m6_h_new_w;         // h_new[l,s]
                        cl_in_H_ext  <= m6_C_word;          // C (packed-aware)[s]
                    end
                    if (ctr_s != n_state_grp_max_w) begin
                        m_rd_addr      <= m6_B_addr_s_next;
                        w_rd_addr      <= m6_A_addr_s_next;
                        m6_h_rd_addr_r <= m6_c_next;
                    end else if (ctr_l == LANE_LAST) begin
                        // Last lane, last s: no more M6 main-RAM reads in this
                        // group, so fire the M7 z read now; it is in m_rd_data
                        // by S_M6_18, which then goes straight to S_M7_3.
                        m_rd_addr <= m7_z_addr;
                    end
                    state <= S_M6_12;
                end

                S_M6_12: begin   // F2b PE_v2 drain + F3f +1 for Reduce pipe + prefetch C[s+1]
                    // Fast path, not last lane: issue DAB for channel c+1 into
                    // the idle PE slot at wc=2. Its dA/dB come out 6 cyc later,
                    // exactly when S_M6_18 hands over to S_M6_6 for c+1; the
                    // Y_MAC outputs of channel c (D*u at wc=5, sum_d_wide in
                    // S_M6_13) are consumed before the DAB result reaches them.
                    // h[c+1] read issued here too (needed by the SSM in S_M6_6).
                    if (wait_cnt == 3'd2 && N_STATE_GRP == 4'd1 &&
                        ctr_l != LANE_LAST) begin
                        cl_op_mode     <= `MAMBA_PE_MUL2;
                        cl_in_W1_vec   <= m6_dt_next_broadcast;
                        cl_in_H_ext    <= w_rd_data_r;          // A[c+1]
                        cl_in_W2_vec   <= m6_dt_next_broadcast;
                        cl_in_X_vec    <= m6_B_word;            // B (group-constant)
                        m6_h_rd_addr_r <= m6_c_next_lane;
                    end
                    if (wait_cnt != 3'd5) begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end else begin
                        wait_cnt <= 2'd0;
                        if (ctr_s != n_state_grp_max_w)
                            m_rd_addr <= m6_C_addr_s_next;
                        // Latch D*u NOW: cl_out_vec2 holds the MUL2 m2 result
                        // only in this exact cycle. PE_v2's out_val2 register
                        // clears next cycle because op_mode_b has pipelined
                        // past MUL2 into IDLE. S_M6_13 (one cycle later) would
                        // sample 0. Fast-path N_STATE_GRP==1 last-s only.
                        if (N_STATE_GRP == 4'd1 && ctr_s == n_state_grp_max_w)
                            m6_du_reg <= cl_out_vec2[15:0];
                        state <= S_M6_13;
                    end
                end

                // Accumulate y_ch_reg (24-bit) across s. Last-s branches to DU/YSUM
                // (fast path jumps to S_M6_18 skipping DU_MUL fire+wait).
                S_M6_13: begin
                    if (ctr_s == 3'd0)
                        m6_y_ch_reg <= {{8{m6_y_ch_sat[15]}}, m6_y_ch_sat};
                    else
                        m6_y_ch_reg <= m6_y_ch_reg + {{8{m6_y_ch_sat[15]}}, m6_y_ch_sat};

                    if (ctr_s == n_state_grp_max_w) begin
                        if (N_STATE_GRP == 4'd1) begin
                            // m6_du_reg already captured in S_M6_12 wc=5
                            // (cl_out_vec2 cleared this cycle — don't re-sample).
                            state     <= S_M6_18;
                        end else begin
                            state <= S_M6_14;
                        end
                    end else begin
                        m6_w0_reg       <= m_rd_data;       // B[s+1]
                        m6_w2_reg       <= w_rd_data_r;     // A[s+1] (F3b staged)
                        m6_pref_c_valid <= 1'b1;            // C arriving at S_M6_4 next
                        ctr_s           <= ctr_s + 3'd1;
                        state           <= S_M6_4;
                    end
                end

                S_M6_14: begin
                    cl_op_mode   <= `MAMBA_PE_MUL;
                    cl_in_W1_vec <= m6_D_broadcast;
                    cl_in_H_ext  <= m6_u_broadcast;
                    state        <= S_M6_15;
                end

                S_M6_15: begin   // F2b PE_v2 drain after DU MUL
                    if (wait_cnt == 3'd4) begin
                        wait_cnt <= 2'd0;
                        state    <= S_M6_18;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                // YSUM in fabric: y_ssm = sat16(y_ch + D·u) (m6_y_ssm_w; was a
                // PE ADD + 5-cyc drain). Store into m6_ssm_grp_acc[lane]. The
                // last lane already fired the M7 z read in S_M6_9, so z is in
                // m_rd_data and M7 starts at its capture state S_M7_3.
                // Non-last-lane: N_STATE_GRP==1 fast path skips LOAD+DAB, else
                // full re-LOAD for next-lane s-loop.
                S_M6_18: begin
                    m6_ssm_grp_acc[ctr_l*`DATA_W +: `DATA_W] <= m6_y_ssm_w;
                    if (ctr_l == LANE_LAST) begin
                        state     <= S_M7_3;
                    end else if (N_STATE_GRP == 4'd1) begin
                        // DAB for c+1 was issued in S_M6_12 wc=2 and its
                        // result lands next cycle, so go straight to the SSM
                        // fire (S_M6_6). h_from_rf was cleared in S_M6_9, so
                        // that DAB saw H = A[c+1], not h (feeding h into dt*A
                        // gives dA = exp(dt*h): hidden at t=0, wrong from t=1).
                        ctr_l          <= ctr_l + 4'd1;
                        ctr_s          <= 3'd0;
                        ctr_load       <= 3'd0;
                        state          <= S_M6_6;
                    end else begin
                        ctr_l    <= ctr_l + 4'd1;
                        ctr_s    <= 3'd0;
                        ctr_load <= 3'd0;
                        state    <= S_M6_1;
                    end
                end
                // ------------------------------------------------------------
                // M7 — gate mul: y_gated[g] = m6_ssm_grp_acc[g] * silu(z[g]).
                //   Interleaved with M6: entered from S_M6_18 last-lane. The z
                //   read was fired in that lane's S_M6_9, so m_rd_data already
                //   holds z[g] here. Loops back to S_M6_1 for next group;
                //   last-iter → barrier → M8.
                S_M7_3: begin
                    silu_z_reg <= silu_out_w;
                    state      <= S_M7_5;
                end

                S_M7_5: begin
                    cl_op_mode   <= `MAMBA_PE_MUL;
                    cl_in_W1_vec <= m6_ssm_grp_acc;
                    cl_in_H_ext  <= silu_z_reg;
                    state        <= S_M7_6;
                end

                S_M7_6: begin   // F2b PE_v2 drain
                    if (wait_cnt == 3'd4) begin
                        wait_cnt <= 2'd0;
                        state    <= S_M7_7;
                    end else begin
                        wait_cnt <= wait_cnt + 2'd1;
                    end
                end

                S_M7_7: begin
                    m_we      <= 1'b1;
                    m_wr_addr <= m7_wr_addr;
                    m_wr_data <= cl_out_vec;
                    if (m7_last_iter) begin
                        ctr_g        <= {8'd0, CLUSTER_ID[0]};
                        ctr_k        <= 13'd0;
                        next_stage_q <= STG_M8;
                        next_state_q <= S_MAC1;
                        state        <= S_BARRIER;
                    end else begin
                        // Loop back to M6 for next group — M6+M7 interleaved per
                        // original design (not a per-group barrier).
                        ctr_g    <= ctr_g_p2;
                        ctr_l    <= 4'd0;
                        ctr_s    <= 3'd0;
                        ctr_load <= 3'd0;
                        state    <= S_M6_1;
                    end
                end

                default: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end

endmodule
