`include "_parameter.v"

// ============================================================================
// Mamba_Top — thin 2-cluster wrapper (decoupled architecture).
//
//   This file replaces the ~2.4k-line monolithic FSM top. All stage control
//   now lives inside each Mamba_Cluster. The top-level does ONLY:
//     1. Instantiate 2× Mamba_Cluster (CLUSTER_ID 0, 1)
//     2. Instantiate 2× Memory_Cluster (one per Mamba_Cluster)
//     3. Peer-done crossbar for the stage barrier handshake
//     4. XC mirror routing — fan each cluster's local main-RAM write into the
//        peer's xc_we port, gated by a 1-line mirror-region decoder.
//     5. DMA fanout — broadcast ram_main/ram_const, parity-split ram_weight.
//
//   See `project_dc2dsp_decouple.md` for architecture rationale.
//
//   Mirror decoder (mirror_main_write):
//     [0, PT_DELTA)        → Slot 0/1 (X_NORM/X_PROJ/Y_GATED, X_CONV/U/Y_SSM) — MIRROR
//     [PT_DELTA, PT_INPUT) → per-cluster slots (DELTA/Z_GATE/CIRC) — LOCAL
//     [PT_INPUT, depth)    → bulk regions — MIRROR
//
//   DMA target encoding (compatible with Mamba_Top shared variant):
//     3'd0 → ram_main (broadcast to both clusters)
//     3'd2 → ram_weight bank_A (c0's weight bank)
//     3'd3 → ram_const (broadcast)
//     3'd4 → ram_weight bank_B (c1's weight bank)
// ============================================================================
module Mamba_Top #(
    parameter H_ADDR_W = `H_ADDR_W,
    parameter H_DEPTH  = `H_DEPTH
)(
    input  wire                              clk,
    input  wire                              rst,
    input  wire                              start,
    output wire                              done_stage,
    output wire                              done_all,

    input  wire [9:0]                        T_MAX,
    input  wire [8:0]                        CH_OUT,
    input  wire [8:0]                        CH_M,
    input  wire [7:0]                        DT_RANK,
    input  wire [3:0]                        N_STATE_GRP,
    input  wire                              USE_M5,
    input  wire [4:0]                        XP_OUT_GRP_IN,
    input  wire                              PHASE_INC,    // 1 = INC phase (P1 + inception) on start
    input  wire [8:0]                        CH_IN,        // block input channel groups (P1 d_in/16)
    input  wire                              FIN_EN,       // Mamba phase: fuse ITM FIN into M8
    input  wire                              POOL_OUT,     // with FIN_EN: MaxPool1d(2,2) the block output
    input  wire                              ENC_EN,       // INC phase starts with the encoder (block 0)
    input  wire [1:0]                        INC_SPLIT,    // INC phase: 0 whole, 1 = P1..branch 3, 2 = branch 4 only
    input  wire                              GAP_EN,       // with FIN_EN: GAP + FC head (block 4)
    input  wire [15:0]                       GAP_INV,      // round(2^15 / T)

    input  wire                              dma_write_en,
    input  wire [2:0]                        dma_target,
    input  wire [14:0]                       dma_addr,
    input  wire [`NUM_LANES*`DATA_W-1:0]     dma_wdata,
    input  wire                              dma_read_en,
    input  wire [2:0]                        dma_rtarget,
    input  wire [14:0]                       dma_raddr,
    output wire [`NUM_LANES*`DATA_W-1:0]     dma_rdata
);

    // ========================================================================
    // Cluster ↔ Memory wires
    // ========================================================================
    wire [14:0]                      c0_m_rd_addr,   c1_m_rd_addr;
    wire [`NUM_LANES*`DATA_W-1:0]    c0_m_rd_data,   c1_m_rd_data;
    wire                             c0_m_we,        c1_m_we;
    wire                             c0_m_local,     c1_m_local;
    wire [14:0]                      c0_m_wr_addr,   c1_m_wr_addr;
    wire [`NUM_LANES*`DATA_W-1:0]    c0_m_wr_data,   c1_m_wr_data;
    wire [14:0]                      c0_w_rd_addr,   c1_w_rd_addr;
    wire [14:0]                      c0_w_rd_addr2,  c1_w_rd_addr2;
    wire [`NUM_LANES*`DATA_W-1:0]    c0_w_rd_data,   c1_w_rd_data;
    wire [`NUM_LANES*`DATA_W-1:0]    c0_w_rd_data2,  c1_w_rd_data2;
    wire [14:0]                      c0_const_rd_addr, c1_const_rd_addr;
    wire [`NUM_LANES*`DATA_W-1:0]    c0_const_rd_data, c1_const_rd_data;

    // Peer-done barrier
    wire c0_done_stage, c1_done_stage;
    wire c0_done_all,   c1_done_all;

    // ========================================================================
    // Mirror decoder — 1-line.
    //
    // Mirror regions:
    //   [0, PT_DELTA)  Slot 0 (X_NORM | X_PROJ | Y_GATED) + Slot 1 (X_CONV | U | Y_SSM)
    //   [PT_INPUT, ∞)  Bulk (INPUT | MAMBA_OUT)
    // Local-only:
    //   [PT_DELTA, PT_INPUT) Slot 2/3/CIRC (DELTA | Z_GATE | INNER_CIRC) — each cluster
    //              reads only its own groups for these; no cross-cluster need.
    //   MP3 writes (m_local): each cluster's maxpool3 output, compacted to its own
    //              t parity, read only by its own B1.
    //
    // Slot 1 is mirrored because M4 (x_proj = W_XProj @ u_silu) is a full-input
    // MAC: each cluster's output group needs ALL d_inner input values. Without
    // the mirror, each cluster only has its parity-split half of u_silu and the
    // MAC accumulator half-counts. See Memory_Cluster.v xc FIFO depth note.
    // ========================================================================
    function mirror_region;
        input [14:0] addr;
        begin
            mirror_region = (addr < `PT_DELTA) || (addr >= `PT_INPUT);
        end
    endfunction

    wire mirror_c0_wr = c0_m_we && !c0_m_local && mirror_region(c0_m_wr_addr);
    wire mirror_c1_wr = c1_m_we && !c1_m_local && mirror_region(c1_m_wr_addr);

    // ========================================================================
    // DMA fanout
    //
    // u_mem0 accepts: main (target=0, broadcast), weight bank_A (target=2), const (target=3)
    // u_mem1 accepts: main (target=0, broadcast), weight bank_B (target=4 → remap to 2),
    //                 const (target=3)
    // ========================================================================
    wire dma_main_wr   = dma_write_en && (dma_target == 3'd0);
    wire dma_const_wr  = dma_write_en && (dma_target == 3'd3);
    wire dma_wA_wr     = dma_write_en && (dma_target == 3'd2);  // c0 weight
    wire dma_wB_wr     = dma_write_en && (dma_target == 3'd4);  // c1 weight

    wire       c0_dma_we     = dma_main_wr || dma_const_wr || dma_wA_wr;
    wire [2:0] c0_dma_target = dma_wA_wr    ? 3'd2 :
                               dma_const_wr ? 3'd3 :
                                              3'd0;

    wire       c1_dma_we     = dma_main_wr || dma_const_wr || dma_wB_wr;
    wire [2:0] c1_dma_target = dma_wB_wr    ? 3'd2 :     // remap bank_B → ram_weight slot
                               dma_const_wr ? 3'd3 :
                                              3'd0;

    // DMA read: route to c0 by default (both have same mirror-region data; weight
    // reads need the right bank). Internally c0_dma_rtarget mirrors dma_rtarget.
    // For bank_B read (target=4), route to c1 with remapped target=2.
    // For c1 ram_main read (target=5, TB-only), route to c1 with remapped
    // target=0 — lets TB verify c1's local-only slots (CIRC, DELTA, Z_GATE).
    wire       dma_rd_wB     = dma_read_en && (dma_rtarget == 3'd4);
    wire       dma_rd_c1main = dma_read_en && (dma_rtarget == 3'd5);
    wire       dma_rd_toc1   = dma_rd_wB || dma_rd_c1main;
    wire       c0_dma_rd_en  = dma_read_en && !dma_rd_toc1;
    wire       c1_dma_rd_en  = dma_rd_toc1;
    wire [2:0] c1_dma_rtarget = dma_rd_wB    ? 3'd2 :
                                dma_rd_c1main ? 3'd0 :
                                                dma_rtarget;

    wire [`NUM_LANES*`DATA_W-1:0] c0_dma_rdata, c1_dma_rdata;
    assign dma_rdata = dma_rd_toc1 ? c1_dma_rdata : c0_dma_rdata;

    // ========================================================================
    // Cluster 0 — even groups (0, 2, 4, ...)
    // ========================================================================
    Mamba_Cluster #(
        .CLUSTER_ID(0),
        .H_ADDR_W  (H_ADDR_W),
        .H_DEPTH   (H_DEPTH)
    ) u_c0 (
        .clk              (clk),
        .rst              (rst),
        .start            (start),
        .peer_done_stage  (c1_done_stage),   // crossbar
        .done_stage       (c0_done_stage),
        .done_all         (c0_done_all),

        .T_MAX            (T_MAX),
        .CH_OUT           (CH_OUT),
        .CH_M             (CH_M),
        .DT_RANK          (DT_RANK),
        .N_STATE_GRP      (N_STATE_GRP),
        .USE_M5           (USE_M5),
        .XP_OUT_GRP_IN    (XP_OUT_GRP_IN),
        .PHASE_INC        (PHASE_INC),
        .CH_IN            (CH_IN),
        .FIN_EN           (FIN_EN),
        .POOL_OUT         (POOL_OUT),
        .ENC_EN           (ENC_EN),
        .INC_SPLIT        (INC_SPLIT),
        .GAP_EN           (GAP_EN),
        .GAP_INV          (GAP_INV),

        .m_rd_addr        (c0_m_rd_addr),
        .m_rd_data_c      (c0_m_rd_data),
        .m_we             (c0_m_we),
        .m_local          (c0_m_local),
        .m_wr_addr        (c0_m_wr_addr),
        .m_wr_data        (c0_m_wr_data),
        .w_rd_addr        (c0_w_rd_addr),
        .w_rd_addr2       (c0_w_rd_addr2),
        .w_rd_data        (c0_w_rd_data),
        .w_rd_data2       (c0_w_rd_data2),
        .const_rd_addr    (c0_const_rd_addr),
        .const_rd_data    (c0_const_rd_data)
    );

    // ========================================================================
    // Cluster 1 — odd groups (1, 3, 5, ...)
    // ========================================================================
    Mamba_Cluster #(
        .CLUSTER_ID(1),
        .H_ADDR_W  (H_ADDR_W),
        .H_DEPTH   (H_DEPTH)
    ) u_c1 (
        .clk              (clk),
        .rst              (rst),
        .start            (start),
        .peer_done_stage  (c0_done_stage),   // crossbar
        .done_stage       (c1_done_stage),
        .done_all         (c1_done_all),

        .T_MAX            (T_MAX),
        .CH_OUT           (CH_OUT),
        .CH_M             (CH_M),
        .DT_RANK          (DT_RANK),
        .N_STATE_GRP      (N_STATE_GRP),
        .USE_M5           (USE_M5),
        .XP_OUT_GRP_IN    (XP_OUT_GRP_IN),
        .PHASE_INC        (PHASE_INC),
        .CH_IN            (CH_IN),
        .FIN_EN           (FIN_EN),
        .POOL_OUT         (POOL_OUT),
        .ENC_EN           (ENC_EN),
        .INC_SPLIT        (INC_SPLIT),
        .GAP_EN           (GAP_EN),
        .GAP_INV          (GAP_INV),

        .m_rd_addr        (c1_m_rd_addr),
        .m_rd_data_c      (c1_m_rd_data),
        .m_we             (c1_m_we),
        .m_local          (c1_m_local),
        .m_wr_addr        (c1_m_wr_addr),
        .m_wr_data        (c1_m_wr_data),
        .w_rd_addr        (c1_w_rd_addr),
        .w_rd_addr2       (c1_w_rd_addr2),
        .w_rd_data        (c1_w_rd_data),
        .w_rd_data2       (c1_w_rd_data2),
        .const_rd_addr    (c1_const_rd_addr),
        .const_rd_data    (c1_const_rd_data)
    );

    // ========================================================================
    // Memory_Cluster 0 — serves u_c0; xc inbound from u_c1 (mirror writes only)
    // ========================================================================
    Memory_Cluster u_mem0 (
        .clk             (clk),
        .reset           (rst),
        .core_rd_addr    (c0_m_rd_addr),
        .core_rd_data    (c0_m_rd_data),
        .core_we         (c0_m_we),
        .core_wr_addr    (c0_m_wr_addr),
        .core_wr_data    (c0_m_wr_data),
        .xc_we           (mirror_c1_wr),      // only mirror-region writes
        .xc_wr_addr      (c1_m_wr_addr),
        .xc_wr_data      (c1_m_wr_data),
        .w_rd_addr       (c0_w_rd_addr),
        .w_rd_data       (c0_w_rd_data),
        .w_rd_addr2      (c0_w_rd_addr2),
        .w_rd_data2      (c0_w_rd_data2),
        .const_rd_addr   (c0_const_rd_addr),
        .const_rd_data   (c0_const_rd_data),
        .dma_write_en    (c0_dma_we),
        .dma_target      (c0_dma_target),
        .dma_addr        (dma_addr),
        .dma_wdata       (dma_wdata),
        .dma_read_en     (c0_dma_rd_en),
        .dma_rtarget     (dma_rtarget),
        .dma_raddr       (dma_raddr),
        .dma_rdata       (c0_dma_rdata)
    );

    // ========================================================================
    // Memory_Cluster 1 — serves u_c1; xc inbound from u_c0 (mirror writes only)
    // ========================================================================
    Memory_Cluster u_mem1 (
        .clk             (clk),
        .reset           (rst),
        .core_rd_addr    (c1_m_rd_addr),
        .core_rd_data    (c1_m_rd_data),
        .core_we         (c1_m_we),
        .core_wr_addr    (c1_m_wr_addr),
        .core_wr_data    (c1_m_wr_data),
        .xc_we           (mirror_c0_wr),
        .xc_wr_addr      (c0_m_wr_addr),
        .xc_wr_data      (c0_m_wr_data),
        .w_rd_addr       (c1_w_rd_addr),
        .w_rd_data       (c1_w_rd_data),
        .w_rd_addr2      (c1_w_rd_addr2),
        .w_rd_data2      (c1_w_rd_data2),
        .const_rd_addr   (c1_const_rd_addr),
        .const_rd_data   (c1_const_rd_data),
        .dma_write_en    (c1_dma_we),
        .dma_target      (c1_dma_target),
        .dma_addr        (dma_addr),
        .dma_wdata       (dma_wdata),
        .dma_read_en     (c1_dma_rd_en),
        .dma_rtarget     (c1_dma_rtarget),
        .dma_raddr       (dma_raddr),
        .dma_rdata       (c1_dma_rdata)
    );

    // ========================================================================
    // Done signals — both clusters agree before done_all pulses high.
    // done_stage mirrors done_all (TB-compat with old single-FSM semantics).
    // ========================================================================
    assign done_all   = c0_done_all & c1_done_all;
    assign done_stage = done_all;

endmodule
