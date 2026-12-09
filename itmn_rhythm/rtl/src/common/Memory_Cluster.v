`include "_parameter.v"

// ============================================================================
// Memory_Cluster — per-cluster memory system for decoupled dc_2dsp.
//
//   One instance per Mamba_Cluster. Top-level fans peer's local write into
//   this cluster's xc_* inbound port (for MIRROR regions — PT_INPUT, PT_X_NORM,
//   PT_X_PROJ, PT_Y_GATED, PT_MAMBA_OUT).
//
//   ram_main    : URAM PT_MAIN_DEPTH×256b, TDP.
//                 Port A: write mux (core > xc_pending > xc > dma).
//                 Port B: read (core_rd OR dma_rd when target=0).
//                 16-slot mirror FIFO absorbs core+xc same-cycle collisions
//                 (the clusters write mirrored regions in lockstep) and
//                 drains on cycles the core leaves port A idle.
//
//   ram_weight  : W_MEM_DEPTH×256b (lower half BRAM, upper half URAM),
//                 TDP 2R + DMA 1W.
//                 Holds SMALLS (duplicated across both clusters) + this
//                 cluster's half of PP weights (even groups if CLUSTER_ID=0,
//                 odd if 1). Weight address formulas in Mamba_Cluster use
//                 g_bank_idx = ctr_g[8:1] so both clusters hit the same
//                 slice offsets — content differs per cluster.
//
//   ram_const   : LUTRAM C_MEM_DEPTH×256b. Biases, duplicated.
//
// DMA target encoding (3-bit):
//   3'd0 → ram_main
//   3'd2 → ram_weight
//   3'd3 → ram_const
// ============================================================================
module Memory_Cluster (
    input                              clk,
    input                              reset,

    // ---- Core (cluster FSM) ports ----
    input  [`MAIN_ADDR_W-1:0]          core_rd_addr,
    output [`NUM_LANES*`DATA_W-1:0]    core_rd_data,
    input                              core_we,
    input  [`MAIN_ADDR_W-1:0]          core_wr_addr,
    input  [`NUM_LANES*`DATA_W-1:0]    core_wr_data,

    // ---- XC mirror inbound (peer cluster's write) ----
    input                              xc_we,
    input  [`MAIN_ADDR_W-1:0]          xc_wr_addr,
    input  [`NUM_LANES*`DATA_W-1:0]    xc_wr_data,

    // ---- Weight bank (2R + DMA 1W via port A dual-use) ----
    input  [`MAIN_ADDR_W-1:0]          w_rd_addr,
    output [`NUM_LANES*`DATA_W-1:0]    w_rd_data,
    input  [`MAIN_ADDR_W-1:0]          w_rd_addr2,
    output [`NUM_LANES*`DATA_W-1:0]    w_rd_data2,

    // ---- Const bank (1R + DMA 1W via port A dual-use) ----
    input  [`MAIN_ADDR_W-1:0]          const_rd_addr,
    output [`NUM_LANES*`DATA_W-1:0]    const_rd_data,

    // ---- DMA ----
    input                              dma_write_en,
    input  [2:0]                       dma_target,
    input  [`MAIN_ADDR_W-1:0]          dma_addr,
    input  [`NUM_LANES*`DATA_W-1:0]    dma_wdata,
    input                              dma_read_en,
    input  [2:0]                       dma_rtarget,
    input  [`MAIN_ADDR_W-1:0]          dma_raddr,
    output [`NUM_LANES*`DATA_W-1:0]    dma_rdata
);

    // ------------------------------------------------------------------------
    // ram_main port A write arbiter.
    //
    // Priority: core > xc_fifo_head > new_xc > dma.
    //
    // 16-slot FIFO buffers peer mirror writes that collide with local writes.
    // The only back-to-back mirrored writer is M3: both clusters write CH_M/2
    // words in lockstep, core wins port A and every peer write enqueues.
    // CH_M/2 must not exceed the depth; B4 (CH_M 32) fills it exactly.
    // The FIFO drains during the following barrier wait.
    // ------------------------------------------------------------------------
    localparam XC_FIFO_DEPTH   = 16;
    localparam XC_FIFO_LOG     = 4;

    reg [`MAIN_ADDR_W-1:0]        xc_fifo_addr [0:XC_FIFO_DEPTH-1];
    reg [`NUM_LANES*`DATA_W-1:0]  xc_fifo_data [0:XC_FIFO_DEPTH-1];
    reg [XC_FIFO_LOG:0]           xc_fifo_count;   // 0..DEPTH inclusive
    reg [XC_FIFO_LOG-1:0]         xc_fifo_head;
    reg [XC_FIFO_LOG-1:0]         xc_fifo_tail;

    wire xc_fifo_empty = (xc_fifo_count == {(XC_FIFO_LOG+1){1'b0}});
    // Note: xc_fifo_full indicates saturation — enqueue would be lost. The
    // FSM scheduling ensures no burst > XC_FIFO_DEPTH, so this is a safety
    // sim-only assertion rather than a real-world condition.
    wire xc_fifo_full  = (xc_fifo_count == XC_FIFO_DEPTH[XC_FIFO_LOG:0]);

    wire dma_main_we    = dma_write_en && (dma_target == 3'd0);
    wire replay_pending = !xc_fifo_empty && !core_we;
    wire accept_new_xc  = xc_we && !core_we && xc_fifo_empty;

    wire we_main    = core_we || replay_pending || accept_new_xc ||
                      (dma_main_we && !core_we && xc_fifo_empty && !xc_we);

    wire [`MAIN_ADDR_W-1:0] addr_main_wr =
        core_we         ? core_wr_addr                     :
        replay_pending  ? xc_fifo_addr[xc_fifo_head]       :
        accept_new_xc   ? xc_wr_addr                       :
                          dma_addr;

    wire [`NUM_LANES*`DATA_W-1:0] din_main =
        core_we         ? core_wr_data                     :
        replay_pending  ? xc_fifo_data[xc_fifo_head]       :
        accept_new_xc   ? xc_wr_data                       :
                          dma_wdata;

    // Enqueue when a peer xc arrives but can't be served directly:
    //   - another source wrote this cycle (core_we) OR
    //   - FIFO already has prior entries (xc_fifo_count > 0)
    wire do_enqueue = xc_we && !accept_new_xc;
    wire do_dequeue = replay_pending;

    integer xc_i;
    always @(posedge clk or posedge reset) begin
        if (reset) begin
            xc_fifo_count <= {(XC_FIFO_LOG+1){1'b0}};
            xc_fifo_head  <= {XC_FIFO_LOG{1'b0}};
            xc_fifo_tail  <= {XC_FIFO_LOG{1'b0}};
            for (xc_i = 0; xc_i < XC_FIFO_DEPTH; xc_i = xc_i + 1) begin
                xc_fifo_addr[xc_i] <= {`MAIN_ADDR_W{1'b0}};
                xc_fifo_data[xc_i] <= {`NUM_LANES*`DATA_W{1'b0}};
            end
        end else begin
            if (do_enqueue) begin
                xc_fifo_addr[xc_fifo_tail] <= xc_wr_addr;
                xc_fifo_data[xc_fifo_tail] <= xc_wr_data;
                xc_fifo_tail               <= xc_fifo_tail + {{(XC_FIFO_LOG-1){1'b0}}, 1'b1};
            end
            if (do_dequeue) begin
                xc_fifo_head <= xc_fifo_head + {{(XC_FIFO_LOG-1){1'b0}}, 1'b1};
            end
            case ({do_enqueue, do_dequeue})
                2'b10:   xc_fifo_count <= xc_fifo_count + {{XC_FIFO_LOG{1'b0}}, 1'b1};
                2'b01:   xc_fifo_count <= xc_fifo_count - {{XC_FIFO_LOG{1'b0}}, 1'b1};
                default: ;  // 2'b11 net zero; 2'b00 no change
            endcase
        end
    end

    // synthesis translate_off
    always @(posedge clk)
        if (!reset && do_enqueue && !do_dequeue && xc_fifo_full)
            $error("%m mirror FIFO overflow at %0t (addr %0d)", $time, xc_wr_addr);
    // synthesis translate_on

    // Port B read: core_rd by default, DMA read-back when targeting ram_main.
    wire [`MAIN_ADDR_W-1:0] addr_main_rd =
        (dma_read_en && dma_rtarget == 3'd0) ? dma_raddr : core_rd_addr;

    wire [`NUM_LANES*`DATA_W-1:0] out_ram_main;

    BRAM_256b #(
        .ADDR_WIDTH(`MAIN_ADDR_W),
        .RAM_STYLE ("ultra"),
        .DEPTH     (`PT_MAIN_DEPTH),
        // URAM is 100% used: short cascades (2 x 3 deep instead of 6) let the
        // placer pack both clusters' chains into the URAM columns.
        .CASCADE_HEIGHT (3)
    ) u_ram_main (
        .clk    (clk),
        .we_a   (we_main),
        .addr_a (addr_main_wr),
        .din_a  (din_main),
        .addr_b (addr_main_rd),
        .dout_b (out_ram_main)
    );

    // ------------------------------------------------------------------------
    // ram_weight — TDP 2R + 1W. Port A doubles as DMA write + 2nd read.
    // Core reads via port B; w_rd_addr2 shares port A with DMA (DMA has
    // priority during preload — core isn't reading before `start`).
    // ------------------------------------------------------------------------
    wire we_weight = dma_write_en && (dma_target == 3'd2);

    wire [`W_MEM_ADDR_W-1:0] addr_weight_a =
        we_weight ? dma_addr[`W_MEM_ADDR_W-1:0] : w_rd_addr2[`W_MEM_ADDR_W-1:0];

    wire [`W_MEM_ADDR_W-1:0] addr_weight_b =
        (dma_read_en && dma_rtarget == 3'd2) ? dma_raddr[`W_MEM_ADDR_W-1:0]
                                             : w_rd_addr [`W_MEM_ADDR_W-1:0];

    // Words [0, W_LO_DEPTH) in BRAM, the rest in URAM: the XCK26 has 144 BRAM,
    // too few for 2 x 16,384 words. The top address bit picks the bank; both
    // halves are registered once more before the mux (read latency 2, also
    // for DMA read-back).
    localparam W_LO_ADDR_W = `W_MEM_ADDR_W - 1;
    wire hi_a = addr_weight_a[`W_MEM_ADDR_W-1];
    wire hi_b = addr_weight_b[`W_MEM_ADDR_W-1];
    reg  hi_a_r, hi_b_r;
    always @(posedge clk) begin
        hi_a_r <= hi_a;
        hi_b_r <= hi_b;
    end

    wire [`NUM_LANES*`DATA_W-1:0] lo_a, lo_b, up_a, up_b;

    // F3g: cap cascade at 4 BRAMs. The natural 8-BRAM CASDOUT chain was 1.73 ns
    // (post-F3f critical path). Splitting to 2 × 4-BRAM chains + fabric mux
    // halves CASDOUT propagation to ~0.87 ns. Zero cycle cost.
    BRAM_256b #(
        .ADDR_WIDTH     (W_LO_ADDR_W),
        .RAM_STYLE      ("block"),
        .DEPTH          (`W_LO_DEPTH),
        .CASCADE_HEIGHT (4)
    ) u_ram_weight_lo (
        .clk    (clk),
        .we_a   (we_weight && !hi_a),
        .addr_a (addr_weight_a[W_LO_ADDR_W-1:0]),
        .din_a  (dma_wdata),
        .dout_a (lo_a),
        .addr_b (addr_weight_b[W_LO_ADDR_W-1:0]),
        .dout_b (lo_b)
    );

    BRAM_256b #(
        .ADDR_WIDTH     (W_LO_ADDR_W),
        .RAM_STYLE      ("ultra_2r"),
        .DEPTH          (`W_MEM_DEPTH - `W_LO_DEPTH)
    ) u_ram_weight_hi (
        .clk    (clk),
        .we_a   (we_weight && hi_a),
        .addr_a (addr_weight_a[W_LO_ADDR_W-1:0]),
        .din_a  (dma_wdata),
        .dout_a (up_a),
        .addr_b (addr_weight_b[W_LO_ADDR_W-1:0]),
        .dout_b (up_b)
    );

    // Second read stage registered per half, before the bank select, so it
    // maps onto the URAM / BRAM output registers (read latency 2 cycles).
    reg  [`NUM_LANES*`DATA_W-1:0] lo_a_q, lo_b_q, up_a_q, up_b_q;
    reg                           hi_a_q, hi_b_q;
    always @(posedge clk) begin
        lo_a_q <= lo_a;   up_a_q <= up_a;   hi_a_q <= hi_a_r;
        lo_b_q <= lo_b;   up_b_q <= up_b;   hi_b_q <= hi_b_r;
    end
    wire [`NUM_LANES*`DATA_W-1:0] out_weight_a = hi_a_q ? up_a_q : lo_a_q;
    wire [`NUM_LANES*`DATA_W-1:0] out_weight_b = hi_b_q ? up_b_q : lo_b_q;

    // ------------------------------------------------------------------------
    // ram_const — distributed LUTRAM, C_MEM_DEPTH words. Port A DMA-write.
    // ------------------------------------------------------------------------
    localparam CONST_ADDR_W = `C_MEM_ADDR_W;
    wire we_const = dma_write_en && (dma_target == 3'd3);

    wire [CONST_ADDR_W-1:0] addr_const_a =
        we_const ? dma_addr[CONST_ADDR_W-1:0] : {CONST_ADDR_W{1'b0}};

    wire [CONST_ADDR_W-1:0] addr_const_b =
        (dma_read_en && dma_rtarget == 3'd3) ? dma_raddr[CONST_ADDR_W-1:0]
                                             : const_rd_addr[CONST_ADDR_W-1:0];

    wire [`NUM_LANES*`DATA_W-1:0] out_const;

    BRAM_256b #(
        .ADDR_WIDTH(CONST_ADDR_W),
        .RAM_STYLE ("distributed"),
        .DEPTH     (`C_MEM_DEPTH)
    ) u_ram_const (
        .clk    (clk),
        .we_a   (we_const),
        .addr_a (addr_const_a),
        .din_a  (dma_wdata),
        .addr_b (addr_const_b),
        .dout_b (out_const)
    );

    // ------------------------------------------------------------------------
    // Outputs
    // ------------------------------------------------------------------------
    assign core_rd_data  = out_ram_main;
    assign w_rd_data     = out_weight_b;    // port B
    assign w_rd_data2    = out_weight_a;    // port A (shared with DMA write)
    assign const_rd_data = out_const;

    assign dma_rdata = (dma_rtarget == 3'd2) ? out_weight_b :
                       (dma_rtarget == 3'd3) ? out_const    :
                                                out_ram_main;

endmodule
