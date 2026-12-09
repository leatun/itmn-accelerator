`include "_parameter.v"

// ============================================================================
// H_RegFile — on-chip h_state storage for Mamba SSM scan (16-lane cluster).
//
// Layout:
//   - 1 word = 16 lanes × 16-bit = 256-bit
//   - Each word holds h[c, s=0..15] for one channel c.
//   - Addressing convention (FSM_M drives):
//        addr = c       (channel index, 0..d_inner-1)
//   - With d_state=16 fitting one word, no state-pass folding needed.
//
// Capacity: each cluster holds d_inner/2 channels (B4: 256 words); H_INIT
// zeroes d_inner words, so DEPTH = 512. In BRAM (4 BRAM36 at 256 bits wide):
// the rhythm core's URAM is fully used by ram_main and ram_weight.
//
// Ports:
//   - 1 write port (sync, 1-cycle write)
//   - 1 read  port (sync, 1-cycle latency: rd_addr on cycle N → rd_data on N+1)
//
// Memory contents are undefined after reset; S_H_INIT zero-fills them.
// ============================================================================
module H_RegFile #(
    parameter ADDR_W = `H_ADDR_W,   // default from _parameter.v
    parameter DEPTH  = `H_DEPTH     // default from _parameter.v
) (
    input  wire                clk,
    input  wire                rst,

    // Write port
    input  wire                wr_en,
    input  wire [ADDR_W-1:0]   wr_addr,
    input  wire [`NUM_LANES*`DATA_W-1:0] wr_data,

    // Read port (1-cycle latency)
    input  wire [ADDR_W-1:0]   rd_addr,
    output reg  [`NUM_LANES*`DATA_W-1:0] rd_data
);

    (* ram_style = "block" *)
    reg [`NUM_LANES*`DATA_W-1:0] mem [0:DEPTH-1];

    // No initial block: Mamba_Cluster's S_H_INIT zeroes every address M6 can
    // read before the scan starts.

    // Synchronous write
    always @(posedge clk) begin
        if (wr_en) mem[wr_addr] <= wr_data;
    end

    // Synchronous read (1-cycle latency). No reset on rd_data, so the read
    // register maps into the BRAM; nothing reads H before S_H_INIT.
    always @(posedge clk) begin
        rd_data <= mem[rd_addr];
    end

endmodule
