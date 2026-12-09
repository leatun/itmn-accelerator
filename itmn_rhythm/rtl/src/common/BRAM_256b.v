`timescale 1ns / 1ps

// ============================================================================
// BRAM_256b — dual-port memory wrapper.
//
// Two generated implementations keyed off RAM_STYLE:
//
//   RAM_STYLE = "ultra":
//     - 1W1R simple-dual-port pattern (URAM-friendly).
//     - Port A: WRITE-ONLY  (dout_a kept zero — no same-port read).
//     - Port B: READ-ONLY   (addr_b → dout_b, registered).
//     - No per-entry initial block (URAM in UltraScale+ cannot infer explicit
//       init; HW power-on default is 0).
//     - URAM supports exactly 1W1R per port with no simultaneous same-port
//       read+write. Keeping port A write-only avoids the inference fallback
//       to BRAM that occurs when dout_a drives logic.
//
//   RAM_STYLE = "block" or "distributed":
//     - TDP 1W+2R pattern (READ_FIRST on port A — dout_a reflects OLD value on
//       same-address write).
//     - Consumers that don't need dout_a may leave it dangling.
//     - Enables MAC2 dual-weight fetch from one physical BRAM.
//     - Explicit zero init so Vivado emits BRAM INIT_* strings (BRAMs and
//       distributed RAM both honor initial-block contents at bitstream time).
//
// Parameters:
//   ADDR_WIDTH     : address bus width (controller uses 15-bit globally).
//   DATA_WIDTH     : word width (256-bit).
//   RAM_STYLE      : "ultra" | "block" | "distributed".
//   DEPTH          : actual entry count.
//   CASCADE_HEIGHT : max BRAMs chained via CASDOUT. Default 1024 = unlimited
//                    (Vivado picks the natural cascade). Set to 4 for ram_weight
//                    (F3g) to split the 8-BRAM cascade and halve CASDOUT delay.
// ============================================================================

module BRAM_256b #(
    parameter ADDR_WIDTH     = 15,
    parameter DATA_WIDTH     = 256,
    parameter RAM_STYLE      = "block",
    parameter DEPTH          = (1 << ADDR_WIDTH),
    parameter CASCADE_HEIGHT = 1024
) (
    input clk,
    input we_a,
    input [ADDR_WIDTH-1:0] addr_a,
    input [DATA_WIDTH-1:0] din_a,
    output reg [DATA_WIDTH-1:0] dout_a,
    input [ADDR_WIDTH-1:0] addr_b,
    output reg [DATA_WIDTH-1:0] dout_b
);

    generate
        if (RAM_STYLE == "ultra") begin : URAM_IMPL
            (* ram_style = "ultra", cascade_height = CASCADE_HEIGHT *)
            reg [DATA_WIDTH-1:0] ram [0:DEPTH-1];
            // No initial block — URAM cannot be inferred with per-entry init.
            // dout_a tied to zero (write-only port). Vivado DCE will drop it
            // through the dangling instantiation port.
            always @(posedge clk) begin
                if (we_a) ram[addr_a] <= din_a;
                dout_a <= {DATA_WIDTH{1'b0}};
                dout_b <= ram[addr_b];
            end
        end else if (RAM_STYLE == "ultra_2r") begin : URAM_2R_IMPL
            // URAM with reads on both ports (port A also takes the writes):
            // the upper half of ram_weight, which MAC2 reads twice per cycle.
            // Port A is NO_CHANGE (the only write mode URAM supports on a
            // read/write port); writes come from DMA while the core is idle.
            (* ram_style = "ultra", cascade_height = CASCADE_HEIGHT *)
            reg [DATA_WIDTH-1:0] ram [0:DEPTH-1];
            always @(posedge clk) begin
                if (we_a) ram[addr_a] <= din_a;
                else      dout_a <= ram[addr_a];
                dout_b <= ram[addr_b];
            end
        end else begin : BRAM_IMPL
            (* ram_style = RAM_STYLE, cascade_height = CASCADE_HEIGHT *)
            reg [DATA_WIDTH-1:0] ram [0:DEPTH-1];
            integer i_init;
            initial begin
                for (i_init = 0; i_init < DEPTH; i_init = i_init + 1)
                    ram[i_init] = {DATA_WIDTH{1'b0}};
            end
            always @(posedge clk) begin
                if (we_a) ram[addr_a] <= din_a;
                dout_a <= ram[addr_a];   // READ_FIRST: old value on same-addr write
                dout_b <= ram[addr_b];
            end
        end
    endgenerate

endmodule
