// ============================================================================
// goldens.vh — shared golden-path macro for all ITMN testbenches.
//
// Purpose: single source of truth for golden files across all variants
//          (01_single_cluster, 02_dual_cluster_itmn, and future). No file
//          duplication per variant.
//
// Usage in TB:
//     `include "goldens.vh"
//     ...
//     $readmemh({`GOLDEN_ROOT, "/block_00_layer00/P1_Weight_Fused.txt"}, mem);
//
// Override options (in priority order):
//
//   1. Vivado project setting  → most portable
//        set_property -name {verilog_options.defines} \
//                     -value {GOLDEN_ROOT="D:/my/custom/path"} \
//                     [get_filesets sim_1]
//
//   2. Command-line vlog       → CI / batch flows
//        vlog +define+GOLDEN_ROOT=\"D:/my/custom/path\" ...
//
//   3. This header default     → falls through if none of above set
//
// Actual golden data lives at:
//   ITMN_RTL_srcs/_goldens_itmn/
//     ├── encoder/ block_XX_layerYY/ gap_fc/ multi/
//     └── exp_lut.txt silu_lut.txt softplus_lut.txt rsqrt_q97.txt
// ============================================================================

`ifndef GOLDEN_ROOT
  `define GOLDEN_ROOT "C:/Users/ADMIN/Downloads/DoAn1/DoAn1/_goldens_itmn_rhythm"
`endif
