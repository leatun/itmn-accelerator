`ifndef PARAMETER_V3
`define PARAMETER_V3

// Q4.11 fixed-point
`define DATA_W            16
`define ACC_W             40
`define FRAC_BITS         11

// Mamba_PE modes
`define MAMBA_PE_IDLE     3'd0
`define MAMBA_PE_MAC      3'd1
`define MAMBA_PE_MUL      3'd2
`define MAMBA_PE_ADD      3'd3
`define MAMBA_PE_SSM      3'd4
`define MAMBA_PE_MAC2     3'd5
`define MAMBA_PE_MUL2     3'd6

// H_RegFile geometry (SSM state). Synth uses these defaults; TBs override
// H_ADDR_W/H_DEPTH on Mamba_Top. Must cover every address M6 can generate
// and every address H_INIT zeroes (d_inner words).
`define H_ADDR_W          9
`define H_DEPTH           512

// ============================================================================
// Per-timestep unified memory layout (ram_main, mirrored across clusters)
//   Sized for the rhythm model: B0..B3 d_model 128 / d_inner 256,
//   B4 d_model 256 / d_inner 512 (CH_OUT<=16, CH_M<=32), T<=1000.
//   Slot 0..3 = lifetime-aliased scratch (32 words each).
//   Slot CIRC = X_INNER_CIRC 4-tap circular (128 words).
//   Slot BULK = INPUT / MAMBA_OUT aliased (T x CH_OUT words).
//   Mirrored between clusters: [0, PT_DELTA) and [PT_INPUT, depth).
// ============================================================================
`define PT_X_NORM         15'd0       // Slot 0 (also X_PROJ, Y_GATED - disjoint lifetimes)
`define PT_X_PROJ         15'd0
`define PT_Y_GATED        15'd0
`define PT_X_CONV         15'd32      // Slot 1 (also U, Y_SSM)
`define PT_U              15'd32
`define PT_Y_SSM          15'd32
`define PT_DELTA          15'd64      // Slot 2
`define PT_Z_GATE         15'd96      // Slot 3 (hold M1B -> M7)
`define PT_X_INNER_CIRC   15'd128     // Slot CIRC - 4x32 words, addr = (t%4)*CH_M + c_grp
`define PT_INPUT          15'd256     // Slot BULK - preload input, T x CH_OUT words
`define PT_MAMBA_OUT      15'd256     // Slot BULK - aliased with INPUT (INPUT[t] dies before MAMBA_OUT[t] is written)
// ITM regions (T x CH_OUT words each, sized for B0: T=1000, CH_OUT=8)
//   PT_X_IN / PT_INC_OUT : block input -> inception branch outputs (branch b =
//                          word b of each t) -> FIN in place -> MaxPool2 in place
//                          -> next block's input
//   PT_MP3 / PT_BOT      : maxpool3(P1) for B1 (per cluster, own t parity compacted:
//                          ceil(T/2) x CH_OUT words), then bottleneck (T x d_out/64)
`define PT_X_IN           15'd8256
`define PT_INC_OUT        15'd8256
`define PT_MP3            15'd16256
`define PT_BOT            15'd16256
`define PT_MAIN_DEPTH     20256       // 256 + 2 x 8000 + 4000, <= 5 URAM rows (20480)

// Main-bus address width: covers the largest RAM and is the unified DMA
// address bus width. Memory_Cluster narrows it per RAM.
`define MAIN_ADDR_W       15

// Weight RAM, one per cluster: words [0, W_LO_DEPTH) in BRAM (TDP for MAC2
// dual read), the rest in URAM. Even output groups live in c0's RAM, odd in
// c1's, both compacted; SMALLS duplicated.
//   Mamba layout sized for B4 (d_inner=512, d_model=256, dt_rank=16):
//     [0..2688)      SMALLS resident:
//                      W_DW      [0..128)      d_inner*4/16
//                      W_XPROJ   [128..1664)   48*d_inner/16
//                      W_DTPROJ  [1664..2176)  d_inner*dt_rank/16
//                      W_A       [2176..2688)  d_inner*d_state/16
//     [2688..6784)   W_INPROJ_X (d_inner*d_model/32 = 4096 words)
//     [6784..10880)  W_INPROJ_Z
//     [10880..14976) W_OUTPROJ
//     [14976..15232) W_FC (block 4 head)
`define W_MEM_DEPTH       16384
`define W_MEM_ADDR_W      14
`define W_LO_DEPTH        8192        // BRAM part; [8192, 16384) is URAM
`define W_DW_BASE         15'd0
`define W_XPROJ_BASE      15'd128
`define W_DTPROJ_BASE     15'd1664
`define W_A_BASE          15'd2176
`define W_INPROJ_X_BASE   15'd2688
`define W_INPROJ_Z_BASE   15'd6784
`define W_OUTPROJ_BASE    15'd10880
`define W_FC_BASE         15'd14976   // block 4 head: FC 256 -> n_cls (1 group x 256 words)

// INC-phase weight layout. ram_weight is reloaded by the host per phase (INC
// phase, then MAMBA phase), so these overlay the Mamba bases above. Inception
// stages split work by time, so both clusters hold the full (uncompacted)
// weights: word = base + g*len + k, 16 output lanes per word. Sized for the
// B4 INC phase (d_in 128, d_out 256) up to branch 3; B4's branch 4 (9,984
// words) does not fit beside them, so B4 runs its INC phase in two parts
// (INC_SPLIT) and part 2 loads branch 4 alone at W_B4_SPLIT_BASE.
`define W_P1_BASE         15'd0       // d_out x d_in / 16 words (B4: 2048)
`define W_BOT_BASE        15'd2048    // (d_out/4) x d_out / 16 (B4: 1024)
`define W_B1_BASE         15'd3072    // (d_out/4) x d_out / 16 (B4: 1024)
`define W_B2_BASE         15'd4096    // (d_out/4) x 9  x (d_out/4) / 16 (B4: 2304)
`define W_B3_BASE         15'd6400    // (d_out/4) x 19 x (d_out/4) / 16 (B4: 4864), ends 11264
`define W_B4_BASE         15'd11264   // (d_out/4) x 39 x (d_out/4) / 16 (B0..B3: 2496), ends 13760
`define W_B4_SPLIT_BASE   15'd0       // INC_SPLIT part 2: B4 branch 4 alone (9984 words)
`define W_ENC_BASE        15'd13760   // encoder 12(->16) x 128: 8 groups x 16 words

// INC_SPLIT codes (INC phase only)
`define INC_SPLIT_NONE    2'd0
`define INC_SPLIT_PART1   2'd1        // P1 .. branch 3, then done
`define INC_SPLIT_PART2   2'd2        // branch 4 only

// Const RAM (LUTRAM), duplicated per cluster
`define C_MEM_DEPTH       256
`define C_MEM_ADDR_W      8
`define C_W_NORM_BASE     15'd0       // d_model/16 words (16)
`define C_B_DW_BASE       15'd16      // d_inner/16 words (32)
`define C_B_DT_BASE       15'd48
`define C_D_PARAM_BASE    15'd80
`define C_P1_BIAS_BASE    15'd112     // INC phase: P1 fused-BN bias, d_out/16 words
`define C_INC_SCALE_BASE  15'd128     // FIN: inception BN scale, d_out/16 words (Mamba phase)
`define C_INC_SHIFT_BASE  15'd144     // FIN: inception BN shift, d_out/16 words
`define C_ENC_BIAS_BASE   15'd160     // encoder fused-BN bias, 8 words (INC phase, block 0)
`define C_FC_BIAS_BASE    15'd168     // FC bias, 1 word (lanes 0..n_cls-1)

// ============================================================================
// Datapath geometry
// ============================================================================
// NUM_LANES is a plain integer so it can be used in generate loop bounds and
// replication counts (Verilog requires elaboration-time ints).
`define NUM_LANES         16
`define LANE_MAX          (`NUM_LANES - 1)  // ctr_l rolls over at this value

// M2 depthwise conv: 4 taps x 16b = 1 weight word per c_grp
`define M2_WEIGHT_STRIDE  15'd4

// Fixed-point saturation output values (16-bit)
`define SAT16_MAX         16'sh7FFF
`define SAT16_MIN         16'sh8000  // = -32768 signed

// cur_stage enum (5-bit: room for the ITM stages)
`define STG_M1A           5'd0
`define STG_M1B           5'd1
`define STG_M2            5'd2
`define STG_M3            5'd3
`define STG_M4            5'd4
`define STG_M5            5'd5
`define STG_M6            5'd6
`define STG_M7            5'd7
`define STG_M8            5'd8
`define STG_RN            5'd9
`define STG_P1            5'd10       // INC phase: block P1 (k=1 conv + fused BN)
`define STG_MP3           5'd11       // INC phase: maxpool3 (k3 s1, edge-clamped) of P1 -> PT_MP3
`define STG_B1            5'd12       // INC phase: branch 1 = k1 conv of MP3 -> INC_OUT word 0
`define STG_BOT           5'd13       // INC phase: bottleneck k1 conv of P1 -> PT_BOT
`define STG_B2            5'd14       // INC phase: branch 2 = k9  conv of BOT -> INC_OUT words dim/16*1..
`define STG_B3            5'd15       // INC phase: branch 3 = k19 conv of BOT -> INC_OUT words dim/16*2..
`define STG_B4            5'd16       // INC phase: branch 4 = k39 conv of BOT -> INC_OUT words dim/16*3..
`define STG_ENC           5'd17       // INC phase, block 0: encoder k1 conv 12 -> 128 (+ bias) -> PT_X_IN
`define PT_ENC_IN         15'd16256   // raw 12-lead input, 1 word/t (lanes 12..15 = 0); MP3 region is free
`define STG_GAP           5'd18       // block 4: GAP finalize (acc * INV_T >> 15) -> PT_GAP
`define STG_FC            5'd19       // block 4: FC head GAP -> logits (+ bias) -> PT_LOGITS
`define PT_GAP            15'd16256   // GAP vector, CH_OUT words (BOT region is dead in the Mamba phase)
`define PT_LOGITS         15'd16272   // FC logits, word 0 lanes 0..n_cls-1 (+1 dummy word from c1)

`endif
