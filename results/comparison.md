# Comparison

Figures of other designs are taken from their papers (listed at the end). Ours are for `itmn_e2e` from
`results/README.md`: 250 MHz, post-route out of context, power from the Vivado estimate.

## 1. Mamba accelerators

| Design | Workload | Device (nm) | MHz | Arithmetic | kLUT | DSP | BRAM / URAM | Throughput | GOP/s <sup>h</sup> | Power | GOP/s/W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MARCA [1] | Mamba1 130M-2.8B, LM | ASIC (28) | 1,000 | 32-bit fixed | 221.9 mm² (synthesized) | | | speedups only | - | 10.44 W | - |
| FastMamba [2] | Mamba2-2.7B, decode | VC709 (28) | 250 | W8A8, PoT SSM | 334.8 | 3,333 | 956 / - | 5.68 tok/s | 30.7 | 9.3 W <sup>a</sup> | 3.3 |
| LightMamba [3] | Mamba2-2.7B, decode | VCK190 (7) | 400 | W4A4 | 107 | 228 | 912 / 61 | 7.21 tok/s | 38.9 | 3.2 W <sup>a</sup> | 12.3 |
| SpecMamba [4] | Mamba2-2.7B <sup>b</sup>, decode | VCK190 (7) | 400 | INT4 | 536 | 1,106 | 1,223 / 141 | 20.6 tok/s | 111 | - <sup>b</sup> | - |
| LowRank-SSM [5] | Mamba2-2.7B <sup>c</sup>, decode | VC1902 (7) | 230 | INT8 weights | 233.5 | 1,624 | 309.5 / 101 | 16.79 tok/s | 90.7 | 6.9 W <sup>d</sup> | 13.2 |
| eMamba [6] | Mamba, point clouds | ZCU102 (16) | 100 | INT8 | 188 <sup>e</sup> | ≈297 <sup>e</sup> | 0 / - | 16.4 µs/frame | - | - | - |
| ViM-Q [7] | ViM-t, images | ZCU102 (16) | 350 | W4A8 | 121.7 <sup>f</sup> | 1,377 | 737 / - | 53.8 ms/image | - | 12.8 W <sup>g</sup> | - |
| **This work** | **ITMN (Mamba1), ECG** | **KV260 (16)** | **250** | **16-bit fixed** | **49.3** | **76** | **114 / 32** | **34.06 ms/record** | **14.0 <sup>i</sup>** | **1.60 W <sup>g</sup>** | **8.8** |

Normalized to the resources (designs that report a throughput in operations):

| Design | GOP/s per DSP | GOP/s per kLUT |
|---|---|---|
| FastMamba | 0.009 | 0.092 |
| LightMamba | 0.171 | 0.364 |
| SpecMamba | 0.100 | 0.207 |
| LowRank-SSM | 0.056 | 0.388 |
| **This work** | **0.184** | **0.284** |

Mamba1, Mamba2: the two generations of the Mamba block. LM: language model.
<sup>a</sup> Derived from the reported energy efficiency (LightMamba: measured on board).
<sup>b</sup> With a 370M draft model (speculative decoding); energy efficiency reported only relative to LightMamba (1.26x).
<sup>c</sup> Low-rank projections.
<sup>d</sup> Board power minus idle power.
<sup>e</sup> From the reported 68.5 % LUT and 11.8 % DSP utilization of the ZCU102.
<sup>f</sup> Plus 27.5 k LUTs used as memory.
<sup>g</sup> Vivado estimate.
<sup>h</sup> For the language models, dense-equivalent: two operations per model parameter per generated token
(5.4 GOP for Mamba2-2.7B) times the reported tokens per second. Batch-1 decoding is memory-bound, and LowRank-SSM's
low-rank projections perform fewer operations, so these figures measure delivered model work, not peak compute.
<sup>i</sup> Estimated work per record: about 239 M MAC = 0.478 GOP. Convolutions and FC 91.90 M MAC and the Mamba
linear layers 118.54 M MAC (counted with forward hooks on the model); the scan about 28.7 M (7.168 M state updates at
about 4 multiplies each). Element-wise operations (batch norm, ReLU, RMSNorm, SiLU, pooling) are not counted.
Peak of the PE arrays: 64 MAC per cycle = 32 GOP/s, so about 44 % is used.

Reading the table:
- The language-model designs decode Mamba2-2.7B with weights streamed from DRAM in 4- or 8-bit arithmetic; this
  design runs a 0.43 M-parameter model from on-chip memory in 16-bit arithmetic. Throughput and per-resource figures
  measure delivered work in each design's own setting.
- Our power is an estimate of the accelerator alone; the measured figures of [2], [3] and [5] include the board's
  processing system and DRAM.
- `mamba_only/bench` (`results/bench.csv`) runs the Mamba mixer of this design at the layer sizes of Mamba,
  Mamba2, Vim and eMamba models. It counts cycles only (no data checked, a Mamba1-shaped scan on the Mamba2 rows,
  modelled weight streaming) and does not implement the other papers' techniques; it shows how the datapath scales
  with model size, not a comparison with those designs.

## 2. FPGA ECG classifiers

| | MINA [8] | ECG-LDC [9] | This work |
|---|---|---|---|
| Data | MIT-BIH | MIT-BIH | PTB-XL |
| Input | one beat | one beat | 12 leads, 10 s |
| Task | 5 beat classes | 5 beat classes | 5 diagnostic classes, multi-label |
| Model | 1-D CNN | hypervectors | Inception + Mamba |
| Parameters | 6.5 k | 3.86 kB model | 429 k |
| Platform | ZCU102 | Pynq-Z2 <sup>a</sup> | KV260 |
| MHz | 250 | 50 | 250 |
| Precision | 16-bit fixed | binary, 8-bit input | 16-bit fixed |
| LUT / FF | 24.7 k / 11.2 k | 5.7 k / 4.8 k | 49.3 k / 34.3 k |
| BRAM / DSP | 4.5 / 40 | 4 / 0 | 114 (+32 URAM) / 76 |
| Latency | 34.45 µs/beat | 23.9 µs/beat | 34.06 ms/record |
| GOP/s | 9.85 | - | 14.0 <sup>c</sup> |
| GOP/s per DSP | 0.246 | - | 0.184 |
| eLUT = LUT + 280 DSP + 784 BRAM | 39.4 k | 8.8 k | 160 k <sup>d</sup> |
| GOP/s per M eLUT | 249.9 | - | 87.5 <sup>d</sup> |
| Power | 0.83 W | 0.14 W <sup>b</sup> | 1.60 W <sup>b</sup> |
| Accuracy | 99.37 % acc. | 97.18 % acc. | 0.909 macro AUC <sup>e</sup> |

<sup>a</sup> Accelerator core. With the processor and the AXI subsystem: 8.3 k LUTs, 4.20 ms per beat, 1.71 W.
<sup>b</sup> Vivado estimate for the accelerator.
<sup>c</sup> Estimated operation count, see note i of table 1.
<sup>d</sup> UltraRAM excluded (the metric does not define it); counting each URAM as eight BRAMs: 361 k eLUT,
38.8 GOP/s per M eLUT.
<sup>e</sup> Integer (Q4.11) model that the RTL computes, test fold of 2,158 records; the float model reaches 0.926.

The ECG designs classify single heartbeats with small models. This design classifies a whole 12-lead, 10-s record
into five overlapping diagnostic classes with a model of 429 k parameters, about 0.48 GOP per record.

## 3. Same model on CPU and GPU

Batch 1, float model (PyTorch; `mamba_ssm` CUDA kernels on the GPU). Medians over 200 (GPU) and 50 (CPU) runs; the
CPU and GPU logits agree to 0.0027.

| Platform | Format | ms / record | W | mJ / record |
|---|---|---|---|---|
| Core i5-12500H, 8 threads <sup>a</sup> | FP32 | 154.5 | - | - |
| GeForce RTX 3050 Laptop | FP32 | 5.89 | 22.2 (board) | 131 |
| **This work, KV260** | **Q4.11** | **34.06** | **1.60 (on-chip estimate)** | **54.6** |

<sup>a</sup> The scan runs the library's pure-PyTorch reference (`selective_scan_ref`), since the CUDA kernel does not
run on the CPU; this is not an optimized CPU implementation (1 thread: 151.1 ms).

The GPU is 5.8x faster on one record; the accelerator uses 2.4x less energy per record (its figure excludes the
KV260's processing system and DRAM). With batches of 64 the GPU reaches 0.70 ms per record. A record is 10 s of
signal, so the accelerator runs about 290x faster than real time.

## References

1. "MARCA: Mamba accelerator with reconfigurable architecture," ICCAD 2024.
2. "FastMamba: A high-speed and efficient Mamba accelerator on FPGA with accurate quantization," arXiv:2505.18975.
3. "LightMamba: Efficient Mamba acceleration on FPGA with quantization and hardware co-design," arXiv:2502.15260.
4. "SpecMamba: Accelerating Mamba inference on FPGA with speculative decoding," ICCAD 2025.
5. "LowRank-SSM: Hardware-software co-design for rank-reduced Mamba acceleration on FPGA," arXiv:2608.02954.
6. "eMamba: Efficient acceleration framework for Mamba models in edge computing," ACM TECS 2025.
7. "ViM-Q: Scalable algorithm-hardware co-design for vision Mamba model inference on FPGA," arXiv:2605.01935.
8. "MINA: A hardware-efficient and flexible mini-InceptionNet accelerator for ECG classification in wearable
   devices," IEEE TCAS-I 2025.
9. "ECG-LDC: A hardware-efficient low-dimensional computing framework for ECG arrhythmia classification,"
   arXiv:2607.09680.
