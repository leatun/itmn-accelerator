# Block diagrams

Drawn from the RTL of `itmn_e2e` (`itmn_e2e/src/` and `common/`); signal names are those of the source.

| Figure | Source module(s) | Shows |
|---|---|---|
| [datapath.svg](datapath.svg) | `itmn_e2e/src/Mamba_Top.v`, `Mamba_Cluster.v`, `common/Memory_Cluster.v` | the whole core: both clusters with their operand muxes and registers, PE lanes (DSP multipliers, adder, accumulator), state RAM, adder tree, LUT bank, FIN/MaxPool/GAP and write-back; mirrored writes, the stage barrier, the DMA port and the stage order of both phases |
| [pe.svg](pe.svg) | `common/Mamba_PE_v2.v` | one PE lane: register stages A, M, B1, B2, C and the five modes |
| [cluster.svg](cluster.svg) | `common/M_Cluster.v`, `H_RegFile.v`, `Reduce16Wide.v`, `LUT_Bank.v`, datapath of `Mamba_Cluster.v` | the 16-lane PE array with the state RAM, the scan output path, the tables and the write-back |
| [memory.svg](memory.svg) | `common/Memory_Cluster.v`, mirror logic of `itmn_e2e/src/Mamba_Top.v` | main RAM with its write arbiter and mirror queue, weight RAM, const RAM |

![Datapath](datapath.svg)
![PE](pe.svg)
![Cluster](cluster.svg)
![Memory](memory.svg)

## Rebuilding

The sources are TikZ (`src/fig_*.tex`, shared style in `src/figstyle.tex`). Each builds to a standalone PDF:

```
cd docs/src
pdflatex fig_datapath.tex          # or tectonic fig_datapath.tex
pdftocairo -svg fig_datapath.pdf ../datapath.svg
pdftoppm -png -r 250 -singlefile fig_datapath.pdf ../datapath
```
