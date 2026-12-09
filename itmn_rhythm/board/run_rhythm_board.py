"""Reference host loop for the rhythm core on the KV260 (PYNQ). NOT run on a board yet: merge it into
itmn_e2e_pynq.py, which already knows the overlay's names and clock setup.

Assumes the itmn_e2e system's address map and registers (thesis appendix, tab:regs-e2e):
  IP registers 0x8000_0000, memory window 0xA000_0000 (byte offset = target << 20 | word << 5),
  RUN_CNT 0x30 and CYC_TOTAL 0x34 (write clears), STRM_ERR 0x3C, one AXI DMA MM2S channel.

  sudo -E python3 run_rhythm_board.py <overlay.bit> [n_records]
Writes board_logits.csv and prints matches against logits_int.csv, latency and macro AUC.
"""
import json
import sys
import time

import numpy as np
from pynq import MMIO, Overlay, allocate

KIT = "."                                   # folder holding stream/ and board_testset/
DMA_NAME = "axi_dma_0"                      # adjust to the block design
REG_BASE, WIN_BASE = 0x8000_0000, 0xA000_0000
RUN_CNT, CYC_TOTAL, STRM_ERR = 0x30, 0x34, 0x3C
N_RUNS, N_CLS, LOGIT_WORD = 11, 12, 16272

idx = json.load(open(f"{KIT}/stream/stream_index.json"))
stream = np.fromfile(f"{KIT}/stream/stream.bin", np.uint8)
X = np.fromfile(f"{KIT}/board_testset/inputs_q411.bin", "<i2").reshape(-1, 12, 1000)
REF = np.loadtxt(f"{KIT}/board_testset/logits_int.csv", delimiter=",", skiprows=1, dtype=np.int64)[:, 1:]
Y = np.loadtxt(f"{KIT}/board_testset/labels.csv", delimiter=",", skiprows=1, dtype=np.int64)[:, 1:]
n = int(sys.argv[2]) if len(sys.argv) > 2 else len(X)

ol = Overlay(sys.argv[1])
dma = getattr(ol, DMA_NAME)
regs = MMIO(REG_BASE, 0x1000)
win = MMIO(WIN_BASE, 8 << 20)
buf = allocate(shape=(stream.size,), dtype=np.uint8)
buf[:] = stream
off = idx["ecg_input_word_offset"] * 32               # byte offset of the 1,000 raw-ECG words
ecg = buf[off:off + 1000 * 32].view("<i2").reshape(1000, 16)   # view into buf: word t, 16 lanes


def run(i):
    ecg[:, :12] = X[i].T                               # word t, lane l = lead l at t; lanes 12..15 stay 0
    buf.flush()
    regs.write(RUN_CNT, 0)
    regs.write(CYC_TOTAL, 0)
    t0 = time.perf_counter()
    dma.sendchannel.transfer(buf)
    while regs.read(RUN_CNT) < N_RUNS:
        pass
    ms = (time.perf_counter() - t0) * 1e3
    raw = win.array[(LOGIT_WORD << 5) // 4:((LOGIT_WORD << 5) // 4) + 8].copy()   # 32 bytes of word 16,272
    lg = raw.view("<i2")[:N_CLS].astype(np.int64)
    dma.sendchannel.wait()
    return lg, ms, regs.read(CYC_TOTAL), regs.read(STRM_ERR)


out, lat, ok = [], [], 0
for i in range(n):
    lg, ms, cyc, err = run(i)
    assert err == 0, f"record {i}: STRM_ERR {err:#x}"
    ok += int(np.array_equal(lg, REF[i]))
    out.append(lg)
    lat.append(ms)
    if i == 0:
        print("record 0 logits", lg.tolist(), "expected", REF[0].tolist(), "CYC_TOTAL", cyc)
L = np.array(out)
np.savetxt("board_logits.csv", np.c_[np.arange(n), L], fmt="%d", delimiter=",")
print(f"bit-exact records: {ok} / {n}")
print(f"end-to-end latency ms: median {np.median(lat):.2f}, min {np.min(lat):.2f}, max {np.max(lat):.2f}")
if n == len(X):
    from sklearn.metrics import roc_auc_score
    keep = [k for k in range(N_CLS) if 0 < Y[:, k].sum() < n]
    print("macro AUC", round(float(np.mean([roc_auc_score(Y[:, k], L[:, k]) for k in keep])), 4), "(expected 0.8928)")
