"""Pack the rhythm core's load list (stream_dump.txt from tb_STREAM_DUMP) into the DMA command stream.

Format (thesis section 4.x, header table): every word is 256 bits, stored as 32 little-endian bytes
(bits [7:0] first, i.e. the low 128-bit beat first).
  WRITE header: [7:0] 0x01, [15:8] 0xA5, [18:16] dst, [46:32] base word, [79:64] count; then count data words.
                dst 6 = the same words into both weight RAMs (targets 2 and 4).
  RUN header:   [7:0] 0x02, [15:8] 0xA5, [63:32] T_MAX, [95:64] DIMS, [127:96] MODE, [159:128] PHASE,
                [191:160] GAP_INV (register layout of the IP: DIMS [8:0] CH_OUT, [24:16] CH_M;
                MODE [7:0] DT_RANK, [11:8] N_STATE_GRP, [12] USE_M5, [20:16] XP_OUT_GRP_IN;
                PHASE [0] PHASE_INC, [1] FIN_EN, [2] POOL_OUT, [3] ENC_EN, [4] GAP_EN, [24:16] CH_IN).
  NEW in the rhythm core: INC_SPLIT (2 bits) is placed at PHASE[6:5] (INC_SPLIT_LSB below); the AXI
  wrapper must route those bits to the core's INC_SPLIT input.

  python build_stream.py stream_dump.txt <out_dir>
Writes stream.bin, stream_index.json (word offset of the raw-ECG input block, header counts, RUN table),
and checks the packing: unpacking stream.bin must give the same memory contents as the dump at every RUN.
"""
import json
import sys

INC_SPLIT_LSB = 5
MAX_COUNT = 0xFFFF
ENC_IN_TARGET = 0
ENC_IN_BASE = 16256   # PT_ENC_IN of the rhythm layout (raw ECG words)


def parse(path):
    ops = []
    for line in open(path):
        f = line.split()
        if f[0] == "W":
            ops.append(("W", int(f[1]), int(f[2]), int(f[3], 16)))
        elif f[0] == "R":
            ops.append(("R",) + tuple(int(v) for v in f[1:]))
    return ops


def run_word(r):
    t_max, ch_out, ch_m, dt_rank, nsg, use_m5, xpo, gap_inv, inc, fin, pool, enc, gap, ch_in, split = r[1:]
    dims = ch_out | (ch_m << 16)
    mode = dt_rank | (nsg << 8) | (use_m5 << 12) | (xpo << 16)
    phase = inc | (fin << 1) | (pool << 2) | (enc << 3) | (gap << 4) | (split << INC_SPLIT_LSB) | (ch_in << 16)
    w = 0x02 | (0xA5 << 8) | (t_max << 32) | (dims << 64) | (mode << 96) | (phase << 128) | (gap_inv << 160)
    return w, dict(T_MAX=t_max, DIMS=f"0x{dims:08X}", MODE=f"0x{mode:08X}", PHASE=f"0x{phase:08X}", GAP_INV=gap_inv)


def to_records(ops):
    """Per phase (the writes before each RUN): keep the last word written to each (target, addr), merge
    target 2 and 4 words that are equal at the same address into dst 6, sort by address and cut runs of
    consecutive addresses into WRITE records. The core only sees memory contents at RUN time, so this is
    equivalent to the dump's order; main() checks that equivalence at every RUN."""
    recs, cur = [], {}
    for o in ops:
        if o[0] == "W":
            cur[(o[1], o[2])] = o[3]
            continue
        merged = {}
        for (t, a), d in cur.items():
            if t == 2 and cur.get((4, a)) == d:
                merged[(6, a)] = d
            elif t == 4 and cur.get((2, a)) == d:
                continue
            else:
                merged[(t, a)] = d
        for (t, a) in sorted(merged, key=lambda k: (k[0] != ENC_IN_TARGET, k)):
            d = merged[(t, a)]
            last = recs[-1] if recs else None
            if last and last[0] == "WR" and last[1] == t and last[2] + len(last[3]) == a and len(last[3]) < MAX_COUNT:
                last[3].append(d)
            else:
                recs.append(["WR", t, a, [d]])
        recs.append(o)
        cur = {}
    assert not cur, "writes after the last RUN"
    return recs


def snapshots(ops):
    """Memory contents (target, addr) -> word at each RUN, plus the RUN configs."""
    mem, snaps = {}, []
    for o in ops:
        if o[0] == "W":
            mem[(o[1], o[2])] = o[3]
        else:
            snaps.append((dict(mem), o))
    return snaps


def pack(recs):
    words, runs, enc_off, n_wr = [], [], None, 0
    start, hdr = 0, 0
    for r in recs:
        if r[0] == "R":
            w, cfg = run_word(r)
            words.append(w)
            cfg.update(phase_words=len(words) - start, phase_write_headers=hdr)
            start, hdr = len(words), 0
            runs.append(cfg)
        else:
            _, dst, base, data = r
            words.append(0x01 | (0xA5 << 8) | (dst << 16) | (base << 32) | (len(data) << 64))
            n_wr += 1
            hdr += 1
            if dst == ENC_IN_TARGET and enc_off is None and runs == [] and base == ENC_IN_BASE and len(data) == 1000:
                enc_off = len(words)
            words.extend(data)
    return words, runs, enc_off, n_wr


def unpack(words):
    """Expand the stream back into the dump's op list (dst 6 -> target 2 then 4)."""
    ops, i = [], 0
    while i < len(words):
        h = words[i]
        op, chk = h & 0xFF, (h >> 8) & 0xFF
        assert chk == 0xA5, i
        if op == 0x01:
            dst, base, cnt = (h >> 16) & 7, (h >> 32) & 0x7FFF, (h >> 64) & 0xFFFF
            for k in range(cnt):
                d = words[i + 1 + k]
                if dst == 6:
                    ops += [("W", 2, base + k, d), ("W", 4, base + k, d)]
                else:
                    ops.append(("W", dst, base + k, d))
            i += 1 + cnt
        else:
            assert op == 0x02, i
            g = lambda lo, n: (h >> lo) & ((1 << n) - 1)
            dims, mode, phase = g(64, 32), g(96, 32), g(128, 32)
            ops.append(("R", g(32, 32), dims & 0x1FF, (dims >> 16) & 0x1FF, mode & 0xFF, (mode >> 8) & 0xF,
                        (mode >> 12) & 1, (mode >> 16) & 0x1F, g(160, 32), phase & 1, (phase >> 1) & 1,
                        (phase >> 2) & 1, (phase >> 3) & 1, (phase >> 4) & 1, (phase >> 16) & 0x1FF,
                        (phase >> INC_SPLIT_LSB) & 3))
            i += 1
    return ops


def main():
    dump, out = sys.argv[1], sys.argv[2]
    ops = parse(dump)
    words, runs, enc_off, n_wr = pack(to_records(ops))
    assert snapshots(unpack(words)) == snapshots(ops), "stream memory state differs from the dump at a RUN"
    assert enc_off is not None
    with open(f"{out}/stream.bin", "wb") as f:
        for w in words:
            f.write(w.to_bytes(32, "little"))
    idx = dict(words=len(words), bytes=32 * len(words), write_headers=n_wr, run_headers=len(runs),
               data_words=len(words) - n_wr - len(runs), dump_writes=sum(o[0] == "W" for o in ops),
               ecg_input_word_offset=enc_off, ecg_input_words=1000,
               ecg_input_layout="word t (t = 0..999): lane l (bits 16l+15..16l) = lead l sample t, l = 0..11; "
                                "lanes 12..15 zero",
               inc_split_bits="PHASE[6:5]", runs=runs)
    json.dump(idx, open(f"{out}/stream_index.json", "w"), indent=1)
    print({k: v for k, v in idx.items() if k != "runs"})


if __name__ == "__main__":
    main()
