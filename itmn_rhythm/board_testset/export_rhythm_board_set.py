"""Board test set for the rhythm core: every PTB-XL rhythm test record as the accelerator's Q4.11 input,
the integer model's 12 logits for it, and its true labels.

Runs in WSL (venv python) from /home/letun/ITMN_Latest:
  python <this file> <out_dir> <hw_partial.npz> <golden_root>

The integer logits are not recomputed: hw_partial.npz (review5/rhythm_eval, written by
eval_rhythm_resumable.py with the RTL-exact itmn_pipeline) stores ph = sigmoid(logit / 2048) per record,
so logit = round(2048 * log(ph / (1 - ph))); the script checks that this round-trips exactly and that
record 0's input and logits equal the RTL goldens.

Writes to <out_dir>:
  inputs_q411.bin   int16 LE, shape (N, 12, 1000), channel-major per record (ch0 t0..t999, ch1 ...),
                    the order of <golden_root>/encoder/Encoder_Input_X.txt
  logits_int.csv    record, 12 logits (Q4.11 integers)
  labels.csv        record, 12 multi-hot labels (the order of the 12 logits)
  summary.txt       counts, record 0 logits, per-label and macro AUC of the integer logits
"""
import os
import sys

sys.path.insert(0, '/home/letun/ITMN_Latest')
os.chdir('/home/letun/ITMN_Latest')
import numpy as np
from sklearn.metrics import roc_auc_score

import itmn_pipeline as P
from dataset import get_loaders
from utils.utils import get_config

NAMES = ['SR', 'AFIB', 'STACH', 'SARRH', 'SBRAD', 'PACE', 'SVARR', 'BIGU', 'AFLT', 'SVTAC', 'PSVT', 'TRIGU']
out, f_hw, groot = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)


def hex16(path):
    v = np.array([int(s, 16) for s in open(path).read().split()], np.int64)
    return np.where(v >= 32768, v - 65536, v)


ph = np.load(f_hw)['ph']
L = np.rint(P.SCALE * np.log(ph / (1.0 - ph))).astype(np.int64)
assert np.array_equal(1.0 / (1.0 + np.exp(-L.astype(np.float64) / P.SCALE)), ph), 'logit round-trip not exact'

params = get_config('config.yaml')
_, _, single, n_cls, _ = get_loaders(params['data'], 'rhythm', batch_size=1)
ds = single.dataset
n = len(ds)
assert n_cls == 12 and n == len(ph), (n_cls, n, len(ph))
X = np.empty((n, 12, 1000), np.int16)
Y = np.empty((n, 12), np.int64)
for i in range(n):
    s = ds[i]
    x = np.asarray(P.q(np.asarray(s['waveform']).T), np.int64)
    assert x.shape == (12, 1000) and x.min() >= -32768 and x.max() <= 32767
    X[i] = x
    Y[i] = np.asarray(s['label']).astype(np.int64)

g_in = hex16(f'{groot}/encoder/Encoder_Input_X.txt')
g_lg = hex16(f'{groot}/gap_fc/FC_Logits.txt')
assert np.array_equal(X[0].ravel(), g_in), 'record 0 input != Encoder_Input_X golden'
assert np.array_equal(L[0], g_lg), 'record 0 logits != FC_Logits golden'

X.astype('<i2').tofile(f'{out}/inputs_q411.bin')
with open(f'{out}/logits_int.csv', 'w') as f:
    f.write('record,' + ','.join(NAMES) + '\n')
    for i, l in enumerate(L):
        f.write(f'{i},' + ','.join(str(int(v)) for v in l) + '\n')
with open(f'{out}/labels.csv', 'w') as f:
    f.write('record,' + ','.join(NAMES) + '\n')
    for i, y in enumerate(Y):
        f.write(f'{i},' + ','.join(str(int(v)) for v in y) + '\n')

keep = [k for k in range(12) if 0 < Y[:, k].sum() < n]
aucs = {NAMES[k]: roc_auc_score(Y[:, k], L[:, k]) for k in keep}
lines = [f'records {n}',
         f'inputs_q411.bin {os.path.getsize(f"{out}/inputs_q411.bin")} bytes (int16 LE, {n}x12x1000)',
         'record 0 logits ' + ' '.join(str(int(v)) for v in L[0]) + ' (= gap_fc/FC_Logits.txt)',
         'positives ' + ' '.join(f'{NAMES[k]}={int(Y[:, k].sum())}' for k in range(12)),
         'per-label AUC ' + ' '.join(f'{k}={v:.4f}' for k, v in aucs.items()),
         f'macro AUC (integer logits, {len(keep)} labels) {np.mean(list(aucs.values())):.4f}']
open(f'{out}/summary.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
