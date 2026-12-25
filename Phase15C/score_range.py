"""Phase 15C: how much room do real heads leave for a query speedup?

Proposition 2 of manuscript v3 (Appendix C) gives worst-case query
complexities Theta(M) classical and Theta(sqrt M) quantum for a weighted sum
over scores in a public interval of width R, with M = min(N, e^R). This reads
the Phase 15B activations (32 long CNN/DailyMail articles, three models) and
reports, per head, the realized score range at native scale and under the
global normalization (unit q, k; score q.k/n), and the implied M.

The realized range is a lower bound on the public interval an algorithm must
assume, so M here is optimistic for the quantum side.
Usage: python score_range.py <acts dir> <out csv>
"""
import glob, sys
from pathlib import Path
import numpy as np
import pandas as pd

def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-30)

rows = []
for f in sorted(glob.glob(str(Path(sys.argv[1]) / '*' / 'long_*.npz'))):
    z = np.load(f)
    K, Q, s = z['K'].astype(np.float64), z['Q'].astype(np.float64), float(z['scale'])
    L, Hkv, G = Q.shape[:3]
    for li, n in enumerate(z['lengths']):
        Kn, q = K[:, :, :n], Q[:, :, :, li]
        zn = s * np.einsum('lkgh,lknh->lkgn', q, Kn)
        zu = np.einsum('lkgh,lknh->lkgn', unit(q), unit(Kn)) / n
        Rn = zn.max(-1) - zn.min(-1); Ru = zu.max(-1) - zu.min(-1)
        for l in range(L):
            for k in range(Hkv):
                for g in range(G):
                    rows.append((str(z['model']), int(z['k']), l, k * G + g, int(n), Rn[l, k, g], Ru[l, k, g]))
d = pd.DataFrame(rows, columns=['model', 'prompt', 'layer', 'head', 'n', 'R_native', 'R_normalized'])
for reg in ('native', 'normalized'):
    d[f'M_{reg}'] = np.minimum(d['n'], np.exp(np.minimum(d[f'R_{reg}'], 700)))
    d[f'sqrtM_{reg}'] = np.sqrt(d[f'M_{reg}'])
d.to_csv(sys.argv[2], index=False)
s = d.groupby(['model', 'n']).agg(R_native_median=('R_native', 'median'), M_native_median=('M_native', 'median'),
                                  frac_M_eq_n=('M_native', lambda x: float((x >= d.loc[x.index, 'n']).mean())),
                                  R_normalized_max=('R_normalized', 'max'), M_normalized_max=('M_normalized', 'max'))
print(s.round(4).to_string())
s.to_csv(Path(sys.argv[2]).with_name('score_range_summary.csv'))
