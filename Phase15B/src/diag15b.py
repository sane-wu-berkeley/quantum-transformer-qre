"""Size of the Taylor variable x = s q.(k - kbar) in each regime.

The first/second-order estimators expand exp(x) around 0. They can only work
where |x| is small for the keys that carry the attention weight. This writes
one row per (model, set, prompt, layer, query head, n) with the native
max |x|, the normalized max |x| (<= 2/n by construction), the native maximum
attention weight and the native attention entropy relative to log n.
"""
import argparse, glob
from pathlib import Path
import numpy as np
import pandas as pd

def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-30)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--acts', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(str(Path(a.acts) / '*' / '*.npz'))):
        z = np.load(f)
        K, Q, s = z['K'].astype(np.float64), z['Q'].astype(np.float64), float(z['scale'])
        L, Hkv, G = Q.shape[:3]
        for li, n in enumerate(z['lengths']):
            Kn = K[:, :, :n]; q = Q[:, :, :, li]                          # (L,Hkv,n,h), (L,Hkv,G,h)
            x = s * np.einsum('lkgh,lknh->lkgn', q, Kn - Kn.mean(2, keepdims=True))
            w = np.exp(x - x.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
            ent = -(w * np.log(np.maximum(w, 1e-300))).sum(-1) / np.log(n)
            xu = np.einsum('lkgh,lknh->lkgn', unit(q), unit(Kn) - unit(Kn).mean(2, keepdims=True)) / n
            for l in range(L):
                for k in range(Hkv):
                    for g in range(G):
                        rows.append((str(z['model']), str(z['set']), int(z['k']), l, k * G + g, int(n),
                                     np.abs(x[l, k, g]).max(), x[l, k, g].std(), w[l, k, g].max(), ent[l, k, g],
                                     np.abs(xu[l, k, g]).max()))
    pd.DataFrame(rows, columns=['model', 'set', 'prompt', 'layer', 'head', 'n', 'native_max_abs_x', 'native_std_x',
                                'native_max_weight', 'native_entropy_rel', 'unit_max_abs_x']).to_csv(a.out, index=False)
