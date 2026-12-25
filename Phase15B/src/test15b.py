"""Checks of the estimators and the bit accounting (run before run15b)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import codecs15b as C
import run15b as R

rng = np.random.default_rng(1515)
B, n, h, p, G = 3, 50, 8, 6, 2
K = rng.normal(size=(B, n, h)); V = rng.normal(size=(B, n, p)); Q = rng.normal(size=(B, G, h)); s = 0.3

# 1. explicit truncated-Taylor estimator, written out token by token
def explicit(order):
    out = np.zeros((B, G, p))
    for b in range(B):
        kc = K[b] - K[b].mean(0)
        for g in range(G):
            x = s * kc @ Q[b, g]
            w = 1 + x + (x * x / 2 if order == 2 else 0)
            out[b, g] = w @ V[b] / w.sum()
    return out
for order in (1, 2):
    O1, _, _ = C.moments(K, V, Q, s, order, 64, 64, 64)
    st = R.moment_stats(K, V)
    O2, _, _ = R.decode_moments(st, Q, s, order, 64, 64, 64)
    assert np.allclose(O1, explicit(order), atol=1e-12), order
    assert np.allclose(O2, explicit(order), atol=1e-12), order
# PCA at full rank reproduces the full second order
st = R.moment_stats(K, V)
O3, _, _ = R.decode_moments(st, Q, s, 2, 64, 64, 64, rank=h, b_basis=64)
assert np.allclose(O3, explicit(2), atol=1e-10)
# shared-statistics decoder equals the reference codec at real bit widths
for args in [(1, 8, 4), (2, 16, 8, 4), (2, 0, 4, 2)]:
    a = C.moments(K, V, Q, s, args[0], *args[1:])
    b = R.decode_moments(R.moment_stats(K, V), Q, s, *args)
    assert np.allclose(a[0], b[0]) and a[2] == b[2], args
a = C.moments(K, V, Q, s, 2, 16, 8, 4, rank=4); b = R.decode_moments(R.moment_stats(K, V), Q, s, 2, 16, 8, 4, rank=4)
assert np.allclose(a[0], b[0], atol=1e-6) and a[2] == b[2]

# 2. bit accounting, by hand
def qbits(shape_per_item, bits, group=64):
    rows, m = (1, shape_per_item) if np.isscalar(shape_per_item) else shape_per_item
    if bits >= 16:
        return 16 * rows * m + 1
    return bits * rows * m + 2 * 16 * rows * -(-m // group) + 1
assert C.direct_kv(K, V, Q, s, 4, 4)[2] == qbits((h, n), 4) + qbits((n, p), 4) + 32
assert C.moments(K, V, Q, s, 1, 16, 8)[2] == 32 + qbits(p, 16) + qbits((h, p), 8)
t = h * (h + 1) // 2
assert C.moments(K, V, Q, s, 2, 16, 8, 4)[2] == 32 + qbits(p, 16) + qbits((h, p), 8) + qbits(t, 4) + qbits((t, p), 4)
assert C.moments(K, V, Q, s, 2, 0, 8, 4)[2] == 32 + qbits((h, p), 8) + qbits(t, 4) + qbits((t, p), 4)

# 3. the k-means merge is exact on the value mean when unquantized
Cc, Vm, cnt = R.kmeans_states(K, V, 7)
_, vb, _ = R.kmeans_decode(Cc, Vm, cnt, Q, s, 64, n)
assert np.allclose(vb, V.mean(1))

# 4. analytic scalar counts at h = p = 64 (p + h p + h(h+1)/2 + p h(h+1)/2)
c = C.scalar_counts(1088, 64, 64, r=8)
assert c['second'] == 64 + 64 * 64 + 2080 + 2080 * 64 == 139360
assert c['second'] > C.scalar_counts(1088, 64, 64)['kv'] and c['second'] < C.scalar_counts(1089, 64, 64)['kv']
assert c['second_pca'] == 4160 + 64 * 8 + 36 + 36 * 64
print('all checks passed')
