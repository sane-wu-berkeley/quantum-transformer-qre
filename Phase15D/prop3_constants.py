"""Explicit constants for Proposition 3 (Phase 14's Theorem 14.1) at real widths.

W(R) = p sum_j a_j l(R/n^j) + p l(RH/n^2), l(x) = log2 max(1, x), a_j = C(h+j-1, j).
Upper-bound code (Phase 14, codec.py scheme): each coordinate of weight w gets
t = max(0, ceil(log2(64 M sqrt(p) R w))) bits; C2 = p(M+1)(log2(64 M sqrt p) + 1).
Lower-bound threshold: the prefix must hold N >= 2(M+1) tokens, so with
H <= n/2 the proof needs n >= n0 = max(6, 4(M+1)).
"""
import math
from math import comb
def l(x): return math.log2(max(1.0, x))
def run(h, p, L, n, H, g_exp=2, delta=0.05):
    a = [comb(h + j - 1, j) for j in range(1, L + 1)]; M = sum(a)
    R = n ** g_exp / delta
    assert R <= n ** L, 'R must not exceed n^L'
    W = p * sum(aj * l(R / n ** (j + 1)) for j, aj in enumerate(a)) + p * l(R * H / n ** 2)
    lead = p * a[0] * l(R / n) + p * l(R * H / n ** 2)
    t = lambda w: max(0, math.ceil(math.log2(64 * M * math.sqrt(p) * R * w))) if w > 0 else 0
    code = p * sum(aj * t(n ** -(j + 1)) for j, aj in enumerate(a)) + p * t(H / n ** 2)
    C2 = p * (M + 1) * (math.log2(64 * M * math.sqrt(p)) + 1)
    return dict(h=h, p=p, L=L, n=n, H=H, M=M, n0=max(6, 4 * (M + 1)), W=round(W), degree1_and_mean=round(lead), code_bits=code, C2=round(C2))
rows = [run(1, 1, 3, 1024, 512), run(1, 1, 3, 2 ** 20, 2 ** 19), run(64, 64, 3, 1024, 512), run(64, 64, 3, 4096, 2048), run(64, 64, 3, 2 ** 20, 2 ** 19), run(64, 64, 3, 1024, 0)]
for r in rows: print(r)
