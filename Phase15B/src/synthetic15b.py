"""Synthetic stand-in activations, ONLY to test the pipeline end to end.

These are not model activations. They mimic a few known qualitative features
of trained heads (a shared key offset, a decaying key spectrum, partly aligned
queries, temporal correlation along the sequence, an occasional sink token)
with parameters drawn per head. No conclusion about Pythia, OPT or SmolLM2
may be drawn from them.
"""
import argparse
from pathlib import Path
import numpy as np

def head(rng, N, h, p):
    decay = rng.uniform(0.3, 1.2)
    spec = np.arange(1, h + 1) ** (-decay)
    R = np.linalg.qr(rng.normal(size=(h, h)))[0]
    A = R * np.sqrt(spec) * rng.uniform(2, 6)
    rho = rng.uniform(0, 0.95)
    E = rng.normal(size=(N, h))
    for t in range(1, N):
        E[t] = rho * E[t - 1] + np.sqrt(1 - rho ** 2) * E[t]
    offset = rng.normal(size=h); offset *= rng.uniform(0, 8) / np.linalg.norm(offset)
    K = E @ A.T + offset
    if rng.random() < 0.4:                      # sink token
        K[0] += rng.normal(size=h) * rng.uniform(2, 5)
    Wv = rng.normal(size=(h, p)) * rng.uniform(0.0, 0.3)
    V = E @ Wv + rng.normal(size=(N, p)) * rng.uniform(0.3, 1.0) + rng.normal(size=p) * rng.uniform(0, 1)
    qdir = rng.normal(size=h) + rng.uniform(0, 1) * K[-8:].mean(0) / max(np.linalg.norm(K[-8:].mean(0)), 1e-9) * 4
    Qrow = np.tile(qdir, (N, 1)) * rng.uniform(0.5, 2.5)
    return K, V, Qrow

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--docs', type=int, default=4)
    ap.add_argument('--layers', type=int, default=4); ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--N', type=int, default=1024); ap.add_argument('--seed', type=int, default=1515)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    h = p = 64
    for d in range(a.docs):
        rng = np.random.default_rng([a.seed, d])
        K = np.zeros((a.layers, a.heads, a.N, h), np.float32); V = np.zeros_like(K)
        Q = np.zeros((a.layers, a.heads, 1, a.N, h), np.float32)
        for l in range(a.layers):
            for j in range(a.heads):
                k, v, q = head(rng, a.N, h, p)
                K[l, j], V[l, j], Q[l, j, 0] = k, v, q
        np.savez_compressed(out / f'synthetic_{d:03d}.npz', model='synthetic', doc=d, K=K, V=V, Q=Q, scale=1 / np.sqrt(h))
