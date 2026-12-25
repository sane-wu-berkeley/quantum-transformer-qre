"""Evaluate every method and bit layout on captured activations.

Input: npz files written by capture15b.py, one per (model, prompt set, prompt):
K (L, Hkv, W, h), V (L, Hkv, W, p), Q (L, Hkv, G, P, h) at positions n-1 for
each n in `lengths`, and the native score scale.

For length n the state is built from the first n (key, value) pairs of one KV
head and must answer the G query heads that read it, at position n-1. This is
the exact causal attention of the network at that position.

Regimes (scored separately, never pooled):
  native      the network's own q, k, v and score scale (error relative to
              ||O - vbar||, i.e. to the part of the output that differs from
              plain averaging)
  normalized  unit q, k, v, score q.k/n, error relative to ||O||
  amplified   same unit vectors and score, centred target O - vbar, error
              relative to ||O - vbar||. Phase 14's gain-n^2 error equals
              n^2 ||O - vbar|| times this relative error.

Output: one csv.gz per input file, one row per
(model, set, prompt, layer, n, regime, method, config): bits per state, and
sums over that layer's query heads of squared error, squared reference norm,
log relative error, and the count of query heads. No selection happens here:
the config grid is fixed in this file before any data is read.
"""
import argparse, csv, gzip, itertools, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import codecs15b as C

KV_BITS = (2, 3, 4, 8, 16)
M1_BITS = (2, 3, 4, 6, 8, 16)
M2_FULL = [(b1, b2) for b1 in (4, 8, 16) for b2 in (2, 4, 8, 16)]
M2_PCA = [(r, b1, b2) for r in (4, 8, 16, 32) for b1, b2 in ((4, 4), (8, 4), (8, 8), (16, 8))]
TOK_M = (8, 16, 32, 64, 128, 256)
LR_R = (2, 4, 8, 16, 32)
KM_M = (8, 16, 32, 64, 128)
SMALL_B = (4, 8, 16)

def moment_stats(K, V):
    n = K.shape[1]
    kbar, vbar = K.mean(1, keepdims=True), V.mean(1)
    Kc, Vc = K - kbar, V - vbar[:, None]
    st = dict(vbar=vbar, M1=np.swapaxes(Kc, 1, 2) @ Vc / n, Kc=Kc, Vc=Vc)
    F = C.sym_features(Kc)
    st['full'] = (F.mean(1), np.swapaxes(F, 1, 2) @ Vc / n)
    del F
    _, _, Vt = np.linalg.svd(Kc, full_matrices=False)
    st['Vt'] = Vt
    return st

def decode_moments(st, Q, s, order, bm, b1, b2=0, rank=None, b_basis=8):
    """Same estimator as codecs15b.moments, with the moment tensors shared
    across bit layouts. Checked against codecs15b.moments in test15b.py."""
    total = C.COUNT_BITS
    vq, b = C.quantize(st['vbar'], bm); total += b
    M1q, b = C.quantize(st['M1'], b1); total += b
    cen = s * (Q @ M1q)
    den = 1.0
    if order == 2:
        if rank is None:
            Cm, M2 = st['full']
            Qp = Q
        else:
            U = np.swapaxes(st['Vt'][:, :rank], 1, 2)
            Ut, b = C.quantize(np.swapaxes(U, 1, 2), b_basis); total += b
            U = np.swapaxes(Ut, 1, 2)
            key = ('pca', rank, b_basis)
            if key not in st:
                F = C.sym_features(st['Kc'] @ U)
                st[key] = (F.mean(1), np.swapaxes(F, 1, 2) @ st['Vc'] / st['Kc'].shape[1])
            Cm, M2 = st[key]
            Qp = Q @ U
        Cq, b = C.quantize(Cm, b2); total += b
        M2q, b = C.quantize(M2, b2); total += b
        fq = C.sym_features(Qp)
        den = (1.0 + s * s * np.einsum('bgf,bf->bg', fq, Cq))[..., None]
        cen = cen + s * s * (fq @ M2q)
    return vq[:, None] + cen / den, vq, total

def decode_free(st, Q, s, bm, b1, b2, rank=None):
    """Second order with free keys: C (denominator) and the PCA basis come
    from the keys at query time and are not charged; M1, M2 and the mean are."""
    total = C.COUNT_BITS
    vq, b = C.quantize(st['vbar'], bm); total += b
    M1q, b = C.quantize(st['M1'], b1); total += b
    cen = s * (Q @ M1q)
    if rank is None:
        Cm, M2 = st['full']; Qp = Q
    else:
        U = np.swapaxes(st['Vt'][:, :rank], 1, 2)
        key = ('pca_free', rank)
        if key not in st:
            F = C.sym_features(st['Kc'] @ U)
            st[key] = (F.mean(1), np.swapaxes(F, 1, 2) @ st['Vc'] / st['Kc'].shape[1])
        Cm, M2 = st[key]; Qp = Q @ U
    M2q, b = C.quantize(M2, b2); total += b
    fq = C.sym_features(Qp)
    den = (1.0 + s * s * np.einsum('bgf,bf->bg', fq, Cm))[..., None]
    cen = cen + s * s * (fq @ M2q)
    return vq[:, None] + cen / den, vq, total

def kmeans_states(K, V, m, iters=10, seed=0):
    B, n, h = K.shape
    rng = np.random.default_rng(seed)
    Cc = np.stack([K[i, rng.choice(n, m, replace=False)] for i in range(B)])
    eye = np.eye(m)
    for _ in range(iters + 1):
        d = -2 * (K @ np.swapaxes(Cc, 1, 2)) + (Cc * Cc).sum(-1)[:, None]
        A = eye[d.argmin(-1)]
        cnt = A.sum(1)
        newC = np.swapaxes(A, 1, 2) @ K / np.maximum(cnt, 1)[..., None]
        Cc = np.where(cnt[..., None] > 0, newC, Cc)
    Vm = np.swapaxes(A, 1, 2) @ V / np.maximum(cnt, 1)[..., None]
    return Cc, Vm, cnt

def kmeans_decode(Cc, Vm, cnt, Q, s, b, n):
    Cq, b1 = C.quantize(np.swapaxes(Cc, 1, 2), b)
    Vq, b2 = C.quantize(Vm, b)
    Cq = np.swapaxes(Cq, 1, 2)
    logc = np.where(cnt > 0, np.log(np.maximum(cnt, 1)), -np.inf)
    O = C.softmax_out(C.scores(Cq, Q, s) + logc[:, None], Vq)
    # cluster counts: 16 bits each, plus the 32-bit token count
    return O, np.einsum('bm,bmp->bp', cnt, Vq) / n, b1 + b2 + 16 * Cc.shape[1] + C.COUNT_BITS

def evaluate_unit(K, V, Q, s, kinds):
    """All configs for one (layer, n, regime family). Returns
    [(method, config, bits, {kind: (sqerr, ref, logrel, count)})]."""
    n = K.shape[1]
    O, vbar, _ = C.exact(K, V, Q, s)
    rows = []
    def add(method, cfg, res):
        Oh, vh, bits = res
        stats = {}
        for kind in kinds:
            e, r = C.errors(Oh, vh, O, vbar, kind)
            e = np.where(np.isfinite(e), e, np.inf)
            rel = np.sqrt(e / np.maximum(r, 1e-300))
            stats[kind] = (float(e.sum()), float(r.sum()), float(np.log(np.clip(rel, 1e-300, 1e300)).sum()), int(e.size))
        rows.append((method, cfg, int(bits), stats))
    with np.errstate(all='ignore'):
        for b in (8, 16):
            add('mean', f'b{b}', C.mean_only(K, V, Q, s, b))
        for a, b in itertools.product(KV_BITS, KV_BITS):
            add('kv', f'k{a}v{b}', C.direct_kv(K, V, Q, s, a, b))
        st = moment_stats(K, V)
        for m, b in itertools.product((0, 8, 16), M1_BITS):
            add('first', f'm{m}b{b}', decode_moments(st, Q, s, 1, m, b))
        for m in (0, 16):
            for a, b in M2_FULL:
                add('second', f'm{m}b{a}c{b}', decode_moments(st, Q, s, 2, m, a, b))
            for r, a, b in M2_PCA:
                add('second_pca', f'r{r}m{m}b{a}c{b}', decode_moments(st, Q, s, 2, m, a, b, rank=r))
        del st
        for mm in TOK_M:
            if mm >= n: continue
            for b in SMALL_B:
                add('recent', f'n{mm}b{b}', C.recent_tokens(K, V, Q, s, mm, b))
        svd = C.lowrank_svd(K, V)
        for r in LR_R:
            if r >= min(n, K.shape[2]): continue
            for b in SMALL_B:
                add('lowrank', f'r{r}b{b}', C.lowrank_kv(K, V, Q, s, r, b, svd))
        for mm in KM_M:
            if mm > n // 2: continue
            Cc, Vm, cnt = kmeans_states(K, V, mm)
            for b in SMALL_B:
                add('kmeans', f'n{mm}b{b}', kmeans_decode(Cc, Vm, cnt, Q, s, b, n))
    return rows

# Precision extension (added after a first look at Pythia, run as a second
# pass with --extra and appended): fp32 blocks, so that first-order moments
# can buy precision instead of a second moment, and uniform 12-24-bit integer
# grids (fp32 group parameters) for every family. Relative errors below 1e-9
# are recorded as 1e-9 here: the activations are float32, so fp32 layouts can
# be lossless.
def evaluate_extra(K, V, Q, s, kinds):
    n = K.shape[1]
    O, vbar, _ = C.exact(K, V, Q, s)
    rows = []
    def add(method, cfg, res):
        Oh, vh, bits = res
        stats = {}
        for kind in kinds:
            e, r = C.errors(Oh, vh, O, vbar, kind)
            e = np.where(np.isfinite(e), e, np.inf)
            rel = np.sqrt(e / np.maximum(r, 1e-300))
            stats[kind] = (float(e.sum()), float(r.sum()), float(np.log(np.clip(rel, 1e-9, 1e300)).sum()), int(e.size))
        rows.append((method, cfg, int(bits), stats))
    with np.errstate(all='ignore'):
        add('mean', 'b32', C.mean_only(K, V, Q, s, 32))
        add('mean', 'bu16', C.mean_only(K, V, Q, s, 'u16'))
        for a, b in ((16, 32), (32, 16), (32, 32), ('u12', 'u12'), ('u16', 'u16'), ('u24', 'u24'), ('u16', 8), ('u16', 'u12'),
                     ('u20', 'u20'), ('u24', 'u16'), ('u24', 'u12'), ('u20', 'u12'), ('u24', 8)):
            add('kv', f'k{a}v{b}', C.direct_kv(K, V, Q, s, a, b))
        st = moment_stats(K, V)
        for m in (0, 16, 32):
            add('first', f'm{m}b32', decode_moments(st, Q, s, 1, m, 32))
        for m in (0, 'u16'):
            for b in ('u12', 'u16', 'u24'):
                add('first', f'm{m}b{b}', decode_moments(st, Q, s, 1, m, b))
        for m in (0, 32):
            for a, b in ((32, 8), (32, 16), (32, 32)):
                add('second', f'm{m}b{a}c{b}', decode_moments(st, Q, s, 2, m, a, b))
            for r in (4, 8, 16, 32):
                for a, b in ((32, 8), (32, 16)):
                    add('second_pca', f'r{r}m{m}b{a}c{b}', decode_moments(st, Q, s, 2, m, a, b, rank=r))
        for a, b in (('u16', 8), ('u16', 'u12'), ('u16', 'u16'), ('u24', 'u12'), ('u24', 'u16'), ('u24', 'u24')):
            add('second', f'm0b{a}c{b}', decode_moments(st, Q, s, 2, 0, a, b))
        for r in (4, 8, 16, 32):
            for a, b in (('u16', 8), ('u16', 'u12'), ('u24', 'u16')):
                add('second_pca', f'r{r}m0b{a}c{b}', decode_moments(st, Q, s, 2, 0, a, b, rank=r))
        # Free-key access (the setting of Theorems 1-2): the decoder reads the
        # exact keys, so keys, the key covariance C and the PCA basis cost
        # nothing; only value information is charged.
        for bv in (2, 3, 4, 8, 16, 'u12', 'u16', 'u24'):
            Vq, bits = C.quantize(V, bv)
            add('kv_freekey', f'v{bv}', (C.softmax_out(C.scores(K, Q, s), Vq), Vq.mean(1), bits + C.COUNT_BITS))
        for a, b in ((8, 4), (16, 8), ('u24', 'u16'), (32, 16)):
            add('second_freekey', f'm0b{a}c{b}', decode_free(st, Q, s, 0, a, b))
            for r in (4, 8, 16, 32):
                add('second_pca_freekey', f'r{r}m0b{a}c{b}', decode_free(st, Q, s, 0, a, b, rank=r))
    return rows

FAMILIES = {'native': [('native', 'raw')], 'unit': [('normalized', 'plain'), ('amplified', 'cent')]}
HEADER = ['model', 'set', 'prompt', 'layer', 'n', 'regime', 'method', 'config', 'bits', 'sqerr', 'ref', 'logrel', 'count']

def run_file(args):
    path, outdir, layers, extra = args
    path = Path(path)
    out = Path(outdir) / f"{path.parent.name}_{path.stem}{'_extra' if extra else ''}.csv.gz"
    if out.exists():
        return str(out), 0.0
    t = time.time()
    z = np.load(path, allow_pickle=False)
    model, pset, k = str(z['model']), str(z['set']), int(z['k'])
    Kall = z['K'].astype(np.float64); Vall = z['V'].astype(np.float64); Qall = z['Q'].astype(np.float64)
    s_nat = float(z['scale']); lengths = [int(x) for x in z['lengths']]
    tmp = out.with_name(out.name + '.tmp')
    with gzip.open(tmp, 'wt', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(HEADER)
        for layer in (layers if layers is not None else range(Kall.shape[0])):
            for li, n in enumerate(lengths):
                K = Kall[layer, :, :n]; V = Vall[layer, :, :n]; Q = Qall[layer, :, :, li]
                for fam, regs in FAMILIES.items():
                    if fam == 'native':
                        Kx, Vx, Qx, s = K, V, Q, s_nat
                    else:
                        Kx, Vx, Qx, s, _ = C.prepare(K, V, Q, s_nat, 'normalized')
                    for method, cfg, bits, stats in (evaluate_extra if extra else evaluate_unit)(Kx, Vx, Qx, s, [kd for _, kd in regs]):
                        for reg, kind in regs:
                            e, r, lr, c = stats[kind]
                            w.writerow([model, pset, k, layer, n, reg, method, cfg, bits, f'{e:.6e}', f'{r:.6e}', f'{lr:.6f}', c])
    os.replace(tmp, out)
    return str(out), time.time() - t

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+')
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--layers', default=None, help='comma list (timing tests only)')
    ap.add_argument('--extra', action='store_true', help='fp32 precision extension only')
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(',')] if a.layers else None
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    with Pool(a.procs) as pool:
        for out, dt in pool.imap_unordered(run_file, [(p, a.outdir, layers, a.extra) for p in a.inputs]):
            print(out, f'{dt:.0f}s', flush=True)
