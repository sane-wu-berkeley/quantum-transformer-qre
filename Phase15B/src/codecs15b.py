"""Phase 15B: attention approximations under fully charged memory budgets.

A state is built from one KV head's n (key, value) pairs and must answer the
final queries of every query head that reads that KV head (1 for Pythia/OPT,
3 for SmolLM2's grouped-query attention). Everything the decoder reads is
charged in bits: keys, values, moments, means, quantization scales and zero
points, projection bases, cluster counts and the token count. Computation and
scratch space are free. Setting: one cut after the final token (H = 0 in the
Phase 14 notation), final length known.

All functions are batched: K (B,n,h), V (B,n,p), Q (B,G,h), s scalar.
Each method returns (O, vbar_hat, bits): O (B,G,p) estimates the softmax
output, vbar_hat (B,p) is the method's own estimate of the value mean (used
for centred, amplified targets), bits is an int charged per state.
"""
import numpy as np

GROUP = 64          # scalars sharing one fp16 scale and one fp16 zero point
PARAM_BITS = 16
COUNT_BITS = 32
F16_MAX = 65504.0

def to_bf16(x):
    """Round float64 -> bfloat16 (round to nearest even) -> float64."""
    f = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    f = ((f + 0x7FFF + ((f >> 16) & 1)) >> 16) << 16
    return f.astype(np.uint32).view(np.float32).astype(np.float64)

def quantize(x, bits, group=GROUP):
    """Asymmetric uniform quantization in contiguous groups along the last axis.
    Returns (dequantized, bits charged per leading item). bits>=16: fp16, no
    parameters. bits==0: block dropped. The first axis is the batch."""
    x = np.asarray(x, dtype=np.float64)
    per = x[0].size
    if isinstance(bits, str):            # 'u16': uniform integer grid at any width
        bits = int(bits[1:])
        return _uniform(x, bits, group, per)
    if bits == 0:
        return np.zeros_like(x), 0
    if bits >= 64:                       # test-only: exact float64
        return x.copy(), 64 * per
    if bits == 32:                       # fp32
        return x.astype(np.float32).astype(np.float64), 32 * per + 1
    if bits >= 16:
        # fp16, or bfloat16 when a value would overflow fp16 (Pythia's native
        # second moments do); both are 16 bits, the format flag is charged.
        if np.abs(x).max(initial=0.0) <= F16_MAX:
            return x.astype(np.float16).astype(np.float64), 16 * per + 1
        return to_bf16(x), 16 * per + 1
    return _uniform(x, bits, group, per)

def _uniform(x, bits, group, per):
    m = x.shape[-1]
    flat = x.reshape(-1, m)
    pad = (-m) % group
    if pad:
        flat = np.concatenate([flat, np.repeat(flat[:, -1:], pad, axis=1)], axis=1)
    g = flat.reshape(flat.shape[0], -1, group)
    hi = g.max(-1, keepdims=True)
    levels = (1 << bits) - 1
    # group parameters in fp16, or fp32 (charged 32 bits each) for a tensor
    # whose range does not fit fp16
    wide = max(np.abs(g).max(initial=0.0), ((hi - g.min(-1, keepdims=True)) / levels).max(initial=0.0)) > F16_MAX / 2
    # an 11-bit fp16 scale cannot address more than ~2^10 levels without
    # distorting the grid, so wide grids (bits > 10) also get fp32 parameters
    pdt, pbits = (np.float32, 32) if (wide or bits > 10) else (np.float16, PARAM_BITS)
    lo = g.min(-1, keepdims=True).astype(pdt).astype(np.float64)
    scale = ((hi - lo) / levels).astype(pdt).astype(np.float64)
    scale = np.where(lo + scale * levels < hi - 1e-12 * np.abs(hi), np.nextafter(scale.astype(pdt), np.inf, dtype=pdt).astype(np.float64), scale)
    safe = np.where(scale > 0, scale, 1.0)
    idx = np.clip(np.rint((g - lo) / safe), 0, levels)
    deq = np.where(scale > 0, lo + idx * scale, lo)
    deq = deq.reshape(flat.shape[0], -1)[:, :m].reshape(x.shape)
    groups_per_item = (flat.shape[0] // x.shape[0]) * g.shape[1]
    return deq, bits * per + 2 * pbits * groups_per_item + 1

def softmax_out(Z, V):
    """Z (B,G,n) scores, V (B,n,p) -> (B,G,p)."""
    Z = Z - Z.max(-1, keepdims=True)
    W = np.exp(Z)
    return W @ V / W.sum(-1)[..., None]

def scores(K, Q, s):
    return s * (Q @ np.swapaxes(K, 1, 2))

def sym_features(X):
    """phi2 with phi2(a).phi2(b) = (a.b)^2 / 2."""
    h = X.shape[-1]
    i, j = np.triu_indices(h)
    w = np.where(i == j, np.sqrt(0.5), 1.0)
    return X[..., i] * X[..., j] * w

# ------------------------------------------------------------------ methods
def exact(K, V, Q, s):
    return softmax_out(scores(K, Q, s), V), V.mean(1), 0

def mean_only(K, V, Q, s, b=16):
    vq, bits = quantize(V.mean(1), b)
    return np.repeat(vq[:, None], Q.shape[1], 1), vq, bits + COUNT_BITS

def direct_kv(K, V, Q, s, bk, bv):
    """Quantized KV cache. Keys grouped per channel along tokens (KIVI), values
    grouped per token along channels. Exact softmax on the dequantized cache."""
    Kq, b1 = quantize(np.swapaxes(K, 1, 2), bk)
    Vq, b2 = quantize(V, bv)
    Kq = np.swapaxes(Kq, 1, 2)
    return softmax_out(scores(Kq, Q, s), Vq), Vq.mean(1), b1 + b2 + COUNT_BITS

def moments(K, V, Q, s, order, b_mean, b1, b2=0, rank=None, b_basis=8):
    """Truncated Taylor kernel of exp(s q.(k - kbar)) through `order`.

    Weights 1 + x + x^2/2 (order 2) or 1 + x (order 1), x = s q.(k - kbar).
    Order 1 needs vbar (p) and M1 = mean (k-kbar)(v-vbar)^T (h x p); its
    denominator is exactly n. Order 2 adds C = mean phi2(k-kbar) (for the
    denominator) and M2 = mean phi2(k-kbar)(v-vbar)^T. With rank r the second
    order is computed in the top-r PCA subspace of the centred keys and the
    basis U (h x r) is stored too. kbar itself is never read by the decoder in
    this one-cut setting (a streaming update would add h scalars)."""
    n = K.shape[1]
    kbar, vbar = K.mean(1, keepdims=True), V.mean(1)
    Kc, Vc = K - kbar, V - vbar[:, None]
    total = COUNT_BITS
    vq, b = quantize(vbar, b_mean); total += b
    M1 = np.einsum('bnh,bnp->bhp', Kc, Vc) / n
    M1q, b = quantize(M1, b1); total += b
    cen = s * np.einsum('bgh,bhp->bgp', Q, M1q)          # centred numerator
    den = 1.0
    if order >= 2:
        if rank is not None and rank < K.shape[2]:
            _, _, Vt = np.linalg.svd(Kc, full_matrices=False)
            U = np.swapaxes(Vt[:, :rank], 1, 2)                # (B,h,r)
            Ut, b = quantize(np.swapaxes(U, 1, 2), b_basis); total += b
            U = np.swapaxes(Ut, 1, 2)
            P = np.einsum('bnh,bhr->bnr', Kc, U)
            Qp = np.einsum('bgh,bhr->bgr', Q, U)
        else:
            P, Qp = Kc, Q
        F = sym_features(P)
        C = F.mean(1)
        M2 = np.einsum('bnf,bnp->bfp', F, Vc) / n
        Cq, b = quantize(C, b2); total += b
        M2q, b = quantize(M2, b2); total += b
        fq = sym_features(Qp)
        den = (1.0 + s * s * np.einsum('bgf,bf->bg', fq, Cq))[..., None]
        cen = cen + s * s * np.einsum('bgf,bfp->bgp', fq, M2q)
    cen = cen / den
    return vq[:, None] + cen, vq, total

def recent_tokens(K, V, Q, s, m, b, sinks=4, b_mean=16):
    """StreamingLLM-style window: first `sinks` tokens plus the last m - sinks.
    The full value mean is stored separately (b_mean bits) so the centred
    (amplified) target is well defined; set b_mean=0 to omit it."""
    n = K.shape[1]
    if m >= n:
        return direct_kv(K, V, Q, s, b, b)
    k0 = min(sinks, m)
    idx = np.r_[np.arange(k0), np.arange(n - (m - k0), n)]
    O, vsub, bits = direct_kv(K[:, idx], V[:, idx], Q, s, b, b)
    if b_mean:
        vq, bb = quantize(V.mean(1), b_mean)
        return O, vq, bits + bb
    return O, vsub, bits

def lowrank_svd(K, V):
    out = []
    for X in (K, V):
        mu = X.mean(1, keepdims=True)
        out.append((mu,) + tuple(np.linalg.svd(X - mu, full_matrices=False)))
    return out

def lowrank_kv(K, V, Q, s, r, b, svd=None):
    """Truncated SVD of the centred keys and of the centred values (rank r
    each); factors and means quantized at b bits. `svd` caches lowrank_svd."""
    total = COUNT_BITS
    rec = []
    for mu, Uu, S, Vt in (svd if svd is not None else lowrank_svd(K, V)):
        A = Uu[:, :, :r] * S[:, None, :r]                   # (B,n,r)
        Bm = Vt[:, :r]                                      # (B,r,d)
        Aq, b1 = quantize(np.swapaxes(A, 1, 2), b)
        Bq, b2 = quantize(Bm, b)
        muq, b3 = quantize(mu[:, 0], b)
        rec.append(np.swapaxes(Aq, 1, 2) @ Bq + muq[:, None])
        total += b1 + b2 + b3
    Kr, Vr = rec
    return softmax_out(scores(Kr, Q, s), Vr), Vr.mean(1), total

def kmeans_merge(K, V, Q, s, m, b, iters=10, seed=0):
    """Token merging: k-means on keys into m clusters; store centroid keys, the
    mean value of each cluster and a 16-bit count. Attention over centroids
    with log-count weights. Exactly reproduces the value mean when unquantized."""
    B, n, h = K.shape
    if m >= n:
        return direct_kv(K, V, Q, s, b, b)
    rng = np.random.default_rng(seed)
    C = np.stack([K[i, rng.choice(n, m, replace=False)] for i in range(B)])
    eye = np.eye(m)
    for _ in range(iters + 1):
        d = (K * K).sum(-1)[..., None] - 2 * np.einsum('bnh,bmh->bnm', K, C) + (C * C).sum(-1)[:, None]
        A = eye[d.argmin(-1)]                               # (B,n,m) one-hot
        cnt = A.sum(1)                                      # (B,m)
        newC = np.einsum('bnm,bnh->bmh', A, K) / np.maximum(cnt, 1)[..., None]
        C = np.where(cnt[..., None] > 0, newC, C)
    Vm = np.einsum('bnm,bnp->bmp', A, V) / np.maximum(cnt, 1)[..., None]
    Cq, b1 = quantize(np.swapaxes(C, 1, 2), b)
    Vq, b2 = quantize(Vm, b)
    Cq = np.swapaxes(Cq, 1, 2)
    logc = np.where(cnt > 0, np.log(np.maximum(cnt, 1)), -np.inf)
    Z = scores(Cq, Q, s) + logc[:, None]
    O = softmax_out(Z, Vq)
    vbar = np.einsum('bm,bmp->bp', cnt, Vq) / n
    return O, vbar, b1 + b2 + 16 * m + COUNT_BITS

# ------------------------------------------------------------------ regimes
def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-30)

REGIMES = ('native', 'normalized', 'amplified', 'cosine')

def prepare(K, V, Q, s_native, reg):
    """Returns (K, V, Q, s, kind). kind says which error to report:
    'raw'   ||O_hat - O|| relative to ||O - vbar||  (native, cosine)
    'plain' ||O_hat - O|| relative to ||O||          (normalized, gain 1)
    'cent'  ||(O_hat - vbar_hat) - (O - vbar)|| relative to ||O - vbar||
            (amplified; absolute error is n^2 times the unrelativized value)"""
    n = K.shape[1]
    if reg == 'native':
        return K, V, Q, s_native, 'raw'
    Kn, Vn, Qn = unit(K), unit(V), unit(Q)
    if reg == 'normalized':
        return Kn, Vn, Qn, 1.0 / n, 'plain'
    if reg == 'amplified':
        return Kn, Vn, Qn, 1.0 / n, 'cent'
    if reg == 'cosine':
        return Kn, Vn, Qn, 1.0, 'raw'
    raise ValueError(reg)

def errors(O_hat, vbar_hat, O, vbar, kind):
    """Squared error and squared reference norm per (state, query)."""
    if kind == 'cent':
        e = (O_hat - vbar_hat[:, None]) - (O - vbar[:, None])
        ref = O - vbar[:, None]
    elif kind == 'plain':
        e, ref = O_hat - O, O
    else:
        e, ref = O_hat - O, O - vbar[:, None]
    return (e * e).sum(-1), (ref * ref).sum(-1)

def scalar_counts(n, h, p, r=None):
    """Stored scalars before group parameters (one-cut setting)."""
    t = lambda d: d * (d + 1) // 2
    out = dict(kv=n * (h + p), first=p + h * p, second=p + h * p + t(h) + t(h) * p)
    if r:
        out['second_pca'] = out['first'] + h * r + t(r) + t(r) * p
    return out
