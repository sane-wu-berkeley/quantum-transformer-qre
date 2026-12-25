"""Phase 15B activation capture (CPU, float32, causal, unmodified networks).

Two prompt sets, both from CNN/DailyMail 3.0.0 test articles
(parquet sha256 04e322d2...ffe4e):

  A  'anchor'  the 32 Phase 11/14 news anchors. Each model's 256-token window
               is rebuilt from anchors.json (doc index, character offset) and
               checked against the stored article sha256 and prefix sha256.
               Lengths 64, 128, 256 read the first n tokens of that window,
               exactly as Phase 14 did.
  B  'long'    32 further articles, disjoint from A, drawn with seed 15150 from
               articles with at least 1,024 tokens under all three tokenizers.
               Window = the article's first 1,024 tokens. Lengths 64 ... 1024
               read the first n tokens.

Because the models are causal, the activations of the first n positions of a
window equal those of a fresh run on those n tokens alone, so every length is
a genuine 'model has seen exactly n tokens' state with the query at n-1.

The attention call of every layer is intercepted through the transformers
AttentionInterface. We record the query, key and value tensors exactly as the
attention kernel receives them (after RoPE for SmolLM2 and Pythia, OPT's
query already multiplied by its scale) plus the scale the kernel applies, and
we check that softmax(scale q k^T, causal) v reproduces the kernel's output.

Output: <out>/<model>/<set>_<k>.npz with
  K (L, Hkv, W, h) float32, V (L, Hkv, W, p) float32,
  Q (L, Hkv, G, P, h) float32 at query positions `qpos` (n-1 for each n),
  scale (float), qpos, lengths, article index, set, model.
"""
import argparse, hashlib, json, random, sys
from pathlib import Path
import numpy as np
import torch
import pyarrow.parquet as pq
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

torch.set_num_threads(4)
MODELS = ('pythia', 'opt', 'smol')
WEIGHT_SHA = {'pythia': '29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270',
              'smol': '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1',
              'opt': '2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9'}
NEWS_SHA = '04e322d2634a96dba76bf9a6294fbbe48e0b36abeae43f13d86ba2c3bebffe4e'
SHORT = (64, 128, 256)
LONG = (64, 128, 256, 512, 1024)
SEED_B = 15150

def sha_file(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def input_hash(ids):
    return hashlib.sha256(','.join(map(str, ids)).encode()).hexdigest()

REC = []
def capture_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    out, w = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    REC.append((query.detach().clone(), key.detach().clone(), value.detach().clone(),
                float(scaling if scaling is not None else query.shape[-1] ** -0.5), out.detach().clone()))
    return out, w
AttentionInterface.register('capture15b', capture_attention)

def load(assets, m):
    w = assets / m / ('pytorch_model.bin' if m == 'opt' else 'model.safetensors')
    assert sha_file(w) == WEIGHT_SHA[m], w
    model = AutoModelForCausalLM.from_pretrained(assets / m, attn_implementation='capture15b', dtype=torch.float32,
                                                 use_safetensors=m != 'opt', local_files_only=True)
    return model.eval(), AutoTokenizer.from_pretrained(assets / m, local_files_only=True)

def anchor_windows(arts, anchors, toks):
    news = [a for a in anchors if a['corpus'] == 'news']
    assert len(news) == 32
    out = []
    for k, a in enumerate(news):
        text = arts[a['doc']]
        assert hashlib.sha256(text.encode()).hexdigest() == a['article_sha256']
        by = {}
        for m, t in toks.items():
            ids = t(text, add_special_tokens=False)['input_ids']
            j = a['models'][m]['position']
            pre = ids[j - 256:j]
            assert input_hash(pre) == a['models'][m]['prefix_sha256'], (m, k)
            by[m] = pre
        out.append(dict(set='anchor', k=k, article=a['doc'], ids=by, lengths=SHORT))
    return out

def long_windows(arts, anchors, toks):
    used = {a['doc'] for a in anchors if a['corpus'] == 'news'}
    order = list(range(len(arts)))
    random.Random(SEED_B).shuffle(order)
    out = []
    for doc in order:
        if doc in used:
            continue
        enc = {m: t(arts[doc], add_special_tokens=False)['input_ids'] for m, t in toks.items()}
        if min(len(v) for v in enc.values()) < 1024:
            continue
        out.append(dict(set='long', k=len(out), article=doc, ids={m: v[:1024] for m, v in enc.items()}, lengths=LONG))
        if len(out) == 32:
            break
    return out

@torch.inference_mode()
def capture(model, ids, lengths):
    REC.clear()
    x = torch.tensor([ids])
    model(x, use_cache=False)
    L = len(REC)
    assert L == model.config.num_hidden_layers
    qpos = [n - 1 for n in lengths]
    Ks, Vs, Qs = [], [], []
    maxdev = 0.0
    for q, k, v, s, o in REC:
        H, Hkv = q.shape[1], k.shape[1]
        G = H // Hkv
        # independent check of the recorded tensors against the kernel output
        # (float32, like the kernel: Pythia's deep-layer logits reach ~1e5, where
        # float32 and float64 softmax legitimately differ by ~1e-2)
        kk, vv = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)
        z = s * q @ kk.transpose(-1, -2)
        n = z.shape[-1]
        z = z.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), float('-inf'))
        ref = (z.softmax(-1) @ vv).transpose(1, 2)            # kernel returns (B, n, H, d)
        maxdev = max(maxdev, ((ref - o).abs().max() / o.abs().max().clamp_min(1e-12)).item())
        Ks.append(k[0].numpy()); Vs.append(v[0].numpy())
        Qs.append(q[0, :, qpos].reshape(Hkv, G, len(qpos), -1).numpy())
    scales = {r[3] for r in REC}
    assert len(scales) == 1
    return np.stack(Ks), np.stack(Vs), np.stack(Qs), scales.pop(), qpos, maxdev

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True, type=Path)
    ap.add_argument('--anchors', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--models', default=','.join(MODELS))
    a = ap.parse_args()
    assert sha_file(a.assets / 'news.parquet') == NEWS_SHA
    arts = pq.read_table(a.assets / 'news.parquet', columns=['article'])['article'].to_pylist()
    anchors = json.loads(a.anchors.read_text())
    toks = {m: AutoTokenizer.from_pretrained(a.assets / m, local_files_only=True) for m in MODELS}
    windows = anchor_windows(arts, anchors, toks) + long_windows(arts, anchors, toks)
    manifest = []
    for m in a.models.split(','):
        model, _ = load(a.assets, m)
        (a.out / m).mkdir(parents=True, exist_ok=True)
        for w in windows:
            K, V, Q, s, qpos, dev = capture(model, w['ids'][m], w['lengths'])
            assert dev < 1e-4, (m, w['set'], w['k'], dev)
            f = a.out / m / f"{w['set']}_{w['k']:02d}.npz"
            np.savez(f, K=K, V=V, Q=Q, scale=s, qpos=np.array(qpos), lengths=np.array(w['lengths']),
                     article=w['article'], set=w['set'], k=w['k'], model=m)
            manifest.append(dict(model=m, set=w['set'], k=w['k'], article=w['article'], input_sha256=input_hash(w['ids'][m]),
                                 tokens=len(w['ids'][m]), scale=s, kernel_maxdev=dev, file_sha256=sha_file(f)))
            print(m, w['set'], w['k'], K.shape, Q.shape, f'scale={s:.4f}', f'dev={dev:.1e}', flush=True)
        del model
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=1))

if __name__ == '__main__':
    main()
