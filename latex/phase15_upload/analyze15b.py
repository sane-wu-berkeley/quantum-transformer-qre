"""Phase 15B analysis: budget-matched selection, Pareto frontiers, paired tests.

Unit of replication: the prompt (document). Layers and heads inside one prompt
are dependent, so every test works on one number per prompt.

Per-prompt score of a config = mean over that prompt's (layer, query head)
pairs of log10 relative error (a geometric mean; 0 = error as large as the
reference, -1 = ten times smaller). A pooled score sqrt(sum err^2 / sum ref^2)
is reported alongside.

Memory: sizes follow the tensor shapes and public precision codes. No
prompt sets a budget. Reject a run whose realized storage exceeds a layout.
Widths default to h=p=64 for all three Phase 15B checkpoints.

Selection: prompts 0-15 of each set calibrate, prompts 16-31 test. For each
(set, model, n, regime, family, budget) the config with the best calibration
score among those within budget is fixed, then scored on the test prompts.
Families: first, second (full), second_pca, second_any (full or PCA, chosen
together), kv, recent, lowrank, kmeans, mean, classical (kv/recent/lowrank/
kmeans/mean chosen together). Free-key families (keys readable at query
time, so only value information is charged): kv_freekey (values only),
second_free_any; first-order moments never read keys and serve both settings.
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from layout15b import layout_bits

BUDGETS = [2 ** k for k in range(11, 24)]
FAM = {'first': ['first'], 'second': ['second'], 'second_pca': ['second_pca'],
       'second_any': ['second', 'second_pca'], 'kv': ['kv'], 'recent': ['recent'],
       'lowrank': ['lowrank'], 'kmeans': ['kmeans'], 'mean': ['mean'],
       'classical': ['kv', 'recent', 'lowrank', 'kmeans', 'mean'],
       # free-key access: keys, key covariance and PCA basis are read, not stored
       'kv_freekey': ['kv_freekey'], 'second_free_any': ['second_freekey', 'second_pca_freekey']}
LN10 = np.log(10)
COMPARE = [('second_any', 'first'), ('second_any', 'classical'), ('first', 'classical'),
           ('first', 'kv'), ('second_any', 'kv'), ('second', 'first'),
           ('second_free_any', 'first'), ('second_free_any', 'kv_freekey'), ('first', 'kv_freekey')]

def load(raw):
    files = sorted(f for r in raw.split(',') for f in glob.glob(str(Path(r) / '*.csv.gz')))
    parts = [pd.read_csv(f) for f in files]
    d = pd.concat(parts, ignore_index=True)
    return d

def per_prompt(d, ncal=16):
    keys = ['set', 'model', 'n', 'regime', 'method', 'config', 'prompt']
    g = d.groupby(keys, sort=False).agg(sqerr=('sqerr', 'sum'), ref=('ref', 'sum'), logrel=('logrel', 'sum'),
                                        count=('count', 'sum'), maxbits=('bits', 'max')).reset_index()
    g['score'] = g['logrel'] / g['count'] / LN10
    g['pooled'] = np.sqrt(g['sqerr'] / g['ref'])
    g['bits'] = [layout_bits(method, cfg, int(n)) for method, cfg, n in
                 zip(g.method, g.config, g.n)]
    overflow = g.maxbits > g.bits
    if overflow.any():
        raise ValueError('Layout overflow. Stop before selection and review the format. '
                         + str(g.loc[overflow].head(1).to_dict('records')))
    g = g.drop(columns='maxbits')
    g['split'] = np.where(g['prompt'] < ncal, 'calib', 'test')
    return g

def select(pp):
    cal = pp[pp.split == 'calib'].groupby(['set', 'model', 'n', 'regime', 'method', 'config', 'bits'])['score'].mean().reset_index()
    test = pp[pp.split == 'test']
    out = []
    for (st, m, n, reg), c in cal.groupby(['set', 'model', 'n', 'regime']):
        t = test[(test.set == st) & (test.model == m) & (test.n == n) & (test.regime == reg)]
        for fam, methods in FAM.items():
            cf = c[c.method.isin(methods)]
            for B in BUDGETS:
                ok = cf[cf.bits <= B]
                if ok.empty:
                    continue
                best = ok.loc[ok.score.idxmin()]
                tt = t[(t.method == best.method) & (t.config == best.config)].sort_values('prompt')
                for _, r in tt.iterrows():
                    out.append(dict(set=st, model=m, n=n, regime=reg, family=fam, budget=B, method=best.method,
                                    config=best.config, bits=int(best.bits), calib_score=best.score,
                                    prompt=int(r.prompt), score=r.score, pooled=r.pooled))
    return pd.DataFrame(out)

def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)

def compare(sel, seed=1515, nboot=10000):
    rng = np.random.default_rng(seed)
    rows = []
    piv = sel.pivot_table(index=['set', 'model', 'n', 'regime', 'budget', 'prompt'], columns='family', values='score')
    for (a, b) in COMPARE:
        if a not in piv or b not in piv:
            continue
        sub = piv[[a, b]].dropna()
        for key, grp in sub.groupby(level=['set', 'model', 'n', 'regime', 'budget']):
            dlt = (grp[a] - grp[b]).values               # negative: a better
            if len(dlt) < 5:
                continue
            if np.allclose(dlt, 0):
                p = 1.0
            else:
                p = stats.wilcoxon(dlt, zero_method='zsplit').pvalue
            boots = rng.choice(dlt, size=(nboot, len(dlt))).mean(1)
            rows.append(dict(zip(['set', 'model', 'n', 'regime', 'budget'], key), a=a, b=b, prompts=len(dlt),
                             mean_diff=dlt.mean(), ci_lo=np.quantile(boots, .025), ci_hi=np.quantile(boots, .975),
                             wins_a=int((dlt < 0).sum()), p=p))
    c = pd.DataFrame(rows)
    c['q_bh'] = np.nan
    for (a, b), idx in c.groupby(['a', 'b']).groups.items():
        c.loc[idx, 'q_bh'] = bh(c.loc[idx, 'p'])
    c['verdict'] = np.where(c.q_bh >= .05, 'no detectable difference',
                            np.where(c.mean_diff < 0, 'a better', 'b better'))
    return c

def frontier(pp):
    """All configs, test prompts: mean score per config and its Pareto envelope."""
    t = pp[pp.split == 'test'].groupby(['set', 'model', 'n', 'regime', 'method', 'config', 'bits'])[['score', 'pooled']].mean().reset_index()
    t['pareto_within_method'] = False; t['pareto_overall'] = False
    for key, g in t.groupby(['set', 'model', 'n', 'regime']):
        for col, grp in [('pareto_overall', [g])] + [('pareto_within_method', [x for _, x in g.groupby('method')])]:
            for x in grp:
                x = x.sort_values(['bits', 'score'])
                best = np.inf
                for i, r in x.iterrows():
                    if r.score < best - 1e-12:
                        t.loc[i, col] = True; best = r.score
    return t

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True, help='comma-separated raw dirs'); ap.add_argument('--out', required=True)
    ap.add_argument('--ncal', type=int, default=16, help='prompts below this index calibrate (smoke tests only change it)')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = load(a.raw)
    print('rows', len(d), 'files', d.groupby(['model', 'set', 'prompt']).ngroups, flush=True)
    pp = per_prompt(d, a.ncal); pp.to_csv(out / 'per_prompt.csv.gz', index=False)
    fr = frontier(pp); fr.to_csv(out / 'frontier_test.csv', index=False)
    sel = select(pp); sel.to_csv(out / 'budget_selection.csv.gz', index=False)
    cmp_ = compare(sel); cmp_.to_csv(out / 'paired_tests.csv', index=False)
    summ = cmp_.groupby(['a', 'b', 'regime', 'set', 'verdict']).size().unstack('verdict', fill_value=0)
    summ.to_csv(out / 'paired_summary.csv'); print(summ.to_string())
