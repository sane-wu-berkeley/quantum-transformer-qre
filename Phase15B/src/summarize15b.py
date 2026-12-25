"""Summary tables for the Phase 15B report, from analyze15b.py outputs.

winners.csv       at each (set, model, n, regime, budget): test score of every
                  family selected on calibration prompts, and the winner among
                  first, second_any and classical (stored keys) and among
                  first, second_free_any and kv_freekey (free keys)
second_wins.csv   the cells in which a second-order family is the winner and
                  is significantly better than both rivals (BH q < 0.05)
best_within_kv.csv  best test score per family using at most the fp16 KV size
unpriced.csv      first vs second order at the same fp32 precision, ignoring
                  memory (the comparison Phase 14 could make)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

res = Path(sys.argv[1])
sel = pd.read_csv(res / 'budget_selection.csv.gz')
cmp_ = pd.read_csv(res / 'paired_tests.csv')
pp = pd.read_csv(res / 'per_prompt.csv.gz')

m = sel.groupby(['set', 'model', 'n', 'regime', 'budget', 'family'])['score'].mean().unstack('family')
def winner(row, fams):
    v = row[[f for f in fams if f in row and pd.notna(row[f])]]
    return v.idxmin() if len(v) else None
m['winner_stored'] = m.apply(lambda r: winner(r, ['first', 'second_any', 'classical']), axis=1)
m['winner_free'] = m.apply(lambda r: winner(r, ['first', 'second_free_any', 'kv_freekey']), axis=1)
m = m.reset_index()
m['fp16_kv_bits'] = m['n'] * 128 * 16
m.to_csv(res / 'winners.csv', index=False)

def sig(a, b):
    c = cmp_[(cmp_.a == a) & (cmp_.b == b)][['set', 'model', 'n', 'regime', 'budget', 'mean_diff', 'q_bh', 'verdict']]
    return c.rename(columns={'mean_diff': f'd_{b}', 'q_bh': f'q_{b}', 'verdict': f'v_{b}'})
rows = []
for sec, rivals, wcol in (('second_any', ('first', 'classical'), 'winner_stored'),
                          ('second_free_any', ('first', 'kv_freekey'), 'winner_free')):
    x = m[m[wcol] == sec][['set', 'model', 'n', 'regime', 'budget', 'fp16_kv_bits']]
    if sec == 'second_free_any':
        x = x[x.regime == 'amplified']   # free-key variants store no value mean
    for r in rivals:
        x = x.merge(sig(sec, r), on=['set', 'model', 'n', 'regime', 'budget'], how='left')
    x['significant'] = (x[f'v_{rivals[0]}'] == 'a better') & (x[f'v_{rivals[1]}'] == 'a better')
    # practical threshold (chosen during analysis, not pre-registered): at
    # least 0.1 decades (about 21% lower error) better than both rivals
    x['genuine'] = x['significant'] & (x[f'd_{rivals[0]}'] < -0.1) & (x[f'd_{rivals[1]}'] < -0.1)
    x['family'] = sec
    rows.append(x)
wins = pd.concat(rows, ignore_index=True)
wins.to_csv(res / 'second_wins.csv', index=False)

cells = m.groupby(['set', 'regime']).size().rename('cells')
summ = wins.groupby(['set', 'regime', 'family']).agg(winner_cells=('genuine', 'size'), significant=('significant', 'sum'),
                                                     genuine=('genuine', 'sum'),
                                                     below_kv=('budget', lambda b: int(((b < wins.loc[b.index, 'fp16_kv_bits']) & wins.loc[b.index, 'genuine']).sum())))
print('cells per (set, regime):'); print(cells.to_string())
print('cells where a second-order family wins; significant = BH q<0.05 vs both rivals; genuine = also >=0.1 decades better; below_kv = genuine and budget below fp16 KV size:'); print(summ.to_string())
summ.to_csv(res / 'second_wins_summary.csv')

# best score within the fp16 KV budget, test prompts, per family
t = pp[pp.split == 'test'].copy()
fam = {'first': 'first', 'second': 'second_any', 'second_pca': 'second_any', 'kv': 'classical', 'recent': 'classical',
       'lowrank': 'classical', 'kmeans': 'classical', 'mean': 'classical', 'kv_freekey': 'kv_freekey',
       'second_freekey': 'second_free_any', 'second_pca_freekey': 'second_free_any'}
t['family'] = t['method'].map(fam)
g = t.groupby(['set', 'model', 'n', 'regime', 'family', 'method', 'config', 'bits'])['score'].mean().reset_index()
g = g[g.bits <= g.n * 128 * 16]
best = g.loc[g.groupby(['set', 'model', 'n', 'regime', 'family'])['score'].idxmin()]
best.to_csv(res / 'best_within_kv.csv', index=False)
piv = best.pivot_table(index=['set', 'regime', 'model', 'n'], columns='family', values='score').round(2)
print('best mean log10 error within the fp16 KV size (test prompts, not budget-selected):'); print(piv.to_string())

# unpriced first vs second at fp32 (exists only in the extra pass)
u = pp[(pp.split == 'test') & (((pp.method == 'first') & pp.config.isin(['m0b32', 'm32b32'])) |
                                ((pp.method == 'second') & pp.config.isin(['m0b32c32', 'm32b32c32'])))]
if len(u):
    # best of the two mean options (the mean matters for native and normalized targets only)
    u = u.groupby(['set', 'regime', 'model', 'n', 'method', 'config'])['score'].mean().reset_index()
    u = u.groupby(['set', 'regime', 'model', 'n', 'method'])['score'].min().reset_index()
    up = u.pivot_table(index=['set', 'regime', 'model', 'n'], columns='method', values='score').round(2)
    up['second_minus_first'] = up['second'] - up['first']
    up.to_csv(res / 'unpriced.csv'); print('unpriced fp32 first vs second:'); print(up.to_string())
