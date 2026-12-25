"""Figures for Phase 15B from analyze15b.py outputs (static PNG, light surface)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SERIES = [('first', 'First-order moments', '#257de0'),
          ('second_any', 'Second-order moments (full or PCA)', '#f47230'),
          ('classical', 'Best classical (KV, window, low-rank, k-means)', '#00b894')]
NRAMP = {64: '#b9d6f5', 128: '#86b6ec', 256: '#4f93e2', 512: '#257de0', 1024: '#0f4c99'}
MODELS = [('pythia', 'Pythia-160M'), ('opt', 'OPT-125M'), ('smol', 'SmolLM2-135M')]
REGLAB = {'native': 'native scale', 'normalized': 'normalized (unit q, k, v; score q·k/n)',
          'amplified': 'amplified (centred target, gain n²)'}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e5e5e5'

def style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#bbbbbb')
    ax.tick_params(colors=TEXT2, labelsize=7)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

FREE = [('first', 'First-order moments', '#257de0'),
        ('second_free_any', 'Second-order moments, free keys', '#f47230'),
        ('kv_freekey', 'Quantized values, free keys', '#00b894')]

def frontier(sel, pset, reg, out, series=SERIES, note=''):
    ns = sorted(sel[sel.set == pset].n.unique())
    if not ns:
        return
    fig, axes = plt.subplots(3, len(ns), figsize=(2.6 * len(ns), 7.2), sharey='row', sharex='col', squeeze=False)
    g = sel[(sel.set == pset) & (sel.regime == reg)].groupby(['model', 'n', 'family', 'budget'])['score'].mean().reset_index()
    for i, (m, ml) in enumerate(MODELS):
        for j, n in enumerate(ns):
            ax = axes[i, j]; style(ax)
            kvbits = n * 128 * 16
            ax.axvline(np.log2(kvbits), color='#999999', lw=0.8, ls=':')
            for fam, lab, col in series:
                x = g[(g.model == m) & (g.n == n) & (g.family == fam)].sort_values('budget')
                if len(x):
                    ax.plot(np.log2(x.budget), x.score, color=col, lw=2, marker='o', ms=4, label=lab)
            ax.axhline(0, color='#999999', lw=0.8)
            if i == 0: ax.set_title(f'n = {n}', fontsize=9, color=TEXT)
            if j == 0: ax.set_ylabel(f'{ml}\nmean log10 rel. error', fontsize=8, color=TEXT)
            if i == 2: ax.set_xlabel('budget, log2 bits per KV head', fontsize=8, color=TEXT2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f'Test-prompt error at matched budgets, {REGLAB[reg]}, {pset} set{note}. Dotted line: fp16 KV cache size. 0 = error as large as the reference.',
                 fontsize=8, color=TEXT2, y=0.005, va='bottom')
    fig.tight_layout(rect=(0, 0.02, 1, 0.95)); fig.savefig(out, dpi=150); plt.close(fig)

def diffs(cmp_, pset, reg, a, b, out):
    c = cmp_[(cmp_.set == pset) & (cmp_.regime == reg) & (cmp_.a == a) & (cmp_.b == b)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, (m, ml) in zip(axes, MODELS):
        style(ax)
        for n, col in NRAMP.items():
            x = c[(c.model == m) & (c.n == n)].sort_values('budget')
            if not len(x): continue
            ax.fill_between(np.log2(x.budget), x.ci_lo, x.ci_hi, color=col, alpha=0.25, lw=0)
            ax.plot(np.log2(x.budget), x.mean_diff, color=col, lw=2, label=f'n = {n}')
            sig = x[x.q_bh < 0.05]
            ax.plot(np.log2(sig.budget), sig.mean_diff, 'o', color=col, ms=4, mec='white', mew=0.8)
        ax.axhline(0, color='#999999', lw=0.8)
        ax.set_title(ml, fontsize=9, color=TEXT); ax.set_xlabel('budget, log2 bits', fontsize=8, color=TEXT2)
    axes[0].set_ylabel(f'{a} minus {b}\n(log10 error; below 0 = {a} better)', fontsize=8, color=TEXT)
    axes[-1].legend(frameon=False, fontsize=7)
    fig.suptitle(f'{REGLAB[reg]}, {pset} set. Bands: 95% bootstrap over 16 test prompts; dots: BH q < 0.05.', fontsize=8, color=TEXT2)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(Path(a.res) / 'budget_selection.csv.gz')
    cmp_ = pd.read_csv(Path(a.res) / 'paired_tests.csv')
    for pset in [x for x in ('long', 'anchor') if x in set(sel.set)]:
        for reg in ('native', 'normalized', 'amplified'):
            frontier(sel, pset, reg, out / f'frontier_{pset}_{reg}.png')
            if reg == 'amplified' and 'kv_freekey' in set(sel.family):
                frontier(sel, pset, reg, out / f'frontier_{pset}_{reg}_freekey.png', FREE, ', keys free')
            diffs(cmp_, pset, reg, 'second_any', 'first', out / f'diff_second_vs_first_{pset}_{reg}.png')
            diffs(cmp_, pset, reg, 'second_any', 'classical', out / f'diff_second_vs_classical_{pset}_{reg}.png')
