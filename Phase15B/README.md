# Phase 15B: first- versus second-order attention summaries at equal memory

Prepared 25 December 2026. Critical research report, code, raw results and
figures. The same report is in the Claude Doc "Phase 15B report: attention
summaries at equal memory".

## Answer

Higher-order moments give a genuine advantage after their full storage cost
only under three conditions together:

1. the amplified, centered target (unit-normalized keys and queries, score
   q·k/n, gain n² on the residual O − v̄);
2. keys that must be stored (no free key access);
3. a budget between the first-order truncation floor and the size at which
   24-bit key storage fits.

Under those conditions a second-order family was the best method with a
genuine advantage in 46 of 195 model × length × budget cells, 28 of them
below the size of an FP16 KV cache. At native scale, which is how the
networks actually compute, the best classical cache won all 195 cells and
moment summaries were close to useless. Under normalization without
amplification, the value mean alone already reaches relative error 10⁻³ to
10⁻⁴; the extra moments help only below 10⁻⁶. With free keys, storing the
values at 24 bits beats moments at every budget where it fits.

So the Phase 14 result (second order beats first order by 2.5 to 3.5
decades at FP32) is correct as a precision statement but overstates the
practical value: once the second moment is charged in bits, the gain shrinks
to 0.3 to 0.9 decades and exists only in a band of budgets.

## What was measured

**Models and data.** Pythia-160M, OPT-125M and SmolLM2-135M (Hugging Face
weights, FP32). Two prompt sets:

- *long* (validation set used for all headline numbers): 32 CNN/DailyMail
  test articles that are at least 1,024 tokens long under all three
  tokenizers, chosen with seed 15150, first 1,024 tokens;
- *anchor* (consistency check): the 32 Phase 14 windows, re-identified by
  article and prefix hash, first 256 tokens.

**Activations.** `src/capture15b.py` installs an attention interface that
records the exact queries, keys, values and scaling each kernel received
and checks the kernel output against an FP32 recomputation (relative
deviation below 10⁻⁴ for every model). The capture manifest with hashes is
`data/capture_manifest.json`. The activation tensors themselves (7.5 GB)
are not included; they can be regenerated with the capture script.

**State.** For each article, layer and KV head, the first
n ∈ {64, 128, 256, 512, 1024} tokens form the state; the query is at
position n − 1, and each method must answer every query head that reads that
KV head (GQA in SmolLM2).

**Methods** (grids in `src/run15b.py`):

- mean only (value mean, 16 or 32 bits);
- first order: v̄, k̄ and M1 = mean (k − k̄)(v − v̄)ᵀ; needs no keys at
  decode time;
- second order, full: adds C = mean φ₂(k − k̄) and M2 = mean φ₂(k − k̄)(v − v̄)ᵀ
  (139,360 scalars at width 64, more than a KV cache for n ≤ 1,088);
- second order in a principal subspace of rank 4, 8, 16 or 32 (7,012 scalars
  at rank 8);
- quantized KV storage (KIVI-like asymmetric group quantization);
- recent window plus sink tokens (StreamingLLM-like);
- low-rank KV (SVD);
- key clustering (k-means merge, exact cluster means);
- free-key variants: quantized values only, and moment summaries without
  stored key statistics.

**Bit accounting** (`src/codecs15b.py`). Every stored number is charged:
moments, means, counts, quantization scales and offsets (FP16, or FP32 when
the range is too wide or the grid has more than 10 bits), the BF16 fallback
flag, cluster sizes, window positions, low-rank factors. A method's charge
is the largest number of bits it used for any head. `src/test15b.py` checks
the estimator against an explicit Taylor formula and the bit counts by
hand.

**Regimes.** Native (own scale, error relative to ‖O − v̄‖), normalized
(unit vectors, score q·k/n, error relative to ‖O‖), amplified (same scores,
centered target, error relative to ‖O − v̄‖).

**Selection and statistics.** For each budget 2¹¹ to 2²³ bits, the best
configuration of each family that fits was chosen on prompts 0–15 and
scored on prompts 16–31. A prompt's score is the mean log₁₀ relative error
over all layers and heads. Paired Wilcoxon tests over 16 test prompts,
bootstrap intervals (10,000 resamples), Benjamini–Hochberg correction. An
advantage is called *genuine* if a second-order family has the best mean
test score, beats both rivals with q < 0.05, and is at least 0.1 decades
(about 21%) better than each.

## Results (long set, main grid plus precision extension)

### Native scale

- Best classical cache won all 195 cells.
- Best second-order configuration: 0.28 to 0.34 decades better than the
  mean alone (about half the error), at any budget.
- First order: no better than the mean (OPT, SmolLM2), worse for Pythia
  (+0.21 to +0.25 decades at FP32).
- Within the FP16 KV size, the best classical method reached −3.7 to −3.9.
- Cause: median native score range is 10 to 31 (Phase 15C), and a truncated
  Taylor series around the mean score cannot follow e^z over that interval.

### Normalized scale

- The value mean in 16 bits reached −3.1 to −3.7.
- At FP32, second order reached −7.6; first order −5.8 to −7.6, and the gap
  closed by n = 1,024.
- 9 cells passed the "genuine" test, all at errors below 10⁻⁶; I do not
  count these as a practical advantage.

### Amplified scale, keys stored

| best family at each budget | n=64 | 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|---|
| Classical | 28 | 23 | 20 | 17 | 12 |
| First order | 9 | 9 | 9 | 9 | 9 |
| Second order | 2 | 7 | 10 | 13 | 18 |
| of which genuine | 1 | 7 | 10 | 13 | 15 |

- First order floors at about 10⁻³·⁸ (Pythia) or 10⁻²·⁷ (OPT, SmolLM2) at
  n = 64, and between 10⁻⁴·² and 10⁻⁵·¹ at n = 1,024.
- Classical storage needs about 24 bits per key coordinate to resolve score
  differences of order 1/n².
- Inside the band between those thresholds, second order was 0.3 to 0.9
  decades better than first order; above it, 24-bit KV storage tied or won.
- Paired verdicts across all budgets: second order vs first 105 better /
  30 worse; vs classical 80 / 55.

### Amplified scale, keys free

| best family at each budget | n=64 | 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|---|
| Quantized values | 26 | 20 | 15 | 12 | 7 |
| First order | 4 | 9 | 9 | 9 | 9 |
| Second order | 0 | 1 | 6 | 9 | 14 |

- 24-bit values reached −7.1 to −7.6 everywhere, within the FP16 KV size.
- Second order without key statistics was best in 30 cells (27 genuine),
  only where 24-bit values do not fit.
- Paired verdicts: second order free vs quantized values 33 better / 78
  worse. Free keys help the classical cache more than the moment summary.
- The free-key moment variants store no value mean, so their native and
  normalized rows in `paired_summary.csv` are not meaningful and are not
  reported.

### Priced against unpriced

At FP32 with memory ignored (`unpriced.csv`), second order minus first
order is −2.5 to −3.5 decades in the amplified regime, −0.12 to −0.41 at
native scale and 0 to −1.8 under normalization.

### Anchor set

The anchor set (n ≤ 256, main grid only, `results/standard_grid/`)
reproduced every qualitative finding.

## Exploratory versus validation

- **Pre-specified:** models, prompt sets, the calibration/test split, the
  main method grids, the three regimes, the per-prompt score and the paired
  tests.
- **Added after a first look at the data:**
  1. the precision extension (FP32 options, 12- to 24-bit uniform grids,
     free-key families), run on the long set only, because the main grid
     topped out at FP16 and the amplified regime needed more key precision;
  2. the 0.1-decade practical threshold, added because tiny normalized gains
     passed significance.
  Configuration selection still used only calibration prompts, so the test
  scores are out of sample, but the families and threshold were not
  pre-registered. A fresh replication on another model family would be the
  real validation.

## Limitations and what could overturn this

- Three small models (125M to 160M parameters), one corpus, n ≤ 1,024, one
  query position per window.
- Head-level relative error, not downstream loss or accuracy.
- The classical grid is coarse; stronger compressors (vector quantization,
  learned or per-channel KV quantization, token eviction by attention score)
  would widen the classical advantage, not narrow it.
- Second-order moments were tested with uniform group quantization only. A
  better codec for M2 (for example, a low-rank or structured factorization)
  could widen the amplified band.
- The amplified regime is a target constructed by the theory, not a scale
  any trained model uses.

## Reproducing

Environment: Python 3 with torch 2.16, transformers 5.27.1, datasets 5.2,
numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2.

```
python src/test15b.py          # estimator and bit-accounting checks
# ASSETS holds news.parquet (CNN/DailyMail 3.0.0 test split, sha256 checked
# by the script); ANCHORS is matched_comparison/cross_family/results/anchors.json
# from the research repository. Needs Hugging Face access for the weights.
python src/capture15b.py --assets ASSETS --anchors ANCHORS --out ACTS
python src/run15b.py ACTS/*/*.npz --outdir raw/main --procs 4
python src/run15b.py ACTS/*/long_*.npz --outdir raw/extension --extra --procs 4
python src/analyze15b.py --raw LONG_MAIN_DIR,LONG_EXT_DIR --out results/long_full
python src/summarize15b.py results/long_full
python src/plot15b.py --res results/long_full --out figures
python src/diag15b.py --acts ACTS --out results
```

`analyze15b.py` takes the long-set files of `raw/main` and `raw/extension`
(put them in two directories). I re-ran `analyze15b.py` and
`summarize15b.py` from the raw files in this folder and obtained identical
`frontier_test.csv`, `paired_summary.csv`, `winners.csv`,
`second_wins_summary.csv` and `best_within_kv.csv`.

## Files

- `src/` — capture, codecs, runner, analysis, plots, tests
  (`synthetic15b.py` is a pipeline smoke test on synthetic data only; none
  of its output is reported).
- `raw/main/`, `raw/extension/` — per-prompt, per-layer, per-head errors
  for every configuration (288 gzipped CSV files).
- `results/long_full/` — headline analysis; `results/standard_grid/` —
  main grid on both sets; `results/taylor_variable.csv.gz` — Taylor variable
  sizes by regime.
- `figures/` — frontiers and paired differences for each regime.
- `data/capture_manifest.json` — article identifiers, hashes and token
  counts.
- `phase15a_referee_report.txt` — the Phase 15A referee report used in 15D.
