# Phase 15B: first- versus second-order attention summaries at equal memory

## Findings in draft 4.1

A conventional cache gave the smallest native head error in all 135
settings where all three families fit. For the amplified target a
second-order summary passed both comparison thresholds in 46 of 135
settings with paid key storage and 27 of 111 with free access to keys.
These are exploratory, paired comparisons of head outputs. They do not
measure changes in next-token loss.

## What was measured

**Models and data.** Pythia-160M, OPT-125M and SmolLM2-135M (Hugging Face
weights, FP32). Two prompt sets:

- *long* (main comparison): 32 CNN/DailyMail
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
- first order: v̄ and M1 = mean (k − k̄)(v − v̄)ᵀ; needs no keys at
  decode time. The centered target can omit the value mean.
- second order, full: adds C = mean φ₂(k − k̄) and M2 = mean φ₂(k − k̄)(v − v̄)ᵀ
  (139,360 scalars at width 64, more than a KV cache for n ≤ 1,088);
- second order in a principal subspace of rank 4, 8, 16 or 32 (7,012 scalars
  at rank 8);
- quantized KV storage (KIVI-like asymmetric group quantization);
- recent window plus sink tokens (StreamingLLM-like);
- low-rank KV (SVD);
- key clustering (k-means merge with quantized representatives);
- free-key variants: quantized values only, and moment summaries without
  stored key statistics.

**Bit accounting.** `src/layout15b.py` fixes the charge from the configuration
and the 64-dimensional key and value shapes. It counts a 32-bit length,
one flag per stored block and all payloads. Each uniform group of at most
64 scalars carries a scale and offset at 16 bits each through 10-bit grids
and 32 bits each above that. Window positions follow from the length and
window rule. The code stops on overflow. All 10,602 archived configuration
maxima equal their fixed charges, so the earlier use of maxima across all
prompts had no effect on eligibility.

**Regimes.** Native (own scale, error relative to ‖O − v̄‖), normalized
(unit vectors, score q·k/n, error relative to ‖O‖), amplified (same scores,
centered target, error relative to ‖O − v̄‖).

**Selection and statistics.** For each budget 2¹¹ to 2²³ bits, the best
configuration of each family that fits was chosen on prompts 0–15 and
scored on prompts 16–31. A prompt's score is the mean log₁₀ relative error
over all layers and heads. Paired Wilcoxon tests over 16 test prompts,
bootstrap intervals (10,000 resamples), Benjamini–Hochberg correction. An
improvement passes both tests when second order beats each rival by
more than 0.1 in mean log₁₀ error with adjusted q < 0.05 for each pair.
We use the original p-values and apply the correction within each pair,
restricting free-key tests to the amplified target. This restriction
changes no threshold decision.

## Results on the long set

Each row starts with 195 settings across three models, five lengths
and thirteen budgets. The three winner columns count only settings with
a feasible choice in every family. The final column counts a subset of
second-order wins.

| Target and access | All fit | Cache best | First best | Second best | Pass both |
|---|---:|---:|---:|---:|---:|
| Native, stored | 135 | 135 | 0 | 0 | 0 |
| Normalized, stored | 135 | 77 | 28 | 30 | 9 |
| Amplified, stored | 135 | 55 | 30 | 50 | 46 |
| Amplified, free | 111 | 78 | 6 | 27 | 27 |

Of the 46 amplified results with paid keys, 28 fall below the FP16 KV
payload, 13 at it and five above it. The median gain over first order
is 0.606 decades. With free keys the baseline stores values alone, and
25 of the 27 qualifying settings fall below the full FP16 KV payload.
The qualifying sets overlap across lengths and budgets. They are not
independent replications. See [counts by length](results/long_full/matched_cells.csv).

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
- Different methods for quantization or token eviction could change the rankings.
- The base grid floors relative error at 10⁻³⁰⁰ and the precision extension
  at 10⁻⁹. Comparisons close to exact reconstruction depend on these floors.
- Second-order moments were tested with uniform group quantization only. A
  better codec for M2 (for example, a low-rank or structured factorization)
  could widen the amplified band.
- The amplified regime is a target constructed by the theory, not a scale
  any trained model uses.

## Reproducing

From this directory run `python3 src/audit_layout.py` with the standard
library. This validates fixed charges and 5,166 selections, checks the
paired mean differences and regenerates the matched table. It uses the
archived scores and p-values. For a full rerun, use the original pipeline below.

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
(put them in two directories). Retain the 16/16 split. The original
`winners.csv` includes settings with missing families. Use
`matched_cells.csv` for the three-way comparison.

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
