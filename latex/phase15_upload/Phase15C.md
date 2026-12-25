# Phase 15C: quantum resource and readout audit

The original ledger reports 39 checks. The revision repeated the 37
stand-alone calculations and the free-QRAM sensitivity sweep. The two
additional checks require the original estimator environment. The
readout projection is arithmetically consistent, but we cannot verify
the underlying agreement counts or CPU timings without the source logs.

We count logical work. The estimates do not establish hardware runtimes
or a lower bound for other implementations of quantum attention.

## Files

| File | Content |
|---|---|
| `ledger_audit.py`, `ledger_checks.csv` | 39 independent recomputations of quoted numbers (v3 Tables 7–8, Sec. 6–7, repository README headline ledger), plus a rerun of the estimator and its 35 unit tests |
| `score_range.py`, `score_range.csv.gz`, `score_range_summary.csv` | Per-head score range R and M = min(N, e^R) on the Phase 15B activations (32 long articles × 3 models × 5 lengths) |
| `sensitivity.py`, `sensitivity.csv`, `sensitivity_summary.csv`, `crossover_free_qram.csv` | Sweeps over N, head width, bits, sample budget K, access model and hardware rates |

Run: `python ledger_audit.py <repo>`, `python score_range.py <acts> score_range.csv.gz`,
`python sensitivity.py .` (pure Python except score_range, which needs NumPy and pandas).

## 1. The resource ledger

**Reproducibility.** `src/benchmarks.py` regenerates `results/benchmark_data.json`
with zero numerical differences, and the 35 estimator tests pass.

**Independent recomputation.** Without importing the estimator or the
Phase 11D floor module, I recomputed from the closed forms stated in the text:

- v3 Table 7: S_N, C_N, A_N and 435 C_N/A_N at N = 256, 512, 1024 (all exact);
  the schedule length 17 (acosh(4/ε)/atanh(a*) = 16.37 at ε = 10⁻³); the
  16N − 56 signal bound; the decomposition A_N = 127N + (6N − 2) + 64(2N − 1);
  the price threshold (max over N of A_N/(435 C_N) = 8.345 × 10⁻⁴ < 8.35 × 10⁻⁴).
- v3 Table 8 arithmetic: all four projected times, the three precision budgets m = ⌈36 ln 768 / δ²⌉, the largest budget within
  183.30 ms (65,039), and the 1,409 reconstructed vectors.
- README headline (Scenario 2, ε = 10⁻²): log₁₀ ε_block = −37.475 and 125 bits
  from Eq. C.33; 18,368,750 ℓ∞ tomography copies; readout multiplier 1.84 × 10⁷;
  Prop. 1 TV bound 0.0395 at N = 2048.

**What the checks do not establish.** They confirm arithmetic and internal
consistency. They do not validate the modelling choices: the unit price of a
CCX against a scalar operation, the choice of SelectSwap with a 512-qubit
workspace, exact versus fixed-point amplitude amplification, the hidden
constant in Eq. C.33 (set to one), or the Kerenidis–Landman–Prakash constant 36.
Each of these can move the headline numbers by orders of magnitude, and
none can be checked against an implementation.

**Minor issues found.**
1. v3 writes "a ratio of 8.35 × 10⁻⁴ suffices at all three lengths". The
   computed maximum is 8.345 × 10⁻⁴, so the claim holds, but the text should
   say "a ratio of at least 8.35 × 10⁻⁴".
2. v3 counts the quadratic cache as 139,425 scalars (it includes the key mean
   and the count). The Phase 15B code stores 139,360 because the one-cut
   decoder never reads the key mean. Both are right for their own layout;
   v4 states which layout each number refers to.
3. The 26-bit half-angle error bound π log₂(N)/2²⁶ sums one worst case per
   tree level; that is valid but loose. No change needed.

## 2. Fair classical comparisons and the three output contracts

The explicit comparison starts with classical queries, keys and values.
For width 64 the exact scan costs A_N = 261N − 66 scalar operations.

| Output | Quantum calculation | Comparator |
|---|---|---|
| Probability state | At least 16N − 56 CCX for one signal in the specified seven tables. A preparation uses multiple signals. | After classical preprocessing, a direct tree uses N − 1 rotations and N − 2 controlled-X gates, or 2N − 3 gates before synthesis. |
| Classical vector | For K fresh preparations, at least K C_N CCX with C_N = 17(2 S_N + 14 × 26). S_N is the sum of per-table minima. | Exact scan, plus a sampling comparison under the same access assumptions. |
| Next token | Two-stage readout projection | Reported CPU median of 183.30 ms. The underlying records remain unavailable. |

## 3. Sensitivity: when could a quantum row win?

**How much query room do real heads leave?** Proposition 2 (v3 App. C) gives
Θ(M) classical and Θ(√M) quantum queries with M = min(N, e^R). On the Phase 15B
activations:

| Model | n | native median R | share of heads with M = n | normalized max M |
|---|---:|---:|---:|---:|
| Pythia-160M | 64 / 1024 | 14.8 / 30.9 | 99.8% / 100% | 1.012 / 1.001 |
| OPT-125M | 64 / 1024 | 9.8 / 20.0 | 96.4% / 95.2% | 1.026 / 1.002 |
| SmolLM2-135M | 64 / 1024 | 11.1 / 17.7 | 98.7% / 98.5% | 1.023 / 1.002 |

The normalized column uses unit vectors and q·k/n. It gives bounded M.
The native ranges often saturate the cap M = n. These are observed
ranges. Proposition 2 concerns worst-case inputs under a public range
promise. The observed ranges alone establish no speedup on these heads.

**Explicit loading.** At width 64 and N = 1024, C_N is 736,100 CCX and
A_N is 267,198 scalar operations. A cost comparison needs a relative
price. At K = 435, a CCX priced at least 0.000835 times the average
scalar operation rules out a strict work advantage for this loader at
256, 512 and 1,024 tokens. The wider-head rows in the sensitivity code
vary the scan cost while retaining the same seven lookup tables. They
do not price a redesigned width-128 loader.

**Free QRAM.** The table gives the first power of two where the
quantum work proxy falls below the classical proxy at M = N.

| Logical CCX per call | Logical T rate | K = 1 | K = 435 |
|---:|---:|---:|---:|
| 100 | 10¹¹/s | 2²⁸ | 2⁴³ |
| 1,000 | 10⁸/s | 2⁵⁴ | 2⁷⁰ |
| 43,264 (64 schoolbook 26-bit products) | 10⁶/s | 2⁷⁸ | 2⁹⁴ |
| 43,264 | 10¹¹/s | 2⁴⁵ | 2⁶¹ |

The earliest crossover shown assumes a single draw and a 100-CCX oracle.
These are prices chosen for a sensitivity test. A vector estimator based
on amplitude estimation needs a separate analysis of dimension, accuracy
and oracle calls.

## 4. v3 Table 8 (Zitian's readout study; v4 Table 13)

I searched both repositories (sane-wu-berkeley at 4d611b9, PhillipKerger
`experiments/qwen-5090` at ee49364) for the readout logs, per-prompt
agreement records or the CPU timing runs. None are present; the only
matches for the table's numbers are coincidental digit strings in unrelated
CSVs. What I could check:

- the projected times follow from the stated formula (all four agree);
- 65,039 is the largest budget within the measured median;
- the reported intervals are within three points of Wilson binomial intervals,
  which is plausible for a prompt-level resample within four weight sets.

What I could not check: the agreement counts themselves, the CPU median of
183.30 ms, the hardware, the four weight sets, and the reference-token
diagnostic (75/100). v4 therefore reports the study (Section 11, Table 13) as the collaborator's
unreplicated study and drops any language suggesting independent replication.
COAUTHOR_REVIEW.md asks Zitian for the logs.

## 5. Phillip Kerger's Qwen and Gemma experiments

Classification of every quantity on the `experiments/qwen-5090` branch:

| Quantity | Kind | Where |
|---|---|---|
| Qwen3-4B and Gemma 4 E4B predictive TV, ΔNLL, top-1 agreement under normalization, Taylor and mean | classical simulation (GPU, FP32) | `qwen_5090/`, `gemma_5090/`, `rollout_5090/` |
| 435-draw sampling fidelity on Qwen (held-out 64 articles) | classical simulation of ideal sampling | `qwen_5090/results/validation.md` |
| Loader floors at head width 128 (`qwen_5090/results/floors.csv`) | logical operation counts, same template as v3 Table 7 | `qwen_5090/results/` |
| Gemma loader CCX per row, 10⁶ (normalized) to 10¹⁴–10¹⁶ (native) | logical counts conditional on one centered-key construction at ε = 10⁻³ | `gemma_5090/results/resources.csv` |
| Prefill and decode times, training durations | measured classical GPU runtimes (RTX 5090) | `*/results/timings*` |
| Quantum hardware runtimes | none exist | — |

No physical resource estimate (code distance, physical qubits, wall time) is
attached to the Qwen or Gemma work. The only physical estimate in the
project is the Phase 6 surface-code pass on the synthetic Scenario 2
(`docs/05_physical_estimate.md`), which v4 keeps separate.

The Gemma estimates use their own centered-key construction. The
normalization convention, precision and access assumptions must travel
with these counts. We have no measurement on quantum hardware.
