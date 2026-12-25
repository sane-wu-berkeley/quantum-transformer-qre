# Phase 15C: quantum resource and readout audit

**Summary.** Every resource number I could recompute from Phases 9–14 and
manuscript v3 is correct as stated (39 independent checks, no
disagreement), and the repository's estimator reproduces its committed
outputs exactly. The audit changes the interpretation, not the arithmetic.
Under the global score normalization the ideal query problem leaves no room
for a quantum speedup at all (M ≤ 1.03 on every measured head). At native
scale the query room is maximal (M = N for 95–100% of heads), but the
data-loading floor alone costs about twice the classical scan per prepared
state, so a classical output contract favours the classical scan for any
non-negligible price of a logical Toffoli. Zitian's readout study (v3 Table 8) cannot be independently
replicated because its logs are not in either repository.

Everything here is a logical operation count unless a row says otherwise.
No quantum hardware was run.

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

Both sides receive the same classical q, kᵢ, vᵢ. "Classical" means the best
of the following, not a naive O(Nd²) product:

| Classical method | Cost per row (scalar ops) | Notes |
|---|---|---|
| Exact scan | A_N = (4d_h + 5)N − d_h − 2 (261N − 66 at d_h = 64) | the v3 baseline |
| Rejection sampling with the same K draws | K·M·(2d_h + 1) + K·d_h | needs an envelope; M from v3 Prop. 2 |
| Re-associated multi-head layer | O(HNd + d²) instead of O(Nd²) | README finding 5; 0.016 of the naive count at Scenario 2 |
| Moment caches (Phase 15B) | p + hp (first order) per KV head, independent of N | stores no keys; see Phase 15B |

| Output contract | Quantum route charged | Classical route | Result |
|---|---|---|---|
| Quantum state Σ√pᵢ\|i⟩ | loader floor C_N per preparation | compute pᵢ, then N − 1 rotations (direct tree) | direct tree uses 270–560× fewer gates (N = 2⁸ to 2²⁰); the loader would need each CCX priced below 1/560–1/270 of a rotation |
| Classical vector Σpᵢvᵢ | K preparations × C_N (explicit access), or K·(2⌈2√M⌉ − 1) ideal calls (free QRAM) | min(scan, rejection sampling) | see Section 3 |
| End-to-end token | Table 8 readout projection | measured CPU decoder (183.30 ms) | not independently verifiable; arithmetic correct |

## 3. Sensitivity: when could a quantum row win?

**How much query room do real heads leave?** Proposition 2 (v3 App. C) gives
Θ(M) classical and Θ(√M) quantum queries with M = min(N, e^R). On the Phase 15B
activations:

| Model | n | native median R | share of heads with M = n | normalized max M |
|---|---:|---:|---:|---:|
| Pythia-160M | 64 / 1024 | 14.8 / 30.9 | 99.8% / 100% | 1.012 / 1.001 |
| OPT-125M | 64 / 1024 | 9.8 / 20.0 | 96.4% / 95.2% | 1.026 / 1.002 |
| SmolLM2-135M | 64 / 1024 | 11.1 / 17.7 | 98.7% / 98.5% | 1.023 / 1.002 |

Under normalization the ideal query complexities are both constant; there is
no asymptotic query advantage to protect. At native scale the √N advantage
exists in principle, and it is native scale that pretrained models use.

**Explicit loading (the v3 SelectSwap schedule).** The loader floor per
preparation tends to 2.08 A_N as N grows (2.76 at N = 1024). So even one
preparation costs more logical CCX than the scan costs scalar operations.
With K = 435 draws, quantum ties only if a logical CCX costs at most
5.4 × 10⁻⁴–1.1 × 10⁻³ of a classical scalar operation, for every N tested
(2⁸ to 2²⁰). Under the README hardware model (10⁶ logical T/s, 4 T per CCX,
10¹⁴ FLOP/s), the quantum row is 10¹¹–10¹⁵ times slower. Wider workspaces,
more bits or wider heads move these ratios by small factors only
(`sensitivity.csv`).

**Free QRAM (oracle calls at unit price).** This is the most favourable
access model. A call must still load a record and evaluate a d_h-dimensional
dot product and an exponential reversibly. The smallest N at which the
ideal-query advantage pays for one call:

| Logical CCX per call | Logical T rate | K = 1 | K = 435 |
|---:|---:|---:|---:|
| 100 | 10¹¹/s | 2²⁸ | 2⁴³ |
| 1,000 | 10⁸/s | 2⁵⁴ | 2⁷⁰ |
| 43,264 (64 schoolbook 26-bit products) | 10⁶/s | 2⁷⁸ | 2⁹⁴ |
| 43,264 | 10¹¹/s | 2⁴⁵ | 2⁶¹ |

The only scenario below 2³⁰ tokens combines free QRAM, a 100-Toffoli oracle
for a 64-dimensional dot product, a logical T rate five orders above the
repository's optimistic setting, native-scale scores and a single sample.
These are the conditions under which an advantage "might become possible";
each is far outside any published hardware projection I know of, and the
QRAM assumption alone is contested [Jaques and Rattew 2025].

**Quantum mean estimation.** Replacing K independent samples by amplitude
estimation (Montanaro 2015) reduces the preparation count roughly from 1/ε²
to 1/ε, up to logarithms and a dimension-dependent factor. It cannot rescue
the explicit-loading comparison, because a single preparation already costs
more than the scan. It shifts the free-QRAM crossover by at most the factor
between the K = 1 and K = 435 columns.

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

The Gemma resource table agrees with this audit's main finding from a
different angle: the logical loader cost per row rises by about eight orders
of magnitude between normalized and native scale, because native scores
need polynomial degree around 30 instead of 1.

## 6. What would change these conclusions

- A data structure that makes a coherent record-and-score oracle cost O(1)
  logical gates with polylogarithmic QRAM, and a decoder that consumes the
  quantum state without readout.
- A score scale between normalized and native at which models keep their
  predictions (Gemma's sweep found none at 4,096 tokens) while M stays large.
- Logical Toffoli times within about three orders of magnitude of a classical
  scalar operation.

None of these is ruled out mathematically. None is supported by current
evidence.
