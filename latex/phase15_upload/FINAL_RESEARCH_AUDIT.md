# Research audit for coauthor draft 4.1

25 December 2026 · [PDF](Quantum_Attention_Manuscript_v4.pdf) · [Review requests](COAUTHOR_REVIEW.md)

## Status

The draft is ready for coauthor review. Before submission, obtain the
logs for Table 13 or remove the empirical results that rely on them.
The proof of Proposition 3 and the attribution of Theorem 2 still need
independent review. The authors should confirm the venue and disclosure
details. Phase 16 has not started.

## Checks repeated for 4.1

- Recomputed the fixed bit charge of all 10,602 long-set configuration
  rows. Every charge matched the archived maximum. The analysis now sets
  the price without reading test prompts and stops on overflow.
- Verified 5,166 selected configurations against their budgets and all 16
  test scores per choice. Recomputed paired means and adjusted the archived
  p-values within each pair. Restricting free-key comparisons to the centered
  target changed no pass decisions. [Table by length](Phase15B/results/long_full/matched_cells.csv).
- Only 135 stored-key and 111 free-key settings admit all three families.
  The cache wins all 135 native settings. Second order passes both thresholds
  in 9 normalized settings, 46 amplified settings with stored keys and 27
  amplified settings with free keys. The precision extension and effect
  threshold were chosen after inspection. No new validation set was used.
- Rechecked the capture manifest, the interpolation and resource calculations,
  Proposition 3 constants, 37 stand-alone ledger checks and the free-QRAM
  crossover table. The manuscript separates the cost of a signal from
  that of a state preparation. The price threshold applies to the stated
  schedule and independent draws.
- The synthetic codec tests passed. Local NumPy emitted matrix-product
  warnings. All three second-order outputs were finite and agreed with
  an independent sum to less than 5 × 10⁻¹⁶ in maximum absolute error.
- Compiled the modular draft with Tectonic. The 33-page PDF has 56 references,
  13 numbered tables and five figures. The bibliography retains the earlier
  audit history below.
- The revision uses archived outputs. The full capture, model experiments,
  original p-value calculations and estimator benchmarks were not rerun.

## Original Phase 15 verification record

The sections below describe the original v4 checks at `fa0df1e`.
The revision above supersedes the earlier page count and comparisons
that included infeasible settings.

## 1. Correctness

### What was verified

| Claim area | How it was checked | Result |
|---|---|---|
| Phase 15B estimator and bit accounting | `Phase15B/src/test15b.py`: explicit Taylor formula vs codec/decoder at orders 1 and 2 and PCA full rank; bit counts by hand; scalar counts (139,360 full second order, 7,012 at rank 8) | all checks pass |
| Phase 15B analysis | re-ran `analyze15b.py` and `summarize15b.py` from the delivered raw files | identical `frontier_test.csv`, `paired_summary.csv`, `winners.csv`, `second_wins_summary.csv`, `best_within_kv.csv` |
| Activation capture | every attention kernel output recomputed in FP32 (relative deviation < 10⁻⁴); Phase 14 anchors re-identified by article and prefix hash; Phase 14 cross-check (OPT and SmolLM2 within 10⁻⁵, Pythia within 2 × 10⁻³) | pass |
| Resource ledger (v3 Tables 7–8, Sections 6–7, README headline) | `Phase15C/ledger_audit.py`: 39 independent recomputations from closed forms, estimator benchmark rerun, 35 unit tests | 39/39 agree; benchmark outputs identical; tests pass |
| Proposition 3 constants and Table 3 | `Phase15D/prop3_constants.py` | reproduces the 15A codec bits (59,666,816 / 53,817,856 / 30,422,016) and n₀ = 191,620 at width 64 |
| v4 interpolation checks and resource arithmetic | `paper/drafts/v4/verify.py` | 27 checks and two resource calculations pass |
| v4 build | pdfLaTeX twice in a clean copy | 41 pages, no undefined references or citations, no overfull boxes |

### Errors found and corrected during Phase 15

- My first-session count of 137,344 scalars for the full second-order cache
  was wrong; the correct figure is 139,360 (v3's 139,425 includes the key mean
  and the count). The crossover with a KV cache is n ≤ 1,088.
- Uniform grids above 10 bits were distorted by FP16 scales (24-bit error
  0.28); the codec now stores FP32 parameters for such grids and charges
  them.
- v3's "a ratio of 8.35 × 10⁻⁴ suffices" is now "at least 8.35 × 10⁻⁴" (the
  computed maximum is 8.345 × 10⁻⁴).
- v4 draft text said second-order moments "lose to every classical method we
  tried" at native scale; the mean-only baseline is worse than second order,
  the revised comparison uses only budgets where all three families fit.

### What the checks do not establish

- They confirm arithmetic and internal consistency, not the modelling
  choices in the quantum ledger: the price of a logical Toffoli against a
  classical scalar operation, the SelectSwap loader with a 512-qubit
  workspace, exact versus fixed-point amplitude amplification, the hidden
  constant in Eq. C.33 (set to one), and the Kerenidis–Landman–Prakash
  constant 36. Each can move headline numbers by orders of magnitude.
- Theorem 2 and Proposition 3 were not machine-checked.
- Nothing was run on quantum hardware. Every quantum number in v4 is a
  logical count, a classical simulation, or a projection.

## 2. Novelty and attribution

| Result | Status in v4 |
|---|---|
| Proposition 1 (running mean reproduces a normalized head to O(1/n)) | ours; elementary |
| Theorem 1 (fixed moments, linear vs quadratic) | ours; construction-based |
| Theorem 2 (continuous coordinates) | attribution paragraph says the lower-bound technique is He and Yu's (Theorems 10, 12) and states what is added; novelty is modest and v4 says so |
| Proposition 3 (single-cut bit lower bound, free keys) | supporting result; uses Kolmogorov–Tikhomirov metric entropy and Yao's principle, both cited |
| Equal-memory study (Section 6) | new empirical evidence |
| Query-room measurement and free-QRAM crossover (Section 10) | new analysis on standard tools |
| Loader and readout ledger | carried from earlier phases, now independently recomputed |
| Readout study (Section 11) | Zitian Ni's, unreplicated |
| Qwen and Gemma rows | Phillip Kerger's branch (classical GPU simulation, commit ee49364) |

The paper's contribution is the combination: a precise account of when this
quantum transformer design loses to classical approximation, with matched
classical baselines under three output contracts. No single theorem is a
major advance on its own, and v4 does not claim one.

## 3. References

56 entries. The 12 added in v4 were checked against publisher, DOI, PMLR or
arXiv pages (list in `Phase15D/README.md`). The 44 carried from v3 were
audited for v3 and the theorem-relevant ones re-opened in Phase 15A; I did
not re-open the rest. Several are 2026 preprints (He and Yu ×2, Chen et al.,
Huang, Li); theorem numbers quoted from them should be checked against the
PDFs before submission.

## 4. Reproducibility

- Phase 15B: code, 288 raw result files, analysis tables, figures and the
  capture manifest are in `Phase15B/`. Activation tensors (7.5 GB) are not
  included and must be regenerated with `capture15b.py` from Hugging Face
  weights and the hashed CNN/DailyMail test split.
- Phase 15C: pure Python except the score-range script.
- Phase 15D: LaTeX sources, figures and `verify.py` are in
  `paper/drafts/v4/`; TeX Live (pdfLaTeX) compiles it.
- The readout study cannot be reproduced from anything we hold.

## 5. Exploratory versus confirmatory

The Phase 15B precision extension (FP32 and 12–24-bit options, free-key
families) and the 0.1-decade practical threshold were added after seeing
first results. Configuration selection used only calibration prompts, so
test scores are out of sample, but the analysis was not pre-registered.
v4 says this in Section 12 and Appendix G.

## 6. What could still cause rejection

1. **Narrow case study.** The negative conclusions are for one design (Guo
   et al.'s quantum transformer with a global score normalization). A referee
   may call the normalized encoding a straw man. v4 answers this with the
   native-scale analysis, but the strongest quantum alternatives (a fused
   coherent oracle, a quantum consumer that avoids readout) are argued, not
   built.
2. **Small models.** The equal-memory and score-range measurements use
   125M–160M parameter models and n ≤ 1,024. Qwen and Gemma appear only in
   the carried-over prediction tables.
3. **Ledger modelling choices.** Price ratios and loader templates drive the
   resource conclusions; a referee from quantum compilation may contest them.
4. **The amplified regime is constructed.** The one place where higher-order
   moments win is a target no trained model uses. That is the honest result,
   but it weakens the link between Theorem 1 and practice.
5. **Proof risk.** If the Proposition 3 lower bound has a gap, the
   supporting result goes; the main conclusions do not depend on it.
6. **Unreplicated collaborator data** (above).
7. **Preprint dependence.** Several cited results are 2026 preprints.
8. **Length.** 41 pages with appendices; a short-format venue would need a
   substantial cut.

## 7. Deliverables

| Path | Content |
|---|---|
| `Phase15B/` | equal-memory study: code, raw results, analysis, figures, report (README) |
| `Phase15C/` | ledger audit, score ranges, sensitivity, crossover tables, report (README) |
| `Phase15D/` | revision report, response to 15A, constants script |
| `paper/drafts/v4/` | LaTeX sources and figures |
| `Quantum_Attention_Manuscript_v4.pdf` | compiled manuscript |
| `COAUTHOR_REVIEW.md` | decisions and inputs needed from Kerger and Ni |
| `FINAL_RESEARCH_AUDIT.md` | this file |

All earlier versions (v1–v3 drafts, Phase 9–14 files) are unchanged.

The repository copy is on the branch `phase15-v4` of the public GitHub
repository; merging into main is Sane's decision.
