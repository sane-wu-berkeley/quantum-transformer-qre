# Phase 13 · How many moments does amplified attention need?

The paper insert is phase13_section.tex. It requires amsmath and amssymb. The standalone main.tex also includes evidence.tex and results/comparison.pdf. For use in Overleaf, upload the files with the results directory intact and select main.tex. If including just the proof in an existing paper, adapt theorem numbering and remove the two explicit page breaks as needed.

## Scope

The minimax claim concerns a fixed degree, known query, gain and scale, and only the mixed key–value moments through that degree as value information. The decoder can know the keys. It cannot reread the values. The lower bound does not cover arbitrary summaries of comparable size. It is a real-arithmetic result for a head with small scores. The general projected-normalization experiment uses the row bound, not the stronger global score hypothesis. No claim of priority, wall-clock speedup, or end-to-end quantum exclusion is made.

## Check the results offline

From this directory with Python 3.12, NumPy 2 and Matplotlib installed, run

    python analyze.py
    python test_cache.py
    python figures.py
    tectonic main.tex

The first two commands require only NumPy. The figure is included so the LaTeX can also compile directly. SHA256SUMS records the delivered files before regeneration. PDF metadata and platform rounding may change on rebuild.

- analyze.py regenerates the five CSV tables, checks the score and TV inequalities, tests 6,912 prefix/degree combinations and verifies signed finite differences for 21 pairs in 90-digit arithmetic. The gap_half column is the absolute unamplified output. Multiplication by the gain gives half the amplified separation. In witness.csv the dense and spike columns already include squared gain.
- cache.py and test_cache.py exercise direct moment contraction, a signed output formula using positive-degree terms, and eviction given the outgoing pair. This is a reference implementation. It assumes an externally known scaling and checks no logit guard beyond the denominator.
- data/kerger_metrics.csv and data/kerger_diagnostics.csv are aligned, small, mixed-precision training subsets from [Kerger's experiment](https://github.com/PhillipKerger/quantum-transformer-qre/tree/ee49364b1fc17de7203bb9aeb772f0a43b41887d/boundary_5090/results). Source files are metrics.csv and diagnostics.csv, filtered to SSgain, FFgain and R1center, all five lengths and exact, taylor and mean evaluation. Each length has three equal-sized training-seed groups. The diagnostic maximum is the maximum across seeds, and the gain is the mean effective gain including any prefix multiplier. Reanalysis uses stored scores summarized in those files. We did not retrain these models or measure quadratic accuracy on their checkpoints.
- results/probes.csv reports ceilings on mean absolute signed vector error divided rowwise by maximum value norm, treating zero-value rows as zero. The theoretical comparison holds other inputs fixed. In contrast the accuracy and TV columns are downstream predictions after full substitutions, with exact trained softmax as reference. No independence of heads is assumed.
- results/heads.csv aggregates the new final-position checks in data/*_rows.csv. Energy is the sum of squared projected scores. TV compares exact softmax and linear weights on identical inputs in double arithmetic. Layers and heads are zero-based.
- results/prediction.csv compares each alternative to the projected reference, pairing by article. Delta is alternative minus projected NLL in nats. The table in the paper reverses this sign for native inference to express the cost of rescaling. Marginal percentile intervals use 10,000 resamples of 32 documents, paired across methods within each checkpoint, RNG seed 1313. The earlier documents were reused and these intervals are descriptive. The numerical result depends on the frozen checkpoints and exact inputs.

## Recreate the three-model replay

Place Phase13 alongside Phase11C and matched_comparison in [the original repository](https://github.com/sane-wu-berkeley/quantum-transformer-qre/tree/8b0a54f8fb5fc9bdc14a8b057d9d30f715293925). Use the original cross-family assets, verified by the Phase 11 manifest, and the existing Phase 11 Python environment. Checkpoints and text are excluded from this archive. From the repository root run

    QC_NO_RPC=1 PYTHONDONTWRITEBYTECODE=1 pretrained_evaluation/.venv/bin/python Phase13/replay.py

This regenerates six data files. Then run the offline commands above. The 32 news IDs match the earlier cross-family anchors. This is a dense projected-score intervention on frozen Pythia-160M, OPT-125M and SmolLM2-135M. The native path is checked against the unmodified patched path before substitution. No prompts, target IDs, weights, GPU training or raw hidden states are required for the offline analysis.
