# How many bits does centered attention need?

Phase 14 is a coauthor review package for the quantum attention paper. Start with main.pdf. It also compiles from main.tex on Overleaf with the results directory intact. The paper itself and its author order have not been changed.

- Page 2 audits Theorem 2 in Quantum_Attention_Manuscript_v3 against He and Yu, Theorems 10 and 12, and Barthelmé and Usevich, Theorem 6.2. It gives a derivation through the earlier methods. Do not claim the proof technique as new.
- Pages 3–6 give a candidate finite-message theorem. A single message covers a later query and H unknown tokens at a known final length. All keys stay available, and the last H values are given to the decoder. The gain and tolerance are public. The lower bound allows public coins, private coins, discontinuity and failure for individual inputs up to a fixed probability. We charge worst-case message length. The per-query guarantee does not require success for all queries on a shared draw. The result needs independent review for correctness and novelty.
- Pages 7–9 cover the algebraic examples, finite precision, simulated noise and real model activations. See protocol.md for the exploratory additions. Page 10 gives primary sources and replication notes.

## Reproduce offline

Run from this folder with Python 3.12 and NumPy (tested with 2.2.6). No network, checkpoints, training, or GPU needed. Keep Python assertions enabled. First verify the original archive if desired with shasum -a 256 -c SHA256SUMS. The regenerated PDF may have different metadata.

    python -W error analyze.py
    python -W error test_codec.py
    python -W error verify.py
    python plot.py
    tectonic main.tex

The CSVs and figure are already present. Regenerating the plot needs only the standard library. For a cached Tectonic installation the offline option is tectonic -C main.tex.

## Files and tests

- audit.tex, theory.tex, evidence.tex and records.tex are modular sections. main.tex defines their macros. The target is a centered, amplified head. The experiment's polynomial denominators, and the proof's exact denominator reconstructed from keys, are deliberately distinguished.
- analyze.py produces matrix.csv, witness.csv, weight_precision.csv, noise.csv, cut.csv, documents.csv and models.csv. Seeds 1403, 1404 and 1411 set the synthetic shuffles and noise, scalar values and article bootstrap. The shuffled examples pair each assignment with its negative and use the oddness of the value map. Noise draws condition on the positive sign. Prefix lengths and heads within one article are dependent.
- codec.py contains a bit-packed prefix message and an integer stream accumulator. Only the message or bounded integer registers are priced. These are logical bit counts. Python object overhead, read-only keys, a free public clock and scratch space are excluded. The stream uses an externally supplied ordered key list for centering at the end. Integer accumulation uses exact sums of products rounded once on insertion, with products and final evaluation implemented in double precision. The one-message code rejects widths over 50 bits per scalar in this implementation. The proofs assume unrestricted local computation.
- test_codec.py uses seed 1414. It writes codec.csv for 144 layouts, three suffix trials per layout and eight probes per trial. H=0 repeats the empty suffix. The 1,152 stream queries use the first trial per layout with shared prefixes. They are checks, not independent observations. The script also writes growth.csv for the axis construction. Finite tests use gain n^L and tolerance .05. Here R=20 n^L, outside the simplified R<=n^L sufficient condition with that same L. The explicit remainder bound 2 exp(2/n) / ((L+1)! n) is below .006 for these n>=64, L>=2. Together with the stated rounding terms this suffices. Equivalently one may use a higher fixed degree in the asymptotic theorem.
- verify.py tests report claims, the sign witnesses, the mean-only formula, scaling of the bit layout and the first-moment rounding shortcut against a separate explicit tensor contraction. These numerical checks cannot validate a universal lower bound.
- results/heads.csv.gz stores the raw diagnostic errors, one row per (model, doc, layer, head, n). The number in the mean column is the error when returning zero after centering. linear and quadratic use double precision. L8 and fixed8 are the two rules with first moments rounded to eight bits. Lscaled and scaled use 8 + log2(n) bits. L12/Q12, L16/Q16 and L20/Q20 use the indicated offset plus log2(n). Each uses a signed grid with step 4/2^bits. No second moment rounding is applied. Precision comparisons charge different total storage. In models.csv columns prefixed paired_L are the mean paired linear-minus-quadratic differences for the same rounded first matrix. Positive counts refer to documents. The intervals are marginal percentile intervals. Head numbering and layer numbering start at zero.
- results/cut.csv reports the maximum absolute error over six suffix and query combinations, followed by aggregation over 4,096 value triples. The adaptive_no_mean and adaptive_fixed_mean rows hold moment precision fixed at the adaptive allocation. The older drop_mean row holds the moments at eight bits. The scalar example uses a simple zero-inclusive grid with known bounded statistics. It is separate from the conservative midpoint code in codec.py.

## Optional full activation capture

Place Phase14 under the quantum-transformer-qre repository beside Phase11C and matched_comparison. The original Phase 11 assets are required and excluded here. From the repository root use the local Phase 11 environment with torch 2.7.1, transformers 4.51.3, pyarrow 19.0.1 and NumPy 2.2.6. The script checks the Phase 11 manifest and news prefix hashes and loads only local weights. It uses the Phase 11 intervention wrapper at native scale to obtain per-head activations. Layer outputs continue through the native computation. The separately normalized diagnostic never enters a subsequent layer.

    python Phase14/capture.py

Then repeat the offline commands. The three checkpoints are EleutherAI/pythia-160m, facebook/opt-125m and HuggingFaceTB/SmolLM2-135M. The 32 CNN/DailyMail documents reuse the original anchors. At lengths 64 and 128 we read the first 64 or 128 tokens of each existing 256-token window. Each model uses its own tokenizer. No independent validation set or downstream accuracy run is claimed. Source links, the full precision sweep and all per-head errors are included. The gzip timestamp can change across runs.

## Review questions

1. Can a prior width or streaming result recover the weighted bit count including the H-dependent term with freely accessible keys?
2. Check the cube construction and test-set counting in the randomized lower bound. The size of the test family is constant only when h, p, L and success probability are fixed.
3. Decide whether the extra precision helps under a total memory budget with the second moment stored explicitly. The current diagnostic cannot answer that question.
