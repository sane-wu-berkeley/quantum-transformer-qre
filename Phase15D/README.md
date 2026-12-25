# Manuscript revision record

## Coauthor draft 4.1

The current title is **Score normalization and the cost of quantum attention**.
The introduction distinguishes approximating a normalized decoder from
preserving a checkpoint's predictions. Table 4 counts only budgets that
admit all three families. Appendix G explains the fixed prices and the two
numerical error floors. Section 10 separates the one-signal bound from
the cost of a preparation and conditions all work comparisons on access
and unit prices.

The proof in Appendix F states how to handle a zero-length suffix and
uses the stated threshold on n. At width 64 and degree 3 the threshold is
191,620. The bit result therefore has limited use for the short windows
in the experiments. It remains a supporting proposition.
The full [audit](../FINAL_RESEARCH_AUDIT.md) distinguishes the latest checks
from the original runs. Table 13 still needs the collaborator's source logs.

## Archived v4 revision notes

The following records the earlier changes from v3 at commit `fa0df1e`,
including the earlier title and page count.

## What changed from v3

| Area | v3 | v4 |
|---|---|---|
| Title and question | "What survives score normalization in quantum attention?" | "When does quantum attention lose to classical approximation?", with the question stated in the first paragraph |
| Structure | three comparisons, then theory and experiments | three findings (normalization → approximability; information recovery → memory and precision; implementation → resource barriers) traced through the paper |
| Contributions | implicit | Table 1 separates our results from the established tools each relies on |
| Output contracts | described in prose | Section 2 defines state, vector and token contracts, each with its own baseline |
| Theorem 2 | presented as ours with He and Yu as precedent in related work | an attribution paragraph before the statement says the lower-bound technique is He and Yu's (Thms 10, 12) and states exactly what is added |
| Theorem 14.1 (Phase 14) | not in v3 | Proposition 3, a supporting result, with the full model in the statement, n₀ = max(6, 4(M+1)), C₂ explicit, a constants table and a scope paragraph; stated in Section 5.4 with Table 3; proof in Appendix F with Yao's principle stated |
| Equal-memory evidence | none ("whether a decoder should pay that cost depends…") | new Section 6 and Appendix G (Phase 15B) |
| Resource section | loader floor and its table | Section 10: loader table (Table 10) with an independent verification note, query-room measurement on real heads (Table 11, Section 10.1) and the free-QRAM crossover table (Table 12) |
| v3 Table 8 (readout study) | presented as the team's study | v4 Section 11, Table 13, labelled as a collaborator study that was not independently replicated; projection assumptions flagged as favourable to quantum |
| Qwen | absent from the K = 435 table (v3 Table 6) | Qwen row added to v4 Table 9 from Kerger's branch (classical GPU simulation) |
| Discussion | conclusion only | separate subsections for the answer, contradicting evidence, limitations, what would change the conclusion |
| References | 44 | 56; 12 added and checked against publisher or arXiv pages (below) |

## Response to the Phase 15A referee report

Item numbers follow Section 8 of the 15A report. Section, table and appendix numbers below are those of the compiled v4 PDF.

1. *Put the full model inside the theorem.* Done. Proposition 3's "Model"
   paragraph lists fixed message length from public parameters, free keys,
   suffix values given, per-input success α, oblivious inputs and free
   computation, and the statement refers to it.
2. *Explicit constants.* Done for n₀ and C₂. C₁ is given in closed form in
   terms of κ, Γ, S, J; κ and Γ are not estimated, and the text says so.
3. *Yao's principle.* Step 4 of Appendix F states it and says why it applies
   (inputs do not depend on the coins).
4. *S and J.* Specified (S = ⌈4/α⌉, J = ⌈(4/α + 2)M⌉) with the resulting
   loss; the certificate argument is mentioned as a remark.
5. *One definition of Z.* The proof uses Z = n⁻¹Σ e^{zᵢ} throughout.
6. *Redundant j = L term.* Kept for uniformity; the remark says it is
   identically zero under R ≤ n^L.
7. *H ≤ n/2.* Kept; the scope paragraph states the extension to
   H ≤ n − 2(M+1) and its weights.
8. *Justify the scale; O(1) bits at g = O(1).* The scope paragraph states the
   O(1) case. The new framing explains why the q·k/n scale is studied: it is
   the scale a cheap quantum encoding induces, not a scale trained models use
   (Table 11 shows how far native scores are from it).
9. *Quantify the constant.* Table 3 (codec bits vs W(R)) and the n₀ value at
   width 64 (191,620).
10. *"Free keys" and "single cut" in every sentence quoting (1).* Done in the
    statement and scope; Section 6 measures what free keys are worth.
11. *Cite metric entropy and Yao.* Kolmogorov and Tikhomirov (1959) and Yao
    (1977) are cited at the proof structure; the mean decomposition is
    presented as the problem-specific content.
12. *Independent coauthor check.* Requested in COAUTHOR_REVIEW.md, item 4.

Recommendation (option 1, supporting proposition) is followed. Option 2
(charging keys, growing widths, streaming) is not attempted.

## References added in v4 and how each was checked

| Key | Reference | Checked against |
|---|---|---|
| kt | Kolmogorov and Tikhomirov, Uspekhi Mat. Nauk 14(2):3–86 (1959) | Math-Net.ru record |
| yao | Yao, FOCS 1977, pp. 222–227 | researchr record |
| sanford | Sanford, Hsu and Telgarsky, NeurIPS 2023 | arXiv:2306.02896 and NeurIPS page |
| harisonak | Haris and Onak, COLT 2025, PMLR 291:2757–2785 | PMLR page; abstract checked for the Θ(nd), d = Ω(log n) claim |
| kivi | Liu et al., ICML 2024, PMLR 235:32332–32344 | PMLR page |
| streaming | Xiao et al., ICLR 2024 | arXiv:2309.17453 and ICLR page |
| qsvt | Gilyén, Su, Low and Wiebe, STOC 2019, doi 10.1145/3313276.3316366 | DOI record |
| babbush | Babbush et al., Phys. Rev. X 8, 041015 (2018) | Google Research publication page |
| grover | Grover and Rudolph, arXiv:quant-ph/0208112 (2002) | arXiv |
| montanaro | Montanaro, Proc. R. Soc. A (2015), doi 10.1098/rspa.2015.0301 | PMC record |
| aaronson | Aaronson, Nat. Phys. 11:291–293 (2015) | Nature page |
| litinski | Litinski, Quantum 3, 205 (2019) | Fermat's Library record of the Quantum paper; arXiv:1905.06903 |

The 44 v3 references were audited for v3 (`paper/drafts/v3/Attention_Reference_Audit.csv`)
and the theorem-relevant ones re-opened by the 15A report. I did not
re-open the remaining v3 entries in Phase 15.

## Checks run on v4

- `python verify.py` (27 interpolation checks and the resource arithmetic).
- `Phase15C/ledger_audit.py` (39 checks) and `Phase15D/prop3_constants.py`
  (Table 3 values; the code-bit column reproduces the 15A report exactly).
- pdfLaTeX twice, no undefined references or citations (see the build log
  summary in FINAL_RESEARCH_AUDIT.md).
