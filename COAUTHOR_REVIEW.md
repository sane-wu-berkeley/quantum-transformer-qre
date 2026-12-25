# Coauthor review for draft 4.1

[Read the manuscript](Quantum_Attention_Manuscript_v4.pdf) · [Research audit](FINAL_RESEARCH_AUDIT.md)

## Zitian Ni

1. **Table 13, Section 11.** Please provide the per-prompt agreement records,
   four weight sets or generation seeds, reference-token diagnostic, timing
   script and CPU measurements behind the reported 183.30 ms median. The
   four agreement counts are 54, 76, 87 and 98 out of 100. We can reproduce
   the budget arithmetic, including the 65,039 cutoff. We still need these
   files to reproduce the observations and intervals. If unavailable, I
   recommend removing the table and its empirical claims before submission.
2. Please check the projection's assumptions of 1,000 parallel devices and
   one microsecond per complete sample, including preparation and reset.
   Section 10 reports logical work. The separate physical-resource estimate
   remains outside this draft pending reconciliation with your ledger.

## Phillip Kerger

3. **Theorem 2 and Proposition 3.** Please check our attribution to He and Yu
   and the extent of the new claim. For Proposition 3, please check the
   packing and randomness arguments in Appendix F, including the threshold
   n₀ = max(6, 4(M+1)) and the zero-suffix case.
4. **Training and GPU evidence.** Please check Sections 4.1, 7 and 8 and
   Tables 7–9 against your [experiment archive](https://github.com/PhillipKerger/quantum-transformer-qre/tree/ee49364b1fc17de7203bb9aeb772f0a43b41887d).
   In particular, please confirm that the 435-draw Qwen row uses the stated
   targets and that we may cite this snapshot.
5. **Table 4.** The three-family comparison covers 64–1,024 tokens and
   three small models. Please assess whether the paper needs an independent
   replication. A wider head would require a new layout check.

## All authors

6. Review the title, abstract and scope. The lookup result depends on the
   circuit, access prices and requested output. The equal-memory results
   measure head error. Please flag language implying a wider claim.
7. Confirm author order, affiliations, contributions, funding, conflicts,
   data availability and disclosure requirements. Select a venue and
   verify theorem numbers and publication status of recent preprints.

The review branch is `phase15-v4`. Merging to `main` is a separate decision.
