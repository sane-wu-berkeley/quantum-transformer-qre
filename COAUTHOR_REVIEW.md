# Decisions and inputs needed from coauthors (Phase 15)

Prepared 25 December 2026 for Phillip Kerger and Zitian Ni. Nothing in
this list has been sent to anyone; Sane decides what to share and when.
Items are ordered by how strongly they block submission.

## For Zitian Ni

1. **Logs and replication files for the readout study (v3 Table 8; v4
   Section 11, Table 13) (blocks submission).** Manuscript v4 reports the two-stage readout study as an
   unreplicated collaborator result. Neither repository contains the
   per-prompt agreement records, the four Gaussian weight sets, the
   reference-token diagnostic or the CPU timing runs (median 183.30 ms on
   a Xeon Platinum 8573C). Phase 15C could check only the arithmetic: the
   projected times, the budgets m = ⌈36 ln 768 / δ²⌉ and the 65,039 budget all
   agree. Please supply the logs and the script so that the agreement counts
   (54, 76, 87, 98 of 100) and the intervals can be regenerated, or confirm
   that the study (v4 Table 13) should be removed.
2. **Hardware assumption in the projection.** The time formula assumes
   1,000 parallel devices and one microsecond per complete sample,
   including preparation and reset. v4 now says this favours the quantum
   side by several orders of magnitude. Please confirm the wording or give
   a source for a different per-sample time.
3. **Your independent ledger (docs/04_team_sync_brief.md, 28-item
   checklist).** The physical estimate in docs/05 was a first pass meant to
   be reconciled with your numbers (error rate, cycle time, factory model).
   v4 does not quote physical resources for that reason. Decide whether
   the reconciled physical estimate goes into v4 or a later paper.

## For Phillip Kerger

4. **Scope of Theorem 2 and Proposition 3 (blocks submission).** The
   Phase 15A referee report recommends an independent check of the lower
   bound in Proposition 3 (Section 5.4, proof in Appendix F) by a coauthor. v4 presents Theorem 2
   as an adaptation of He and Yu's Theorem 10 and Proposition 3 as a
   supporting result. Please confirm the attribution wording, and check that
   the explicit threshold n₀ = max(6, 4(M+1)) matches your reading of Step 1.
5. **Your Qwen and Gemma results in v4.** v4 integrates (a) the Qwen row of
   the K = 435 held-out table (Table 9), (b) the Qwen and Gemma rows of the
   frozen comparison and the continuation TV table (Tables 7 and 8, carried
   over from v3), and (c) the Gemma
   loader-cost observation in Phase 15C. It cites your branch at commit
   ee49364. Please confirm that these are the numbers you want quoted and
   that the branch can be made citable (the manuscript links to it).
6. **Training comparisons wording.** The v3 README asked you to review the
   wording of the training comparisons (v3 Sections 4 and 6; v4 Sections
   4.1, 7 and 8). This is still open.
7. **Phase 15B scope.** The equal-memory comparison covers Pythia-160M,
   OPT-125M and SmolLM2-135M at 64–1,024 tokens. Decide whether a
   Qwen or Gemma replication is needed before submission; the code
   (phase15b/src) runs unchanged on any Hugging Face causal model with an
   AttentionInterface.

## For all authors

8. **Central claim and title.** v4 is reframed around the question "Under
   what conditions does quantum attention lose its potential advantage to
   classical approximation?" Confirm the new title and abstract.
9. **Author order, affiliations, contributions, funding, competing
   interests, data availability and any AI-assistance disclosure.**
   Unchanged from v3 and still unconfirmed. Authorship was not changed.
10. **Target journal.** No journal format has been assumed. The reference
   list mixes refereed papers and 2026 preprints (He and Yu ×2, Chen et al.,
   Huang, Li, Song et al. as ICLR 2026). Decide which preprints are
   essential, and open each PDF before citing theorem numbers; the 15A
   report read some theorem statements through a text-extraction tool.
11. **Merging the branch.** The Phase 15 work is on the branch
    `phase15-v4` of sane-wu-berkeley/quantum-transformer-qre, which is a
    public repository. Merging into main is Sane's decision.
