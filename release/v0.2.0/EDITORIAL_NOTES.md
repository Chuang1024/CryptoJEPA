# v4 editorial pass — response to independent review

An independent editor/referee read the near-final 39-page PDF and returned 8 must-fix and 7 nice-to-have items. This note records what was changed for v4 (commit `4234433`).

## Must-fix items

- **M1 (author/affiliation placeholders)** — Not resolvable without the author's input. The title footnote now only marks the affiliation/contact placeholder; the artifact URL moved out of the footnote to §1 and Appendix A. Flagged as a hard submission blocker in `README.md` and the final report.
- **M2 (artifact pointer)** — Updated §1, Appendix A, Appendix D.2, and the submission README: the Experiment 5 supplement and revision source are described as **arXiv ancillary files**; `v0.1.0` is scoped to Experiments 1–3, with revision artifacts intended for the next tagged release. The package is prepared as `CryptoJEPA_revision_artifacts.zip` for ancillary upload.
- **M3 (Appendix D.2 duplication)** — D.2 rewritten as "Extended limitations and threats to validity" with three focused paragraphs (model/data/targets; measurement/system; reporting/novelty/omitted diagnostics). Verbatim repeats of §9 and C.2 removed; only extended evidence and threats remain.
- **M4 (claim precision)** — Abstract now says "packs 32 action chunks in one ciphertext (one recorded and 31 perturbed in Experiment 3)". All "held-out validation" wording replaced with "validation"; "held-out" is reserved for nothing in the main text. Table 13 caption, §1, §4, §6, §8, §9, §10, §11 updated.
- **M5 (section openers)** — §4, §5, §6, §7 now open with claims:
  - §4: "A semi-honest server should learn nothing about the client's observations, actions, or latents beyond the declared leakage."
  - §5: "The 28-level CKKS budget, not the teacher's architecture, sets the model's size."
  - §6: "The deployed CryptoJEPA-Tiny graph fits in 28 CKKS levels because three choices are co-designed."
  - §7: "One encrypted context can serve up to 32 action chunks in a single packed predictor pass."
- **M6 (audit limits/currency)** — §2 now names the concrete limits (paywalled/unindexed/recent/non-English work; concurrent submissions), and all "should be repeated before publication" clauses were replaced with "current as of 15 December 2026; concurrent work may exist" (Appendix A, C/D, conclusion retained as "audit-qualified").
- **M7 (Table 5)** — The Packed \(B=32\) row was removed from Table 5 (it lives in Tables 6 and 14). The Exp. 1 client row is clearly labelled. OMP=8 is explained as the per-shard reference configuration used in Experiments 1 and 3, with OMP=16 (185.25 s) noted as a single-process measurement.
- **M8 (ending on a non-claim)** — The six-item non-claim sentence at the end of §8.5 was removed; the section now ends on the bounded reading ("the encrypted path is faithful and Tiny learns a transition; what this control does not isolate is the recorded action's contribution").

## Nice-to-have items

- **N1** — Accuracy decomposition table (Table 12) now cited from §6.5.
- **N2** — A one-line note at §8.4 records that Experiment 4 (multi-step rollout) is not run and the next experiment is Experiment 5.
- **N3** — Fig. 3 caption now says the teacher annotation gives the paired Δ CI; the figure's own outlier annotation remains (details also in the caption).
- **N4** — Appendix C retitled "FHE Operators, Training, and Data Details"; Appendix D remains "Experimental Protocols, Robustness, and Extended Limitations".
- **N5** — Not changed (the command block remains in Appendix A for reproducibility; provenance notes retained).
- **N6** — Intro now says "Fully homomorphic encryption (FHE), here in its leveled, non-bootstrapped CKKS form"; MSE and CI are expanded at first body use.
- **N7** — Table 1 caption now leads with the takeaway: "Only CryptoJEPA encrypts both JEPA components and the full computation; prior systems encrypt classifiers, parts of the pipeline, or non-visual dynamics."

## Additional v4 improvements
- Appendix B regrouped into B.1 Model, data, and teacher; B.2 FHE implementation and accuracy; B.3 Experiment details and cost; B.4 Security goals and leakage, with all tables kept in place (`[H]`).
- Moved-table references in §5/§7 now point to Appendix B.
- Appendix D.2 now aligns with the paper's "arXiv ancillary files" wording.

## Remaining blockers
1. Author affiliation and contact information (hard arXiv requirement; the author must supply).
2. Upload `CryptoJEPA_revision_artifacts.zip` as arXiv ancillary files (or push/tag a repository release), as described in the submission README.

No numeric claims or result values were changed in v4 apart from the precision qualifiers described above; all 49 references remain cited.
