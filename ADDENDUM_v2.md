# Addendum v2 to the confirmatory hypotheses (Appendix C of the arXiv version)

Written on 2026-12-10 and first committed at 14:41 US Eastern time (commit 1619e7e), to this repository before any of the results listed below was analysed. It makes the six hypotheses of Appendix C (H1–H6) precise where the paper left a choice open. It does not change any hypothesis.

## Results not analysed at the time of this commit

- The models DKT, SAKT, DTransformer, qDKT with knowledge-component back-off (qdktb) and CoKT (causal peer retrieval), on every arm.
- The benchmarks Junyi 2015 and Slepemapy.
- The cut-offs q = 0.5 and q = 0.9.
- The pure-global arm (pg70u) for the models above and for Best-LR+.
- Best-LR+ on ASSISTments 2012, Bridge to Algebra 2006 and XES3G5M.

Short smoke tests of the new models (one fold, a few epochs or steps) printed test AUCs. They were not used for any choice.

## Analysis code

The analyses use the scripts whose SHA-256 hashes were registered in Appendix C (first 16 hex digits there, in full here):

| Script | SHA-256 |
|---|---|
| `gt_analyze3.py` | `67b761f23e13ba78fcfe7eb28c1ae0e9d81db2fda60e153d48e16555dd5391e1` |
| `p1_rank_horizon.py` | `84a2acc37b45448fd8324b1fa44b8b21d821ecad3c65c62ce8db86cef5e305a8` |
| `school_summary.py` | `044fc9289ade2be782effdc765bb2a8133b00915c3fd28a96d1332739aeffa92` |

Changes made after this commit are limited to the following, and each is committed here before the results it touches are analysed:

1. Extending the lists of models, datasets and cut-offs.
2. Adding checks that stop the analysis when a model lacks an arm or a fold (the ranking script currently drops such a model silently).
3. Computing the paired intervals needed for H6.

## Model sets and missing cells

| Hypothesis | Models | Benchmarks | Arms |
|---|---|---|---|
| H1 | DKT, SAKT, DTransformer, qdktb, CoKT | ASSISTments 2017, NeurIPS 2020 tasks 3–4, ASSISTments 2009, EdNet, Algebra 2005 | S and PG at q = 0.7 |
| H2 | AKT, simpleKT, sparseKT, qDKT, DKT, SAKT, DTransformer, qdktb, the probe | Junyi 2015, Slepemapy | S and G at q = 0.7 |
| H3 | every model with both S−R and R−G available | all ten benchmarks | S, R, G at q = 0.7 |
| H4 | every model with S and G available | ASSISTments 2017, NeurIPS 2020 tasks 3–4 | S and G at q = 0.7 |
| H5 | every model with S and G available | ASSISTments 2017 (the other benchmarks are reported without a directional prediction) | S and G at q = 0.5, 0.6, 0.7, 0.8, 0.9 |
| H6 | Best-LR+ against qDKT, and against qdktb | NeurIPS 2020 tasks 3–4 | S and PG at q = 0.7 |

Cells that are not run are reported as missing, not imputed:
- CoKT and Best-LR+ on Junyi 2015 and Slepemapy.
- Any run that still fails after two retries.

## Statistical rules

- **H1–H4: intervals.** These use the paper's two-level bootstrap: test learners, with the same resample for every arm and model, and within each arm the training replicates.
- **Replicates.** S, G and R have three seeds for the original four sequence models. PG, the new models and the arms P, V, LP and RF have seed 0 only. Every contrast that involves PG or a new model therefore uses seed 0 on both sides. The number of replicates is stated in every table caption.
- **H3: majority.** "A majority" means more than half of the model–benchmark pairs for which both parts are available.
- **H5: windows.**
  - A window is the first seven days after a cut-off. It is used only if it contains at least 2,000 scored events from at least 50 test learners.
  - The pooled gap is the event-weighted mean over the windows that pass this rule, with a bootstrap stratified by cut-off.
  - The less-data / later-time decomposition is pooled over q = 0.6, 0.7 and 0.8 only, because R exists only there. For q = 0.5 and 0.9 only S−G is reported.
- **H6: flip criterion.**
  - For each model pair we compute the paired AUC difference on the folds common to both models.
  - Its 95% interval is the percentile interval of a learner bootstrap with B = 2,000, using the same resample under S and PG.
  - A pair counts as flipped only if the two differences have opposite signs and both intervals exclude zero. Pairs that do not meet this rule are reported as unchanged or tied.
- **First attempts.** For Junyi 2015, where most post-cut-off events are immediate repeats, the gap on first attempts is reported next to the registered all-event test as a secondary result.

## Reported alongside, without a directional prediction

- NeurIPS 2020 tasks 3–4 split at 2020-03-20 (UK school closures). The gaps, the Best-LR+ paired differences, the flips and Kendall τ are computed separately before and after that date. The q = 0.5 and q = 0.6 cut-offs, whose windows fall before that date, serve as replicates.
- S on all test events for the pyKT models, compared with the question-level AUCs published by pyKT.
