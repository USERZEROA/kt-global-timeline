# Addendum v2.5

Written on 2026-12-13, after the push of Addendum v2.2 and before any v2 output was read. Committed in the push that also adds the input-manifest hash of section 1.6, step 6, of Addendum v2.2, and covered by the second receipt; commit IDs and times are in NOTES_2026-12-13.md, section 1. Section numbers refer to Addendum v2.2 unless stated.

The rules below come from the author's last two review rounds of Addendum v2.2 (rounds 31 and 32): items that were not written into Addendum v2.2 before its push. Each rule names its review item (round, reviewer role, item). Section 8.6 of Addendum v2.2 places registration items added after its push in Addendum v2.4. They are kept in this file instead, so that Addendum v2.4 holds only code and hashes, and they meet the same conditions. An item whose code is not committed with the manifest hash is labelled "registered by description; code committed after the first v2 reading" (Addendum v2.4, section 7).

No hypothesis, roster, statistic of H1–H6, value of section 8.7 or verdict rule changes. The rules add reported quantities, wording conditions, one check and one descriptive secondary analysis.

## 1. Reversals in secondary analysis 33

Review items r31 evalml-PC2 and r31 kt-PC1.

In the 3 × 3 table of secondary analysis 33, a cell in which a pair's interval class has opposite signs under S and under PG (A ahead under one protocol, B ahead under the other) also reports how many of its pairs have full-precision observed differences with the same opposite signs. Only those pairs are called reversed. The other pairs of the cell are reported as ties or as pairs whose point and interval disagree. The separability shares of secondary analysis 16, which the review calls S7, still count intervals. H6 and rule 15 already require the point and the interval to agree (section 4.5) and do not change.

Code: secondary analysis 33 (Addendum v2.4, section 7).

## 2. S−G in the negative control on a fixed population

Review item r31 evalml-PC1.

In parts (b) and (c) of secondary analysis 28 (ASSISTments 2017 and NeurIPS 2020 tasks 3–4, matched strata), the later-minus-earlier change of S−G and its coverage are reported next to that of R−G, with the same strata, weights and draws. A model with no matched support across the two periods is reported with a matched weight of zero, an estimate that is not estimable, and zero resamples (item E36 of the author's plan). This happens when each learner keeps at most one record per released item, as on NeurIPS 2020 tasks 3–4, where only the latest answer to each question is kept: no learner resample can then place a stratum of part (c) in both periods. The reading of R−G does not change.

Code: secondary analysis 28 (Addendum v2.4, section 7).

## 3. Max-T bounds with incomplete draws

Review item r31 stats-PC1.

When some draw numbers of the 32 max-T bounds of rule 3 lack a component (a NaN draw of one condition), the report gives the number of complete draw numbers and the critical value on them. It also gives a conservative version in which the maximum of every incomplete draw number is set to +∞. The joint sentence of rule 3 is written only if both versions pass. The H4 verdict and the per-model estimates do not change.

Code: `analysis/paired_boot.py`, `analysis/paired_v24.py` (choice B-8).

## 4. External replication sentence of X2

Review item r31 stats-PC2.

The report of X2 gives two counts side by side: the sources that pass the interval rule of Addendum v2.3 (paired lower end above zero) and the sources whose full-precision observed S−PG is positive. A sentence that calls the S−PG gap replicated on external sources requires both, source by source. The decision rule of X2 in the stamped Addendum v2.3 is unchanged.

Code: readings of X1–X8 (Addendum v2.4, section 7).

## 5. Failure of one cell's input in a registered run

Review item r31 stats-PC3.

If a check stops a registered run because of an input that affects one cell (a key, label or finiteness failure of one fold file), only the contrasts that depend on that cell are recorded as missing; the other contrasts of the run are computed with their original draw numbers. The whole run stops only when a shared reference key or the manifest fails, or when the run needs every required cell (the H6 runs, the H5 pooling runs and the other runs marked `stop` in `registration/v24_runs.tsv`). An independent replay must reproduce every estimate kept. This refines step 4 of section 9.1 and item 5 of section 9.6: the failed cell is still bound to the original manifest and treated as missing under sections 4.2 and 4.3.

Code: `analysis/run_registered.py` and the column `on_cell_failure` of `registration/v24_runs.tsv` (choice D-3).

## 6. Denominator of the positive control

Review item r31 stats-PC4.

The positive control of the audit (section 1.5) counts jobs, and classes each job independently of the pattern matcher: jobs that should have printed a test metric; jobs that the scheduler's exit state shows to have stopped before scoring; jobs whose state is unknown. A job missed because of its print format stays in the denominator. Appendix A reconciles the counts with 4,952 matched logs and 118 jobs that stopped before scoring, 5,070 in all.

Code: `checks/audit_reads.py` (choice D-14).

## 7. Full-path check of the restored prefixes of X3

Review item r31 redteam-PC3.

Before the manifest hash, the restored two-interaction prefixes of X3 are followed through the loading, batching, loss mask and validation path of DKT and SAKT, to confirm that the restored second answer enters the loss and the validation metric. A path that cannot be confirmed is reported as not verified. Where no answer is restored, the report states that equal results then follow from identical inputs. This is added to the checks of section 12; it does not change the registered version.

Code: `checks/c12_fit_inputs.py` and `checks/c12_scores.py --x3` (choice C-19). The first checks, per fold role, that the second answer of every restored two-position row of the loader caches lies inside the mask that the forward pass of each wrapper applies to loss and validation (`masks & smasks`). The second runs one training step of the DKT and SAKT wrappers on synthetic data that include restored two-position rows: in such a row only the restored second answer is a target inside the loss mask, its gradient is non-zero, and its key is scored in the validation fold. All six rows pass (Addendum v2.4, section 6).

## 8. Retuned AKT and simpleKT in the headline

Review items r32 evalml-PC1 and r32 kt-N1.

The headline may say that the S−G gap is not explained by the configuration shared across arms only if, on ASSISTments 2017 and on a majority of the benchmarks with retuned fits, the retuned S−G of both AKT and simpleKT has a lower end above zero. It may call the gap unchanged under retuning only if the interval of the change lies inside (−m, +m), m = 0.37 points. Otherwise the headline states that the models use fixed pyKT configurations and gives the retuned values. Retuned rows never enter the six-model median. Section 7 already forbids replacing a registered result by a retuned one; this rule adds the condition for the positive sentence.

Code: the retuned rows, the change interval and the sentence (Addendum v2.4, section 7).

## 9. Schools behind the first-week gap and the headline

Review item r32 redteam-PC4.

For the pooled first-week gap of H5 and the headline median S−G on ASSISTments 2017, the report gives the schools of each window and their shares of the scored events, a school-cluster bootstrap that is reported and not interpreted, and the four leave-one-school-out estimates. The text may call either result robust to removing any one school only if all four leave-one-out points and lower ends are above zero. When one school holds at least 50% of the events, its share is stated. The H5 verdict does not change.

Code: Addendum v2.4, section 7.

## 10. Cut-off sensitivity of the headline

Review item r32 evalml-N1.

Next to the headline, the report gives the minimum and maximum over cut-offs of the six-model median S−G, and Kendall's τ-b between the ranking of published models at each cut-off and the pooled ranking. This is a descriptive secondary analysis: it decides no hypothesis, title or reading rule. The protocol card keeps q = 0.7, the cut-off fixed in Addendum v2; it is not chosen from these results.

Code: registered by description; code committed after the first v2 reading (Addendum v2.4, section 7).
