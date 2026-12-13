# Addendum v2.3

This is the English public version of the stamped Chinese original of Addendum v2.3. The original was stamped on the author's cluster on 2026-12-12 at 16:25:30 US Eastern time (file time of the read-only copy); its SHA-256 is `acb45a515bba318f712a647c11c46ef2dab24c11de3cf9275d61dc0323252d2b`. Where this translation and the stamped original differ, the stamped original prevails. The Chinese text is not reproduced here.

The original has two parts: Part A, the author's decisions, and Part B, the draft addendum attached unchanged. Where the two parts differ, Part A prevails. This version gives Part A in full and Part B with every rule that Part A replaced written as Part A decided it; draft wording that Part A superseded is not translated. Places where this was done are marked "(as decided in Part A)".

References of the form "v2.2 l.N" and "plan l.N" are line numbers of the working drafts of 2026-12-12 that the original cites; the plan is not public. In particular, rule 6 of v2.2's "Rules for the text" (cited in section 11.3) corresponds to section 6.7 and rule 7 of the pushed v2.2. Identifiers such as P1R…, E15 and M5 refer to items of the author's internal plan of record and are kept for traceability. Addendum v2.2, pushed together with this file, states in its sections 9.6 and 13 the points on which its own rules apply to the experiments registered here. Paths are given relative to the analysis kit; locations on the author's cluster are described, not named.

## 0 Composition and effect of this file

- This file has two parts:
  - Part A: the author's decisions (the full decision record of 2026-12-12);
  - Part B: the draft of this addendum, attached unchanged.
- Where the two parts differ, Part A prevails. For example, the hard upper limit of the freeze is 2027-01-31 23:59 US Eastern as in Part A, not "21 days before the deadline"; X1–X6 and X8 are among the conditions that trigger the freeze.
- The public English version ADDENDUM_v2_3 is pushed together with v2.2 and agrees with this file; the timing is that of the file time of this file on the author's cluster.
- The code stamped with this file is listed below. Each file was tested on synthetic fixtures or on split data; the test reports are in the implementation records.
- N7 (`p1x_select_valid.py` and `p1x_stage2_wq.sh`), N9 (`p1x_shadow_kit.py`) and N10 (`p1x_newexp.py` and the shared bootstrap module) were still being completed. They are stamped in the dated supplement v2.3b, before their first use. The first use of N7 is the selection after the first stage of X6 and X8. [Translator's note: the stamped original says v2.3b for all three. N7 was stamped in v2.3b; N9 and N10 were stamped in v2.3c, as section 3 of v2.3b states.]

| ID | File (in the development folder on the author's cluster; the two training wrappers are also installed in `ours/`) | SHA-256 |
|---|---|---|
| N1 | `splits/make_resalt_split.py` | `b13433f2718099603ee0c2c340e7a05b0e7fa2a1fcf2c9debadfab86ad9c2c60` |
| N2 | `splits/make_gt_fixedT.py` | `45c3b82cd1df660cb2deae2602e526a98e5b21718134c86d49f7a7d72ac2343c` |
| N3 | `splits/make_min2.py` | `64b43e99aeb61528379a50ba55902d8303df784fa727639e0bd1e211e660fbe4` |
| N4 | `splits/make_early_select.py` | `3f23db11a0b27b1aa927ce26e698e05565819b62d3d14b314a23a84f76dfc92d` |
| N5 | `ours/kt17_mkc.py` | `81e8b50ec846f35acb1e6adca169d15d0df366037a27ce4449f56cd12827b428` |
| N6 | `ours/kt17_tune_q.py` | `f1eb46ea4ed5ec5ccf0b4062d57501da3f622012db58db50c18424fc9ba41234` |
| N8 | `checks/n24_invariants.py` (v2.3, based on the v2.2 registered version `49a590c7…`) | `8015c5e5d7b562329a3eb47f741d59614606ba62e506470fb6fd9aa20a642f1e` |
| N11 | `p1n/p1x_queue.py` | `be83241331f5cd9ab17f6504391ff39c2c5759a209f25e0452159b15695ad785` |
| N12 | `p1n/p1x_add_config.py` | `1d1ff8e2a3c720fd58c540d2a52aa74eab0d8f0d7d8add5bd6f0cc8a340370e2` |
| Test | `checks/test_p1x_splits.py` | `bba7ae9de13376d10165993c0b1f3db0a31ad1015d0604b93be58306fb0f10b2` |
| Test | `checks/test_p1x_train.py` | `8d5159ba46738a037ba6a40d06d2971d919f3bef74bb7738f0b317d24247468e` |

## 0.1 Release order (G9)

1. This file is stamped and the stamp file is written.
2. The X5 smoke tests and the first stages of X6 and X8 need no new directory; they are released directly with `p1x_queue.py --release`.
3. For X1–X4, the preparation jobs (build, cache warm-up, n24 v2.3) are first submitted with `--prep` (held, chained with afterok). After every n24 check passes and the configurations and caches are ready, the tasks are released with `--release`.
4. The Best-LR+ CPU jobs of X1 are submitted with `--submit_cpu` when X1 is released.

---

# Part A: the author's decisions

## Decisions on the questions of section 14 of the draft (Addendum v2.3)

Decided by the author on 2026-12-12 at about 15:30 US Eastern (before the stamp), on the basis of three decisions the author made earlier that day: run every MUST and every SHOULD experiment; push v2.2 after a file-by-file check; the freeze is bound by no internal date, only by the submission deadline.

- Q1 X7: agreed. The 20 cells were completed on 2026-12-10; no new task is queued. The author only checks that the 40 prediction files exist and have normal sizes, without reading their content. The statements of v2.2 l.49, of plan items E15, P1R3-S2(d) and P1R4-S3(2)(a), and of the status table l.187 are changed as in section 9.3(4).
- Q2 Freeze:
  - (a) Hard upper limit: 2027-01-31 23:59 US Eastern, as unified by decision U19 below (as decided in Part A; section 0 states that the wording "21 days before the formal NeurIPS 2027 E&D submission deadline" is not used).
  - (b) X1–X6 and X8 are all among the trigger conditions of 11.1(a); the freeze waits for them to complete. They need only tens of GPU hours; the bottleneck is writing the code. The author has decided to run every SHOULD item, so these readings are to be evaluated as registered, not recorded as "not evaluated".
  - (c) Written into v2.3 and pushed together with v2.2. Section 11.1 of v2.3 replaces item 2 of v2.2 l.158.
- Q3: after the code and fixtures are written, their SHA-256 recorded on the author's cluster and stamped, v2.2 and v2.3 are pushed together. The new experiments aim at tier A of G2.
- Q4: the salts `p1x-rs-20261212-1`, `p1x-rs-20261212-2`, `p1x-rs-20261212-3` and `p1x-esel-20261212` are approved. They are not changed after the stamp.
- Q5:
  - The implementer first checks the definitions of section 6.1 against the clock table of plan item P1R7-MC2: ASSISTments 2017 uses startTime + timeTaken, Slepemapy uses inserted.
  - Where that table judges a clock "unknown", X4 is done only in the release-clock version, and this is stated.
  - The selection group keeps the learners' original development folds; it is not drawn separately with rng(13).
- Q6:
  - (a) After the expansion, SAKT numbers its positions by response and keeps the 200-entry position table.
  - (b) The all-event S AUC of the fused version is a descriptive column only, next to the M5 fidelity table, and changes no mark.
- Q7: agreed. The eight candidates include c8, and c8 is refitted too; fold 0 is reused; 48 tasks in all; the candidate number is the last tie-break rule.
- Q8: X8 is included, with the six-candidate grid of P1-22; `kt17_tune.py` is used unchanged.
- Q9: agreed. The output root is `ours_results/p1x/`; shadow kits are used; a p1x sub-manifest is written at the freeze.
- Q10: the paired bootstrap over the original folds is implemented once, in the registered analysis module, and shared.
- Q11: agreed. The folds of the held-out learners in PG follow the rng(13) rule of pg70u; Best-LR+ uses the pg70u command (48 GB, 8 cores, 1 hour).
- Q12: agreed. Rows with L = 2 are restored whether the truncation was caused by a time ≥ T or by a missing time, and the two causes are counted separately.
- Q13: before release the author checks whether an a5000_ram64 worker exists. If not, the Slepemapy tasks of X2 and X4 are labelled for the large cards (a6000, rtx_pro_6000).
- Q14: agreed; the three passages of the plan are changed as proposed.

## Decisions on the open items of the revised v2.2 draft (about 15:40 US Eastern, 2026-12-12)

- U6: m is the median of the pooled adjacent-rank AUC differences of the four shared benchmarks; ±1 point is a sensitivity analysis.
- U9:
  - The retuning grid of 13.1 follows X6 of v2.3 (the 8 candidates of P1R15-SC3, c8 included); v2.2 refers to v2.3 for it.
  - The salts follow Q4 of v2.3.
  - The definition of qdktb is checked against `ours/kt17_backoff.py` on the cluster (`1e6dc21e…`).
  - The small sparseKT search is kept (that is, X8).
- U17: agreed. The Best-LR+ selection is read by a script that prints only the `chosen` field of the summary JSON, and the reading is recorded in the read log.
- U18: agreed. The seed-0 inputs of reading rules (retuned qDKT/qdktb, the first-week Best-LR+ G, the conditional refits, section 13.4 of v2.2, the small sparseKT search) all hold the freeze, consistent with Q2(b) of v2.3.
- U19, unified with Q2(a) of v2.3: the hard upper limit of the freeze is 2027-01-31 23:59 US Eastern (the fallback time of section 5 of v2.2 is that date). Section 11.1 of v2.3 uses the same date and no longer says "21 days before the deadline".
- U20: agreed. School and class clusters are both interpreted with at least 10 clusters, with at least 30 as a sensitivity.
- U21: agreed. Before the freeze, historical files are checked only by their array header; finite values are checked after the manifest hash and before any statistic is computed.
- U22: runs D and E keep B = 500.
- U23: agreed. Max-T one-sided simultaneous bounds on the shared draws.
- U24: agreed.
- U25: the blind key and label check is carried out as in plan items P1R4-S2 and P1R8-MC1 (`checks/blind_keys.py` reads only rows 0, 1 and 3); this replaces the author's earlier decision of 2026-12-11 01:25.
- U2, U3 (sealing, positive control): the pre-push agent writes the scripts and tests them on v1 or on fixtures; the author reviews them and then runs them.
- U4, U5, U7, U11–U13, U15: done by the pre-push agent using only test files, split metadata and code, without reading the content of any v2 output.

## Decisions after the delivery of N5 and N6 (about 16:05 US Eastern)

- N5 (`kt17_mkc.py`, `81e8b50e…`) and N6 (`kt17_tune_q.py`, `f1eb46ea…`), with the test `checks/test_p1x_train.py` (`8d5159ba…`): all 9 numbered tests and 5 additional checks PASS. Only synthetic data were used; one short A5000 job was the only GPU use.
- `--prior none` is added to the smoke command of 7.2. In the implementation the prior already defaults to none with `--kc_expand` or `--no_test`; the addition only makes the text agree.
- A valid candidate of N7 must meet two conditions: its validation record exists and passes the checks, and its task is in `wq/done`. The agent implementing N7 was told to add two fixtures.
- The prediction file names of X5 are the same as in the first-concept pipeline and are told apart only by the output root `ours_results/p1x/mkc/gt`. N9 and N10 take files by directory and manifest, never by file name. The agents implementing N9 and N10 were told.
- Before the stamp, the two new files are copied into `ours/` (the originals are not changed), and their hashes are written into the final v2.3.
- Memory estimate of X5: two tasks per A5000 are possible, MEM about 4–5 GB, to be confirmed by the smoke tests.

## Decisions after the delivery of N1–N4, N8 and N12 (about 16:15 US Eastern)

- All tests PASS. Regression of N8: on every existing arm of the ten benchmarks, the outputs of v2.3 and v2.2 are byte-identical (978 verdicts). Hashes from the implementation report: N1 `b13433f2…`, N2 `45c3b82c…`, N3 `64b43e99…`, N4 `3f23db11…`, N8 `8015c5e5…`, N12 `1d1ff8e2…`, test `bba7ae9d…`.
- The new directory `<ds>_selcommon` is approved. It holds the shared test file, `sel_keys.csv` and `sel_info.json`, and both arms point to it by symbolic links. The directory list of G3 adds it in the final v2.3.
- The order of the exclusion reasons is approved: time unknown → presentation outside the window → feedback exactly at T1 → feedback after T1 → predecessor not available in time. "Feedback ≥ T1" is split into two classes; the count identity is: selected plus the count of each reason equals the total number of candidates.
- Build conventions confirmed:
  - every generator runs from the kit root and writes source paths relative to `ours_data/<ds>`;
  - the re-split datasets are named `nips_task34_rs{k}` and use the salt `p1x-rs-20261212-{k}`;
  - the links `ours_data/nips_task34_rs{k}` are created before N2 runs.
- The test files are not merged: the test files of the three agents (`test_p1x_splits.py`, `test_p1x_train.py`, `test_p1x_analysis.py`) are all listed in the code table of v2.3, and the public repository gives one entry point that runs them. [Translator's note: the stamped original says so; the code table of section 0 lists `test_p1x_splits.py` and `test_p1x_train.py`, and `test_p1x_analysis.py` is listed in Addenda v2.3b and v2.3c.]
- The `inserted` field of Slepemapy is recorded only to the second and is converted by pyKT in the local time zone of the preprocessing machine (daylight saving included). This is written as a qualification into the clock note of P1R7-MC2, and it affects the release-clock and the feedback-clock versions alike.
- Disclosure: an implementing agent once ran a full-size trial split on the real NeurIPS 2020 tasks 3–4, ASSISTments 2017 and Slepemapy data with an unregistered salt. It read only split data, trained nothing, read no prediction, and deleted the output after the run. The final v2.3 states this.

---

# Part B: the draft addendum (attached unchanged in the original; given here with Part A's rules where they differ)

## Draft header

This addendum registers eight new experiments or inputs (X1–X8) and states the freeze rule and the school-cluster threshold of the author's decisions of 2026-12-12 (section 11).

After review by the author, the Chinese final text is stamped on the author's cluster, and its time and SHA-256 are recorded. The public version is written in English as `ADDENDUM_v2_3.md`.

Before the stamp: none of the splits described here may be generated; no task may be written into `wq/todo` or `wq/staging_r1`; no new code may run on real data.

## 0 Findings first (for the author)

1. **The 20 cells of X7 (CoKT under G at the H5 cut-offs of ASSISTments 2017) have already run; no new job is needed.**
   - `p1n/queue_h5_cokt.py` was written on 2026-12-10 at 19:16:48 US Eastern, SHA-256 `82a34d55…`. With `0029_p1n_cokt_<ds>_gt70_f<f>` as template, it generates 5 main benchmarks × q = 0.5/0.6/0.8/0.9 × 5 folds, 100 tasks in all, prefix 0099.
   - The release log of 2026-12-10 records the release at 19:42 US Eastern: "p1 H5 cut-offs for CoKT, 5 main benchmarks, lowest-priority reserve 0099".
   - All 100 task files are in `wq/done/pair/`; there is no CoKT task in `failed`. Workers v5 to v7.2 move a task to done under the same condition: exit code 0 and no Traceback or OutOfMemoryError in the log.
   - The 20 logs of ASSISTments 2017 were last modified between 20:58 and 21:28 US Eastern on 2026-12-10. The three spot-checked ran on A5000 cards, 23–26 minutes each.
   - Therefore the author's decision of 2026-12-12 to "run the 20 again" becomes "verify the existing 20". Plan items E15, P1R3-S2(d) and P1R4-S3(2)(a) assume that the CoKT cut-offs did not run; that premise no longer holds; v2.2 l.49 needs one added sentence (section 9). Whether the prediction files are complete can be checked only by the author under the blind permissions; the drafter did not list `ours_results/`.
2. **X6 (P1R3-S6: retuning qDKT/qdktb on NeurIPS 2020 tasks 3–4) was never queued.**
   - In none of the state directories of the queue, nor in staging, does any CMD line on qDKT, qdktb or sparseKT carry `--lr`, `--dropout` or `--emb`. `kt17_tune.py` was used only on AKT (406 task files) and simpleKT (408), including the tuning and replication runs of another study.
   - Plan l.84 says "to be queued", which is true; l.353 says "queued" (l.363 of the 14:40 version), which is not.
   - v2.2 has no reading for this item. P1R15-SC3 of a review round entered the plan today at 14:40 and fixed the candidate list.
   - The existing `kt17_tune.py` cannot do this retuning: qDKT takes no `--dropout`, there is no `--emb_size`, and qdktb is not included. A new wrapper is needed (section 8).
3. **The predictions of the new experiments must be isolated from the registered inputs.**
   - Example: if the pg70u predictions of Junyi 2015 and Slepemapy were written into `ours_results/gt/plugin_pred/`, the registered runs A and C (with `EXTRA_DS=junyi2015,slepemapy` set) would read them as the pgu/pg arm.
   - The intervals of v2.1 share one random stream (which is why v2.2 l.99 requires EXTRA_MODELS in a fixed order), so reading one more model–arm could change the draws used by the registered intervals.
   - All outputs of this addendum are therefore written to `ours_results/p1x/<item>/`. Where a registered script is needed, it is run unchanged on a shadow kit (G3).
4. **Measured run times are far below the plan's estimates.**
   - Wall-clock times from the first and last lines of the logs of completed tasks of the same kind (lines containing AUC removed first): this addendum has about 250 GPU fits, about 42–56 GPU hours in all, against the plan's estimate of about 140–580.
   - The 30 Best-LR+ CPU fits take about 2 job hours.
   - The bottleneck is writing code and fixtures, not compute.
5. **The decision cells of this study appear to be complete.**
   - At 15:11 US Eastern, `wq/todo` was empty and `running` held only replication fill-in tasks. The spot-checked five folds of the ASSISTments 2017 DTransformer pg70u and the four H5 cut-offs were in done.
   - Consequence noted by the drafter: under the author's trigger rule the freeze would occur as soon as v2.2 was pushed, so X1–X6 and X8 would complete after the freeze (tier B of G2). Part A (Q2(b)) makes X1–X6 and X8 hold the freeze, so this consequence does not arise (as decided in Part A).
6. **The base of n24.** The cluster copy `p1n/n24_invariants.py` (`7939752d…`) is an old version. The version registered with v2.2 (`49a590c7…`, the repository's `checks/n24_invariants.py`) is in the v2.2 test folder of the cluster. The extensions of this addendum are based on the latter.
7. **Plan line numbers.** While this was drafted, the plan gained a review round at 14:40 (824 lines). Below, "l.x (l.y of the 14:40 version)" is written.

## 1 What was read for this addendum

**Local files**
- Two versions of the plan: the 782-line version before 14:37 and the 824-line version of 14:40.
- The status table of this study (up to l.187).
- The author's triage table (not public).
- ADDENDUM_v2.md, ADDENDUM_v2_1.md and ADDENDUM_v2_2.md in the staging repository. v2.2 was not committed: it was untracked in git, and the last commit was abdb33e.
- `checks/n24_invariants.py`; `splits/*.py`; the hashes of `scripts/*.sh`.
- The code of `analysis/p1_rank_horizon.py` that reads files and takes T.
- The lines of `models/kt17_cokt.py` that define the output file names.
- The registration addenda of two other studies (format only).

**On the author's cluster (read only)**
- Code:
  - in `ours/` and `p1n/`: kt17_tune, kt17_more, kt17_backoff, kt17_plugin (arguments and model sections);
  - queue_h5_cokt, queue_h5_cutoffs, p122_select, p122_stage2_wq, prep_pg70u, submit_extra_arms, p1_queue_missing, p1_keeper, warm_cache (headers);
  - the hashes of the n24 copies.
- pyKT code: `dkt.py`, `sakt.py`, `utils.ut_mask`, train_test_split and KFold_split in `split_datasets_que.py` and `split_datasets.py`, `que_data_loader.py`, and the time fields of each preprocessing script.
- The relevant entries of `configs/data_config.json` (configuration, not data).
- Directory and file names of `pykt-toolkit/data` and `ours_data`. No file content was read, gt_info.json included.
- The task files in the queue state directories, shown only after `grep -vi auc`.
- The versions of the queue worker's batch script.
- The release log of 2026-12-10, after `grep -vi auc`.
- Logs of selected tasks: only file times, and the first and last lines after removing AUC lines. What remains is only the start-time line and the "finished rc=" line.
- The Elapsed, MaxRSS and SubmitLine fields of the scheduler records of the Best-LR+ and n24 jobs.

**Not opened**
- `results/`, `ours_results/` (not even listed), `sealed/`, `truth_*.json`, the result read log, the test-set read log, and any file of another study.
- No prediction value, test or validation metric, or split-metadata content was read. The output of this session contains no AUC value.

## 2 General rules (G1–G10, for X1–X8)

**G1 Role.**
- X1–X6 and X8 are secondary or robustness analyses. They change no definition, roster or decision of H1–H6, and enter no conjunction or denominator.
- X7 is the decision cells of CoKT in the H5 roster of v2.2 l.49. This addendum registers only their verification and, if needed, their rerun.
- Each section ends with what the item may and may not be used for.

**G2 Registration tiers (after P1R4-S19(3)(4)(5)).**
- (A) **Registered secondary analysis.** Condition: the stamp of this addendum, and the public commit of the item's code, fixtures and SHA-256, all precede the commit of the V2_FREEZE manifest hash; every prediction the item needs is in the V2_FREEZE manifest (the p1x sub-manifest of G8 included). Reported with the registered reading and labelled "registered secondary analysis".
- (B) **Registered by description, completed after the freeze.** Condition: the stamp precedes the manifest hash, but the code or the fits come after it. Computed with the same reading, labelled "design registered in advance, completed after the freeze", and reported as an exploratory result.
- (C) Everything else: exploratory.
- No tier enters the verdicts of H1–H6 (X7 excepted).

**G3 Output isolation.**
- **Training outputs** are always written to `ours_results/p1x/<item>/...` under the kit root; Best-LR+ writes to `../ours_results/p1x/<item>/gt_bestlr`.
- Nothing is written into `ours_results/{strict,gt,gt_bestlr,plugin,p1n}`; these are the directories that the registered runs and the freeze manifest read.
- The only exception is a rerun of X7 (if needed): those runs are registered cells themselves and write back to their original directory.
- **New split directories** must not share a name with any "benchmark name + arm suffix" that the registered scripts read. The names are:
  - `nips_task34_rs{1,2,3}` (new benchmark names);
  - `{assist2017,nips_task34}_{gt70m2,pg70um2}`;
  - `{assist2017,slepemapy}_{selrl70,selpg50}`;
  - `<ds>_selcommon` (added by Part A).
- `junyi2015_pg70u` and `slepemapy_pg70u` have the same suffix as registered arms. The registered runs read only predictions, and the predictions of these two arms are not in the gt directory, so they are not affected.
- **Registered scripts** (`p1_rank_horizon.py`, `gt_analyze3.py`, `pykt_fidelity.py`) are run unchanged, with unchanged hashes, on a shadow kit (N9):
  - the shadow kit uses symbolic links to place the needed files of the freeze manifest and the new outputs at the paths the scripts expect;
  - when files are read, the SHA-256 of each link target is checked against the manifest.
- **Generators** do only three things and change no existing directory or entry:
  - write new directories under `pykt-toolkit/data`;
  - add new entries to `configs/data_config.json`, after backing it up as `data_config.json.bak_before_p1x`;
  - add symbolic links under `ours_data`.

**G4 Blinding.**
- Every file produced by this addendum (logs, `plugin_*.json`, `*_summary.json`, prediction `.npy`) is a v2 output in the sense of P1R4-M1c(1).
- Monitoring looks only at scheduler states, exit codes, the existence and size of files, and Traceback/OOM lines. Lines containing AUC are removed before a log is shown (P1R3-M1c(2)).
- Only two kinds of access are permitted, and each is recorded in the test-set read log:
  - (a) the selection scripts of X6 and X8, which read only validation records or validation predictions and no test quantity;
  - (b) the key and label check, which reads only the row/pos/label columns (P1R4-S2).
- Everything else waits until the corresponding manifest hash has been committed (G8).
- Smoke tests and memory measurements use only the `--no_test` switch of the new wrappers. The existing wrappers are not smoke-tested.

**G5 Failures and retries (P1R3-S2).**
- A run fails only on criteria that do not depend on its results: non-zero exit, a missing or truncated prediction file, a prediction containing NaN or inf, a failed key or label check, a NaN training loss.
- A retry keeps data, seed and hyperparameters; only the hardware or EVAL_BS may change.
- Out-of-memory errors on the card, host memory exhaustion (rc 137 or Killed), preemption and node failures are reassigned by the worker and do not count as one of the two retries.
- A cell that fails twice is missing, recorded with the error lines only.

**G6 Recipes and seeds.**
- The frozen recipes of each wrapper are kept: `--prior none --epochs 200`, patience 5, batch 64, early stopping on each arm's own validation fold.
- "Seed 0" is the wrappers' default `--seed 42`; the file name has no `_s` suffix, as for the registered cells.
- Best-LR+ uses `TS_SHIFT=3` and `--kinds test`; the decay setting and C are chosen on each arm's validation folds (`kt25_bestlrplus.py` unchanged).

**G7 Card types and prefixes.**
- DTransformer, and qDKT/qdktb on algebra2005 and bridge2algebra2006, never run on A5000 cards. This addendum has no such task.
- When two tasks share one A5000, their declared MEM must sum to less than 24 GB.
- Tasks on Junyi 2015 and Slepemapy go only to workers with at least 64 GB of host memory: `GPUS=rtx_pro_6000_ram64,a6000_ram64,a5000_ram64`, `RAM=48`.
- Prefixes: 0037 for the inputs of reading rules (X6, X8) and the X5 smoke tests; 0038 for the new experiments (X1–X5). Both come after the decision cells of this study (0028–0036) and before the replication fill-in tasks (0095–0099). A rerun of X7, if needed, uses the decision-cell prefix 0028.
- Every task name starts with `p1x_`, so that M13(b) can summarise them from the scheduler records.

**G8 Relation to the freeze (as decided in Part A).**
- Under decision Q2(b), X1–X6 and X8 hold V2_FREEZE (section 11.1).
- At V2_FREEZE the manifest job also writes a p1x sub-manifest: the SHA-256, size and mtime of every file under `ours_results/p1x/` that has been written and has a validity attestation. Its hash is given in the same commit as the main manifest.
- Fits that complete only after the freeze get a separate "post-freeze manifest", whose hash is committed before the first reading; their results are labelled "completed after the freeze" (P1R4-S19(5)).

**G9 The overall gate before training (for every item).**
1. This addendum has been stamped.
2. The item's new code and fixtures have been committed, all fixtures pass, and the SHA-256 values are written into the final text of this addendum.
3. All n24 checks of the new splits PASS (only the check results are printed).
4. The caches have been warmed (`ours/warm_cache.py`).
5. Task files are first written to `wq/staging_r1/p1x/` and moved into `wq/todo/` only after the author has checked them.

If any step fails, the item does not start; the fix is committed and the step is repeated.

**G10 Common parts of the analysis.**
- The H6 statistics of X1 and X6 keep the learner bootstrap of `p1_rank_horizon.py`.
- X2–X5 use a paired bootstrap of "shared learners + original folds drawn with replacement":
  - in each draw, both arms and all models share one set of test-learner multiplicities and one set of multiplicities of the five original fold indices;
  - the statistic is the mean of the per-fold AUC differences weighted by the fold multiplicities (five folds equally weighted).
- This is the same function that P1R7-MC1, P1R9-MC2 and P1R12-MC1 require, and it is implemented only once (N10).
- Verdicts use full precision. NaN draws are dropped under the rule of v2.2, and their number is reported.
- Support threshold of every reading: both classes in every fold; after de-duplication at least 2,000 events and 50 learners.

## 3 X1 = P1R11-S1: three re-splits of the learners of NeurIPS 2020 tasks 3–4 (originally l.564–565; l.574–575 of the 14:40 version)

### 3.1 Design
- **Benchmark and T.** NeurIPS 2020 tasks 3–4 (pyKT's `nips_task34`), q = 0.7. T is taken from the original `nips_task34_gt70/gt_info.json` (recorded under M6 as 2020-01-31); the quantile is not recomputed.
- **Salts.** `p1x-rs-20261212-1`, `p1x-rs-20261212-2`, `p1x-rs-20261212-3`, for k = 1, 2, 3.
- **Learner pool.** Every learner in `nips_task34/train_valid_quelevel.csv` and `test_quelevel.csv`, one row per learner with the complete sequence, pyKT's id mapping kept. It is asserted that the uids of the two tables are disjoint.
- **Held out.** n_test equals the number of learners in the original `test_quelevel.csv`. Learners are sorted by the hexadecimal SHA-256(f"{salt}|heldout|{uid}") in ascending order; the first n_test are held out and the rest are development learners. The uid is the string of the uid column of the question-level CSV as it is.
- **Folds.** Development learners are sorted by SHA-256(f"{salt}|fold|{uid}") in ascending order and assigned in turn to folds 0–4 with the block sizes of pyKT's `KFold_split` (the first N_dev mod 5 folds get one learner more).
- **Rows.** pyKT's `generate_sequences` (min_seq_len 3, maxlen 200, pad −1) and `generate_window_sequences` are called unchanged.
  - Development learners are written to `train_valid_quelevel.csv` and `train_valid_sequences_quelevel.csv`;
  - held-out learners to `test_quelevel.csv`, `test_sequences_quelevel.csv` and `test_window_sequences_quelevel.csv`, with fold = −1;
  - row order: development learners in the order of the fold hash, held-out learners in the order of the held-out hash.
- **G (fixed T).** `nips_task34_rs{k}_gt70` uses the row-cutting rule of `make_gt.py`, but with the original T, not recomputed from the new development events.
  - gt_info.json records `T_mode: fixed`, the source of T, and the realised quantile of T among the new development events (the share of events with a time < T).
  - G is only an input of PG and is not trained.
- **PG.** `nips_task34_rs{k}_pg70u` is generated by `make_pg_learner_folds.py` unchanged:
  - it reads the T written in the previous step;
  - the pre-T prefixes of held-out learners with L ≥ 3 enter the training data;
  - each held-out learner is assigned to one fold, drawn with rng(13) after sorting the uids, as in the pg70u rule.
- **Report.** For each re-split:
  - the number of held-out learners, of scored events and of learners with scored events;
  - the overlap with the original held-out set, and between the three re-splits;
  - the realised quantile of T.

### 3.2 Models, folds, seeds and jobs
- **base qDKT.** EST=40, MEM=12.
  ```
  kt17_plugin.py ../pykt-toolkit <ds> qdkt <f> --prior none --epochs 200 --save_pred --out <kit>/ours_results/p1x/rs/gt
  ```
- **qdktb.** EST=25, MEM=6.
  ```
  kt17_backoff.py ../pykt-toolkit <ds> qdktb <f> --prior none --epochs 200 --save_pred --out <kit>/ours_results/p1x/rs/gt
  ```
- **GPU tasks.** <ds> ∈ {`nips_task34_rs{k}`, `nips_task34_rs{k}_pg70u`}, f = 0–4, seed 0.
  - 3×2×2×5 = 60 in all.
  - `GPUS=rtx_pro_6000,a6000,a5000`: NeurIPS 2020 tasks 3–4 has only 948 items, so A5000 cards can be used, two tasks per card.
  - Prefix 0038, task names `p1x_rs{k}[_pg70u]_{qdkt|qdktb}_f{f}`.
- **Best-LR+.** 30 CPU jobs, released by `cpu_release_once.sh`. The command is the same as that of the Best-LR+ jobs of M6 (scheduler record), except for the dataset name, the job name and the output directory (the pg70u jobs used the same command with a 4-hour limit):
  ```
  sbatch --parsable --hold --job-name=p1x_blr_rs{k}[_pg70u]_f{f} --time=1:00:00 --cpus-per-task=8 --mem=48G --export=ALL,TS_SHIFT=3 ours_cpu.sbatch kt25_bestlrplus.py ../ours_data <ds> --folds <f> --kinds test --out ../ours_results/p1x/rs/gt_bestlr
  ```
- **Measured on tasks of the same kind.**
  - NeurIPS 2020 tasks 3–4 qDKT pg70u: 1 min 48 s – 2 min 14 s.
  - qdktb: pg70u 1 min 35 s – 2 min 07 s, S 2 min 13 s – 2 min 37 s.
  - Best-LR+ on NeurIPS 2020 tasks 3–4: pg70u 3 min 38 s; gt50 and gt60 1 min 56 s – 2 min 37 s (8 cores, MaxRSS below 1 GB).
- **Estimate.** GPU ≤ 3 hours, CPU ≤ 16 core hours; the plan estimated 40–180 GPU hours and 32–128 CPU hours.
- **Build.**
  - 3 CPU jobs, one per salt, each doing in turn: split → G → PG → configuration → ours_data links; each ≤ 30 minutes, 24 GB.
  - 6 directories are warmed (rs{k} and rs{k}_pg70u). gt70 is not trained and not warmed.

### 3.3 Checks before training (resalt mode of n24 v2.3; training starts only if all PASS)
1. **Pool split.** Held out ∪ development = the original pool, disjoint; the number held out = the original n_test.
2. **Membership and folds.** The held-out set equals the first n_test recomputed independently from the salt; the folds equal an independent recomputation; fold sizes follow the KFold rule.
3. **Completeness.** Each learner's rows, concatenated in order, equal that learner's complete sequence in the pool. Tail segments shorter than 3 positions that pyKT drops are counted and reported.
4. **Existing checks run as before.** With rs{k} as the source:
   - std: uid_disjoint, fold_per_uid;
   - gt70: gt_times, gt_max_prefix;
   - pg70u: pg_train_part_equals_gt, pg_test_pre_T, fold_per_uid, gt_times, test_identical.
5. **T_fixed (replaces T_recomputed).** The T recorded for gt70 and pg70u equals the T of the original `nips_task34_gt70` exactly; the realised quantile is reported as well.
6. **keys_aligned** is computed with the fixed T.
7. **Reported, not judged:** the overlap with the original held-out set and between the three re-splits.

### 3.4 Analysis
- **Contents of the shadow kit:**
  - `ours_data/nips_task34_rs{k}`;
  - `pykt-toolkit/data/nips_task34_rs{k}_gt70/gt_info.json` (used only to take T);
  - prediction links at `ours_results/gt/plugin_pred/nips_task34_rs{k}{,_pg70u}_{qdkt,qdktb}_none_test_fold{f}.npy`;
  - Best-LR+ prediction links at `ours_results/gt_bestlr/nips_task34_rs{k}{,_pg70u}_question_bestlrplus_test_fold{f}.npy`.
- **Run.** v2.2's `p1_rank_horizon.py <shadow kit> 70 500` is run unchanged, with these switches:
  ```
  EXTRA_DS=nips_task34_rs1,nips_task34_rs2,nips_task34_rs3 ONLY_DS=nips_task34_rs{k} EXTRA_MODELS=dkt,sakt,dtransformer,qdktb,cokt GT_SEEDS=0 RANK_REQUIRE=bestlrplus,qdkt,qdktb RANK_REQUIRE_ARMS=std,pg RANK_PAIR_CI=pg ASSERT_KEYS=1 V22_B=2000 OUT_SUFFIX=_p1x_rs{k}
  ```
- **Values.** dS, dPG and their 95% intervals are taken from `pair_ci → pg → bestlrplus|qdkt` and `bestlrplus|qdktb`: learner bootstrap, B = 2,000, S and PG sharing the same resample, five folds equally weighted.
- **Fallback.** If the fixtures show that the script cannot run with only the S and PG arms and only three models, the implementation in N10 that agrees bit for bit with the H6 statistic is used instead. Fixture: on the v2.2 fixture kit its output is bit-identical to the `pair_ci` output of `p1_rank_horizon.py`.

### 3.5 Reading
- For each re-split k and each pair p (Best-LR+ − base qDKT, Best-LR+ − qdktb), the directional criterion of P1R10-MC1 is used. The pair passes only if both hold:
  - at full precision dS < 0, and the upper end of the S interval < 0;
  - dPG > 0, and the lower end of the PG interval > 0.
- "The reversal is observed in all three re-splits" is written only if both pairs pass in all three re-splits (6 combinations).
- If any combination does not pass, is missing or is not evaluable, it is stated re-split by re-split and pair by pair, and "robust to the learner split" is not written. Every failure and missing cell stays in the table.
- Each re-split reports its coverage (held-out learners, scored events, learners), the overlap of held-out learners with the original split and between re-splits, and the realised quantile of T.

### 3.6 Use
- Only for the robustness statements of C4 and M4 on whether the reversal depends on this one learner split.
- H6 is decided on the original split only (P1R11-S1). This item does not change H6, the census count or the wording of H6 in the abstract; it can only add a qualifying or supporting sentence after it.
- Tier as in G2. The margins of the re-splits must not replace the margins of the original split, nor be averaged with them.

### 3.7 Code
- New: N1 `splits/make_resalt_split.py`, N2 `splits/make_gt_fixedT.py`, N8 (resalt mode of n24 v2.3), N9 (shadow kit), N11 (task generation), N12 (configuration entries).
- Reused unchanged:
  - `p1n/make_pg_learner_folds.py` (`f21a0753…`);
  - pyKT's `split_datasets_que.generate_sequences` and `generate_window_sequences`;
  - `kt17_plugin.py` (`2ace5719…`), `kt17_backoff.py` (`1e6dc21e…`), `kt25_bestlrplus.py` (`027f079e…`);
  - `ours_cpu.sbatch`, `ours/warm_cache.py` (`a65a70ee…`);
  - v2.2's `p1_rank_horizon.py` (cluster copy `c76710eb…`).

## 4 X2 = P1R12-S2: S−PG on Junyi 2015 and Slepemapy (originally l.587; l.597 of the 14:40 version), sharing fits with X4

### 4.1 Design
- **Scope.** Benchmarks Junyi 2015 and Slepemapy; models DKT and AKT; q = 0.7, seed 0, the five original folds.
- **S and G** reuse the fits of the registered H2 cells, that is, the same files as in the freeze manifest.
- **New arms** `junyi2015_pg70u` and `slepemapy_pg70u`, generated by `make_pg_learner_folds.py` unchanged:
  ```
  python -I p1n/make_pg_learner_folds.py <source> pykt-toolkit/data/<ds>_gt70 pykt-toolkit/data/<ds>_pg70u
  ```
  - <source> is the source field of `<ds>_gt70/gt_info.json` (as n24 does).
  - Contents: the training learners' rows of gt70, plus the pre-T prefixes of test learners with L ≥ 3; one fold per test learner (drawn with rng(13) after sorting the uids).
- **Clock basis (to be disclosed).**
  - In pyKT's preprocessing, the timestamps of Junyi 2015 are time_done (the time the attempt was completed, in milliseconds), those of Slepemapy are inserted (the time the answer was recorded).
  - Both benchmarks are cut at T on the release clock, so on the release clock the feedback of every prefix is strictly before T.
  - Any interpretation of "available time" is qualified by the clock table of P1R7-MC2.
- **Configuration.** The `junyi2015` and `slepemapy` entries are copied and only dpath is changed. The test_window_file_quelevel of Junyi 2015 still points to test_sequences_quelevel.csv. Then the ours_data symbolic links are created and the caches warmed.

### 4.2 Jobs
- **DKT.** EST=60, MEM=3, RAM=48.
  ```
  kt17_more.py ../pykt-toolkit <ds>_pg70u dkt <f> --prior none --epochs 200 --save_pred --out <kit>/ours_results/p1x/pgext/gt
  ```
- **AKT.** Junyi 2015: EST=240, MEM=6; Slepemapy: EST=120, MEM=16; both RAM=48.
  ```
  kt17_plugin.py ../pykt-toolkit <ds>_pg70u akt <f> --prior none --epochs 200 --save_pred --out <kit>/ours_results/p1x/pgext/gt
  ```
- **Scheduling.** Every task `GPUS=rtx_pro_6000_ram64,a6000_ram64,a5000_ram64`; 2×2×5 = 20 in all; prefix 0038; task names `p1x_pgext_<ds>_pg70u_<model>_f<f>`.
- **Measured on tasks of the same kind.**
  - Junyi 2015 DKT: S 32 min 45 s, gt70 14 min 28 s – 19 min 12 s.
  - Junyi 2015 AKT gt70: 1 h 31 min – 2 h 33 min (A5000).
  - Slepemapy DKT: S 14 min 11 s – 14 min 39 s, gt70 3 min 09 s – 12 min 12 s.
  - Slepemapy AKT: gt70 52 min, r70 40 min.
- **Estimate.** About 20–22 GPU hours, the longest single task about 2.6 hours; the plan estimated 20–80.
- **Build.**
  - one CPU job for Junyi 2015 (128 GB, ≤ 2 hours) and one for Slepemapy (64 GB, ≤ 1 hour);
  - one warm-up job per benchmark, same memory;
  - one n24 job (32 GB; the measured n24 MaxRSS on Junyi 2015 is 16.5 GB).

### 4.3 Checks before training (n24 v2.2 unchanged)
`n24_invariants.py <out> junyi2015 slepemapy` is run. Every arm of both benchmarks (the new pg70u included) must PASS, in particular these checks of pg70u:
- T_recomputed;
- gt_times (0 ≤ time < T);
- pg_train_part_equals_gt, pg_test_pre_T;
- fold_per_uid, test_identical;
- and keys_aligned at the dataset level.

### 4.4 Analysis and reading
- **Statistics.** On the common scored keys of H2 (events of the test file with a time ≥ T70), S−PG, S−G and PG−G are estimated for DKT and AKT separately: five folds equally weighted, 1,000 shared draws of learners and original folds (G10).
- **First attempts on Junyi 2015.** The same three quantities are also reported, descriptively, under the learner-level first-attempt definition of v2.2 (across rows, pre-T history included).
- **Coverage.** Coverage and intervals are reported cell by cell.
- **Reading.** "Both models replicate the direction of S−PG on both external sources" is written only if all four full-domain cells (2 benchmarks × 2 models) meet both conditions:
  - the key, fold and prefix checks all pass;
  - the paired lower ends of S−PG are all strictly positive.

  Otherwise each cell is stated.

### 4.5 Use
- Only to support the statements of C3 and of the protocol card on the scope of generalisation (S−PG on external sources).
- Not part of H1: H1 has only the five main benchmarks and the five new models. H2 is not changed: H2 looks only at S−G.
- H1 and H2 are listed separately under their own registered rules; a generalising sentence names the training arm (P1R7-SC13).
- The 10 Slepemapy fits of this item are also the PG@T1 fits of the evaluation stage of X4 (section 6.1).

### 4.6 Code
- New: only the configuration entries (N12) and the task generation (N11); the analysis uses N10.
- Reused unchanged: `make_pg_learner_folds.py`, `kt17_more.py` (`663c3353…`), `kt17_plugin.py`, `warm_cache.py`, n24 v2.2 (`49a590c7…`).

## 5 X3 = P1R13-S2: restoring pre-cut prefixes of two interactions, G2 and PG2 (originally l.614–615; l.624–625 of the 14:40 version)

### 5.1 Design
- **Scope.** ASSISTments 2017 and NeurIPS 2020 tasks 3–4; q = 0.7; DKT and SAKT; seed 0; the five original folds.
- **G2 (`<ds>_gt70m2`).** Starting from gt70, only rows with L = 2 that the minimum-row rule (L < 3) deleted are put back.
  - L is computed as in `make_gt.py`: the index of the first valid position in the row whose time is ≥ T or < 0.
  - A row is put back only if: L = 2; position 0 is valid; position 1 is a supervisable target (item ≥ 0, response ∈ {0, 1}, selectmask = 1).
  - A restored row has the row-cut format of `make_gt.py` (the first L positions kept, −1 after them) and keeps its original uid and fold. It is therefore used for fitting by the models of the other four folds and for validation by the model of its own fold.
  - The rows, folds and row order of the other learners do not change: with the restored rows removed, the file is byte-identical to the gt70 training file.
- **PG2 (`<ds>_pg70um2`).**
  - The training-learner part is G2;
  - the test-learner part is the test-learner rows of pg70u, plus the pre-T prefixes of test learners with L = 2 and a supervisable position 1;
  - the folds of test learners are exactly the fold mapping of pg70u (drawn with rng(13) after sorting the uids);
  - with the restored rows removed, the file is byte-identical to the pg70u training file.
- **Record.** By fold and by role (fitting or validation): the number of restored rows, supervisable targets, learners and items; counted separately by the cause of truncation (time of position 2 ≥ T, or a missing time).
- The scored keys, the training recipe and the early-stopping rule do not change.

### 5.2 Jobs
- **Command.**
  ```
  kt17_more.py ../pykt-toolkit <ds>_{gt70m2|pg70um2} {dkt|sakt} <f> --prior none --epochs 200 --save_pred --out <kit>/ours_results/p1x/min2/gt
  ```
- **Scheduling.** EST=25, MEM=3, `GPUS=rtx_pro_6000,a6000,a5000`; 2 benchmarks × 2 arms × 2 models × 5 folds = 40; prefix 0038; task names `p1x_min2_<ds>_<arm>_<model>_f<f>`.
- **Measured and estimated.** gt70 of DKT/SAKT on ASSISTments 2017 and NeurIPS 2020 tasks 3–4: 1 min 34 s – 2 min 31 s; pg70u of DKT on ASSISTments 2017: 1 min 36 s – 2 min 06 s. Estimate ≤ 2 GPU hours; the plan estimated 10–40.
- **Build.** One CPU job (four directories for the two benchmarks, ≤ 30 minutes, 24 GB); 4 warm-ups; one n24 job.
- **No prefix to restore.** If a benchmark has 0 targets to restore, its G2/PG2 equal G/PG: nothing is trained, the item is recorded as "no prefix to restore", and the corresponding differences are 0 by definition.

### 5.3 Checks before training (m2 mode of n24 v2.3)
1. G2 with the restored rows removed equals gt70, column by column and row by row, in the same row order. PG2 with the restored rows removed equals pg70u.
2. Every restored row is the largest pre-T prefix of the source row with the same uid and fold, with L = 2 and position 1 supervisable. The numbers of restored rows and targets agree with an independent recomputation.
3. These checks pass:
   - gt_times: every kept position has 0 ≤ time < T;
   - fold_per_uid, test_identical;
   - uid_disjoint of G2;
   - pg_test_pre_T of the test-learner part of PG2 (L = 2 allowed).
4. The folds of test learners in PG2 are the same as in pg70u.

### 5.4 Analysis and reading
- **Statistics.** S, G and PG reuse the fits of the freeze manifest (same model, seed and five folds). On the common scored keys, with 2,000 shared draws of learners and original folds (G10): S−G2, S−PG2, G2−G and PG2−PG, with the original values of S−G and S−PG listed for comparison.
- **Reading.**
  - A cell is said to keep a positive gap only if the paired lower end of the revised gap (S−G2 or S−PG2) is strictly positive.
  - A cell is said to be robust to the minimum-row rule within one point only if the whole 95% interval of the corresponding change (G2−G or PG2−PG) lies within (−1, +1) AUC points.

### 5.5 Use
Only for the description of the construction of the G reference in section 3, and for the robustness of C1 and C3 to this filtering rule. The registered G, PG and H1–H5 are not changed. Tier as in G2.

### 5.6 Code
- New: N3 `splits/make_min2.py` (modes g2 and pg2), the m2 mode of N8, the min2 subcommand of N10, N11, N12.
- Reused unchanged: `kt17_more.py`, `warm_cache.py`. `make_gt.py` and `make_pg_learner_folds.py` are not changed and serve only as regression references.

## 6 X4 = P1R13-S1 + P1R14-SC2: the later performance of the architecture selected by an early protocol (originally l.611–613, l.639; l.621–623, l.649 of the 14:40 version)

### 6.1 Design
- **Scope.** Benchmarks ASSISTments 2017 and Slepemapy; candidate architectures DKT and AKT; seed 0; the five original folds. The evaluation stage shares the PG@T1 fits with X2.
- **Development learners and selection group.**
  - Development learners: every learner of `<ds>/train_valid_sequences_quelevel.csv`, with the original folds.
  - Selection group: the first floor(0.2·N_dev) learners in ascending order of SHA-256(f"p1x-esel-20261212|select|{uid}").
- **T0 and T1.** The 0.5 and 0.7 quantiles of the development event times (release clock).
  - ASSISTments 2017: it is asserted that T0 equals the T of `assist2017_gt50` and T1 the T of `assist2017_gt70`.
  - Slepemapy has no gt50 directory: T0 is computed by the generator with the definition of `make_gt.py`; it is asserted that T1 equals the T of `slepemapy_gt70`.
- **Clocks (the clock-verified version of P1R14-SC2).** The clock table of P1R7-MC2 governs; until that table is final, these defaults apply (see Q5):
  - ASSISTments 2017: presentation time = timestamps (startTime, milliseconds); feedback time = timestamps + usetimes (timeTaken, milliseconds).
  - Slepemapy: feedback time = timestamps (inserted); presentation time = timestamps − usetimes (response_time, milliseconds).
  - On both benchmarks, an event whose usetimes is missing or < 0 has the corresponding time "unknown".
  - The generator first asserts that the question-level files of both benchmarks have a usetimes column; without it only the release-clock version can be made, and the result is labelled "a retrospective comparison on the release clock".
- **The two arms of the selection stage.** Both use the five original folds and train only DKT and AKT.
  - **Random-learner protocol `<ds>_selrl70`:** fitting and early stopping use only the development learners outside the selection group. Each row is cut before its first position whose feedback time is ≥ T1 or unknown; rows with L ≥ 3 are kept; original folds.
  - **PG@T0 `<ds>_selpg50`:** the rows of all development learners (the selection group included). Each row is cut before its first position whose feedback time is ≥ T0 or unknown; rows with L ≥ 3 are kept; original folds. Learners of the selection group keep their original development fold, one fold per learner.
  - **The shared "test" file:** the original rows of the selection-group learners, cut before the first position whose presentation time is ≥ T1 or unknown; rows with L ≥ 2 are kept; fold = −1. The directories of both arms link the same file, with the same md5 (the shared directory `<ds>_selcommon`, Part A).
- **Selection events.** Both candidates and both protocols use the same events, written as (row, pos) to `sel_keys.csv`. An event is selected only if all hold:
  - position ≥ 1, selectmask = 1, item ≥ 0, response ∈ {0, 1};
  - presentation time ∈ [T0, T1);
  - feedback time known and < T1;
  - every earlier valid position in the same row has a known feedback time strictly earlier than this event's presentation time.

  Every excluded event is recorded with its reason (presentation outside the window, feedback ≥ T1, feedback exactly at T1, time unknown, predecessor not available in time), and the counts are written to `sel_info.json`. The order of the reasons and the count identity are those of Part A.
- **Selection.**
  - For each protocol and candidate: each of the five fold models scores the common selection events; the AUC is computed per fold and averaged over the five folds with equal weights.
  - The candidate with the higher AUC is chosen; at equal full-precision values, DKT.
  - Support threshold: both classes in every fold; after de-duplication at least 2,000 selection events and 50 learners.
  - When the threshold is not met or the clock basis is "unknown", the result of that benchmark is labelled "a retrospective comparison on the release clock".
- **Evaluation.** After both selections are locked, both candidates are evaluated under the same PG@T1, that is `<ds>_pg70u` (T1 = T70).
  - ASSISTments 2017: the seed-0 fits of DKT (0028) and AKT (0029_p1n_pgu) of the registered cells of `assist2017_pg70u` are reused.
  - Slepemapy: the DKT and AKT fits of `slepemapy_pg70u` of X2 are reused.
  - Scored keys: the common keys of the original held-out learners at and after T1.
  - The evaluation stage has 0 new fits (the plan said "at most 20").
- **Statistic.** The later AUC (five folds equally weighted) of "the choice of PG@T0 − the choice of the random protocol", with 2,000 shared draws of learners and original folds (G10). When both protocols choose the same architecture, both sides use the same predictions, and the point difference and the difference in every valid draw are 0.

### 6.2 Jobs
- **ASSISTments 2017.** `GPUS=rtx_pro_6000,a6000,a5000`.
  - DKT: `kt17_more.py ... assist2017_{selrl70|selpg50} dkt <f> ...`, EST=25, MEM=3.
  - AKT: `kt17_plugin.py ... akt ...`, EST=40, MEM=10.
- **Slepemapy.** `GPUS=..._ram64`.
  - DKT: EST=60, MEM=3, RAM=48.
  - AKT: EST=120, MEM=16, RAM=48.
- **Common.** All with `--prior none --epochs 200 --save_pred --out <kit>/ours_results/p1x/esel/gt`; 2 benchmarks × 2 arms × 2 models × 5 folds = 40; prefix 0038; task names `p1x_esel_<ds>_<arm>_<model>_f<f>`.
- **Measured on tasks of the same kind.** ASSISTments 2017: DKT about 2 minutes, AKT pg70u 7–8 minutes. Slepemapy: DKT 3–15 minutes, AKT 40–52 minutes.
- **Estimate.** About 12–14 GPU hours; the plan estimated 30–120.
- **Build.** One CPU job (both benchmarks, 64 GB, ≤ 1 hour); 4 warm-ups; one n24 job.
- **Support risk.** The selection group is about 20% of the development learners, and [T0, T1) holds the events between the 0.5 and 0.7 quantiles, so 2,000 events or 50 learners may not be reached. The generator reports these counts before training (counts only, nothing about results). If a benchmark falls short, it is still trained and reported, but no directional sentence is written.

### 6.3 Checks before training (sel mode of n24 v2.3)
1. The selection group equals the independent recomputation from the salt; its size is floor(0.2·N_dev).
2. selrl70 contains no uid of the selection group. Every row of the other development learners is the largest prefix of its source row before T1 (feedback clock), with L ≥ 3 and the original fold.
3. Every row of selpg50 is the largest prefix before T0 (feedback clock) of the source row of a development learner, with L ≥ 3 and the original fold. Feedback times of kept positions: all known and < T0 in selpg50; all known and < T1 in selrl70.
4. The test files of both arms have the same md5; their rows come only from the selection group, with fold = −1; every kept position has a known presentation time < T1.
5. The original held-out learners (uids of the original test file) appear in no file of either arm.
6. T0 and T1 agree with gt50/gt70 (ASSISTments 2017) or with an independent recomputation (Slepemapy). The number of sel_keys entries agrees with an independent recomputation; the counts of the exclusion reasons sum to the number of candidates.

### 6.4 Reading
- **Report.** The result of both selections; the selection AUC of each candidate under both protocols; the number of selection events and learners; the exclusion reasons; the later AUC of both candidates; the point difference and interval of "the choice of PG@T0 − the choice of the random protocol".
- **Directional sentence.** For example "selecting the model with the early PG protocol gives better later performance". Written only for a benchmark that meets all of:
  - both classes in every fold;
  - after de-duplication at least 2,000 common later events and 50 learners;
  - a strictly positive paired lower end.
- **Same architecture.** When both protocols choose the same architecture, "both protocols choose the same architecture" is written, without a direction.
- **Qualification.** The meaning of "later" is qualified by the clock evidence of that benchmark (P1R7-MC2); if the clock check fails, "a retrospective comparison on the release clock" is written. H6 is reported separately under its original comparison and is not affected by this item.

### 6.5 Use
- Only for the model-comparison recommendation of section 7, and as an instance of the sentence of C4 that "the protocol can change model selection".
- Not part of H1–H6, and no replacement for H6.
- With only two benchmarks and two candidates, no general conclusion such as "selection under the S protocol is generally worse" may be drawn from it.

### 6.6 Code
- New: N4 `splits/make_early_select.py`, the sel mode of N8, the esel subcommand of N10, N11, N12.
- Reused unchanged: `kt17_more.py`, `kt17_plugin.py`, `warm_cache.py`, and the pg70u fits of the evaluation stage.

## 7 X5 = P1R12-S1 + P1R13-SC3 + P1R14-SC8: Algebra 2005 with expanded knowledge components (originally l.586, l.621, l.645; l.596, l.631, l.655 of the 14:40 version)

### 7.1 Design
- **Scope.** S (`algebra2005`) and G (`algebra2005_gt70`) of Algebra 2005, q = 0.7; DKT and SAKT; seed 0; the five original folds.
- **No new split.** The S and G arms already apply the cut-off and label rules to the raw responses (question-level rows), and the expansion happens only inside the model, so the requirement "apply the S/G, cut-off and label-availability rules to the raw responses first, then expand the concepts" is met. The data version and the unit of item IDs are recorded as in the check of P1R7-SC8.
- **Row bounds.** The 200-position rows of the question-level non-overlapping test file, the same row bounds as in the first-concept pipeline; the test_window file is not used.
- **Expansion.** The concept list of the t-th raw response in a row is c_{t,1..k_t}: in file order, −1 padding removed, with k_t ≥ 1 asserted. It is expanded into k_t slots; the interaction token of slot (t, j) is c_{t,j} + num_c·r_t.
- **DKT.** The LSTM reads all slots in order. The probability of concept j of response t (t ≥ 1) is sigmoid(out_layer(dropout(h)))[c_{t,j}], where h is the LSTM state after the last slot of response t−1. The slots of response t affect only the predictions of responses t+1 and later.
- **SAKT.**
  - Keys and values: the interaction embedding of the slot plus the position embedding of the response index t. The slots of one response share one position number; pyKT's 200-entry position table is unchanged (see Q6).
  - Query: exercise_emb(c_{t,j}) of slot (t, j), t ≥ 1.
  - The attention mask allows only keys with a response index < t.
  - One encoder block (num_en = 1), with the parameters and initialisation of pyKT's SAKT module; only ut_mask is replaced by a mask in blocks of responses.
- **Response-level probability.** p_t = (1/k_t)·Σ_j p_{t,j}, the mean late fusion of All-in-One.
- **Training loss (P1R14-SC8).**
  - Per response: ℓ_t = (1/k_t)·Σ_j BCE(z_{t,j}, r_t). z is computed as in the existing wrappers, that is logit(clamp(p, 1e−5, 1−1e−5)).
  - Batch loss: the arithmetic mean of ℓ_t over all scored responses of the batch, each raw response with the same weight.
  - Scored responses: position ≥ 1, with mask and selectmask both true.
- **Validation and model selection (P1R13-SC3).** Each eligible raw validation response counts once; the question-level AUC is computed with p_t and used for early stopping and checkpoint selection; patience 5; the improvement threshold is that of the existing wrappers (the best value + 1e−4 must be exceeded), so a tie goes to the earliest epoch.
- **Test.** Predictions are saved in the layout (row, pos, p_t, y); the keys equal the scored keys of the first-concept pipeline on the same test file.
- **Reference reused.** The seed-0 first-concept fits `algebra2005{,_gt70}_{dkt,sakt}` of P1-20, that is, the files of the freeze manifest.
- **Local adaptation, to be stated in the text and table notes.** pyKT's concept-level training computes the loss on the expanded rows, so that later slots of a response can see the answers of earlier slots of the same response; this pipeline does not. The text and table notes call it "a locally adapted loss".

### 7.2 Memory check before training
- **Smoke tests.** One each for DKT and SAKT; `GPUS=rtx_pro_6000,a6000`, `SOLO=1`, EST=20, prefix 0037.
  ```
  kt17_mkc.py ../pykt-toolkit algebra2005 {dkt|sakt} 0 --kc_expand --no_test --epochs 1 --max_steps 200 --mem_report --prior none --out <kit>/ours_results/p1x/mkc/smoke
  ```
  (`--prior none` added by Part A.)
  - With `--no_test` the test file is neither loaded nor evaluated.
  - Only these are written: the peak of the training steps and the peak of the validation evaluation (EVAL_BS default 128), each as torch.cuda.max_memory_allocated and max_memory_reserved; and the largest number of slots per expanded row.
- **Card type.** MEM = ceil(1.3 × peak reserved), in GB.
  - MEM ≤ 11: `GPUS=rtx_pro_6000,a6000,a5000`; two per A5000 allowed.
  - 11 < MEM ≤ 22: same GPUS, plus `SOLO_ON=a5000`, alone on an A5000.
  - MEM > 22: `GPUS=rtx_pro_6000,a6000`.
- **If SAKT exceeds 40 GB.** The attention is first changed to a computation in blocks of queries (element by element the same as the full computation, difference ≤ 1e−6), and the measurement repeated. The batch is not changed.
- The validation AUC of the smoke tests is used for no selection.

### 7.3 Jobs
- **Command.**
  ```
  kt17_mkc.py ../pykt-toolkit algebra2005{,_gt70} {dkt|sakt} <f> --kc_expand --prior none --epochs 200 --save_pred --out <kit>/ours_results/p1x/mkc/gt
  ```
- **Scheduling.** 2 arms × 2 models × 5 folds = 20, plus 2 smoke tests; EST=30; MEM and GPUS as in 7.2; RAM default (16 for algebra2005); prefix 0038; task names `p1x_mkc_algebra2005[_gt70]_<model>_f<f>`.
- **Measured and estimated.** In the first-concept pipeline, Algebra 2005 DKT takes 1 min 17 s – 1 min 47 s and SAKT 1 min 41 s – 1 min 50 s. After expansion the sequence length is multiplied by the mean number of concepts; estimate 1–4 GPU hours; the plan estimated 12–50.

### 7.4 Checks before training
- This item has no new split, and n24 need not be rerun: algebra2005 and algebra2005_gt70 already passed among the 978 verdicts of M12.
- The gate of this item is that all fixtures of N5 pass:
  - with k_t = 1, bit-identical to the DKT/SAKT of `kt17_more.py` (difference ≤ 1e−6 in eval mode with the same weights);
  - perturbation of the copy of the same response's answer (P1R14-SC8);
  - flipping the target answer (P1R12-S1);
  - the unit of model selection (the four-response example of P1R13-SC3);
  - identical keys;
  - with `--no_test` the test file is not opened.

### 7.5 Analysis and reading
- **Statistics.** Each pipeline (expanded with fusion, first concept) computes S−G on the common post-T raw-response keys; then the pipeline difference (S−G)_fusion − (S−G)_first concept. Five folds equally weighted, 2,000 shared draws of learners and original folds (G10).
- **Coverage.** The number of eligible responses of each pipeline and the number of common keys are listed. The common support of each fold needs both classes, at least 2,000 events and 50 learners; otherwise the fold is not evaluable and the reason is stated.
- **Table of model selection.** For both pipelines, fold by fold: the actual validation unit (response level or first-concept position level), the masks, the number of validation responses, and the selected epoch.
- **Reading.**
  - A model is said to reproduce the positive gap under the fusion pipeline only if the paired lower end of the fused S−G is strictly positive.
  - The two pipelines are said to differ by less than one point only if the whole 95% interval of the pipeline difference lies within ±1 AUC point.
  - Missing versions or support are listed with their reasons.

### 7.6 Use
- Only for the interpretation of pyKT's scoring pipeline in C13 and M5, that is, whether "using only the first concept" changes the gap.
- The 1.5-point mark of M5 is not changed, and the item enters none of H1–H6.
- The all-event S AUC of the fused version is a descriptive column next to the fidelity table and changes no mark (decision Q6(b), Part A).

### 7.7 Code
- New: N5 `ours/kt17_mkc.py`, the mkc subcommand of N10, N11.
- Reused unchanged: pyKT's `DKT` and `SAKT` classes (modules and parameters only), KTQueDataset; `kt17_more.py` as the regression reference.

## 8 X6 = P1R3-S6 (carried out as P1R15-SC3 and P1R6-SC9): retuning base qDKT and qdktb on NeurIPS 2020 tasks 3–4 (originally l.291–292, l.84, l.353; l.301–302, l.84, l.363, l.665–666 of the 14:40 version)

### 8.1 Whether it was queued before
- **No.** In none of the state directories of the queue (todo, running, done, failed), nor in staging, is there a tuning task for qDKT or qdktb.
- The `p1n_tune` series contains only AKT/simpleKT, under P1-22: 118 task files in tune, 80 in tune2, 200 in tune3.
- Plan l.84 says "to be queued", which is true. l.353 says "qDKT/qdktb (P1R3-S6) ... queued", which is not, and should read "not queued".
- v2.2 registered only the retuned AKT and simpleKT (secondary analysis 7) and the tuning symmetry of Best-LR+ (secondary analysis 15), with no reading of a retuned qDKT/qdktb.

### 8.2 Design
- **Scope.** NeurIPS 2020 tasks 3–4, q = 0.7; base qDKT (pyKT's QDKTNet) and qdktb; S arm (`nips_task34`) and PG arm (`nips_task34_pg70u`); seed 0; the five original folds.
- **Candidate list.** The same for both models and both arms, numbered in the order below. The values are embedding size {128, 300} × dropout {0.1, 0.2} × learning rate {0.0003, 0.001}, nested in the order embedding, dropout, learning rate:

  | ID | Embedding size | dropout | Learning rate |
  |---|---|---|---|
  | c1 | 128 | 0.1 | 3e−4 |
  | c2 | 128 | 0.1 | 1e−3 |
  | c3 | 128 | 0.2 | 3e−4 |
  | c4 | 128 | 0.2 | 1e−3 |
  | c5 | 300 | 0.1 | 3e−4 |
  | c6 | 300 | 0.1 | 1e−3 |
  | c7 | 300 | 0.2 | 3e−4 |
  | c8 | 300 | 0.2 | 1e−3 |

  c8 is the registered configuration. It is refitted as well, so that all eight candidates come from the same version of the wrapper.
- **First stage.** Fold 0; one fit per (model, arm, candidate); at most 200 epochs, patience 5.
- **Selection.** Each arm selects on its own:
  - only among the candidates with valid validation records in both arms (fit completed, finite values, key and label checks passed);
  - the candidate with the highest question-level AUC on this arm's fold-0 validation set. A tie goes first to the earlier best epoch, then to the lower number.
  - The selection reads only validation records (permitted access of G4). Every attempt and failure is recorded.
- **Second stage.** Each (model, arm) runs folds 1–4 with the selected candidate; fold 0 reuses the same fit of the first stage.
- **Hand-over.** Done automatically by a waiting script, as in `p122_stage2_wq.sh`: when all 32 first-stage tasks have left todo/running and none is in failed, the selection runs and writes selection.json and the second-stage task files.

### 8.3 Jobs
- **Command.**
  ```
  kt17_tune_q.py ../pykt-toolkit {nips_task34|nips_task34_pg70u} {qdkt|qdktb} <f> --prior none --epochs 200 --save_pred --emb_size E --dropout D --lr L --tag _tq_e{E}_d{D}_lr{L} --out <kit>/ours_results/p1x/tuneq
  ```
- **Scheduling.** qdkt: EST=40, MEM=12; qdktb: EST=25, MEM=6; `GPUS=rtx_pro_6000,a6000,a5000`; prefix 0037.
- **Number.** First stage 2 models × 2 arms × 8 candidates = 32; second stage 2×2×4 = 16; 48 in all. The plan said 52; the difference is that fold 0 reuses the first-stage fit.
- **Measured and estimated.** With learning rate 1e−3, NeurIPS 2020 tasks 3–4 qDKT takes 1 min 48 s – 2 min 14 s and qdktb 1 min 35 s – 2 min 37 s; candidates with learning rate 3e−4 may run some more epochs. Estimate 2.5–8 GPU hours; the plan estimated 20–80.
- **Checks before training.** No new split: nips_task34 and nips_task34_pg70u already passed under M12. The gate of this item is the fixtures of N6 and N7.

### 8.4 Analysis
- **Shadow kit.** The following files are linked to the corresponding retuned files, each arm with the configuration selected in that arm:
  - S: `nips_task34_{qdkt,qdktb}_none_test_fold{f}.npy`;
  - PG: `nips_task34_pg70u_{qdkt,qdktb}_none_test_fold{f}.npy`.

  Everything else is linked to the original files of the freeze manifest.
- **Run.** `p1_rank_horizon.py <shadow kit> 70 500` is run unchanged. The switches are those of registered run D, without RANK_PAIR_MASK, RANK_PAIR_STRATA, RANK_PAIR_FOLDBOOT and SEGMENTS:
  ```
  ONLY_DS=nips_task34 GT_SEEDS=0 EXTRA_MODELS=dkt,sakt,dtransformer,qdktb,cokt RANK_REQUIRE=bestlrplus,qdkt,qdktb RANK_REQUIRE_ARMS=std,pg RANK_PAIR_CI=pg ASSERT_KEYS=1 V22_B=2000 OUT_SUFFIX=_v2_h6_rt
  ```
  The learner resample must be the same as for the registered H6: by v2.2 l.99 and l.103, both arms and all models share one learner resample, and the random stream of the new intervals is fixed by the benchmark, the statistic and the model name. A fixture of N9 checks that the SHA-256 of the learner resample is the same when run on the shadow kit and on the original kit.
- **The table of P1R6-SC9.** A separate table lists:
  - for each arm the eight candidates, the fold used for selection, the validation AUC of each candidate, the selected configuration, and the reuse of fold 0;
  - the choice of Best-LR+ among four decay settings × three C on each arm (taken from the output of secondary analysis 15 of v2.2).

### 8.5 Reading (the reading that v2.2 lacked, registered with this addendum; while v2.2 was not yet pushed, it could also be merged into v2.2 after rule 3 of "Rules for the text")
1. The H6 verdict uses only the fits of the registered configuration (run D of v2.2). The retuned version does not change the H6 verdict.
2. The retuned version has two pairs: Best-LR+ − retuned base qDKT and Best-LR+ − retuned qdktb. The S and PG arms each use the configuration selected in that arm. Each pair is judged by the directional criterion of P1R10-MC1: at full precision dS < 0 and the upper end of the S interval < 0; dPG > 0 and the lower end of the PG interval > 0.
3. Only if a named pair passes in both the registered and the retuned version may the text say "the reversal holds under the specified fold-0 retuning (eight candidates per arm)" (the wording of P1R6-SC9).
4. If only one version passes, the abstract reports both versions and states which one does not hold (P1R3-S6).
5. If neither passes, the rule of item 3 of v2.2 applies (only the number of published-model pairs that flip under the rule is reported), with the retuned version alongside.
6. In any of these cases the item is "not evaluable" and no sentence about tuning robustness is written: the candidate lists of the two arms differ; the selection has no credential; the set of candidates valid in both arms is empty.
7. Retuned fits are never paired across arms with fits of the registered configuration; no difference such as "retuned S − registered PG" appears. The retuned version is listed in its own row, as secondary analysis 7 of v2.2 is.
8. If the fits of this item are not in the V2_FREEZE manifest, this reading is "not evaluated" (P1R4-S3(2)(c)), and its results are reported only as exploratory results after the freeze.

### 8.6 Use
Decides only the wording of H6 in the abstract, in section 6.6 and in C12 about whether it is robust to tuning. The H6 verdict and the census count are not changed (P1R10-SC9 still uses the registered fits).

### 8.7 Code
- New: N6 `ours/kt17_tune_q.py`, N7 `p1n/p1x_select_valid.py` with the waiting script `p1n/p1x_stage2_wq.sh`, N9 (shadow kit), N11.
- Reused unchanged: pyKT's QDKTNet; the definition of QDKTBack in `kt17_backoff.py` (copied into the new wrapper; the original file is not changed); v2.2's `p1_rank_horizon.py`.

## 9 X7: CoKT under G at the H5 cut-offs of ASSISTments 2017 (q = 0.5, 0.6, 0.8, 0.9, five folds each)

### 9.1 Current state (read-only check)
- **Generation.** By `p1n/queue_h5_cokt.py` (SHA-256 `82a34d5526f652359b8d4e7d04a8e6c6e814a5c987a040cdbe66e81c87a5a3d5`, mtime 2026-12-10 19:16:48 US Eastern).
  - Its docstring says: "This copy queues CoKT only, as the lowest-priority reserve (prefix 0099)".
  - The template is `p1n_cokt_<ds>_gt70_f<f>` of the 0029 series. The script changes only the dataset argument and NAME, deletes the OOMRETRY, SOLO, SOLO_ON, RETRY and SRC_JOB lines, and adds the line `SRC_JOB=-`.
  - The task files were created at 19:16:50.
- **Release.** The release log of 2026-12-10 records: "19:42 EST released: p1 H5 cut-offs for CoKT, 5 main benchmarks, lowest-priority reserve 0099".
- **Completion.**
  - `wq/done/pair/` holds 100 tasks `0099_p1n_h5_<ds>_gt{50,60,80,90}_cokt_f{0-4}`: 20 each for ASSISTments 2017, NeurIPS 2020 tasks 3–4, ASSISTments 2009, EdNet and Algebra 2005. There is no CoKT task in failed.
  - The condition under which a worker moves a task to done is the same in v5, v6, v7 and v7.2: rc = 0 and no Traceback or OutOfMemoryError in the log.
- **The 20 of ASSISTments 2017.**
  - The 20 logs were last modified between 20:58:05 and 21:28:27 US Eastern (all on 2026-12-10).
  - Three logs were spot-checked (f0–f2 of gt50): start times on the first line 20:34:39–20:34:58 US Eastern, all on A5000 cards, 23 min 09 s – 25 min 39 s.
  - They therefore finished before v2.2 was written. Under P1R4-M1c(1)(a) their files are v2 outputs, which should have been sealed and not read (subject to the audit of P1R4-M1c(3)).
- **The 80 of the other four main benchmarks** have also completed. Registered run E has cokt in EXTRA_MODELS and reads them automatically; they are reported without a directional prediction.

### 9.2 Task list (the original task files, for checking and, if needed, for a rerun)
Each task file reads as follows, with q ∈ {50, 60, 80, 90} and f ∈ {0, …, 4}:
```
NAME=p1n_h5_assist2017_gt{q}_cokt_f{f}
ENV=
CMD=kt17_cokt.py ../pykt-toolkit assist2017_gt{q} {f} --peer_mode causal --save_pred --out <kit>/ours_results/gt
EST=180
MEM=10
RAM=12
GPUS=rtx_pro_6000,a6000,a5000
SRC_JOB=-
```
- Expected prediction files: `ours_results/gt/plugin_pred/assist2017_gt{q}_cokt_none_{valid,test}_fold{f}.npy` (naming rule in `kt17_cokt.py` l.479 and l.483).
- Peer cache: `ours_results/cokt_peers/assist2017_gt{q}_f{f}_causal_W50_D128_K10.npz`.

The worker job that ran each task (the suffix after `__` in the task file name), and with it the log of each task, is recorded in the scheduler record; the job numbers are not reproduced here.

### 9.3 What is to be done (no new GPU task)
1. **Check the files.** The author checks, under the blind permissions, that the 40 files (20 test, 20 valid) exist and are not empty, records their sizes, and does not open them.
2. **Into the manifest.** At the freeze these 20 cells enter the main manifest together with S (`0029_p1n_cokt_assist2017`) and the G at q = 0.7 (`0029_p1n_cokt_assist2017_gt70`). Under P1R14-SC6 their validity attestation is recorded as "historical, to be validated", and validated before the first permitted analysis computes a statistic.
3. **Rerun if missing.** If a file is missing or truncated, the corresponding original task file above gets the prefix 0028, with its content unchanged, and is put back into `wq/todo/pair/`; this counts as one retry under P1R3-S2. CoKT on ASSISTments 2017 has been shown to run on A5000 cards.
4. **Text changes.**
   - v2.2 l.49: after the sentence "The DTransformer and Best-LR+ runs ... were still queued", add: "The CoKT runs at q = 0.5, 0.6, 0.8 and 0.9 were queued on 2026-12-10 at 19:42 US Eastern time as low-priority reserve tasks and had finished by 21:28 the same evening; no output of them has been opened." Changed directly if v2.2 is not yet pushed; otherwise written into v2.3.
   - Plan items E15, P1R3-S2(d), P1R4-S3(2)(a): annotated "premise does not hold (the tasks completed on 2026-12-10); under the author's decision of 2026-12-12 CoKT stays in the H5 roster".
   - Status table l.187: "run the 20 tasks again" becomes "verify the 20 completed cells".

### 9.4 Use
These are the decision cells of the H5 roster of v2.2 (CoKT included) and enter the H5 verdict. Missing cells follow v2.2: a missing cell of a roster model makes H5 fail. This item changes no reading.

### 9.5 Code
No new code. `kt17_cokt.py` (`4c5dbfe7…`) and the original task files are reused unchanged.

## 10 X8 = P1R4-S12(b): a small sparseKT search on NeurIPS 2020 tasks 3–4 (originally l.352–353; l.362–363 of the 14:40 version; included by decision Q8)

### 10.1 Whether it must be complete before the freeze
- **Yes.** P1R4-S12(b) requires: the roster of the fidelity sensitivity is fixed before V2_FREEZE and its predictions enter the V2_FREEZE manifest; the mark of M5 only decides which row is shown and triggers no fit after the freeze; if the item cannot be done in time it is removed, and only M5's "mark, and report the conclusions without that model" remains.
- Under decisions Q2(b) and U18 (Part A), this item holds the freeze (as decided in Part A). If its fits are still missing when the hard cap of section 11.1 is reached, its reading is "not evaluated" (section 11.2), and no fit is added after the freeze.
- **Included** (Q8). GPUs are free; the item has about 20 tasks and 2–3 GPU hours, and `kt17_tune.py` can be reused unchanged.

### 10.2 Design
- **Scope.** NeurIPS 2020 tasks 3–4, q = 0.7; the top-K variant of sparseKT (`sparse_ratio=0.8, k_index=5`, as in the registered configuration); seed 0.
- **Candidates.** The same grid as for AKT/simpleKT in P1-22, six in all (no more than eight): learning rate {1e−4, 3e−4, 1e−3} × dropout {0.1 (registered default), 0.25}. Ordered by learning rate from small to large, with the default dropout first: t1 = (1e−4, default) to t6 = (1e−3, 0.25). t1 is the registered configuration.
- **First stage.** Fold 0 of S (`nips_task34`), one fit for each of the six candidates.
- **Selection.** The highest question-level AUC on the fold-0 validation set of S, computed from the validation predictions, without reading JSON or logs; a tie goes to the lower number. This meets P1R3-S10(d), "select on the S validation fold".
- **Second stage.** With the selected configuration: folds 1–4 of S, folds 0–4 of G (`nips_task34_gt70`), folds 0–4 of PG (`nips_task34_pg70u`).

### 10.3 Jobs
- **Command.** `kt17_tune.py` unchanged (`b3dd61de…`):
  ```
  kt17_tune.py ../pykt-toolkit <ds> sparsekt <f> --prior none --epochs 200 --save_pred --out <kit>/ours_results/p1x/tunesp --lr L [--dropout 0.25] --tag _tune_lr{L}_do{0.25|def}
  ```
- **Scheduling.** EST=45, MEM=10, `GPUS=rtx_pro_6000,a6000,a5000`, prefix 0037. 6 + 4 + 5 + 5 = 20 in all.
- **Measured and estimated.** NeurIPS 2020 tasks 3–4 sparseKT pg70u: 6 min 23 s – 8 min 10 s; fold 0 of the simpleKT tuning: 2 min 21 s – 4 min 30 s. Estimate ≤ 3 GPU hours; the plan estimated 10–30.

### 10.4 Analysis and reading
- **Fidelity.** In the shadow kit, `nips_task34_sparsekt_none_test_fold{f}.npy` is replaced by the S predictions of the selected configuration, and `pykt_fidelity.py <shadow kit> analysis/pykt_reference_auc.csv` is run unchanged. The result is the difference between the all-event S AUC of this configuration (mean over five folds) and the reference value; the reference value is taken from Table 1 of arXiv 2407.17097v1 (the top-K variant).
- **Gaps.** On the same shadow kit (S, G and PG all replaced by the selected configuration), `gt_analyze3.py <shadow kit> 70 1000` is run unchanged with the switches of the s0 version of run A (`ONLY_DS=nips_task34 GT_SEEDS=0 H4=1 ASSERT_KEYS=1 ...`), and only the S−G and S−PG of the sparsekt row are read.
- **Reading.**
  - Only if M5 marks the registered sparseKT is a row "searched configuration" (fidelity difference, S−G, S−PG) shown next to the mark. If M5 does not mark it, the row is reported in the appendix only.
  - The row of the searched configuration does not replace the registered row and enters no hypothesis, abstract median or census.

### 10.5 Code
- New: N7 (shared with X6, in the validation-prediction mode), N9, N11.
- Reused unchanged: `kt17_tune.py`, `pykt_fidelity.py`, `gt_analyze3.py`.

## 11 The V2_FREEZE rule and the school-cluster threshold (registered wording of the author's decisions of 2026-12-12)

### 11.1 Freeze trigger (as decided in Part A; replaces item 2 of v2.2 l.158 and the calendar hard cut-off and one-time extension rule of P1R3-M1c(4))
V2_FREEZE is the time at which the following conditions are first all met. It is determined and recorded by a script that reads only scheduler states, the existence of files and validity attestations, and no metric.
- (a) **Every registered decision cell is complete.** The decision cells are all (model, benchmark, arm, q, seed 0) cells listed by name for H1–H6, including CoKT in the H5 roster (section 9) and the cut-offs of Best-LR+; under decisions Q2(b) and U18 (Part A) they also include the fits of X1–X6 and X8 and the seed-0 inputs of reading rules. "Complete" means one of:
  - the test predictions of all five folds have been written and pass the validity check of P1R14-SC6 as amended by decision U21 (for files written before the rule, only the array header is checked before the freeze; finite values are checked after the manifest hash and before any statistic is computed);
  - the cell has failed twice on suitable hardware under P1R3-S2.
- (b) **Public push.** v2.2 (and this addendum, published as v2.3) has been pushed publicly and the first timestamp receipt has been obtained (P1R4-S14).

**These do not hold the freeze:**
- all tasks of seeds 1–2 (0027, 0029, 0031, 0036, 0090 and others);
- LP (E25), gt70rf (E6), P1-27;
- the seeds of P1-22.

**Dates.** No calendar date other than the hard cap binds the freeze; the earlier dates 2026-12-15 and 2026-12-18 are void. The only hard upper limit is 2027-01-31 23:59 US Eastern (decisions Q2(a) and U19, Part A). Cells still missing at the cap are treated under the missing-cell rules of v2.2.

**Next steps.** As soon as the script records the freeze time, the manifest is written, its hash committed and the second receipt obtained, as in v2.2 l.159–160; then the registered runs are submitted.

### 11.2 Inputs of readings (as decided in Part A)
- Readings of v2.2 and of the plan that depend on new fits (the sentence of X6 on tuning robustness, the fidelity sensitivity row of X8) are evaluated only if their fits are in the V2_FREEZE manifest; otherwise they are "not evaluated", and their results are reported only as exploratory results after the freeze.
- Under decision Q2(b) (Part A), X6 and X8 are among the trigger conditions of 11.1(a), so their readings are evaluated as registered unless the hard cap is reached with their fits missing.

### 11.3 School-cluster threshold
- **The registered rule is unchanged** (rule 6 of v2.2's "Rules for the text"): a school-cluster interval is interpreted only with at least 10 schools. The 770 test learners of ASSISTments 2009 come from 50 schools and can be interpreted; the 341 of ASSISTments 2017 come from 4 and are reported, not interpreted.
- **Sensitivity.** The school-cluster intervals that can be interpreted under a threshold of at least 30 clusters are marked as well and reported alongside.
  - At the benchmark level both thresholds give the same conclusion (50 ≥ 30, 4 < 10).
  - The two thresholds differ only in subsets (for example on the H4 mask or within a first-week window) where the number of contributing schools lies between 10 and 29. Schools are counted under P1R8-SC8, on each statistic's own scored events.
  - When the two thresholds give different interpretations, the text follows the registered version (≥ 10), with the sensitivity version alongside.
- Other clusters (for example the classes of NeurIPS 2020 tasks 3–4 under P1R3-S16), if registered, are also interpreted with at least 10 clusters and use at least 30 as a sensitivity.
- This replaces the wording of P1R4-S3(2)(b) that set the threshold to 30 throughout: 30 is used only as a sensitivity.

## 12 New code (behaviour specifications and unit tests)

All new code is committed with its SHA-256 before it is first used on real data; the fixtures are collected in `checks/test_p1x_fixtures.py` and run on CPUs. [Translator's note: the stamped original names this file; the stamped test files are `checks/test_p1x_splits.py`, `checks/test_p1x_train.py` (section 0) and `checks/test_p1x_analysis.py` (Addenda v2.3b and v2.3c), as Part A decided; no file `test_p1x_fixtures.py` was stamped.]

**N1 `splits/make_resalt_split.py <src dir> <out dir> --salt S [--membership_from DIR]` (X1)**
- **Behaviour.**
  - Reads `train_valid_quelevel.csv` and `test_quelevel.csv` of the source directory and asserts that their uids are disjoint; n_test is the number of source test learners.
  - Splits off the held-out learners and the folds with the hash rules of 3.1; calls pyKT's `generate_sequences` and `generate_window_sequences` to write the five files; copies keyid2idx.json.
  - Writes `resalt_info.json`: salt, N, n_test, N_dev, fold sizes, the SHA-256 of the held-out list, the overlap with the source held-out set, and the counts of tail segments that pyKT drops.
  - With `--membership_from`, membership and row order are taken from that directory (for regression tests only).
  - Reads and writes no prediction.
- **Tests.**
  1. With the original `nips_task34` as membership_from, the five sequence files are field-by-field identical to the original files.
  2. A synthetic pool of 1,003 learners with n_test = 200: the held-out set equals the independent recomputation; fold sizes are (161, 161, 161, 160, 160); two runs with the same salt give byte-identical outputs; another salt changes the set.
  3. Each learner's rows, concatenated, equal the complete sequence.

**N2 `splits/make_gt_fixedT.py <src> <out> --T_from <gt dir>` (X1)**
- **Behaviour.** Row cutting, dropping of L < 3, and the links of the test files are exactly those of `make_gt.py`; only T is taken from `<gt dir>/gt_info.json`. gt_info.json also records `T_mode: "fixed"`, `T_from` and `realized_quantile`.
- **Tests.**
  1. On the original nips_task34 with `--T_from nips_task34_gt70`, the output is byte-identical to the training file of nips_task34_gt70.
  2. On synthetic data the realised quantile is computed correctly.

**N3 `splits/make_min2.py {g2|pg2} ...` (X3)**
- **Behaviour.** As in 5.1. It first asserts "with the restored rows removed, equal to gt70 (or pg70u)", then writes the files.
- **Tests.**
  1. The fixture of the plan: the first two interactions before T, the third exactly at T. The original arm contributes 0 targets, the restored arm 1.
  2. With selectmask = −1 or response = −1 at position 1, nothing is restored; with L = 1, nothing is restored.
  3. With the minimum length set back to 3, the output is byte-identical to that of `make_gt.py` and `make_pg_learner_folds.py`.
  4. The fold mapping of test learners equals that of pg70u.

**N4 `splits/make_early_select.py <src> <gt70 dir> [--gt50 <dir>] <out root> --salt p1x-esel-20261212 --frac 0.2 --clock {as2017|slepemapy}` (X4)**
- **Behaviour.** As in 6.1. Writes the two arm directories, the shared test file, `sel_keys.csv` and `sel_info.json`. sel_info.json contains: salt, N_dev, n_sel, the SHA-256 of the selection-group list, T0, T1, the clock definitions, the numbers of rows / positions / supervised targets per arm and fold, the number of selection events and learners, and the count of each exclusion reason.
- **Tests.**
  1. The clock fixtures of P1R7-MC2 and P1R14-SC2:
     - presentation two minutes before T1 and feedback two minutes after T1: excluded;
     - feedback exactly at T1: excluded;
     - time unknown: excluded;
     - feedback of a predecessor later than the presentation of this item: excluded.
  2. The RL arm has no uid of the selection group; in the PG@T0 arm every kept position has a feedback time < T0.
  3. The test files of both arms have the same md5.
  4. The selection group equals the independent recomputation.

**N5 `ours/kt17_mkc.py` (X5)**
- **Source.** A copy of `kt17_more.py` that keeps only dkt and sakt and adds four switches, `--kc_expand`, `--no_test`, `--max_steps` and `--mem_report`. Without `--kc_expand`, dkt and sakt behave bit for bit as in `kt17_more.py`.
- **Behaviour.** As in 7.1–7.2. It first writes a validation-only record (validation AUC per epoch, best epoch, number of validation responses), then evaluates on the test set. With `--no_test` no test dataset is built.
- **Tests.**
  1. With k_t = 1 the outputs of DKT and SAKT differ from `kt17_more.py` by ≤ 1e−6.
  2. P1R14-SC8: with fixed weights, random state and the label of the current response, only the copies of the answer in the slots of response t itself are changed. The logits of both concepts of response t, ℓ_t and the single-response gradient differ by at most 1e−6. The control, which passes the same-response answer of the first concept to the second (the ordinary causal mask by slot), must differ by more than 1e−6.
  3. P1R12-S1: flipping the answer of a synthetic target item changes the probability of each of its concepts by ≤ 1e−6.
  4. The four-response example of P1R13-SC3: the response-level AUCs are A = 1 and B = 0.75, and A must be selected. Scoring by mixed concepts would give 4/6 and 5/6 and select B; the test confirms that the implementation uses the response level.
  5. The saved (row, pos) keys are those of the first-concept pipeline.
  6. With `--no_test` the path of the test file is not opened (verified with an unreadable dummy file).

**N6 `ours/kt17_tune_q.py` (X6)**
- **Source.** A copy of `kt17_backoff.py` with three switches, `--lr`, `--dropout` and `--emb_size`, effective for both qdkt and qdktb. With all three at their defaults it is bit-identical to `kt17_backoff.py`.
- **Behaviour.**
  - Models and optimiser: QDKTNet(num_q, num_c, emb_size=E, dropout=D), QDKTBack(num_q, num_c, E, D), Adam(lr=L).
  - After training and before the test evaluation it writes `valid_records/<ds>_<model><tag>_f<f>.json`: configuration, validation AUC per epoch, best epoch, best validation AUC, number of validation events, finiteness check. It contains no test quantity.
- **Tests.**
  1. With all three switches at their defaults, the predictions on small synthetic data (CPU, fixed seed) are bit-identical to `kt17_backoff.py`.
  2. Parameter shapes change with E.
  3. The validation record has no test field and is written before the test evaluation (verified with a stub that raises an exception at the test evaluation).

**N7 `p1n/p1x_select_valid.py <out root> <spec> [--write_stage2]` and `p1n/p1x_stage2_wq.sh` (X6, X8)**
- **Behaviour.**
  - Reads only: the validation records of X6; rows 2 and 3 (p and y) of the validation predictions `*_valid_fold0.npy` of X8. From these it computes the question-level AUC.
  - For X6 it first forms the set of candidates valid in both arms, then selects in each arm separately. Tie rules as in 8.2 and 10.2.
  - Writes selection.json (status and validation AUC of each candidate, and the selection) and the second-stage task files (the template with only the configuration and the fold changed).
  - Opens no `plugin_*.json`, log or test prediction.
- **Tests.**
  1. Changing the synthetic test predictions, or the test field of a JSON, does not change the selection.
  2. A candidate that fails in one arm is selected in neither arm.
  3. A tie is resolved first by the earlier best epoch, then by the lower number.
  4. Second-stage task files are byte-identical to the template except for the configuration and the fold.

**N8 `checks/n24_invariants.py` v2.3 (based on `49a590c7…`; X1, X3, X4)**
- **Behaviour.** Adds three modes, resalt, m2 and sel (see 3.3, 5.3, 6.3). The regular expression of arm names only gains `gt70m2|pg70um2|selrl70|selpg50`; rs datasets are recognised by resalt_info.json. The code paths of the existing checks do not change.
- **Tests.**
  1. On every existing arm of the ten benchmarks (not the directories created by this addendum), v2.3 and v2.2 give the same output arm by arm. This regression test is run once before any new directory is created.
  2. These synthetic faults must all give FAIL: a restored row with L = 3; a selection-group learner in the RL arm; a position in PG@T0 with feedback ≥ T0; a held-out set that does not match the salt; a fixed T that differs from the original T.

**N9 `analysis/p1x_shadow_kit.py <spec.json> <manifest(s)> <out kit>` (X1, X6, X8)**
- **Behaviour.** Builds a shadow kit from the specification, containing only the pykt-toolkit/data links, ours_data links and prediction links of the needed benchmarks. Every link target must be in the given manifests with a matching SHA-256, or it is refused. Writes shadow_manifest.json.
- **Tests.**
  1. On the v2.2 fixture kit with an identity specification, the outputs of `p1_rank_horizon.py` and `gt_analyze3.py` are byte-identical to running directly on the fixture kit.
  2. Files outside the manifest and files with a wrong hash are refused.
  3. When only qdkt is replaced, the output changes only in rows that contain qdkt.
  4. The SHA-256 of the learner resample used by H6 is the same when `p1_rank_horizon.py` runs on the shadow kit and on the original kit (8.4).

**N10 `analysis/p1x_newexp.py {pgext|min2|esel|mkc}` and the paired bootstrap over shared original folds (X2–X5)**
- The paired bootstrap should be in the same module as the registered analysis of v2.3, so that P1R7-MC1, P1R9-MC2 and P1R12-MC1 share it.
- **Behaviour.**
  - Reads predictions from the file list resolved from the manifest, checking each SHA-256 when reading.
  - Computes the statistics and intervals of each section on the common keys.
  - Reports per cell the coverage, whether both classes are present, the number of events and learners and of NaN draws, and outputs the verdict label of each section's reading.
- **Tests.**
  1. The example of P1R7-MC1: fixed learners, S = (70, 70, 70, 80, 80), PG = (71, 71, 71, 61, 61). The point difference is +7; the 2.5% quantile is +1 with independent fold draws and −1 with shared fold draws.
  2. min2: in every draw S−G2 + G2−G = S−G (difference ≤ 1e−8).
  3. esel: when both protocols choose the same architecture, the difference is 0 in every draw.
  4. The classification of first attempts on Junyi 2015 agrees on the fixture with `FIRST_ATTEMPT=1` of `p1_rank_horizon.py`.
  5. Insufficient support takes the "not evaluable" branch.

**N11 `p1n/p1x_queue.py [--write] [--release <item>]` (all)**
- **Behaviour.**
  - Generates the task files of sections 3–10 (NAME, ENV, CMD, EST, MEM, [RAM], GPUS, SRC_JOB=-), first into `wq/staging_r1/p1x/<item>/`.
  - Before `--release` it checks four things: the SHA-256 of the copy of this addendum on the author's cluster; the SHA-256 of the new code; all n24 v2.3 checks of the needed directories PASS; the caches have been warmed.
  - A task whose name is already in any queue state is skipped.
  - CPU jobs (Best-LR+) are submitted with `--hold` and released by `cpu_release_once.sh`.
- **Tests.**
  1. The number of tasks a dry run lists equals, item by item, the numbers of section 13.
  2. If any precondition fails, the release is refused.

**N12 `p1n/p1x_add_config.py <arm> <base>` (X1–X4)**
- **Behaviour.**
  - Copies the base entry and changes only dpath.
  - If the directory has no test_window file, points test_window_file_quelevel to test_sequences_quelevel.csv (as in the existing entry of Junyi 2015).
  - Backs up `data_config.json.bak_before_p1x` at the first run; an entry that already exists is not changed.
- **Test.** On a synthetic configuration only new entries are added, and everything else stays byte-identical.

**Reused unchanged (no change, hashes unchanged):**

| Use | Files and SHA-256 |
|---|---|
| Training wrappers | `ours/kt17_plugin.py` `2ace5719…`, `ours/kt17_more.py` `663c3353…`, `ours/kt17_backoff.py` `1e6dc21e…`, `ours/kt17_cokt.py` `4c5dbfe7…`, `ours/kt17_tune.py` `b3dd61de…`, `ours/kt25_bestlrplus.py` `027f079e…` |
| Splits and caches | cluster copies `ours/make_gt.py` `21e423ef…`, `p1n/make_pg_learner_folds.py` `f21a0753…`, `ours/warm_cache.py` `a65a70ee…` |
| Run environment | `ours_cpu.sbatch`; queue worker v7.x; pyKT's DKT, SAKT, QDKTNet, KTQueDataset, split_datasets_que |
| Checks and analysis | v2.2's `n24_invariants.py` `49a590c7…`, `p1_rank_horizon.py`, `gt_analyze3.py`, `pykt_fidelity.py`, `kt_eval_common.py` |

## 13 Jobs

| Item | New splits (CPU: build + warm-up + n24) | GPU tasks | Card type | Measured wall clock of tasks of the same kind (single) | GPU hours (measured / plan estimate) | CPU jobs | Prefix |
|---|---|---|---|---|---|---|---|
| X1 re-splits | 3 + 6 + 1 | 60 (qDKT 30, qdktb 30) | A5000 possible, 2 per card | 1.6–2.6 min | ≤ 3 / 40–180 | Best-LR+ 30 (8 cores, 48 GB, ≤ 1 hour; measured 2–4 min) | 0038 |
| X2 external PG | 2 (128 GB / 64 GB) + 2 + 1 | 20 (DKT 10, AKT 10) | workers with ≥ 64 GB host memory (a5000_ram64 included) | DKT 3–33 min; AKT 40 min – 2.6 hours | ≈ 20–22 / 20–80 | 0 | 0038 |
| X3 G2/PG2 | 1 + 4 + 1 | 40 | A5000 possible | 1.5–2.5 min | ≤ 2 / 10–40 | 0 | 0038 |
| X4 early selection | 1 + 4 + 1 | 40 (selection stage; evaluation stage 0) | ASSISTments 2017 A5000 possible; Slepemapy needs ≥ 64 GB | ASSISTments 2017 2–8 min; Slepemapy 3–52 min | ≈ 12–14 / 30–120 | 0 | 0038 |
| X5 Algebra 2005 expanded | none | 2 smoke tests + 20 | from the memory measured in the smoke tests | first-concept pipeline 1.3–1.8 min; expanded to be measured | ≈ 1–4 / 12–50 | 0 | 0037 (smoke), 0038 |
| X6 qDKT/qdktb retuning | none | 48 (32 + 16) | A5000 possible | 1.6–2.6 min (lr 1e−3) | ≈ 2.5–8 / 20–80 | 0 | 0037 |
| X7 CoKT of H5 | none | 0 (the original tasks rerun if a file is missing, ≤ 20) | A5000 possible | 23–26 min | 0 (worst case about 9) | 0 | 0028 (reruns only) |
| X8 sparseKT search | none | 20 (6 + 14) | A5000 possible | 2.4–8.2 min | ≤ 3 / 10–30 | 0 | 0037 |
| Total | build 7, warm-up 16, n24 4 | 250 (2 smoke tests included) | — | — | ≈ 42–56 / ≈ 140–580 | Best-LR+ 30 (about 16 core hours), plus 27 preparation jobs | — |

**Analysis jobs after the freeze** (CPU partition), about 10 in all, estimated at 10–40 CPU job hours:
- X1: 3 (`p1_rank_horizon`, one per salt);
- X2, X3, X4, X5: 1–2 each (`p1x_newexp`, B = 1,000 or 2,000);
- X6: 1 (`p1_rank_horizon` on a shadow kit);
- X8: 2 (`pykt_fidelity` and `gt_analyze3` on a shadow kit).

**Notes**
- Wall-clock times come from the first and last lines of the logs of completed tasks of the same kind (lines containing AUC removed first). Most of these tasks shared a card with others; the values are for scheduling only.
- The estimates exclude the time to write code and fixtures (about 1–2 development days), which is the real bottleneck.
- This addendum needs no second cluster.

## 14 Questions to be decided before the stamp

These are the questions that Part A answers (decisions Q1–Q14 above).

**Q1 X7.** Agree to: the 20 cells have run and no task is queued again; the author checks the 40 files under the blind permissions; the statements of v2.2 l.49, plan E15 and others, and the status table l.187 are changed as in 9.3(4)?

**Q2 Freeze.**
- (a) The hard upper limit (the draft proposed a number of days before the deadline). Decided in Part A: 2027-01-31 23:59 US Eastern (U19).
- (b) Are X6 and X8 among the trigger conditions of 11.1(a)? (Including them makes the freeze wait for them; not including them would record their readings as "not evaluated".) Decided in Part A: X1–X6 and X8 are included.
- (c) Is 11.1 written directly into v2.2, or into v2.3?

**Q3 Registration tier and order.** Is this addendum published as ADDENDUM_v2_3 (public English version), or merged into v2.2? Does each item aim at tier A of G2, which requires code and fixtures to be committed before the manifest hash? The two options: push v2.2 together with v2.3 after the code is written, with the freeze waiting for these fits; or push v2.2 and freeze at once, with every new experiment in tier B.

**Q4 Salts.** Approve `p1x-rs-20261212-1/2/3` and `p1x-esel-20261212`? They may not change after the stamp.

**Q5 Clock and folds of X4.**
- Confirm that the presentation and feedback times of ASSISTments 2017 and Slepemapy (6.1) agree with the clock table of P1R7-MC2. If that table judges them "unknown", X4 can give only the release-clock version.
- Confirm that the selection group keeps the original development folds, rather than being drawn with rng(13).

**Q6 X5.**
- (a) After expansion, are SAKT's positions numbered by response (keeping the 200-entry position table) or by slot (extending the position table to the largest number of slots)?
- (b) Is the all-event S AUC of the fused version a descriptive column next to the M5 fidelity table (changing no mark)?

**Q7 X6.** Agree that the eight first-stage candidates include the registered configuration c8 and that c8 is refitted; that fold 0 reuses the first-stage fit, so 48 tasks rather than 52; and that the order of candidate numbers is the last tie-break rule?

**Q8 X8.** Included? If so, with the six-candidate grid of P1-22 (`kt17_tune.py` usable unchanged), or extended to eight (which needs a new switch, for example k_index)?

**Q9 Output isolation.** Agree to `ours_results/p1x/` as the root, to the shadow kits, and to the p1x sub-manifest at the freeze and the post-freeze manifest?

**Q10 Paired original-fold bootstrap.** Implemented only once, in the registered analysis module of v2.3, shared by P1R7-MC1, P1R9-MC2, P1R12-MC1 and this addendum?

**Q11 X1.** Confirm that the folds of held-out learners in PG follow the rng(13) rule of pg70u (`make_pg_learner_folds.py` unchanged), and that the 30 Best-LR+ CPU jobs use the pg70u command (48 GB, 8 cores, 1 hour)?

**Q12 X3.** Rows with L = 2 are restored whether the truncation at position 2 was caused by "time ≥ T" or by "missing time" (both are two-interaction prefixes deleted by the minimum-row rule), and counted separately by cause. Confirm?

**Q13 Workers of X2 and X4.** Confirm that some existing a5000 workers have at least 64 GB of host memory (that is, an a5000_ram64 token). Otherwise these tasks fall only on the large cards.

**Q14 Text of the plan.** l.353 (l.363 of the 14:40 version) "queued" becomes "not queued"; E15 is annotated as resting on a premise that does not hold; the statements in A2 and A3 that the CoKT cut-offs were "not run for now" or "not run by design" become "completed on 2026-12-10".

## Stamp record

In the stamped original the fields of this record (review time, final file name and SHA-256, location and file time of the copy on the cluster, decisions on Q1–Q14, commits and SHA-256 of N1–N12) are left blank. The stamp time and SHA-256 are given in the header of this file, the decisions on Q1–Q14 in Part A, and the SHA-256 of the stamped code in section 0, in Addendum v2.3b and in Addendum v2.3c.
