# Addendum v2.4

Committed to this repository in the push that also adds the input-manifest hash of section 1.6, step 6, of Addendum v2.2, and before any v2 output was read; the commit IDs and times of that push are in NOTES_2026-12-13.md, section 1 (a file cannot name the commit that contains it). Section numbers refer to Addendum v2.2 unless stated.

This addendum is the code that section 8.6 of Addendum v2.2 promises: scripts, fixtures, run definitions and registration tables, with their SHA-256. It adds no hypothesis, statistic, threshold or reading rule. Rules registered after the push of Addendum v2.2 are in Addendum v2.5. The dated notes of 2026-12-13 (NOTES_2026-12-13.md) give the receipts, the freeze and the events of that day.

Here and in Addendum v2.5, "before any v2 output was read" does not include the smoke-test reads disclosed in section 16 (l.909); choice A-7 below states how they are treated.

With none of the new variables set, the changed scripts reproduce the outputs of version 2.1 and of the switches of Addendum v2.2 byte for byte (section 8.3).

## 1. Parts and timestamps

The code was committed in three steps. The first two were committed locally and timestamped by hash before their scripts ran; they are published with this commit.

| Part | Commit | Committed (US Eastern) | Timestamps |
|---|---|---|---|
| v2.4a: checks needed before V2_FREEZE (ADDENDUM_v2_4a.md) | `ffdeaeef13fb451c2e61b47b9de49ffe8fd9e308` | 2026-12-13 08:52:48 | manifest of the seven files, SHA-256 `cb4a95cef7c63a90bc0c7d2d7fc12172aa933c01eadccf3a01ddd4986e556a27`; RFC 3161 token from DigiCert, 13:52:59 UTC, serial `0x9722708689C20303A4BC5D017007BDD9`; OpenTimestamps proof submitted 08:53:07, complete in Bitcoin block 979987 |
| v2.4a-2: refit switch of section 13.2 and two fixes to `freeze_time.py` (ADDENDUM_v2_4a.md) | `939eab8b6bb2f80c9c29eeefc569a257a2a88da9` | 2026-12-13 09:47:22 | manifest of the four files and of the cluster job definition of the refits, SHA-256 `3611cf6aa3231244495129581b5cbe1d41fe6ab14d9174b3905a3f0c2b2e468c`; RFC 3161 token from DigiCert, 14:47:36 UTC, serial `0x7F03EC6FF2C3968925DBEA15377C1A44`; OpenTimestamps proof submitted 09:47:39, complete in Bitcoin block 979994 |
| v2.4b: the rest (this file) | see NOTES_2026-12-13.md, section 1 | see NOTES_2026-12-13.md, section 1 | covered by the second receipt (section 1.6, step 5) |

Three files of v2.4b had to run before this commit: the retry of the 30 X1 Best-LR+ fits under section 4.2(b), its fixture, and the version of `freeze_time.py` that counts directly submitted jobs. They were timestamped by hash before they ran, and the supplement manifest of the retry was timestamped after it (NOTES_2026-12-13.md, sections 5 and 9).

The receipt files are in `registration/receipts_20261213/`: the nine manifests, their RFC 3161 queries and replies, and their OpenTimestamps proofs (NOTES_2026-12-13.md, sections 3 and 5). The job definition listed in the v2.4a-2 manifest (`cluster/refit132.sbatch`) holds cluster paths and is not published; its line in the manifest can be checked only against the author's copy.

## 2. Files of v2.4b

Throughout this addendum, 'the coordinator' is the AI coding-assistant session that coordinated the implementation under the author's delegation; the implementing agents were further sessions of the same assistant. Every implementation decision made up to 19:07 US Eastern on 2026-12-13 (sections 5.1 and 5.2), and the two registration tables of sections 12.13 and 12.16, were reviewed and approved by the author at that time (author review record, timestamped; receipt listed in NOTES). The choices made afterwards (section 5.3, D-63 to D-70 and PR-10) were confirmed by the author separately, at the pre-push confirmation on 2026-12-14 01:04 EST (06:04 UTC).

The files of v2.4a and v2.4a-2 are described in ADDENDUM_v2_4a.md. "Package A–D" below are the four work packages named in code comments.

### 2.1 Files of Addendum v2.2 that change

| File | Change |
|---|---|
| `analysis/gt_analyze3.py` | Switches `FITDRAWS_OUT` (per-fit point values and learner draws for the fold-paired statistics, with `FITDRAWS_MASKS`, `FITDRAWS_BLOCKS`), `CLASS_MAP` (class families of section 6.7), `V24_REG_OUT` (records of H1–H4 with the tail shares of section 6.9, from the same draws) and `V24_MANIFEST` (manifest guard, section 9.3). |
| `analysis/p1_rank_horizon.py` | Switches `RANK_PAIR_DIR` (directional fields of section 4.5), `RANK_PAIR_STEPS` (steps through G), `RANK_PAIR_XSTRATA` (S × PG exposure strata and interactions), `RANK_PAIR_PREFIX` and `RANK_PAIR_PREFIX_UNKNOWN` (prefix classes), `RANK_PAIR_SEEDS` (seed columns), `RANK_PAIR_PUBLISHED` (three-step attribution of published rankings, section 6.4), `FITDRAWS_OUT` and `V24_MANIFEST`. `RANK_PAIR_FOLDBOOT` now draws one set of five original fold indices per benchmark and arm, shared by both arms and every model, as section 8.6 states. |
| `analysis/h5_pool.py` | Under `H5_V24=1`: the assertion that the windows equal `registration/table_6_3.tsv`, the requirement matrix of section 4.4, the two NeurIPS 2020 versions, numbered draws with extreme fills, single-class windows, shared folds, common seeds and shared items (section 6.3); `--lead` computes rule 1. `H5_REF_SUFFIX` checks that the v2.4 pooling reads the same per-cut-off outputs as run E. `H5_DROP_CELLS` removes the windows of a cell that stopped a run (choice C-18). |
| `checks/test_v22_fixtures.py` | New expectations for `RANK_PAIR_FOLDBOOT`. |

### 2.2 Parameters, schemas and shared code

| File | Section | What it does |
|---|---|---|
| `analysis/registered_params.yaml` | 8.7 | The values of section 8.7 and the rosters of sections 4 and 9.4, in a YAML subset whose values are JSON literals. |
| `analysis/params.py` | 8.6 | Reads the parameter file; `assert_agree` stops a script whose constant differs from it. Needs no YAML package. |
| `analysis/v24_schema.py` | | Field lists, enums, validators and the JSON writer of the records that the v2.4 scripts exchange. |
| `analysis/paired_boot.py` | 6.1–6.9 | Random streams, fold and replicate resampling, percentile intervals, NaN rules, tail shares and max-T bounds. |
| `analysis/v24_io.py` | 6.2–6.7 | Loading, event keys, masks and the per-fit draw cache. |
| `analysis/manifest_guard.py` | 9.3, 17 | Inside a registered run: checks the SHA-256 and role of every file read against the manifest and binding, and stops unless the files read equal the files bound to the run. |
| `analysis/v24_interfaces.md` | | The interfaces shared by the v2.4 scripts. Its two references to the author's local decision log point to section 5 (choice D-63). |

### 2.3 Statistics

| File | Section | What it does |
|---|---|---|
| `analysis/paired_v24.py` | 6.2, 6.5, 6.6, 6.7 | From the per-fit draws: the fold-paired H4 interval and rule 3 (U, F, D0, D100, max-T, block contributions), D and its counts, the share of pairs with D > 0, balanced and paired-seed versions, H1 and H2 fold-paired, the headline full-period S−G and S−PG (the input of the title rule), the 25 cells of the main table, school and class intervals, rule 10 per cell. |
| `analysis/make_class_map.py` | 6.7 | Class map of NeurIPS 2020 tasks 3–4 from the raw challenge metadata (answer IDs, answer times, group IDs); reads no prediction. |
| `analysis/secondary_v24.py` | 6.9, rule 17 | Records of the two H6 decision cells with their tail shares, checked against run D; the rule-17 exposure records from `registration/e18/`; `manifest_sums` writes the frozen manifest, and any admitted supplement, as the checksum list that the tools of Addendum v2.3 read (choice C-21). |

### 2.4 Code of Addendum v2.3c published here

The three files below were stamped with Addendum v2.3c, which gives their SHA-256. They are published unchanged and run only through the registered runs of section 4 (choices C-21, D-44).

| File | ID in Addendum v2.3c | What it does |
|---|---|---|
| `analysis/p1x_foldboot.py` | Q10 | Paired bootstrap over the shared original folds. |
| `analysis/p1x_shadow_kit.py` | N9 | Builds and verifies the shadow kits of X1, X6, X8 and of the section 13.2 sensitivity run. |
| `analysis/p1x_newexp.py` | N10 | Analyses of X2–X5. |

### 2.5 Verdicts, text and tables

| File | Section | What it does |
|---|---|---|
| `analysis/verdicts.py` | 1.5, 1.7, 4.3–4.6, 6.8–6.10, 9.5, 12, 16 | H1–H6 (holds, does not hold, not evaluable), missing cells, unread subsets, evidence labels, the verified version, Monte Carlo flags, and the title through `choose_title` of `analysis/title_rule.py` (unchanged). |
| `analysis/text_rules.py` | 7, 8.6 | The sentence each reading rule selects (placement, one-sentence summaries, rules 1, 2, 3, 4, 7, 8, 10, 14, 15, 17 and the title) and the registration completeness table of Appendix A. |
| `paper/gen_tables_v2.py` | 6.11, 7, 8.6 | Tables and macros of the v2 results, only from the output of `verdicts.py`. The v1 `gen_tables.py` is unchanged. |
| `paper/verify_claims_v2.py` | 8.6 | Fails if a result number in the paper comes neither from a macro nor from the whitelist, or if an item of the completeness table has no place or reason. |
| `paper/page_fixture_v2.py` | 7 | Compiles the draft with each verdict changed and checks that the page count and the place of each item do not change. |
| `checks/consistency_v24.py` | 8.6 | Runs `checks/consistency_v22.py` unchanged, then compares the parameter file with sections 8.7 and 9.4, and the rules, thresholds and rosters of the addenda with the code and with the paper draft named by its SHA-256. |
| `analysis/render_v2.py` | 7, 6.11 | Renders the verdicts and records into the LaTeX of the manuscript, with every sentence taken from `registration/sentence_templates_v24.tsv`; it decides nothing and stops unless the inputs it reads equal those that `verdicts.py` read. |
| `checks/render_compile_v2.py` | 7 | Compiles the manuscript with synthetic rendered results and reports errors, undefined references, the title, the page count and the place of every placed item. |

### 2.6 Blinding, freeze, manifest and receipts

| File | Section | What it does |
|---|---|---|
| `analysis/run_registered.py` | 9.1, 9.3, 9.6, 17 | Launcher of every registered run: installed-file hashes, receipt verification, manifest and binding, the run view of the snapshot, key checks of the bound files, the read log and the output header. |
| `checks/blind_keys.py` | 1.3(b), 9.6 | Blind key and label check: reads rows 0, 1 and 3 of a prediction file, never row 2; prints PASS or FAIL and counts. |
| `checks/finite_check.py` | 4.2(d) | Finiteness of files without a write-time attestation, after the manifest hash; counts only. |
| `checks/failed_entries.py` | 4.2, 5.3, 9.6 | Lists the entries that failed a validity check and the cells resolved as failed, for `verdicts.py`. |
| `checks/ledger_v24.py` | 4.2(b), (e), 5.1 | Final ledger of named cells and the training table, from queue and scheduler metadata. |
| `checks/make_manifest.py` | 5.6, 9.2, 9.3, 17 | The manifest job of step 4: input manifest, binding, p1x sub-manifest and the list of later versions, from the capture made at V2_FREEZE; `--supplement` adds an admitted supplement capture (choice D-45). |
| `checks/binding_rules_from_rosters.py` | 17 | Writes `registration/v24_binding_rules.tsv` from the run rosters. |
| `checks/rosters_b.py` | 17 | Input rosters of the package-B runs. |
| `checks/score_digest.py` | 17 | Canonical score digest of a prediction file. |
| `checks/content_digest.py` | 17 | Statistical content digest of a run's records. |
| `checks/registered_manifest.py` | 1.6, 8.6 | Final registered-analysis manifest and the files of the second receipt. |
| `checks/ram_inputs.py` | 1.6, 8.6 | Writes the two input tables of the registered-analysis manifest: the items registered by description, and the SHA-256 of the cluster files that are not in this repository, checked against the hashes stamped in Addenda v2.3 and v2.3b. |
| `checks/verdicts_config.py` | 9.5 | Writes the configuration of `verdicts.py` for the first reading from the run definitions, the V2_FREEZE manifest and the failure records (choice D-52); never written by hand. |
| `checks/verify_receipts.py` | 1.4, 1.6 | Verifies the receipts and writes the record that every reader of real prediction files checks. |
| `checks/release_manifest.py` | 17 | Release manifest, de-labelled release files and replay; removes host names from released headers (choice D-39). |
| `checks/audit_reads.py` | 1.5 | Audit of earlier reads: hit list with file, time and cell, channel coverage, positive-control denominator. Never prints a value. |
| `checks/ednet_threads.py` | 17 | BLAS thread settings of paired EdNet probe fits from configuration records. |
| `checks/v24d_common.py` | | Hashing, US Eastern times, the read log and the gates on real prediction files. |
| `checks/freeze_time.py` | 5.1–5.6 | The v2.4a-2 file (`cadc9e7d…`) with two additions: `--direct-jobs` and `--direct-names` count fits submitted directly with sbatch, outside the queue (choice D-41), and runs after V2_FREEZE are redirected to new paths (choice D-42). V2_FREEZE was not recomputed. |
| `checks/attest_window.py` | 4.2(d) | Lists, from file metadata only, the files written between the push of Addendum v2.2 and the deployment of the write-time attestation (choice D-38). |
| `checks/direct_jobs_audit.py` | 4.2(b), 5.3 | Census of the jobs of Addendum v2.3 and later that were submitted directly: wrapper, whether it can hide a failed command, declared outputs and whether they exist. Metadata only. |
| `checks/capture_addendum.py` | 4.2(b), 5.6 | Supplementary capture of the outputs of a section 4.2(b) retry after V2_FREEZE, with their attestations, under the registered path (choice D-42). |
| `checks/x1_bestlr_retry.sbatch` | 4.2(b) | Job definition of the retry of the 30 X1 Best-LR+ fits: the 30 registered commands, unchanged except the output folder. It holds cluster paths and a partition name and is published as it ran, so that its timestamped SHA-256 can be checked. |
| `checks/d09_manifest_job.sbatch` | 9.1 | Job definition of the manifest job. It holds cluster paths and a partition name and is published as it ran. |
| `scripts/submit_v24.sh` | 9.4 | Prints or submits the registered runs of `registration/v24_runs.tsv` through the launcher; `--mc20k <run_id>` prints the section 6.9 rerun of one run. It names a cluster partition and is published as it ran. |

### 2.7 Checks of section 12

Each check reads only source code, synthetic data, split metadata and records without test scores (section 12). Results are in section 6 below.

| File | Check |
|---|---|
| `checks/c12_scores.py` | 12.1, 12.4, and with `--x3` the training-step check of X3 (Addendum v2.5, rule 7) |
| `checks/c12_fit_inputs.py` | 12.2, 12.3, 12.6 and the loader-cache check of X3 (Addendum v2.5, rule 7) |
| `checks/c12_cokt.py` | 12.5, and 12.1 and 12.4 on the CoKT path |
| `checks/c12_backoff_label.py` | 12.7 |
| `checks/c12_variants.py` | 12.8 |
| `checks/c12_dkt_sakt.py` | 12.9 and the fixture of secondary analysis 13 |
| `checks/c12_same_minute.py` | 12.11 |
| `checks/c12_pret_holdout.py` | 12.12 |
| `checks/c12_timing.py` | 12.13 |
| `checks/c12_nips34_retention.py` | 12.14 |
| `checks/c12_as09_identity.py` | 12.15 |
| `checks/c12_ext_units.py` | 12.16 |
| `checks/c12_supervision_meta.py` | metadata tables of section 10.2 and rule 17 |
| `checks/c12_collect.py` | merges the tables into `registration/c12_results.tsv` and derives one status per cell and check |

Check 12.10 is `checks/c12_bestlr.py` of v2.4a.

### 2.8 Fixtures

All fixtures use synthetic data. In the final run on the cluster, on the files of this commit, every fixture passed: `test_params.py` 89, `test_v24_interfaces.py` 81, `test_v24_stats.py` 60 (library) and 82 (with the kit), `test_v24_h5_h6.py` 78, `test_verdicts.py` 300, `test_verdicts_e2e.py` 53, `test_verdicts_config.py` 5, `test_render_v2.py` 128, `test_v24_d.py` 63, `test_v24_d09.py` 17, `test_v24_guard_e2e.py` 11, `test_v24_guard_chain_e2e.py` 5, `test_v24_chain2_e2e.py` 8, `test_v24_launcher_derived.py` 11, `test_v24_shadow_e2e.py` 12 and `test_x1_retry.py` 9 checks. `checks/consistency_v24.py` found no conflict (94 items: 93 agree, 1 superseded).

| File | Covers |
|---|---|
| `checks/fixtures_v24.py` | synthetic five-fold kit used by the fixtures below |
| `checks/test_v24_interfaces.py` | schemas, streams, keys and the synthetic kit |
| `checks/test_params.py` | parameter file and `assert_agree` |
| `checks/test_v24_stats.py` | statistics of package B |
| `checks/test_v24_h5_h6.py` | H5, rule 1, H6, run definitions and the guard hooks of package C |
| `checks/test_verdicts.py` | verdicts, labels, text rules and tables |
| `checks/test_verdicts_e2e.py` | the H5 pooling runs, rule 1 and `paired_v24.py` run on synthetic inputs for every window of Table 6.3 and read by `verdicts.py`, with the cases in which a missing input must stop it |
| `checks/test_verdicts_config.py` | `checks/verdicts_config.py` on synthetic run outputs |
| `checks/test_render_v2.py` | `analysis/render_v2.py`: templates, rule sentences and the whole chain on three synthetic readings |
| `checks/test_v24_d.py` | blinding, manifest, receipts, audit and digests |
| `checks/test_v24_d09.py` | the manifest job |
| `checks/test_v24_guard_e2e.py` | the manifest guard from launcher to output |
| `checks/test_v24_guard_chain_e2e.py` | a chain of runs whose inputs are outputs of earlier runs |
| `checks/test_v24_chain2_e2e.py` | the registered chains of packages B and C through launcher and guard, compared with direct runs |
| `checks/test_v24_launcher_derived.py` | derived inputs in the launcher |
| `checks/test_v24_shadow_e2e.py` | the shadow-kit chains of Addendum v2.3 and the admission of a supplement |
| `checks/test_x1_retry.py` | the X1 retry, its supplementary capture and the counting of directly submitted jobs |

### 2.9 Registration tables and records

| File | Content |
|---|---|
| `registration/v24_runs.tsv` | Run definitions (section 4 below). |
| `registration/v24_run_rosters.tsv`, `registration/v24_run_rosters_B.tsv` | Inputs each run reads, by pattern. |
| `registration/v24_binding_rules.tsv` | Binding of manifest entries to each run and statistic. |
| `registration/v24_supplements.tsv` | Supplement captures, their SHA-256 and the runs that may read them (choice D-45). |
| `registration/v24_extra_inputs.tsv` | Inputs of the manifest that the capture did not take: training scripts and wrappers, raw sources of the class map, repository tables. Published as it was read; see section 2.11. |
| `registration/v24_writers.tsv` | Path patterns of prediction files and the script that wrote them. |
| `registration/v24_t2_items.tsv` | The items registered by description (section 7 below), with the section of Addendum v2.2 that registers each. |
| `registration/ram_by_description.tsv`, `registration/ram_extra_hashes.tsv` | The two input tables of the registered-analysis manifest, written by `checks/ram_inputs.py`. |
| `registration/sentence_templates_v24.tsv` | Every sentence template of the v2 text (key, template, source, status). |
| `registration/verdicts_config_v24.json`, `registration/verdicts_config_v24_sources.json` | The configuration of `verdicts.py` written by `checks/verdicts_config.py` before the registered runs, as a template that the launcher completes, and the record of its sources. |
| `.gitattributes` | Repository configuration: files stored with their original line endings (`-text`). |
| `registration/read_before_registration.tsv` | Section 16 by cell: 194 cells, 67 marked read. |
| `registration/reference_seeds.tsv` | Seeds of the external references of section 14, by source, table and page. |
| `registration/published_rankings.tsv` | Published model rankings used by the three-step attribution of section 6.4. |
| `registration/l94_disclosed_smoke_reads.tsv` | The smoke-test reads disclosed in section 16 (l.909), one row per cell, with their time windows: the exemption table of choice A-7. |
| `registration/attest_window_20261213.tsv` | Files written between the push of Addendum v2.2 and the deployment of the write-time attestation: none (header only). |
| `registration/c12/*.tsv`, `registration/c12/evidence/*.json` | Results and evidence of the checks of section 12. Published as written; see section 2.11. |
| `registration/c12/cokt_versions.tsv` | The two versions of `kt17_cokt.py` that wrote CoKT fits, and their periods (section 12.5). Published as it is bound; see section 2.11. |
| `registration/c12_results.tsv`, `registration/c12_cells.tsv` | The results of section 12 merged by `checks/c12_collect.py` (1,269 rows), with the fold rows of check 12.10, and one status per cell and check (136 cells). |
| `registration/c12/12.13_text_table.md` | The text part of check 12.13: the three times per benchmark, the materials, configuration and basis of selection, window membership under the two clocks, serving and population eligibility, prepared on the author's behalf and checked against the sources it names. Prepared by the coordinating agent; reviewed and approved by the author on 2026-12-13. |
| `registration/c12/units_12.16_DRAFT.tsv` | Units of the external references (12.16), checked line by line against section 12.16. Prepared by the coordinating agent; reviewed and approved by the author on 2026-12-13. Its first line, which `checks/test_verdicts.py` reads, is unchanged; the file name keeps 'DRAFT' for code-path stability; its content is final and was approved by the author on 2026-12-13. |
| `registration/e18/*` | Metadata tables of section 10.2 and the rule-17 exposure table. |

### 2.10 Cluster copies

`analysis/cluster/v2_4/` holds the cluster copies of `gt_analyze3.py` and `p1_rank_horizon.py`, which differ from the copies in `analysis/` in the lines of section 8.5, and `manifest_guard.py`, identical to `analysis/manifest_guard.py`. On the cluster, `gt_analyze3.py` (`3aba65d4…`) reproduced the frozen v1 outputs byte for byte. `p1_rank_horizon.py` (`322b5577…`), run with the registered command of section 8.3 (`FREEZE_BEFORE="2026-12-10 12:00"`, one benchmark at a time, q = 0.7, B = 500) on the eight v1 benchmarks, gave a merged JSON with the SHA-256 of `results/p1_rank_horizon_q70_freeze1200.json` (`bddcc211…`). This rerun used the copy `322b5577…`, on 2026-12-13, on the frozen v1 inputs. The registered runs use the copies in `analysis/`.

### 2.11 Files published as they ran

The files below hold cluster paths, job numbers, a partition name or names of the author's local files. Each was read by a registered job, is bound by SHA-256 to a record, or is timestamped, so changing its bytes would break that link. They are published unchanged, as the author decided.

| File | What it holds | Why its bytes are kept |
|---|---|---|
| `checks/v24d_common.py` (line 23) | the cluster path of the real kit, which its gate refuses for synthetic runs | imported by the manifest job |
| `checks/test_v24_d.py` (line 137) | the same path, in the fixture of that gate | run with the manifest-job fixtures on the cluster |
| `checks/x1_bestlr_retry.sbatch` | cluster paths, a partition name and a job number | timestamped before the X1 retry (`receipt_x1retry2_manifest.txt`) and run |
| `checks/test_x1_retry.py` | a partition name | timestamped with the retry script and run |
| `checks/d09_manifest_job.sbatch` | cluster paths and a partition name | the job definition of the manifest job |
| `scripts/submit_v24.sh` | a partition name | submits the registered runs |
| `analysis/p1x_shadow_kit.py` | cluster paths without a user name | stamped with Addendum v2.3c |
| `registration/v24_extra_inputs.tsv` (header) | the capture job and a local working file of the author | read by the manifest job |
| `registration/c12/cokt_versions.tsv` (header) | the author's local folders that held the earlier copy of `kt17_cokt.py` | its SHA-256 is recorded in the binding evidence of check 12.5 |
| `registration/c12/evidence/c12_cokt_*.json` (5 files) | job numbers in the file names, cluster paths of the kit in the commands | written by the cluster jobs of checks 12.1, 12.4 and 12.5; the tables of section 12 bind their SHA-256 |
| `registration/receipts_20261213/*_manifest.txt` | job numbers and cluster-relative paths; the two author-review manifests name local working files of the author | timestamped |

## 3. SHA-256

SHA-256 of the files of v2.4b as committed. `checks/doc_hashes.py` recomputes every SHA-256 cited in this addendum, in Addendum v2.5 and in the dated notes, and fails if a row of this table differs from the file. For the four files of Addendum v2.2 that change and for `checks/freeze_time.py`, the hash of the earlier committed version is given in brackets. The four files of Addendum v2.2 are covered by the first receipt with their earlier bytes; those bytes stay in the published commit `9de01ea1`, and this commit replaces them, as Addenda v2.1 and v2.2 did for earlier versions:

| File | Was (first receipt, commit `9de01ea1`) | Is (this commit) |
|---|---|---|
| `analysis/gt_analyze3.py` | `2730102f05e4d9d5621d0a840d027b09ae32a8877eecd3e21f0cf27b50b37c34` | `b5089294da133dbaee9e9da61aebccdce9acfb6d7a107da31c553f98e8c15b13` |
| `analysis/p1_rank_horizon.py` | `21e019523bda10ddd849990e6d6f7e8a1e04c1cafdd221470a3d2beca811b11c` | `50a3265edb06a4ca6384eb3d37c717a1982b0079e0793abfa2e63d322e6e1e27` |
| `analysis/h5_pool.py` | `66cc1a6a8b1d85bff7bb4ba3ac88a6e91346681021a6de27b2a820bdc4be4d49` | `583ef7db26487c347804255c56989044070ff775bace15e41d93968aa7a557d0` |
| `checks/test_v22_fixtures.py` | `db5cfbb47a3c68b2f6dc7164cc660f13da7c692d86495d170abf607707d61ca4` | `e6292883a3d5fc38cf6ba0c73a81f4fb4aa286ed5492c04ded88c6133b5d8129` |

| File | SHA-256 |
|---|---|
| `analysis/gt_analyze3.py` (was `2730102f…`) | `b5089294da133dbaee9e9da61aebccdce9acfb6d7a107da31c553f98e8c15b13` |
| `analysis/p1_rank_horizon.py` (was `21e01952…`) | `50a3265edb06a4ca6384eb3d37c717a1982b0079e0793abfa2e63d322e6e1e27` |
| `analysis/h5_pool.py` (was `66cc1a6a…`) | `583ef7db26487c347804255c56989044070ff775bace15e41d93968aa7a557d0` |
| `checks/test_v22_fixtures.py` (was `db5cfbb4…`) | `e6292883a3d5fc38cf6ba0c73a81f4fb4aa286ed5492c04ded88c6133b5d8129` |
| `checks/freeze_time.py` (was `cadc9e7d…`) | `672dba39a12e78ed0292fdade0b7462410fe757eb67d3f2697b4ebede6af29c2` |
| `analysis/cluster/v2_4/gt_analyze3.py` | `3aba65d4328ed85f834d6b40a8dcd503b6fae9cdc3d6243d4e61b68e92be80a3` |
| `analysis/cluster/v2_4/p1_rank_horizon.py` | `322b55770fb7c9cea4bebee5c0c3148032d82ad28dbb0d6f53f3c6f2f65038d6` |
| `analysis/cluster/v2_4/manifest_guard.py` | `91b6037ed9f24ecbfb528070621b5ef2950fd30d82233d3e7b87db8ab067dd54` |
| `analysis/registered_params.yaml` | `03593f2269d9a92a3b153adfbdfd9f89a6839e186182ddd958e4d40d13363515` |
| `analysis/params.py` | `68c8711b1d4ea9c7a66d1e5502c2aa0efe773b89d27d15b12609de337d7d38fc` |
| `analysis/v24_schema.py` | `652ed7a7097ecad01a380c74b5aa5f04966f7a5b688a6004d6ae9e72a39f4e26` |
| `analysis/v24_interfaces.md` | `c1ed7c532907295c267395ea9897140c7ba1e711b051fdda683e1c582a459c96` |
| `analysis/paired_boot.py` | `ff10f5e8ea5ea3edccf0e723b22ad228148329a3b08bf0973324e549d1b45c7d` |
| `analysis/v24_io.py` | `52b04e39f0035e0a9a2238f8324169443fd0da4b4c177a9694de2d95e6f130be` |
| `analysis/manifest_guard.py` | `91b6037ed9f24ecbfb528070621b5ef2950fd30d82233d3e7b87db8ab067dd54` |
| `analysis/paired_v24.py` | `9255bf019935fa7f3fc1bb5f567ec01810cdffcdd86b45d232909a059cf5eea3` |
| `analysis/make_class_map.py` | `7a97e98282d0472d662c112199c5b3235746257bb2fd3b1fcd704e3b1e5ce7bd` |
| `analysis/secondary_v24.py` | `f4964c8543f432f61864bd9a4fef9c21737d5a7a4b391efab89ca9643e650702` |
| `analysis/p1x_foldboot.py` | `b7e00479377ca4da750c280d68a5a4d2c7ad1b40b4866c164812a051898bd7c8` |
| `analysis/p1x_shadow_kit.py` | `983ba0a07984628b52d674d4d585d9aac0346b23cf2fab61a3d59bbf2fa2c88a` |
| `analysis/p1x_newexp.py` | `3a808c21c9b2b3a81ad5fee5348091a42c54dd76b6fb515271f1df715897a409` |
| `analysis/verdicts.py` | `8197195672d86e25037c62f4f813f40c5fcbda34f8c0b16bdb70c4687d2957a8` |
| `analysis/text_rules.py` | `832d81c4816f28539ad50b9c35019a1cb42ea2d0ae05a4e12508b503c79742e6` |
| `analysis/run_registered.py` | `889e821fb7cfe2779bb2dfb325d978ff72347a3f6b86df6deb08e2ecf634ab66` |
| `paper/gen_tables_v2.py` | `fd30662bc829718c0d816dff08f07b7b8fd302593e5fa060daefed4e2c113c37` |
| `paper/verify_claims_v2.py` | `dd4f0baa4cef344f03e5f83d8d696aa2f40ea7b7cac6c1c87f7283f860e4d9e2` |
| `paper/page_fixture_v2.py` | `c0774115f92298e95b03762a29d3d2483adaf955bad8fa92bfda637e939d0ba8` |
| `checks/consistency_v24.py` | `1b8a38fbd9e2a42d533b1e3925dd910cc4c8b9313b75b7ad07227dd5e9c526d0` |
| `checks/consistency_v24_table.tsv` | `ded3f5450588f9e11720fcaa058d19498c37056fbb9f21e238ea3938d84fae20` |
| `checks/blind_keys.py` | `6d3c3f2ca635fb3031512bf05499515e50743090f2d2592ee864e28e19d159c5` |
| `checks/finite_check.py` | `ff0b990a619625f9dab4d05a282d644d1d80506c8a90741fe2d2ab223547a1cf` |
| `checks/failed_entries.py` | `5f5a38dd65d69d9e6b02f5f7ecbb0ef3141405caa7d414f17e3c9f6991d498fc` |
| `checks/ledger_v24.py` | `6869ac5b4db162b4bdfd136bf8a911f541f0a3fd6a97f1cea684293f4cb07a07` |
| `checks/make_manifest.py` | `7397ed13aaafdebb23fc8764fb995f0f924a12b8902cd04e89aaf8865656c4c9` |
| `checks/binding_rules_from_rosters.py` | `7507382ea614c0a8adf589572985416140a426d3c5cd940761fbd9a990372c51` |
| `checks/rosters_b.py` | `557ec665e570d03963aa1e4581d23aeeb4cbc889f23b84af1e80c22cab6b4e3d` |
| `checks/score_digest.py` | `962bf2888a1cf9c6aaef3508406df02a910e7b2b33e69a9de1b4dd9a608d39e4` |
| `checks/content_digest.py` | `599c13187d7257c4c0de502daf58f9fa155aa7f054a0731953459bdf6a9bb6b8` |
| `checks/registered_manifest.py` | `071918719f07392338050a55c93852cedbcc62bfb4676ee46811719db1ecd1ba` |
| `checks/verify_receipts.py` | `d6943fbf3ef4fbdd10ba8bda844e2755bbe538bc9c691238f62a2ea64134d17a` |
| `checks/release_manifest.py` | `7f391165db38c557ae864dba2f3cfc0850c0c309153c59a81cc3427d315f2014` |
| `checks/audit_reads.py` | `c5732c7e835631dde0feb78053827710e03d6d3712d50cfcc4c733f1cb850054` |
| `checks/ednet_threads.py` | `5ae053e411eab0fc4bd209741ae45ac8e3950715875ff18da7742e133dab3944` |
| `checks/v24d_common.py` | `8d79feec0b4b133d8216bfd24771e2602f8cfc1ab7609a96c6a3fcb2404083dc` |
| `checks/attest_window.py` | `cb3f6991f41ab11aa3f26e97068fa96ac534935d4b79ed83f6570c76227845c0` |
| `checks/direct_jobs_audit.py` | `88883609b8586e20f91a29d6d51eb34adf6e749120c2b5513f3f0c7bb5647199` |
| `checks/capture_addendum.py` | `e072b04063b0ee445724517d67bfafdb466a577b296735c671a552eff3cb1407` |
| `checks/x1_bestlr_retry.sbatch` | `f6d6126ec48002ee6b6cbf79ea30fc08731061cca3407674564323e7e4e0e827` |
| `checks/d09_manifest_job.sbatch` | `45f42c844a19b53e53ffa9a359fa6aa44159d3d9772e134a5b23dd7b998ef16c` |
| `scripts/submit_v24.sh` | `42ef4f51e9196c7ad48a75d243734e5d97f9307f9ab3fd653e62684a68b820de` |
| `checks/c12_scores.py` | `b6f127e4d0656dbbf3816634c37538ca069a49590a30034e669e015bdc2467a9` |
| `checks/c12_fit_inputs.py` | `8e098d712dff7b1bc35f2077f578d0e83f42b826405cc314ed66fc524effad60` |
| `checks/c12_cokt.py` | `874a54ca9f5e54d38257817c55ef62e2bf66d64f1e12864f42439c62f7775bc7` |
| `checks/c12_backoff_label.py` | `465d4a8a6f03ad8280e1fa0784dd48052c240f5f5ed727fb493d4f14b90fe01c` |
| `checks/c12_variants.py` | `131ffba401d566d8f919a4a73c590b2e3e20a0498974375fe7cb2eea740995a7` |
| `checks/c12_dkt_sakt.py` | `301d06ab0a156a4d0baabc9efc155ca59bb21e7cef0def596e417bfabd1bfa50` |
| `checks/c12_same_minute.py` | `abc1d476e760eb001641dbe08ffc742b678c707b7962859428d9f46a3c79a5eb` |
| `checks/c12_pret_holdout.py` | `528b72d96292f9f61455a455ec8baa0d790d38a36b2d0e42fe631da1d5e9915c` |
| `checks/c12_timing.py` | `91cf7f784ad28f6ee041e304d7e972ac873c17200be5229e0874867ebd8b5a79` |
| `checks/c12_nips34_retention.py` | `20d04d3c37bfd19c2b522548b05ba2c5228a832e74ebcad7ec4ff1e7f3b7b25b` |
| `checks/c12_as09_identity.py` | `526bf7ae7ca8f138be4b530bbb042d62a3744d07142effa1dad01960a6780596` |
| `checks/c12_ext_units.py` | `d1bbfd663cdaa0d2ffcc7e288204ad00f9936a118bb6a27c92ac869d32e39ef9` |
| `checks/c12_supervision_meta.py` | `a305548e8a3d102602ec53bb50ff1eb2b93630ddbb914d0145fc3576de5b998b` |
| `checks/c12_collect.py` | `4db386a0c59226b584fca8c930b86422372611a2591a33a802466e4159d7ca76` |
| `checks/fixtures_v24.py` | `1e3dbffe75995045ad0520ff420533234940ceba6c653851778cdc24368d16f3` |
| `checks/test_v24_interfaces.py` | `bc489e2dc83a94cf3f5f1f8d1c04f40204e057c34a90f2a7d5be46648d04b5bd` |
| `checks/test_params.py` | `02b209b7fbb12d0b2502df51671dcdf89d67fa21abc088cea0886c6b93ce56c4` |
| `checks/test_v24_stats.py` | `7d55f18eef5e22466220080c12907364bb7199a2b34e5a7eaa2b88e080394452` |
| `checks/test_v24_h5_h6.py` | `463a046cc02ed131568d4422a1b77d6e2b8e9593379545e179f737a12a3d4760` |
| `checks/test_verdicts.py` | `e8466d31ce411664646556b59202c0a09de11f04c4f03eeb51922851ac278499` |
| `checks/test_verdicts_e2e.py` | `1cbc4b8af9a6ba68c985c4d130db0e26d46799da31a32da6fb06571bcb94ff33` |
| `checks/test_v24_d.py` | `cdfd36c97fb159e9ce1db5c9d460642e880d4dc63a0ec400243ddca88d585d51` |
| `checks/test_v24_d09.py` | `bdc5501cf7d303d9671a5b0e9fd02099860f7b357c0da12dc74665523a01b314` |
| `checks/test_v24_guard_e2e.py` | `9ef35cc69239dc88e9d3267be46f31c9ae5582300ce5377706f485431852c130` |
| `checks/test_v24_guard_chain_e2e.py` | `5b93692ab03f17fbac1083f945ad1f2ca9fb154f10014a303a4a78f48dd77c40` |
| `checks/test_v24_chain2_e2e.py` | `562d4f26b4605a5c9ba57c07eaf9197a743b762003da5db6997f2e0fd79c25b8` |
| `checks/test_v24_launcher_derived.py` | `5a1c550120040bdb93e5def93d55948b2b43d86092578ba59cee5ee758ab1c0b` |
| `checks/test_v24_shadow_e2e.py` | `ba36b86f006f4fd77182dc6319d6c212f090dc35ad684be1b7c5ae6465ca1bd4` |
| `checks/test_x1_retry.py` | `28f889d5e0fd94e28b3d1d0b2efc16dfac2af5962760d94ead62bc22b00046ab` |
| `registration/v24_runs.tsv` | `b46f93849637bbc78e98a961ff97a679b020985b0ca9e9c1a84e3243cf7a11f7` |
| `registration/v24_run_rosters.tsv` | `edb965e5583817f4b7ace6a5ad0f7980562caa4849e994b187fe6d85508e8675` |
| `registration/v24_run_rosters_B.tsv` | `fd7c5d0cc95379c67d64fe54cfddd3b895fe8401d4b3df6c8ec16d45c3437980` |
| `registration/v24_binding_rules.tsv` | `237f3c2a95edab7ee216e3f5dd775a84dba543a911ec4b5644be43335411f322` |
| `registration/v24_extra_inputs.tsv` | `1e4854a90c6dc3929e1436f298eb18ab6656374a3b12b61dbca4af82ced9bdf3` |
| `registration/v24_writers.tsv` | `0e6fb3d735dee038f452355981d55b99cf184a9cee55d777ad35c65fb373033a` |
| `registration/v24_supplements.tsv` | `bde75d9d138afac8014612c8a192dd232c3341ad4490bf89e38c2f6d9bff4477` |
| `registration/v24_t2_items.tsv` | `41aecd8000dab13b4050762180124d23cf728f109d337c497e24fddef8c17d42` |
| `registration/read_before_registration.tsv` | `a95137bdedf59ee8b13d0f0037633f6238119db73f9d455ac8be3ea773f59eb9` |
| `registration/reference_seeds.tsv` | `6e21f88c188bc81bb2f94c9c9b33059b70dd26bae11274aceafeff0b45055efa` |
| `registration/published_rankings.tsv` | `9657f494dcdcd43191f73ec368d2732ed2f48fbcb3161cbfec3ed8d3cdd01bda` |
| `registration/attest_window_20261213.tsv` | `38b860bd662c1bf770cdc6124050127e6d5dc416f96c761d154d2b53872bbe12` |
| `registration/l94_disclosed_smoke_reads.tsv` | `8b8a1362362fe3ea6f6c907202254470cc50c42e4cef7f46a3ba377b1f1f01a9` |
| `registration/c12/12.1.tsv` | `c247fe7bfb5bda138aaef1581b5293898c094e0f18a4cd18aa5212b6b2217583` |
| `registration/c12/12.11.tsv` | `c5372b064975472321bb142e576f61823474a60f5aad9c390d8444696ba2a7d3` |
| `registration/c12/12.12.tsv` | `21681e6c231e0098182dd57ce7ef7f2fddae1323dbcfdaf029d2c41ab2529af3` |
| `registration/c12/12.13.tsv` | `9af45836495a523383812cfb934373e9c62a35fc9e6a93c97d29a155c2cac024` |
| `registration/c12/12.13_text_table.md` | `1630a750db4113eb8690bfd29f2c5634392f6ce1277de1716903e45ffb655d07` |
| `registration/c12/12.14.tsv` | `7ef972902a80eaa199d8e4fcb1850162f2e04695eb9bd156cf57fe1ddc82bf3a` |
| `registration/c12/12.15.tsv` | `af563074f8af8876f0320563f60e8924f7e3bf9779bb9c815c44209a226084ba` |
| `registration/c12/12.16.tsv` | `c77e9ca346124c7266df5e086f547027bd8c998792e122403ae491c0e6fd72d7` |
| `registration/c12/12.2.tsv` | `b609c0c188bbda20af8ce8e9ce362f1aa7d163ff80329252aa9366a4004561db` |
| `registration/c12/12.3.tsv` | `738c130216ae1a8787e70d2b75081c4cfc61837be97e4aff8ddf5e326cc01fdf` |
| `registration/c12/12.4.tsv` | `8d09ae473a3d2d1b5a0d50144cacc4cc81bcd997f83537765e41cf170c5362ad` |
| `registration/c12/12.5.tsv` | `371b95cd624840b5dd9b0fe37fdcf3b9531914a9fe31f7c92fabcb0f5ed49221` |
| `registration/c12/12.6.tsv` | `cde318ef3bf365abf676ef32645aeb8364549d89dc3e83ec7210fed3453d7a1d` |
| `registration/c12/12.7.tsv` | `23773a235f5574f77fed7cc658d328f9496bbd25015b1beff670b1655f8c014b` |
| `registration/c12/12.7_evidence.json` | `d51f9ad7b756de504b32129e5db6fe56da84e8b65814cb81374bfbfd54a4330d` |
| `registration/c12/12.8.tsv` | `c72ef6df229ff61abfe8f11f573d7ecf2e20f4279db8cc597a6e6989242f71d7` |
| `registration/c12/12.8_evidence.json` | `9b112aa451e15f46b93b7e2c597e7d833c801fd55bdd46462c13e7cb67ceb618` |
| `registration/c12/12.9.tsv` | `bdd915f43790750551847370017b649484f6487e5a0559948f086de7538f5d67` |
| `registration/c12/12.9_evidence.json` | `785ff3066408c5aeda354f84dd333601801e38885fa1bf310bcaa46cb82eb695` |
| `registration/c12/E18.tsv` | `15a88b298a2591a087a1f9b096390a857326e101f35b03ba870ec6ec234761f8` |
| `registration/c12/X3.fullpath.tsv` | `4244852addd81ed1c05726cb63b91b86c24999769ff633b2c824c80f8644f2d6` |
| `registration/c12/cokt_versions.tsv` | `3e90a8a228db4284f73da88cc33f13f3e714eb147b91a4862b41139825b26272` |
| `registration/c12/evidence/c12_cokt_binding_evidence_14227831.json` | `ad4993e70575f827e64f8d909f253df69335f967834e29ebac959597f818b81b` |
| `registration/c12/evidence/c12_cokt_fits_evidence_14227744.json` | `74dd7d30b5a63e08c9f3f33fd9f490bb48ba9430af34fe2d6d1f37c079f61dc4` |
| `registration/c12/evidence/c12_cokt_path_evidence_current_14227744.json` | `6c1842783201cc19db82b655aa9ca498c46281fcc64773d96ada8198b560d7f5` |
| `registration/c12/evidence/c12_cokt_path_evidence_pre_pgscope_14227744.json` | `8fca3ee035677055872ed2e0acbefd320da22afae1e62a2754efb91fdb5e8c6b` |
| `registration/c12/evidence/c12_cokt_scores_evidence_14227813.json` | `c87b4aa8d988dc3b03b0c78448b90772b5d0deb73e0fe058f66448be0315c61b` |
| `registration/c12/evidence/c12_fit_inputs_algebra2005.json` | `bd3ec1fcaa5afc9d71b3c8b90c25f8f9d6b516fcdef718673d057c6892334891` |
| `registration/c12/evidence/c12_fit_inputs_assist2009.json` | `cfb2b0b12bf4859f86c9b0f0a3db1f9cd96a8daeef836af2d0b5e100efa0f9ab` |
| `registration/c12/evidence/c12_fit_inputs_assist2012.json` | `525cba0c52288edf02acf3cc254665d0d9772808fd00db371c2d34e0ab907e21` |
| `registration/c12/evidence/c12_fit_inputs_assist2017.json` | `d6829f829aa32c73ca709ae3dcedf152597b8e653df2b4f3c4cea9cbd362f3a5` |
| `registration/c12/evidence/c12_fit_inputs_bridge2algebra2006.json` | `299553b01a2a828fdb77adcce9fd3b2d76584c9f4b466956807250ae99cc072b` |
| `registration/c12/evidence/c12_fit_inputs_ednet.json` | `f46bf8bad7d8b82e62e15ad7dd1f3f20177a0ed90064e0f5e0f39bfa59bbfb62` |
| `registration/c12/evidence/c12_fit_inputs_junyi2015.json` | `62766820ac3d8a457f3e280879cb8dcae8c7320737cd7b498862d8c9bdff01ba` |
| `registration/c12/evidence/c12_fit_inputs_nips_task34.json` | `f4aeaa49f698d385009e095ca84fb221a79c2540fde0aeb909d8f2a0961dd7d1` |
| `registration/c12/evidence/c12_fit_inputs_slepemapy.json` | `75d343c1596046c58e023b5d1e5a9332d3b8dffd8de1c583a79efabd429333db` |
| `registration/c12/evidence/c12_fit_inputs_xes3g5m.json` | `e6e49ae6d57946ac2a7ab5f4f6924a6d4d370ab8c4b178433ba15442c3825e14` |
| `registration/c12/evidence/c12_scores_evidence_14227562.json` | `d17e96262fea64b73794ae0f7d518f3dbea0e674bcf3e16efddd07a8efdd12e8` |
| `registration/c12/evidence/c12_scores_evidence_14227563.json` | `dca551c882065334cc0d396c9797602dcee254cb5584ffe496076549076b77a1` |
| `registration/c12/evidence/c12_scores_evidence_14227564.json` | `9f53dc018b43d875ef3b798dfc089de848ac365959660632839626a80bad29f2` |
| `registration/c12/evidence/c12_scores_evidence_14227805.json` | `81246e1a911aa972ae6e1893ed5d256471db5cb316827c9fd83697950c914bd2` |
| `registration/c12/evidence/x3_training_step_evidence_14227834.json` | `b11431570f4a93cb023940274ce66277f78e409169611ba81fe6094507e900ea` |
| `registration/c12/units_12.16_DRAFT.tsv` | `6a5f5c4ec301b095b4f8e7437fb3fa0f126517a4719d261eec6c8f0f14e5decd` |
| `registration/e18/e18_exposure_records.json` | `f35db231f446cb347291e101f71042b146dc6bb18fc779c1e93177badcb17a99` |
| `registration/e18/e18_learner_shares.tsv` | `5991f33e38e4f23c0709f6d4e396a3fd84e9a7dbcf480d6728ed5c41c0b57560` |
| `registration/e18/e18_retention.tsv` | `11cc9ece7e04fe1aada4e525b311d47030e6291e1cdab58c99484268133356bc` |
| `registration/e18/e18_rule17_exposure.tsv` | `177451c101e16a2731adfabd8b03be39222764aa6c81d58b70891cc375b57cc2` |
| `registration/e18/e18_summary.json` | `ecdb3b85e402deb5585d327e0e3994c81eb37021d7f925b02bb6d0ab4c9c1816` |
| `registration/e18/e18_supervision.tsv` | `3b96e1778037b47d9386d253206e56b6491c961dee9f2a02e80c2ecf320f8204` |
| `checks/doc_hashes.py` | `d7bbffe74f3a3d33d617e36b4ce89322ba7f77d2d94f616787d39ca2a382c89e` |
| `analysis/render_v2.py` | `491cdaeccafe947aae766b9ad763bdde4b5e7540a20f97468d6b32ef0966ab11` |
| `checks/render_compile_v2.py` | `d133dac145872739999b853b2bba028afcc841ea9c84c0a27333a7c28adee631` |
| `checks/test_render_v2.py` | `c479d31ae0f639f3a96cf5c41474ad6c84b93747cfff472470cff929af047e49` |
| `checks/ram_inputs.py` | `1001692ba020ec081b06bcfafa66d0c39a8d0592addd50ea43343392d1af59da` |
| `checks/verdicts_config.py` | `a192c74c49e4d9caf44ada51250db2ff8477ffabea6a99408ed42902d9930cf5` |
| `checks/test_verdicts_config.py` | `72c03d95c7b65f276e34cc68af751c0ed4e61c49e04075c5f01581fefb4a7387` |
| `registration/ram_by_description.tsv` | `9c53a3d94ec5c7befbca27c468297b957b704f9accac3183238f9f157cafa6de` |
| `registration/ram_extra_hashes.tsv` | `66f2239d69303914174606235b8e030525cbfbe0a55262560ec73ea166ceed0e` |
| `registration/sentence_templates_v24.tsv` | `680b840426bdf87d852a8450c1a6efb05613038b8fc78a1e44bcd556be58ac98` |
| `registration/verdicts_config_v24.json` | `0982deea4f046438ffc81540603749539af698ba2209609eaa339fded9f6dfbe` |
| `registration/verdicts_config_v24_sources.json` | `d30080d9ce67bec00ac36c7af5b6726cd72831f329e4834fab17f0db078ce01e` |
| `.gitattributes` (configuration) | `3dc3de07cfd1cd935e8e4b83438c7effc045682b68a0c18215db5012675103a1` |
| `registration/c12_results.tsv` | `41133d071fe291f934a986bdc952271f6b247c083f74e518e7cb707ce4abe677` |
| `registration/c12_cells.tsv` | `0edc398715ed8dd74f18ea8df0fe26c7f112b1df8e8277ce54b23f2ef7baafc9` |

SHA-256 of the receipt files (`registration/receipts_20261213/`):

| File | SHA-256 |
|---|---|
| `registration/receipts_20261213/README_receipts_FreeTSA.txt` | `e7e26d84a704c1e5a202ebb4aa89aeb101dd4743453b31f728ddc351376caea4` |
| `registration/receipts_20261213/receipt_author_review_manifest.txt` | `0af2696bc71ea382f868b080f37d239b42ce42e9591fbed2c9bbc48762619295` |
| `registration/receipts_20261213/author_postreview.tsq` | `35352467e65ee5aa6f312cfe0cc23cd6d88251ac06afb858a798c0aac5d7b278` |
| `registration/receipts_20261213/author_postreview.tsr` | `8463a7a9dbd05613ce65a08f922d199ec0c5cd72c3e007a2be4f81d054290689` |
| `registration/receipts_20261213/receipt_author_postreview_manifest.txt` | `847ccd26ec1e45ac1e28b29e9a5948dd5b5daef2ac88561b9b032188e18fa1e7` |
| `registration/receipts_20261213/receipt_author_postreview_manifest.txt.ots` | `6c671fc100bf722f732254ea63686180409426f5b682bdaf3e9d598486c01d79` |
| `registration/receipts_20261213/author_review.tsr` | `6ed339e4f0163769b583a3bc2d3b0bc3a9a7ea667067e9e70f5b46ffa87d45ea` |
| `registration/receipts_20261213/author_review.tsq` | `9c3ed79ae05c3e94ee45a248ee29c6bfa88e52286d423e6b915003936c2b5e03` |
| `registration/receipts_20261213/receipt1_digicert.token` | `1246a35f375eff3adc6cd22640b029d8aecb2784d611ffecfd993fe99144c349` |
| `registration/receipts_20261213/receipt1_digicert.tsq` | `77f9482eade941c179c4a7cb7822bf4a0603ae1c3e08ff4512f3604a500c6007` |
| `registration/receipts_20261213/receipt1_digicert.tsr` | `46b21049b18439d847c6e2a10cdaefc5589658cfe74594928ab1e4fe5bdc9129` |
| `registration/receipts_20261213/receipt1_freetsa_query_sha512.tsq` | `60e5f3c9665c71f66ecf534b3c2faa9a990016eaf8c5dbe3063b4bc51e9cf415` |
| `registration/receipts_20261213/receipt1_manifest.txt` | `2e0be78332b670eae9847f3220438ebdb9dcd4d5bbeeb74d8a54fe7f4872b990` |
| `registration/receipts_20261213/receipt1_manifest.txt.ots` | `cabc1ae56c836af4af48041431ddd8213272bd773774b4785052999565f76926` |
| `registration/receipts_20261213/receipt1_manifest.txt.pending_20261213.ots` | `73ba225243583033e32dc9b13f13edbdef077ef625f2bcddd7060befdc450255` |
| `registration/receipts_20261213/receipt_v24a2_digicert.tsq` | `f6cda3f18e82ce3dec8ce03143e0a142369e72c7b9b8831c42527bf09928f3b1` |
| `registration/receipts_20261213/receipt_v24a2_digicert.tsr` | `9fad6fcf6afe36430c690faea13575252e49c4302c1ca0a3174f27ef131bfffb` |
| `registration/receipts_20261213/receipt_v24a2_manifest.txt` | `3611cf6aa3231244495129581b5cbe1d41fe6ab14d9174b3905a3f0c2b2e468c` |
| `registration/receipts_20261213/receipt_v24a2_manifest.txt.ots` | `16ad37723da961f038a89e0edd42d24b5382f722ae184c23f7f1b83f3a493ced` |
| `registration/receipts_20261213/receipt_v24a_digicert.tsq` | `28308e41acf03df7aef27f9eb289760a90b94bc15d472a1d84a58e7dbd5e1f0f` |
| `registration/receipts_20261213/receipt_v24a_digicert.tsr` | `829305b970ac24c914d89dd92ac5944293451d7f37f225e95ecb32dfbbe597c1` |
| `registration/receipts_20261213/receipt_v24a_manifest.txt` | `cb4a95cef7c63a90bc0c7d2d7fc12172aa933c01eadccf3a01ddd4986e556a27` |
| `registration/receipts_20261213/receipt_v24a_manifest.txt.ots` | `fded489a8db872f6c5476ad260e6114cea9896ceb8b19ca31ef8eca37e365fdd` |
| `registration/receipts_20261213/receipt_v24a_manifest.txt.pending_20261213.ots` | `6784129a892f655b9bedc083aacb93f88673720c35bc9e5c203022b22c468f5c` |
| `registration/receipts_20261213/receipt_v2freeze_capture_manifest.txt` | `69d8e1ce1fc9a511c5e533e76440930f4d8878196730d27aa29d92a7591b05a0` |
| `registration/receipts_20261213/receipt_v2freeze_capture_manifest.txt.ots` | `458fd190c42bce64903dcfecf598e1a64a124ebfb31f185ccd73e3d8705bb544` |
| `registration/receipts_20261213/receipt_v2freeze_digicert.tsq` | `2926d5d09f750cefad5061e547743849b8224fa06c903ac369fa5c6d72c1ce11` |
| `registration/receipts_20261213/receipt_v2freeze_digicert.tsr` | `66680b2743cbc1096fde98b83fe929fe2a49603c7ae79f699133e6810d9dfa32` |
| `registration/receipts_20261213/receipt_x1retry2_manifest.txt` | `493ce57fbbbc24bd8f7b4d3036e112a99264d0d86ad2811e3194d389f4a8d2fd` |
| `registration/receipts_20261213/receipt_x1retry2_manifest.txt.ots` | `122375bbd3a255264a11e7d419fc158c42eecb0fe4dbabe627150e77c2b5028d` |
| `registration/receipts_20261213/receipt_x1retry2_manifest.txt.upgraded.ots` | `f6796319c076855a64342afc985ae569bb83e4148ec6f143e4adcb7aa7d1b7c8` |
| `registration/receipts_20261213/receipt_x1retry_digicert.tsq` | `744c25b639e75e8f5fbd5ff455f9b5f1d54b810327548196fd9fc2392645d61d` |
| `registration/receipts_20261213/receipt_x1retry_digicert.tsr` | `1282cd418c09f85357e03a83c8093890fd8d276ddf3a3520ffc43f3ae390e89d` |
| `registration/receipts_20261213/receipt_x1retry_manifest.txt` | `53435c0167446d5da6f6d6e66567bcadb6e43ddd40d130d2c4daefe1101786f4` |
| `registration/receipts_20261213/receipt_x1retry_manifest.txt.ots` | `1608ea403db24ad168913f34bfaed169a95f118b1c63675971bdb5e49fc773f9` |
| `registration/receipts_20261213/receipt_x1retry_manifest.txt.upgraded.ots` | `014e86b4837fae59bdd9ccf13d71e3da159d6f851a2e810d8e67703382fddb79` |
| `registration/receipts_20261213/receipt_x1supp_manifest.txt` | `ae7af52796d43d25a543ae9d1a44c6261910fe50c598cf1199d58344c015bfcc` |
| `registration/receipts_20261213/receipt_x1supp_manifest.txt.ots` | `9f9cdedadde9a2352e8aa7e5dc05c4439cadddf95c1f02504706cf469dbedda1` |
| `registration/receipts_20261213/receipt_x1supp_manifest.txt.upgraded.ots` | `2d4c5e9f1ccf59a2d419b441692c33c883d2ce27b27bd0bc04d6df1d21b8df67` |
| `registration/receipts_20261213/x1retry2_digicert.tsq` | `cc8fdeeb6d3f57d248418010db58f2c49c20c14d2b9e0f70b617f3f29235fcd2` |
| `registration/receipts_20261213/x1retry2_digicert.tsr` | `45580649f9bc99fd4da5ea380e1a48cf0d13e7fea75a6447719afa14a398adb4` |
| `registration/receipts_20261213/x1supp_digicert.tsq` | `27b9dcba1b5da8d9cbf29061ce3944c1fa07e350eaa1b2bb1672e43c77ec042f` |
| `registration/receipts_20261213/x1supp_digicert.tsr` | `5da50a2d88a08c20073ad9a87b0f2c4db8b45155b1805d1d4cf3e3ece65ab4c7` |

## 4. Registered runs

`registration/v24_runs.tsv` defines 177 runs, one row each, with the columns run_id, section, script, argv, env, binding_ref, outputs, seed_set, after, on_cell_failure, B and purpose. Every run is started through `analysis/run_registered.py`, which sets `FREEZE_BEFORE` and the run's variables from this table.

| Runs | Rows | Script | Section |
|---|---|---|---|
| A, A2, B, C, D (H6 s0 and all seeds, four benchmarks, q = 0.5 and 0.6), E and its shared-S sensitivity (five cut-offs and the pooling step, s0 and all), F | 98 | as in section 9.4, unchanged | 9.4 |
| `V24_FITDRAWS_<benchmark>`, `V24_FITDRAWS_CL_<benchmark>` | 20 | `gt_analyze3.py` with `FITDRAWS_OUT` | 6.2, 6.5–6.7 |
| `V24_CLASS_MAP` | 1 | `make_class_map.py` | 6.7 |
| `V24_PAIRED` | 1 | `paired_v24.py` | 6.2, 6.5–6.7 |
| `V24_H5FD_<s0\|all>_q<q>`, `V24_H5SFD_<s0\|all>_q<q>` | 20 | the command of run E (and of its shared-S version) with `FITDRAWS_OUT` | 6.3 |
| `V24_H5_<s0\|all>`, `V24_H5S_<s0\|all>` | 4 | `h5_pool.py` with `H5_V24=1` | 4.4, 6.3, 6.7 |
| `V24_LEAD` | 1 | `h5_pool.py --lead` | rule 1 |
| `V24_H6`, `V24_H6_all` | 2 | the command of run D with the v2.4 H6 switches | 4.5, 6.4; secondary 4, 6, 35–37 |
| `V24_REG_H6` | 1 | `secondary_v24.py` | 6.9 |
| `V24_PUBLISHED` | 1 | `p1_rank_horizon.py` with `RANK_PAIR_PUBLISHED` | 6.4 |
| `V24_MANIFEST_SUMS` | 1 | `secondary_v24.py manifest_sums` | inputs of the tools of Addendum v2.3 |
| `V24_X132_SPEC`, `V24_X132_KIT`, `V24_X132` | 3 | `p1x_shadow_kit.py`, then `p1_rank_horizon.py` on the shadow kit in which folds 1–4 of the Best-LR+ PG fits are the refits | 13.2 |
| `V24_X1_rs<k>_SPEC`, `_KIT` and `V24_X1_rs<k>`, k = 1–3; `V24_X6_SPEC`, `V24_X6_KIT`, `V24_X6`; `V24_X8_SPEC`, `V24_X8_KIT`, `V24_X8_FID`, `V24_X8_GAPS` | 16 | `p1x_shadow_kit.py`, then `p1_rank_horizon.py`, `pykt_fidelity.py` or `gt_analyze3.py` on the shadow kit | Addendum v2.3, X1, X6, X8 |
| `V24_X<k>_SPEC`, `V24_X<k>`, k = 2–5 | 8 | `p1x_newexp.py` | Addendum v2.3, X2–X5 |

The column `after` names the runs whose outputs a run reads; the launcher accepts only outputs of those runs, made with the same manifest. The column `on_cell_failure` applies rule 5 of Addendum v2.5. It is `stop` for 38 runs: the ten that need every required cell (the four H6 runs and the four H5 pooling runs, `V24_REG_H6` and `V24_CLASS_MAP`) and the 28 runs on shadow kits and of `p1x_newexp.py`, whose kits cannot drop a single cell (choice D-44). It is `drop_dependent` for the other 139. The reruns of section 6.9 with B = 20,000 are not listed row by row; `scripts/submit_v24.sh --mc20k <run_id>` derives each from its run by a fixed rule: every bootstrap size (argument B, `V22_B`, `CL_B`) set to 20,000, `_mc20k` appended to the output suffix, the same scripts, streams and keys. Every job is a CPU job with an explicit time limit: one day for runs that include Junyi 2015 or Slepemapy, 12 hours for XES3G5M, 6 hours otherwise.

## 5. Implementation choices

Where Addendum v2.2 leaves an implementation open, the code takes the reading closest to the text and least sensitive to the results. Where the text admits two readings that bear on a registered verdict, the reading the text points to is registered; the other is computed and reported as a sensitivity analysis and decides nothing. Code comments cite each choice by its identifier (for example "choice A-13" or "decision log item 7"). The author reviewed and approved every choice of sections 5.1 and 5.2 at 19:07 on 2026-12-13 (NOTES_2026-12-13.md, section 19). The choices D-63 to D-70 and PR-10 of section 5.3 were made afterwards and were approved by the author at the pre-push confirmation on 2026-12-14 01:04 EST (06:04 UTC) (NOTES_2026-12-13.md, section 19).

### 5.1 Choices with a second reading

| ID | Section | Registered reading | Also reported | Status |
|---|---|---|---|---|
| 7, B-12 | 6.1, 6.2, 6.6 | The streams of section 6.1 for every statistic of Addendum v2.2 computed here; the stream of Addendum v2.3c only for X2–X5 | H4 registered interval and headline full-period S−G recomputed with the fold draws of Addendum v2.3c (`p1x_foldboot.py`), equal to them draw by draw within 1e−12 | decided 2026-12-13 (decision log item 7, B-12) |
| 8 | 6.2, 9.5 | H4 seed set "mixed": seed 0 for the new models and Best-LR+, every seed for the probe and the original four models, as section 9.4 does for H2 and H3 | every model at seed 0 | approved by the author (2026-12-13) |
| 10 | 6.9 | Verdicts use B of section 8.7 | flagged cells recomputed with B = 20,000; a different verdict is reported as a disagreement between versions | approved by the author (2026-12-13) |
| 18 | rule 5 | "Days 30–48" is [T + 30 days, T + 48 days), with the half-open convention of section 8.7 used for days 0–7 in the same sentence | [T + 30 days, 2020-03-20 00:00 UTC) | decided 2026-12-13 (decision log item 18) |
| 19 | 4.6, 6.5, 9.5 | H3 is counted on run A's D = (R−G) − (S−R), replicates pooled as in the registered code | the balanced version of section 6.5 (choice A-54) | decided 2026-12-13 (decision log item 19, A-54) |
| 20 | rule 1, 6.3, 6.8 | An undefined benchmark estimate puts the benchmark in u; undefined draws keep their draw numbers and k uses the valid draws | benchmarks whose vote changes between the lowest and highest attainable fills are marked uncertain, with the range [k_low/N, k_high/N] | approved by the author (2026-12-13) |
| 25 | 12.5 | Scope of 12.5 as listed there: CoKT fits of H1 (five main benchmarks, S and PG) and H4 (two benchmarks, S and G), seed 0 | the H5 cut-offs as an extra column of Appendix A: not run; bound by scheduler and file metadata to the version that fails 12.5, so they would be mismatches under 12.5; in the tables they are "not applicable (outside the scope of section 12.5)" | decided 2026-12-13 (decision log item 25, D-32) |
| A-3 | 4.3 | A cell that is not evaluable means H4 or H5 does not hold | "not evaluable" when only such cells keep the hypothesis from holding, in Appendix A only | decided 2026-12-13 (A-3, A-48) |
| A-4 | 1.7, 16 | Evidence label of H4 on the full roster: mixed, because the strata 10–99 and 100+ of the original five models were read and are related proxies | none; prospective evidence is reported separately, for the unread subset (the new models and Best-LR+) | decided 2026-12-13 (A-4) |
| A-6 | 1.5 | An audit hit whose disclosure is undetermined counts as read | labels from disclosed hits only | approved by the author (2026-12-13) |
| A-7, D-68 | 1.7, 16 | The four smoke-test reads disclosed in v2.2 section 16 (l.909) do not trigger l.94; they enter the read set cell by cell (exemption table `registration/l94_disclosed_smoke_reads.tsv`); any other pre-push hit follows A-6, A-7 and D-13 | the literal reading, under which these reads trigger l.94, computed alongside and reported in Appendix A as a sensitivity version | A-7: approved by the author (2026-12-13); its implementation D-68 (section 5.3): approved by the author at the pre-push confirmation on 2026-12-14 01:04 EST (06:04 UTC) |
| A-13, C-7 | rule 1 | A benchmark votes only if all three versions pass: the original analysis, its version with S shared across windows, and the fold-paired version; k, N, u and the range [k/N, (k+u)/N] are reported | the original and the fold-paired versions only | decided 2026-12-13 (A-51, C-18) |
| A-28 | rule 3 | k/8 counts F inside the open interval (−m, +m), m = 0.37 points | ±1 point | approved by the author (2026-12-13) |
| B-14 | 6.7 | Class bootstrap, answer-class version: event weight = count of an independent learner resample × count of the answer class | modal-class count × answer-class count | decided 2026-12-13 (B-14) |
| D-15 | 12(c), 12.10 | The path result of 12.10 covers only fits whose binding to the tested source is shown from scheduler and file metadata; other folds are not verifiable | the path result applied to every fold, written in the reason of each unbound fold | approved by the author (2026-12-13) |
| D-24, D-32 | 12(b), 12(c), 12.5 | The 60 CoKT fold fits in scope are mismatches: both versions of `kt17_cokt.py` were bound to their fits by metadata and both fail the check. They are missing in the verified version; the registered version is unchanged | "not verifiable" if a binding by metadata is not accepted (Appendix A) | decided 2026-12-13 (D-32) |
| D-25 | 12.5 | Term weights estimated on every training interaction, later ones included, count as information not available at query time, so the check fails | weights read as a fixed retrieval setting; not adopted, because 12.5 names a change of candidate order by a later answer as the case to detect. A diagnostic run with all weights set to 1 is kept in the evidence file and has no status | decided 2026-12-13 (D-25) |

### 5.2 Other choices

Items of the decision log (section 4 of the v2.4 work plan):

| ID | Choice | Status |
|---|---|---|
| 5 | Output headers (run ID, script SHA-256, argv, environment, `FREEZE_BEFORE`, manifest SHA-256, package versions, BLAS threads, start and end times, output SHA-256) go into a sidecar file written by the launcher; script outputs are unchanged. The header also records the host; `checks/release_manifest.py` removes it from released headers (choice D-39). | approved by the author (2026-12-13) |
| 6 | Keys are checked twice: the launcher runs `blind_keys.py` on every bound file before the script starts, and the guard inside the script checks hash and role of each file read and the set of files before the first output. | approved by the author (2026-12-13) |
| 9 | p1x files enter the main manifest and the p1x sub-manifest of Addendum v2.3 (G8), each with its attestation status; the X readings use only entries that pass the finiteness check. | approved by the author (2026-12-13) |
| 12 | Table 6.3 is not recomputed; `h5_pool.py` asserts that its windows equal the registered table. | approved by the author (2026-12-13) |
| 13 | New files `gen_tables_v2.py` and `verify_claims_v2.py`; the v1 files stay unchanged so that the v1 tables still replay. | approved by the author (2026-12-13) |
| 14 | The consistency check compares rules, thresholds, rosters and wording rules with the paper draft named by its SHA-256, never result numbers; the draft is not published. | approved by the author (2026-12-13) |
| 15 | The audit window ends at the commit of the manifest hash; the audit runs after the push and before the first reading, and its hits are an input of `verdicts.py`. | approved by the author (2026-12-13) |
| 17 | `RANK_PAIR_FOLDBOOT`: one draw of five original fold indices per benchmark, arm and bootstrap draw, shared by both arms and every model; a pair without all five folds is not evaluable in this version. | approved by the author (2026-12-13) |
| 21 | Section 16 is mapped to cells (hypothesis, model, benchmark, arm, q, statistic); an audit hit that can be placed only in one fold's log marks the whole cell read. | approved by the author (2026-12-13) |
| 22 | Section 12 results are recorded per fold; a cell is a mismatch if any fold is, passes if every fold passes, and is not verifiable otherwise. | approved by the author (2026-12-13) |
| 26 | Two new registration tables, `reference_seeds.tsv` and `published_rankings.tsv`; they are registration content, not new rules. | approved by the author (2026-12-13) |

Choices fixed by the commits of v2.4a and v2.4a-2:

| ID | Choice |
|---|---|
| a1 | The scored domain is that of pyKT's `KTQueDataset` (t ≥ 1, responses at t − 1 and t and selectmask at t not −1), as in `checks/eligibility_table.py`. |
| a2 | Key rows are the rows the writing script selects: fold −1 for test files, the validation fold for validation predictions; a test file with other folds is rejected. |
| a3 | Domains all, post-T, pre-T and first week, with T from the arm's `gt_info.json`. |
| a4, a5 | The 235 unscored post-T keys of ASSISTments 2017 are listed with their reason, without learner IDs. |
| a6 | On the test files of the ten benchmarks the Best-LR+ scoring rule selects the same keys as the declared domain. |
| b1, b3 | The write-time attestation checks the number of scores against the expected number of targets, finiteness, shape and dtype, on the same bytes it hashes; it compares no keys (section 9.6, item 6). |
| b2 | It covers every prediction file the command writes (validation, test, and Best-LR+ test windows). |
| b4, b5 | It runs in the same job right after the fit; a failed attestation is a failed run under 4.2(a) and is not retried automatically; a file the run did not rewrite fails. |
| b6, b7 | The blind ledger is JSON Lines with attestation fields only; the check version is the SHA-256 of `write_attest.py` and `expected_keys.py`. |
| b8 | Once the freeze record exists, a command that would write under a registered output root is refused. |
| c1–c3 | `read_chosen.py` reads only the Best-LR+ summaries of NeurIPS 2020 tasks 3–4 under S and PG, and from `chosen` only setting, C and validation AUC. |
| c4, c5 | A choice the other arm did not try is "not tried"; one tried but not kept is "unknown"; a fold with a missing or inconsistent summary is "not evaluated". |
| c6 | Every run appends one line to the read log. |
| c7 | Refits of section 13.2 are written under `ours_results/p1x/refit132/`. |
| e1–e6 | Check 12.10 runs the registered Best-LR+ source (`027f079e…`) as a program on synthetic data; section 13.4 is triggered only if presentation time, smoothing prior or learner ID fails for NeurIPS 2020 tasks 3–4. |
| e7 | The binding of historical fits to the tested source is reported under 12(c), not used as a failure of 12.10. |
| f1–f8 | Completion for V2_FREEZE: distinct folds by test-prediction path; headers equal to the expected number of targets; no queued job writing the same file; a passing attestation for files written after the push; three failed runs resolve a fold as failed; condition (b) is the later of the push and the verified RFC 3161 time; the freeze record is written once, read-only. |
| f9–f11 | The capture copies and hashes every prediction file under the registered output roots with its version at V2_FREEZE, uses the contemporaneous version record for files changed later, and redirects later runs to new paths. |
| g1 | (v2.4a-2) A cell of section 13.2 requires only its refitted folds. |
| g2 | (v2.4a-2) Template rows of X6 and X8 are expanded into the queue tasks they match; the run stops unless the counts are 16 and 14. |
| h1, h2 | (v2.4a-2) The refit switch lives in a new file, `models/kt25_bestlrplus_fix.py`; it accepts only recipes of the original search grid and marks the recipe as fixed. |
| h3 | (v2.4a-2) The attestation reads the Best-LR+ tag from `TS_SHIFT` as the cluster copy does. |
| h4 | (v2.4a-2) Each refit is one job with the resources of the original fits (8 cores, 8 threads). |

Package B (statistics of `gt_analyze3.py`, `paired_v24.py` and the shared library):

| ID | Choice | Status |
|---|---|---|
| B-1 | One bootstrap draw is the shared learner weights plus one set of five original fold indices; the statistic is the mean over the five drawn fold positions. | approved by the author (2026-12-13) |
| B-2 | Replicates within the drawn folds come from one stream per model and arm, reused by U, F, D0, D100, the masks and the block contributions. | approved by the author (2026-12-13) |
| B-3 | The balanced version and the paired-seed version share their computation; the paired-seed version covers AKT, simpleKT, sparseKT and base qDKT, the balanced version every model. | approved by the author (2026-12-13) |
| B-4 | The balanced H3 with one R and the fold-paired D are the same statistic and are written as two records. | decided 2026-12-13 (decision log item 19) |
| B-5 | H1 common seeds: seeds present in both arms and all five folds, equally weighted within the fold. | approved by the author (2026-12-13) |
| B-6 | New and deterministic models at seed 0; AKT, simpleKT, sparseKT and base qDKT with common seeds paired by ID; no common seed makes the cell not evaluable. | approved by the author (2026-12-13) |
| B-7 | The 25 cells of the main table are the probe and the four original sequence models on the five main benchmarks (parameter file). | approved by the author (2026-12-13) |
| B-8 | Rule 3 uses the eight published implementations of section 4.1 without CoKT; the max-T joint sentence follows rule 3 of Addendum v2.5. | approved by the author (2026-12-13) |
| B-9 | Block contributions of the 3 × 3 exposure classes are rebuilt per draw, with a rebuild error of at most 1e−8. | approved by the author (2026-12-13) |
| B-10 | A record that is not evaluable has B = 0; draws exactly at zero count in the far tail. | approved by the author (2026-12-13) |
| B-11 | `FITDRAWS_OUT` writes point values and draws after the v2.1 statistics, without drawing random numbers; outputs stay byte-identical. | approved by the author (2026-12-13) |
| B-13 | Development learners in both arms must have the same fold. If the check fails, the fold-paired H1 and H2 records and the headline records are not evaluable (missing fold); a registered run without the kit stops. | decided 2026-12-13 (B-13) |
| B-15 | Checks 12.8 and 12.9 run per code path; the binding of historical fits to the wrapper version is a separate row. | approved by the author (2026-12-13) |
| B-16 | Contributing schools are those of test learners with scored events in the statistic's mask; below 30, the leave-one-school-out range is reported. | approved by the author (2026-12-13) |
| B-17 | Records of the registered H1–H4 cells with tail shares come from the same draws as the registered JSON. | approved by the author (2026-12-13) |
| B-18 | Rule 10 is reported per cell; its pooled form is not defined in Addendum v2.2 and is not computed. | decided 2026-12-13 (B-18) |
| B-19 | R, P and LP on common fits use only arms that pass the balance check of section 10.2. | approved by the author (2026-12-13) |
| B-20 | Independent benchmarks for the share of D > 0: each benchmark's draw numbers are permuted once. | decided 2026-12-13 (B-20) |
| B-21 | The registered headline median has a point only; the interval is that of the fold-paired version (section 6.6). | decided 2026-12-13 (B-21) |
| B-22 | Check 12.7 runs the wrapper's forward branch on synthetic rows; historical bindings are not verifiable until shown. | approved by the author (2026-12-13) |
| B-23 | Every kit file read by `gt_analyze3.py` and `paired_v24.py` goes through the guard; `h3_register.tsv` is checked against its hash in section 8.4. | approved by the author (2026-12-13) |

Package A (verdicts, text and the checks 12.11–12.16):

| ID | Choice | Status |
|---|---|---|
| A-1 | A cell is missing unless its five folds (and every specified R draw) are in the manifest at V2_FREEZE without a failed entry. | approved by the author (2026-12-13) |
| A-2 | The H3 point D is taken from run A's two contrasts; its interval from run A's decomposition. | approved by the author (2026-12-13) |
| A-5 | Evidence labels start from H1 and H2 prospective, H3, H5 and H6 mixed, H4 as A-4, and are lowered by audit hits by family and time. | approved by the author (2026-12-13) |
| A-8 | Checks that apply to the verified version: 12.1–12.4 for every fit, 12.5 for the CoKT cells of H1 and H4, 12.8 for sparseKT and DTransformer, 12.15 for ASSISTments 2009; 12.10, 12.11 and 12.13 only for the presentation-time and deployment readings. | approved by the author (2026-12-13) |
| A-9 | A pair stored as "qdkt\|bestlrplus" is mirrored to Best-LR+ minus the other model. | approved by the author (2026-12-13) |
| A-10, A-11 | Unread subsets: H5 pools the unread eligible windows of the original five models; H1 equals the full roster unless the audit finds hits. | approved by the author (2026-12-13) |
| A-12 | Monte Carlo flags only for records with tail shares. | approved by the author (2026-12-13) |
| A-14 | Rule 1 on NeurIPS 2020 uses the windows before 2020-03-20 only. | approved by the author (2026-12-13) |
| A-15 | The all-positive sentence of rule 7 needs every end above zero under each bootstrap. | approved by the author (2026-12-13) |
| A-16 | Rule 8: a difference of exactly −1.5 points is within the margin. | approved by the author (2026-12-13) |
| A-17 | The deployment and presentation-time readings need the rows of 12.10, 12.11 and 12.13 to pass. | approved by the author (2026-12-13) |
| A-18 | 12.16: matched → pass, different → mismatch, unrecorded → not verifiable; 12.16 enters no verdict cell. | approved by the author (2026-12-13) |
| A-19 | 12.13 machine part: label availability passes for released answer, completion or insertion times and is not verifiable for start or order-only times. | approved by the author (2026-12-13) |
| A-20, A-32 | 12.11 is not verifiable on the released data (answer times to the minute, no presentation times). | approved by the author (2026-12-13) |
| A-21, A-33 | 12.12 passes when no test learner appears in the S, G or R fitting rows; arms not built are not applicable. | approved by the author (2026-12-13) |
| A-22, A-60 | `read_before_registration.tsv`: 194 cells, 67 read. The 40 read H3 cells of the original five models count as read as whole pairs, because the R draw read in v1 is not recorded; the 10 read H4 cells are proxy reads (the strata were read, the H4 statistic was never computed). | signed 2026-12-13 (A-22, A-60) |
| A-23 | Display precision: two decimals, more where rounding would give 0 or change the sign. | approved by the author (2026-12-13) |
| A-24, A-56 | Whitelist of `verify_claims_v2.py`: page numbers, citations and counts of registration tables only, each with its reason; a signed, decimal or exponent number is refused; the whitelist is fixed by its SHA-256 before the manifest hash. | decided 2026-12-13 (A-24, A-56) |
| A-25 | Items without code at the commit get the label of section 8.6 in the completeness table. | approved by the author (2026-12-13) |
| A-26, A-27 | H4 and the title read the fold-paired records. | approved by the author (2026-12-13) |
| A-29, A-41 | 12.14 passes: the challenge guide keeps the latest answer to each question before any split. A-41 replaces A-29. | decided 2026-12-13 (A-41) |
| A-30, A-42 | 12.15 uses the stored raw answer IDs of ASSISTments 2009; no new link table. A-42 replaces A-30. | decided 2026-12-13 (A-42) |
| A-31, A-61 | 12.16 compares the external references' concept-level units with the local question-level units; the unit table cites the pyKT code lines it rests on. | signed 2026-12-13 (A-31, A-61) |
| A-34, A-36, A-55 | Page fixture: page count and the page of each of 16 placed items; any move of the end of the main text fails, including a move within the last page. | decided 2026-12-13 (A-55) |
| A-35, A-39 | Reference seeds and published rankings transcribed table by table with version and page. | approved by the author (2026-12-13) |
| A-37 | 12.13 on ASSISTments 2017 uses the eligible cut-offs 0.5, 0.7 and 0.8 only. | approved by the author (2026-12-13) |
| A-40 | 12.13 population eligibility per target: eligible before prediction, only later, or undetermined. | approved by the author (2026-12-13) |
| A-43 | A missing record stops `verdicts.py`: no record at all, a missing headline record for any of the ten benchmarks, or a missing registered H4 record for any of the 22 cells. A record that itself reports a missing fold, a missing cell or a value that is not evaluable is read under section 4.3. A-43 replaces the reading of A-27 for missing records. | decided 2026-12-13 (A-43) |
| A-44 | A record is found only with the exact cut-off; two records under one key stop the run. | decided 2026-12-13 (A-44) |
| A-45 | H4 reads the "mixed" seed set throughout; U, F, D0, D100 and the block contributions of rule 3 come from the same paired draws as the registered H4. | decided 2026-12-13 (A-45) |
| A-46 | The title verdict reports the NaN flags of its inputs and whether the two extreme fills change the label; it does not change the label. | decided 2026-12-13 (A-46) |
| A-47 | When the two interval readings of H4 differ, both versions and the criteria met under each are reported. | decided 2026-12-13 (A-47) |
| A-48 | "Version disagreement" means that one version holds and another does not; the reading of A-3 appears in Appendix A only. | decided 2026-12-13 (A-48) |
| A-49 | The H4 version of Addendum v2 requires a finite value and interval and the same completeness check at V2_FREEZE. | decided 2026-12-13 (A-49) |
| A-50 | The consistency check and `verify_claims_v2.py` accept only the title macro or the literal title that `verdicts.py` chose. | decided 2026-12-13 (A-50) |
| A-51 | Rule 1 in `text_rules.py` follows A-13 and C-7 and is compared benchmark by benchmark with the output of `h5_pool.py --lead`; a difference stops the run. | decided 2026-12-13 (A-51) |
| A-52 | A benchmark is not evaluable for the title if a cell of the six headline models under S or G was incomplete at V2_FREEZE. | decided 2026-12-13 (A-52) |
| A-53 | Before H5 is read, the record files must show a passing Table 6.3 assertion and a passing identity check against run E. | decided 2026-12-13 (A-53) |
| A-54 | The sensitivity of H3 reads the balanced version of section 6.5. | decided 2026-12-13 (A-54) |
| A-57 | H5 version names as written by package C (`shared_items`, common seeds under seed set "common"); H5 records are looked up by window. | approved by the author (2026-12-13) |
| A-58 | The items registered by description (section 7 below) are listed in `registration/v24_t2_items.tsv`; the fixtures check the code against that table. | decided 2026-12-13 (A-58) |
| A-59 | The sentence of rule 10 lists, cell by cell, the cells whose interval has a lower end above zero, with k/n; there is no pooled sentence. | decided 2026-12-13 (A-59) |
| A-62 | The new record keys, macros and configuration keys are registered in `analysis/v24_interfaces.md`. | decided 2026-12-13 (A-62) |

Package C (H5, rule 1, H6 and run definitions):

| ID | Choice | Status |
|---|---|---|
| C-1 | The v2.4 H5 computation is a new run that reads the same files as run E and checks that its per-cut-off outputs equal run E's; `verdicts.py` stops unless both checks are recorded as passing. | decided 2026-12-13 (C-1, A-53) |
| C-2 | Lowest and highest attainable window values are −100 and +100 points. | approved by the author (2026-12-13) |
| C-3 | A single-class window is not evaluable; a renormalised version over two-class windows is reported. | approved by the author (2026-12-13) |
| C-4 | Shared folds and shared items of section 6.3 use streams keyed by benchmark; the shared-fold point is reported next to the registered point. | approved by the author (2026-12-13) |
| C-5 | Common seeds for the original four models only. | approved by the author (2026-12-13) |
| C-6 | NeurIPS 2020 has the version with all eligible windows and the version before 2020-03-20. | approved by the author (2026-12-13) |
| C-8 | See decision log item 17. | approved by the author (2026-12-13) |
| C-9, C-18 | H6 additions: directional fields, steps through G, exposure strata with the support rule of the prefix classes, prefix classes, seed columns. The Bonferroni bound over the H6 interactions uses K = 2 ("over both"), whatever the number of pairs with support. | decided 2026-12-13 (C-9, C-18) |
| C-10, C-18 | Run definitions as in section 4. A pooling run of H5 that stops because of one cell is run again without that cell (`H5_DROP_CELLS`, section 9.6); the cell is missing under section 4.3. | decided 2026-12-13 (C-10, C-18) |
| C-11 | Metadata tables of section 10.2 and rule 17; ASSISTments 2009 has no time column in its S split, so retention and exposure are not verifiable there. | approved by the author (2026-12-13) |
| C-13 | Checks 12.1 and 12.4 run the real wrappers on synthetic data with one line changed from GPU to CPU; 12.2 and 12.6 are not verifiable where no run record binds a fit to its cache. | approved by the author (2026-12-13) |
| C-14 | Three-step attribution of published rankings: all events under S, post-T events under S, post-T events under PG. | approved by the author (2026-12-13) |
| C-15 | `p1_rank_horizon.py`, `h5_pool.py` and `secondary_v24.py` read predictions and derived inputs through the guard. | approved by the author (2026-12-13) |
| C-17 | 12.1 and 12.4 for the probe and Best-LR+ through their own extra test kinds, without code changes. | approved by the author (2026-12-13) |
| C-19 | X3 is also checked through one training step of the DKT and SAKT wrappers on synthetic rows (Addendum v2.5, rule 7). | decided 2026-12-13 (C-19) |
| C-20 | The record file of each v2.4 H5 run carries the Table 6.3 assertion and the identity check against run E in its header. Each reading of rule 1 counts only its own versions; N counts every benchmark with an eligible window. | approved by the author (2026-12-13) |
| C-21 | Run definitions of the section 13.2 sensitivity run and of the runs of Addendum v2.3 on shadow kits (X1, X6, X8) and of X2–X5, as in section 4. | decided 2026-12-13 (C-21) |

Package D (blinding, manifest and receipts):

| ID | Choice | Status |
|---|---|---|
| D-1 | A file passes the blind check if every expected key occurs once with its label and no other key occurs; a Fortran-ordered file fails without being read. | approved by the author (2026-12-13) |
| D-2 | Real prediction files are read only after a passing receipt-verification record for the manifest in use. | approved by the author (2026-12-13) |
| D-3 | A fold file that fails a key or finiteness check is dropped from the run; the cell is then missing and its partial result reported. | approved by the author (2026-12-13) |
| D-4 | The run view copies the snapshot with the modification times of the manifest; `FREEZE_BEFORE` is V2_FREEZE rounded up to the next minute. | approved by the author (2026-12-13) |
| D-5 | Manifest details: split type from the path; a size or hash mismatch in the snapshot stops the manifest job. | approved by the author (2026-12-13) |
| D-6 | Attestation status of an entry: ledger line, awaiting validation (written before the push), not verifiable before deployment, or none. | approved by the author (2026-12-13) |
| D-7, D-29 | Writer scripts from the ledger, else from `registration/v24_writers.tsv`; unresolved writers are listed, not guessed. | decided 2026-12-13 (D-29, D-50) |
| D-8 | Score digest over (row, position) keys and scores in little-endian order, without labels. | approved by the author (2026-12-13) |
| D-9, D-23, D-30 | Binding rules from the run rosters; view inputs are hashed but not counted by the guard. | approved by the author (2026-12-13) |
| D-10 | The registered-analysis manifest hashes committed bytes (`git show HEAD:path`), not working-tree bytes. | approved by the author (2026-12-13) |
| D-11 | The second receipt covers the input manifest, binding, sub-manifests, the manifest job record, a digest of the first receipt and of the v2.4a receipts, and the registered-analysis manifest; upgraded OpenTimestamps proofs are saved under new names. | approved by the author (2026-12-13) |
| D-12 | A receipt counts as timestamped with one verified RFC 3161 reply; the first receipt's OpenTimestamps proof must be complete. | approved by the author (2026-12-13) |
| D-13 | Audit hit families: test AUC, test accuracy and analysis outputs; one hit per cell per record. | approved by the author (2026-12-13) |
| D-14 | Positive-control denominator by job (rule 6 of Addendum v2.5). | approved by the author (2026-12-13) |
| D-16 | A fit without any row for an applicable check counts as not verifiable. | approved by the author (2026-12-13) |
| D-17 | Ledger: repeated jobs ordered by start time; reassignments after out-of-memory, preemption or node failure are not retries. | approved by the author (2026-12-13) |
| D-18 | Content digest with `float.hex()` values. | approved by the author (2026-12-13) |
| D-19 | EdNet thread settings only from configuration records bound to the fit. | approved by the author (2026-12-13) |
| D-20 | Extra inputs enter the manifest only if unchanged since V2_FREEZE; repository files must equal the pushed commit. | approved by the author (2026-12-13) |
| D-21 | The records of the runs of `read_chosen.py` and `c12_bestlr.py` enter the manifest as derived inputs. | approved by the author (2026-12-13) |
| D-22 | Deployment time of the write-time attestation: 2026-12-13 09:03:22 US Eastern. | approved by the author (2026-12-13) |
| D-26 | Retuned prediction files have a role only if `selection.json` selects them. | approved by the author (2026-12-13) |
| D-27 | Release: de-labelled files keep rows 0–2; replay twice in clean directories at different times. | approved by the author (2026-12-13) |
| D-28, D-33 | Guard role names as in `gt_analyze3.py`; view inputs may be read through the guard. | approved by the author (2026-12-13) |
| D-31 | A run reads outputs of earlier runs only if they finished through the launcher on the same manifest. | approved by the author (2026-12-13) |
| D-34 | A non-prediction input that a script reads through the guard is a counted entry and must be read; an input read directly is a view input, hashed when the view is built. | approved by the author (2026-12-13) |
| D-35 | The launcher maps `<kit>` and kit-relative paths in argv and environment to the run view, and repository-relative paths to the installed repository; the header keeps the values of `v24_runs.tsv`. | approved by the author (2026-12-13) |
| D-36 | The four inputs of `V24_CLASS_MAP` are view inputs listed in the package-C roster; the two raw files enter the manifest as extra inputs. | decided 2026-12-13 (D-36) |
| D-37 | Checks 12.1 and 12.4 on the CoKT path run the real retrieval, rebuilding the peer index for every set of reference rows; both versions of `kt17_cokt.py` pass. | approved by the author (2026-12-13) |
| D-38 | The files written between the push (07:56:55) and the deployment of the attestation (09:03:22) are listed from file metadata over the whole window; there are none. | approved by the author (2026-12-13) |
| D-39 | Released headers and texts carry no host or node names and no machine paths; the release check fails if any remain. | approved by the author (2026-12-13) |
| D-40 | The 30 X1 Best-LR+ fits wrote no file: established from names and metadata only, without opening any log. No registered run needs a file that exists only in the sealed folder. | decided 2026-12-13 (D-40) |
| D-41 | `freeze_time.py` also counts fits submitted directly with sbatch; this affects only later freeze decisions, and V2_FREEZE is not recomputed. | decided 2026-12-13 (D-41) |
| D-42 | A section 4.2(b) retry after V2_FREEZE writes to a new root; its outputs are captured under the registered path, with both paths recorded. | decided 2026-12-13 (D-42) |
| D-43 | On a shadow kit, `FREEZE_BEFORE` is the minute after the latest modification time among the linked files; integrity rests on the hashes. | approved by the author (2026-12-13) |
| D-44 | The runs on shadow kits share one overlay view of the snapshot; every link must point to a hashed snapshot copy, extra input or admitted supplement copy; keys, labels and finiteness are checked before the run, and any failure stops it. | decided 2026-12-13 (D-44) |
| D-45 | A supplement is admitted only for the runs named in `registration/v24_supplements.tsv`, and only once its SHA-256 is recorded there. | decided 2026-12-13 (D-45) |
| D-46 | The roster conversion expands braces, writes tool rules for the inputs of the shadow kits and supplement rules for the retry outputs. | approved by the author (2026-12-13) |
| D-47 | A prediction with no role in the manifest takes its role from its file name for the key check before the run; if the name gives none, the check fails. | approved by the author (2026-12-13) |
| D-48 | The launcher creates the output folder of a run, finds derived inputs along the whole chain of earlier runs, and treats a run as a shadow-kit run only if its script is not one of the tools of Addendum v2.3 and its first argument lies in the shadow folder. | approved by the author (2026-12-13) |
| D-50 | The writer table keeps its 11 rules and gets no rule for the outputs of the X1 retry: they are not in the capture, so the manifest job never meets them; the supplement manifest covers them, and the attestation ledger names their writer. | decided 2026-12-13 (D-50) |
| D-51 | The four H5 runs of v2.4 write disjoint record keys. The runs with S shared across windows write only their own version, with its extreme-fill interval inside the record; the derived versions (extreme fills, renormalised, shared folds, shared items) come only from the registered runs; the common-seed version comes only from the all-seed run, for the original four models. The frozen record schema is unchanged. | decided 2026-12-13 (D-51) |
| D-52 | `verdicts.py` stops before reading anything if a required input is missing: runs A, D (seed 0 and all seeds) and E, the lead-rule record, the manifest, and each v2.4 record file exactly once. A cell is missing only if the manifest, without the failed entries, shows it incomplete at V2_FREEZE; a cell that is complete in the manifest but absent from a run output stops the run. `verdicts.py` has no run definition, because it reads no prediction. | decided 2026-12-13 (D-52) |
| D-53 | Sensitivity versions defined only for some cells are reported cell by cell: the paired-seed version of H4 (eight cells) and the common-seed version of H5 (the original four models). Neither gives a verdict or enters the sentence on version disagreement. | decided 2026-12-13 (D-53) |
| D-54 | Two objects of run A with the same benchmark in one seed set stop the run. | decided 2026-12-13 (D-54) |
| D-55 | In rule 1, a benchmark whose median is defined but whose lower end is undefined (every draw NaN) counts in u, in `h5_pool.py` as in `text_rules.py`. | decided 2026-12-13 (D-55) |
| D-56 | If the fold-correspondence check fails, the common-seed column of H1 and the 25 cells of the main table are not evaluable (missing fold), like the other records of section 6.6. | decided 2026-12-13 (D-56) |
| D-57 | Rule 4: while secondary analysis 34, which is registered by description, has no census record, the sentence for H6 not holding uses the template `h6_census_pending`. Rule 17: the exposure sentence is written per benchmark, and no pooled value is formed. | decided 2026-12-13 (D-57) |
| D-58 | Rule 2 uses the evaluability of the title input. The observed range across benchmarks leaves out benchmarks with an incomplete headline cell and names them. | decided 2026-12-13 (D-58) |
| D-59 | New fixture `checks/test_verdicts_e2e.py`, and new cases in `checks/test_verdicts.py`, `checks/test_v24_h5_h6.py` and `checks/test_v24_stats.py` for choices D-51 to D-58 and D-60. | decided 2026-12-13 (D-59) |
| D-60 | `h5_pool.py` selects the windows before 2020-03-20 by the prefix "before" of the closure column of Table 6.3, as `text_rules.py` does (section 8). | decided 2026-12-13 (D-60) |
| D-61 | Each run output named in the configuration of `verdicts.py` is checked against the header sidecar that the launcher wrote: the run ID required by its role, the SHA-256 of its bytes, the manifest and a registered output path. Any mismatch stops the run, so outputs cannot be swapped between roles. | approved by the author (2026-12-13) |
| D-62 | The E18 record file is a required input; its header must name `secondary_v24.py e18_exposure` as its writer. | approved by the author (2026-12-13) |

### 5.3 Choices made after the author's review

These choices were made after 19:07 on 2026-12-13, before any v2 output was read. The author approved D-63 to D-70 and PR-10 at the pre-push confirmation on 2026-12-14 01:04 EST (06:04 UTC). D-71 and D-72 are implementation fixes made after that confirmation; they are not choices and change no registered reading.

| ID | Choice | Status |
|---|---|---|
| D-63 | Comments and strings found by the file-by-file review are cleaned, without any change of logic: local file names, cluster paths, job numbers and Chinese notes that duplicated English ones. `registration/read_before_registration.tsv` is rewritten by the changed `verdicts.py`. Files that ran, are bound or are timestamped keep their bytes (section 2.11). | approved by the author at the pre-push confirmation on 2026-12-14 01:04 EST |
| D-64 | Fixes found when the text was rendered: run F (pyKT fidelity) is a required input of `verdicts.py`, so that rule 8 can be selected; the versions in the disagreement sentence are listed in sorted order; the two templates of each rule-2 sentence differ only by a clause of equal length (l.423); the rule-3 contribution sentence names its benchmark; the census-pending sentence cites registration section 8.6; the rule-1 sentence names the benchmarks whose vote is uncertain; the end-to-end fixture runs `paired_v24.py` with its registered statistics. | approved by the author at the pre-push confirmation on 2026-12-14 01:04 EST |
| D-65 | Rule 2 (l.433): on the benchmarks whose design has Best-LR+, the median of the six headline models and Best-LR+ is reported, with its own fold-paired draws (section 6.6); a summary that includes qdktb is labelled as using this study's back-off. | approved by the author at the pre-push confirmation on 2026-12-14 01:04 EST |
| D-66 | An audit hit that belongs to several families counts for each of them. | approved by the author at the pre-push confirmation on 2026-12-14 01:04 EST |
| D-67 | "The push of Addendum v2.2" is the push of `9de01ea1` (07:57:58 US Eastern), which completed the registered bytes; H1 and H2 use the push of Addendum v2.1. The push of the text alone (07:56:57) would affect only hits in those 61 seconds. | approved by the author at the pre-push confirmation on 2026-12-14 01:04 EST |
| D-68 | The exemption of the smoke-test reads disclosed in section 16, as in choice A-7 (section 5.1), with the table `registration/l94_disclosed_smoke_reads.tsv`; a hit is exempt only if it matches a row field by field and lies inside its time window. | approved by the author at the pre-push confirmation on 2026-12-14 01:04 EST |
| D-69 | Two pairs of sentence templates are shortened (the uncertain votes of rule 1; the clauses of the rule-2 sentences); each pair still differs only by a clause of equal length (l.423). | approved by the author at the pre-push confirmation on 2026-12-14 01:04 EST |
| D-70 | The abstract and the conclusion give the Best-LR+ summary of rule 2 (choice D-65) in a short form of fixed wording, `headline_blr_short`; the introduction keeps the full sentence. | approved by the author at the pre-push confirmation on 2026-12-14 01:04 EST |
| PR-10 | Two repairs of package D: `scripts/submit_v24.sh` passes `--supplement-dir` to the launcher (`42ef4f51…`), and `checks/registered_manifest.py` adds two entries to its default list of files (`07191871…`). | approved by the author at the pre-push confirmation on 2026-12-14 01:04 EST |
| D-71 | `checks/c12_collect.py` skips the metadata tables of `registration/c12/` whose lines start with "#" (`cokt_versions.tsv`, `units_12.16_DRAFT.tsv`); it had read them as result tables, and the merge stopped. | implementation fix after the pre-push confirmation, not a choice |
| D-72 | `checks/verdicts_config.py` also writes the inputs `c12` and `audit_hits` into the configuration of `verdicts.py`; the new argument `--audit-hits` is required for the first reading. | implementation fix after the pre-push confirmation, not a choice |

## 6. Results of the checks of section 12

Counts are rows of `registration/c12_results.tsv`, which `checks/c12_collect.py` merged from the tables of `registration/c12/` and the results of check 12.10: 1,269 rows (pass 353, not verifiable 794, not applicable 15, mismatch 107) and 136 cells in `registration/c12_cells.tsv`. A "path" row is one code path, a "fold" row one fold fit. No check computed or read a test score.

| Check | Unit | Pass | Mismatch | Not verifiable | Not applicable | Note |
|---|---|---|---|---|---|---|
| 12.1 Scores and targets | path | 12 | 0 | 0 | 0 | Includes the two versions of the CoKT path (choice D-37). |
| 12.2 Fit inputs | fold | 0 | 0 | 460 | 0 | Inputs consistent; no run record binds a fit to its cache. |
| 12.3 Test histories | path | 148 | 0 | 0 | 0 | |
| 12.4 Target scores and row length | path | 12 | 0 | 0 | 0 | As 12.1. |
| 12.5 CoKT peers | path | 0 | 5 | 0 | 1 | See below. |
| 12.5 CoKT peers | fold | 0 | 60 | 0 | 10 | The 10 are H5 cut-offs outside the scope of 12.5. |
| 12.6 P, LP and V inputs | fold | 0 | 0 | 280 | 0 | As 12.2. |
| 12.7 Back-off labels | path | 4 | 0 | 4 | 0 | The four rows that are not verifiable are bindings of historical fits to the wrapper version. |
| 12.8 sparseKT selector, DTransformer loss | path | 2 | 0 | 2 | 0 | As 12.7. |
| 12.9 DKT and SAKT inputs | path | 2 | 0 | 0 | 0 | |
| 12.10 Best-LR+ features | path | 15 | 0 | 0 | 0 | Run once after the v2.4a timestamps (`c12_bestlr.py` `458240a1…`); section 13.4 adds no named cell. |
| 12.10 Best-LR+ features | fold | 0 | 0 | 10 | 0 | Best-LR+ on NeurIPS 2020 tasks 3–4, S and PG, five folds each (choice D-15): no metadata binds these fits to the tested source `027f079e…`; each row gives "sensitivity without the binding: pass". |
| 12.11 Same-minute feedback | path | 0 | 0 | 12 | 0 | No presentation times in the release. |
| 12.12 Held-out targets of the pre-T control | path | 46 | 0 | 0 | 4 | R arms not built for Junyi 2015 and Slepemapy. |
| 12.13 Labels consumed in fitting | path | 6 | 0 | 18 | 0 | Pass where the release records answer, completion or insertion times. |
| 12.13 Population eligibility | path | 4 | 30 | 3 | 0 | Mismatch: targets of learners who become eligible only after T. A deployment reading (rule 14, choice A-17) counts a benchmark or window in its numerator only if all its contributing folds pass these checks (l.821), so the benchmarks and windows of these rows are not counted. The text part of 12.13 (times, materials, configuration, window membership under the two clocks, serving, population eligibility) is `registration/c12/12.13_text_table.md`, SHA-256 `1630a750db4113eb8690bfd29f2c5634392f6ce1277de1716903e45ffb655d07`. |
| 12.14 NeurIPS 2020 retention unit | path | 1 | 0 | 0 | 0 | |
| 12.15 ASSISTments 2009 response identity | fold | 50 | 0 | 0 | 0 | |
| 12.16 Units of the external references | path | 0 | 12 | 0 | 0 | Concept-level reference units differ from the local question-level units; 12.16 enters no verdict cell. |
| X3 full path (Addendum v2.5, rule 7) | path | 6 | 0 | 0 | 0 | Two training-step rows (DKT, SAKT) and four loader-cache rows. |
| Section 10.2 and rule-17 tables | fold | 45 | 0 | 5 | 0 | ASSISTments 2009: no time column in the S split. |

Check 12.5. The causal version of CoKT filters candidate peers by time, but its retrieval scores use term weights (idf) counted over every training interaction, as the official CoKT does with the BM25 scoring of its search index. Changing a single peer answer that is not yet available at query time therefore changes the order of the candidates, and the check reports a mismatch on S, G and PG. Both versions of `kt17_cokt.py` that wrote fits were bound to their fits by queue, cache and file times (`registration/c12/cokt_versions.tsv`), and both fail. The 60 fold fits in scope are missing in the verified version; the registered version is unchanged (section 12(a)).

## 7. Items registered by description

The code that decides H1–H6, the title, the evidence labels and the reading gates is in this commit. The items below are not. Under section 8.6 each is labelled "registered by description; code committed after the first v2 reading"; its code, SHA-256 and fixtures are committed before any output of the item is read, and the reading rules that depend on it are treated the same way. The items of Addendum v2.2 in this list are those of `registration/v24_t2_items.tsv`, which the completeness table of `analysis/text_rules.py` uses. The list equals `registration/ram_by_description.tsv`, which enters the registered-analysis manifest.

| Item | Section |
|---|---|
| Rules 5, 6, 9, 11, 12, 13 and 16, and the readings of X1–X8 with the bound ±m | 7, 13 |
| Secondary analysis 2 (revision), with the pair decomposition of rule 6 | 11 |
| Secondary analysis 11 (revision), with the second sparseKT reference of section 14 | 11, 14 |
| Secondary analyses 13, 14, 15, 18, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 38, 39, 40, 41, 42, 43, 44 | 11 |
| Rules 1, 2, 4, 8, 9 and 10 of Addendum v2.5 | Addendum v2.5 |

## 8. Correction and interface changes

Correction (choice D-60). `h5_pool.py` compared the closure column of Table 6.3 with the word "before", whereas the table writes "before 2020-03-20", so the windows of NeurIPS 2020 tasks 3–4 before 2020-03-20 were never selected; it now matches the prefix, which gives the version before closure of section 6.3 its four windows at q = 0.5–0.8 and lets NeurIPS 2020 tasks 3–4 vote in rule 1 (N stays 8), and leaves the registered H5 on ASSISTments 2017 unchanged. The error was found by a fixture on synthetic data, before any v2 output was read.

`analysis/v24_interfaces.md` describes the interfaces as frozen during the work. It was edited only to point its two references to the author's local decision log to section 5 (choice D-63) and to state, in its fourth line, that choice A-62 registers the keys it lists. Three changes apply from this commit:

- In the verdict record, the version entries `paired_seed` and `common_seed` are replaced by the cell-by-cell lists `paired_seed_cells` and `common_seed_cells` (choice D-53).
- A new sentence template, `h6_census_pending` (choice D-57).
- The configuration of `verdicts.py` has required entries; a missing one stops it before it reads anything (choice D-52).
