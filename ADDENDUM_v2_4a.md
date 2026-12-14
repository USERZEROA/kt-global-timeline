# Addendum v2.4a

Committed to this repository on 2026-12-13 at 08:52:48 US Eastern (commit `ffdeaeef13fb451c2e61b47b9de49ffe8fd9e308`, parent `9de01ea1`) and timestamped then, before any of its scripts ran on real files. The timestamps cover the SHA-256 manifest of the seven files below and the commit ID (manifest SHA-256 `cb4a95cef7c63a90bc0c7d2d7fc12172aa933c01eadccf3a01ddd4986e556a27`): an RFC 3161 token from DigiCert, granted 2026-12-13 13:52:59 UTC, serial `0x9722708689C20303A4BC5D017007BDD9`, and an OpenTimestamps proof submitted at 08:53:07 US Eastern. This file is published with the dated note that carries the manifest hash (section 1.6, step 6, of Addendum v2.2). Section numbers refer to Addendum v2.2 unless stated.

This is the first part of the code of Addendum v2.4 (section 8.6): the scripts that must exist before V2_FREEZE. It contains only code, fixtures and their SHA-256. It adds no hypothesis, statistic, threshold or reading rule. The rest of the code of Addendum v2.4 follows in Addendum v2.4b, also before the manifest hash.

## Files

| File | Section | What it does |
|---|---|---|
| `checks/expected_keys.py` | 1.3(b), 4.2(d) | Expected scored keys (row, position, label) and their number, generated from a split file, the fold and the declared scoring domain (all, after T, before T, first week). The scored targets are those of pyKT's `KTQueDataset` and of `checks/eligibility_table.py`. Lists the post-T interactions of a test file that are not scored, key by key, with the reason. Reads split files only. |
| `checks/write_attest.py` | 4.2(d) | Write-time attestation. As a step of the job that writes a prediction file, checks that the file has the (row, position, score, label) layout, that the number of scores equals the expected number of targets and that every value is finite, and appends to the blind ledger the outcome, the version of the check, the identity of the fit and the SHA-256 of the written bytes. Compares no keys (section 9.6, item 6). After V2_FREEZE it refuses a command that would write under a registered output root. |
| `checks/read_chosen.py` | 1.3(d), 13.2 | Prints the `chosen` field (setting, C, validation AUC) of the Best-LR+ summaries of NeurIPS 2020 tasks 3–4 under S and PG and nothing else, from the sealed directory (the S summaries of the frozen v1 analysis, which were not sealed, from their original path). Writes the branch table of section 13.2 and appends one line to the read log on every run. |
| `checks/c12_bestlr.py` | 12.10, 13.4 | Check 12.10 on synthetic data through the Best-LR+ program that wrote the fits: presentation time on NeurIPS 2020 tasks 3–4, the smoothing prior, learner-ID coefficients, and the ordinal path of ASSISTments 2009. Decides whether the fits of section 13.4 are named cells. Its inputs are the Best-LR+ source, `registration/clock_evidence.tsv` and the column names of the ASSISTments 2009 split files; it opens no output of a real fit. |
| `checks/freeze_time.py` | 5.1–5.6, 9.3 | Determines V2_FREEZE from scheduler and queue states, file existence, array headers read with `np.lib.format`, the expected numbers of targets and the write-time attestations; captures the inputs at V2_FREEZE by a hashed, read-only copy, using a contemporaneous version record for files changed later; redirects later runs to new paths. |
| `checks/test_v24a_fixtures.py` | | Fixtures of the five scripts, on synthetic files. |
| `registration/as2017_unscored_keys.tsv` | 1.3(b) | The 235 post-T interactions of the ASSISTments 2017 test file at q = 0.7 that are not scored, key by key (row, position) with the reason, written by `expected_keys.py unscored` from the test file and `gt_info.json` only. Of the 51,903 post-T interactions 51,668 are scored; all 235 others are row starts, so the difference is the input-only first position of each row. |

## Fixtures

`python -I checks/test_v24a_fixtures.py --bestlr-src <folder of kt25_bestlrplus.py and the modules it imports>` runs 76 checks: 14 for `expected_keys.py`, 15 for `write_attest.py`, 13 for `read_chosen.py`, 9 for `c12_bestlr.py` and 25 for `freeze_time.py`. All pass on the copies in this repository and on copies on the cluster. The checks include the fixtures named in sections 1.3(b), 4.2(d), 5.1, 5.6, 9.3, 12.10 and 13.2, and mutated copies of the Best-LR+ source (raw answer times, a prior estimated from the whole history, an input that depends on the learner ID), each of which `c12_bestlr.py` reports as a mismatch. On the test files of the ten benchmarks, the Best-LR+ scoring rule (selectmask 1, stop at the first missing response) selects the same keys as the declared domain.

## SHA-256

| File | SHA-256 |
|---|---|
| `checks/expected_keys.py` | `0d32df85b1fae6178b0aa86088d858bd78a1278499aed5b467ae48f996b42455` |
| `checks/write_attest.py` | `480526719e979f18c20ed8cd4056950d340addae6971f88d2b813e4673cd41b7` |
| `checks/read_chosen.py` | `88dee811a2c4f9dc42f846817df7bc3966d1ed2b21c1d008d9800f310f04e9d0` |
| `checks/c12_bestlr.py` | `458240a11f6d4d03cdbf47f8d53f9aa6aa910558588d606e02f48dacb6b32c2c` |
| `checks/freeze_time.py` | `ae43d37097bacd08af6e03163648fd8ec7f3c809da36c58e64865e3fbe912751` |
| `checks/test_v24a_fixtures.py` | `93398aeeb834ce333f619dfc462974857bd1dde6ecb0e8cc0ce26e6e672e6425` |
| `registration/as2017_unscored_keys.tsv` | `8fa450fbe1709d382c9837739230791850cc7853e36a82858c7b5f27698f2504` |

The Best-LR+ source that `c12_bestlr.py` checks is the cluster copy of `kt25_bestlrplus.py` with SHA-256 `027f079e6afdad954f3105282489c3981a747089c64bf2f16458cdcbba029dc5` (Addendum v2.3, "Reused unchanged"); a source with another hash cannot pass check 12.10.

## Use before V2_FREEZE

`write_attest.py` wraps every Paper 1 fit that runs from now on. `read_chosen.py` and `c12_bestlr.py` run once each after the timestamps above exist; until both have run, condition (a) of section 5.3 does not hold. Their outputs, and any fit they call for, are recorded with the manifest. `freeze_time.py` then determines V2_FREEZE and captures the inputs at that time.

## Addendum v2.4a-2

Committed on <date, US Eastern> (commit <commit ID>) and timestamped then (RFC 3161 token <identifier>, OpenTimestamps proof <identifier>), after the first runs of the scripts above and before any fit or run that uses it. It changes three files of Addendum v2.4a and adds one.

`read_chosen.py` (2026-12-13 09:03 US Eastern) found that S and PG chose different Best-LR+ recipes on folds 1–4 of NeurIPS 2020 tasks 3–4 at q = 0.7, so section 13.2 calls for four PG refits with S's recipe: fold 1 with setting eedi and C = 10, fold 2 with ednet and C = 1, folds 3 and 4 with eedi and C = 1. Fold 0 reuses the original PG file. `c12_bestlr.py` passed every part of check 12.10 on the registered source, so section 13.4 adds no named cell. The first run of `freeze_time.py status` showed two errors, corrected here.

| File | Change |
|---|---|
| `models/kt25_bestlrplus_fix.py` (new) | The Best-LR+ source that wrote the fits (cluster copy, SHA-256 `027f079e…`) with one switch, `--fix_setting <name> --fix_C <value>`, which skips the search and fits the given recipe on the fold's training rows. The validation predictions, test predictions and summary are written as before, under the same tag, and the summary marks the recipe as fixed. Without the switch every output is byte-identical to that of `027f079e`. The registered file keeps its path and hash because the existing fits and check 12.10 are bound to it. |
| `checks/freeze_time.py` | A cell of section 13.2 now requires only its refitted folds. Before, it required five folds and could never be complete. The second-stage template rows of X6 and X8 in `registration/named_cells_v23_experiments.tsv` are now expanded into the queue tasks that match them, and each task is required by its test-prediction file. The run stops unless the expansion gives the designed counts, 16 for X6 and 14 for X8. Before, the seven template rows were unresolved and held the freeze. |
| `checks/write_attest.py` | Accepts `kt25_bestlrplus_fix.py`. The Best-LR+ tag now follows `TS_SHIFT` as the cluster copy reads it: unset gives `_ts0`, and `NO_TS=1` adds `_nots`. |
| `checks/test_v24a_fixtures.py` | Adds fixtures for the three changes. |

Fixtures: 90 checks pass (D01 14, D02 17, D05 13, D08 25, the two corrections 6, E10 9, `kt25_bestlrplus_fix.py` 6), on the copies in this repository and on copies on the cluster. Without its switch, `kt25_bestlrplus_fix.py` gives byte-identical outputs to `027f079e` on synthetic data with five folds and with one fold. With the switch, the summary records the given recipe. Fixing the recipe that the search selected reproduces the predictions byte for byte. On one cell of the frozen v1 analysis (Best-LR+ on ASSISTments 2009, S, fold 0), rerun on the cluster to a temporary folder, `kt25_bestlrplus_fix.py` without its switch wrote the same bytes as `027f079e` run in the same job, for the validation predictions, the test predictions and the summary. Neither rerun matches the archived v1 files byte for byte; the cause, which concerns `027f079e` itself and its environment, is not yet established.

| File | SHA-256 |
|---|---|
| `models/kt25_bestlrplus_fix.py` | `bdb6c0509d85a041989835217e8d85242b4064e5c4d5001bb8b54a328e738905` |
| `checks/write_attest.py` | `db642832c272d1d27d79c55f8e53421d362b9ae9e6bd9e5f30f34ffb00be7592` |
| `checks/freeze_time.py` | `cadc9e7d22aba533a8e281312b6a7159a9e6359b7201e7cb9bd65507aaa5201b` |
| `checks/test_v24a_fixtures.py` | `d261372c2406c58bfec8a89c7d067a6e14e6b18cbb8e0b6e7520820e7f10c30a` |
