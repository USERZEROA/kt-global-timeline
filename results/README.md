# Frozen results

The numbers in the paper come from the predictions that existed on 2026-12-10 at 12:00 US Eastern time. The analysis scripts read the environment variable `FREEZE_BEFORE="2026-12-10 12:00"`, which makes them ignore prediction files written later. The comparison is evaluated in the machine's local time zone.

The outputs of that freeze go in this folder:

| File | Script | Used for |
|---|---|---|
| `gt_an3_freeze_q60.txt`, `gt_an3_freeze_q70.txt`, `gt_an3_freeze_q80.txt` | `analysis/gt_analyze3.py` | gap, decomposition, item cold start, cut-off table |
| `p1_rank_horizon_q70_freeze1200.json` | `analysis/p1_rank_horizon.py` | rankings, negative control, horizon, cohort, first attempts |
| `school_freeze1200.json` | `analysis/school_summary.py` | school-grouped split |

`scripts/06_analyze.sh` writes the same outputs under the names `gt_an3_q{60,70,80}.txt`, `p1_rank_horizon_q70.json` and `school.json`.

## Scripts that produced the frozen outputs

The frozen outputs were produced by the versions of the three analysis scripts whose SHA-256 hashes begin with the values given in the paper's Appendix C:

| Script | SHA-256 of the version that produced the frozen outputs (first 16 hex digits) |
|---|---|
| `gt_analyze3.py` | `67b761f23e13ba78` |
| `p1_rank_horizon.py` | `84a2acc37b45448f` |
| `school_summary.py` | `044fc9289ade2be7` |

The copies in `analysis/` differ from those versions only in comments and docstrings, and in the name of the helper module that provides the weighted AUC (`kt_eval_common.py`, whose `wauc` function is identical to the original). Every other executable line is unchanged. SHA-256 of the released copies:

| Script | SHA-256 |
|---|---|
| `analysis/gt_analyze3.py` | `fc6d70dd3132297f47ae1bbab619c6f2fc58485f79b89e85862c3b55c1bd8e04` |
| `analysis/p1_rank_horizon.py` | `433d4e59afb68eaa6e15ddbf02cd745ff9c7e53a0edd78da5021ff3965c30c42` |
| `analysis/school_summary.py` | `380428515c1690ca69087dbf113018e1dbfca1c3559f0e0c861a03cd1a0b8396` |
| `analysis/kt_eval_common.py` | `6d8b841d80365c790dfb1207b33441f7a766ce7e679185c1c44cab6c5a2db00d` |

These hashes are for the copies after the changes listed in [ADDENDUM_v2_1.md](../ADDENDUM_v2_1.md); with none of its environment variables set, they run the same code paths as the hashes registered in Appendix C.

Prediction files and data are not part of the repository.

The ranking file was written by a run with `OUT_SUFFIX=_freeze1200b` (same script, same freeze time, more CPU cores) and renamed; per-dataset runs of the same script gave identical values.
