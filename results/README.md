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

The copies in `analysis/` differ from those versions in comments and docstrings, in the name of the helper module that provides the weighted AUC (`kt_eval_common.py`, whose `wauc` function is identical to the original) and, in `p1_rank_horizon.py`, in the line that puts that module's folder on the import path. They also contain the switches added by [ADDENDUM_v2_1.md](../ADDENDUM_v2_1.md), [ADDENDUM_v2_2.md](../ADDENDUM_v2_2.md) and [ADDENDUM_v2_4.md](../ADDENDUM_v2_4.md); with none of those environment variables set, they run the same code paths as the versions registered in Appendix C. The versions run on the cluster are in `analysis/cluster/`, byte for byte. SHA-256 of the copies in `analysis/`:

| Script | SHA-256 |
|---|---|
| `analysis/gt_analyze3.py` | `b5089294da133dbaee9e9da61aebccdce9acfb6d7a107da31c553f98e8c15b13` |
| `analysis/p1_rank_horizon.py` | `50a3265edb06a4ca6384eb3d37c717a1982b0079e0793abfa2e63d322e6e1e27` |
| `analysis/school_summary.py` | `380428515c1690ca69087dbf113018e1dbfca1c3559f0e0c861a03cd1a0b8396` |
| `analysis/kt_eval_common.py` | `6d8b841d80365c790dfb1207b33441f7a766ce7e679185c1c44cab6c5a2db00d` |

The hashes of the earlier copies are listed in the addenda.

Prediction files and data are not part of the repository.

The ranking file was written by a run with `OUT_SUFFIX=_freeze1200b` (same script, same freeze time, more CPU cores) and renamed; per-dataset runs of the same script gave identical values.
