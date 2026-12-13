# Addendum v2.3b

This is the English public version of the stamped Chinese original of Addendum v2.3b. The original was stamped on the author's cluster on 2026-12-12 at 16:32:28 US Eastern time (file time of the read-only copy); its SHA-256 is `d647157b839d304d4d00247bef52c8c7421c44d643160d6ca641a87005995df1`. Where this translation and the stamped original differ, the stamped original prevails. The Chinese text is not reproduced here. Identifiers such as P1R…, E15 and M5 refer to items of the author's internal plan of record and are kept for traceability. Paths are given relative to the development folder on the author's cluster.

This addendum only adds and changes nothing: Addendum v2.3 (SHA-256 `acb45a51…`, 16:25:30 US Eastern) remains in force unchanged.

## 1 Correction of the release script (N11)

- **Problem.** When `p1n/p1x_queue.py` as stamped with v2.3 (`be832413…`, kept read-only and unchanged) checked for duplicates under `--release`, it counted the item's own staging directory as "already staged elsewhere". In the real layout (staging root `wq/staging_r1/p1x`), every task therefore skipped itself. A second problem of the same kind: a rerun task of X7 would also be skipped, because the original task is already in done.
- **What was done at the time (a deviation, recorded).** On 2026-12-12 at 16:26 US Eastern, the author called the four checks of the code stamped with v2.3 (addendum, code, n24, cache) directly; all passed for X5, X6 and X8. The author then moved the 40 task files into `wq/todo` by hand, unchanged: 2 smoke tests of X5, 32 first-stage tasks of X6 and 6 first-stage tasks of X8. The content of the files was not changed.
- **Correction.** The new file `p1n/p1x_queue_v23b.py` replaces the original script for releasing. It differs from the original only in:
  - existing_names gains an exclude parameter, and the release excludes the item's own staging directory (stage2 included);
  - a rerun of X7 is blocked only by todo, running or another staging directory, consistent with `--write`;
  - file names in the documentation and messages.

  The behaviour of `--write` and `--prep` does not change. Tests (on a CPU node): N11 and N7 together 37/37 PASS, including 5 new items of N11-3. The first of these reproduces the problem in the real layout with the read-only original copy; the other 4 verify the corrected behaviour: normal release, no repeated release, rerun of X7, release of stage2.
- Every release of X1–X4 and later uses `p1x_queue_v23b.py`.

## 2 N7 (the selection after the first stage of X6 and X8)

- `p1n/p1x_select_valid.py` reads only the validation records (X6) and rows 2 and 3 of the validation predictions (X8); it opens no `plugin_*.json`, log or test prediction.
  - A candidate is valid only if both hold:
    1. its validation record exists, finite.all and checks.all are true, best_valid_auc equals valid_auc_per_epoch[best_epoch−1] at full precision, and config matches the candidate;
    2. the task NAME is in `wq/done/*/` (matched after removing the `__jobid` suffix).
  - A candidate that is invalid in either arm is excluded in both arms.
  - Tie rule: the earlier best epoch first, then the lower candidate number.
- `p1n/p1x_stage2_wq.sh`: the entry point for releasing the second stage.
- The fixtures include: record present but task not in done; task in done but record missing. Both are judged invalid.

## 3 Code

| File (in the development folder on the author's cluster) | SHA-256 |
|---|---|
| `p1n/p1x_queue_v23b.py` | `816f86559ba6cf85fd68d6362143f3d1d8c48826fdf64ef02cfad12ab66dd20b` |
| `p1n/p1x_select_valid.py` | `012283c750667e59904a7accb02900a8b0a05ca8c847df234be456511d645d78` |
| `p1n/p1x_stage2_wq.sh` | `958e0979412bd0c7152f2185bb5564d88c8a184511e3b779822075c027bf9c53` |
| `checks/test_p1x_analysis.py` (version at this stamp; it changes again when fixtures for N9 and N10 are added, and Addendum v2.3c governs) | `005407b4864c659b0d044181bff7561d9bd8dec708846450be5901d57e779217` |

[Translator's note: the stamped originals of v2.3b and v2.3c give the same SHA-256, `005407b4…`, for the version of `checks/test_p1x_analysis.py` at this stamp and for its final version; the translation reproduces both as stamped.]

N9 (`p1x_shadow_kit.py`) and N10 (`p1x_newexp.py` and the shared bootstrap module) are stamped in the dated Addendum v2.3c and completed before their first use; their first use is after the freeze.
