# Addendum v2.3c

This is the English public version of the stamped Chinese original of Addendum v2.3c. The original was stamped on the author's cluster on 2026-12-12 at 16:46:30 US Eastern time (file time of the read-only copy); its SHA-256 is `f573891389e0f246ec64851e0927a9e59a5f4fd4478b9456d772171fbd252d02`. Where this translation and the stamped original differ, the stamped original prevails. The Chinese text is not reproduced here. Identifiers such as P1R…, E15 and M5 refer to items of the author's internal plan of record and are kept for traceability. Paths are given relative to the development folder on the author's cluster.

This addendum only adds and changes nothing. Addendum v2.3 (`acb45a51…`, 16:25:30 US Eastern) and Addendum v2.3b (`d647157b…`, 16:32:28 US Eastern) remain in force unchanged. This addendum registers the code used by the analyses after the freeze, N9, N10 and the shared bootstrap module, all first used after the freeze; it also records the author's decisions on a few open points of the implementation.

## 1 Code (in the development folder on the author's cluster)

| ID | File | SHA-256 |
|---|---|---|
| Q10 | `analysis/p1x_foldboot.py` (the shared paired bootstrap over the original folds) | `b7e00479377ca4da750c280d68a5a4d2c7ad1b40b4866c164812a051898bd7c8` |
| N9 | `analysis/p1x_shadow_kit.py` | `983ba0a07984628b52d674d4d585d9aac0346b23cf2fab61a3d59bbf2fa2c88a` |
| N10 | `analysis/p1x_newexp.py` | `3a808c21c9b2b3a81ad5fee5348091a42c54dd76b6fb515271f1df715897a409` |
| Test | `checks/test_p1x_analysis.py` (final version; N7, N9, N10 and N11 together 65/65 PASS) | `005407b4864c659b0d044181bff7561d9bd8dec708846450be5901d57e779217` |

[Translator's note: Addendum v2.3b gives the same SHA-256 for the version of this test file at its own stamp; the stamped originals agree, and the translation reproduces the value as stamped.]

Points of the implementation (every difference from the specification is written in the implementation records):
- The new random stream is default_rng([2026, 23, crc32(benchmark), crc32(kind)]), shared by all v2.3 statistics of the same benchmark; wauc is copied from v2.2.
- The shadow kit also links `ours/kt26_significance.py`.
- The resample hash of N9-4 is the learner_resample_sha256 of the H5=1 output, the same W22 that H6 uses. [Translator's note: W22 is not defined in the stamped text. In `analysis/p1_rank_horizon.py` it is the array of test-learner resampling weights of the v2.2 statistics, drawn with `default_rng([2026, 22])` and shared by every arm, model and cut-off.]
- "Within one point" in N10 is judged on the open interval (−1, +1); for mkc, if any fold lacks support the whole cell is "not evaluable"; for esel, the selection is written out and hashed first, and the evaluation comes after.
- The run stops if two roles resolve to the same file.

## 2 The author's decisions

1. **Clock of X4.**
   - P1R7-MC2 only specifies which times the clock table records; it does not judge ASSISTments 2017 or Slepemapy "unknown". pyKT's source code defines the time fields of both benchmarks explicitly: on ASSISTments 2017, timestamps is startTime×1000 and usetimes is timeTaken; on Slepemapy, timestamps is inserted. X4 therefore keeps the version built on the presentation and feedback clocks (section 6.1 of v2.3) and is not rebuilt on the release clock.
   - The qualifier about esel in the output of N10 should read "a retrospective comparison on the feedback clock (defined in section 6.1 of v2.3)", not "on the release clock". This is changed before the first use (after the freeze) and stamped in a dated addendum.
   - The `inserted` field of Slepemapy is recorded only to the second and is converted in the local time zone of the preprocessing machine (daylight saving included); this is stated as a qualification.
2. **MEM=12 of qDKT in X1 and X6.** Two such tasks on one A5000 declare 24 in total, which does not meet the "less than 24" of G7. The worker places a second task by the actual free memory of the card (free − 2), and qDKT on NeurIPS 2020 tasks 3–4 uses far less than its declared value, so the tasks run as usual. This is recorded as a note, not as a deviation.
3. **The freeze manifest (V2_FREEZE).** Besides the prediction files, the manifest also lists the split files that each analysis and the shadow kits read, including the test files, gt_info.json, sel_keys.csv, sel_info.json and resalt_info.json.
4. **The replication sentence of pgext.** Written only when the analysis specification states prechecks.n24 = PASS.
5. **Second stage of X6 and X8.** On 2026-12-12 at 16:45 the author ran `p1x_stage2_wq.sh` (N7 selection rc=0) and then released with `p1x_queue_v23b.py --release --stage2`, without connecting it to the automatic release.
