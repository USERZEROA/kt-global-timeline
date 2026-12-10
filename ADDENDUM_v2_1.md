# Addendum v2.1

Written on 2026-12-10 and committed to this repository before any of the results listed in [ADDENDUM_v2.md](ADDENDUM_v2.md) was analysed. It removes one conflict between Addendum v2 and the analysis code, adds three switches to the analysis scripts, records one change to the CoKT training code, and registers four secondary analyses. No hypothesis changes.

## Replicates

Addendum v2 states that every contrast involving PG or a new model uses seed 0 on both sides. The analysis scripts, however, read every seed file present (`""`, `_s1`, `_s2`). Seeds 1 and 2 are being trained for the new models on S, G and R, and for every model on PG at q = 0.7 on the five main benchmarks, so without a filter those files would enter the registered contrasts.

- Every registered contrast that involves PG or a new model is computed with `GT_SEEDS=0`, which reads seed 0 only.
- All other registered contrasts use every seed present, as in v1.
- The same contrasts with all available seeds are reported as a robustness analysis in separate columns. They do not replace any registered result.

## Analysis code

With none of the variables below set, both scripts behave exactly as the registered versions.

| Variable | Script | Effect |
|---|---|---|
| `EXTRA_MODELS` | both | appends models to the list of sequence models (change 1 of Addendum v2) |
| `GT_SEEDS=0` | both | reads seed 0 only |
| `RANK_REQUIRE`, `RANK_REQUIRE_ARMS` | `p1_rank_horizon.py` | stops with an error naming the model, arm and fold when a required model lacks a file, instead of dropping the model (change 2 of Addendum v2); default arms `std,gt,pg` |

The registered runs set `EXTRA_MODELS=dkt,sakt,dtransformer,qdktb,cokt`. For H6 the ranking script runs on NeurIPS 2020 tasks 3–4 with `RANK_REQUIRE=bestlrplus,qdkt,qdktb` and `RANK_REQUIRE_ARMS=std,pg`.

SHA-256 of the scripts:

| Script | Registered version | Version 2.1 |
|---|---|---|
| `gt_analyze3.py` (cluster copy) | `67b761f23e13ba78fcfe7eb28c1ae0e9d81db2fda60e153d48e16555dd5391e1` | `e8c5a0d1b28824aa7944574c88a2cf03046a2c4da6facd3bc7e11d085140eed5` |
| `p1_rank_horizon.py` (cluster copy) | `84a2acc37b45448fd8324b1fa44b8b21d821ecad3c65c62ce8db86cef5e305a8` | `5db1e00fb05029cea564bb55119bea82e3846ed4436b1435b1436591fd4af0b9` |
| `analysis/gt_analyze3.py` (this repository) | `b173ddad637712019cdb7f87fc45aee7121c86e2994fc581d89f6fcda58f3811` | `fc6d70dd3132297f47ae1bbab619c6f2fc58485f79b89e85862c3b55c1bd8e04` |
| `analysis/p1_rank_horizon.py` (this repository) | `756e995cd9a167484f1839c9afe5df2a2eada26b3490acbeb12cc42de0defb53` | `433d4e59afb68eaa6e15ddbf02cd745ff9c7e53a0edd78da5021ff3965c30c42` |

`school_summary.py` is unchanged.

## CoKT training code

`kt17_cokt.py` (released with the training code) asserted that no test learner appears in the retrieval index. In the PG arm the test learners' own events before T are training rows by design (`splits/make_pg_learner_folds.py`), so all 40 PG runs stopped at this assertion before training. The assertion now applies to the other arms only. The three checks on every retrieved peer still run on every arm: the peer is another learner, it is a training row, and it lies strictly earlier in time. On ASSISTments 2009, fold 1, 432 test learners have pre-T events in the index, and all 2,488,145 retrieved peers pass the three checks. No CoKT PG result existed before the change.

SHA-256 before: `6c5b6b7e678732eaa9ecfa6393de2fb55c89106c36a6edfbd2af20edb1e082d4`; after: `4c5dbfe7799c968ac8c30966bef0f2b4480aa07aa4bf2f1169bed0c1a73d8428`.

## Secondary analyses registered here

These are computed after this commit and reported without a directional prediction.

1. **Decomposition interval.** For each model–benchmark pair at q = 0.7, the two-level bootstrap interval of (R−G) − (S−R), reported next to H3, with the same quantity for the length-permutation (LP) and prefix (P) arms where they exist.
2. **Clustered intervals.** The H1–H4 gaps with a learner × item bootstrap and, on ASSISTments 2009 and 2017, a school-cluster bootstrap, each with B = 2,000, as a sensitivity analysis of the registered intervals.
3. **pyKT fidelity.** This makes the last item of Addendum v2 precise. A pyKT model whose S AUC on all test events lies more than 1.5 points below the question-level AUC published by pyKT is marked in every table where it appears, and each claim that includes it is also reported without it.
4. **Seeds.** The all-seed robustness analysis described under Replicates.
