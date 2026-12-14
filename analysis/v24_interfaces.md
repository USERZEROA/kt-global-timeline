# Addendum v2.4: shared interfaces S1–S13

Written on 2026-12-13, before any v2 output is read, for the four implementation packages A–D of the v2.4 work plan.
Working file of the implementation; Addendum v2.4 (choice A-62) registers the record keys, macros and configuration keys listed here. Precedence, highest first: the pushed Addendum v2.2 (and v2.3/3b/3c
where v2.2 section 8.6 defers to them); the coordinator decisions of 2026-12-13; the decision log
(the author's local decision log, summarised in section 5 of Addendum v2.4); the code of Addendum v2.4a as committed (it fixes S6, S7, S10 and the freeze
record); this file. Line numbers "l.N" refer to the pushed `ADDENDUM_v2_2.md`.

Day-0 files that implement the parts of this spec everyone imports:

| File | State |
|---|---|
| `analysis/registered_params.yaml`, `analysis/params.py` | complete (S1) |
| `analysis/v24_schema.py` | complete, frozen (S4, S5, S7–S12 field lists, validators, writers, readers) |
| `analysis/paired_boot.py` | streams and resample constructors complete; statistics are stubs (S2) |
| `analysis/v24_io.py` | keys, paths, arms, fitdraws naming complete; loaders, masks and writer are stubs (S3) |
| `analysis/manifest_guard.py` | off path complete; guard is a stub (S8 hook) |
| `analysis/verdicts.py` | skeleton (S5) |
| `checks/fixtures_v24.py` | complete minimal synthetic kit (S13) |
| `checks/test_v24_interfaces.py` | day-0 test, 81 checks pass (`python -I checks/test_v24_interfaces.py`) |

## 0. Conventions that hold everywhere

**Units.** Every estimate, difference, interval end and threshold in an S4 record or S5 file is in AUC points
(AUC × 100), as the v2.2 scripts already write (`100 * ...`). Exceptions, each named in the record's `units`:
shares and p̂ (`fraction`, in [0, 1]), counts (`count`), Kendall τ (`tau`), probabilities (`probability`). Arrays of
per-fit draws (S3) hold AUC as a fraction; the statistic multiplies by 100 once, at the end. The identity tolerance
1e−8 AUC is 1e−6 points (`params.tol_points("identity")`); the invariance tolerance 1e−6 is in probability.

**Names.** Benchmarks and models use the code names of the scripts (`assist2017`, `nips_task34`, ...; `ours` is the
probe, `qdkt` is base qDKT, `bestlrplus` is Best-LR+). Registration tables that say `probe` are mapped with
`v24_schema.MODEL_ALIASES`. Cut-offs are two-digit strings `"50"`–`"90"`. Canonical arms (S8, l.936): `S`, `G`,
`PG` (folds by learner: run A's `pgu`, run D's `pg`, files `_pg{q}u`), `PG_ROW` (gt_analyze3's legacy `pg`, never
built), `R` (with R draw `r70`, `r70b`, `r70c`), `P`, `LP`, `V`. `v24_io.arm_suffix` and `v24_io.canonical_from_tag`
convert between canonical arms and file or dataset tags. Replicate IDs within a fold: `s0`, `s1`, `s2`; R arms
`r70:s0`, `r70b:s1`, ... (`v24_io.rep_id`).

**Event keys.** Prediction files are float arrays of shape [4, n]: row, position, probability, label. Analysis code
keys an event as `row * 1000 + position` (`v24_io.key_of`), as both scripts do. `expected_keys.py` (v2.4a) keys
internally as `row * 100000 + position`; the encodings never meet in a file, so either is fine inside its module.

**Precision.** All JSON outputs of v2.4 (S4, S5, S8) are written by `v24_schema.dumps`: sorted keys, indent 1,
UTF-8, Python float repr (round-trip exact for float64), `allow_nan=False`. No value is rounded before it is
written; rounding happens only in `gen_tables_v2.py` for display, with enough digits that +0.004, 0 and −0.004
points stay distinguishable (l.385). Comparisons with zero and with thresholds use the full-precision stored value
(l.163, l.385).

**NaN and missing values.** Inside numpy arrays, NaN marks an AUC that is undefined in that draw (one class only).
In JSON there is never NaN or inf: an undefined value is `null`, and the record carries `evaluable: false` and a
`reason` from `v24_schema.REASONS`. Percentile intervals use only the non-NaN draws (`paired_boot.ci_v22`, verbatim
from the scripts) and report `n_valid` and `n_nan`; `nan_flag` is `n_nan / B > 0.01` (strict, l.622); a flagged
record carries `nan_bound_ci` = the intervals with NaN draws set to the lowest and highest attainable value
(`paired_boot.ATTAINABLE`). A point that is undefined makes the record not evaluable (reason
`undefined_point` or `single_class_fold`), never a NaN point.

**Errors.** Three kinds, never mixed:
1. *Stops* of a registered run (input or binding problem): `v24_schema.stop(code, msg)` raises
   `SystemExit("V24-STOP <CODE>: <msg>")`, exit status 1, and the run writes no output (section 9.1 step 4). Codes:
   `KEYS`, `LABELS`, `HASH`, `COUNT`, `TABLE63`, `MIXRUN`, `MISSING_REQUIRED`, `PARAMS`, `SCHEMA`, `BINDING`. The
   launcher parses the code; section 9.6 decides what happens to the cell.
2. *Not evaluable* results: returned as records with `evaluable: false` and a reason; never an exception.
3. *Programming errors*: ordinary exceptions; they must not be caught to produce output.

**Switches and byte identity.** Every new feature inside `gt_analyze3.py`, `p1_rank_horizon.py`, `h5_pool.py` and
`pykt_fidelity.py` sits behind an environment variable. With every v2.4 variable unset, the outputs, printed lines
and file names are byte-identical to v2.1 (both scripts) and to v2.2 (the v2.2 switches), and the v2.1 random
stream is not touched (l.467, l.592). `assert_agree` prints nothing. Output headers go into a sidecar (S9, decision
log item 5), never into the existing outputs.

**Stream keys.** Every new statistic has a stream key `v24.<name>` registered in the table of S2. A key is used by
exactly one statistic family; reusing a v2.2 key (`h4`, `decomp`, `within_item`, `cluster`, `h4_decomp`, `h5`,
`h5_std`, `segment`, `first_attempt`, `foldboot`) is forbidden.

## S1. Registered parameters (owner A)

Files: `analysis/registered_params.yaml`, `analysis/params.py`.

```python
load_params(path=None) -> dict                 # cached; PyYAML not required (JSON-literal subset)
get(key: str, path=None)                       # dotted key, e.g. get("B.fold_paired") == 1000
assert_agree(key: str, value, tol=0.0, path=None) -> None   # stop PARAMS on disagreement; silent otherwise
params_sha256(path=None) -> str
tol_points(name: str) -> float                 # "identity" -> 1e-6 points
```

Keys and values (section 8.7, l.608–633; per-run B from section 9.4):

| Key | Value | Source |
|---|---|---|
| `interval_level` / `interval_method` | 0.95 / `"percentile"` | l.608 |
| `B.two_level_h1_h4` | 1000 | l.609 |
| `B.fold_paired` | 1000 | l.609 (fold-paired H1–H4, headline S−G plain, headline S−PG) |
| `B.learner_item` | 2000 | l.610 (learner × item, school, class; headline S−G learner × item paired) |
| `B.h5_lead_h6` | 2000 | l.611 |
| `B.run_c_v21` | 2000 | l.612 |
| `B.mc_sensitivity` | 20000 | l.613 |
| `window.days` / `.min_events` / `.min_learners` | 7 / 2000 / 50 | l.614 |
| `stratified_cell.min_events` / `.min_learners` | 2000 / 50 | l.615 |
| `h4.min` / `h4.secondary_min` | 10 / 100 | l.616 |
| `lead.min_points` / `lead.lower_above_points` | 1.0 (≥) / 0.0 (strictly above) | l.617 |
| `m_points` / `m_auc` / `m_sensitivity_points` | 0.37 / 0.0037 / 1.0 | l.618, l.429 |
| `fidelity_margin_points` | 1.5 | l.619 |
| `cluster.min` / `cluster.sensitivity` | 10 / 30 | l.620 |
| `class_link_min` | 0.99 | l.621 |
| `nan.flag_share` | 0.01 (flag when strictly above) | l.622 |
| `mc.flag_se` / `mc.tail_target` | 2.0 / 0.025 | l.623 |
| `balance.ratio_lo` / `.ratio_hi` / `.ks_max` | 0.95 / 1.05 / 0.05 | l.624 |
| `tol.identity` / `tol.invariance` | 1e−8 AUC / 1e−6 probability | l.625–626 |
| `seeds_rule` | text of l.627 | l.627 |
| `closure_utc` / `closure_ms` | `2020-03-20T00:00:00Z` / 1584662400000 (boundary in the later segment) | l.628 |
| `strata.time_days` | [[0,7],[7,30],[30,null]] half-open | l.629 |
| `strata.row_history` | [[1,9],[10,49],[50,null]] | l.630 |
| `strata.exposure` | [[0,0],[1,9],[10,null]] | l.631 |
| `aa_flag` | 0.10 (strictly more than) | l.632 |
| `freeze_cap` | `2027-01-31 23:59 America/New_York` | l.633, l.220 |
| `runs.{A,A2,B,C,D,E,F}` | script, q, `argv_B` (A/A2/B 1000, C 2000, D/E 500), `V22_B`, `CL_B` | l.659–670 |
| `lists.*` | benchmarks, main benchmarks, rosters of H1–H6, headline and published lists, cut-offs, title minimum 6 | sections 4.1–4.6, 5.1, 7 (line per key in the file) |

Rules: the file changes only with a registered text; each script inserts its own `assert_agree` calls (A does not
edit other packages' files); `verify_claims_v2.py` whitelists the values of this file.

## S2. Random streams and resamples (owner B)

File: `analysis/paired_boot.py`. The constructors are reference definitions and may not change.

```python
rng_stat(benchmark, statistic, model, *extra) -> np.random.Generator
    # default_rng([2026, 22, crc32(benchmark), crc32(statistic), crc32(model), crc32(e)...]) — replicate/seed draws
rng_shared(benchmark, statistic, *extra, stream="v22") -> Generator
    # default_rng([2026, 22, crc32(benchmark), crc32(statistic), ...]) — draws shared by arms/models/cut-offs
    # stream="v23": default_rng([2026, 23, crc32(benchmark), crc32(kind)]) — sensitivity of decision-log item 7 only
learner_weights(ul, B, family) -> int32[B, n_learners]
    # family "v21": default_rng(2026); "v22": default_rng([2026, 22]); "cl_learner": default_rng([2026, 23])
item_weights(items, B) -> int32[B, n_items]            # default_rng([2026, 24])
school_weights(labels_sorted, B) -> int32[B, n]        # default_rng([2026, 25])
class_weights(benchmark, version, n_classes, B)        # rng_shared(benchmark, "v24.class"); both class versions share it
fold_draws(benchmark, statistic, B, n_folds=5, stream="v22") -> int64[B, 5]   # .integers(0, 5, size=(B, 5))
fold_multiplicity(F) -> int64[B, 5]
sha256_array(a), sha256_learners(ul) -> str            # learner_resample_sha256, fold_draw_sha256, item_draw_sha256
ci_v22(v) -> ([lo, hi] | [None, None], n_nan)          # verbatim from the scripts
# stubs (B01): nan_bound_ci, tail_share, mc_flag, per_fold_values, fold_paired_mean, fold_paired_contrast,
#              replicate_pick, seed_paired_pick, median_over_models, maxT_lower, bonferroni_bounds
```

`ul` is `numpy.unique` of the test file's uid column (sorted), as both scripts build it.

Which learner resample (section 6.1: "shared by every arm and model, as before"):
- B = 1,000 statistics in gt_analyze3's domain (H1–H4 and D, fold-paired, balanced, learners-only, common-seed
  columns; headline S−G and S−PG; R/P/LP on common fits; items 8, 20–23, 29, 30, 32): family `v21`, the W that run A
  uses, so the registered and paired versions see the same learner draws.
- B = 2,000 statistics in p1_rank_horizon's domain (H5 changes, lead rule, first-week pairs, H6 additions, census,
  items 14, 18, 24, 25, 27, 28, 31, 33, 34, 38, 40): family `v22` (W22).
- learner × item: `cl_learner` + `item_weights` (B = 2,000), as run A2; for H5 the item set and draw are new
  (`v24.h5.items`, below). School: `school_weights`. Class: `class_weights`.
- Section 6.9 re-runs with B = 20,000 regenerate every array of the statistic with size 20,000 from the same seeds and
  keys (version `mc20k`).

Stream-key registry (fold draws from `fold_draws(ds, key, B)`; replicate draws from `rng_stat(ds, key, model, arm)`;
paired seed draws from `rng_stat(ds, key + ".seedpair", model)`, shared by the arms of that model):

| Key | Statistic | Shared fold draw used by | Learners, B |
|---|---|---|---|
| `v24.h4` | H4 registered fold-paired (§6.2); U, F, D0, D100, 3×3 blocks and max-T of rule 3; `H4_MIN=100` (item 20); item 8 on the H4 mask; paired-seed version; item 19 | S, G (and R for item 8), every model | v21, 1000 |
| `v24.h1` | H1 fold-paired, learners-only, common-seed columns (§6.6) | S, PG, every model | v21, 1000 |
| `v24.h2` | H2 18 cells, paired (§6.6) | S, G | v21, 1000 |
| `v24.h3d` | fold-paired D (§6.5) and the balanced H3 | S, R, G | v21, 1000 |
| `v24.bal.h2`, `v24.bal.h4` | balanced versions not covered above use the fold draw of `v24.h2` / `v24.h4` (same members, weights differ) | as the paired version | v21, 1000 |
| `v24.rplp` | D_R, D_P, D_LP on common fits (§6.5) | S, G, R, P, LP | v21, 1000 |
| `v24.dshare` | joint share of D > 0 (§6.5); R-row correspondence via `rng_stat(ds, "v24.dshare", rowlist_sha)` | — | v21, 1000 |
| `v24.headline_sg` | headline full-period S−G (§6.6), title input | S, G, all six models | v21, 1000 |
| `v24.headline_sg.li` | the same, learner × item, and the 25 main-table cells li version | S, G, all models | cl_learner + items, 2000 |
| `v24.headline_spg` | headline S−PG (§6.6) | S, PG, six models | v21, 1000 |
| `v24.main25` | 25 main-table cells, plain paired (§6.6) | S, G | v21, 1000 |
| `v24.h5.folds` | H5 shared-folds sensitivity (§6.3) | S and the G of every window | v22, 2000 |
| `v24.h5.items` | H5 learner × item, one item draw shared by all cut-offs (§6.7) | items | cl_learner, 2000 |
| `v24.h5.seeds` | H5 common seeds (§6.3) | — (W22 only) | v22, 2000 |
| `v24.lead` | rule 1 fold-paired version | S, every window's G, every model | v22, 2000 |
| `v24.h6.foldboot` (+ arm X as extra) | new `RANK_PAIR_FOLDBOOT` (§6.4, item 6): one fold draw per benchmark per draw | both arms, every model | v22, 2000 |
| `v24.h6.steps`, `.xstrata`, `.prefix`, `.seeds` | H6 steps, exposure strata, prefix classes, seed columns (§6.4) | — (learners only) | v22, 2000 |
| `v24.census` | item 34 census, max-T | — | v22, 2000 |
| `v24.class` | class bootstrap (§6.7), both versions | classes | — , 2000 |
| `v24.s<k>` | secondary item k not listed above (e.g. `v24.s24`, `v24.s29`) | as its text says | v21 if B = 1,000, v22 if B = 2,000 |

Every S4 record writes `rng = {learner_family, learner_resample_sha256, fold_stream, fold_draw_sha256,
item_draw_sha256, rep_stream, stream_root}`; absent parts are omitted. The registered H5 and H6 intervals of runs E
and D keep their v2.2 streams unchanged.

Within-fold replicate resampling consumes its stream in one call, `rng.random((B, 5, R_max))` (see
`replicate_pick`), so the draws do not depend on the order in which folds are visited. Package B states any further
consumption order in the docstring before the first registered run.

## S3. Per-fit draw cache, `fitdraws` (owner B)

Written by `gt_analyze3.py` and `p1_rank_horizon.py` when `FITDRAWS_OUT=<dir>` is set (off: nothing changes), and read
by `paired_v24.py`, `h5_pool.py` (C) and the secondary modules.

Files per run, benchmark and learner family: `fitdraws__<run_id>__<benchmark>__<family>.npz` and `.json`
(`v24_io.fitdraws_paths`); family ∈ `v21`, `v22`, `learner_item`, `school`, `class_modal`, `class_actual`. Default
directory `ours_results/v24/fitdraws/`.

npz keys:
- `"{ds}|{model}|{arm}|q{q}|f{fold}|{rep}|{mask}"` → float64[1 + B]: index 0 the point AUC with unit weights, 1..B the
  AUC under the learner weights of draw b. Fractions, NaN where undefined. `arm` canonical; `q` the analysis
  cut-off (S files carry the q of the mask); `rep` from `rep_id`; `mask` from `v24_io.MASKS`.
- `key + "|blocks3"` → float64[1 + B, 3, 3, 2]: positive class i × negative class j (exposure 0 / 1–9 / ≥ 10),
  [..., 0] weighted correctly ordered pairs (ties ½), [..., 1] weighted pairs. `key + "|pairs2"` → [1 + B, 2, 2, 2]
  for same-item / different-item pairs (rule 6). The total AUC must equal Σnum / Σden within 1e−8.

JSON sidecar: `{"schema": "S3/1", "run_id", "benchmark", "family", "B", "learner_resample_sha256",
"test_learners_sha256", "entries": {key: {"model", "arm", "q", "fold", "rep", "seed", "rdraw", "mask", "n_events",
"n_pos", "n_neg", "n_learners", "entry_id", "file_sha256"}}}`.

`v24_io` API (stubs except the naming functions): `load_test`, `load_cutoff`, `item_occurrences`, `load_pred(path,
test, T, side, guard, read_scores)`, `mask(name, x, ctx)`, `FitdrawsWriter(...).add(...)/.close()`,
`read_fitdraws(npz, json)`, `fitdraws_from_env(...)`, `load_table_6_3(path)`; implemented: `key_of`, `split_key`,
`arm_suffix`, `canonical_from_tag`, `seed_tag`, `rep_id`, `pred_path`, `records_path`, `fitdraws_paths`,
`fitdraws_key`, `blocks_key`, `parse_fitdraws_key`, `MASKS`.

Mask definitions are in `v24_io.MASKS`. Two need care: `h4_10` counts every non-padding position of the G training
rows of the folds other than f, the input-only first position included (l.240); `t30_closure` is the registered
reading of rule 5's "days 30–48" and `t30_48` its sensitivity (decision log item 18).

fitdraws files are derived inputs: the consumer checks their SHA-256 against the producing run's log (kind
`derived` in S8), not against the freeze manifest.

## S4. Statistic records (owner B; C and A use the same schema)

Every v2.4 statistic is written as records in `ours_results/v24/records/<run_id>.json`
(`v24_io.records_path`), the object `v24_schema.records_file(run_id, records, header)`:
`{"schema": "S4F/1", "run_id", "header", "records": [...]}`, records sorted by `record_key`. An extended v2.2 script
may also add new keys to its own JSON under its switch; verdicts.py reads only the S4 file for v2.4 statistics.

Fields (types checked by `v24_schema.validate_stat_record`):

| Field | Type | Meaning |
|---|---|---|
| `schema` | str | `"S4/1"` |
| `record_key` | str | `v24_schema.record_key(rec)`: stat_id, benchmark, q or windows, models, arms, mask, version, seed_set |
| `stat_id` | str | the S2 stream key, optionally `:variant`, e.g. `v24.h4`, `v24.h4:D0`, `v24.h4:D100`, `v24.headline_sg:median`, `v24.lead:median` |
| `section` | str | registering place, e.g. `"6.2"`, `"11.20"`, `"rule 3"` |
| `run_id` | str | S9 run |
| `benchmark` | str | code name, or `"pooled"` |
| `q`, `windows` | str or null, list or null | cut-off; pooled windows list their q |
| `models`, `arms` | list[str] | ordered: the contrast is first minus second |
| `contrast` | str | e.g. `"S-G"`, `"S-PG"`, `"D=2R-S-G"`, `"U-F"`, `"A-B@S"` |
| `mask` | str | `v24_io.MASKS` name |
| `version` | str | `v24_schema.VERSIONS` |
| `seed_set` | str | `s0`, `all`, `common`, `per_seed`, `mixed` |
| `point` | float or null | points |
| `ci` | [lo, hi] or null | points, 95% percentile of valid draws |
| `ci_level` | float | 0.95 |
| `B`, `n_valid`, `n_nan` | int | `n_valid + n_nan == B` |
| `nan_flag` | bool | `n_nan / B > 0.01` |
| `nan_bound_ci` | {"low": [..], "high": [..]} or null | section 6.8 sensitivity, when flagged |
| `tail_share`, `tail_direction` | float or null, ±1 | p̂ of section 6.9 and the side the rule needs |
| `mc_se`, `mc_flag` | float or null, bool or null | section 6.9 |
| `evaluable`, `reason`, `reason_detail` | bool, enum or null, str | `REASONS` |
| `folds`, `seeds`, `rdraws` | list, {arm: {fold: [rep]}}, list | members actually used |
| `counts` | {n_events, n_pos, n_neg, n_learners, n_clusters, n_items} | int or {fold: int} |
| `passes_rule` | bool or null | support rule where one applies (2,000/50, 10/30 clusters) |
| `inputs` | list[str] | S8 entry IDs (and derived fitdraws IDs) |
| `rng` | dict | S2 hashes and keys |
| `units` | str | `points`, `fraction`, `count`, `tau`, `probability` |
| `draws_ref` | str or null | `<npz path>#<record_key>` when the draws are kept for joint statistics |
| `extra` | dict | statistic-specific (max-T critical values, block shares, per-window values, ...) |

Records never carry a verdict; verdicts are S5. A statistic that needs a joint computation across records (max-T,
medians, Bonferroni) is computed by the package that owns the statistic and written as its own record.

## S5. `verdicts.json` (owner A)

Written by `analysis/verdicts.py` with `v24_schema.dump_json`.

```
{"schema": "S5/1",
 "meta": {"script_sha256", "params_sha256", "manifest_sha256", "inputs": [{"path", "sha256"}], "generated"},
 "hypotheses": {"H1".."H6": {
     "verdict": "holds" | "does_not_hold" | "not_evaluable",
     "rule": "ADDENDUM_v2_2.md l.N",
     "missing_cells": [{"model", "benchmark", "arm", "q", "reason"}],
     "counts": {...},                        # H1 per-model passes, H3 k, n, u and bounds, ...
     "versions": {version: verdict},         # v2 interval (H4), v2 wording (H6), fold-paired, balanced, verified, ...
                                             # H4 also: "v2_pass", "v2_cells" (ints), "v2_per_cell": [{"model",
                                             # "benchmark", "status", "point", "ci", "reason"}] (l.244); appendix-only
                                             # entries "undefined_as_not_evaluable", "evidence_label_disclosed_only"
     "unread_subset": {"verdict", "denominator", "cells"} | "no_unread_conjunction" | "not_evaluable",
     "evidence_label": "prospective" | "mixed" | "exploratory" | "timing_unresolved",
     "verified_version": {"verdict", "denominator", "pass", "mismatch", "not_verifiable"},
     "records": [record_key], "wording_v2": verdict or null,
     "evidence_notes": [...], "cells": [...]}},   # the two extra keys of request A-R7
 "criteria_met": int,                        # registered verdicts that hold
 "criteria_met_with_h4_v2": int,             # the same with the H4 verdict of the Addendum v2 interval (l.244)
 "h4_versions_disagree": bool,
 "title": <title_rule.choose_title output> + {"input": {benchmark: {"point", "lower", "evaluable"}}, "input_sha256",
           "input_records": {benchmark: {"record_key", "reason", "reason_detail", "nan_flag", "nan_bound_ci"}},
           "nan_uncertain": {"flagged", "flagged_without_bounds", "benchmarks_uncertain", "label_low_fill",
                             "label_high_fill", "uncertain", "note"}},   # section 6.8 report only (l.371)
 "sentences": [{"rule", "item", "key", "params", "location", "appendix", "fired"}],
 "completeness": [{"item", "registered_at", "code_sha256", "commit_time", "first_read_time", "output",
                   "output_sha256", "location", "rule_fired", "reason_not_run"}],
 "macros": {"\\vHFourVerdict": "...", ...}}
```

Macro names: `\v` followed by letters only (`v24_schema.MACRO_RE`); numbers are spelled out. `gen_tables_v2.py`
writes them; `verify_claims_v2.py` checks them. The title comes only from `choose_title` applied to the fold-paired
headline medians (`v24.headline_sg:median` records, version `fold_paired`, seed set `mixed`, q = "70", field `point`
and `ci[0]` as `lower`); a benchmark without its record stops the run (decision log A-43). Macros added on 2026-12-13
(l.244): `\vHFourVTwoVerdict`, `\vHFourVTwoPass`, `\vHFourVTwoCells`, `\vCriteriaMetWithHFourVTwo`.

Configuration of `verdicts.py` (one JSON file; paths relative to it): `run_a` {"s0", "all": [files]}, `run_e`
{"s0", "all"}, `run_d`, `run_d_all`, `records` [S4F files; required and non-empty; a `record_key` may occur once; the
files with `v24.h5*` records must carry in their header `table63_assertion` and `run_e_identity`, both with status
"pass", decision C-1], `lead_rule` (`lead_rule_v24.json` of `h5_pool.py --lead`; its `votes_registered` and
`votes_registered_uncertain` must equal the votes that `text_rules` computes from the `v24.lead:median` records,
otherwise the run stops), `manifest` (required), `failed_entries`, `h3_register`, `table_6_3`, `read_before`
(required), `audit_hits`, `c12`, `completeness_registry`, `read_log`, `c12_status`, `timeline`, `params`.

Registration table `registration/v24_t2_items.tsv` (owner A): columns `kind` (secondary / rule), `item`,
`breakdown_row` (the T2 row of the v2.4 work breakdown), `registered_at`; the items registered by description with
code committed after the first v2 reading (section 8.6, l.592). `text_rules.SECONDARY_T2` and `RULES_T2` equal it
(fixture in `checks/test_verdicts.py`).

## S6. Expected keys (owner D; fixed by `checks/expected_keys.py` of v2.4a)

```python
expected_keys(csv_path, kind="test", fold=None, domain="all", T=None, df=None)
    -> {"row": int64[n], "pos": int64[n], "label": int64[n], "time": float64[n], "uid": object[n]}  # sorted
expected_count(csv_path, kind="test", fold=None, domain="all", T=None, df=None) -> int
compare_keys(row, pos, label, exp) -> {"n_expected", "n_observed", "missing", "extra", "duplicated_keys",
                                       "label_mismatch", "pass"}
unscored_post_T(csv_path, T, df=None) -> (n_interactions, n_scored, [{"row", "pos", "uid", "reason"}])
gt_T(gt_info_path) -> float
```

kind ∈ `test`, `test_window`, `valid` (valid needs the fold); domain ∈ `all`, `post_T`, `pre_T`, `week1`. The scored
domain is that of `eligibility_table.py`. The synthetic kit (S13) is checked against it.

## S7. Blind ledger (owner D; fixed by `checks/write_attest.py` of v2.4a)

JSON lines, one per attested file, keys sorted: `file` (relative to the kit), `fit` {`benchmark`, `dataset`, `arm`
(raw tag such as `gt70`, `pg70u`, `r70b`), `q`, `model`, `fold`, `seed`, `R`, `tag`, `kind`, `script`},
`check_version_sha256`, `expected_keys_sha256`, `split_file`, `job_id`, `task`, `host`, `n_expected`, `n_scores`,
`finite_all`, `pass`, `sha256`, `reason`, `time` (US Eastern ISO), and, when the file was rewritten, `size`,
`mtime_ns`. Readers map `fit.arm` with `v24_io.canonical_from_tag`. The S8 `attestation` field cites the ledger line
as `ledger:<line number, 1-based>`.

## S8. Input manifest and binding (owner D)

`manifest_v2freeze.json` (also a TSV mirror), written by `checks/make_manifest.py` from the captured versions:

```
{"schema": "S8/1", "v2_freeze": ISO time, "capture": {"method", "time", "record_sha256"},
 "entries": [{"entry_id": "m:<path relative to the kit>", "path", "kind", "sha256", "size",
              "mtime_at_freeze": float seconds, "role": {"benchmark", "model_variant", "canonical_arm", "q",
              "fold", "seed", "R_draw"} or null, "writer_sha256", "attestation":
              "ledger:<n>" | "awaiting_validation" | "not_verifiable_pre_deployment" | "none",
              "score_digest_sha256": predictions only, "submanifest": "main" | "p1x" | "post_freeze"}]}
```

`v2_freeze` copies the time of the freeze record that `checks/freeze_time.py` (v2.4a) writes; `write_attest.py`
looks for that record at `<kit>/p1n/freeze/V2_FREEZE.json` by default. `freeze_time.py` was not yet in the staging
folder when this file was written; if its record format differs from what S8 assumes here, S8 follows it.

`kind` ∈ `v24_schema.ENTRY_KINDS`. `awaiting_validation`: written before the push of v2.2, header checked, finiteness
checked by `finite_check.py` after the manifest hash; `not_verifiable_pre_deployment`: written after the push and
before the attestation was deployed (coordinator decision on ambiguity 2).

`binding.json`: `{"schema": "S8b/1", "manifest_sha256", "runs": {run_id: {"expected_entries": [entry_id],
"statistics": {stat_id: [entry_id]}}}}`. Generated by D09 from S9 and the registered definitions; enters the second
receipt.

In-run guard (`analysis/manifest_guard.py`): switches `V24_MANIFEST`, `V24_BINDING`, `V24_RUN_ID`, `V24_SNAPSHOT`.
`ManifestGuard.check(path, role) -> entry_id` before a file is used (stops `HASH` or `BINDING`), `finish()` before the
first output (stops `COUNT`). `v24_io.load_pred(..., guard=...)` calls it; `from_env()` returns None when unset.

## S9. Run definitions (owner C)

`registration/v24_runs.tsv`, columns `v24_schema.RUN_COLUMNS`: `run_id`, `section`, `script`, `argv` (JSON list),
`env` (JSON object, every switch spelled out), `binding_ref` (the run_id in binding.json), `outputs` (JSON list of
paths relative to the kit), `seed_set`, `after` (comma-separated run_ids), `on_cell_failure` (`drop_dependent` |
`stop`), `B`, `purpose`. Read with `v24_schema.load_runs`. The v2.2 runs A–F appear as rows copied from section 9.4,
unchanged. A new v2.4 run never changes a registered run's command line; it is a new row (e.g. `V24_H4_<ds>`,
`V24_PAIRED_<ds>`, `V24_H5`, `V24_CENSUS`). Each output gets a header sidecar `<output>.header.json` written by
`analysis/run_registered.py`: `run_id`, `script_sha256`, `argv`, `env`, `FREEZE_BEFORE`, `manifest_sha256`,
`packages` (numpy, pandas, scipy, numba versions), `blas_threads`, `start`, `end`, `host`, `output_sha256`.

Single-cell failure (r31 stats-PC3): `drop_dependent` marks only the contrasts that need the failed cell as missing,
keeps every draw number of the others; a failure of the shared reference keys or of the manifest stops the run.

## S10. Read log (owner D; fixed by `checks/read_chosen.py` of v2.4a)

JSON lines appended by each reader: `time`, `end`, `reader`, `script`, `script_sha256`, `run_id`, `files` [{`file`,
`sha256`, ...}], `status`, `shown`, `purpose`; later readers may add `entry_ids`. Nothing else, never a value.

## S11. Section 12 results (each check's owner writes; D merges)

Each check script writes its own `registration/c12/<check>.tsv` with `v24_schema.write_c12_rows`, so no two packages
write one file. Columns: `check` (`12.1`–`12.16`, `X3.fullpath`, `E18`), `granularity` (`fold` | `path`), `benchmark`,
`model`, `arm`, `q`, `fold`, `seed`, `R_draw`, `path`, `status` (`pass` | `mismatch` | `not_verifiable` |
`not_applicable`), `reason` (required unless pass), `evidence_sha256`, `check_script_sha256`. D's `c12_collect.py`
merges into `registration/c12_results.tsv`. Cell status per check = `v24_schema.aggregate_c12` of its fold rows
(decision log item 22).

Exception fixed by v2.4a: `checks/c12_bestlr.py` writes `c12_bestlr_results.tsv` with the earlier five columns
`check, fit_or_path, status, reason, evidence_sha256` (`v24_schema.C12_LEGACY_COLUMNS`), where `fit_or_path` is
text such as `PG fold 3 (code path; synthetic data)`. `c12_collect.py` maps each row to granularity `path`, puts
`fit_or_path` in `path`, leaves the fit fields empty and sets `check_script_sha256` to the committed file's hash; a
binding from those paths to the five S and PG folds of NeurIPS 2020 tasks 3–4 is written by D in the collector, not
by editing c12_bestlr.py.

## S12. Audit hits (owner D)

`audit_hits.tsv`, columns `v24_schema.AUDIT_COLUMNS`: `hit_id`, `channel`, `file`, `time`, `benchmark`, `model`,
`arm`, `q`, `fold`, `seed`, `family` (H1–H6 or `other`), `pattern_id`, `disclosure` (`disclosed` | `generated` |
`unobservable` | `undetermined`). No value of any metric. Plus `audit_coverage.tsv` (channel, dates, automatic
writes, permitted processing, disclosure evidence, gaps).

## S13. Synthetic kit (owner B)

`checks/fixtures_v24.py`:

```python
make_kit(root, *, benchmarks=("fx",), n_folds=5, n_learners=40, n_dev_learners=60, n_items=30, n_concepts=8,
         cutoffs=("50","60","70","80","90"), q_main="70", models=("ours","akt","qdkt","bestlrplus"),
         arms=("S","G","PG","R"), seeds=(0,), r_draws=None, kinds=None, n_schools=6, days=100, seed=20261213)
    -> {"root", "benchmarks", "T": {q: ms}, "n_test_learners", "n_test_rows", "n_scored", "test_learners", "files"}
scored_keys(test_df) -> (row, pos, label, item, time)
fixed_fold_aucs(n_pos, n_neg, auc) -> (pos_scores, neg_scores)     # exact AUC for fixed-learner fixtures
```

Layout as the scripts expect (test file with `fold, uid, questions, concepts, responses, timestamps, selectmasks`,
rows padded to 200; `gt_info.json`; train/valid files per arm; prediction files at `v24_io.pred_path`; `school_map.csv`;
`kit_files.json` with every file's SHA-256 for manifest fixtures). Five folds by default (the v2.2 kit had two).
Deterministic: the same arguments give the same bytes. No real data. B extends it (more kinds, fold-level AUC
control); other packages request extensions from B.

## Ownership of files

No file belongs to two packages. A package that needs a change in another package's file sends the request to that
package (or to the coordinator for frozen files).

| Owner | Files |
|---|---|
| Coordinator (frozen) | `analysis/v24_interfaces.md`, `analysis/v24_schema.py`, `checks/test_v24_interfaces.py` |
| A | `analysis/registered_params.yaml`, `analysis/params.py`, `analysis/verdicts.py`, `analysis/text_rules.py`, `registration/read_before_registration.tsv`, `registration/reference_seeds.tsv`, `registration/published_rankings.tsv`, `paper/gen_tables_v2.py`, `paper/verify_claims_v2.py`, `checks/consistency_v24.py`, `checks/consistency_v24_table.tsv`, `checks/test_verdicts.py`, `checks/test_params.py`, `checks/c12_same_minute.py`, `checks/c12_pret_holdout.py`, `checks/c12_timing.py`, `checks/c12_nips34_retention.py`, `checks/c12_as09_identity.py`, `checks/c12_ext_units.py`, `registration/c12/12.11`–`12.16.tsv`, `registration/c12/units_12.16_DRAFT.tsv`, `registration/v24_t2_items.tsv` |
| B | `analysis/paired_boot.py`, `analysis/v24_io.py`, `analysis/gt_analyze3.py`, `analysis/cluster/v2_4/gt_analyze3.py`, `analysis/paired_v24.py`, `analysis/make_class_map.py`, `analysis/secondary_b_v24.py`, `checks/fixtures_v24.py`, `checks/test_v24_stats.py`, `checks/test_v22_fixtures.py`, `checks/c12_backoff_label.py`, `checks/c12_variants.py`, `checks/c12_dkt_sakt.py`, `registration/c12/12.7`–`12.9.tsv` |
| C | `analysis/p1_rank_horizon.py`, `analysis/cluster/v2_4/p1_rank_horizon.py`, `analysis/h5_pool.py`, `analysis/pykt_fidelity.py`, `analysis/secondary_v24.py`, `registration/v24_runs.tsv`, `scripts/submit_v24.sh`, `checks/test_v24_secondary.py`, `checks/test_v24_h5_h6.py`, `checks/c12_scores.py`, `checks/c12_fit_inputs.py`, `checks/c12_histories.py`, `checks/c12_rowlen.py`, `checks/balance_table_v24.py`, `checks/c12_supervision_meta.py`, `registration/c12/12.1`–`12.4`, `12.6`, `X3.fullpath`, `E18.tsv` |
| D | v2.4a: `checks/expected_keys.py`, `checks/write_attest.py`, `checks/read_chosen.py`, `checks/c12_bestlr.py`, `checks/freeze_time.py`; v2.4b: `checks/blind_keys.py`, `checks/finite_check.py`, `checks/audit_reads.py`, `checks/freeze_capture.py`, `checks/make_manifest.py`, `checks/score_digest.py`, `checks/registered_manifest.py`, `checks/verify_receipts.py`, `checks/content_digest.py`, `checks/release_manifest.py`, `checks/c12_collect.py`, `checks/c12_cokt.py`, `checks/ledger_v24.py`, `checks/ednet_threads.py`, `analysis/run_registered.py`, `analysis/manifest_guard.py`, `registration/c12_results.tsv`, `registration/c12/12.5.tsv`, `registration/c12/12.10.tsv`, `registration/as2017_unscored_keys.tsv`, cluster queue-worker job steps |
| Nobody (unchanged, hashes registered) | `analysis/title_rule.py`, `checks/test_title_rule.py`, `analysis/kt_eval_common.py`, `checks/consistency_v22.py` and its table, every `registration/*.tsv` of v2.2, `paper/gen_tables.py`, `paper/verify_claims.py` |

Cross-package rules carried over from the work plan: hooks in `v24_io.py` for C and D are implemented by B; the
`assert_agree` calls are inserted by each file's owner; C sends the new `RANK_PAIR_FOLDBOOT` expectations to B, who
writes them into `test_v22_fixtures.py`; the cluster copies change together with the repository copies and differ
only in the lines of section 8.5; T2 items taken over from C keep C's files only through C (A takes C11–C12 into
`analysis/secondary_a_v24.py`, D takes C05 and C07 into `analysis/secondary_d_v24.py`, new files owned by the taker).

## Changes to this file

Requests go to the coordinator with the reason and the affected packages. A change to S2 stream keys or to S4/S5
fields after the first package has used them needs every owner's confirmation. Once v2.4b is committed, the frozen
parts change only by a new dated version of this file.

2026-12-13 afternoon (coordinator's decisions on package A's report): S5 keys `criteria_met`,
`criteria_met_with_h4_v2`, `h4_versions_disagree`, `title.input_records`, `title.nan_uncertain` and the H4 `versions`
entries `v2_pass`, `v2_cells`, `v2_per_cell`; four macros; the `verdicts.py` configuration key `lead_rule`; the
registration table `registration/v24_t2_items.tsv` (all owner A).

## Open points decided conservatively

The defaults for the open points that touch these interfaces (items 5–10, 12–15, 17–22, 25 and 26 of section 4 of
the work plan) are recorded in the local decision log (summarised in section 5 of Addendum v2.4), for the coordinator's review
before v2.4b is pushed. In short: output headers in sidecars (5); key checks by the launcher plus an in-script
manifest guard (6); v2.2 streams registered, the v2.3c stream as a sensitivity for H4 and the headline S−G only (7);
H4 from a new run with the mixed seed rule of section 9.4, the all-s0 version as a sensitivity (8); p1x files in both
manifests with their attestation status (9); B = 20,000 as a reported sensitivity that never decides (10); secondary
analysis 17 reduced to the Table 6.3 assertion and the generated table (12); new `gen_tables_v2.py` and
`verify_claims_v2.py` (13); the consistency check compares rules only against the draft named by its SHA-256 (14);
audit after the manifest hash and before the first reading, as a verdicts input (15); one `RANK_PAIR_FOLDBOOT` fold
draw per benchmark shared by every model (17); rule 5 on [30 days, closure) with [30, 48) days as a sensitivity (18);
H3 counted on run A's pooled-replicate D with the fold-equal D as a sensitivity (19); undefined estimates of rule 1
counted per benchmark, undefined draws per draw (20); §16 mapped to cells at (hypothesis, model, benchmark, arm, q,
statistic) (21); section 12 results per fold, cell status derived (22); the CoKT peer check run on the H5 cut-offs as
an extra coverage column only (25); two new registration tables for reference seeds and published rankings (26).
