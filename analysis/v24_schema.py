"""Shared schemas of the Addendum v2.4 code (analysis/v24_interfaces.md, S4-S12): names, field lists, enums,
validators, the JSON writer and the readers of the shared TSV tables. Owner: coordinator (frozen on 2026-12-13).
A package that needs a change asks the coordinator; no package edits this file.

Everything here is pure: no file is read except where a function takes a path, and nothing reads predictions.
"""
import csv
import json
import math
import re
from pathlib import Path

SCHEMA_VERSION = 1

# ----------------------------------------------------------------------------------------------- names
BENCHMARKS = ("assist2017", "nips_task34", "assist2009", "ednet", "algebra2005", "bridge2algebra2006", "assist2012",
              "xes3g5m", "junyi2015", "slepemapy")
# model names are the code names of the analysis scripts; "ours" is the probe (registration tables say "probe")
MODELS = ("ours", "pop_only", "marginal", "akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer", "qdktb",
          "cokt", "bestlrplus", "akt_rt", "simplekt_rt", "qdkt_rt", "qdktb_rt", "sparsekt_tuned")
MODEL_ALIASES = {"probe": "ours", "base_qdkt": "qdkt", "best_lr_plus": "bestlrplus"}
# canonical arms (S8, section 17 l.936): S = std, G = gt<q>, PG = pg<q>u (folds by learner; run A's "pgu", run D's
# "pg"), PG_ROW = gt_analyze3's legacy "pg" (folds by row, never built), R = r<q>{,b,c}, P = p<q>, LP = lp<q>,
# V = v<q>f<f>
ARMS = ("S", "G", "PG", "PG_ROW", "R", "P", "LP", "V")
SCRIPT_ARM = {"std": "S", "gt": "G", "pgu": "PG", "pg": None, "r": "R", "p": "P", "lp": "LP", "v": "V"}  # "pg" depends on the script
CUTOFFS = ("50", "60", "70", "80", "90")
SEED_TAGS = {"": 0, "_s1": 1, "_s2": 2}

# ----------------------------------------------------------------------------------------------- S4 records
VERSIONS = (
    "registered",            # the version that decides (section 9.5)
    "v2",                    # interval of Addendum v2 (H4, section 6.2)
    "fold_paired",           # sections 6.2, 6.5, 6.6
    "fold_paired_v23stream",  # sensitivity: the same statistic on the v2.3c stream (decision log, ambiguity 7)
    "learners_only",         # H1 third column: five fits fixed, learners drawn (section 6.6)
    "paired_seed",           # H4 paired seeds (section 6.2)
    "balanced",              # section 6.5
    "common_seed", "all_seed", "per_seed", "seed_ensemble",
    "learner_item", "school", "class_modal", "class_actual",
    "shared_s", "shared_folds", "shared_items", "renorm",
    "extreme_low", "extreme_high",
    "verified",              # section 12(b)
    "mc20k",                 # section 6.9 sensitivity, B = 20,000
    "sensitivity",           # any other registered sensitivity; `extra.sensitivity` names it
)
SEED_SETS = ("s0", "all", "common", "per_seed", "mixed")   # mixed: s0 for new models / Best-LR+, all for the others
REASONS = ("missing_fold", "missing_cell", "missing_rdraw", "missing_window", "single_class_fold", "single_class_window",
           "empty_seed_intersection", "below_support", "undefined_point", "not_run_by_design", "not_in_roster",
           "input_failed_check", "link_failed", "not_applicable", "other")
STAT_FIELDS = {   # field -> (types, required)
    "schema": (str, True), "record_key": (str, True), "stat_id": (str, True), "section": (str, True),
    "run_id": (str, True), "benchmark": (str, True), "q": ((str, type(None)), True), "windows": ((list, type(None)), False),
    "models": (list, True), "arms": (list, True), "contrast": (str, True), "mask": (str, True),
    "version": (str, True), "seed_set": (str, True),
    "point": ((float, int, type(None)), True), "ci": ((list, type(None)), True), "ci_level": (float, True),
    "B": (int, True), "n_valid": (int, True), "n_nan": (int, True), "nan_flag": (bool, True),
    "nan_bound_ci": ((dict, type(None)), False),
    "tail_share": ((float, int, type(None)), True), "tail_direction": ((int, type(None)), False),
    "mc_se": ((float, int, type(None)), True), "mc_flag": ((bool, type(None)), True),
    "evaluable": (bool, True), "reason": ((str, type(None)), True), "reason_detail": ((str, type(None)), False),
    "folds": (list, True), "seeds": ((dict, type(None)), False), "rdraws": ((list, type(None)), False),
    "counts": (dict, True), "passes_rule": ((bool, type(None)), True),
    "inputs": (list, True), "rng": (dict, True), "units": (str, True),
    "draws_ref": ((str, type(None)), False), "extra": (dict, False),
}
COUNT_KEYS = ("n_events", "n_pos", "n_neg", "n_learners", "n_clusters", "n_items")   # each int or {fold: int}
RNG_KEYS = ("learner_family", "learner_resample_sha256", "fold_stream", "fold_draw_sha256", "item_draw_sha256",
            "rep_stream", "stream_root")
UNITS = ("points", "fraction", "count", "tau", "probability")


def record_key(rec):
    """Unique key of an S4 record: stat_id|benchmark|q-or-windows|models|arms|mask|version|seed_set"""
    win = rec.get("q") if rec.get("q") is not None else "+".join(rec.get("windows") or [])
    return "|".join([rec["stat_id"], rec["benchmark"], str(win), ",".join(rec["models"]), ",".join(rec["arms"]),
                     rec["mask"], rec["version"], rec["seed_set"]])


def _finite_or_none(x):
    return x is None or (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x))


def validate_stat_record(rec):
    """List of problems of one S4 record (empty list = valid). Checks types, enums, finiteness (no NaN or inf:
    undefined values are null with a reason), interval order, the record key and the NaN flag rule."""
    err = []
    for f, (types, req) in STAT_FIELDS.items():
        if f not in rec:
            if req:
                err.append(f"missing field {f}")
            continue
        if not isinstance(rec[f], types) or (types is int and isinstance(rec[f], bool)):
            err.append(f"field {f} has type {type(rec[f]).__name__}")
    if err:
        return err
    extra_fields = set(rec) - set(STAT_FIELDS)
    if extra_fields:
        err.append(f"unknown fields {sorted(extra_fields)} (put them under 'extra')")
    if rec["schema"] != f"S4/{SCHEMA_VERSION}":
        err.append("schema must be S4/1")
    if rec["version"] not in VERSIONS:
        err.append(f"version {rec['version']!r} not in VERSIONS")
    if rec["seed_set"] not in SEED_SETS:
        err.append(f"seed_set {rec['seed_set']!r}")
    if rec["units"] not in UNITS:
        err.append(f"units {rec['units']!r}")
    if rec["benchmark"] not in BENCHMARKS + ("pooled",) and not rec["benchmark"].startswith("fx"):
        err.append(f"benchmark {rec['benchmark']!r}")
    if any(m not in MODELS for m in rec["models"]):
        err.append(f"unknown model in {rec['models']}")
    if any(a not in ARMS for a in rec["arms"]):
        err.append(f"unknown arm in {rec['arms']}")
    for f in ("point", "tail_share", "mc_se"):
        if not _finite_or_none(rec[f]):
            err.append(f"{f} is not finite (use null and a reason)")
    if rec["ci"] is not None:
        if len(rec["ci"]) != 2 or not all(_finite_or_none(x) and x is not None for x in rec["ci"]):
            err.append("ci must be [lower, upper] of finite numbers or null")
        elif rec["ci"][0] > rec["ci"][1]:
            err.append("ci lower end above upper end")
    if rec["n_valid"] + rec["n_nan"] != rec["B"]:
        err.append("n_valid + n_nan != B")
    if rec["B"] > 0 and rec["nan_flag"] != (rec["n_nan"] / rec["B"] > 0.01):
        err.append("nan_flag must be n_nan / B > 0.01")
    if not rec["evaluable"] and rec["reason"] is None:
        err.append("a record that is not evaluable needs a reason")
    if rec["reason"] is not None and rec["reason"] not in REASONS:
        err.append(f"reason {rec['reason']!r} not in REASONS")
    if rec["evaluable"] and rec["point"] is None:
        err.append("evaluable record without a point")
    for k in rec["counts"]:
        if k not in COUNT_KEYS:
            err.append(f"unknown count {k}")
    for k in rec["rng"]:
        if k not in RNG_KEYS:
            err.append(f"unknown rng key {k}")
    if rec["record_key"] != record_key(rec):
        err.append("record_key does not match record_key(rec)")
    return err


# ----------------------------------------------------------------------------------------------- JSON output
def dumps(obj):
    """Canonical JSON of every S4/S5/S8 file: sorted keys, indent 1, UTF-8, Python float repr (lossless for
    float64), NaN and inf refused (ValueError). Trailing newline."""
    return json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(dumps(obj), encoding="utf-8", newline="\n")


def records_file(run_id, records, header=None):
    """The object written to ours_results/v24/records/<run_id>.json: {"schema": "S4F/1", "run_id", "header",
    "records": [...]} with records sorted by record_key. Raises ValueError on an invalid or duplicate record."""
    keys = set()
    for r in records:
        e = validate_stat_record(r)
        if e:
            raise ValueError(f"invalid S4 record {r.get('record_key')}: {e}")
        if r["record_key"] in keys:
            raise ValueError(f"duplicate record_key {r['record_key']}")
        keys.add(r["record_key"])
    return {"schema": f"S4F/{SCHEMA_VERSION}", "run_id": run_id, "header": header or {},
            "records": sorted(records, key=lambda r: r["record_key"])}


def load_records(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("schema") != f"S4F/{SCHEMA_VERSION}":
        raise ValueError(f"{path}: not an S4 records file")
    return d["records"]


# ----------------------------------------------------------------------------------------------- S5 verdicts
VERDICTS = ("holds", "does_not_hold", "not_evaluable")
EVIDENCE_LABELS = ("prospective", "mixed", "exploratory", "timing_unresolved")
HYPOTHESES = ("H1", "H2", "H3", "H4", "H5", "H6")
S5_HYP_FIELDS = ("verdict", "rule", "missing_cells", "counts", "versions", "unread_subset", "evidence_label",
                 "verified_version", "records", "wording_v2")
MACRO_RE = re.compile(r"^\\v[A-Z][A-Za-z]*$")   # LaTeX macro names: letters only, prefix \v


# ----------------------------------------------------------------------------------------------- S7 ledger, S10 read log
# As written by checks/write_attest.py of Addendum v2.4a (attest_file): one JSON object per line, sort_keys. The
# committed v2.4a code defines these; this list follows it and readers must accept it as is.
LEDGER_FIELDS = ("file", "fit", "check_version_sha256", "expected_keys_sha256", "split_file", "job_id", "task", "host",
                 "n_expected", "n_scores", "finite_all", "pass", "sha256", "reason", "time")
LEDGER_OPTIONAL = ("size", "mtime_ns")      # present when the file existed and was rewritten by the run
# fit.arm is the raw dataset tag after the benchmark ('std', 'gt70', 'pg70u', 'r70b', ...); fit.R is '' or the R
# draw; fit.kind is 'test' | 'test_window' | 'valid'. Map to S8 roles with v24_io.canonical_from_tag(fit['arm']).
LEDGER_FIT_FIELDS = ("benchmark", "dataset", "arm", "q", "model", "fold", "seed", "R", "tag", "kind", "script")
# As written by checks/read_chosen.py of Addendum v2.4a; every later reader (blind_keys.py, finite_check.py,
# run_registered.py) writes the same core fields and may add entry_ids (S8 entry IDs read).
READLOG_FIELDS = ("time", "end", "reader", "script", "script_sha256", "run_id", "files", "status", "shown", "purpose")
READLOG_FILE_FIELDS = ("file", "sha256")    # each element of `files`; extra keys (arm, source, entry_id) allowed
READLOG_OPTIONAL = ("entry_ids",)

# ----------------------------------------------------------------------------------------------- S8 manifest
MANIFEST_ENTRY_FIELDS = ("entry_id", "path", "kind", "sha256", "size", "mtime_at_freeze", "role", "writer_sha256",
                         "attestation", "score_digest_sha256", "submanifest")
ROLE_FIELDS = ("benchmark", "model_variant", "canonical_arm", "q", "fold", "seed", "R_draw")
ENTRY_KINDS = ("prediction", "test_file", "split_meta", "gt_info", "split_record", "selection", "school_map",
               "class_map", "script", "ledger", "awaiting_list", "named_cells", "table", "register", "derived")
ATTESTATION = re.compile(r"^(ledger:\d+|awaiting_validation|not_verifiable_pre_deployment|none)$")


def entry_id(rel_path):
    """Manifest entry ID: 'm:' + the path relative to the kit root, POSIX separators."""
    return "m:" + Path(rel_path).as_posix().lstrip("/")


# ----------------------------------------------------------------------------------------------- S9 run definitions
RUN_COLUMNS = ("run_id", "section", "script", "argv", "env", "binding_ref", "outputs", "seed_set", "after",
               "on_cell_failure", "B", "purpose")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
ON_FAILURE = ("drop_dependent", "stop")


def load_runs(path):
    """Rows of registration/v24_runs.tsv as dicts; argv, env and outputs are JSON (list, object, list)."""
    out = []
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        if tuple(rd.fieldnames or ()) != RUN_COLUMNS:
            raise ValueError(f"{path}: columns must be {RUN_COLUMNS}")
        for r in rd:
            if not RUN_ID_RE.match(r["run_id"]) or r["on_cell_failure"] not in ON_FAILURE:
                raise ValueError(f"{path}: bad run row {r['run_id']!r}")
            r["argv"], r["env"], r["outputs"] = json.loads(r["argv"]), json.loads(r["env"]), json.loads(r["outputs"])
            r["after"] = [x for x in r["after"].split(",") if x]
            r["B"] = int(r["B"]) if r["B"] else None
            out.append(r)
    return out


# ----------------------------------------------------------------------------------------------- S11 section 12 checks
C12_COLUMNS = ("check", "granularity", "benchmark", "model", "arm", "q", "fold", "seed", "R_draw", "path", "status",
               "reason", "evidence_sha256", "check_script_sha256")
# checks/c12_bestlr.py of Addendum v2.4a writes the earlier five-column form (c12_bestlr_results.tsv). It is fixed by
# that commit; c12_collect.py (package D) maps each of its rows to C12_COLUMNS with granularity "path",
# path = fit_or_path, the fit fields empty, and check_script_sha256 = SHA-256 of the committed c12_bestlr.py.
C12_LEGACY_COLUMNS = ("check", "fit_or_path", "status", "reason", "evidence_sha256")
C12_STATUS = ("pass", "mismatch", "not_verifiable", "not_applicable")
C12_GRANULARITY = ("fold", "path")


def write_c12_rows(rows, path):
    """Write one check's rows to registration/c12/<check>.tsv (one file per check script; the merge into
    registration/c12_results.tsv is package D's). Validates the columns and the status vocabulary."""
    for r in rows:
        if set(r) != set(C12_COLUMNS) or r["status"] not in C12_STATUS or r["granularity"] not in C12_GRANULARITY:
            raise ValueError(f"bad c12 row: {r}")
        if r["status"] != "pass" and not r["reason"]:
            raise ValueError(f"c12 row without a reason: {r}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=C12_COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in sorted(rows, key=lambda r: tuple(str(r[c]) for c in C12_COLUMNS[:10])):
            w.writerow(r)


def aggregate_c12(statuses):
    """Cell status of one check from its fold rows (ambiguity 22): mismatch if any fold mismatches; pass if every
    required fold passes; not_applicable if every row is; otherwise not_verifiable."""
    s = list(statuses)
    if not s:
        return "not_verifiable"
    if "mismatch" in s:
        return "mismatch"
    if all(x == "not_applicable" for x in s):
        return "not_applicable"
    if all(x in ("pass", "not_applicable") for x in s):
        return "pass"
    return "not_verifiable"


# ----------------------------------------------------------------------------------------------- S12 audit hits
AUDIT_COLUMNS = ("hit_id", "channel", "file", "time", "benchmark", "model", "arm", "q", "fold", "seed", "family",
                 "pattern_id", "disclosure")
AUDIT_DISCLOSURE = ("disclosed", "generated", "unobservable", "undetermined")

# ----------------------------------------------------------------------------------------------- stops
STOP_CODES = ("KEYS", "LABELS", "HASH", "COUNT", "TABLE63", "MIXRUN", "MISSING_REQUIRED", "PARAMS", "SCHEMA", "BINDING")


def stop(code, msg):
    """Stop a registered run: SystemExit with the message 'V24-STOP <CODE>: <msg>' (exit status 1). The launcher
    (analysis/run_registered.py) parses the code. A run that stops writes no output (section 9.1 step 4)."""
    if code not in STOP_CODES:
        raise ValueError(code)
    raise SystemExit(f"V24-STOP {code}: {msg}")
