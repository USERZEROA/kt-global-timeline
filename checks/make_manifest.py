"""The manifest job of step 4 (Addendum v2.2, sections 1.6 step 4, 5.6, 9.2, 9.3 and 17; Addendum v2.3 G8). Code of
Addendum v2.4b, item D09. Written and tested on synthetic kits only; it runs on real files only after V2_FREEZE.

Input: the capture made at V2_FREEZE by checks/freeze_time.py capture (v2.4a): the snapshot directory, its
capture_record.tsv (path, size, mtime, sha256, status, version_source), capture.json and capture_later_versions.tsv,
and the freeze record (V2_FREEZE.json). Membership and bytes are those of the captured versions (section 5.6), never
those of the live tree: every captured file is re-hashed in the snapshot and must match the capture record.

Output (all JSON written with sorted keys; nothing is printed but counts):
  manifest_v2freeze.json / .tsv   interface S8: one entry per captured file with kind, SHA-256, size, modification
                                  time at the freeze, role (predictions), writer SHA-256, attestation, canonical score
                                  digest (predictions, checks/score_digest.py) and sub-manifest
  awaiting_validation.tsv         entries without a write-time attestation (section 4.2(d)); its SHA-256 is in the
                                  manifest
  binding.json                    interface S8b: run_id -> expected entries and statistic -> entries, expanded from
                                  the registered binding rules (registration/v24_binding_rules.tsv) over the roles of
                                  the manifest; required fold fits that are absent are listed as missing
  manifest_p1x.json               the sub-manifest of Addendum v2.3 G8: p1x entries with a passing attestation, and
                                  the p1x entries awaiting validation (decision log item 9: a view, no entry removed)
  manifest_postfreeze.json        files rewritten or written after V2_FREEZE, by name, size, time and cause (5.5, 5.6)
  manifest_job.json               actual start and end of the job, script and input SHA-256, output SHA-256

Attestation of a prediction entry: 'ledger:<n>' if line n (1-based) of the blind ledger attests the same path with
the same SHA-256 and passes (the last such line); otherwise 'awaiting_validation' if it was modified before the push
of Addendum v2.2 (07:56:55 US Eastern, 2026-12-13); 'not_verifiable_pre_deployment' if modified after the push and
before the attestation was deployed (--attest-deployed); 'none' otherwise.

Roles. Predictions under the registered roots are parsed from their names (the patterns of gt_analyze3.py and
p1_rank_horizon.py files(), as analysis/v24_io.pred_path writes them); others (p1x, retuned runs) through
--role-table (regex -> role JSON); an unparsed prediction gets role null and can be bound only by path.

Extra inputs (decision D-20). Inputs of section 9.2 that the capture did not take (training scripts and wrappers
whose SHA-256 the manifest must give, the class map and its raw sources, registration tables kept in the repository)
are listed in --extra-inputs (registration/v24_extra_inputs.tsv: path, location, kind, required, expected_sha256,
listed_by, reason; packages B and C add their rows through the interface file). location 'kit': the path (a glob is
allowed) is relative to --kit; each file must have a modification time no later than V2_FREEZE, otherwise it is
flagged and listed under timing_to_be_verified (reason 'extra input modified after V2_FREEZE'), not entered. A file
that changes while it is copied is flagged the same way. location 'repo': the path is relative to --repo and the bytes
must have expected_sha256 (the SHA-256 in the commit pushed before V2_FREEZE); otherwise the job stops. A kit row with
expected_sha256 (as listed by the package that names it) stops the job if its bytes differ. Entered extras
are copied, hashed while copied, into <out>/extra_snapshot/<path> (repo files under _repo/) and made read-only; their
entries have the S8 fields and submanifest 'main'. A required row without a file stops the job; an optional one is
listed as missing. The manifest's top level adds extra_inputs (every row with its status) and extra_snapshot.
Kinds: the check records of D05 and E10 captured from p1n/v24a_runs/ are 'derived' entries.
Outputs of a section 4.2(b) retry after V2_FREEZE are not entries of this manifest: checks/capture_addendum.py writes
them into a supplement manifest of their own, admitted by the launcher only for the runs registered for it (D-42, D-45).
Binding rules of kind 'supplement' (roster predictions under the retry's paths) become the run's supplement_patterns;
with --supplement <supplement_manifest.json> (repeatable) each required pattern must match a supplement entry (else
listed as missing); without it they are listed as awaiting_supplement, not as missing.
Retuned runs: the test predictions under ours_results/p1n/tune/plugin_pred that the selection of the retuned runs
(ours_results/p1n/tune/selection.json in the snapshot; only its 'tag' fields are read) names get the role that
gt_analyze3.py uses for them (model variant '<model>_rt'); other retuning files have no role and bind by path only.

python -I make_manifest.py --snapshot SNAP --capture DIR --freeze-record F --ledger L --attest-deployed ISO
                           --rules registration/v24_binding_rules.tsv --out DIR
                           [--writers TSV] [--role-table TSV] [--runs registration/v24_runs.tsv]
                           [--extra-inputs registration/v24_extra_inputs.tsv --kit KIT --repo REPO]
"""
import argparse
import csv
import fnmatch
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
import score_digest as SD  # noqa: E402
import v24d_common as C  # noqa: E402
import v24_io  # noqa: E402
import v24_schema as VS  # noqa: E402

SCRIPT_SHA = C.sha256_file(Path(__file__))
PRED_RX = re.compile(r"_(test_window|test|valid)_fold(\d+)\.npy$")
PROBE_TAGS = {"s_full": "ours", "pop_only": "pop_only", "marginal": "marginal"}


# ------------------------------------------------------------------ kinds and roles
def kind_of(rel):
    n = rel.rsplit("/", 1)[-1]
    if PRED_RX.search(n):
        return "prediction"
    if n in ("test_sequences_quelevel.csv", "test_window_sequences_quelevel.csv"):
        return "test_file"
    if n == "gt_info.json":
        return "gt_info"
    if n in ("train_valid_sequences_quelevel.csv", "keyid2idx.json", "data_config.json") or n.endswith("_quelevel.csv"):
        return "split_meta"
    if re.match(r"(sel_keys|sel_info|resalt_info)", n):
        return "split_record"
    if n == "selection.json":
        return "selection"
    if n == "school_map.csv":
        return "school_map"
    if n == "class_map.csv":
        return "class_map"
    if n.startswith("blind_ledger") and n.endswith(".jsonl"):
        return "ledger"
    if n.startswith("named_cells"):
        return "named_cells"
    if n == "h3_register.tsv":
        return "register"
    if n.startswith("table_") and n.endswith(".tsv"):
        return "table"
    if n.endswith((".py", ".sh", ".sbatch")):
        return "script"
    if rel.startswith("p1n/v24a_runs/"):                   # records of the D05 and E10 checks (decision D-21)
        return "derived"
    return None


def split_ds(dsarm):
    for b in sorted(VS.BENCHMARKS, key=len, reverse=True):
        if dsarm == b:
            return b, "std"
        if dsarm.startswith(b + "_"):
            return b, dsarm[len(b) + 1:]
    m = re.match(r"(fx[0-9a-z]*)(?:_(.+))?$", dsarm)       # synthetic benchmarks of the fixtures
    if m:
        return m.group(1), m.group(2) or "std"
    return None, None


def _role(bench, model, tag, fold, seed):
    arm, q, rd, _vf = v24_io.canonical_from_tag(tag)
    return {"benchmark": bench, "model_variant": model, "canonical_arm": arm, "q": q, "fold": int(fold), "seed": int(seed),
            "R_draw": rd}


TUNE_DIR = "ours_results/p1n/tune/plugin_pred"
TUNE_SELECTION = "ours_results/p1n/tune/selection.json"


def retuned_roles(selection):
    """{file stem: role without fold} for the retuned files named by the selection, as gt_analyze3.py reads them:
    <TUNE_DIR>/{ds}{suf}_{model}_none{tag}{seed tag}_test_fold{f}.npy, model variant '<model>_rt'"""
    out = {}
    for key, v in (selection or {}).items():
        if "|" not in key or not isinstance(v, dict) or v.get("tag") is None:
            continue
        dsarm, base = key.split("|", 1)
        b, tag = split_ds(dsarm)
        if not b:
            continue
        try:
            arm, q, rd, _vf = v24_io.canonical_from_tag(tag)
        except ValueError:
            continue
        for st, seed in (("", 0), ("_s1", 1), ("_s2", 2)):
            out[f"{dsarm}_{base}_none{v['tag']}{st}"] = {"benchmark": b, "model_variant": f"{base}_rt", "canonical_arm": arm,
                                                          "q": q, "seed": seed, "R_draw": rd}
    return out


def role_from_path(rel, role_table=(), retuned=None):
    """(role or None, split or None, note)"""
    m = PRED_RX.search(rel)
    if not m:
        return None, None, "not a prediction"
    split, fold = m.group(1), m.group(2)
    for rx, role in role_table:
        if rx.search(rel):
            r = dict(role); r["fold"] = int(fold)
            return r, split, "role table"
    d, n = rel.rsplit("/", 1)
    stem = n[:PRED_RX.search(n).start()]
    if d == TUNE_DIR:
        r = (retuned or {}).get(stem)
        if r:
            return dict(r, fold=int(fold)), split, "retuned selection"
        return None, split, "retuning file not named by the selection (bind by path)"
    try:
        if d == "ours_results/gt/plugin_pred":
            mm = re.match(r"^(.+)_([a-z0-9]+)_none(_s[12])?$", stem)
            if mm:
                b, tag = split_ds(mm.group(1))
                if b:
                    return _role(b, mm.group(2), tag, fold, mm.group(3)[2:] if mm.group(3) else 0), split, "name"
        elif d in ("ours_results/strict", "ours_results/gt"):
            mm = re.match(r"^(.+)_question_(s_full|pop_only|marginal)$", stem)
            if mm:
                b, tag = split_ds(mm.group(1))
                if b and not (d == "ours_results/strict" and tag != "std"):
                    return _role(b, PROBE_TAGS[mm.group(2)], tag, fold, 0), split, "name"
        elif d == "ours_results/gt_bestlr":
            mm = re.match(r"^(.+)_question_bestlrplus$", stem)
            if mm:
                b, tag = split_ds(mm.group(1))
                if b:
                    return _role(b, "bestlrplus", tag, fold, 0), split, "name"
    except ValueError:
        pass
    return None, split, "no role (not a registered file pattern; bind by path)"


def load_role_table(path):
    out = []
    if path:
        for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
            role = json.loads(r["role"])
            if set(role) != set(VS.ROLE_FIELDS) - {"fold"}:
                raise SystemExit(f"role table: role must have {sorted(set(VS.ROLE_FIELDS) - {'fold'})}")
            out.append((re.compile(r["regex"]), role))
    return out


# ------------------------------------------------------------------ ledger and writers
def load_ledger(path):
    """{rel path: [(line number, record)]} of passing attestations"""
    out = {}
    if path and Path(path).exists():
        for n, line in enumerate(open(path, encoding="utf-8"), 1):
            line = line.strip()
            if line:
                r = json.loads(line)
                if r.get("pass"):
                    out.setdefault(r["file"], []).append((n, r))
    return out


def attestation(rel, sha, mtime, led, deployed):
    good = [(n, r) for n, r in led.get(rel, []) if r.get("sha256") == sha]
    if good:
        return f"ledger:{max(n for n, _r in good)}", good[-1][1]
    t = C.parse_time(mtime)
    if t < C.PUSH_V22:
        return "awaiting_validation", None
    if deployed is not None and t < deployed:
        return "not_verifiable_pre_deployment", None
    return "none", None


# ------------------------------------------------------------------ binding
def load_rules(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))
    for r in rows:
        if set(r) != {"run_id", "statistic", "selector"} or not VS.RUN_ID_RE.match(r["run_id"]):
            raise SystemExit(f"{path}: columns run_id, statistic, selector; bad row {r}")
        r["selector"] = json.loads(r["selector"])
    return rows


def _as_list(v):
    return v if isinstance(v, list) else [v]


_IDX = {}


def _bracket_names(glob, limit=5000):
    """every concrete path of a glob whose only wildcards are simple classes such as [0-4] or [0-9]; None otherwise"""
    import itertools
    if "*" in glob or "?" in glob:
        return None
    parts, i = [], 0
    while i < len(glob):
        if glob[i] == "[":
            j = glob.index("]", i)
            body = glob[i + 1:j]
            if body.startswith(("!", "^")):
                return None
            chars, k = [], 0
            while k < len(body):
                if k + 2 < len(body) and body[k + 1] == "-":
                    chars += [chr(c) for c in range(ord(body[k]), ord(body[k + 2]) + 1)]; k += 3
                else:
                    chars.append(body[k]); k += 1
            parts.append(chars); i = j + 1
        else:
            parts.append([glob[i]]); i += 1
    n = 1
    for c in parts:
        n *= len(c)
        if n > limit:
            return None
    return ["".join(x) for x in itertools.product(*parts)]


def _candidates(entries, glob):
    """entries that can match a path glob: by exact path, or by directory when the directory part has no wildcard
    (an index built once per entry list; 5e4 rules over 2.5e4 entries would otherwise take hours)"""
    key = id(entries)
    if key not in _IDX:
        by_path, by_dir = {}, {}
        for e in entries:
            by_path.setdefault(e["path"], []).append(e)
            by_dir.setdefault(e["path"].rsplit("/", 1)[0] if "/" in e["path"] else "", []).append(e)
        _IDX.clear(); _IDX[key] = (by_path, by_dir, entries)
    by_path, by_dir, _keep = _IDX[key]
    wild = any(ch in glob for ch in "*?[")
    if not wild:
        return by_path.get(glob, [])
    names = _bracket_names(glob)
    if names is not None:                                  # only [..] classes: look the concrete names up
        return [e for n in names for e in by_path.get(n, [])]
    d = glob.rsplit("/", 1)[0] if "/" in glob else ""
    if not any(ch in d for ch in "*?["):
        return by_dir.get(d, [])
    return entries


def expand(sel, entries):
    """(entry IDs, missing required fold fits) of one selector. Prediction selectors list values per role field
    (null = no filter for that field); 'split' defaults to 'test'; 'fold' to 0-4. Other selectors use 'kind' and
    'path_glob'."""
    kind = sel.get("kind", "prediction")
    if kind != "prediction":                               # kind "*": any non-prediction entry matching path_glob
        ids = [e["entry_id"] for e in _candidates(entries, sel.get("path_glob", "*"))
               if (e["kind"] == kind or (kind == "*" and e["kind"] != "prediction"))
               and fnmatch.fnmatchcase(e["path"], sel.get("path_glob", "*"))]
        missing = [{"path_glob": sel.get("path_glob"), "kind": kind}] if (sel.get("required", True) and not ids) else []
        return ids, missing
    if "path_glob" in sel:
        ids = [e["entry_id"] for e in _candidates(entries, sel["path_glob"])
               if e["kind"] == "prediction" and fnmatch.fnmatchcase(e["path"], sel["path_glob"])
               and (e.get("role") or not sel.get("require_role"))]
        return ids, ([{"path_glob": sel["path_glob"]}] if (sel.get("required", True) and not ids) else [])
    split = sel.get("split", "test")
    folds = [int(f) for f in _as_list(sel.get("fold", [0, 1, 2, 3, 4]))]
    filt = {k: [None if x is None else str(x) for x in _as_list(sel[k])] for k in VS.ROLE_FIELDS
            if k in sel and k != "fold"}
    keys = [k for k in VS.ROLE_FIELDS if k in filt]          # fields the selector fixes (fold handled apart)
    ids, have = [], set()
    for e in entries:
        r = e.get("role")
        if e["kind"] != "prediction" or not r or e.get("_split") != split or int(r["fold"]) not in folds:
            continue
        if all((None if r.get(k) is None else str(r.get(k))) in vals for k, vals in filt.items()):
            ids.append(e["entry_id"])
            have.add(tuple(None if r.get(k) is None else str(r.get(k)) for k in keys) + (int(r["fold"]),))
    missing = []
    if sel.get("required", True):
        import itertools
        for combo in itertools.product(*[filt[k] for k in keys]):
            role = dict(zip(keys, combo))
            arm = role.get("canonical_arm")
            if arm == "S" and role.get("q") is not None:
                continue                                       # S files carry no cut-off
            if arm not in ("S", None) and "q" in role and role["q"] is None:
                continue                                       # every other arm has one
            if "R_draw" in role and (arm == "R") != (role["R_draw"] is not None):
                continue
            for f in folds:
                if tuple(combo) + (f,) not in have:
                    missing.append({**role, "fold": f, "split": split})
    return ids, missing


def make_binding(rules, entries, manifest_sha, sup_entries=None):
    """Selectors with "guard": false bind inputs that the script reads without the manifest guard (test files, split
    metadata, gt_info): they go to view_entries, which the launcher copies into the run view with a hash check, and
    are not counted by the guard; every other selector binds entries the guard counts (expected_entries). Decision
    D-23."""
    runs = {}
    for r in rules:
        run = runs.setdefault(r["run_id"], {"expected_entries": set(), "view_entries": set(), "statistics": {}, "missing": [],
                                            "derived_patterns": [], "supplement_patterns": [], "awaiting_supplement": []})
        if r["selector"].get("kind") == "tool":           # inputs checked by the stamped N9/N10 tools (D-44)
            continue
        if r["selector"].get("kind") == "supplement":     # captured after V2_FREEZE, supplementary manifest (D-45)
            q = {"path_glob": r["selector"]["path_glob"], "required": bool(r["selector"].get("required", True))}
            run["supplement_patterns"].append(q)
            if sup_entries is None:
                if q["required"]:
                    run["awaiting_supplement"].append(q)
            elif q["required"] and not any(fnmatch.fnmatchcase(e["path"], q["path_glob"]) for e in sup_entries):
                run["missing"].append({"path_glob": q["path_glob"], "kind": "supplement", "statistic": r["statistic"]})
            continue
        if r["selector"].get("kind") == "derived":        # outputs of earlier runs: matched by the launcher (D-31)
            run["derived_patterns"].append({"path_glob": r["selector"]["path_glob"], "required": bool(r["selector"].get("required", True))})
            continue
        ids, missing = expand(r["selector"], entries)
        if r["selector"].get("guard", True):
            run["statistics"].setdefault(r["statistic"], set()).update(ids)
            run["expected_entries"].update(ids)
        else:
            run["view_entries"].update(ids)
        run["missing"] += [{**m, "statistic": r["statistic"]} for m in missing]
    out = {}
    for k, v in runs.items():
        out[k] = {"expected_entries": sorted(v["expected_entries"]), "view_entries": sorted(v["view_entries"] - v["expected_entries"]),
                  "statistics": {s: sorted(x) for s, x in sorted(v["statistics"].items())},
                  "missing": sorted(v["missing"], key=lambda m: json.dumps(m, sort_keys=True)),
                  "derived_patterns": sorted(v["derived_patterns"], key=lambda d: d["path_glob"])}
        if v["supplement_patterns"]:
            out[k]["supplement_patterns"] = sorted(v["supplement_patterns"], key=lambda d: d["path_glob"])
            out[k]["awaiting_supplement"] = sorted(v["awaiting_supplement"], key=lambda d: d["path_glob"])
    return {"schema": "S8b/1", "manifest_sha256": manifest_sha, "runs": out}


# ------------------------------------------------------------------ extra inputs (decision D-20)
EXTRA_COLUMNS = ("path", "location", "kind", "required", "expected_sha256", "listed_by", "reason")


def load_extras(path):
    rows = list(csv.DictReader((ln for ln in open(path, encoding="utf-8") if not ln.startswith("#")), delimiter="\t"))
    for r in rows:
        if tuple(r) != EXTRA_COLUMNS or r["location"] not in ("kit", "repo") or r["kind"] not in VS.ENTRY_KINDS \
                or r["required"] not in ("yes", "no"):
            raise SystemExit(f"{path}: columns {EXTRA_COLUMNS}, location kit|repo, a kind of S8, required yes|no; bad row {r}")
        if r["location"] == "repo" and len(r["expected_sha256"]) != 64:
            raise SystemExit(f"{path}: a repository row needs expected_sha256 ({r['path']})")
    return rows


def _copy_hashed(src, dst):
    """copy src to dst, hashing the bytes copied; returns (sha256, size, mtime, unchanged while copied)"""
    import hashlib
    import os
    st0 = os.stat(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(); n = 0
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        for b in iter(lambda: fi.read(1 << 22), b""):
            h.update(b); fo.write(b); n += len(b)
    st1 = os.stat(src)
    os.chmod(dst, 0o444)
    same = (st0.st_size, st0.st_mtime_ns) == (st1.st_size, st1.st_mtime_ns) and n == st0.st_size
    return h.hexdigest(), n, st0.st_mtime, same


def extra_inputs(rows, kit, repo, v2_freeze, out, captured):
    """(entries, timing_to_be_verified rows, report rows) of the extra inputs"""
    import glob
    import os
    entries, ttbv, report, probs = [], [], [], []
    seen = set()
    for r in rows:
        if r["location"] == "kit":
            base = Path(kit)
            hits = sorted(Path(p) for p in glob.glob(str(base / r["path"])) if Path(p).is_file())
        else:
            base = Path(repo)
            hits = [base / r["path"]] if (base / r["path"]).is_file() else []
        if not hits:
            report.append({**r, "file": r["path"], "status": "missing"})
            if r["required"] == "yes":
                probs.append(f"required extra input {r['path']} not found")
            continue
        for p in hits:
            rel = p.relative_to(base).as_posix()
            epath = rel if r["location"] == "kit" else "_repo/" + rel
            if epath in captured or epath in seen:
                probs.append(f"extra input {epath} is already a manifest entry"); continue
            seen.add(epath)
            mt = os.stat(p).st_mtime
            if r["location"] == "kit" and mt > v2_freeze.timestamp():
                why = f"extra input modified after V2_FREEZE (modification time {C.iso(C.dt.datetime.fromtimestamp(mt, tz=C.ET))})"
                ttbv.append({"path": epath, "reason": why})
                report.append({**r, "file": epath, "status": "flagged: modified after V2_FREEZE"})
                continue
            sha, size, mt, same = _copy_hashed(p, Path(out) / "extra_snapshot" / epath)
            if not same:
                ttbv.append({"path": epath, "reason": "extra input changed while it was copied"})
                report.append({**r, "file": epath, "status": "flagged: changed while copied"})
                os.chmod(Path(out) / "extra_snapshot" / epath, 0o644); (Path(out) / "extra_snapshot" / epath).unlink()
                continue
            if (r["location"] == "repo" or r["expected_sha256"]) and sha != r["expected_sha256"]:
                probs.append(f"{r['location']} input {rel} differs from the SHA-256 given for it"); continue
            e = {"entry_id": VS.entry_id(epath), "path": epath, "kind": r["kind"], "sha256": sha, "size": size,
                 "mtime_at_freeze": mt, "role": None, "writer_sha256": None, "attestation": "none",
                 "score_digest_sha256": None, "submanifest": "main"}
            entries.append(e)
            report.append({**r, "file": epath, "status": "entered", "sha256": sha})
    if probs:
        raise SystemExit("manifest job stops on its extra inputs (nothing else written): " + "; ".join(probs[:5]))
    return entries, ttbv, report


# ------------------------------------------------------------------ main
def build(a):
    t0 = C.now_et()
    snap, cap = Path(a.snapshot), Path(a.capture)
    fr = json.loads(Path(a.freeze_record).read_text(encoding="utf-8"))
    capj = json.loads((cap / "capture.json").read_text(encoding="utf-8"))
    if capj.get("v2_freeze") != fr.get("v2_freeze"):
        raise SystemExit("capture and freeze record name different V2_FREEZE times")
    if C.sha256_file(cap / "capture_record.tsv") != capj["capture_record_sha256"]:
        raise SystemExit("capture_record.tsv differs from the digest in capture.json")
    deployed = C.parse_time(a.attest_deployed) if a.attest_deployed else None
    led = load_ledger(a.ledger)
    roles = load_role_table(a.role_table)
    writers = [(re.compile(r["regex"]), r["script"]) for r in csv.DictReader(open(a.writers, encoding="utf-8"), delimiter="\t")] \
        if a.writers else []
    rows = list(csv.DictReader(open(cap / "capture_record.tsv", encoding="utf-8"), delimiter="\t"))
    retuned = {}
    if any(r["path"] == TUNE_SELECTION and r["status"] == "captured" for r in rows):
        sel_raw = (snap / TUNE_SELECTION).read_bytes()
        retuned = retuned_roles({k: {"tag": v.get("tag")} for k, v in json.loads(sel_raw).items() if isinstance(v, dict)})
    entries, ttbv, unclassified, bad = [], [], [], []
    for r in rows:
        rel = r["path"]
        if r["status"] != "captured":
            if r["status"] == "timing to be verified":
                ttbv.append({"path": rel, "reason": r.get("version_source", "")})
            continue
        k = kind_of(rel)
        if k is None:
            unclassified.append(rel); continue
        p = snap / rel
        if k == "prediction":                              # predictions are small; their bytes also give the score digest
            raw = p.read_bytes(); sha, size = C.sha256_bytes(raw), len(raw)
        else:                                              # split files reach several GB: hash in blocks
            raw = None; sha, size = C.sha256_file(p), p.stat().st_size
        if sha != r["sha256"] or size != int(r["size"]):
            bad.append(rel); continue
        e = {"entry_id": VS.entry_id(rel), "path": rel, "kind": k, "sha256": sha, "size": size,
             "mtime_at_freeze": C.parse_time(r["mtime"]).timestamp(), "role": None, "writer_sha256": None,
             "attestation": "none", "score_digest_sha256": None,
             "submanifest": "p1x" if rel.startswith("ours_results/p1x/") else "main"}
        if k == "prediction":
            role, split, _note = role_from_path(rel, roles, retuned)
            e["role"], e["_split"] = role, split
            e["attestation"], lrec = attestation(rel, sha, r["mtime"], led, deployed)
            e["_writer_name"] = (lrec or {}).get("fit", {}).get("script")
            if not e["_writer_name"]:
                e["_writer_name"] = next((s for rx, s in writers if rx.search(rel)), None)
            e["score_digest_sha256"] = SD.digest_bytes(raw)
        entries.append(e)
        del raw
    if unclassified or bad:
        raise SystemExit(f"manifest job stops: {len(unclassified)} captured files of no known kind, {len(bad)} snapshot "
                         f"files that differ from the capture record (nothing written)")
    extra_report = []
    if a.extra_inputs:
        ex, ex_ttbv, extra_report = extra_inputs(load_extras(a.extra_inputs), a.kit, a.repo, C.parse_time(fr["v2_freeze"]),
                                                 a.out, {e["path"] for e in entries})
        entries += ex; ttbv += ex_ttbv
    scripts = {}
    for e in entries:
        if e["kind"] == "script":
            scripts.setdefault(e["path"].rsplit("/", 1)[-1], []).append(e)
            scripts.setdefault(e["path"], []).append(e)
    unknown_writers = 0
    for e in entries:
        if e["kind"] == "prediction":
            w = e.pop("_writer_name", None)
            cand = scripts.get(w, []) if w else []
            if len(cand) == 1:
                e["writer_sha256"] = cand[0]["sha256"]
            else:
                unknown_writers += 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    awaiting = [e for e in entries if e["kind"] == "prediction" and e["attestation"] != "none" and not e["attestation"].startswith("ledger:")]
    with open(out / "awaiting_validation.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["entry_id", "path", "sha256", "attestation"])
        for e in sorted(awaiting, key=lambda e: e["entry_id"]):
            w.writerow([e["entry_id"], e["path"], e["sha256"], e["attestation"]])
    splits = {e["entry_id"]: e.pop("_split", None) for e in entries}
    man = {"schema": "S8/1", "v2_freeze": fr["v2_freeze"],
           "capture": {"method": "snapshot copy at V2_FREEZE (checks/freeze_time.py capture)",
                       "time": capj.get("capture_start"), "record_sha256": capj["capture_record_sha256"]},
           "entries": sorted(entries, key=lambda e: e["entry_id"]), "timing_to_be_verified": ttbv,
           "awaiting_list_sha256": C.sha256_file(out / "awaiting_validation.tsv"),
           "freeze_record_sha256": C.sha256_file(a.freeze_record),
           "ledger_sha256": C.sha256_file(a.ledger) if a.ledger and Path(a.ledger).exists() else None,
           "score_digest_version": SD.VERSION, "unknown_writers": unknown_writers,
           "extra_inputs": extra_report, "extra_snapshot": "extra_snapshot" if extra_report else None}
    for e in man["entries"]:
        assert set(e) == set(VS.MANIFEST_ENTRY_FIELDS), e
        assert VS.ATTESTATION.match(e["attestation"]), e["attestation"]
    VS.dump_json(man, out / "manifest_v2freeze.json")
    msha = C.sha256_file(out / "manifest_v2freeze.json")
    with open(out / "manifest_v2freeze.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(VS.MANIFEST_ENTRY_FIELDS)
        for e in man["entries"]:
            w.writerow([json.dumps(e[f], sort_keys=True) if f == "role" else ("" if e[f] is None else e[f])
                        for f in VS.MANIFEST_ENTRY_FIELDS])
    with_split = [dict(e, _split=splits[e["entry_id"]]) for e in man["entries"]]
    sup = None
    if getattr(a, "supplement", None):
        sup = [e for m in a.supplement for e in json.loads(Path(m).read_text(encoding="utf-8"))["entries"]]
    binding = make_binding(load_rules(a.rules), with_split, msha, sup)
    VS.dump_json(binding, out / "binding.json")
    p1x = [e for e in man["entries"] if e["submanifest"] == "p1x" and e["kind"] == "prediction"]
    VS.dump_json({"schema": "S8p/1", "manifest_sha256": msha,
                  "attested": [{k: e[k] for k in ("entry_id", "path", "sha256", "attestation")} for e in p1x
                               if e["attestation"].startswith("ledger:")],
                  "awaiting": [{k: e[k] for k in ("entry_id", "path", "sha256", "attestation")} for e in p1x
                               if not e["attestation"].startswith("ledger:")]}, out / "manifest_p1x.json")
    later = list(csv.DictReader(open(cap / "capture_later_versions.tsv", encoding="utf-8"), delimiter="\t")) \
        if (cap / "capture_later_versions.tsv").exists() else []
    VS.dump_json({"schema": "S8q/1", "v2_freeze": fr["v2_freeze"], "manifest_sha256": msha, "later_versions": later,
                  "not_entered": [{"path": r["path"], "status": r["status"]} for r in rows
                                  if r["status"].startswith("not entered")]}, out / "manifest_postfreeze.json")
    t1 = C.now_et()
    job = {"script_sha256": SCRIPT_SHA, "start": C.iso(t0), "end": C.iso(t1), "v2_freeze": fr["v2_freeze"],
           "inputs": {"capture_json_sha256": C.sha256_file(cap / "capture.json"),
                      "rules_sha256": C.sha256_file(a.rules), "role_table_sha256": C.sha256_file(a.role_table) if a.role_table else None,
                      "writers_sha256": C.sha256_file(a.writers) if a.writers else None,
                      "extra_inputs_sha256": C.sha256_file(a.extra_inputs) if a.extra_inputs else None},
           "outputs": {n: C.sha256_file(out / n) for n in ("manifest_v2freeze.json", "manifest_v2freeze.tsv", "binding.json",
                                                            "manifest_p1x.json", "manifest_postfreeze.json",
                                                            "awaiting_validation.tsv")},
           "counts": {"entries": len(entries), "predictions": sum(e["kind"] == "prediction" for e in entries),
                      "attested": sum(e["attestation"].startswith("ledger:") for e in entries),
                      "awaiting_validation": sum(e["attestation"] == "awaiting_validation" for e in entries),
                      "not_verifiable_pre_deployment": sum(e["attestation"] == "not_verifiable_pre_deployment" for e in entries),
                      "no_attestation": sum(e["kind"] == "prediction" and e["attestation"] == "none" for e in entries),
                      "timing_to_be_verified": len(ttbv), "later_versions": len(later), "unknown_writers": unknown_writers,
                      "extra_entered": sum(r["status"] == "entered" for r in extra_report),
                      "extra_flagged": sum(r["status"].startswith("flagged") for r in extra_report),
                      "extra_missing": sum(r["status"] == "missing" for r in extra_report),
                      "binding_missing": {k: len(v["missing"]) for k, v in binding["runs"].items()},
                      "binding_awaiting_supplement": {k: len(v["awaiting_supplement"]) for k, v in binding["runs"].items()
                                                      if v.get("awaiting_supplement")}}}
    VS.dump_json(job, out / "manifest_job.json")
    print(json.dumps(job["counts"], sort_keys=True))
    print(f"manifest SHA-256 {msha}")
    return job


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True); ap.add_argument("--capture", required=True)
    ap.add_argument("--freeze-record", required=True); ap.add_argument("--ledger", default="")
    ap.add_argument("--attest-deployed", default=""); ap.add_argument("--rules", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--writers", default="")
    ap.add_argument("--role-table", default=""); ap.add_argument("--runs", default="")
    ap.add_argument("--extra-inputs", default=""); ap.add_argument("--kit", default=""); ap.add_argument("--repo", default="")
    ap.add_argument("--supplement", action="append", default=[], help="supplement_manifest.json of capture_addendum.py (D-45)")
    build(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
