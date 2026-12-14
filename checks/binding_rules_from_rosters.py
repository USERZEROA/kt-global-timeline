"""Registered binding rules (registration/v24_binding_rules.tsv; interface S8b; decisions D-9 and D-23) written from the
run rosters of packages B and C (registration/v24_run_rosters.tsv: run_id, kind, pattern, required, note). Package D.
Reads only the roster; no manifest, prediction or result file.

Each roster row becomes one selector of make_manifest.py:
  prediction            {"path_glob": pattern}: entries the guard counts (expected_entries). '<kit>/' is dropped,
                        '<f>' (fold) becomes one selector per fold 0-4 when the row is required ('yes'), so that a
                        missing fold is listed as missing, and '[0-4]' otherwise ('if present': the script reads the
                        folds that exist at V2_FREEZE, which are exactly the manifest's).
  test_file, gt_info,   {"kind": "*", "path_glob": pattern, "guard": false}: inputs read without the guard (also
  split_meta            school_map, class_map, selection, register, table); the launcher copies them into the run
                        view with a hash check (view_entries, not counted; a script may also read them through
                        the guard, which checks their hash without counting them).
  registration          'repo:<path>' -> path_glob '_repo/<path>' (the repository tables entered as extra inputs).
  derived               {"kind": "derived", "path_glob": ...}: outputs of earlier registered runs (written after
                        V2_FREEZE, not manifest entries); make_manifest.py keeps them as the run's derived_patterns and
                        the launcher carries the matching upstream outputs, hash-checked, and registers them with the
                        guard (decision D-31).
  '<selected tag>'      (retuned runs) becomes '*' with "require_role": the file must carry the role that the
                        selection gives it in the manifest (decision D-26), so only the selected configuration binds.
  owner_B               no pattern yet: listed as pending in the report and no rule is written.
  shadow_links,         (Addendum v2.3 N9/N10 chains; decision D-44) no rule: the stamped tools hash every file they link
  manifest_files,       or read against manifest_sums.txt (itself a derived input), the shadow-kit run's guard is built
  registration (no      from the kit's shadow_manifest.json, and the manifests come from V24_MANIFEST and
  'repo:' path)         V24_SUPPLEMENT_MANIFESTS; listed in the report as checked by the tools, and written as a rule
                        {"kind": "tool"} that gives the run its (empty) binding entry.
  prediction under      {"kind": "supplement", ...}: files captured after V2_FREEZE in a supplementary capture (the
  SUPPLEMENT_PATHS      section 4.2(b) X1 retry; decision D-45): not manifest entries; make_manifest.py keeps them as the
                        run's supplement_patterns (matched against --supplement manifests when given) and the launcher
                        refuses the run unless an admitted supplement has a matching entry for every required pattern.
'{a,b}' in a pattern is expanded (one row per alternative).
'<q>' in a pattern becomes '[0-9][0-9]'. required 'yes' -> required true; 'if present', 'optional', 'no' -> false.

python -I binding_rules_from_rosters.py --rosters registration/v24_run_rosters.tsv [MORE.tsv ...] --runs registration/v24_runs.tsv
                                        --out registration/v24_binding_rules.tsv --report DIR/binding_rules_report.json
"""
import argparse
import csv
import fnmatch
import json
import sys
from pathlib import Path

ROSTER_COLUMNS = ("run_id", "kind", "pattern", "required", "note")
VIEW_KINDS = ("test_file", "gt_info", "split_meta", "school_map", "class_map", "selection", "register", "table", "raw_meta")
# inputs other than predictions that a script reads through the manifest guard (guard.read_bytes): bound as counted
# entries (decision D-34); every other non-prediction input is a view entry (hash-checked when the view is built, readable
# through the guard without being counted). The repository file h3_register.tsv is checked by paired_v24 against its
# section 8.4 SHA-256 at load, not through the guard.
GUARD_READS = {"analysis/gt_analyze3.py": {"test_file", "gt_info", "split_meta", "school_map", "class_map", "selection"},
               "analysis/paired_v24.py": {"test_file", "split_meta"},
               "analysis/h5_pool.py": {"test_file"}}
POSTFREEZE = ("ours_results/v24/",)        # written by registered runs after V2_FREEZE: derived, whatever the roster kind
SUPPLEMENT_PATHS = ("ours_results/p1x/rs/gt_bestlr/",)   # section 4.2(b) retry outputs: supplementary capture (D-45)
TOOL_KINDS = ("shadow_links", "manifest_files")          # checked by the stamped N9/N10 tools themselves (D-44)


def braces(p):
    """'a{,_x}b' -> ['ab', 'a_xb'] (one level, any number of groups)"""
    import re
    m = re.search(r"\{([^{}]*)\}", p)
    if not m:
        return [p]
    return [y for alt in m.group(1).split(",") for y in braces(p[:m.start()] + alt + p[m.end():])]


def glob_of(pattern):
    p = pattern.strip()
    if p.startswith("<kit>/"):
        p = p[len("<kit>/"):]
    elif p.startswith("repo:"):
        p = "_repo/" + p[len("repo:"):]
    return p.replace("<q>", "[0-9][0-9]")


def rules_from(rows, scripts=None, outputs=None):
    """scripts: run_id -> script path (registration/v24_runs.tsv), for GUARD_READS; outputs: every output pattern of the
    run definitions (registration/v24_runs.tsv), to flag derived rows that no registered run writes"""
    scripts = scripts or {}
    out, report = [], {"pending_owner_B": [], "derived": [], "unknown_kind": [], "checked_by_tool": [], "supplement": [],
                       "derived_not_written_by_a_run": [], "rows": len(rows), "_outputs": outputs}
    for r0 in rows:
        if tuple(r0) != ROSTER_COLUMNS:
            raise SystemExit(f"roster columns must be {ROSTER_COLUMNS}")
        kind, req = r0["kind"], r0["required"].strip() == "yes"
        if kind == "owner_B":
            report["pending_owner_B"].append(r0["run_id"]); continue
        if kind in TOOL_KINDS or (kind == "registration" and not r0["pattern"].strip().startswith(("repo:", "<kit>/"))):
            report["checked_by_tool"].append({"run_id": r0["run_id"], "kind": kind})
            out.append((r0["run_id"], "tool", {"kind": "tool", "checked_by": kind}))     # the run gets a binding entry
            continue
        for pat in braces(r0["pattern"]):
            r = dict(r0, pattern=pat)
            rules_row(r, kind, req, scripts, out, report)
    seen, uniq = set(), []
    for run, stat, sel in out:
        k = (run, stat, json.dumps(sel, sort_keys=True))
        if k not in seen:
            seen.add(k); uniq.append(k)
    report.pop("_outputs", None)
    report["rules"] = len(uniq)
    report["runs_with_rules"] = len({k[0] for k in uniq})
    return uniq, report


def rules_row(r, kind, req, scripts, out, report):
    """the selectors of one roster row (after brace expansion)"""
    g = glob_of(r["pattern"])
    if kind == "prediction" and g.startswith(SUPPLEMENT_PATHS):     # supplementary capture after V2_FREEZE (D-45)
        report["supplement"].append({"run_id": r["run_id"], "pattern": r["pattern"]})
        for f in (range(5) if ("<f>" in g and req) else [None]):
            out.append((r["run_id"], "supplement", {"kind": "supplement", "required": req,
                                                    "path_glob": g.replace("<f>", "[0-4]" if f is None else str(f))}))
        return
    if kind != "prediction" and g.startswith(POSTFREEZE):
        kind = "derived"
    if kind == "derived":                              # outputs of earlier runs, matched by the launcher (D-31)
        report["derived"].append({"run_id": r["run_id"], "pattern": r["pattern"]})
        outs = report.get("_outputs")
        if outs is not None and not any(fnmatch.fnmatchcase(g, o) or fnmatch.fnmatchcase(o, g) for o in outs):
            report["derived_not_written_by_a_run"].append({"run_id": r["run_id"], "pattern": r["pattern"]})   # for the owner
        out.append((r["run_id"], "derived", {"kind": "derived", "path_glob": g.replace("<f>", "[0-4]"), "required": req}))
        return
    if kind == "prediction" and "<selected tag>" in g:  # retuned runs: the file the selection names (role from D-26)
        g = g.replace("<selected tag>", "*")
        if "<f>" in g and req:
            for f in range(5):
                out.append((r["run_id"], "roster", {"path_glob": g.replace("<f>", str(f)), "required": True, "require_role": True}))
        else:
            out.append((r["run_id"], "roster", {"path_glob": g.replace("<f>", "[0-4]"), "required": req, "require_role": True}))
        return
    if kind == "prediction":
        if "<f>" in g and req:
            for f in range(5):
                out.append((r["run_id"], "roster", {"path_glob": g.replace("<f>", str(f)), "required": True}))
        else:
            out.append((r["run_id"], "roster", {"path_glob": g.replace("<f>", "[0-4]"), "required": req}))
    elif kind in VIEW_KINDS or kind == "registration":
        counted = kind in GUARD_READS.get(scripts.get(r["run_id"], ""), ()) and not g.startswith("_repo/")
        out.append((r["run_id"], "inputs", {"kind": "*", "path_glob": g.replace("<f>", "[0-4]"), "guard": counted,
                                            "required": req}))
    else:
        report["unknown_kind"].append({"run_id": r["run_id"], "kind": kind})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rosters", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True); ap.add_argument("--runs", default="")
    a = ap.parse_args(argv)
    rows = []
    for p in a.rosters:
        rows += list(csv.DictReader(open(p, encoding="utf-8", newline=""), delimiter="\t"))
    defs = list(csv.DictReader(open(a.runs, encoding="utf-8"), delimiter="\t")) if a.runs else []
    scripts = {r["run_id"]: r["script"] for r in defs}
    outputs = sorted({o for r in defs for o in json.loads(r["outputs"] or "[]")}) if defs else None
    uniq, rep = rules_from(rows, scripts, outputs)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["run_id", "statistic", "selector"])
        for run, stat, sel in sorted(uniq):
            w.writerow([run, stat, sel])
    rep["pending_owner_B"] = sorted(set(rep["pending_owner_B"]))
    Path(a.report).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()}, sort_keys=True))
    return 0


def fixtures():
    rows = [{"run_id": "R1", "kind": "prediction", "pattern": "<kit>/ours_results/gt/plugin_pred/x_akt_none_test_fold<f>.npy",
             "required": "yes", "note": ""},
            {"run_id": "R1", "kind": "prediction", "pattern": "<kit>/ours_results/gt/plugin_pred/x_gt<q>_akt_none_test_fold<f>.npy",
             "required": "if present", "note": ""},
            {"run_id": "R1", "kind": "test_file", "pattern": "<kit>/ours_data/x/test_sequences_quelevel.csv", "required": "yes", "note": ""},
            {"run_id": "R1", "kind": "registration", "pattern": "repo:registration/table_6_3.tsv", "required": "no", "note": ""},
            {"run_id": "R2", "kind": "owner_B", "pattern": "-", "required": "-", "note": ""},
            {"run_id": "R3", "kind": "derived", "pattern": "<kit>/ours_results/p1n/h5.json", "required": "yes", "note": ""}]
    u, rep = rules_from(rows)
    sels = [json.loads(k[2]) for k in u]
    ok = [len([s for s in sels if "x_akt_none_test_fold" in s.get("path_glob", "") and s.get("required")]) == 5,
          any(s.get("path_glob", "").endswith("x_gt[0-9][0-9]_akt_none_test_fold[0-4].npy") and s["required"] is False for s in sels),
          any(s.get("guard") is False and s["path_glob"] == "ours_data/x/test_sequences_quelevel.csv" for s in sels),
          any(s.get("path_glob") == "_repo/registration/table_6_3.tsv" for s in sels),
          rep["pending_owner_B"] == ["R2"] and len(rep["derived"]) == 1]
    rows2 = [{"run_id": "G", "kind": "test_file", "pattern": "<kit>/ours_data/x/test_sequences_quelevel.csv", "required": "yes", "note": ""},
             {"run_id": "P", "kind": "test_file", "pattern": "<kit>/ours_data/x/test_sequences_quelevel.csv", "required": "yes", "note": ""},
             {"run_id": "G", "kind": "class_map", "pattern": "<kit>/ours_results/v24/class_map_x.csv", "required": "yes", "note": ""}]
    u2, _r2 = rules_from(rows2, {"G": "analysis/gt_analyze3.py", "P": "analysis/p1_rank_horizon.py"})
    s2 = {(k[0], json.loads(k[2]).get("kind"), json.loads(k[2]).get("guard")) for k in u2}
    ok += [("G", "*", True) in s2 and ("P", "*", False) in s2 and ("G", "derived", None) in s2]
    rows3 = [{"run_id": "X", "kind": "prediction", "pattern": "<kit>/ours_results/p1x/rs/gt_bestlr/d{,_pg70u}_question_bestlrplus_test_fold<f>.npy",
              "required": "yes", "note": ""},
             {"run_id": "Y", "kind": "prediction", "pattern": "<kit>/ours_results/gt/plugin_pred/d{,_gt<q>}_akt_none_test_fold<f>.npy",
              "required": "if present", "note": ""},
             {"run_id": "K", "kind": "shadow_links", "pattern": "every link target of <kit>/ours_results/v24/shadow/k.json", "required": "yes", "note": ""},
             {"run_id": "M", "kind": "registration", "pattern": "the manifest of V24_MANIFEST", "required": "yes", "note": ""},
             {"run_id": "N", "kind": "manifest_files", "pattern": "every file named in <kit>/ours_results/v24/p1x/s.json", "required": "yes", "note": ""}]
    rows3 += [{"run_id": "Z", "kind": "derived", "pattern": "<kit>/ours_results/p1x/tuneq/selection.json", "required": "yes", "note": ""},
              {"run_id": "Z", "kind": "derived", "pattern": "<kit>/ours_results/p1n/h5_q70_v24_h5_s0.json", "required": "yes", "note": ""}]
    u3, r3 = rules_from(rows3, {}, ["ours_results/p1n/h5_q70_v24_h5_s0.json", "ours_results/v24/*.json"])
    s3 = [(k[0], k[1], json.loads(k[2])) for k in u3]
    ok += [len([x for x in s3 if x[0] == "X" and x[1] == "supplement" and x[2]["kind"] == "supplement"]) == 10,
           {x[2]["path_glob"] for x in s3 if x[0] == "Y"} == {"ours_results/gt/plugin_pred/d_akt_none_test_fold[0-4].npy",
                                                            "ours_results/gt/plugin_pred/d_gt[0-9][0-9]_akt_none_test_fold[0-4].npy"},
           {x[0] for x in s3 if x[2].get("kind") == "tool"} == {"K", "M", "N"} and len([x for x in s3 if x[0] in "KMN"]) == 3
           and len(r3["checked_by_tool"]) == 3 and not r3["unknown_kind"],
           [x["pattern"] for x in r3["derived_not_written_by_a_run"]] == ["<kit>/ours_results/p1x/tuneq/selection.json"]]
    print(f"{sum(ok)} of {len(ok)} roster fixtures pass")
    return all(ok)


if __name__ == "__main__":
    if sys.argv[1:] == ["fixtures"]:
        sys.exit(0 if fixtures() else 1)
    sys.exit(main())
