"""Launcher of the registered runs (Addendum v2.2, sections 1.6 step 7, 9.1, 9.3, 9.6 and 17). Code of Addendum v2.4b,
item D06. Every registered run of v2 is started through this script; it is the only process that hands real
prediction files to an analysis script.

Order of the steps, each of which stops the run before any statistic if it fails:
 1. Hash gate (section 9.1 step 1). Every code file of the final registered-analysis manifest
    (checks/registered_manifest.py; rows with location 'repo' and a code kind) must exist under the installed root with
    its registered SHA-256. Otherwise the launcher refuses to start (exit 10).
 2. Receipt gate (sections 1.4, 1.6 step 7). The verification record of checks/verify_receipts.py must pass, must have
    been written no later than now, and must name the SHA-256 of the manifest and of the registered-analysis manifest
    in use (exit 5). With --mode synthetic the snapshot must be a synthetic kit instead.
 3. Run definition (interface S9, registration/v24_runs.tsv) and binding (S8b): the entries the run must read.
 4. Key and label check of the real files (section 9.6 item 4): checks/blind_keys.py on every bound prediction entry
    (rows 0, 1 and 3 only), and the finiteness check of section 4.2(d) (checks/finite_check.py) on the bound entries
    without a write-time attestation. A failed file is bound to the original manifest. If the run's on_cell_failure is
    'stop', nothing runs (exit 6); if it is 'drop_dependent', the failed fold files are left out of the run view and
    passed to the guard as dropped (V24_DROPPED): the script sees the cell as missing a fold, so the cell is missing
    under section 4.2(c) and its partial result is reported apart; every other draw is unchanged (r31 stats-PC3).
 5. Run view: the files of the manifest are copied from the snapshot into <work>/view (bound predictions only, minus
    the dropped ones; every non-prediction entry), with the modification time of the manifest (mtime_at_freeze), so
    the scripts' FREEZE_BEFORE guard sees the files as they were at V2_FREEZE. The copy is hashed against the manifest
    by the guard inside the script (analysis/manifest_guard.py).
 6. The script runs as `python -I <installed script> <argv>` with <kit> replaced by the view (and relative kit paths
    in argv and env made absolute in the view, relative repository paths in the installed root; D-35), ASSERT_KEYS=1,
    FREEZE_BEFORE = V2_FREEZE rounded up to the next minute in the local time of the machine (the scripts read it as
    local minutes; on the cluster that is US Eastern; a file complete at V2_FREEZE is older than that minute, and files
    after V2_FREEZE are not in the snapshot), the run's own variables, and V24_MANIFEST, V24_BINDING, V24_RUN_ID, V24_SNAPSHOT, V24_DROPPED,
    V24_GUARD_REPORT. Its standard output and error go to <work>/run.log, which the launcher does not print; it looks
    only for the line 'V24-STOP <CODE>' (exit 7 if found or if the script fails).
 7. Output headers (section 17, decision log item 5): <output>.header.json next to every output of the run: run_id,
    script_sha256, argv, env, FREEZE_BEFORE, manifest_sha256, packages, blas_threads, start, end, host, output_sha256.
 8. Read log (S10): one line for the checks of step 4 and one for the run, with the entry IDs the guard counted.
 Derived inputs (decision D-31): before the script starts, the outputs of the runs in the definition's 'after' column
 are copied into the view from their work folders (<upstream-root>/<run_id>/view), each checked against the SHA-256 in
 that run's run_status.json and header sidecar; a missing, failed or changed upstream output refuses the run (exit 8).
 Every run writes <work>/run_status.json (status, outputs with their SHA-256 and header SHA-256). Output names in the
 run definition may be globs; each matching file gets its header.

python -I run_registered.py --install-root R --ram registered_analysis_manifest.tsv --runs registration/v24_runs.tsv
       --run-id ID --manifest M --binding B --snapshot SNAP --freeze-record F --read-log LOG --work DIR
       [--verify-record VR.json] [--mode registered|synthetic] [--python EXE] [--dry-run]
"""
import argparse
import csv
import datetime as dt
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "checks"))
import blind_keys as BK  # noqa: E402
import finite_check as FC  # noqa: E402
import v24d_common as C  # noqa: E402
import v24_schema as VS  # noqa: E402

SCRIPT_SHA = C.sha256_file(Path(__file__))
CODE_KINDS = ("script", "params", "verdict_generator", "run_definition", "interface", "fixture")
PRED_RX = re.compile(r"_(test_window|test|valid)_fold(\d+)\.npy$")
PROBE = ("ours", "pop_only", "marginal")
STOP_RX = re.compile(r"V24-STOP ([A-Z_]+)")


class Refused(SystemExit):
    pass


# ------------------------------------------------------------------ gates
def hash_gate(install_root, ram_path):
    """(n checked, problems) for the code rows of the registered-analysis manifest"""
    probs, n = [], 0
    for r in csv.DictReader((ln for ln in open(ram_path, encoding="utf-8") if not ln.startswith("#")), delimiter="\t"):
        if r["location"] != "repo" or r["kind"] not in CODE_KINDS or not r["sha256"]:
            continue
        n += 1
        p = Path(install_root) / r["path"]
        if not p.is_file():
            probs.append(f"{r['path']}: missing")
        elif C.sha256_file(p) != r["sha256"]:
            probs.append(f"{r['path']}: SHA-256 differs from the registered one")
    return n, probs


# ------------------------------------------------------------------ plan of the key check
def tag_of(role):
    a, q = role["canonical_arm"], role["q"]
    return {"S": "std", "G": f"gt{q}", "PG": f"pg{q}u", "PG_ROW": f"pg{q}", "P": f"p{q}", "LP": f"lp{q}"}.get(a) \
        if a != "R" else role["R_draw"]


def split_csv(root, role, split, fold):
    """the split file the writer scored (the rule of checks/freeze_time.py split_csv, v2.4a): pyKT's data_config
    dpath for the sequence-model wrappers, ours_data/<dataset> for the probe and Best-LR+"""
    root = Path(root)
    tag = tag_of(role)
    ds = role["benchmark"] + ("" if tag == "std" else "_" + tag)
    d = None
    if role["model_variant"] in PROBE or role["model_variant"] == "bestlrplus":
        d = root / "ours_data" / ds
    else:
        cfg = root / "pykt-toolkit" / "configs" / "data_config.json"
        if cfg.exists():
            dc = json.loads(cfg.read_text(encoding="utf-8")).get(ds)
            if dc:
                p = Path(dc["dpath"])
                d = p if p.is_absolute() else root / "pykt-toolkit" / "examples" / p
        d = d or root / "pykt-toolkit" / "data" / ds
    name = {"test": "test_sequences_quelevel.csv", "test_window": "test_window_sequences_quelevel.csv",
            "valid": "train_valid_sequences_quelevel.csv"}[split]
    return Path(os.path.normpath(d / name))


def plan_for(entries, root):
    plan, unplanned = [], []
    for e in entries:
        m = PRED_RX.search(e["path"])
        if not e.get("role") or not m:
            unplanned.append(e); continue
        r = e["role"]
        split, fold = m.group(1), int(m.group(2))
        plan.append({"file": str(Path(root) / e["path"]), "rel": e["path"], "entry_id": e["entry_id"],
                     "split_csv": str(split_csv(root, r, split, fold)), "kind": split, "fold": fold, "domain": "all",
                     "T": None, "cell": {"model": r["model_variant"], "benchmark": r["benchmark"],
                                          "arm": r["canonical_arm"], "q": r["q"] or "", "seed": r["seed"],
                                          "R": r["R_draw"] or ""}})
    return plan, unplanned


# ------------------------------------------------------------------ view, environment, headers
def build_view(snapshot, view, entries, keep_ids, extra_root=None, view_ids=None):
    """Bound predictions (keep_ids) and, if the binding lists view_entries (view_ids), only those other entries;
    without view_entries every non-prediction entry (earlier bindings). extra_root: the read-only copies of the
    manifest's extra inputs (make_manifest.py --extra-inputs, decision D-20), used for entries not in the snapshot.
    Non-prediction files are not read through the guard, so their copies are hashed here against the manifest
    (decision D-23); predictions are hashed by the guard when the script reads them."""
    if view.exists():
        raise Refused(f"refused: run view {view} exists already")
    for e in entries:
        if e["kind"] == "prediction":
            if e["entry_id"] not in keep_ids:
                continue
        elif view_ids is not None and e["entry_id"] not in view_ids and e["entry_id"] not in keep_ids:
            continue
        src, dst = Path(snapshot) / e["path"], view / e["path"]
        if not src.is_file() and extra_root is not None:
            src = Path(extra_root) / e["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if e["kind"] != "prediction" and C.sha256_file(dst) != e["sha256"]:
            raise Refused(f"refused: view input {e['path']} differs from the manifest (SHA-256)")
        os.utime(dst, (e["mtime_at_freeze"], e["mtime_at_freeze"]))


def freeze_before(v2_freeze_iso):
    """V2_FREEZE as 'YYYY-mm-dd HH:MM' in the local time of this machine, which is how the scripts read FREEZE_BEFORE
    (datetime.strptime(...).timestamp()); rounded up to the next minute"""
    t = C.parse_time(v2_freeze_iso).astimezone()
    up = t.replace(second=0, microsecond=0) + (dt.timedelta(minutes=1) if (t.second or t.microsecond) else dt.timedelta(0))
    if up == t:
        up = t + dt.timedelta(minutes=1)          # a file written in the minute of V2_FREEZE is older than the next minute
    return up.strftime("%Y-%m-%d %H:%M")


def packages(python):
    code = ("import json,importlib\nv={}\nfor m in ('numpy','pandas','scipy','numba'):\n try:\n  v[m]=importlib.import_module(m).__version__\n"
            " except Exception:\n  v[m]=None\nprint(json.dumps(v))")
    try:
        return json.loads(subprocess.run([python, "-I", "-c", code], capture_output=True, text=True, timeout=120).stdout)
    except Exception:
        return {}


def blas_threads(env):
    return {k: env.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
                                    "SLURM_CPUS_PER_TASK")}


# ------------------------------------------------------------------ paths in argv and env (decision D-35)
KIT_PREFIXES = ("ours_results/", "ours_data/", "pykt-toolkit/", "p1n/")
REPO_PREFIXES = ("registration/", "analysis/", "checks/", "paper/", "splits/", "models/")


def resolve_token(x, view, install_root):
    """'<kit>' anywhere in a value becomes the run view; a relative path that starts in the kit (ours_results/,
    ours_data/, pykt-toolkit/, p1n/) becomes that path in the run view, and one that starts in the repository
    (registration/, analysis/, ...) becomes that path in the installed root; anything else is kept. So the scripts
    read and write the view and the installed files whatever their working folder."""
    v = str(Path(view).resolve())
    if "<kit>" in x:
        return x.replace("<kit>", v)
    if x.startswith(KIT_PREFIXES):
        return str(Path(v) / x)
    if x.startswith(REPO_PREFIXES):
        return str(Path(install_root).resolve() / x)
    return x


# ------------------------------------------------------------------ shadow-kit chains and supplements (D-44, D-45)
OVERLAY_SCRIPTS = ("analysis/p1x_shadow_kit.py", "analysis/p1x_newexp.py")
SHADOW_PREFIX = "<kit>/ours_results/v24/shadow/"


def overlay_run(run):
    """runs of the Addendum v2.3 shadow-kit and new-experiment chains: they share one writable overlay of the snapshot
    (every manifest entry a symbolic link to its read-only snapshot copy), because the shadow kits link into the kit"""
    a0 = run["argv"][0] if run["argv"] else ""
    return (run["script"] in OVERLAY_SCRIPTS or (run["script"] == "analysis/secondary_v24.py" and a0 == "manifest_sums")
            or a0.startswith(SHADOW_PREFIX))


def admitted_supplements(table, sdir, run_id):
    """[(supplement_id, manifest path, entries, files root)] registered for this run (registration/v24_supplements.tsv:
    supplement_id, supplement_manifest_sha256, admit_runs = a regular expression the run_id must match in full)"""
    out = []
    if not table or not Path(table).is_file():
        return out
    for r in csv.DictReader((ln for ln in open(table, encoding="utf-8") if not ln.startswith("#")), delimiter="\t"):
        if not re.fullmatch(r["admit_runs"], run_id) or r["supplement_manifest_sha256"].strip() in ("", "pending"):
            continue                                     # pending: not captured yet; the runs that name it refuse (D-45)
        if not sdir:
            raise Refused(f"refused: run {run_id} is registered for supplement {r['supplement_id']}, no --supplement-dir")
        m = Path(sdir) / r["supplement_id"] / "supplement_manifest.json"
        if not m.is_file() or C.sha256_file(m) != r["supplement_manifest_sha256"]:
            raise Refused(f"refused: supplement {r['supplement_id']} is missing or differs from its registered SHA-256")
        sm = json.loads(m.read_text(encoding="utf-8"))
        out.append((r["supplement_id"], m, sm["entries"], m.parent / sm.get("files_root", "files")))
    return out


def build_overlay(root, snapshot, entries, extra_root, sups, msha):
    """the shared overlay: real directories, a symbolic link per manifest entry to its snapshot (or extra-input) copy,
    and a link per admitted supplement entry; built once per (manifest, supplements) and reused"""
    mark = root / ".overlay.json"
    want = {"manifest_sha256": msha, "supplements": sorted(s[0] for s in sups)}
    if mark.is_file():
        if json.loads(mark.read_text(encoding="utf-8")) != want:
            raise Refused(f"refused: overlay {root} was built for another manifest or other supplements")
        return
    lock = root.parent / (root.name + ".lock")
    root.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            lock.mkdir(); break
        except FileExistsError:
            import time
            time.sleep(2)
            if mark.is_file():
                return build_overlay(root, snapshot, entries, extra_root, sups, msha)
    try:
        have = set()
        for e in entries:
            src = Path(snapshot) / e["path"]
            if not src.is_file() and extra_root is not None:
                src = Path(extra_root) / e["path"]
            dst = root / e["path"]; dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_symlink():
                os.symlink(os.path.abspath(src), dst)
            have.add(e["path"])
        for sid, _m, ents, froot in sups:
            for e in ents:
                if e["path"] in have:
                    raise Refused(f"refused: supplement {sid} entry {e['path']} has the path of a manifest entry")
                src = froot / e["path"]
                if C.sha256_file(src) != e["sha256"]:
                    raise Refused(f"refused: supplement {sid} file {e['path']} differs from its supplement manifest")
                dst = root / e["path"]; dst.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(os.path.abspath(src), dst)
        mark.write_text(json.dumps(want, sort_keys=True), encoding="utf-8")
    finally:
        lock.rmdir()


SHADOW_PRED = re.compile(r"^(?P<ds>.+?)(?P<suf>_gt\d\d|_pg\d\du|_pg\d\d|_r\d\d[bc]?|_p\d\d|_lp\d\d|_v\d\df\d)?_"
                         r"(?:question_(?P<tag>s_full|pop_only|marginal|bestlrplus)|(?P<model>[a-z0-9]+)_none(?P<st>_s[12])?)"
                         r"_(?P<split>test|valid|test_window)_fold(?P<f>\d)\.npy$")


def shadow_role(rel):
    """the S8 role of a shadow-kit prediction link, from its registered-layout name (benchmark = the dataset name)"""
    m = SHADOW_PRED.match(rel.rsplit("/", 1)[-1])
    if not m:
        return None
    suf = m.group("suf") or ""
    arm = {"": "S"}.get(suf) or {"_gt": "G", "_pg": "PG", "_r": "R", "_p": "P", "_lp": "LP", "_v": "V"}[re.match(r"_[a-z]+", suf).group(0)]
    if arm == "PG" and not suf.endswith("u"):
        arm = "PG_ROW"
    q = None if arm == "S" else re.search(r"\d\d", suf).group(0)
    model = {"s_full": "ours", "bestlrplus": "bestlrplus", "pop_only": "pop_only", "marginal": "marginal"}.get(m.group("tag")) \
        if m.group("tag") else m.group("model")
    return {"benchmark": m.group("ds"), "model_variant": model, "canonical_arm": arm, "q": q, "fold": int(m.group("f")),
            "seed": int(m.group("st")[2:]) if m.group("st") else 0, "R_draw": suf[1:] if arm == "R" else None}


def shadow_guard(shadow, work, ref, install_root, python, origin=None):
    """(manifest, binding, FREEZE_BEFORE) for a run on a shadow kit: N9's own --verify first (second layer), then an S8
    manifest of the kit's links (path inside the kit, SHA-256 of shadow_manifest.json, role from the link's name, else
    from the entry it points to) whose prediction links are the run's counted entries and whose other links are view
    entries (D-44). origin: {realpath of a snapshot, extra-input or admitted supplement copy: its entry}; a link whose
    target is none of these, or whose SHA-256 differs from that entry, refuses the run; the attestation is the entry's."""
    r = subprocess.run([python, "-I", str(Path(install_root) / "analysis/p1x_shadow_kit.py"), "--verify", str(shadow)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise Refused(f"refused: the shadow kit does not verify (p1x_shadow_kit.py --verify exit {r.returncode})")
    sm = json.loads((Path(shadow) / "shadow_manifest.json").read_text(encoding="utf-8"))
    links = sm.get("files") or []
    ents, exp, view, mt = [], [], [], 0.0
    for L in links:
        rel = L["path"]; eid = "s:" + rel
        is_pred = rel.endswith(".npy")
        o = (origin or {}).get(os.path.realpath(L["target"]))
        if origin is not None and (o is None or o["sha256"] != L["sha256"]):
            raise Refused(f"refused: shadow link {rel} points to a file that is not a manifest or admitted supplement copy "
                          f"with this SHA-256")
        ents.append({"entry_id": eid, "path": rel, "kind": "prediction" if is_pred else "split_meta", "sha256": L["sha256"],
                     "size": L.get("size"), "mtime_at_freeze": L.get("mtime"),
                     "role": (shadow_role(rel) or (o or {}).get("role")) if is_pred else None,
                     "writer_sha256": (o or {}).get("writer_sha256"), "attestation": (o or {}).get("attestation", "none"),
                     "score_digest_sha256": None, "submanifest": "shadow", "target_entry": (o or {}).get("entry_id")})
        (exp if is_pred else view).append(eid)
        mt = max(mt, os.stat(Path(shadow) / rel).st_mtime)
    mp = work / "shadow_s8.json"; mp.write_text(json.dumps({"schema": "S8/1", "entries": ents}, sort_keys=True), encoding="utf-8")
    bp = work / "shadow_binding.json"
    bp.write_text(json.dumps({"schema": "S8b/1", "manifest_sha256": C.sha256_file(mp),
                              "runs": {ref: {"expected_entries": sorted(exp), "view_entries": sorted(view)}}}), encoding="utf-8")
    up = dt.datetime.fromtimestamp(mt).astimezone().replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
    return mp, bp, up.strftime("%Y-%m-%d %H:%M")


# ------------------------------------------------------------------ derived inputs (decision D-31)
def carry_derived(run, upstream_root, view, msha, patterns=None):
    """Outputs of the runs named in the run definition's 'after' column, which this run reads (fitdraws, records, the
    H5 window files): each upstream run must have been completed by this launcher (<upstream_root>/<run_id>/
    run_status.json with status ok and the same manifest), and each of its outputs must still have the SHA-256 written
    in its run status and in its header sidecar; the file and its header are copied into this run's view at the same
    path. patterns: the binding's derived_patterns of the run (from the run rosters): only matching outputs are
    carried, they are registered with the manifest guard (V24_DERIVED) and counted, and a required pattern without a
    match refuses the run; without patterns every upstream output is carried for direct reading (not guarded).
    Returns the list recorded in this run's output headers; raises Refused otherwise (nothing runs)."""
    import fnmatch
    out = []
    for up in run.get("after", []):
        stf = Path(upstream_root) / up / "run_status.json"
        if not stf.is_file():
            raise Refused(f"refused: upstream run {up} has no run status (not run through the launcher)")
        st = json.loads(stf.read_text(encoding="utf-8"))
        if st.get("run_id") != up or st.get("status") != "ok":
            raise Refused(f"refused: upstream run {up} did not complete ({st.get('status')})")
        if st.get("manifest_sha256") != msha:
            raise Refused(f"refused: upstream run {up} ran on another manifest")
        uview = Path(st["view_root"]) if (st.get("overlay") and st.get("view_root")) else Path(upstream_root) / up / "view"
        for o in st.get("outputs", []):
            if patterns and not any(fnmatch.fnmatchcase(o["file"], q["path_glob"]) for q in patterns):
                continue
            if any(d["file"] == o["file"] for d in out):
                if any(d["file"] == o["file"] and d["sha256"] == o["sha256"] for d in out):
                    continue                             # the same file through two earlier runs of the chain
                raise Refused(f"refused: two earlier runs wrote {o['file']} with different bytes")
            src, hsrc = uview / o["file"], Path(str(uview / o["file"]) + ".header.json")
            if not src.is_file() or C.sha256_file(src) != o["sha256"]:
                raise Refused(f"refused: output {o['file']} of {up} differs from its run status (SHA-256)")
            if not hsrc.is_file() or C.sha256_file(hsrc) != o.get("header_sha256") or \
                    json.loads(hsrc.read_text(encoding="utf-8")).get("output_sha256") != o["sha256"]:
                raise Refused(f"refused: header of {o['file']} of {up} differs from its run status")
            dst = view / o["file"]
            if dst.resolve() == src.resolve():
                pass                                     # same overlay: the upstream output is already in place, hashed above
            elif dst.is_file() and C.sha256_file(dst) == o["sha256"] and \
                    (not hsrc.is_file() or Path(str(dst) + ".header.json").is_file()):
                pass                                     # carried already, same bytes (shared overlay, D-44)
            elif dst.exists():
                raise Refused(f"refused: derived input {o['file']} would replace a file of the view")
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst); shutil.copyfile(hsrc, Path(str(dst) + ".header.json"))
            if C.sha256_file(dst) != o["sha256"]:
                raise Refused(f"refused: copy of {o['file']} differs")
            out.append({"run_id": up, "file": o["file"], "sha256": o["sha256"], "header_sha256": o["header_sha256"],
                        "guarded": bool(patterns)})
    for q in (patterns or []):
        if q.get("required", True) and not any(fnmatch.fnmatchcase(d["file"], q["path_glob"]) for d in out):
            raise Refused(f"refused: no upstream output matches the required derived input {q['path_glob']}")
    return out


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("install-root", "ram", "runs", "run-id", "manifest", "binding", "snapshot", "freeze-record", "read-log", "work"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--verify-record", default=""); ap.add_argument("--mode", choices=("registered", "synthetic"),
                                                                     default="registered")
    ap.add_argument("--python", default=sys.executable); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--upstream-root", default="", help="folder holding the work folders of the runs in 'after' "
                                                        "(default: the parent of --work)")
    ap.add_argument("--supplement-dir", default="", help="folder of the supplements (checks/capture_addendum.py outputs)")
    ap.add_argument("--supplements-table", default="", help="default: <install root>/registration/v24_supplements.tsv")
    a = ap.parse_args(argv)
    t0 = C.now_et()
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    n_code, probs = hash_gate(a.install_root, a.ram)
    if probs or n_code == 0:
        print(f"refused: installed files differ from the registered hashes ({len(probs)} problem(s), {n_code} checked); "
              f"section 9.1 step 1")
        return 10
    msha, rsha = C.sha256_file(a.manifest), C.sha256_file(a.ram)
    try:
        if a.mode == "registered":
            C.gate("registered", a.snapshot, (), a.verify_record or None, msha)
            vr = json.loads(Path(a.verify_record).read_text(encoding="utf-8"))
            if vr.get("registered_manifest_sha256") != rsha:
                raise C.GateRefused("refused: the registered-analysis manifest in use is not the one the receipt covers")
        else:
            C.gate("synthetic", a.snapshot)
    except C.GateRefused as e:
        print(str(e))
        return 5
    run = next((r for r in VS.load_runs(a.runs) if r["run_id"] == a.run_id), None)
    if run is None:
        print(f"refused: run {a.run_id} is not in {a.runs}")
        return 5
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    bind = json.loads(Path(a.binding).read_text(encoding="utf-8"))
    if bind.get("manifest_sha256") != msha or run["binding_ref"] not in bind["runs"]:
        print("refused: the binding does not belong to this manifest or has no entry for the run")
        return 5
    ref = run["binding_ref"]
    expected = set(bind["runs"][ref]["expected_entries"])
    by_id = {e["entry_id"]: e for e in man["entries"]}
    preds = [by_id[i] for i in sorted(expected) if by_id[i]["kind"] == "prediction"]
    fr = json.loads(Path(a.freeze_record).read_text(encoding="utf-8"))
    # step 4: key and label check, finiteness check
    # a prediction without a manifest role (the Addendum v2.3 p1x files keep the registered file names) is planned with
    # the role its name gives (D-47); without either it fails as before
    plan, unplanned = plan_for([e if e.get("role") else dict(e, role=shadow_role(e["path"])) for e in preds], a.snapshot)
    rows, _cells = BK.run_plan(plan)
    fin = FC.run(a.snapshot, man, bind, ref)
    failed = {r["entry_id"]: "key or label check" for r in rows if r["result"] == "FAIL"}
    failed.update({e["entry_id"]: "no role: keys cannot be checked" for e in unplanned})
    failed.update({r["entry_id"]: "finiteness check: " + r["reason"] for r in fin if r["result"] == "FAIL"})
    with open(work / "prechecks.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(["entry_id", "stage"])
        for k in sorted(failed):
            w.writerow([k, failed[k]])
    BK.write_tsv(work / "blind_keys_files.tsv", BK.FILE_COLS, rows)
    C.read_log_entry(a.read_log, t0=t0, script="analysis/run_registered.py (checks/blind_keys.py, checks/finite_check.py)",
                     script_sha256=SCRIPT_SHA, run_id=f"{a.run_id}:prechecks",
                     files=[{"file": e["path"], "sha256": e["sha256"]} for e in preds], status="ok",
                     shown=f"PASS/FAIL counts: {len(rows) - sum(r['result'] == 'FAIL' for r in rows)}/{len(rows)} files pass "
                           f"the key check; {len(fin) - sum(r['result'] == 'FAIL' for r in fin)}/{len(fin)} pass the "
                           f"finiteness check; {len(unplanned)} without a role",
                     purpose="section 9.6 item 4 and section 4.2(d), before the first statistic",
                     entry_ids=[e["entry_id"] for e in preds])
    print(f"prechecks: {len(preds)} bound prediction files, {len(failed)} failed")
    if failed and run["on_cell_failure"] == "stop":
        print("stopped: a bound file failed the checks and the run definition says stop (section 9.6 item 5)")
        return 6
    keep = expected - set(failed)
    (work / "dropped.json").write_text(json.dumps(sorted(failed)) + "\n", encoding="utf-8")
    if a.dry_run:
        print("dry run: no view built, nothing run")
        return 0
    extra_root = Path(a.manifest).resolve().parent / man["extra_snapshot"] if man.get("extra_snapshot") else None
    try:
        sups = admitted_supplements(a.supplements_table or Path(a.install_root) / "registration/v24_supplements.tsv",
                                    a.supplement_dir, a.run_id)
    except Refused as e:
        print(str(e))
        return 8
    for q in bind["runs"][ref].get("supplement_patterns", []):       # (D-45) the retry outputs this run names
        import fnmatch
        if q.get("required", True) and not any(fnmatch.fnmatchcase(e["path"], q["path_glob"]) for s_ in sups for e in s_[2]):
            print(f"refused: no admitted supplement has an entry for {q['path_glob']}")
            return 8
    up_root = Path(a.upstream_root) if a.upstream_root else work.parent
    if overlay_run(run):                            # (D-44) shared overlay of the snapshot for the shadow-kit chains
        view = up_root / ("_overlay" + "".join("_" + s_[0] for s_ in sorted(sups)))
        try:
            build_overlay(view, a.snapshot, man["entries"], extra_root, sups, msha)
        except Refused as e:
            print(str(e))
            return 8
    else:
        if sups:
            print(f"refused: supplements are admitted only in the shadow-kit chains (run {a.run_id})")
            return 8
        view = work / "view"
        vids = bind["runs"][ref].get("view_entries")
        if vids is not None:                             # counted non-prediction entries (D-34) also go into the view
            vids = list(vids)
        build_view(a.snapshot, view, man["entries"], keep, extra_root, set(vids) if vids is not None else None)
    try:
        pats = bind["runs"][ref].get("derived_patterns")
        if pats:                                         # guarded derived inputs may come from any earlier run of the chain
            defs_ = {r_["run_id"]: r_ for r_ in VS.load_runs(a.runs)}
            order, todo = [], list(run.get("after", []))
            while todo:
                u = todo.pop(0)
                if u not in order:
                    order.append(u); todo += list(defs_.get(u, {}).get("after", []))
            run_c = dict(run, after=order)
        else:
            run_c = run
        derived = carry_derived(run_c, up_root, view, msha, pats)
    except Refused as e:
        print(str(e))
        return 8
    (work / "derived.json").write_text(json.dumps([{"entry_id": f"d:{d['run_id']}:{d['file']}", "path": d["file"],
                                                    "sha256": d["sha256"]} for d in derived if d["guarded"]]) + "\n",
                                       encoding="utf-8")
    fb = freeze_before(fr["v2_freeze"])
    env = dict(os.environ)
    env.update({k: resolve_token(str(v), view, a.install_root) for k, v in run["env"].items()})
    env.update({"ASSERT_KEYS": "1", "FREEZE_BEFORE": fb,
                "V24_MANIFEST": str(Path(a.manifest).resolve()), "V24_BINDING": str(Path(a.binding).resolve()),
                "V24_RUN_ID": ref, "V24_SNAPSHOT": str(view.resolve()), "V24_DROPPED": str((work / "dropped.json").resolve()),
                "V24_GUARD_REPORT": str((work / "guard_report.json").resolve()),
                "V24_DERIVED": str((work / "derived.json").resolve())})
    if sups:
        env["V24_SUPPLEMENT_MANIFESTS"] = ",".join(str(s_[1].resolve()) for s_ in sups)
    shadow_note = None
    if run["argv"] and run["argv"][0].startswith(SHADOW_PREFIX) and run["script"] not in OVERLAY_SCRIPTS:   # (D-44) the
        # shadow kit is this run's snapshot (the N9 runs themselves take a spec or build the kit)
        shadow = Path(resolve_token(run["argv"][0], view, a.install_root))
        origin = {}
        for e in man["entries"]:
            for base in ([Path(a.snapshot)] + ([extra_root] if extra_root is not None else [])):
                if (base / e["path"]).is_file():
                    origin[os.path.realpath(base / e["path"])] = e; break
        for _sid, _m, ents_, froot in sups:
            for e in ents_:
                origin[os.path.realpath(froot / e["path"])] = e
        try:
            smp, sbp, sfb = shadow_guard(shadow, work, ref, a.install_root, a.python, origin)
        except Refused as e:
            print(str(e))
            return 8
        # section 9.6 item 4 on the kit's predictions: key and label check (split files from the overlay), finiteness
        sman = json.loads(smp.read_text(encoding="utf-8")); sbind = json.loads(sbp.read_text(encoding="utf-8"))
        spreds = [e for e in sman["entries"] if e["kind"] == "prediction"]
        by_id.update({e["entry_id"]: e for e in sman["entries"]})      # the read log names the kit's entries
        splan, sun = plan_for(spreds, view)
        for x in splan:
            x["file"] = str(shadow / x["rel"])
        srows, _c = BK.run_plan(splan)
        sfin = FC.run(shadow, sman, sbind, ref)
        sfail = {r_["entry_id"]: "key or label check" for r_ in srows if r_["result"] == "FAIL"}
        sfail.update({e["entry_id"]: "no role: keys cannot be checked" for e in sun})
        sfail.update({r_["entry_id"]: "finiteness check: " + r_["reason"] for r_ in sfin if r_["result"] == "FAIL"})
        with open(work / "prechecks_shadow.tsv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(["entry_id", "stage"])
            for k in sorted(sfail):
                w.writerow([k, sfail[k]])
        BK.write_tsv(work / "blind_keys_shadow.tsv", BK.FILE_COLS, srows)
        print(f"prechecks (shadow kit): {len(spreds)} linked prediction files, {len(sfail)} failed")
        if sfail:
            print("stopped: a prediction file of the shadow kit failed the checks (section 9.6 item 5; the kit has no "
                  "per-cell drop)")
            return 6
        env.update({"V24_MANIFEST": str(smp.resolve()), "V24_BINDING": str(sbp.resolve()), "V24_SNAPSHOT": str(shadow),
                    "V24_DERIVED": "", "FREEZE_BEFORE": sfb})
        (work / "dropped.json").write_text("[]\n", encoding="utf-8")
        fb = sfb
        shadow_note = (f"run on the shadow kit {run['argv'][0]}: guard manifest from its shadow_manifest.json; FREEZE_BEFORE "
                       f"after the latest link target (the snapshot copies carry the capture time{', and the admitted supplements' if sups else ''})")
    script = Path(a.install_root) / run["script"]
    for o in run["outputs"]:                     # the folders of the registered outputs exist (N9 --make_spec does not create
        fixed = re.split(r"[*?\[]", o, 1)[0]     # them); an output folder that would be created empty stays empty (N9 build)
        (view / fixed).parent.mkdir(parents=True, exist_ok=True)
    argv_run = [resolve_token(x, view, a.install_root) for x in run["argv"]]
    t1 = C.now_et()
    with open(work / "run.log", "wb") as log:
        rc = subprocess.call([a.python, "-I", str(script)] + argv_run, cwd=str(work), env=env, stdout=log, stderr=log)
    t2 = C.now_et()
    stop = None
    for line in open(work / "run.log", encoding="utf-8", errors="replace"):
        m = STOP_RX.search(line)
        if m:
            stop = m.group(1)
    gr = json.loads((work / "guard_report.json").read_text(encoding="utf-8")) if (work / "guard_report.json").exists() else {}
    outs, status = [], "ok"
    if rc != 0 or stop:
        status = f"stopped ({'V24-STOP ' + stop if stop else 'exit ' + str(rc)}); no output is used (section 9.1 step 4)"
    else:
        pk = packages(a.python)
        for o in run["outputs"]:
            hits = sorted(q for q in view.glob(o) if q.is_file() and not q.name.endswith(".header.json")) \
                if any(ch in o for ch in "*?[") else ([view / o] if (view / o).is_file() else [])
            if not hits:
                status = f"output missing: {o}"; continue
            for p in hits:
                hdr = {"run_id": a.run_id, "script_sha256": C.sha256_file(script), "argv": run["argv"], "env": run["env"],
                       "FREEZE_BEFORE": fb, "manifest_sha256": msha, "packages": pk, "blas_threads": blas_threads(env),
                       "start": C.iso(t1), "end": C.iso(t2), "host": socket.gethostname(), "output_sha256": C.sha256_file(p),
                       "binding_ref": ref, "dropped_entries": sorted(failed), "launcher_sha256": SCRIPT_SHA,
                       "derived_inputs": derived, "supplements": [s_[0] for s_ in sups], "shadow": shadow_note}
                hp = Path(str(p) + ".header.json")
                hp.write_text(json.dumps(hdr, indent=1, sort_keys=True) + "\n", encoding="utf-8")
                outs.append({"file": p.relative_to(view).as_posix(), "sha256": hdr["output_sha256"],
                             "header_sha256": C.sha256_file(hp)})
    (work / "run_status.json").write_text(json.dumps({"schema": "RS/1", "run_id": a.run_id, "status": status,
                                                      "manifest_sha256": msha, "launcher_sha256": SCRIPT_SHA,
                                                      "view_root": str(view.resolve()), "overlay": overlay_run(run),
                                                      "supplements": [s_[0] for s_ in sups],
                                                      "outputs": outs}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    C.read_log_entry(a.read_log, t0=t1, script=run["script"], script_sha256=C.sha256_file(script), run_id=a.run_id,
                     files=[{"file": by_id[i]["path"], "sha256": by_id[i]["sha256"]} if i in by_id else
                            {"file": i.split(":", 2)[2], "sha256": next((d["sha256"] for d in derived if f"d:{d['run_id']}:{d['file']}" == i), None),
                             "derived_from": i.split(":", 2)[1]} for i in gr.get("entry_ids", [])],
                     status=status, shown="outputs: " + ", ".join(o["file"] for o in outs) if outs else "nothing",
                     purpose=f"registered run {a.run_id} (section 9.4/9.5)", entry_ids=gr.get("entry_ids", []))
    print(f"run {a.run_id}: {status}; guard read {gr.get('n_read')} of {gr.get('n_expected')} entries; outputs {len(outs)}")
    return 0 if status == "ok" else 7


if __name__ == "__main__":
    sys.exit(main())
