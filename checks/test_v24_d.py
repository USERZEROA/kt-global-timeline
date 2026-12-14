"""Synthetic fixtures of package D of Addendum v2.4b (blinding, provenance, manifest, receipts): blind_keys.py,
finite_check.py, score_digest.py, make_manifest.py, analysis/manifest_guard.py, analysis/run_registered.py,
registered_manifest.py, verify_receipts.py, audit_reads.py, c12_collect.py, ledger_v24.py. Every file is synthetic and
lives in a temporary folder that is removed at the end; no real prediction, log or result file is read. Timestamps
come from a throw-away local TSA built with openssl; nothing is sent to any service.

python -I test_v24_d.py        (prints one line per check and a summary; exit 0 if all pass)
"""
import csv
import datetime as dt
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "analysis"))
import audit_reads as AR  # noqa: E402
import blind_keys as BK  # noqa: E402
import c12_collect as CC  # noqa: E402
import content_digest as CD  # noqa: E402
import ednet_threads as ETH  # noqa: E402
import failed_entries as FE  # noqa: E402
import finite_check as FC  # noqa: E402
import fixtures_v24 as FX  # noqa: E402
import ledger_v24 as LG  # noqa: E402
import make_manifest as MM  # noqa: E402
import manifest_guard as MG  # noqa: E402
import registered_manifest as RM  # noqa: E402
import score_digest as SD  # noqa: E402
import v24d_common as C  # noqa: E402
import v24_schema as VS  # noqa: E402
import verify_receipts as VR  # noqa: E402
import write_attest as WA  # noqa: E402

RES = []


def check(name, cond):
    RES.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def quiet(f, *a, **k):
    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            r = f(*a, **k)
        except SystemExit as e:
            r = e
    return r, buf.getvalue()


def stop_code(e):
    return str(e).split(":")[0] if isinstance(e, SystemExit) else None


ET = C.ET
TMP = Path(tempfile.mkdtemp(prefix="v24d_"))
try:
    # ================================================================ kit
    kit = TMP / "kit"
    info = FX.make_kit(kit, models=("akt", "qdkt"), arms=("S", "G", "PG"), cutoffs=("70",), n_learners=24, n_dev_learners=30)
    C.mark_synthetic(kit)
    dc = {}
    for tag in ("", "_gt70", "_pg70u"):
        dc["fx" + tag] = {"dpath": "../../ours_data/fx", "test_file_quelevel": "test_sequences_quelevel.csv",
                          "train_valid_file_quelevel": "train_valid_sequences_quelevel.csv"}
    (kit / "pykt-toolkit" / "configs").mkdir(parents=True)
    (kit / "pykt-toolkit" / "configs" / "data_config.json").write_text(json.dumps(dc))
    pp = lambda m, arm, f: kit / "ours_results/gt/plugin_pred" / f"fx{arm}_{m}_none_test_fold{f}.npy"   # noqa: E731
    test_csv = kit / "ours_data/fx/test_sequences_quelevel.csv"

    def plan(models=("akt", "qdkt"), arms=(("", "S", ""), ("_gt70", "G", "70"))):
        return [{"file": str(pp(m, suf, f)), "split_csv": str(test_csv), "kind": "test", "fold": f, "domain": "all",
                 "T": None, "cell": {"model": m, "benchmark": "fx", "arm": arm, "q": q, "seed": 0, "R": ""}}
                for m in models for suf, arm, q in arms for f in range(5)]

    # ================================================================ blind_keys
    rows, cells = BK.run_plan(plan())
    check("blind_keys: clean synthetic kit passes every file and cell", all(r["result"] == "PASS" for r in rows) and
          all(c["result"] == "PASS" for c in cells) and len(rows) == 20)
    bk_dir = TMP / "bk"; shutil.copytree(kit, bk_dir)
    pb = lambda m, f: bk_dir / "ours_results/gt/plugin_pred" / f"fx_{m}_none_test_fold{f}.npy"   # noqa: E731
    for m in ("akt", "qdkt"):           # every model misses the same key and duplicates another key with the same label
        A = np.load(pb(m, 0)); y = A[3]
        i = int(np.flatnonzero(y == y[0])[1]); A[:, i] = A[:, 0]
        np.save(pb(m, 0), A)
    pl = [dict(it, file=it["file"].replace(str(kit), str(bk_dir)), split_csv=str(bk_dir / "ours_data/fx/test_sequences_quelevel.csv"))
          for it in plan(arms=(("", "S", ""),))]
    rows, cells = BK.run_plan(pl)
    r0 = [r for r in rows if r["fold"] == 0]
    check("blind_keys: same missing key and same duplicated key in every model -> FAIL although the models agree",
          all(r["result"] == "FAIL" and r["agrees_with_cell"] == "yes" and r["missing"] == 1 and r["duplicated_keys"] == 1
              for r in r0) and all(c["result"] == "FAIL" for c in cells))
    A = np.load(pb("akt", 1)); A[3, 5] = 1 - A[3, 5]; np.save(pb("akt", 1), A)
    rows, _ = BK.run_plan(pl)
    r1 = {r["model"]: r for r in rows if r["fold"] == 1}
    check("blind_keys: one flipped label -> FAIL for that file only (label mismatch 1)",
          r1["akt"]["result"] == "FAIL" and r1["akt"]["label_mismatch"] == 1 and r1["qdkt"]["result"] == "PASS")
    A = np.load(pb("qdkt", 2)); np.save(pb("qdkt", 2), np.asfortranarray(A))
    rows, _ = BK.run_plan(pl)
    check("blind_keys: Fortran-order file -> FAIL 'layout' without reading row 2",
          any(r["fold"] == 2 and r["model"] == "qdkt" and r["result"] == "FAIL" and r["layout"].startswith("layout") for r in rows))
    A = np.load(pp("akt", "", 3)); A[2, :] = np.nan
    np.save(bk_dir / "nan_scores.npy", A)
    lay, _r, _p, _y = BK.read_rows_013(bk_dir / "nan_scores.npy")
    one = BK.check_file(bk_dir / "nan_scores.npy", __import__("expected_keys").expected_keys(str(test_csv)))
    check("blind_keys: a file whose scores are all NaN passes the key check (row 2 is not part of it)", one["pass"])
    (TMP / "plan.json").write_text(json.dumps(plan()))
    out_txt = quiet(BK.main, ["--mode", "synthetic", "--kit", str(kit), "--plan", str(TMP / "plan.json"), "--read-log",
                              str(TMP / "rl.jsonl"), "--out", str(TMP / "bk_out")])
    txt = (TMP / "bk_out/blind_keys_files.tsv").read_text()
    check("blind_keys: CLI synthetic run writes counts only and one read-log line",
          out_txt[0] == 0 and "PASS" in out_txt[1] and "0.5" not in txt and
          len((TMP / "rl.jsonl").read_text().splitlines()) == 1)
    nomark = TMP / "nomark"; shutil.copytree(kit, nomark); (nomark / C.SYNTH_MARKER).unlink()
    r, _ = quiet(BK.main, ["--mode", "synthetic", "--kit", str(nomark), "--plan", str(TMP / "plan.json"), "--read-log",
                           str(TMP / "rl.jsonl"), "--out", str(TMP / "bk_out2")])
    check("blind_keys: synthetic mode on a kit without the marker is refused", r == 5)
    r, _ = quiet(BK.main, ["--mode", "registered", "--kit", str(kit), "--plan", str(TMP / "plan.json"), "--read-log",
                           str(TMP / "rl.jsonl"), "--out", str(TMP / "bk_out3")])
    last = json.loads((TMP / "rl.jsonl").read_text().splitlines()[-1])
    check("blind_keys: registered mode without a verified second receipt is refused and logged", r == 5 and
          last["status"].startswith("refused"))
    try:
        C.gate("synthetic", "/usr/xtmp/hy263/kt_duke")
        ok = False
    except C.GateRefused:
        ok = True
    check("gate: the real kit path is never a synthetic kit", ok)

    # ================================================================ score digest
    A = np.load(pp("akt", "", 0))
    d0 = SD.digest_array(A)
    perm = np.random.default_rng(1).permutation(A.shape[1])
    B = A.copy(); B[3] = 1 - B[3]
    i_max = int(np.argmax(A[2])); Cc = A.copy(); Cc[2, i_max] = A[2, i_max] + 1e-9     # same ranks
    check("score digest: column order and labels do not change it; the label-free (3, n) release gives the same digest",
          SD.digest_array(A[:, perm]) == d0 and SD.digest_array(B) == d0 and SD.digest_array(A[:3]) == d0)
    check("score digest: one probability changed with every rank kept -> different digest", SD.digest_array(Cc) != d0)

    # ================================================================ capture, manifest, binding
    push = C.PUSH_V22; deployed = push + dt.timedelta(minutes=30)
    old = dt.datetime(2026, 12, 12, 10, 0, tzinfo=ET).timestamp()
    for p in (kit / "ours_results").rglob("*.npy"):
        os.utime(p, (old, old))
    nan_file = pp("qdkt", "_gt70", 4)
    A = np.load(nan_file); A[2, 3] = np.inf; np.save(nan_file, A); os.utime(nan_file, (old, old))   # awaiting; fails later
    pre_dep = pp("qdkt", "_gt70", 3); t_pd = (push + dt.timedelta(minutes=20)).timestamp(); os.utime(pre_dep, (t_pd, t_pd))
    ledger = kit / "p1n" / "blind_ledger.jsonl"
    att = pp("akt", "", 1)
    os.utime(att, None)
    quiet(WA.attest_file, kit, ledger, att, test_csv, "test", None, {"script": "kt17_plugin.py", "model": "akt"})
    unatt = pp("qdkt", "", 1); os.utime(unatt, None)                     # written after the deployment, no attestation
    sc = kit / "pykt-toolkit/examples/kt17_plugin.py"; sc.parent.mkdir(parents=True, exist_ok=True)
    sc.write_text("# synthetic writer\n"); os.utime(sc, (old, old))
    inputs = ["ours_data/fx/test_sequences_quelevel.csv", "ours_data/fx/train_valid_sequences_quelevel.csv",
              "pykt-toolkit/data/fx_gt70/gt_info.json", "pykt-toolkit/data/fx_gt70/train_valid_sequences_quelevel.csv",
              "pykt-toolkit/configs/data_config.json", "school_map.csv", "p1n/blind_ledger.jsonl",
              "pykt-toolkit/examples/kt17_plugin.py"]
    (TMP / "inputs.txt").write_text("\n".join(inputs) + "\n")
    v2f = C.now_et() + dt.timedelta(minutes=5)
    fr = TMP / "V2_FREEZE.json"; fr.write_text(json.dumps({"v2_freeze": C.iso(v2f)}))
    snap, cap = TMP / "snap", TMP / "cap"
    r = subprocess.run([sys.executable, "-I", str(HERE / "freeze_time.py"), "capture", "--kit", str(kit), "--freeze-record",
                        str(fr), "--snapshot", str(snap), "--inputs", str(TMP / "inputs.txt"), "--out", str(cap)],
                       capture_output=True, text=True)
    check("capture (freeze_time.py, v2.4a) of the synthetic kit succeeds", r.returncode == 0 and (cap / "capture.json").exists())
    for dp, dn, fns in os.walk(snap):                                        # make the read-only snapshot writable for fixtures
        os.chmod(dp, 0o755)
        for fn in fns:
            os.chmod(Path(dp, fn), 0o644)
    C.mark_synthetic(snap)
    sel = lambda **k: json.dumps(dict({"benchmark": ["fx"], "model_variant": ["akt", "qdkt"], "seed": [0]}, **k))   # noqa: E731
    rules = TMP / "rules.tsv"
    with open(rules, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(["run_id", "statistic", "selector"])
        w.writerow(["RUN1", "s_g", sel(canonical_arm=["S", "G"], q=[None, "70"])])
        w.writerow(["RUN1", "shared_s", sel(canonical_arm=["S"], q=[None])])
        w.writerow(["RUN1", "test", json.dumps({"kind": "test_file", "path_glob": "ours_data/fx/*"})])
        w.writerow(["RUN1", "split", json.dumps({"kind": "split_meta", "path_glob": "ours_data/fx/*"})])
        w.writerow(["RUN2", "seed1", sel(canonical_arm=["S"], q=[None], seed=[1])])
    man_dir = TMP / "man"
    r, out = quiet(MM.main, ["--snapshot", str(snap), "--capture", str(cap), "--freeze-record", str(fr), "--ledger",
                             str(snap / "p1n/blind_ledger.jsonl"), "--attest-deployed", C.iso(deployed), "--rules", str(rules),
                             "--out", str(man_dir)])
    man = json.loads((man_dir / "manifest_v2freeze.json").read_text())
    ent = {e["path"]: e for e in man["entries"]}
    rel = lambda p: Path(p).relative_to(kit).as_posix()   # noqa: E731
    check("manifest: every captured file is an entry with the S8 fields", r == 0 and all(set(e) == set(VS.MANIFEST_ENTRY_FIELDS)
                                                                                         for e in man["entries"]))
    check("manifest: attestations (ledger / awaiting / pre-deployment / none) follow section 4.2(d) and the decisions",
          ent[rel(att)]["attestation"].startswith("ledger:") and ent[rel(pre_dep)]["attestation"] == "not_verifiable_pre_deployment"
          and ent[rel(unatt)]["attestation"] == "none" and ent[rel(pp("akt", "_gt70", 0))]["attestation"] == "awaiting_validation")
    check("manifest: roles parsed from names (S has no cut-off, G q=70, fold, seed)",
          ent[rel(pp("akt", "_gt70", 2))]["role"] == {"benchmark": "fx", "model_variant": "akt", "canonical_arm": "G", "q": "70",
                                                     "fold": 2, "seed": 0, "R_draw": None}
          and ent[rel(pp("qdkt", "", 0))]["role"]["canonical_arm"] == "S" and ent[rel(pp("qdkt", "", 0))]["role"]["q"] is None)
    check("manifest: score digests equal the digest of the captured bytes; writer from the ledger",
          ent[rel(pp("akt", "", 3))]["score_digest_sha256"] == SD.digest_file(snap / rel(pp("akt", "", 3)))
          and ent[rel(att)]["writer_sha256"] == C.sha256_file(sc))
    bind = json.loads((man_dir / "binding.json").read_text())
    msha = C.sha256_file(man_dir / "manifest_v2freeze.json")
    r1 = bind["runs"]["RUN1"]
    check("binding: run RUN1 expects 20 predictions + the test files; the S files are shared by two statistics",
          bind["manifest_sha256"] == msha and len([i for i in r1["expected_entries"] if i.endswith(".npy")]) == 20
          and set(r1["statistics"]["shared_s"]) <= set(r1["statistics"]["s_g"]) and not r1["missing"])
    check("binding: required fold fits that are absent are listed as missing (seed 1: 10 folds)",
          len(bind["runs"]["RUN2"]["missing"]) == 10 and not bind["runs"]["RUN2"]["expected_entries"])
    awj = json.loads((man_dir / "manifest_job.json").read_text())
    check("manifest job: records times, output hashes and counts", awj["counts"]["predictions"] == 30 and
          awj["outputs"]["manifest_v2freeze.json"] == msha)
    # snapshot byte changed after capture -> the manifest job stops
    bad_snap = TMP / "snap_bad"; shutil.copytree(snap, bad_snap)
    A = np.load(bad_snap / rel(pp("akt", "", 4))); A[2, 0] += 0.01; np.save(bad_snap / rel(pp("akt", "", 4)), A)
    r, out = quiet(MM.main, ["--snapshot", str(bad_snap), "--capture", str(cap), "--freeze-record", str(fr), "--rules",
                             str(rules), "--out", str(TMP / "man_bad")])
    check("manifest: a snapshot file that differs from the capture record stops the job, nothing written",
          isinstance(r, SystemExit) and not (TMP / "man_bad" / "manifest_v2freeze.json").exists())

    # ================================================================ finite check
    frows = FC.run(snap, man, bind, "RUN1")
    st = {x["path"]: x for x in frows}
    check("finite check: awaiting files pass, the one with inf fails at this stage, attested files are not re-read",
          st[rel(nan_file)]["result"] == "FAIL" and st[rel(nan_file)]["reason"] == "non-finite value"
          and st[rel(pp("akt", "_gt70", 0))]["result"] == "PASS" and rel(att) not in st)
    check("finite check: an entry without attestation after the deployment is 'not complete under 5.3'",
          st[rel(unatt)]["result"] == "FAIL" and "5.3" in st[rel(unatt)]["reason"])
    r, _ = quiet(FC.main, ["--mode", "registered", "--snapshot", str(snap), "--manifest", str(man_dir / "manifest_v2freeze.json"),
                           "--read-log", str(TMP / "rl.jsonl"), "--out", str(TMP / "fc")])
    check("finite check: registered mode without a verification record is refused", r == 5)

    # ================================================================ manifest guard
    mp, bp = man_dir / "manifest_v2freeze.json", man_dir / "binding.json"
    role = lambda m, arm, q, f: {"benchmark": "fx", "model_variant": m, "canonical_arm": arm, "q": q, "fold": f, "seed": 0, "R_draw": None}  # noqa: E731
    view = TMP / "gview"; shutil.copytree(snap, view)

    def read_all(g, root, skip=(), s_twice=False):
        for m in ("akt", "qdkt"):
            for suf, arm, q in (("", "S", None), ("_gt70", "G", "70")):
                for f in range(5):
                    p = Path(str(pp(m, suf, f)).replace(str(kit), str(root)))
                    if (m, arm, f) in skip:
                        continue
                    g.check(p, role(m, arm, q, f))
                    if s_twice and arm == "S":
                        g.check(p, role(m, arm, q, f))
        g.check(root / "ours_data/fx/test_sequences_quelevel.csv", None)
        g.check(root / "ours_data/fx/train_valid_sequences_quelevel.csv", None)
    g = MG.ManifestGuard(mp, bp, "RUN1", view)
    _r, _ = quiet(read_all, g, view, s_twice=True)
    res, _ = quiet(g.finish)
    check("guard: reading every bound entry (S files twice, as shared across windows) passes", isinstance(res, dict) and res["n_read"] == 22)
    g = MG.ManifestGuard(mp, bp, "RUN1", view)
    e, _ = quiet(read_all, g, view, skip={("akt", "G", 4)}); e, _ = quiet(g.finish)
    check("guard: one bound entry not read -> V24-STOP COUNT", stop_code(e) == "V24-STOP COUNT")
    sw = TMP / "gview_swap"; shutil.copytree(snap, sw)
    s0, g0 = sw / rel(pp("akt", "", 0)), sw / rel(pp("akt", "_gt70", 0))
    b1, b2 = s0.read_bytes(), g0.read_bytes(); s0.write_bytes(b2); g0.write_bytes(b1)
    g = MG.ManifestGuard(mp, bp, "RUN1", sw); e, _ = quiet(g.check, s0, role("akt", "S", None, 0))
    check("guard: S and G files swapped (keys, labels and individual hashes intact) -> V24-STOP HASH", stop_code(e) == "V24-STOP HASH")
    g = MG.ManifestGuard(mp, bp, "RUN1", view); e, _ = quiet(g.check, view / rel(pp("akt", "", 0)), role("akt", "PG", "70", 0))
    check("guard: an S file read under the PG role -> V24-STOP BINDING", stop_code(e) == "V24-STOP BINDING")
    cp = TMP / "gview_copy"; shutil.copytree(snap, cp)
    shutil.copyfile(cp / rel(pp("akt", "", 0)), cp / rel(pp("akt", "", 1)))
    g = MG.ManifestGuard(mp, bp, "RUN1", cp); e, _ = quiet(g.check, cp / rel(pp("akt", "", 1)), role("akt", "S", None, 1))
    check("guard: one fold replaced by a copy of another -> V24-STOP HASH", stop_code(e) == "V24-STOP HASH")
    g = MG.ManifestGuard(mp, bp, "RUN1", view); e, _ = quiet(g.check, view / "pykt-toolkit/data/fx_gt70/gt_info.json", None)
    check("guard: a manifest file not bound to the run -> V24-STOP BINDING", stop_code(e) == "V24-STOP BINDING")
    other = TMP / "b_other.json"; ob = dict(bind, manifest_sha256="0" * 64); other.write_text(json.dumps(ob))
    e, _ = quiet(MG.ManifestGuard, mp, other, "RUN1", view)
    check("guard: binding written for another manifest -> V24-STOP BINDING", stop_code(e) == "V24-STOP BINDING")

    # ================================================================ launcher
    inst = TMP / "install"; (inst / "analysis").mkdir(parents=True); (inst / "checks").mkdir(); (inst / "registration").mkdir()
    stat = inst / "analysis" / "fixture_stat.py"
    stat.write_text('''import datetime, hashlib, json, os, sys
from pathlib import Path
sys.path.insert(0, os.environ["MG_DIR"])
import manifest_guard as MG
import io, numpy as np
kit = Path(sys.argv[1]); out = kit / "ours_results/v24/fixture_out.json"
FREEZE = datetime.datetime.strptime(os.environ["FREEZE_BEFORE"], "%Y-%m-%d %H:%M").timestamp()
g = MG.from_env(); h = hashlib.sha256(); n = 0
for m in ("akt", "qdkt"):
    for suf, arm, q in (("", "S", None), ("_gt70", "G", "70")):
        for f in range(5):
            p = kit / "ours_results/gt/plugin_pred" / f"fx{suf}_{m}_none_test_fold{f}.npy"
            if not p.exists() or os.stat(p).st_mtime >= FREEZE:
                continue
            _e, raw = g.read_bytes(p, {"benchmark": "fx", "model_variant": m, "canonical_arm": arm, "q": q, "fold": f, "seed": 0})
            A = np.load(io.BytesIO(raw)); h.update(A.tobytes()); n += 1
for t in ("test_sequences_quelevel.csv", "train_valid_sequences_quelevel.csv"):
    g.check(kit / "ours_data/fx" / t, None)
g.finish()
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"files": n, "digest": h.hexdigest()}))
''')
    shutil.copyfile(ROOT / "analysis" / "manifest_guard.py", inst / "analysis" / "manifest_guard.py")
    runs = inst / "registration" / "v24_runs.tsv"

    def write_runs(on_fail="drop_dependent"):
        with open(runs, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(VS.RUN_COLUMNS)
            w.writerow(["RUN1", "9.4", "analysis/fixture_stat.py", json.dumps(["<kit>"]), "{}", "RUN1",
                        json.dumps(["ours_results/v24/fixture_out.json"]), "s0", "", on_fail, "", "fixture"])
        quiet(RM.main, ["build", "--repo", str(inst), "--out", str(ram)])
    ram = TMP / "ram.tsv"
    write_runs()
    os.environ["MG_DIR"] = str(inst / "analysis")

    def launch(tag, snapshot=snap, mode="synthetic", extra=()):
        return quiet(__import__("run_registered").main,
                     ["--install-root", str(inst), "--ram", str(ram), "--runs", str(runs), "--run-id", "RUN1", "--manifest",
                      str(mp), "--binding", str(bp), "--snapshot", str(snapshot), "--freeze-record", str(fr), "--read-log",
                      str(TMP / "rl_run.jsonl"), "--work", str(TMP / f"work_{tag}"), "--mode", mode] + list(extra))
    r, out = launch("ok")
    if r != 0:
        print("launcher output:", out[-1500:], (TMP / "work_ok/run.log").read_text()[-1500:] if (TMP / "work_ok/run.log").exists() else "")
    o1 = json.loads((TMP / "work_ok/view/ours_results/v24/fixture_out.json").read_text())
    hdr = json.loads((TMP / "work_ok/view/ours_results/v24/fixture_out.json.header.json").read_text())
    drops = json.loads((TMP / "work_ok/dropped.json").read_text())
    check("launcher: run on the snapshot; failed prechecks dropped (inf file, unattested file); others read; header sidecar",
          r == 0 and o1["files"] == 18 and set(drops) == {VS.entry_id(rel(nan_file)), VS.entry_id(rel(unatt))}
          and all(k in hdr for k in ("run_id", "script_sha256", "argv", "env", "FREEZE_BEFORE", "manifest_sha256", "packages",
                                     "blas_threads", "start", "end", "host", "output_sha256")))
    fe_out = TMP / "fe"
    quiet(FE.main, ["--manifest", str(mp), "--out", str(fe_out), "--ledger", str(snap / "p1n/blind_ledger.jsonl"),
                    "--prechecks", str(TMP / "work_ok/prechecks.tsv")])
    fej = json.loads((fe_out / "failed_entries.json").read_text())
    fet = {(r["entry_id"], r["stage"]) for r in csv.DictReader(open(fe_out / "failed_entries.tsv"), delimiter="\t")}
    check("failed entries: the unattested file (write_attest) and the inf file (finite_check) are listed, with stages",
          set(fej["entry_ids"]) == {VS.entry_id(rel(nan_file)), VS.entry_id(rel(unatt))}
          and (VS.entry_id(rel(unatt)), "write_attest") in fet and (VS.entry_id(rel(nan_file)), "finite_check") in fet)
    comp_out = TMP / "compl"
    quiet(RM.main, ["completeness", "--runs", str(runs), "--ram", str(ram), "--repo", str(inst), "--out", str(comp_out),
                    "--read-log", str(TMP / "rl_run.jsonl"), "--headers", str(TMP / "work_ok/view/**/*.header.json")])
    crow = next(csv.DictReader(open(comp_out / "completeness_registry.tsv"), delimiter="\t"))
    rls = json.loads((comp_out / "read_log_summary.json").read_text())
    check("completeness registry: run row with code SHA-256, first read, output and its SHA-256; first v2 reading recorded",
          crow["item"] == "RUN1" and len(crow["code_sha256"]) == 64 and bool(crow["first_read_time"]) and
          crow["output_sha256"] == hdr["output_sha256"] and rls["first_v2_reading"] is not None
          and rls["first_v2_reading"] == rls["first_registered_run"])
    A = np.load(pp("akt", "_gt70", 1)); A[2, 0] = 0.123; np.save(pp("akt", "_gt70", 1), A)      # active path changed after capture
    r2, _ = launch("replay")
    o2 = json.loads((TMP / "work_replay/view/ours_results/v24/fixture_out.json").read_text())
    check("launcher: a source file modified in place after capture leaves a frozen replay unchanged", r2 == 0 and o1 == o2)
    s2 = TMP / "snap_b"; shutil.copytree(snap, s2)
    A = np.load(s2 / rel(att)); A[2, 0] = 0.5 if A[2, 0] != 0.5 else 0.4; np.save(s2 / rel(att), A)
    r3, _ = launch("byte", snapshot=s2)
    check("launcher: one prediction byte of an attested frozen file changed -> the run stops (V24-STOP HASH), no output",
          r3 == 7 and "V24-STOP HASH" in (TMP / "work_byte/run.log").read_text()
          and not (TMP / "work_byte/view/ours_results/v24/fixture_out.json.header.json").exists())
    s3 = TMP / "snap_c"; shutil.copytree(snap, s3)
    A = np.load(s3 / rel(pp("akt", "", 2))); A[:, 1] = A[:, 0]; np.save(s3 / rel(pp("akt", "", 2)), A)
    write_runs("stop")
    r4, _ = launch("stop", snapshot=s3)
    check("launcher: a key failure with on_cell_failure=stop -> nothing runs (exit 6)", r4 == 6 and not (TMP / "work_stop/view").exists())
    write_runs()
    (inst / "analysis" / "fixture_stat.py").write_text(stat.read_text() + "\n# changed\n")
    r5, _ = launch("hash")
    check("launcher: an installed file with another SHA-256 -> refused (exit 10)", r5 == 10)
    quiet(RM.main, ["build", "--repo", str(inst), "--out", str(ram)])
    r6, _ = launch("regmode", mode="registered")
    check("launcher: registered mode without a verification record -> refused (exit 5)", r6 == 5)

    # ================================================================ receipts with a local TSA
    tsa = TMP / "tsa"; tsa.mkdir()
    cnf = tsa / "tsa.cnf"
    cnf.write_text(f"""[ tsa ]
default_tsa = tsa_config1
[ tsa_config1 ]
dir = {tsa.as_posix()}
serial = $dir/serial
signer_cert = $dir/tsa.crt
signer_key = $dir/tsa.key
signer_digest = sha256
default_policy = 1.2.3.4.1
digests = sha256
accuracy = secs:1
ordering = no
tsa_name = no
ess_cert_id_chain = no
ess_cert_id_alg = sha256
[ ext ]
extendedKeyUsage = critical,timeStamping
""")
    (tsa / "serial").write_text("01\n")
    sh = lambda *c: subprocess.run(list(c), capture_output=True, text=True, cwd=str(tsa))   # noqa: E731
    sh("openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "ca.key", "-out", "ca.crt", "-days", "3", "-subj", "/CN=fixture CA")
    sh("openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", "tsa.key", "-out", "tsa.csr", "-subj", "/CN=fixture TSA")
    sh("openssl", "x509", "-req", "-in", "tsa.csr", "-CA", "ca.crt", "-CAkey", "ca.key", "-CAcreateserial", "-out", "tsa.crt",
       "-days", "3", "-extfile", "tsa.cnf", "-extensions", "ext")

    def stamp(data, out_tsr):
        RM.write_query(C.sha256_file(data), tsa / "q.tsq")
        r = sh("openssl", "ts", "-reply", "-queryfile", "q.tsq", "-config", "tsa.cnf", "-section", "tsa_config1", "-out", "r.tsr")
        shutil.copyfile(tsa / "r.tsr", out_tsr)
        return r.returncode == 0

    def fake_ots(data, out, complete):
        dg = __import__("hashlib").sha256(Path(data).read_bytes()).digest()
        Path(out).write_bytes(VR.OTS_MAGIC + b"\x01\x08" + dg + b"\xf0\x10" + os.urandom(16) + b"\x08\x00" +
                              (VR.OTS_BITCOIN if complete else VR.OTS_PENDING) + b"\x00")
    repo = TMP / "repo"; repo.mkdir()
    g_ = lambda *c: subprocess.run(["git", "-C", str(repo), "-c", "user.name=f", "-c", "user.email=f@x"] + list(c),   # noqa: E731
                                   capture_output=True, text=True)
    g_("init", "-q"); g_("config", "core.autocrlf", "false")
    (repo / "ADDENDUM_v2_2.md").write_bytes(b"rule text\n"); (repo / "checks").mkdir(); (repo / "checks/rule.py").write_bytes(b"X = 1\n")
    g_("add", "."); g_("commit", "-q", "-m", "registration")
    c1 = g_("rev-parse", "HEAD").stdout.strip()
    r1d = TMP / "receipt1"; r1d.mkdir()
    (r1d / "receipt1_manifest.txt").write_text("".join(f"{C.sha256_file(repo / p)}  {p}\n" for p in ("ADDENDUM_v2_2.md", "checks/rule.py")))
    with zipfile.ZipFile(r1d / "deposit.zip", "w") as z:
        for p in ("ADDENDUM_v2_2.md", "checks/rule.py"):
            z.write(repo / p, "kt-global-timeline/" + p)
    ok1 = stamp(r1d / "receipt1_manifest.txt", r1d / "receipt1.tsr")
    fake_ots(r1d / "receipt1_manifest.txt", r1d / "receipt1_manifest.txt.ots", complete=True)
    time.sleep(1.2)
    ram2 = TMP / "ram2.tsv"; quiet(RM.main, ["build", "--repo", str(repo), "--out", str(ram2)])
    r2d = TMP / "receipt2"
    quiet(RM.main, ["receipt", "--manifest-dir", str(man_dir), "--receipt1", str(r1d), "--ram", str(ram2), "--out", str(r2d)])
    ok2 = stamp(r2d / "receipt2_manifest.txt", r2d / "receipt2.tsr")
    fake_ots(r2d / "receipt2_manifest.txt", r2d / "receipt2_manifest.txt.ots", complete=False)
    (repo / "NOTE_manifest.md").write_text(f"manifest SHA-256 {msha}\n"); g_("add", "."); g_("commit", "-q", "-m", "note")
    c2 = g_("rev-parse", "HEAD").stdout.strip()
    check("receipts: local TSA replies written for both receipts; receipt2 lists the manifest and the first-receipt digest",
          ok1 and ok2 and "receipt1_digest.txt" in (r2d / "receipt2_manifest.txt").read_text())
    cfg = {"repo": str(repo), "receipts": [
        {"name": "receipt1", "data": str(r1d / "receipt1_manifest.txt"), "ots": str(r1d / "receipt1_manifest.txt.ots"),
         "tsr": [{"tsa": "fixture", "path": str(r1d / "receipt1.tsr"), "ca": str(tsa / "ca.crt"), "untrusted": str(tsa / "tsa.crt")}],
         "listing_roots": {"": f"git:{c1}"}},
        {"name": "receipt2", "data": str(r2d / "receipt2_manifest.txt"), "ots": str(r2d / "receipt2_manifest.txt.ots"),
         "tsr": [{"tsa": "fixture", "path": str(r2d / "receipt2.tsr"), "ca": str(tsa / "ca.crt"), "untrusted": str(tsa / "tsa.crt")}],
         "digest_roots": {"receipt1_digest.txt": str(r1d)}}],
        "order": ["receipt1", "receipt2"], "require_ots_complete": ["receipt1"],
        "deposit": {"zip": str(r1d / "deposit.zip"), "prefix": "kt-global-timeline/", "commit": c1, "receipt": "receipt1"},
        "second": "receipt2", "manifest": str(mp), "registered_manifest": str(ram2), "rules_commit": c2,
        "push": {"commit": c2, "note_path": "NOTE_manifest.md"}, "read_log": str(TMP / "rl_none.jsonl"), "osf_link_checked": False}
    res = VR.verify(cfg)
    if not res["pass"]:
        print([c for c in res["checks"] if not c["pass"]])
    check("verify_receipts: all blocking checks pass (time order, bytes, deposit = commit, coverage, rules, push note)",
          res["pass"] and not any(c["blocking"] and not c["pass"] for c in res["checks"]))
    vr_path = TMP / "VR.json"; vr_path.write_text(json.dumps(res))
    res_o = VR.verify(dict(cfg, order=["receipt2", "receipt1"]))
    check("verify_receipts: receipts in the wrong time order fail", not res_o["pass"])
    (repo / "checks/rule.py").write_bytes(b"X = 2\n"); g_("add", "."); g_("commit", "-q", "-m", "replace a rule")
    res_r = VR.verify(dict(cfg, rules_commit=g_("rev-parse", "HEAD").stdout.strip()))
    check("verify_receipts: a registered rule replaced between the receipts fails although predictions and receipt 1 are unchanged",
          not res_r["pass"] and any(c["check"] == "rules unchanged" and not c["pass"] for c in res_r["checks"]))
    fake_ots(r1d / "receipt1_manifest.txt", TMP / "pending.ots", complete=False)
    cfg_p = json.loads(json.dumps(cfg)); cfg_p["receipts"][0]["ots"] = str(TMP / "pending.ots")
    check("verify_receipts: a pending OpenTimestamps proof of the first receipt fails the requirement", not VR.verify(cfg_p)["pass"])
    early = TMP / "rl_early.jsonl"
    C.append_jsonl(early, {"time": "2026-01-01T00:00:00-05:00", "script": "analysis/run_registered.py", "run_id": "A",
                           "status": "ok"})
    check("verify_receipts: a registered reading logged before the second receipt fails", not VR.verify(dict(cfg, read_log=str(early)))["pass"])
    keep = (r1d / "receipt1.tsr").read_bytes()
    (r1d / "receipt1.tsr").write_bytes(keep + b"\x00")              # a certified receipt file overwritten later
    res_d = VR.verify(cfg); (r1d / "receipt1.tsr").write_bytes(keep)
    check("verify_receipts: a file of the first receipt overwritten after the second receipt fails the digest check",
          not res_d["pass"] and any(c["check"] == "bytes receipt2" and not c["pass"] for c in res_d["checks"]))
    # gates with the verification record
    pl_file = TMP / "plan_snap.json"
    pl_file.write_text(json.dumps([dict(it, file=it["file"].replace(str(kit), str(snap)), split_csv=str(snap / "ours_data/fx/test_sequences_quelevel.csv"))
                                   for it in plan(models=("qdkt",), arms=(("", "S", ""),)) if it["fold"] != 1]))
    r, _ = quiet(BK.main, ["--mode", "registered", "--kit", str(snap), "--plan", str(pl_file), "--read-log", str(TMP / "rl.jsonl"),
                           "--out", str(TMP / "bk_reg"), "--verify-record", str(vr_path), "--manifest", str(mp)])
    check("gate: blind_keys in registered mode runs once the record verifies this manifest", r == 0)
    fut = dict(res, verified_at=C.iso(C.now_et() + dt.timedelta(minutes=1))); (TMP / "VR_f.json").write_text(json.dumps(fut))
    r, _ = quiet(BK.main, ["--mode", "registered", "--kit", str(snap), "--plan", str(pl_file), "--read-log", str(TMP / "rl.jsonl"),
                           "--out", str(TMP / "bk_reg2"), "--verify-record", str(TMP / "VR_f.json"), "--manifest", str(mp)])
    check("gate: a real-file check one minute before the receipt is verified is too early (09:59 vs 10:00)", r == 5)
    r, _ = quiet(BK.main, ["--mode", "registered", "--kit", str(snap), "--plan", str(pl_file), "--read-log", str(TMP / "rl.jsonl"),
                           "--out", str(TMP / "bk_reg3"), "--verify-record", str(vr_path), "--manifest", str(man_dir / "binding.json")])
    check("gate: a manifest other than the verified one is refused", r == 5)

    # ================================================================ audit
    ad = TMP / "audit"; (ad / "sealed").mkdir(parents=True)
    t_in = "2026-12-11T10:00:00-05:00"; t_out = "2026-12-01T10:00:00-05:00"
    recs = [
        {"timestamp": t_in, "message": {"content": '{"dataset": "assist2017_gt70", "model": "akt", "fold": 0, "valid_auc": 0.7, '
                                                   '"test": {"auc": 0.7131, "acc": 0.7, "n": 9}, "test_window": null}'}},
        {"timestamp": t_in, "message": {"content": 'nips_task34_pg70u qdkt fold 2\n{\n "test": {\n  "acc": 0.6912\n },\n "x": 1\n}'}},
        {"timestamp": t_in, "message": {"content": '{"dataset": "junyi2015", "model": "dkt", "test": {"acc": 0.6611}}'}},
        {"timestamp": t_in, "message": {"content": "[   10s] epoch 3: valid AUC 0.7012\nfailed 3 tasks; worker finished rc=0"}},
        {"timestamp": t_out, "message": {"content": '{"dataset": "assist2017", "model": "akt", "test": {"auc": 0.7001}}'}}]
    (ad / "t.jsonl").write_text("\n".join(json.dumps(x) for x in recs) + "\n")
    (ad / "sealed" / "job.log").write_text('{"dataset": "ednet_gt70", "model": "sakt", "fold": 1, "test": {"auc": 0.6542, "acc": 0.6}}\n')
    os.utime(ad / "sealed" / "job.log", (dt.datetime(2026, 12, 11, 12, tzinfo=ET).timestamp(),) * 2)
    (ad / "access.tsv").write_text("time\tprocess\tpath\n2026-12-11T09:00:00-05:00\tpython peek.py\t/k/ours_results/gt/plugin_pred/"
                                   "assist2017_gt70_dkt_none_test_fold3.npy\n2026-12-11T09:05:00-05:00\tpython make_manifest.py\t"
                                   "/k/ours_results/gt/plugin_pred/assist2017_dkt_none_test_fold3.npy\n")
    named = ad / "named.tsv"
    named.write_text("groups\tmodel\tbenchmark\tarm\tfold\tseed\tstate\trecords\nH4\takt\tassist2017\tgt70\t0\t0\tcompleted\tx\n")
    acfg = {"window_end": "2026-12-17T12:00:00-05:00", "named_cells": str(named), "sealed_roots": [str(ad / "sealed")],
            "permitted_readers": ["make_manifest.py", "write_attest.py"],
            "channels": [{"name": "transcripts", "type": "jsonl_transcript", "paths": [str(ad / "t.jsonl")], "disclosure": "disclosed"},
                         {"name": "job_logs", "type": "text", "paths": [str(ad / "sealed" / "*.log")], "disclosure": "disclosed"},
                         {"name": "access", "type": "access_log", "paths": [str(ad / "access.tsv")], "disclosure": "undetermined"}]}
    (ad / "cfg.json").write_text(json.dumps(acfg))
    _r, _ = quiet(AR.main, ["scan", "--config", str(ad / "cfg.json"), "--out", str(ad / "out")])
    hits = list(csv.DictReader(open(ad / "out/audit_hits.tsv"), delimiter="\t"))
    txt = (ad / "out/audit_hits.tsv").read_text()
    tr = [h for h in hits if h["channel"] == "transcripts"]
    check("audit: transcript hits = single-line AUC (H4 cell), multi-line accuracy only, single-line accuracy only; "
          "validation AUC, failure counts and the record outside the window give none",
          len(tr) == 3 and {(h["benchmark"], h["arm"], h["model"]) for h in tr} ==
          {("assist2017", "G", "akt"), ("nips_task34", "PG", "qdkt"), ("junyi2015", "S", "dkt")}
          and any(h["family"] == "H4" for h in tr))
    check("audit: an output written only to the sealed destination counts as generated",
          [h["disclosure"] for h in hits if h["channel"] == "job_logs"] == ["generated"])
    check("audit: a silent read of a prediction file by an unlisted process is identified by access metadata",
          [(h["disclosure"], h["fold"]) for h in hits if h["channel"] == "access"] == [("undetermined", "3")])
    cov = {r["channel"]: r for r in csv.DictReader(open(ad / "out/audit_coverage.tsv"), delimiter="\t")}
    check("audit: channels without access metadata are reported as unobservable for silent reads",
          "unobservable" in cov["transcripts"]["gaps"] and "unobservable" not in cov["access"]["gaps"])
    check("audit: the hit list holds no metric value", not any(v in txt for v in ("0.7131", "0.6912", "0.6611", "0.6542")))
    (ad / "pc.tsv").write_text("group\tjob\tlogs\ttest_auc\ttest_acc\ttest_window\tanalysis\tother_auc_value\n"
                               "batch x\tgt_a_101\t1\t3\t3\t0\t0\t0\nbatch x\tgt_b_102\t1\t0\t0\t0\t0\t0\n"
                               "queue x\tq_c_103\t1\t0\t0\t0\t0\t0\n")
    (ad / "jobs.tsv").write_text("jobid\tjobname\tsubmit\tstart\tend\tstate\texit\tworkdir\tsubmitline\n"
                                 "101\ta\t\t\t2026-12-09T10:00:00\tCOMPLETED\t0:0\t\t\n102\tb\t\t\t2026-12-09T10:00:00\tFAILED\t1:0\t\t\n"
                                 "103\tc\t\t\t2026-12-09T10:00:00\tFAILED\t1:0\t\t\n")
    pr, _ = quiet(AR.main, ["poscontrol-recount", "--poscontrol", str(ad / "pc.tsv"), "--jobs", str(ad / "jobs.tsv"), "--out", str(ad / "pc")])
    pc = json.loads((ad / "pc/poscontrol_recount.json").read_text())
    check("audit: positive-control recount classes jobs as printed / exited before scoring (scheduler) / unknown",
          pc["classes"] == {"printed a test metric": 1, "exited before scoring (scheduler exit status)": 1, "unknown": 1})

    # ================================================================ section 12 collection
    cdir = TMP / "c12"; cdir.mkdir()
    (cdir / "res.tsv").write_text("check\tfit_or_path\tstatus\treason\tevidence_sha256\n"
                                  "12.10 presentation time (NeurIPS 2020 tasks 3-4)\tsynthetic S rows, folds 0-4\tpass\tok\taa\n"
                                  "12.10 smoothing prior\tsynthetic G and PG folds\tpass\tok\tbb\n"
                                  "12.10 learner-ID coefficient\tS and PG folds 0-4\tpass\tok\tcc\n"
                                  "12.10 ASSISTments 2009 ordinal path\tsynthetic histories\tnot_verifiable\tadapted\tdd\n")
    (cdir / "dec.json").write_text(json.dumps({"inputs": {"source_sha256": {"kt25_bestlrplus.py": "f" * 64}}}))
    (cdir / "bind.tsv").write_text("benchmark\tmodel\tarm\tq\tfold\tseed\twriter_sha256\n" +
                                   "".join(f"nips_task34\tbestlrplus\tS\t\t{f}\t0\t{'f' * 64}\n" for f in range(5)))
    (cdir / "in").mkdir()
    rows12 = []
    for f in range(5):
        for arm, q, ok in (("S", "", f <= 2), ("PG", "70", f >= 3)):
            for ch in ("12.1", "12.2"):
                rows12.append({"check": ch, "granularity": "fold", "benchmark": "fx", "model": "akt", "arm": arm, "q": q,
                               "fold": str(f), "seed": "0", "R_draw": "", "path": "", "status": "pass" if ok else "not_verifiable",
                               "reason": "" if ok else "no record", "evidence_sha256": "e", "check_script_sha256": "s"})
    VS.write_c12_rows(rows12, cdir / "in" / "12.1.tsv")
    quiet(CC.main, ["merge", "--dir", str(cdir / "in"), "--out", str(cdir / "c12_results.tsv"), "--cells-out", str(cdir / "cells.tsv"),
                    "--bestlr-results", str(cdir / "res.tsv"), "--bestlr-decision", str(cdir / "dec.json"),
                    "--bestlr-script", str(HERE / "c12_bestlr.py"), "--binding", str(cdir / "bind.tsv")])
    merged = list(csv.DictReader(open(cdir / "c12_results.tsv"), delimiter="\t"))
    blr = [r for r in merged if r["check"] == "12.10" and r["granularity"] == "fold"]
    check("c12 collect: legacy 12.10 rows mapped to path rows; bound S folds pass, unbound PG folds not verifiable",
          len([r for r in merged if r["check"] == "12.10" and r["granularity"] == "path"]) == 4 and
          all(r["status"] == "pass" for r in blr if r["arm"] == "S") and all(r["status"] == "not_verifiable" for r in blr if r["arm"] == "PG"))
    comp = {"checks": ["12.1", "12.2"], "fits": [{"benchmark": "fx", "model": "akt", "arm": "S", "q": "", "seed": "0"},
                                                 {"benchmark": "fx", "model": "akt", "arm": "PG", "q": "70", "seed": "0"}]}
    fcnt = CC.fold_counts(merged, comp)
    check("c12 collect: S passes only folds 1-3 and PG only 4-5 -> folds passed jointly 0/5 (section 12(d) fixture)",
          fcnt["passed"] == 0 and fcnt["mismatch"] == 0 and fcnt["other"] == 5)
    cells12 = {(r["check"], r["arm"]): r["status"] for r in csv.DictReader(open(cdir / "cells.tsv"), delimiter="\t")}
    check("c12 collect: one status per cell and check (not verifiable when some folds are)", cells12[("12.1", "S")] == "not_verifiable")

    # ================================================================ ledger
    ld = TMP / "ledger"; ld.mkdir()
    lines = ["groups\tmodel\tbenchmark\tarm\tfold\tseed\tstate\trecords"]
    lines += [f"H1\takt\tassist2017\tstd\t{f}\t0\tcompleted\tx" for f in range(5)]
    lines += [f"H1\tdkt\tassist2017\tstd\t{f}\t0\tcompleted\tx" for f in range(4)]
    (ld / "named.tsv").write_text("\n".join(lines) + "\n")
    des = ["model\tbase\tarm\tfold\tseed\ttag\toutkind\tsource\tstate\tprefix\tid\tjobid\tgpus\tflags"]
    jb = ["jobid\tjobname\tsubmit\tstart\tend\tstate\texit\tworkdir\tsubmitline"]
    k = 200
    for m, nf in (("akt", 5), ("dkt", 4)):
        for f in range(nf):
            k += 1; des.append(f"{m}\tassist2017\tstd\t{f}\t0\t\tgt\tbatch\tCOMPLETED\tp{m}\t\t{k}\ta5000\t")
            jb.append(f"{k}\tj\t\t2026-12-10T0{f}:00:00\t\tCOMPLETED\t0:0\t\t")
    k += 1; des.append(f"akt\tassist2017\tstd\t0\t0\t\tgt\tbatch\tCOMPLETED\tpakt\t\t{k}\ta6000\t")
    jb.append(f"{k}\tj\t\t2026-12-11T00:00:00\t\tCOMPLETED\t0:0\t\t")                 # a repeated job of fold 0
    for st, t in (("OUT_OF_MEMORY", "2026-12-09T01:00:00"), ("FAILED", "2026-12-09T02:00:00")):
        k += 1; des.append(f"dkt\tassist2017\tstd\t1\t0\t\tgt\tbatch\t{st}\tpdkt\t\t{k}\ta5000\t")
        jb.append(f"{k}\tj\t\t{t}\t\t{st}\t1:0\t\t")
    (ld / "design.tsv").write_text("\n".join(des) + "\n"); (ld / "jobs.tsv").write_text("\n".join(jb) + "\n")
    (ld / "fz.tsv").write_text("cell\tgroups\tdistinct_folds\tcomplete_folds\tcomplete\tresolved\tstate\ttime\topen_reasons\n"
                               "akt|assist2017|std|0\tH1\t5\t5\tTrue\tTrue\tcomplete\t\t\n"
                               "dkt|assist2017|std|0\tH1\t5\t4\tFalse\tFalse\topen\t\tf4: missing\n")
    (ld / "err.tsv").write_text("model\tbenchmark\tarm\tseed\tfold\trun\tline\n"
                                "dkt\tassist2017\tstd\t0\t1\t1\tCUDA out of memory\ndkt\tassist2017\tstd\t0\t1\t2\ttest auc 0.7\n")
    (lres, train, errs), _ = quiet(LG.build, type("A", (), {"named": str(ld / "named.tsv"), "design": str(ld / "design.tsv"),
                                                          "jobs": str(ld / "jobs.tsv"), "freeze_cells": str(ld / "fz.tsv"),
                                                          "out": str(ld / "out"), "cards": "", "errors": str(ld / "err.tsv")}))
    check("ledger: five- and four-fold cells with one repeated job -> nine distinct fold fits; only the first meets 5.3",
          len(lres) == 9 and {r["cell_meets_5_3"] for r in lres if r["model"] == "akt"} == {"yes"}
          and {r["cell_meets_5_3"] for r in lres if r["model"] == "dkt"} == {"no"})
    kinds = [t["kind"] for t in train if t["model"] == "dkt" and t["fold"] == "1"]
    check("ledger: out-of-memory -> reassignment (not a retry), failure -> retry; repeat after completion; card change noted",
          kinds == ["first", "reassignment", "retry"] and
          [t["kind"] for t in train if t["model"] == "akt" and t["fold"] == "0"] == ["first", "repeat"] and
          any(t["hardware_change"] == "yes" for t in train if t["model"] == "akt" and t["fold"] == "0"))
    check("ledger: error lines of missing cells are listed without any line holding a metric",
          [e["line"] for e in errs] == ["CUDA out of memory"])

    # ================================================================ content digest, EdNet threads
    rec = {"record_key": "v24.h4|fx|70|akt|S,G|h4_10|fold_paired|mixed", "point": 0.5, "ci": [0.004, 0.9], "n_valid": 1000,
           "n_nan": 0, "evaluable": True, "reason": None}
    ver = lambda lo: {"hypotheses": {"H4": {"verdict": "holds" if lo > 0 else "does_not_hold", "versions": {}}}}   # noqa: E731
    d1 = CD.digest([rec], ver(0.004), "v2.4b", "m" * 64, [("m:a", "d1")])
    rec0 = dict(rec, ci=[0.0, 0.9])
    d2 = CD.digest([rec0], ver(0.0), "v2.4b", "m" * 64, [("m:a", "d1")])
    check("content digest: a lower end changed from +0.004 to 0 changes the digest and the directional verdict",
          d1 != d2 and ver(0.004)["hypotheses"]["H4"]["verdict"] != ver(0.0)["hypotheses"]["H4"]["verdict"])
    check("content digest: record order does not change it; a missing value has its own code",
          CD.digest([rec, dict(rec, record_key="a")], None, "v", "m", []) == CD.digest([dict(rec, record_key="a"), rec], None, "v", "m", [])
          and CD.digest([dict(rec, point=None)], None, "v", "m", []) != CD.digest([dict(rec, point=0.0)], None, "v", "m", []))
    f16_1 = {"record_sha256": "x", "allocated_cores": "16", "OMP_NUM_THREADS": "1"}
    f16_16 = {"record_sha256": "x", "allocated_cores": "16", "OMP_NUM_THREADS": "16"}
    f8_8 = {"record_sha256": "x", "allocated_cores": "8", "MKL_NUM_THREADS": "8"}
    f16_8 = {"record_sha256": "x", "allocated_cores": "16", "OPENBLAS_NUM_THREADS": "8"}
    cores_only = {"record_sha256": "x", "allocated_cores": "16"}
    check("EdNet threads: 16 cores set to 1 and 16 threads -> different; 8 and 16 cores both set to 8 -> same; "
          "allocated cores only or no record -> unknown",
          ETH.classify(f16_1, f16_16) == "different" and ETH.classify(f8_8, f16_8) == "same"
          and ETH.classify(cores_only, f16_16) == "unknown" and ETH.classify(None, f16_16) == "unknown"
          and ETH.h3_range(6, 3, 10) == (0.6, 0.9))
finally:
    shutil.rmtree(TMP, ignore_errors=True)

n_ok = sum(ok for _n, ok in RES)
print(f"\n{n_ok}/{len(RES)} checks pass")
sys.exit(0 if n_ok == len(RES) else 1)
