"""End-to-end fixture of the Addendum v2.3 shadow-kit chains through the launcher (decisions D-43, D-44, D-45; the
coordinator's decisions of 2026-12-13: V24_SNAPSHOT = the shadow kit, binding from its shadow_manifest.json, N9 --verify
as a second layer; the section 4.2(b) X1 retry outputs as a supplement admitted for V24_X1_rs* only). Synthetic data;
run definitions and rosters are the registered ones (registration/v24_runs.tsv, v24_run_rosters.tsv), restricted to

  V24_MANIFEST_SUMS -> V24_X132_SPEC -> V24_X132_KIT -> V24_X132                   (section 13.2, refit132 files)
  V24_MANIFEST_SUMS -> V24_X1_rs1_SPEC -> V24_X1_rs1_KIT -> V24_X1_rs1             (v2.3 X1, Best-LR+ from the retry)

The retry outputs are written after V2_FREEZE to ours_results_postfreeze/, attested with write_attest.py, captured with
capture_addendum.py (--as to the registered path) and admitted through registration/v24_supplements.tsv.
Checks: binding from the rosters with the supplement (none missing, none awaiting); every run completes; the H6 runs'
guard counts every linked prediction; the X132 output equals p1_rank_horizon run directly on the same shadow kit
without launcher and guard; supplement admission: the X132 overlay has no supplement file, a pending supplement
refuses V24_X1_rs1_SPEC, a shadow kit that links a supplement copy is refused for a run not admitted, a non-overlay run
cannot take a supplement; stop cases: a changed byte of a link target refuses V24_X132 (N9 --verify), a changed byte
of a supplement copy refuses V24_X1_rs1, a regular file placed in the kit at a path the script reads stops the run
(guard, V24-STOP), the capture refuses a retry output without a passing attestation.

python -I test_v24_shadow_e2e.py --workdir DIR [--python EXE] [--keep]      (needs numba: run on the cluster)
"""
import argparse
import csv
import datetime as dt
import io
import json
import os
import re
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "analysis"))
import binding_rules_from_rosters as BR  # noqa: E402
import fixtures_v24 as FX  # noqa: E402
import make_manifest as MM  # noqa: E402
import registered_manifest as RM  # noqa: E402
import run_registered as RR  # noqa: E402
import v24d_common as C  # noqa: E402
import v24_schema as VS  # noqa: E402

RES = []
X132 = ["V24_MANIFEST_SUMS", "V24_X132_SPEC", "V24_X132_KIT", "V24_X132"]
X1 = ["V24_X1_rs1_SPEC", "V24_X1_rs1_KIT", "V24_X1_rs1"]
RUNS = X132 + X1
DS, RS = "nips_task34", "nips_task34_rs1"
SUP = "x1_retry"
ADMIT = r"^(V24_MANIFEST_SUMS|V24_X1_rs[123](_SPEC|_KIT)?)$"


def check(name, cond, detail=""):
    RES.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail and not cond else ""), flush=True)


def quiet(f, *a, **k):
    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            r = f(*a, **k)
        except SystemExit as e:
            r = e
    return r, buf.getvalue()


def write_table(path, sha):
    path.write_text("# fixture\nsupplement_id\tsupplement_manifest_sha256\tadmit_runs\n" + f"{SUP}\t{sha}\t{ADMIT}\n",
                    encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True); ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args(argv)
    WD = Path(a.workdir).resolve()
    if WD.exists():
        shutil.rmtree(WD)
    WD.mkdir(parents=True)
    os.environ["NUMBA_CACHE_DIR"] = str(WD / "numba")
    try:
        kit = WD / "kit"
        FX.make_kit(kit, benchmarks=(DS, RS), n_learners=120, n_dev_learners=60, cutoffs=("70",),
                    models=("ours", "akt", "qdkt", "qdktb", "bestlrplus"), arms=("S", "G", "PG"), seeds=(0,))
        C.mark_synthetic(kit)
        pp = kit / "ours_results/gt/plugin_pred"
        for src, dst in (("akt", "simplekt"), ("akt", "sparsekt"), ("qdkt", "dkt"), ("qdkt", "sakt"), ("qdkt", "dtransformer"),
                         ("akt", "cokt")):
            for p in sorted(pp.glob(f"{DS}*_{src}_none*")):
                shutil.copy(p, pp / p.name.replace(f"_{src}_none", f"_{dst}_none"))
        # section 13.2 refits: PG Best-LR+ folds 1-4 (scores moved a little, keys unchanged)
        rf = kit / "ours_results/p1x/refit132"; rf.mkdir(parents=True)
        for f in range(1, 5):
            x = np.load(kit / f"ours_results/gt_bestlr/{DS}_pg70u_question_bestlrplus_test_fold{f}.npy")
            x = x.copy(); x[2] = np.clip(x[2] * 0.9 + 0.05, 0, 1)
            np.save(rf / f"{DS}_pg70u_question_bestlrplus_test_fold{f}.npy", x)
        # X1: the resalted split's qDKT / qdktb predictions at ours_results/p1x/rs (captured at V2_FREEZE); the Best-LR+
        # predictions of the resalted split are held back and written after V2_FREEZE by the retry (below)
        rs_pp = kit / "ours_results/p1x/rs/gt/plugin_pred"; rs_pp.mkdir(parents=True)
        held = {}
        for p in sorted(kit.rglob(f"{RS}*_test_fold*.npy")) + sorted(kit.rglob(f"{RS}*_valid_fold*.npy")):
            if re.search(rf"^{RS}(_pg70u)?_(qdkt|qdktb)_none_test_fold\d\.npy$", p.name):
                shutil.move(p, rs_pp / p.name)
            elif re.search(rf"^{RS}(_pg70u)?_question_bestlrplus_test_fold\d\.npy$", p.name):
                held[p.name] = p.read_bytes(); p.unlink()
            else:
                p.unlink()
        (kit / "ours_results/p1n").mkdir(parents=True, exist_ok=True)
        for d in (DS, RS):
            (kit / "pykt-toolkit/data" / d).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(kit / "ours_data" / d / "train_valid_sequences_quelevel.csv", kit / "pykt-toolkit/data" / d / "train_valid_sequences_quelevel.csv")
        tags = ["", "_gt70", "_pg70u"]
        (kit / "pykt-toolkit/configs").mkdir(parents=True, exist_ok=True)
        (kit / "pykt-toolkit/configs/data_config.json").write_text(json.dumps(
            {f"{d}{t}": {"dpath": f"../../ours_data/{d}", "test_file_quelevel": "test_sequences_quelevel.csv",
                         "train_valid_file_quelevel": "train_valid_sequences_quelevel.csv"} for d in (DS, RS) for t in tags}))
        for d in (DS, RS):
            for t in tags[1:]:
                x = kit / "ours_data" / f"{d}{t}"; x.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(kit / "ours_data" / d / "test_sequences_quelevel.csv", x / "test_sequences_quelevel.csv")
        (kit / "ours").mkdir(exist_ok=True)
        shutil.copyfile(ROOT / "analysis/kt_eval_common.py", kit / "ours/kt26_significance.py")
        old = dt.datetime(2026, 12, 12, 10, 0, tzinfo=C.ET).timestamp()
        for p in kit.rglob("*"):
            if p.is_file():
                os.utime(p, (old, old))
        inputs = sorted(p.relative_to(kit).as_posix() for p in kit.rglob("*.csv") if ("ours_data" in p.parts or "pykt-toolkit" in p.parts))
        inputs += sorted(p.relative_to(kit).as_posix() for p in kit.rglob("gt_info.json"))
        inputs += ["pykt-toolkit/configs/data_config.json", "ours/kt26_significance.py"]
        (WD / "inputs.txt").write_text("\n".join(inputs) + "\n")
        v2f = C.now_et() - dt.timedelta(minutes=1)
        fr = WD / "V2_FREEZE.json"; fr.write_text(json.dumps({"v2_freeze": C.iso(v2f)}))
        snap, cap = WD / "snap", WD / "cap"
        r = subprocess.run([sys.executable, "-I", str(HERE / "freeze_time.py"), "capture", "--kit", str(kit), "--freeze-record",
                            str(fr), "--snapshot", str(snap), "--inputs", str(WD / "inputs.txt"), "--out", str(cap)],
                           capture_output=True, text=True)
        for dp, _dn, fns in os.walk(snap):
            os.chmod(dp, 0o755)
            for fn in fns:
                os.chmod(Path(dp, fn), 0o644)
        C.mark_synthetic(snap)
        # the section 4.2(b) retry after V2_FREEZE: new paths, write-time attestation, supplementary capture
        pf = kit / "ours_results_postfreeze/p1x/rs/gt_bestlr"; pf.mkdir(parents=True)
        ledger = WD / "ledger.jsonl"
        att_ok = True
        for n, b in sorted(held.items()):
            (pf / n).write_bytes(b)
            f = int(n[-5]); arm = "_pg70u" if "_pg70u_" in n else ""
            ra = subprocess.run([sys.executable, "-I", str(HERE / "write_attest.py"), "attest", "--kit", str(kit), "--ledger",
                                 str(ledger), "--pred", str(pf / n), "--csv", str(kit / f"ours_data/{RS}{arm}/test_sequences_quelevel.csv"),
                                 "--kind", "test", "--fold", str(f), "--fit", json.dumps({"fixture": n})],
                                capture_output=True, text=True)
            att_ok &= ra.returncode == 0
        (pf / "unattested_test_fold0.npy").write_bytes(b"\x93NUMPY")      # a file without attestation: not captured
        sup_dir = WD / "supplements"
        ra = subprocess.run([sys.executable, "-I", str(HERE / "capture_addendum.py"), "--kit", str(kit), "--freeze-record", str(fr),
                             "--ledger", str(ledger), "--out", str(sup_dir / SUP), "--glob", "ours_results_postfreeze/p1x/rs/gt_bestlr/*.npy",
                             "--as", "ours_results_postfreeze/=ours_results/"], capture_output=True, text=True)
        rec = list(csv.DictReader(open(sup_dir / SUP / "addendum_record.tsv", encoding="utf-8"), delimiter="\t"))
        smf = sup_dir / SUP / "supplement_manifest.json"
        sman = json.loads(smf.read_text())
        check("retry outputs attested; capture_addendum takes the 10 attested files at the registered path and refuses the "
              "unattested one (exit 1)", att_ok and ra.returncode == 1 and len(sman["entries"]) == 10
              and all(e["path"].startswith("ours_results/p1x/rs/gt_bestlr/") and e["attestation"].startswith("ledger:") for e in sman["entries"])
              and [x["status"] for x in rec if x["path"].endswith("unattested_test_fold0.npy")] == ["not captured: no passing write-time attestation of these bytes"],
              ra.stdout[-300:] + ra.stderr[-300:])
        # install root and run definitions
        inst = WD / "install"; (inst / "analysis").mkdir(parents=True); (inst / "registration").mkdir()
        for f_ in ("v24_io.py", "v24_schema.py", "params.py", "registered_params.yaml", "kt_eval_common.py", "manifest_guard.py",
                   "p1_rank_horizon.py", "secondary_v24.py", "p1x_shadow_kit.py", "p1x_foldboot.py"):
            shutil.copyfile(ROOT / "analysis" / f_, inst / "analysis" / f_)
        shutil.copyfile(ROOT / "analysis/kt_eval_common.py", inst / "analysis/kt26_significance.py")
        defs = {r_["run_id"]: r_ for r_ in csv.DictReader(open(ROOT / "registration/v24_runs.tsv", encoding="utf-8"), delimiter="\t")}
        runs_tsv = inst / "registration/v24_runs.tsv"
        with open(runs_tsv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, VS.RUN_COLUMNS, delimiter="\t", lineterminator="\n"); w.writeheader()
            for rid in RUNS:
                w.writerow(defs[rid])
            nr = dict(defs["V24_H6"]); w.writerow(nr)                     # a non-overlay run, for the admission check
        table = inst / "registration/v24_supplements.tsv"; write_table(table, C.sha256_file(smf))
        rows = [r_ for r_ in csv.DictReader(open(ROOT / "registration/v24_run_rosters.tsv", encoding="utf-8"), delimiter="\t")
                if r_["run_id"] in RUNS + ["V24_H6"]]
        rows = [r_ for r_ in rows if r_["run_id"] != "V24_H6" or not re.search(r"(^|[/_])(assist|junyi|slepemapy|ednet|eedi|xes)", r_["pattern"])]
        uniq, rep = BR.rules_from(rows, {k: defs[k]["script"] for k in RUNS + ["V24_H6"]})
        rules = WD / "rules.tsv"
        with open(rules, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(["run_id", "statistic", "selector"])
            for run, stat, sel in sorted(uniq):
                w.writerow([run, stat, sel])
        man_dir, man_dir0 = WD / "man", WD / "man_nosup"
        rr0, out0 = quiet(MM.main, ["--snapshot", str(snap), "--capture", str(cap), "--freeze-record", str(fr), "--rules", str(rules),
                                    "--kit", str(kit), "--repo", str(inst), "--out", str(man_dir0)])
        rr, out = quiet(MM.main, ["--snapshot", str(snap), "--capture", str(cap), "--freeze-record", str(fr), "--rules", str(rules),
                                  "--kit", str(kit), "--repo", str(inst), "--out", str(man_dir), "--supplement", str(smf)])
        b0 = json.loads((man_dir0 / "binding.json").read_text()) if rr0 == 0 else {"runs": {}}
        bind = json.loads((man_dir / "binding.json").read_text()) if rr == 0 else {"runs": {}}
        miss = {k: v["missing"] for k, v in bind["runs"].items() if v["missing"] and k in RUNS}
        check("binding from the registered rosters: every chain run has an entry; with the supplement none missing; without "
              "it the 10 X1 Best-LR+ files are awaiting_supplement, not missing",
              rr == 0 and rr0 == 0 and set(RUNS) <= set(bind["runs"]) and not miss and not rep["unknown_kind"]
              and len(b0["runs"].get("V24_X1_rs1_SPEC", {}).get("awaiting_supplement", [])) == 10
              and not b0["runs"].get("V24_X1_rs1_SPEC", {}).get("missing")
              and len(bind["runs"]["V24_X1_rs1_SPEC"].get("supplement_patterns", [])) == 10,
              out[-300:] + json.dumps(miss)[:500] + json.dumps(rep["unknown_kind"])[:200])
        mp, bp = man_dir / "manifest_v2freeze.json", man_dir / "binding.json"
        ram = WD / "ram.tsv"
        quiet(RM.main, ["build", "--repo", str(inst), "--out", str(ram)])
        runs_root = WD / "runs"

        def launch(rid, root=runs_root, work=None, tbl=table, sdir=sup_dir):
            return quiet(RR.main, ["--install-root", str(inst), "--ram", str(ram), "--runs", str(runs_tsv), "--run-id", rid,
                                   "--manifest", str(mp), "--binding", str(bp), "--snapshot", str(snap), "--freeze-record",
                                   str(fr), "--read-log", str(WD / "read_log.jsonl"), "--work", str(work or root / rid),
                                   "--mode", "synthetic", "--python", a.python, "--supplements-table", str(tbl),
                                   "--supplement-dir", str(sdir), "--upstream-root", str(root)])

        def status(rid, root=runs_root):
            p = root / rid / "run_status.json"
            return json.loads(p.read_text()) if p.exists() else {}
        # a pending supplement: V24_X1_rs1_SPEC refuses (no file of the retry admitted)
        pend = WD / "pending.tsv"; write_table(pend, "pending")
        rc, oc = launch("V24_X1_rs1_SPEC", WD / "runs_pending", tbl=pend)
        check("supplement 'pending': V24_X1_rs1_SPEC refuses (exit 8, no admitted supplement entry)",
              rc == 8 and "no admitted supplement" in oc, oc[-300:])
        # the chains
        for chain, ids in (("section 13.2 chain", X132), ("X1 chain", X1)):
            ok = True
            for rid in ids:
                rc, oc = launch(rid)
                st = status(rid)
                gr = json.loads((runs_root / rid / "guard_report.json").read_text()) if (runs_root / rid / "guard_report.json").exists() else {}
                good = rc == 0 and st.get("status") == "ok"
                if rid in ("V24_X132", "V24_X1_rs1"):
                    sbp = runs_root / rid / "shadow_binding.json"
                    n_s = len(json.loads(sbp.read_text())["runs"][rid]["expected_entries"]) if sbp.exists() else -1
                    good &= gr.get("n_read") == gr.get("n_expected") == n_s and n_s > 0
                ok &= good
                print(f"   {rid}: exit {rc}, status {st.get('status')}, guard read {gr.get('n_read')} of {gr.get('n_expected')}, "
                      f"supplements {st.get('supplements')}")
                if not good:
                    print(oc[-600:], (runs_root / rid / "run.log").read_text(errors="replace")[-2500:] if (runs_root / rid / "run.log").exists() else "")
            check(f"{chain}: every run completes; the H6 run's guard reads every linked prediction of the shadow kit", ok)
        ov, ovs = runs_root / "_overlay", runs_root / f"_overlay_{SUP}"
        sm_lines = (ovs / "ours_results/v24/manifest_sums.txt").read_text().splitlines() if (ovs / "ours_results/v24/manifest_sums.txt").exists() else []
        check("admission: V24_MANIFEST_SUMS (admitted) lists the 10 supplement files; the section 13.2 overlay has no "
              "supplement file; V24_X132 ran without supplements, V24_X1_rs1 with x1_retry",
              sum("/ours_results/p1x/rs/gt_bestlr/" in ln for ln in sm_lines) == 10 and not (ov / "ours_results/p1x/rs/gt_bestlr").exists()
              and status("V24_X132").get("supplements") == [] and status("V24_X1_rs1").get("supplements") == [SUP])
        # X132 output against p1_rank_horizon on the same shadow kit, without launcher and guard
        sk = ov / "ours_results/v24/shadow/x132"
        outp = "ours_results/p1n/p1_rank_horizon_q70_v24_x132.json"
        guarded = (sk / outp).read_bytes() if (sk / outp).exists() else b""
        hdr = json.loads(Path(str(sk / outp) + ".header.json").read_text()) if Path(str(sk / outp) + ".header.json").exists() else {}
        d_kit = WD / "direct_x132"
        shutil.copytree(sk, d_kit, symlinks=True, ignore=shutil.ignore_patterns("p1_rank_horizon_q70_v24_x132.json*"))
        env = {k: v for k, v in os.environ.items() if not k.startswith("V24_")}
        env.update({k: str(v) for k, v in json.loads(defs["V24_X132"]["env"]).items()})
        env.update(ASSERT_KEYS="1", FREEZE_BEFORE=hdr.get("FREEZE_BEFORE", ""))
        d_ = subprocess.run([a.python, "-I", str(inst / "analysis/p1_rank_horizon.py"), str(d_kit), "70", "500"], env=env,
                            capture_output=True, text=True, cwd=str(WD))
        direct = (d_kit / outp).read_bytes() if (d_kit / outp).exists() else b"?"
        norm = lambda b, k: b.replace(str(k).encode(), b"<kit>")              # noqa: E731
        check("V24_X132 output byte-identical to p1_rank_horizon run directly on the same shadow kit (kit path as <kit>)",
              guarded and norm(guarded, sk) == norm(direct, d_kit), f"direct exit {d_.returncode} {d_.stderr[-300:]}")
        # a kit that links a supplement copy, for a run that is not admitted: the shadow guard refuses
        xk = ovs / "ours_results/v24/shadow/x1_rs1"
        origin = {os.path.realpath(snap / e["path"]): e for e in json.loads(mp.read_text())["entries"] if (snap / e["path"]).is_file()}
        try:
            RR.shadow_guard(xk, WD, "V24_X132", inst, a.python, origin)
            refused = False
        except RR.Refused:
            refused = True
        check("a shadow kit with links to supplement copies is refused for a run not admitted (shadow guard, origin without "
              "the supplement)", refused)
        h6t = WD / "h6.tsv"; write_table(h6t, C.sha256_file(smf)); h6t.write_text(h6t.read_text().replace(ADMIT, "^V24_H6$"))
        rc, oc = launch("V24_H6", WD / "runs_nonoverlay", tbl=h6t)
        check("a run outside the shadow-kit chains registered for the supplement is refused (exit 8)",
              rc == 8 and "only in the shadow-kit chains" in oc, oc[-300:])
        # stop cases (each restores the byte afterwards)
        t_rel = f"ours_results/gt/plugin_pred/{DS}_qdkt_none_test_fold0.npy"
        tgt = Path(os.readlink(sk / t_rel)); b = tgt.read_bytes()
        tgt.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
        rc, oc = launch("V24_X132", work=WD / "stop1/V24_X132")
        tgt.write_bytes(b)
        check("a changed byte of a link target refuses V24_X132 before it starts (N9 --verify, exit 8, no output)",
              rc == 8 and "does not verify" in oc and not (WD / "stop1/V24_X132/run.log").exists(), oc[-300:])
        s_rel = f"ours_results/gt_bestlr/{RS}_question_bestlrplus_test_fold2.npy"
        stg = Path(os.readlink(xk / s_rel)); os.chmod(stg, 0o644); b = stg.read_bytes()
        stg.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
        rc, oc = launch("V24_X1_rs1", work=WD / "stop2/V24_X1_rs1")
        stg.write_bytes(b); os.chmod(stg, 0o444)
        check("a changed byte of a supplement copy refuses V24_X1_rs1 (N9 --verify, exit 8)", rc == 8 and "does not verify" in oc, oc[-300:])
        # second layer: a regular file in the kit at a path p1_rank_horizon reads (not a link, so --verify passes)
        extras = [xk / f"ours_results/gt/plugin_pred/{RS}{arm}_akt_none_test_fold{f}.npy" for arm in ("", "_pg70u") for f in range(5)]
        for x_ in extras:
            x_.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(rs_pp / x_.name.replace("_akt_", "_qdkt_"), x_)
        rc, oc = launch("V24_X1_rs1", work=WD / "stop3/V24_X1_rs1")
        lg = (WD / "stop3/V24_X1_rs1/run.log").read_text(errors="replace") if (WD / "stop3/V24_X1_rs1/run.log").exists() else ""
        for x_ in extras:
            x_.unlink()
        check("a regular file placed in the shadow kit at a path the script reads stops V24_X1_rs1 in the guard (V24-STOP, "
              "no output used)", rc == 7 and "V24-STOP" in lg, oc[-300:] + lg[-400:])
    finally:
        if not a.keep:
            shutil.rmtree(WD, ignore_errors=True)
    print(f"{sum(RES)} of {len(RES)} shadow-kit end-to-end checks pass")
    print("SHADOW_E2E_" + ("PASS" if all(RES) else "FAIL"))
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
