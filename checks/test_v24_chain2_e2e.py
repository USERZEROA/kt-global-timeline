"""End-to-end fixtures of two registered chains through the launcher and the manifest guard (items D06/D09; decisions
D-23, D-30, D-31, D-34, D-35), with the run definitions of registration/v24_runs.tsv and the binding generated from the
real rosters (registration/v24_run_rosters.tsv and _B.tsv), restricted to the two synthetic benchmarks
(ASSISTments 2017, NeurIPS 2020 tasks 3-4); the registered draw numbers are kept (paired_v24 checks them).

Chain 1 (package B): V24_CLASS_MAP (make_class_map.py on synthetic raw challenge files) -> V24_FITDRAWS_<ds>,
  V24_FITDRAWS_CL_<ds> (gt_analyze3.py; CL with the school map and, for NeurIPS 2020, the class map) -> V24_PAIRED
  (paired_v24.py, --registered, every registered statistic including class, rule10 and dshare).
Chain 2 (package C): V24_H6 and D_h6 (p1_rank_horizon.py) -> V24_REG_H6 (secondary_v24.py reg_h6).
Checks: every run completes and its guard read count equals its count of bound entries (predictions and the kit
inputs the script reads through the guard, plus the derived inputs of its roster); the final outputs are byte-identical
to the same chains run directly on the live kit without launcher and guard, once the kit's absolute path (recorded in
the argv of the S4 record header: view in one run, live kit in the other) is written as <kit>; stop cases: an upstream output changed after
its run refuses the downstream run (exit 8); a byte of a guarded kit csv changed in the run view stops the run
(V24-STOP HASH, no output).

python -I test_v24_chain2_e2e.py --workdir DIR [--python EXE] [--keep]      (needs numba: run on the cluster)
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
DSS = ("assist2017", "nips_task34")
OTHER = [b for b in VS.BENCHMARKS if b not in DSS] + ["assist2009_asof"]
CH1 = ["V24_CLASS_MAP"] + [f"V24_FITDRAWS_{d}" for d in DSS] + [f"V24_FITDRAWS_CL_{d}" for d in DSS] + ["V24_PAIRED"]
CH2 = ["V24_H6", "D_h6", "V24_REG_H6"]
FINAL = {"V24_PAIRED": ["ours_results/v24/records/V24_PAIRED.json", "ours_results/v24/headline_sg_paired.json"],
         "V24_REG_H6": ["ours_results/v24/records/reg_h6_v24_h6.json"]}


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


def other_benchmark(pattern):
    return any(re.search(rf"(^|[/_]){re.escape(b)}([_/.]|$)", pattern) for b in OTHER)


def raw_class_files(kit, raw):
    """synthetic challenge files that link every released NeurIPS 2020 test position (America/New_York clock)"""
    import pandas as pd
    from zoneinfo import ZoneInfo
    te = pd.read_csv(kit / "ours_data/nips_task34/test_sequences_quelevel.csv")
    ra, am, aid = [], [], 1
    qmax = 0
    for u, qs, ts in zip(te["uid"], te["questions"].astype(str), te["timestamps"].astype(str)):
        for k, (q, t) in enumerate(zip(qs.split(","), ts.split(","))):
            if q == "-1":
                continue
            q = int(q); qmax = max(qmax, q); t = int(float(t))
            when = dt.datetime.fromtimestamp(t / 1000, ZoneInfo("America/New_York")).replace(tzinfo=None)
            g = 11 if (k % 5 == 0) else 7 + int(u) % 4
            ra.append((q + 1, int(u) + 500000, aid)); am.append((aid, when.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], g)); aid += 1
    raw.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ra, columns=["QuestionId", "UserId", "AnswerId"]).to_csv(raw / "train_task_3_4.csv", index=False)
    pd.DataFrame(am, columns=["AnswerId", "DateAnswered", "GroupId"]).to_csv(raw / "answer_metadata_task_3_4.csv", index=False)
    keyid = {"questions": {str(q + 1): q for q in range(qmax + 1)},
             "uid": {str(int(u) + 500000): int(u) for u in sorted(set(te["uid"]))}}
    (kit / "pykt-toolkit/data/nips_task34").mkdir(parents=True, exist_ok=True)
    (kit / "pykt-toolkit/data/nips_task34/keyid2idx.json").write_text(json.dumps(keyid))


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
        FX.make_kit(kit, benchmarks=DSS, n_learners=120, n_dev_learners=60, cutoffs=("70",),
                    models=("ours", "akt", "qdkt", "qdktb", "bestlrplus"), arms=("S", "G", "PG", "R"), seeds=(0, 1),
                    r_draws=("r70", "r70b", "r70c"))
        C.mark_synthetic(kit)
        pp = kit / "ours_results/gt/plugin_pred"
        for src, dst in (("akt", "simplekt"), ("akt", "sparsekt"), ("qdkt", "dkt"), ("qdkt", "sakt"), ("qdkt", "dtransformer"),
                         ("akt", "cokt")):
            for p in sorted(pp.glob(f"*_{src}_none*")):
                shutil.copy(p, pp / p.name.replace(f"_{src}_none", f"_{dst}_none"))
        (kit / "ours_results/p1n").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(kit / "school_map.csv", kit / "ours_results/p1n/school_map.csv")
        raw_class_files(kit, kit / "p1n/v22_prepush/raw_nips34")
        for d in DSS:                                       # S training rows also under pykt-toolkit/data/<ds> (as in the kit)
            (kit / "pykt-toolkit/data" / d).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(kit / "ours_data" / d / "train_valid_sequences_quelevel.csv", kit / "pykt-toolkit/data" / d / "train_valid_sequences_quelevel.csv")
        tags = ["", "_gt70", "_pg70u", "_r70", "_r70b", "_r70c"]
        (kit / "pykt-toolkit/configs").mkdir(parents=True, exist_ok=True)
        (kit / "pykt-toolkit/configs/data_config.json").write_text(json.dumps(
            {f"{d}{t}": {"dpath": f"../../ours_data/{d}", "test_file_quelevel": "test_sequences_quelevel.csv",
                         "train_valid_file_quelevel": "train_valid_sequences_quelevel.csv"} for d in DSS for t in tags}))
        for d in DSS:
            for t in tags[1:]:
                x = kit / "ours_data" / f"{d}{t}"; x.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(kit / "ours_data" / d / "test_sequences_quelevel.csv", x / "test_sequences_quelevel.csv")
        old = dt.datetime(2026, 12, 12, 10, 0, tzinfo=C.ET).timestamp()
        for p in kit.rglob("*"):
            if p.is_file():
                os.utime(p, (old, old))
        inputs = sorted(p.relative_to(kit).as_posix() for p in kit.rglob("*.csv") if ("ours_data" in p.parts or "pykt-toolkit" in p.parts))
        inputs += sorted(p.relative_to(kit).as_posix() for p in kit.rglob("gt_info.json"))
        inputs += ["pykt-toolkit/configs/data_config.json", "ours_results/p1n/school_map.csv", "pykt-toolkit/data/nips_task34/keyid2idx.json"]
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
        # install root: the repository scripts the run definitions name
        inst = WD / "install"; (inst / "analysis").mkdir(parents=True); (inst / "registration").mkdir()
        for f_ in ("gt_analyze3.py", "paired_v24.py", "paired_boot.py", "v24_io.py", "v24_schema.py", "params.py",
                   "registered_params.yaml", "kt_eval_common.py", "manifest_guard.py", "make_class_map.py",
                   "p1_rank_horizon.py", "secondary_v24.py", "h5_pool.py"):
            shutil.copyfile(ROOT / "analysis" / f_, inst / "analysis" / f_)
        shutil.copyfile(ROOT / "analysis/kt_eval_common.py", inst / "analysis/kt26_significance.py")
        for f_ in ("h3_register.tsv", "table_6_3.tsv"):
            shutil.copyfile(ROOT / "registration" / f_, inst / "registration" / f_)
        defs = {r_["run_id"]: r_ for r_ in csv.DictReader(open(ROOT / "registration/v24_runs.tsv", encoding="utf-8"), delimiter="\t")}
        runs_tsv = inst / "registration/v24_runs.tsv"; direct = {}
        with open(runs_tsv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, VS.RUN_COLUMNS, delimiter="\t", lineterminator="\n"); w.writeheader()
            for rid in CH1 + CH2:
                d = dict(defs[rid]); argv_ = json.loads(d["argv"]); env = json.loads(d["env"])
                if rid == "V24_PAIRED":                          # registered draws everywhere (paired_v24 checks B)
                    d["after"] = ",".join(x for x in d["after"].split(",") if x in CH1)
                d["argv"], d["env"] = json.dumps(argv_), json.dumps(env); direct[rid] = (d["script"], argv_, env)
                w.writerow(d)
        rows = []
        for f_ in ("v24_run_rosters.tsv", "v24_run_rosters_B.tsv"):
            rows += [r_ for r_ in csv.DictReader(open(ROOT / "registration" / f_, encoding="utf-8"), delimiter="\t")
                     if r_["run_id"] in CH1 + CH2 and r_["kind"] != "owner_B" and not other_benchmark(r_["pattern"])]
        uniq, _rep = BR.rules_from(rows, {k: v[0] for k, v in direct.items()})
        rules = WD / "rules.tsv"
        with open(rules, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(["run_id", "statistic", "selector"])
            for run, stat, sel in sorted(uniq):
                w.writerow([run, stat, sel])
        extras = WD / "extras.tsv"
        with open(extras, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(MM.EXTRA_COLUMNS)
            for n_ in ("answer_metadata_task_3_4.csv", "train_task_3_4.csv"):
                w.writerow([f"p1n/v22_prepush/raw_nips34/{n_}", "kit", "split_meta", "yes", "", "B", "class map source"])
            w.writerow(["registration/h3_register.tsv", "repo", "register", "yes", C.sha256_file(inst / "registration/h3_register.tsv"),
                        "D", "section 9.2: H3 register"])
        man_dir = WD / "man"
        rr, out = quiet(MM.main, ["--snapshot", str(snap), "--capture", str(cap), "--freeze-record", str(fr), "--rules", str(rules),
                                  "--extra-inputs", str(extras), "--kit", str(kit), "--repo", str(inst), "--out", str(man_dir)])
        bind = json.loads((man_dir / "binding.json").read_text()) if rr == 0 else {"runs": {}}
        miss = {k: v["missing"] for k, v in bind["runs"].items() if v["missing"]}
        check("capture, manifest (with the raw class files as extra inputs) and binding from the real rosters; none missing",
              r.returncode == 0 and rr == 0 and not miss, r.stderr[-300:] + out[-300:] + json.dumps(miss)[:600])
        mp, bp = man_dir / "manifest_v2freeze.json", man_dir / "binding.json"
        ram = WD / "ram.tsv"
        quiet(RM.main, ["build", "--repo", str(inst), "--out", str(ram)])
        runs_root = WD / "runs"

        def launch(rid, root=runs_root, inject=None):
            orig = RR.build_view

            def bv(*x, **k):
                orig(*x, **k)
                if inject:
                    inject(x[1])
            RR.build_view = bv
            try:
                return quiet(RR.main, ["--install-root", str(inst), "--ram", str(ram), "--runs", str(runs_tsv), "--run-id", rid,
                                       "--manifest", str(mp), "--binding", str(bp), "--snapshot", str(snap), "--freeze-record",
                                       str(fr), "--read-log", str(WD / "read_log.jsonl"), "--work", str(root / rid),
                                       "--mode", "synthetic", "--python", a.python])
            finally:
                RR.build_view = orig

        def report(rid, root=runs_root):
            g = root / rid / "guard_report.json"
            return json.loads(g.read_text()) if g.exists() else {}
        for chain, ids in (("chain 1 (B)", CH1), ("chain 2 (C)", CH2)):
            ok = True
            for rid in ids:
                rc, oc = launch(rid)
                gr = report(rid)
                n_b = len(bind["runs"].get(rid, {}).get("expected_entries", []))
                st = json.loads((runs_root / rid / "run_status.json").read_text()) if (runs_root / rid / "run_status.json").exists() else {}
                n_d = sum(1 for d in json.loads((runs_root / rid / "derived.json").read_text())) if (runs_root / rid / "derived.json").exists() else 0
                good = rc == 0 and st.get("status") == "ok" and (not gr or gr.get("n_read") == gr.get("n_expected") == n_b + n_d)
                ok &= good
                print(f"   {rid}: exit {rc}, guard read {gr.get('n_read')} of {gr.get('n_expected')} (bound {n_b}, derived {n_d})")
                if not good:
                    print(oc[-400:], (runs_root / rid / "run.log").read_text(errors="replace")[-2000:] if (runs_root / rid / "run.log").exists() else "")
            check(f"{chain}: every run completes; guard read counts equal bound + derived entries", ok)
        # the same chains directly on the live kit
        base_env = {k: v for k, v in os.environ.items() if not k.startswith("V24_")}
        for rid in CH1 + CH2:
            script, argv_, env = direct[rid]
            e = dict(base_env); e.update({k: RR.resolve_token(str(v), kit, inst) for k, v in env.items()})
            e.update(ASSERT_KEYS="1", FREEZE_BEFORE=RR.freeze_before(C.iso(v2f)))
            d_ = subprocess.run([a.python, "-I", str(inst / script)] + [RR.resolve_token(x, kit, inst) for x in argv_], env=e,
                                capture_output=True, text=True, cwd=str(WD))
            if d_.returncode != 0:
                print(f"   direct {rid}: exit {d_.returncode}", d_.stderr[-800:])
        def norm(path, root):                               # the S4 record header records argv with the kit's absolute path
            return path.read_bytes().replace(str(Path(root).resolve()).encode(), b"<kit>").replace(str(root).encode(), b"<kit>")
        for rid, outs in FINAL.items():
            same = all((kit / o).exists() and (runs_root / rid / "view" / o).exists()
                       and norm(kit / o, kit) == norm(runs_root / rid / "view" / o, runs_root / rid / "view") for o in outs)
            if not same:                                    # synthetic statistics only: say where the files differ
                for o in outs:
                    x, y = kit / o, runs_root / rid / "view" / o
                    if x.exists() and y.exists():
                        bx, by = x.read_text(errors="replace"), y.read_text(errors="replace")
                        i = next((k for k, (u, v) in enumerate(zip(bx, by)) if u != v), min(len(bx), len(by)))
                        print(f"   {o}: sizes {len(bx)} / {len(by)}; first difference at {i}: direct ...{bx[max(0, i - 150):i + 150]!r}"
                              f" | guarded ...{by[max(0, i - 150):i + 150]!r}; kit path in direct: {str(kit) in bx}, view path in guarded: "
                              f"{str(runs_root) in by}")
                    else:
                        print(f"   {o}: exists direct {x.exists()}, guarded {y.exists()}")
            check(f"{rid}: outputs byte-identical to the direct chain without launcher and guard (the kit's absolute path in "
                  f"the recorded argv written as <kit>)", same, str(outs))
        # stop cases
        alt = WD / "runs_changed"
        for rid in CH1[:-1]:
            shutil.copytree(runs_root / rid, alt / rid)
        fd = sorted((alt / "V24_FITDRAWS_nips_task34/view/ours_results/v24/fitdraws").glob("*.npz"))[0]
        fd.write_bytes(fd.read_bytes() + b"\0")
        rc, oc = launch("V24_PAIRED", alt)
        check("chain 1: a fitdraws file changed after its run refuses V24_PAIRED (exit 8)", rc == 8 and "differs" in oc, oc[-300:])
        alt2 = WD / "runs_changed2"
        for rid in CH2[:-1]:
            shutil.copytree(runs_root / rid, alt2 / rid)
        h = alt2 / "D_h6/view/ours_results/p1n/p1_rank_horizon_q70_v2_h6.json"; h.write_text(h.read_text() + " ")
        rc, oc = launch("V24_REG_H6", alt2)
        check("chain 2: run D's output changed after its run refuses V24_REG_H6 (exit 8)", rc == 8 and "differs" in oc, oc[-300:])
        tf = "ours_data/assist2017/test_sequences_quelevel.csv"

        def bump(view):
            p = view / tf; b = p.read_bytes(); p.write_bytes(b.replace(b",", b" ,", 1))
        shutil.rmtree(runs_root / "V24_FITDRAWS_assist2017_hash", ignore_errors=True)
        r_root = WD / "runs_hash"
        rc, oc = launch("V24_FITDRAWS_assist2017", r_root, bump)
        lg = (r_root / "V24_FITDRAWS_assist2017/run.log").read_text(errors="replace") if (r_root / "V24_FITDRAWS_assist2017/run.log").exists() else ""
        check("a byte of a guarded kit csv changed in the view stops gt_analyze3 (V24-STOP HASH, no output header)",
              rc == 7 and "V24-STOP HASH" in lg and not list((r_root / "V24_FITDRAWS_assist2017/view").rglob("*.header.json")), oc[-300:] + lg[-500:])
    finally:
        if not a.keep:
            shutil.rmtree(WD, ignore_errors=True)
    print(f"{sum(RES)} of {len(RES)} chain end-to-end checks pass")
    print("CHAIN2_E2E_" + ("PASS" if all(RES) else "FAIL"))
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
