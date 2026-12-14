"""Synthetic-fixture tests of the Addendum v2.4 code of package C on the H5 and H6 side (p1_rank_horizon.py, h5_pool.py).
No real data, prediction, log or result file is read.

Part "func" (light, no numba): the fixtures of sections 4.5, 6.3, 6.4 and rule 1 on the functions of h5_pool.py and
p1_rank_horizon.py, with fixed learners or constructed draws:
  F1 draw numbers: five equally weighted windows, 16 distinct missing draws each -> 1,920 valid pooled draws (4%), the
     extreme fills bracket the interval; F2 single-class window (2,000 positives) -> AUC undefined, 1,999 + 1 -> defined;
  F3 common seeds: unbalanced pooled -5 points, common-seed point and every draw 0; F4 shared folds: a duplicated
     window gives, draw by draw, the single window; independent G fold draws are detected;
  F5 rule 1 (a): S = (70, 70, 70, 80, 80), G = (71, 71, 71, 61, 61), two windows: points +7, shared-fold 2.5% quantile -1,
     the six-model median does not vote; (b) 2/5, no lead; (c) 3/7, range [3/7, 6/7], no lead;
  F6 section 4.5 directional rule (points); section 6.4 shared-fold H6 fixture: points -3 / +3, S upper +1, PG lower -1.
Part "e2e" (needs numba; run on the cluster): a synthetic kit from checks/fixtures_v24.py, the real scripts:
  E1 with no v2.4 variable set, p1_rank_horizon.py prints and writes byte-identical output to the v2.1 and v2.2 copies;
     the H5_ONLY runs and h5_pool.py are byte-identical to v2.2; FITDRAWS_OUT changes no v2.2 output;
  E2 run-D switches: identical to v2.2 without RANK_PAIR_FOLDBOOT; with it, only pair_ci_foldboot changes, and its intervals
     equal an independent recomputation with one shared fold draw per benchmark; v2.4 H6 switches recomputed (directional
     fields, steps through G summing within 1e-8, exposure strata, prefix classes adding up, common-seed column 0);
  E3 fitdraws equal an independent weighted AUC (W22 and learner x item weights regenerated from the seeds);
  E4 h5_pool.py H5_V24: Table 6.3 assertion passes, and stops on a changed T, events count or eligibility; the requirement
     matrix (an ineligible cut-off removed leaves the pooled value unchanged; one fold of an eligible window removed makes
     the model incomplete); shared folds and common seeds recomputed; H5_REF_SUFFIX detects a different run; --lead runs.

python -I checks/test_v24_h5_h6.py <workdir> [--part func|e2e|all] [--py python] [--rk P] [--pool P] [--rk-old P]
       [--rk-v21 P] [--pool-old P] [--B22 200]
"""
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("workdir"); ap.add_argument("--part", default="all"); ap.add_argument("--py", default=sys.executable)
ap.add_argument("--rk", default=str(ROOT / "analysis" / "p1_rank_horizon.py")); ap.add_argument("--pool", default=str(ROOT / "analysis" / "h5_pool.py"))
ap.add_argument("--rk-old", default=str(ROOT / "analysis" / "cluster" / "v2_2" / "p1_rank_horizon.py"))
ap.add_argument("--rk-v21", default=str(ROOT / "analysis" / "cluster" / "v2_1" / "p1_rank_horizon.py"))
ap.add_argument("--pool-old", default=""); ap.add_argument("--B22", type=int, default=200)
a = ap.parse_args()
WD = Path(a.workdir).resolve()
if WD.exists():
    shutil.rmtree(WD)
WD.mkdir(parents=True)
N_OK, BAD = [0], []


def check(name, ok, detail=""):
    N_OK[0] += bool(ok)
    if not ok:
        BAD.append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))


def load_funcs(path, names):
    """the named top-level functions (and constants they use) of a script, without running the script"""
    src = Path(path).read_text(encoding="utf-8"); tree = ast.parse(src); ns = {"np": np, "zlib": zlib, "hashlib": hashlib}
    for node in tree.body:
        if (isinstance(node, ast.FunctionDef) and node.name in names) or (isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in names for t in node.targets)):
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)
    return ns


# ======================================================================= part func
def part_func():
    print("\n[func] fixtures on the functions of h5_pool.py and p1_rank_horizon.py")
    H = load_funcs(a.pool, {"ci", "fill_pool", "rep_pick", "slots", "window_fp", "window_cs", "med_draws", "lead_tally", "tail_mc",
                            "LEAD_DEFINITIONS", "drop_cells", "LEAD_NEED", "lead_votes", "before_closure"})
    R = load_funcs(a.rk, {"dir_flip", "H6_PAIRS", "H6_K", "bonf_joint"})
    B = 2000
    # F1 draw numbers
    vb = np.ones((5, B)); miss = np.arange(80).reshape(5, 16)
    for k in range(5):
        vb[k, miss[k]] = np.nan
    w = np.ones(5); pooled = w @ vb / w.sum()
    check("F1 five windows x 16 missing draws: 1,920 valid pooled draws (4% incomplete)", int(np.sum(~np.isnan(pooled))) == 1920)
    c, nn = H["ci"](pooled); lo, hi = H["ci"](H["fill_pool"](vb, w, -100.0))[0], H["ci"](H["fill_pool"](vb, w, 100.0))[0]
    check("F1 the interval keeps the draw numbers and reports 80 missing; the extreme fills bracket it", nn == 80 and lo[0] < c[0] and hi[1] > c[1])
    # F2 single class
    sys.path.insert(0, str(ROOT / "analysis"))
    try:
        import kt_eval_common as SG
        s = np.linspace(0, 1, 2000); y = np.ones(2000)
        with np.errstate(all="ignore"):
            u = SG.wauc(np.argsort(s, kind="mergesort"), s, y, np.ones(2000))
        y2 = y.copy(); y2[0] = 0
        u2 = SG.wauc(np.argsort(s, kind="mergesort"), s, y2, np.ones(2000))
        check("F2 2,000 positives: the window AUC is undefined; 1,999 + 1: computable", not np.isfinite(u) and np.isfinite(u2))
    except ImportError:
        print("  (F2 needs numba: skipped here, run with part e2e)")
    # F3 common seeds: two windows, seed 0 of S and G identical; window 2's G has one more seed 20 points higher, which
    # raises its mean by 10 points
    Bc = 50; base = np.full((1 + Bc,), 0.70)
    DS = {f: np.stack([base]) for f in range(5)}
    DG1 = {f: np.stack([base]) for f in range(5)}
    DG2 = {f: np.stack([base, base + 0.20]) for f in range(5)}
    unbal = np.mean([100 * (DS[f][:, 0].mean() - DG1[f][:, 0].mean()) for f in range(5)]) * 0.5 + \
        np.mean([100 * (DS[f][:, 0].mean() - DG2[f][:, 0].mean()) for f in range(5)]) * 0.5
    cs = [H["window_cs"](DS, {f: DG1[f][:1] for f in range(5)}), H["window_cs"](DS, {f: DG2[f][:1] for f in range(5)})]
    pt = 0.5 * cs[0][0] + 0.5 * cs[1][0]; dr = 0.5 * cs[0][1] + 0.5 * cs[1][1]
    check("F3 common seeds: unbalanced pooled -5 points; common-seed point and every draw exactly 0",
          abs(unbal + 5) < 1e-9 and pt == 0.0 and np.all(dr == 0.0), f"{unbal} {pt}")
    # F4 shared folds: a window entered twice gives draw by draw the single window; independent G fold draws are detected
    Bf = 2000; F = np.random.default_rng([2026, 22, zlib.crc32(b"fx"), zlib.crc32(b"v24.h5.folds")]).integers(0, 5, size=(Bf, 5))
    aS = np.array([.70, .70, .70, .80, .80]); aG = np.array([.71, .71, .71, .61, .61])
    D_S = {f: np.full((1, 1 + Bf), aS[f]) for f in range(5)}; D_G = {f: np.full((1, 1 + Bf), aG[f]) for f in range(5)}
    one = {f: 1 for f in range(5)}; idx = H["rep_pick"](np.random.default_rng(1), one, F)
    p1, d1 = H["window_fp"](D_S, D_G, F, idx, idx)
    p2 = (p1 + p1) / 2; d2 = (d1 + d1) / 2
    F2 = np.random.default_rng(99).integers(0, 5, size=(Bf, 5))
    dS2 = 100 * (H["slots"](D_S, idx, F) - H["slots"](D_G, H["rep_pick"](np.random.default_rng(2), one, F2), F2)).mean(1)
    check("F4 shared folds: a duplicated window equals the single window in every draw", p2 == p1 and np.array_equal(d2, d1))
    check("F4 drawing the G folds independently changes the draws (detected)", not np.array_equal(dS2, d1))
    # F5 rule 1 (a)
    check("F5(a) fixed learners: the exact point is +7", abs(p1 - 7.0) < 1e-9, f"{p1}")
    q25 = float(np.percentile(d1, 2.5))
    check("F5(a) shared fold indices: 2.5% quantile -1", abs(q25 + 1.0) < 1e-9, f"{q25}")
    med = H["med_draws"]([d1] * 6); c6 = H["ci"](med)[0]
    check("F5(a) copied to the six named models: the median's lower end is -1 and the benchmark does not vote",
          abs(c6[0] + 1) < 1e-9 and not (np.median([p1] * 6) >= 1.0 and c6[0] > 0))
    res_b = {f"b{i}": {"status": "computed", "v": v} for i, v in enumerate([True, True, False, False, False])}
    tb = H["lead_tally"](res_b, "v")
    check("F5(b) five eligible, two pass both versions (the third has a paired lower end of exactly 0): 2/5, full-period lead",
          tb["k"] == 2 and tb["N"] == 5 and not tb["first_week_leads"])
    res_c = {**{f"c{i}": {"status": "computed", "v": i < 3} for i in range(4)}, **{f"m{i}": {"status": "missing_fit"} for i in range(3)}}
    tc = H["lead_tally"](res_c, "v")
    check("F5(c) four computable (three pass), three missing: 3/7, range [3/7, 6/7], no first-week lead",
          tc["k"] == 3 and tc["N"] == 7 and abs(tc["range"][0] - 3 / 7) < 1e-12 and abs(tc["range"][1] - 6 / 7) < 1e-12 and not tc["first_week_leads"])
    vote = lambda pt_, c_: pt_ >= 1.0 and c_[0] > 0          # noqa: E731
    check("F5(b) a paired lower end of exactly zero does not vote", not vote(2.0, [0.0, 3.0]) and vote(2.0, [1e-12, 3.0]))
    # F6 section 4.5 and section 6.4
    e1 = {"d_std": -0.10, "d_std_ci": [0.10, 0.40], "d_X": 0.20, "d_X_ci": [0.05, 0.50]}
    e2 = dict(e1, d_std_ci=[-0.40, -0.05])
    check("F6 section 4.5: dS = -0.10 with [+0.10, +0.40] does not pass; with [-0.40, -0.05] it passes",
          R["dir_flip"](e1) is None and R["dir_flip"](e2) == "S<0<X")
    check("F6 an end exactly at zero does not pass", R["dir_flip"](dict(e2, d_X_ci=[0.0, 0.5])) is None)
    Fh = np.random.default_rng([2026, 22, zlib.crc32(b"fx"), zlib.crc32(b"v24.h6.foldboot"), zlib.crc32(b"pg")]).integers(0, 5, size=(2000, 5))
    dS = np.array([-7, -7, -7, 3, 3.0]); dP = -dS
    vS, vP = dS[Fh].mean(1), dP[Fh].mean(1)
    # F7 coordinator decisions (C-9, rule 1, C-10)
    vv = np.arange(2000, dtype=float)
    src_rk = Path(a.rk).read_text(encoding="utf-8")
    check("F7 C-9: the Bonferroni K of the H6 interactions is fixed at 2, also when only one pair has a supported interaction",
          R["H6_K"] == 2 and R["bonf_joint"](vv) == [float(np.percentile(vv, 1.25)), float(np.percentile(vv, 98.75))]
          and "K = len(inter)" not in src_rk and "H6_K, bonf_joint(v_)" in src_rk)
    import os as _os
    _os.environ.pop("H5_DROP_CELLS", None)
    H["os"] = _os
    res7 = {"b1": {"votes_registered": True, "votes_sensitivity_original_and_fold_paired": True},
            "b2": {"votes_registered": None, "votes_sensitivity_original_and_fold_paired": True},          # shared-S version missing
            "b3": {"votes_registered": False, "votes_registered_low_fill": False, "votes_registered_high_fill": True,
                   "votes_registered_uncertain": True, "votes_sensitivity_original_and_fold_paired": False},
            "b4": {"votes_registered": None, "votes_sensitivity_original_and_fold_paired": None}}           # missing fit
    t7, s7 = H["lead_tally"](res7, "votes_registered"), H["lead_tally"](res7, "votes_sensitivity_original_and_fold_paired")
    check("F7 rule 1: registered = three versions; a missing version or fit counts in u; range [k/N, (k+u)/N]; uncertain listed",
          t7["k"] == 1 and t7["u"] == 2 and t7["range"] == [0.25, 0.75] and t7["uncertain_benchmarks"] == ["b3"] and t7["k_high_fill"] == 1
          and "shared-S" in t7["definition"] and s7["k"] == 2 and s7["u"] == 1)
    vt = lambda med, ok: {"median": med, "votes": ok, "vote_low_fill": ok, "vote_high_fill": ok}   # noqa: E731
    lv = H["lead_votes"]({"registered": vt(2.0, True), "shared_s": vt(None, False), "fold_paired": vt(1.5, True)})
    check("F7 rule 1: an undefined shared-S median makes only the registered vote undefined; the sensitivity vote stays defined",
          lv["votes_registered"] is None and lv["votes_sensitivity_original_and_fold_paired"] is True)
    nan_ci = dict(vt(2.0, False), ci=[None, None])
    lv = H["lead_votes"]({"registered": nan_ci, "shared_s": dict(vt(2.0, True), ci=[0.5, 3.0]), "fold_paired": dict(vt(1.5, True), ci=[0.2, 2.0])})
    check("F7 N7 (D-55): a defined median whose interval is all NaN is an undefined estimate: both readings None (u), as text_rules reads it",
          lv["votes_registered"] is None and lv["votes_sensitivity_original_and_fold_paired"] is None)
    bc = H.get("before_closure")
    check("D-60 Table 6.3 closure column: 'before 2020-03-20' is a pre-closure window, 'spans' and 'from' are not",
          bc is not None and bc({"closure": "before 2020-03-20"}) and not bc({"closure": "spans 2020-03-20"})
          and not bc({"closure": "from 2020-03-20"}) and not bc({"closure": ""}))
    J7 = {"70": {"fx": {"models": {"akt": {}, "qdkt": {}}}}, "50": {"fx": {"models": {"akt": {}}}}}
    dr = H["drop_cells"](J7, "fx|akt|70,fx|dkt|70")
    check("F7 C-10: a cell that stopped the run is dropped on the rerun (only that cell; listed)",
          dr == ["fx|akt|70"] and list(J7["70"]["fx"]["models"]) == ["qdkt"] and "akt" in J7["50"]["fx"]["models"])
    check("F6 section 6.4: points -3 and +3, shared-fold S upper end +1 and PG lower end -1",
          dS.mean() == -3 and dP.mean() == 3 and float(np.percentile(vS, 97.5)) == 1.0 and float(np.percentile(vP, 2.5)) == -1.0)


def part_runs():
    """run definitions of package C: registered runs name the repository copies (helpers imported from their own folder,
    so the launcher's run view needs no <kit>/ours), every 'after' run exists, and the derived inputs of the H5 pooling and
    the lead rule are outputs of runs listed in its 'after' column"""
    import csv as _csv
    import fnmatch
    print("\n[runs] registration/v24_runs.tsv")
    if not (ROOT / "registration" / "v24_runs.tsv").exists():
        print("  (no registration/v24_runs.tsv next to this copy: skipped)"); return
    rows = list(_csv.DictReader(open(ROOT / "registration" / "v24_runs.tsv", encoding="utf-8", newline=""), delimiter="\t"))
    by = {r["run_id"]: r for r in rows}
    C = [r for r in rows if r["script"].split("/")[-1] in ("p1_rank_horizon.py", "h5_pool.py", "secondary_v24.py", "pykt_fidelity.py")]
    check("R1 every package-C run uses the repository copy under analysis/ (never analysis/cluster/)",
          all(r["script"].startswith("analysis/") and "/cluster/" not in r["script"] for r in C))
    src = (ROOT / "analysis" / "p1_rank_horizon.py").read_text(encoding="utf-8")
    check("R2 the repository copy imports its helper from its own folder, not from <kit>/ours",
          "sys.path.insert(0, str(Path(__file__).resolve().parent))" in src and "kt26_significance" not in src)
    check("R3 every 'after' entry is a defined run", all(a in by for r in rows for a in r["after"].split(",") if a))
    lead = by["V24_LEAD"]; outs = [o for a in lead["after"].split(",") for o in json.loads(by[a]["outputs"])]
    need = []
    for s_ in json.loads(lead["argv"])[2:]:
        need += [f"ours_results/p1n/h5_q{q}{s_}.json" for q in ("50", "60", "70", "80", "90")]
        if "h5s" not in s_:
            need += [f"ours_results/v24/fitdraws/fitdraws__h5_q{q}{s_}__assist2017__v22.npz" for q in ("50", "60", "70", "80", "90")]
    miss = [n for n in need if not any(fnmatch.fnmatch(n, o) for o in outs)]
    check("R4 the lead rule's derived inputs are outputs of the runs it waits for", not miss, f"{miss[:3]}")
    reg = "EXTRA_DS=nips_task34_rs1,nips_task34_rs2,nips_task34_rs3 ONLY_DS=nips_task34_rs{k} EXTRA_MODELS=dkt,sakt,dtransformer,qdktb,cokt " \
          "GT_SEEDS=0 RANK_REQUIRE=bestlrplus,qdkt,qdktb RANK_REQUIRE_ARMS=std,pg RANK_PAIR_CI=pg ASSERT_KEYS=1 V22_B=2000 OUT_SUFFIX=_p1x_rs{k}"
    ok5 = True
    for k in (1, 2, 3):
        env = json.loads(by[f"V24_X1_rs{k}"]["env"]); want = dict(x.split("=", 1) for x in reg.format(k=k).split())
        ok5 &= all(env.get(kk) == vv for kk, vv in want.items()) and json.loads(by[f"V24_X1_rs{k}"]["argv"])[1:] == ["70", "500"]
    env6 = json.loads(by["V24_X6"]["env"])
    ok5 &= env6.get("OUT_SUFFIX") == "_v2_h6_rt" and not any(k_ in env6 for k_ in ("RANK_PAIR_MASK", "RANK_PAIR_STRATA", "RANK_PAIR_FOLDBOOT", "SEGMENTS"))
    check("R5 X1 and X6 run lines carry the switches of Addendum v2.3 sections 3.4 and 8.4 verbatim", ok5)
    av = json.loads(by["V24_X132_SPEC"]["argv"]); reps = [av[i + 1] for i, x in enumerate(av) if x == "--replace"]
    rp = ROOT / "registration" / "v24_run_rosters.tsv"
    if rp.exists():
        allout = [o for r in rows for o in json.loads(r["outputs"])]
        orphan = []
        for r in _csv.reader(open(rp, encoding="utf-8", newline=""), delimiter="\t"):
            if len(r) > 2 and r[1] == "derived" and r[2].startswith("<kit>/"):
                pat = r[2][len("<kit>/"):].replace("<f>", "0")
                if not any(fnmatch.fnmatch(pat, o) or fnmatch.fnmatch(o, pat) for o in allout):
                    orphan.append((r[0], r[2]))
        check("R7 every derived input of a package-C roster is an output of a defined run (others are listed as selection or extra inputs)",
              not orphan, f"{orphan[:3]}")
    check("R6 section 13.2: the shadow kit replaces exactly the Best-LR+ PG test files of folds 1-4 by the refits; fold 0 stays original",
          sorted(r_.split("=")[0] for r_ in reps) == [f"ours_results/gt_bestlr/nips_task34_pg70u_question_bestlrplus_test_fold{f}.npy" for f in (1, 2, 3, 4)]
          and all("p1x/refit132/" in r_.split("=")[1] for r_ in reps) and json.loads(by["V24_X132"]["env"]).get("GT_SEEDS") == "0")


# ======================================================================= part e2e
def part_e2e():
    sys.path.insert(0, str(ROOT / "checks")); sys.path.insert(0, str(ROOT / "analysis"))
    import pandas as pd
    import fixtures_v24 as fx
    print("\n[e2e] synthetic kit and the real scripts")
    KIT, SC = WD / "kit", WD / "scripts"
    SC.mkdir()
    info = fx.make_kit(KIT, benchmarks=("assist2017",), n_learners=170, n_dev_learners=60,
                       models=("ours", "akt", "qdkt", "qdktb", "bestlrplus"), arms=("S", "G", "PG", "R"), seeds=(0, 1))
    ds = "assist2017"; PR = KIT / "ours_results"
    (KIT / "pykt-toolkit" / "data" / ds).mkdir(parents=True, exist_ok=True)
    shutil.copy(KIT / "ours_data" / ds / "train_valid_sequences_quelevel.csv", KIT / "pykt-toolkit" / "data" / ds / "train_valid_sequences_quelevel.csv")
    (KIT / "ours").mkdir()
    shutil.copy(ROOT / "analysis" / "kt_eval_common.py", KIT / "ours" / "kt26_significance.py")
    for f_ in ("kt_eval_common.py", "v24_schema.py", "params.py", "registered_params.yaml", "manifest_guard.py"):
        shutil.copy(ROOT / "analysis" / f_, SC / f_)
    shutil.copy(a.rk, SC / "rk_new.py"); shutil.copy(a.pool, SC / "h5_pool.py")
    shutil.copy(a.rk_old, SC / "rk_v22.py"); shutil.copy(a.rk_v21, SC / "rk_v21.py")
    pool_old = a.pool_old or str(WD / "h5_pool_v22.py")
    if not a.pool_old:
        (WD / "h5_pool_v22.py").write_bytes(subprocess.run(["git", "-C", str(ROOT), "show", "9de01ea:analysis/h5_pool.py"],
                                                           capture_output=True, check=True).stdout)
    shutil.copy(pool_old, SC / "h5_pool_v22.py")
    pp = PR / "gt" / "plugin_pred"
    for src, dst in (("akt", "simplekt"), ("akt", "sparsekt"), ("qdkt", "dkt"), ("qdkt", "sakt"), ("qdkt", "dtransformer")):
        for p in sorted(pp.glob(f"{ds}*_{src}_none*")):
            if "_pg" in p.name or "_r70" in p.name:
                continue
            shutil.copy(p, pp / p.name.replace(f"_{src}_none", f"_{dst}_none"))
    # qdkt: seed 0 identical to Best-LR+ under S and PG; seed 1 only under S; seed 2 only under PG (section 6.4 fixture)
    for f in range(5):
        for suf in ("", "_pg70u"):
            shutil.copy(PR / "gt_bestlr" / f"{ds}{suf}_question_bestlrplus_test_fold{f}.npy", pp / f"{ds}{suf}_qdkt_none_test_fold{f}.npy")
        (pp / f"{ds}_pg70u_qdkt_none_s1_test_fold{f}.npy").rename(pp / f"{ds}_pg70u_qdkt_none_s2_test_fold{f}.npy")
    # H5 common seeds: akt's G at q = 50 lacks seed 1 in fold 2
    (pp / f"{ds}_gt50_akt_none_s1_test_fold2.npy").unlink()
    OFF = ("EXTRA_DS", "ONLY_DS", "ASSERT_KEYS", "RANK_PAIR_CI", "RANK_PAIR_MODELS", "RANK_PAIR_MASK", "RANK_PAIR_STRATA",
           "RANK_PAIR_FOLDBOOT", "SEGMENTS", "CLOSURE_MS", "H5", "H5_ONLY", "H5_SHARED_S", "FIRST_ATTEMPT", "HORIZON_ALL", "NAN_SAFE_CI",
           "CELL_RULE", "V22_B", "EXTRA_MODELS", "GT_SEEDS", "RANK_REQUIRE", "RANK_REQUIRE_ARMS", "OUT_SUFFIX", "FREEZE_BEFORE",
           "FITDRAWS_OUT", "V24_RUN_ID", "RANK_PAIR_DIR", "RANK_PAIR_STEPS", "RANK_PAIR_XSTRATA", "RANK_PAIR_PREFIX",
           "RANK_PAIR_PREFIX_UNKNOWN", "RANK_PAIR_SEEDS", "RANK_PAIR_PUBLISHED", "V24_MANIFEST", "V24_BINDING", "V24_RUN_ID",
           "V24_SNAPSHOT", "V24_DROPPED", "V24_GUARD_REPORT", "H5_V24", "TABLE63", "H5_REF_SUFFIX", "CLOCK_EVIDENCE")
    base_env = {k: v for k, v in os.environ.items() if k not in OFF}
    B22 = str(a.B22)

    def run(script, args, env=None, ok=True):
        e = dict(base_env, **(env or {}))
        r = subprocess.run([a.py, "-I", str(SC / script), str(KIT), *args], capture_output=True, text=True, env=e, cwd=str(WD))
        if ok and r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-3000:])
        return r
    P1 = PR / "p1n"

    def take(name, new):
        p = P1 / name
        if p.exists():
            p.rename(P1 / new)
        return P1 / new
    # E1 byte identity with every v2.4 variable unset
    outs = {}
    for tag, sc in (("v21", "rk_v21.py"), ("v22", "rk_v22.py"), ("new", "rk_new.py")):
        r = run(sc, ["70", "100"], {"OUT_SUFFIX": "_off"}); outs[tag] = (r.stdout, take("p1_rank_horizon_q70_off.json", f"off_{tag}.json").read_bytes())
    check("E1 no variable set: stdout identical to v2.1 and v2.2", outs["new"][0] == outs["v22"][0] == outs["v21"][0] and len(outs["new"][0]) > 100)
    check("E1 no variable set: JSON byte-identical to v2.1 and v2.2", outs["new"][1] == outs["v22"][1] == outs["v21"][1])
    FD = WD / "fitdraws"
    for ss, gs in (("s0", {"GT_SEEDS": "0"}), ("all", {})):
        for q in ("50", "60", "70", "80", "90"):
            env = dict(gs, H5_ONLY="1", V22_B=B22, EXTRA_MODELS="dkt,sakt,dtransformer,qdktb")
            r_old = run("rk_v22.py", [q, "100"], dict(env, OUT_SUFFIX=f"_o_{ss}"))
            r_new = run("rk_new.py", [q, "100"], dict(env, OUT_SUFFIX=f"_E_{ss}"))
            r_fd = run("rk_new.py", [q, "100"], dict(env, OUT_SUFFIX=f"_F_{ss}", FITDRAWS_OUT=str(FD)))
            r_sh = run("rk_new.py", [q, "100"], dict(env, OUT_SUFFIX=f"_S_{ss}", H5_SHARED_S="1"))
            same = (P1 / f"h5_q{q}_o_{ss}.json").read_bytes() == (P1 / f"h5_q{q}_E_{ss}.json").read_bytes() == (P1 / f"h5_q{q}_F_{ss}.json").read_bytes()
            A0, A1, A2 = (np.load(P1 / f"h5_q{q}_{t}_{ss}_boot.npz") for t in ("o", "E", "F"))
            same &= sorted(A0.files) == sorted(A1.files) == sorted(A2.files) and all(
                np.array_equal(A0[k], A1[k], equal_nan=True) and np.array_equal(A0[k], A2[k], equal_nan=True) for k in A0.files)
            check(f"E1 H5_ONLY q={q} {ss}: v2.2, v2.4 and v2.4 with FITDRAWS_OUT give the same files and stdout",
                  same and r_old.stdout == r_new.stdout == r_fd.stdout and r_sh.returncode == 0)
    ro = run("h5_pool_v22.py", ["_o_s0"]); rn = run("h5_pool.py", ["_E_s0"])
    check("E1 h5_pool.py without H5_V24: stdout and JSON byte-identical to v2.2",
          ro.stdout == rn.stdout and (P1 / "h5_pooled_o_s0.json").read_bytes() == (P1 / "h5_pooled_E_s0.json").read_bytes())
    # E3 fitdraws against an independent weighted AUC
    te = pd.read_csv(KIT / "ours_data" / ds / "test_sequences_quelevel.csv")
    ul = np.unique(te["uid"].to_numpy()); Tq = json.load(open(KIT / "pykt-toolkit" / "data" / f"{ds}_gt70" / "gt_info.json"))["T"]
    ro_, po_, yy_, it_, tt_ = fx.scored_keys(te)

    def wauc(s, y, w):
        o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
        _, start = np.unique(s, return_index=True); grp = np.repeat(np.arange(len(start)), np.diff(np.append(start, len(s))))
        wn = np.bincount(grp, w * (y == 0)); wp = np.bincount(grp, w * (y == 1)); below = np.cumsum(wn) - wn
        return float((wp * (below + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))
    A = np.load(FD / f"fitdraws__h5_q70_F_all__{ds}__v22.npz"); side = json.load(open(FD / f"fitdraws__h5_q70_F_all__{ds}__v22.json"))
    Ai = np.load(FD / f"fitdraws__h5_q70_F_all__{ds}__learner_item.npz"); si = json.load(open(FD / f"fitdraws__h5_q70_F_all__{ds}__learner_item.json"))
    W22 = np.random.default_rng([2026, 22]).multinomial(len(ul), np.full(len(ul), 1 / len(ul)), size=a.B22)
    WL = np.random.default_rng([2026, 23]).multinomial(len(ul), np.full(len(ul), 1 / len(ul)), size=a.B22)
    # item set: items of every eligible window, computed here independently
    elig_ref, items = [], set()
    uid_ev = te["uid"].to_numpy()[ro_]
    for q in ("50", "60", "70", "80", "90"):
        T_ = json.load(open(KIT / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json"))["T"]; m_ = (tt_ >= T_) & (tt_ < T_ + 7 * 86400000)
        if m_.sum() >= 2000 and len(np.unique(uid_ev[m_])) >= 50:
            elig_ref.append(q); items.update(it_[m_].tolist())
    IT = np.array(sorted(items)); WI = np.random.default_rng([2026, 22, zlib.crc32(ds.encode()), zlib.crc32(b"v24.h5.items")]).multinomial(
        len(IT), np.full(len(IT), 1 / len(IT)), size=a.B22)
    check("E3 eligible windows (2,000 / 50) and the item set rebuilt independently", si["extra"]["eligible_windows_from_test_file"] == elig_ref
          and si["extra"]["item_set"] == IT.tolist(), f"{elig_ref}")
    bad = 0
    for key in ("assist2017|akt|S|q70|f0|s1|week1", "assist2017|qdktb|G|q70|f3|s0|week1"):
        m_, arm, f = key.split("|")[1], key.split("|")[2], int(key.split("|")[4][1:])
        suf = "" if arm == "S" else "_gt70"; st = "" if key.split("|")[5] == "s0" else "_" + key.split("|")[5]
        X = np.load(pp / f"{ds}{suf}_{m_}_none{st}_test_fold{f}.npy")
        k_ = X[0].astype(np.int64) * 1000 + X[1].astype(np.int64)
        t_ = np.array([float(te["timestamps"][int(r)].split(",")[int(p)]) for r, p in zip(X[0], X[1])])
        sel = (t_ >= Tq) & (t_ < Tq + 7 * 86400000); s_, y_ = X[2][sel], X[3][sel]
        li = np.searchsorted(ul, te["uid"].to_numpy()[X[0][sel].astype(int)])
        itm = np.array([int(te["questions"][int(r)].split(",")[int(p)]) for r, p in zip(X[0][sel], X[1][sel])])
        ii = np.searchsorted(IT, itm)
        for b in (0, 7, a.B22 - 1):
            bad += abs(wauc(s_, y_, W22[b][li].astype(float)) - A[key][1 + b]) > 1e-9
            bad += abs(wauc(s_, y_, (WL[b][li] * WI[b][ii]).astype(float)) - Ai[key][1 + b]) > 1e-9
        bad += abs(wauc(s_, y_, np.ones(len(s_))) - A[key][0]) > 1e-12
        bad += side["entries"][key]["n_pos"] != int((y_ == 1).sum()) or side["entries"][key]["n_neg"] != int((y_ == 0).sum())
        _ = k_
    check("E3 fitdraws (point, W22 and learner x item draws, class counts) equal an independent recomputation", bad == 0, f"{bad}")
    # E4 h5_pool.py H5_V24 with a synthetic Table 6.3
    rows = []
    for q in ("50", "60", "70", "80", "90"):
        T_ = json.load(open(KIT / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json"))["T"]; m_ = (tt_ >= T_) & (tt_ < T_ + 7 * 86400000)
        n_, l_ = int(m_.sum()), len(np.unique(uid_ev[m_]))
        rows.append([ds, f"0.{q[0]}", "timestamps", repr(T_), "w0", "w1", str(n_), str(l_), "yes" if (n_ >= 2000 and l_ >= 50) else "no", "",
                     "", "", "probe,akt,simplekt,sparsekt,qdkt,dkt,sakt,dtransformer,qdktb,cokt,bestlrplus", ""])
    hdr = ["benchmark", "q", "clock", "T", "window_start_utc", "window_end_utc", "events", "learners", "eligible", "closure",
           "calendar_mark", "post_T_scored", "models_with_G_by_design", "note"]
    t63 = WD / "table63.tsv"; t63.write_text("\t".join(hdr) + "\n" + "".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    # registered params copy whose required AS2017 cut-offs are the synthetic eligible ones
    yp = (SC / "registered_params.yaml").read_text(encoding="utf-8")
    yp = yp.replace('h5_required_cutoffs: ["50", "70", "80"]', "h5_required_cutoffs: " + json.dumps(elig_ref))
    (SC / "registered_params.yaml").write_text(yp, encoding="utf-8")
    V24E = {"H5_V24": "1", "TABLE63": str(t63), "FITDRAWS_OUT": str(FD)}
    r = run("h5_pool.py", ["_F_s0"], dict(V24E, H5_REF_SUFFIX="_E_s0"))
    check("E4 H5_V24: Table 6.3 assertion passes, the registered run is matched, outputs written",
          r.returncode == 0 and (PR / "v24" / "records" / "h5_v24_F_s0.json").exists(), (r.stdout + r.stderr)[-500:])
    check("E4 the v2.2 pooled file is unchanged by H5_V24", (P1 / "h5_pooled_F_s0.json").read_bytes().replace(b"_F_", b"_E_") ==
          (P1 / "h5_pooled_E_s0.json").read_bytes())
    for nm, col, val in (("T", 3, repr(float(rows[2][3]) + 1)), ("events", 6, str(int(rows[2][6]) + 1)), ("eligible", 8, "no" if rows[2][8] == "yes" else "yes")):
        bad_rows = [list(x) for x in rows]; bad_rows[2][col] = val
        tb = WD / f"t63_bad_{nm}.tsv"; tb.write_text("\t".join(hdr) + "\n" + "".join("\t".join(x) + "\n" for x in bad_rows), encoding="utf-8")
        before = sorted(p.name for p in P1.iterdir())
        rb = run("h5_pool.py", ["_E_s0"], dict(V24E, TABLE63=str(tb)), ok=False)
        check(f"E4 a changed {nm} in Table 6.3 stops h5_pool.py (V24-STOP TABLE63) before anything is written",
              rb.returncode != 0 and "V24-STOP TABLE63" in rb.stderr + rb.stdout and sorted(p.name for p in P1.iterdir()) == before)
    rb = run("h5_pool.py", ["_F_all"], dict(V24E, H5_REF_SUFFIX="_E_s0"), ok=False)
    check("E4 H5_REF_SUFFIX: a run that differs from the registered one stops (V24-STOP MIXRUN)", rb.returncode != 0 and "MIXRUN" in rb.stderr + rb.stdout)
    hdr = json.load(open(PR / "v24" / "records" / "h5_v24_F_s0.json"))["header"]
    check("E4 A-R9: the records header carries table63_assertion (pass, SHA-256 of the table read) and run_e_identity (pass, five files)",
          hdr.get("table63_assertion") == {"status": "pass", "table63_sha256": hashlib.sha256(t63.read_bytes()).hexdigest()}
          and hdr.get("run_e_identity", {}).get("status") == "pass" and hdr["run_e_identity"]["ref_suffix"] == "_E_s0"
          and len(hdr["run_e_identity"]["files"]) == 5 and all(f_["npz_equal"] for f_ in hdr["run_e_identity"]["files"]))
    rec = {x["record_key"]: x for x in json.load(open(PR / "v24" / "records" / "h5_v24_F_s0.json"))["records"]}
    h5o = json.load(open(P1 / "h5_v24_F_s0.json"))
    reg = [x for x in rec.values() if x["models"] == ["akt"] and x["version"] == "registered" and x["stat_id"] == "v24.h5"][0]
    pooled = json.load(open(P1 / "h5_pooled_F_s0.json"))["benchmarks"][ds]["akt"]
    check("E4 registered pooled point and interval equal the v2.2 pooled values (eligible windows = Table 6.3)",
          reg["point"] == pooled["gap"] and reg["ci"] == pooled["gap_ci"] and reg["windows"] == elig_ref)
    mir = [x for x in rec.values() if x["models"] == ["akt"] and x["stat_id"] == "v24.reg.h5"]
    check("E4 A-R2: v24.reg.h5 mirrors the pooled gap and interval and carries the tail share",
          len(mir) == 1 and mir[0]["point"] == pooled["gap"] and mir[0]["ci"] == pooled["gap_ci"] and mir[0]["tail_share"] is not None)
    un = [x for x in rec.values() if x["models"] == ["akt"] and x["stat_id"] == "v24.h5.unread"]
    unw = [q for q in elig_ref if q != "70"]
    if un and unw:
        g_ = {q: json.load(open(P1 / f"h5_q{q}_F_s0.json"))[ds]["models"]["akt"] for q in unw}
        w_ = np.array([g_[q]["n_events"] for q in unw], float); pu = float(w_ @ np.array([g_[q]["gap"] for q in unw]) / w_.sum())
    check("E4 A-R1: v24.h5.unread pools only the windows not read before registration (q = 0.7 removed)",
          len(un) == 1 and un[0]["windows"] == unw and (not unw or abs(un[0]["point"] - pu) < 1e-12))
    rm = h5o["requirement_matrix"][ds]["akt"]
    check("E4 requirement matrix: required = eligible cut-offs, complete, ineligible fits listed",
          rm["required_cut_offs"] == elig_ref and rm["complete"] and rm["roster"] and sorted(rm["ineligible_cut_offs_with_fits"]) ==
          sorted(set("50 60 70 80 90".split()) - set(elig_ref)))
    # shared folds recomputed independently for akt
    Bn = a.B22; F = np.random.default_rng([2026, 22, zlib.crc32(ds.encode()), zlib.crc32(b"v24.h5.folds")]).integers(0, 5, size=(Bn, 5))
    fds = {q: np.load(FD / f"fitdraws__h5_q{q}_F_s0__{ds}__v22.npz") for q in elig_ref}

    def reps(Aq, m, arm, q, f):
        ks = sorted(k for k in Aq.files if k.startswith(f"{ds}|{m}|{arm}|q{q}|f{f}|"))
        return np.stack([Aq[k] for k in ks])
    rS = np.random.default_rng([2026, 22] + [zlib.crc32(str(p).encode()) for p in (ds, "v24.h5.folds", "akt", "S")]).random((Bn, 5, 1))
    wv, pv, dv = [], [], []
    for q in elig_ref:
        rG = np.random.default_rng([2026, 22] + [zlib.crc32(str(p).encode()) for p in (ds, "v24.h5.folds", "akt", "G", q)]).random((Bn, 5, 1))
        S_ = {f: reps(fds[q], "akt", "S", q, f) for f in range(5)}; G_ = {f: reps(fds[q], "akt", "G", q, f) for f in range(5)}
        pv.append(100 * np.mean([S_[f][:, 0].mean() - G_[f][:, 0].mean() for f in range(5)]))
        dv.append(100 * np.array([np.mean([S_[F[b, j]][0, 1 + b] - G_[F[b, j]][0, 1 + b] for j in range(5)]) for b in range(Bn)]))
        wv.append(h5o["windows"][ds]["akt"][q]["n_events"]); _ = (rS, rG)
    wv = np.array(wv, float); pt_ref = float(wv @ np.array(pv) / wv.sum()); dr_ref = wv @ np.stack(dv) / wv.sum()
    sf = [x for x in rec.values() if x["models"] == ["akt"] and x["version"] == "shared_folds"][0]
    lo_, hi_ = np.percentile(dr_ref[~np.isnan(dr_ref)], [2.5, 97.5])
    check("E4 shared folds (GT_SEEDS=0, one replicate): point and interval recomputed", abs(sf["point"] - pt_ref) < 1e-9 and
          abs(sf["ci"][0] - lo_) < 1e-9 and abs(sf["ci"][1] - hi_) < 1e-9, f"{sf['point']} {pt_ref}")
    r = run("h5_pool.py", ["_F_all"], V24E)
    recA = json.load(open(PR / "v24" / "records" / "h5_v24_F_all.json"))["records"]
    check("E4 A-R9: without H5_REF_SUFFIX the header says run_e_identity not_run",
          json.load(open(PR / "v24" / "records" / "h5_v24_F_all.json"))["header"].get("run_e_identity") == {"status": "not_run"})
    cs = [x for x in recA if x["models"] == ["akt"] and x["version"] == "common_seed"]
    check("E4 common seeds: akt's G at q = 50 lacks seed 1 in fold 2 -> intersection {0}",
          r.returncode == 0 and cs and cs[0]["extra"].get("common_seeds") == [0], (r.stdout + r.stderr)[-400:])
    # requirement matrix fixtures: remove the fits of an ineligible cut-off; remove one fold of an eligible window
    inel = [q for q in "50 60 70 80 90".split() if q not in elig_ref]
    for q in inel:
        for p in P1.glob(f"h5_q{q}_F_s0*"):
            p.rename(p.with_name(p.name.replace("_F_s0", "_G_s0")))
        for p in FD.glob(f"fitdraws__h5_q{q}_F_s0__*"):
            p.rename(p.with_name(p.name.replace("_F_s0", "_G_s0")))
    for q in elig_ref:
        for p in list(P1.glob(f"h5_q{q}_F_s0*")) + list(FD.glob(f"fitdraws__h5_q{q}_F_s0__*")):
            shutil.copy(p, p.with_name(p.name.replace("_F_s0", "_H_s0")))
    run("h5_pool.py", ["_H_s0"], V24E)
    recH = {x["record_key"].replace("_H_", "_F_"): x for x in json.load(open(PR / "v24" / "records" / "h5_v24_H_s0.json"))["records"]}
    regH = [x for x in recH.values() if x["models"] == ["akt"] and x["version"] == "registered" and x["stat_id"] == "v24.h5"][0]
    rmH = json.load(open(P1 / "h5_v24_H_s0.json"))["requirement_matrix"][ds]["akt"]
    check("E4 removing the fits of the ineligible cut-offs leaves the pooled statistic unchanged and records the omission",
          regH["point"] == reg["point"] and regH["ci"] == reg["ci"] and rmH["complete"] and rmH["ineligible_cut_offs_with_fits"] == [])
    Jq = json.load(open(P1 / f"h5_q{elig_ref[0]}_H_s0.json")); Jq[ds]["models"]["akt"]["folds"] = [0, 1, 2, 3]
    Af = np.load(FD / f"fitdraws__h5_q{elig_ref[0]}_H_s0__{ds}__v22.npz")      # keep the fitdraws consistent with the 4-fold point
    for arm, a2 in (("S", "std"), ("G", "gt")):
        Jq[ds]["models"]["akt"]["auc"][a2] = 100 * float(np.mean([Af[k][0] for k in Af.files if k.startswith(f"{ds}|akt|{arm}|q{elig_ref[0]}|f")
                                                                   and int(k.split("|")[4][1:]) < 4]))
    json.dump(Jq, open(P1 / f"h5_q{elig_ref[0]}_H_s0.json", "w"), indent=1)
    run("h5_pool.py", ["_H_s0"], V24E)
    rmH = json.load(open(P1 / "h5_v24_H_s0.json"))["requirement_matrix"][ds]
    check("E4 one fold of an eligible window missing makes the model incomplete; the roster is the same",
          not rmH["akt"]["complete"] and rmH["akt"]["roster"] and set(rmH) == set(h5o["requirement_matrix"][ds]))
    # lead rule end to end (one benchmark)
    t63l = WD / "table63_lead.tsv"; t63l.write_text(t63.read_text(encoding="utf-8"), encoding="utf-8")
    r = run("h5_pool.py", ["--lead", "_F_s0", "_F_all", "_S_s0", "_S_all"], dict(V24E, TABLE63=str(t63l),
            CLOCK_EVIDENCE=str(ROOT / "registration" / "clock_evidence.tsv")))
    lr = json.load(open(P1 / "lead_rule_v24.json")) if r.returncode == 0 else {}
    check("E4 --lead runs on the kit and writes k/N with its range and records", r.returncode == 0 and lr.get("registered", {}).get("N") == 1,
          (r.stdout + r.stderr)[-600:])
    lrec = json.load(open(PR / "v24" / "records" / "lead_rule_v24.json"))["records"] if r.returncode == 0 else []
    check("E4 A-R3: v24.lead:median records in three versions with extra.windows_scope",
          sorted(x["version"] for x in lrec) == ["fold_paired", "registered", "shared_s"] and all(x["extra"]["windows_scope"] == "all" for x in lrec))
    # N1 (D-51): the four V24_H5 runs (s0, all and their shared-S twins) write disjoint record keys, so verdicts.py can load
    # them together; a shared-S run writes only its own version
    for sfx in ("_S_s0", "_S_all"):
        rs_ = run("h5_pool.py", [sfx], V24E)
    keys, sv = [], set()
    for sfx in ("_F_s0", "_F_all", "_S_s0", "_S_all"):
        rr = json.load(open(PR / "v24" / "records" / f"h5_v24{sfx}.json"))["records"]
        keys += [x["record_key"] for x in rr]
        sv |= {x["version"] for x in rr if sfx.startswith("_S_") and x["stat_id"].startswith("v24.h5")}
    check("E4 N1: the record keys of the four H5 runs are disjoint; the shared-S runs write only the shared_s version",
          rs_.returncode == 0 and len(keys) == len(set(keys)) and sv == {"shared_s"}, f"{len(keys) - len(set(keys))} duplicates; {sorted(sv)}")
    # E2 run-D switches
    D_ENV = {"RANK_REQUIRE": "bestlrplus,qdkt,qdktb", "RANK_REQUIRE_ARMS": "std,pg", "RANK_PAIR_CI": "pg", "RANK_PAIR_MASK": "seen10",
             "RANK_PAIR_STRATA": "1", "SEGMENTS": "closure,week1", "CLOSURE_MS": str(info["T"]["80"]), "V22_B": B22, "EXTRA_MODELS": "qdktb"}
    run("rk_v22.py", ["70", "100"], dict(D_ENV, OUT_SUFFIX="_D_old")); run("rk_new.py", ["70", "100"], dict(D_ENV, OUT_SUFFIX="_D_new"))
    check("E2 run-D switches without RANK_PAIR_FOLDBOOT: JSON byte-identical to v2.2",
          (P1 / "p1_rank_horizon_q70_D_old.json").read_bytes() == (P1 / "p1_rank_horizon_q70_D_new.json").read_bytes())
    run("rk_v22.py", ["70", "100"], dict(D_ENV, RANK_PAIR_FOLDBOOT="1", OUT_SUFFIX="_Dfb_old"))
    NEWSW = {"RANK_PAIR_FOLDBOOT": "1", "RANK_PAIR_DIR": "1", "RANK_PAIR_STEPS": "1", "RANK_PAIR_XSTRATA": "1", "RANK_PAIR_PREFIX": "1",
             "RANK_PAIR_SEEDS": "1"}
    r = run("rk_new.py", ["70", "100"], dict(D_ENV, **NEWSW, OUT_SUFFIX="_Dfb_new"))
    Jo, Jn = json.load(open(P1 / "p1_rank_horizon_q70_Dfb_old.json"))[ds], json.load(open(P1 / "p1_rank_horizon_q70_Dfb_new.json"))[ds]

    def strip(d):
        if isinstance(d, dict):
            return {k: strip(v) for k, v in d.items() if k not in ("flip_dir", "flipped_dir", "h6_rule", "pairs_flipped_dir", "d_std_tail_le0",
                                                                   "d_std_tail_ge0", "d_X_tail_le0", "d_X_tail_ge0")}
        return d
    common = {k: v for k, v in Jo.items() if k != "pair_ci_foldboot"}
    check("E2 with the v2.4 switches, everything but pair_ci_foldboot and the new keys equals v2.2",
          r.returncode == 0 and strip({k: v for k, v in Jn.items() if k in common}) == common
          and set(Jn) - set(Jo) == {"pair_steps_v24", "pair_xstrata_v24", "pair_prefix_v24", "pair_seeds_v24"}, (r.stderr or "")[-800:])
    # independent recomputation of the shared fold draw (uses the v2.2 learner draws, which are unchanged)
    W22 = np.random.default_rng([2026, 22]).multinomial(len(ul), np.full(len(ul), 1 / len(ul)), size=a.B22)
    FB = np.random.default_rng([2026, 22, zlib.crc32(ds.encode()), zlib.crc32(b"v24.h6.foldboot"), zlib.crc32(b"pg")]).integers(0, 5, size=(a.B22, 5))
    fb = Jn["pair_ci_foldboot"]["pg"]
    uid_all = te["uid"].to_numpy(); tcol = [np.array(s.split(","), float) for s in te["timestamps"]]

    def fold_draws(m, suf, f):
        vals = []
        for st in ("", "_s1", "_s2"):
            p = (PR / "gt_bestlr" / f"{ds}{suf}_question_bestlrplus_test_fold{f}.npy") if m == "bestlrplus" else pp / f"{ds}{suf}_{m}_none{st}_test_fold{f}.npy"
            if m == "bestlrplus" and st:
                continue
            if not p.exists():
                continue
            X = np.load(p); t_ = np.array([tcol[int(r_)][int(p_)] for r_, p_ in zip(X[0], X[1])]); sel = t_ >= Tq
            li = np.searchsorted(ul, uid_all[X[0][sel].astype(int)])
            vals.append([wauc(X[2][sel], X[3][sel], W22[b][li].astype(float)) for b in range(a.B22)])
        return np.mean(vals, axis=0)
    i, j = "bestlrplus", "qdktb"
    ok = True
    for suf, tag in (("", "d_std"), ("_pg70u", "d_X")):
        dd = np.stack([fold_draws(i, suf, f) - fold_draws(j, suf, f) for f in range(5)])
        vb = 100 * dd[FB, np.arange(a.B22)[:, None]].mean(1); c_ = np.percentile(vb, [2.5, 97.5])
        ok &= abs(fb["pairs"][f"{i}|{j}"][tag + "_ci"][0] - c_[0]) < 1e-9 and abs(fb["pairs"][f"{i}|{j}"][tag + "_ci"][1] - c_[1]) < 1e-9
    check("E2 RANK_PAIR_FOLDBOOT: one fold draw per benchmark shared by both arms and every model, recomputed", ok)
    pc = Jn["pair_ci"]["pg"]["pairs"]
    check("E2 RANK_PAIR_DIR: flip_dir follows section 4.5 on every written pair",
          all(e["flip_dir"] == ("S<0<X" if (e["d_std"] < 0 and e["d_std_ci"][1] < 0 and e["d_X"] > 0 and e["d_X_ci"][0] > 0) else
                                "S>0>X" if (e["d_std"] > 0 and e["d_std_ci"][0] > 0 and e["d_X"] < 0 and e["d_X_ci"][1] < 0) else None)
              for e in pc.values()))
    stp = Jn["pair_steps_v24"]["pg"]["pairs"]
    check("E2 steps through G: the two steps sum to dPG - dS within 1e-8 in every valid draw; dS and dPG equal pair_ci",
          all(e["steps_sum_within_1e-8"] for e in stp.values()) and all(abs(stp[k]["d_S"] - pc[k]["d_std"]) < 1e-9 and
                                                                         abs(stp[k]["d_X"] - pc[k]["d_X"]) < 1e-9 for k in stp))
    sd = Jn["pair_seeds_v24"]["pg"]["pairs"]["bestlrplus|qdkt"]
    check("E2 seeds: qdkt seed 0 equals Best-LR+, seed 1 only under S, seed 2 only under PG: common seeds {0}, point 0, draws 0",
          sd["common_seeds"] == [0] and sd["common_seed"]["d_std"] == 0.0 and sd["common_seed"]["d_X"] == 0.0 and
          sd["common_seed"]["d_std_ci"] == [0.0, 0.0] and sd["all_seed"]["d_std"] != 0.0 and not sd["memberships_agree"])
    pf = Jn["pair_prefix_v24"]["pg"]["pairs"]["bestlrplus|qdktb"]
    tvp = pd.read_csv(KIT / "pykt-toolkit" / "data" / f"{ds}_pg70u" / "train_valid_sequences_quelevel.csv")
    pfold = {str(u): int(f) for u, f in zip(tvp["uid"], tvp["fold"]) if int(u) >= 9000}
    Xb = np.load(PR / "gt_bestlr" / f"{ds}_question_bestlrplus_test_fold0.npy"); tb_ = np.array([tcol[int(r_)][int(p_)] for r_, p_ in zip(Xb[0], Xb[1])])
    ub = uid_all[Xb[0][tb_ >= Tq].astype(int)]
    nv = sum(1 for u in ub if pfold.get(str(u), -1) == 0)
    check("E2 prefix classes add up to the folds; the validation class of fold 0 recounted",
          pf["classes_add_up"] and pf["classes"]["valid_both"]["support"]["per_fold"]["0"]["n_events"] == nv if "0" in
          pf["classes"]["valid_both"]["support"]["per_fold"] else pf["classes"]["valid_both"]["support"]["per_fold"][0]["n_events"] == nv)
    xs = Jn["pair_xstrata_v24"]["pg"]["pairs"]["bestlrplus|qdktb"]
    tvs = pd.read_csv(KIT / "pykt-toolkit" / "data" / ds / "train_valid_sequences_quelevel.csv")
    cnt = {}
    for fo, s_ in zip(tvs["fold"], tvs["questions"]):
        if fo != 0:
            for v in s_.split(","):
                cnt[int(v)] = cnt.get(int(v), 0) + (int(v) >= 0)
    tot = sum(xs["strata"][f"S{x}|PG{y}"]["support"]["per_fold"][0 if 0 in xs["strata"]["S0|PG0"]["support"]["per_fold"] else "0"]["n_events"]
              for x in ("0", "1-9", "10+") for y in ("0", "1-9", "10+"))
    check("E2 exposure strata: the nine S x PG strata add up to the fold's post-T events", tot == int((tb_ >= Tq).sum()))
    # section 6.4 published rankings: three steps A - B (S on all events, S post-T, PG post-T)
    pt_ = WD / "published.tsv"
    pt_.write_text("paper\tvenue\tbenchmark\tmodel_A\tmodel_B\timplementation\tcomparable_scoring\toriginal_direction\tpage\tchecked_on\n"
                   "fx paper\tfx\tASSISTments 2017\tAKT\tbase qDKT\t-\t-\tA > B\t-\t-\n"
                   "fx paper\tfx\tASSISTments 2017\tAKT\tbase qDKT\t-\t-\ttie\t-\t-\n"
                   "fx paper\tfx\tEdNet\tAKT\tSAKT\t-\t-\tA > B\t-\t-\n", encoding="utf-8")
    rp = run("rk_new.py", ["70", "100"], {"RANK_PAIR_PUBLISHED": str(pt_), "EXTRA_MODELS": "qdktb", "V22_B": B22, "RANK_PAIR_CI": "pg",
                                          "OUT_SUFFIX": "_pub"})
    Jp = json.load(open(P1 / "p1_rank_horizon_q70_pub.json"))[ds] if rp.returncode == 0 else {}
    cmp_ = Jp.get("published_rankings_v24", {}).get("comparisons", [])
    pci = Jp.get("pair_ci", {}).get("pg", {}).get("pairs", {}).get("akt|qdkt", {})
    check("E2 published rankings: only the listed comparisons of this benchmark; the tie gives only the local result",
          len(cmp_) == 2 and cmp_[1]["attribution"].startswith("only the local") and "ranking" in Jp and not Jp["ranking"], (rp.stderr or "")[-600:])
    if cmp_:
        e = cmp_[0]
        Sall = []
        for f in range(5):
            v = []
            for m in ("akt", "qdkt"):
                ps = [pp / f"{ds}_{m}_none{st}_test_fold{f}.npy" for st in ("", "_s1", "_s2")]
                v.append(np.mean([wauc(np.load(x)[2], np.load(x)[3], np.ones(np.load(x).shape[1])) for x in ps if x.exists()]))
            Sall.append(v[0] - v[1])
        check("E2 published rankings: S post-T and PG post-T equal the paired H6-rule differences; all-event S recomputed; steps sum",
              abs(e["S_post"] - pci["d_std"]) < 1e-9 and abs(e["PG_post"] - pci["d_X"]) < 1e-9 and abs(e["S_all"] - 100 * np.mean(Sall)) < 1e-9
              and e["steps_sum_within_1e-8"], f"{e.get('S_all')} {100 * np.mean(Sall)}")
    # manifest guard (interface S8): reads through analysis/manifest_guard.py, bytes hashed, roles and counts checked
    import re as _re
    CA = {"": "S", "_gt70": "G", "_r70": "R", "_pg70u": "PG", "_p70": "P"}

    def role_of(rel):
        n = Path(rel).name
        m_ = _re.match(rf"{ds}(_gt\d+|_r70[bc]?|_pg70u|_p70)?_(.+?)_none(_s\d)?_test_fold(\d)\.npy$", n)
        if m_ and "plugin_pred" in rel:
            suf, model, st, f = m_.group(1) or "", m_.group(2), m_.group(3) or "", int(m_.group(4))
        else:
            m_ = _re.match(rf"{ds}(_gt\d+|_r70[bc]?|_pg70u|_p70)?_question_(.+?)_test_fold(\d)\.npy$", n)
            if not m_:
                return None
            suf, tag, st, f = m_.group(1) or "", m_.group(2), "", int(m_.group(3))
            model = {"s_full": "ours", "bestlrplus": "bestlrplus"}.get(tag, tag)
        arm = CA.get(suf) or ("G" if suf.startswith("_gt") else "R")
        return {"benchmark": ds, "model_variant": model, "canonical_arm": arm, "q": None if arm == "S" else suf[3:5] if arm == "G" else "70",
                "fold": f, "seed": int(st[2:]) if st else 0, "R_draw": suf[1:] if arm == "R" else None}
    ents = []
    for f_ in sorted(PR.rglob("*.npy")):
        rel = f_.relative_to(KIT).as_posix(); ro_ = role_of(rel)
        ents.append({"entry_id": "m:" + rel, "path": rel, "sha256": hashlib.sha256(f_.read_bytes()).hexdigest(), "role": ro_})
    man = WD / "manifest.json"; man.write_text(json.dumps({"schema": "S8/1", "entries": ents}), encoding="utf-8")
    msha = hashlib.sha256(man.read_bytes()).hexdigest()
    reads = [e["entry_id"] for e in ents if e["role"] and e["role"]["seed"] == 0 and e["role"]["model_variant"] in
             ("ours", "bestlrplus", "akt", "simplekt", "sparsekt", "qdkt") and (e["role"]["canonical_arm"] == "S" or e["role"]["q"] == "70")
             and e["role"]["canonical_arm"] in ("S", "G", "R")]

    def bind(exp):
        b_ = WD / "binding.json"; b_.write_text(json.dumps({"manifest_sha256": msha, "runs": {"G1": {"expected_entries": exp}}}), encoding="utf-8")
        return {"V24_MANIFEST": str(man), "V24_BINDING": str(b_), "V24_RUN_ID": "G1", "V24_SNAPSHOT": str(KIT)}
    H5E = {"H5_ONLY": "1", "V22_B": B22, "GT_SEEDS": "0"}
    run("rk_new.py", ["70", "100"], dict(H5E, OUT_SUFFIX="_g0"))
    rg = run("rk_new.py", ["70", "100"], dict(H5E, OUT_SUFFIX="_g1", **bind(reads)))
    check("G1 p1_rank_horizon.py through the guard: same files as without it", rg.returncode == 0 and
          (P1 / "h5_q70_g0.json").read_bytes() == (P1 / "h5_q70_g1.json").read_bytes(), (rg.stdout + rg.stderr)[-500:])
    rg = run("rk_new.py", ["70", "100"], dict(H5E, OUT_SUFFIX="_g2", **bind(reads[1:])), ok=False)
    check("G2 a file read but not bound stops the run (V24-STOP BINDING) and writes nothing",
          rg.returncode != 0 and "V24-STOP BINDING" in rg.stdout + rg.stderr and not (P1 / "h5_q70_g2.json").exists())
    extra_id = next(e["entry_id"] for e in ents if e["role"] and e["role"]["canonical_arm"] == "PG")
    rg = run("rk_new.py", ["70", "100"], dict(H5E, OUT_SUFFIX="_g3", **bind(reads + [extra_id])), ok=False)
    check("G3 a bound entry that is never read stops the run (V24-STOP COUNT) and writes nothing",
          rg.returncode != 0 and "V24-STOP COUNT" in rg.stdout + rg.stderr and not (P1 / "h5_q70_g3.json").exists())
    bad = [dict(e) for e in ents]; i0 = next(i for i, e in enumerate(bad) if e["entry_id"] == reads[0]); bad[i0]["sha256"] = "0" * 64
    man.write_text(json.dumps({"schema": "S8/1", "entries": bad}), encoding="utf-8"); msha = hashlib.sha256(man.read_bytes()).hexdigest()
    rg = run("rk_new.py", ["70", "100"], dict(H5E, OUT_SUFFIX="_g4", **bind(reads)), ok=False)
    check("G4 bytes that differ from the manifest stop the run (V24-STOP HASH)", rg.returncode != 0 and "V24-STOP HASH" in rg.stdout + rg.stderr)
    # h5_pool.py through the guard: its inputs are the derived per-cut-off files of the run
    der = []
    for q in ("50", "60", "70", "80", "90"):
        for f_ in (P1 / f"h5_q{q}_E_s0.json", P1 / f"h5_q{q}_E_s0_boot.npz"):
            if f_.exists():
                rel = f_.relative_to(KIT).as_posix(); der.append({"entry_id": "m:" + rel, "path": rel, "sha256": hashlib.sha256(f_.read_bytes()).hexdigest(), "role": None})
    man.write_text(json.dumps({"schema": "S8/1", "entries": der}), encoding="utf-8"); msha = hashlib.sha256(man.read_bytes()).hexdigest()
    (P1 / "h5_pooled_E_s0.json").rename(P1 / "h5_pooled_E_s0_unguarded.json")
    rg = run("h5_pool.py", ["_E_s0"], bind([e["entry_id"] for e in der]))
    check("G5 h5_pool.py through the guard: the pooled file is byte-identical", rg.returncode == 0 and
          (P1 / "h5_pooled_E_s0.json").read_bytes() == (P1 / "h5_pooled_E_s0_unguarded.json").read_bytes(), (rg.stdout + rg.stderr)[-400:])
    it_d = xs.get("interaction")
    check("E2 exposure interaction = change on seenS_unseenPG minus change on seen_both (when both are supported)",
          it_d is None or abs(it_d["interaction"] - (xs["strata"]["seenS_unseenPG"]["change"] - xs["strata"]["seen_both"]["change"])) < 1e-9)


if a.part in ("func", "all"):
    part_func()
    part_runs()
if a.part in ("e2e", "all"):
    part_e2e()
print(f"\n{N_OK[0]} checks passed, {len(BAD)} failed" + (f": {BAD}" if BAD else ""))
print("TEST_V24_H5_H6_PASS" if not BAD else "TEST_V24_H5_H6_FAIL")
sys.exit(1 if BAD else 0)
