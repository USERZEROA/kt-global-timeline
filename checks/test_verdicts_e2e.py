"""End-to-end fixture of the verdicts chain (round-2 independent review, items N1 and N3; decision log D-51, D-52, D-59).
Synthetic data only: no prediction, log or result file of the study is read. Registration tables (Table 6.3, the H3
register, the section 16 table, the clock evidence) are read as design metadata.

python -I checks/test_verdicts_e2e.py [--pool analysis/h5_pool.py] [--B 200] [--keep DIR]

1. Per-cut-off H5 inputs in the shapes that p1_rank_horizon.py H5_ONLY writes (h5_q<q><suffix>.json and _boot.npz) for
   every benchmark and window of Table 6.3, and per-fit draws in the shape of FITDRAWS_OUT (S3 files, families v22 and
   learner_item), for the registered suffixes of run E (_v2_h5_s0, _v2_h5_all, _v2_h5s_s0, _v2_h5s_all) and of the
   V24_H5 runs (_v24_h5_s0, _v24_h5_all, _v24_h5s_s0, _v24_h5s_all; the per-cut-off files byte-identical to run E's).
2. h5_pool.py run as the registered runs E_s0_pool, E_all_pool, V24_H5_s0, V24_H5_all, V24_H5S_s0, V24_H5S_all (H5_V24,
   TABLE63, FITDRAWS_OUT, H5_REF_SUFFIX as in registration/v24_runs.tsv) and V24_LEAD (--lead with the four suffixes).
3. paired_v24.py run as V24_PAIRED (stats h4, h3d, h1, h2, headline_sg, headline_spg, main25; the H3 register) on
   synthetic per-fit draws of the ten benchmarks.
4. Run A (ten benchmarks, s0 and all) and run D outputs in the v2.2 shapes; a manifest with every cell complete.
5. verdicts.load_inputs and build_verdicts on the configuration naming exactly these files: the run must succeed, the
   record keys of the six records files must be unique, and the expected verdicts come out (every hypothesis holds,
   title T1, rule 1 8 of 8, the H5 versions and the cell-by-cell common-seed and paired-seed versions).
6. Must-stop cases on the same files (N3): each required input left out of the configuration, and a cell that the
   manifest has complete but the run output lacks; each pair of configuration roles swapped (R3-1: s0 / all, run D / run D
   all-seed, the run E pool / the shared-S pool, lead summary / run E), a run output without its launcher sidecar, and the
   E18 records left out (R3-2). Every run output carries the header sidecar that analysis/run_registered.py writes.
With --pool pointing at the h5_pool.py of before the fix, step 5 stops with V24-STOP SCHEMA (duplicate record keys).
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import params as P          # noqa: E402
import v24_io as IO         # noqa: E402
import v24_schema as SC     # noqa: E402
import verdicts as V        # noqa: E402
import text_rules as T      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default=str(ROOT / "analysis" / "h5_pool.py"))
ap.add_argument("--B", type=int, default=200)
ap.add_argument("--keep", default=None)
a = ap.parse_args()
B = a.B
PR = P.load_params()
L = PR["lists"]
FOLDS = [0, 1, 2, 3, 4]
QS = ("50", "60", "70", "80", "90")
ORIG4 = ("akt", "simplekt", "sparsekt", "qdkt")
NEW = ("dkt", "sakt", "dtransformer", "qdktb", "cokt")
ALL_MODELS = list(L["h3_h4_h5_models"])
N_OK, FAIL = [0], []


def check(ok, name, detail=""):
    N_OK[0] += bool(ok)
    if not ok:
        FAIL.append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail and not ok else ""))


def stops(fn, code):
    try:
        fn()
    except SystemExit as e:
        return str(e).startswith(f"V24-STOP {code}")
    return False


def seeds(m, ss):
    return [0, 1] if (ss == "all" and m in ORIG4) else [0]


WD = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="v24_e2e_"))
if WD.exists():
    shutil.rmtree(WD)
K = WD / "kit"
P1, FD, FD2, REC = K / "ours_results" / "p1n", K / "ours_results" / "v24" / "fitdraws", WD / "fitdraws_paired", K / "ours_results" / "v24" / "records"
for d in (P1, FD, FD2, REC):
    d.mkdir(parents=True, exist_ok=True)
T63P = ROOT / "registration" / "table_6_3.tsv"
T63 = list(csv.DictReader(open(T63P, encoding="utf-8", newline=""), delimiter="\t"))
rows = [r for r in T63 if r["window_start_utc"]]
H5_BENCH = sorted({r["benchmark"] for r in rows if r["eligible"] == "yes"})            # the timed benchmarks with an eligible window

# ----------------------------------------------------------------------------------------------- 1. H5 inputs
rng = np.random.default_rng([2026, 12, 13])
fit = {}          # (ds, q, m, arm, f, seed) -> point AUC (fraction); draws are generated per family below
for r in rows:
    ds, q = r["benchmark"], str(int(round(float(r["q"]) * 100)))
    for i, m in enumerate([V.alias(x) for x in r["models_with_G_by_design"].split(",") if x]):
        for f in FOLDS:
            for s in (0, 1):
                base = 0.74 + 0.004 * f + 0.001 * i + 0.002 * s
                fit[(ds, q, m, "S", f, s)] = base
                fit[(ds, q, m, "G", f, s)] = base - 0.03 - 0.001 * f


def write_h5(ss, shared, tag_e, tag_v24):
    """per-cut-off JSON and draws (identical for run E and the V24_H5 run) and the per-fit draws of the V24_H5 run"""
    noise = np.random.default_rng([2026, 13, int(shared), ss == "all"])
    for q in QS:
        J, Vb = {}, {}
        for r in [x for x in rows if str(int(round(float(x["q"]) * 100))) == q]:
            ds = r["benchmark"]
            models = [V.alias(x) for x in r["models_with_G_by_design"].split(",") if x]
            d = {"T": float(r["T"]), "B": B, "learner_resample_sha256": "l" * 64, "test_learners_sha256": "t" * 64,
                 "shared_s": bool(shared), "models": {}}
            wr = {fam: IO.FitdrawsWriter(FD, f"h5_q{q}{tag_v24}", ds, fam, B, "l" * 64, "t" * 64) for fam in ("v22", "learner_item")}
            wr["learner_item"].extra = {"extra": {"item_draw_sha256": "i" * 64, "item_set_sha256": "j" * 64}}
            for m in models:
                pts = {}
                for arm in ("S", "G"):
                    pts[arm] = []
                    for f in FOLDS:
                        for s in seeds(m, ss):
                            v = fit[(ds, q, m, arm, f, s)]
                            pts[arm].append(v)
                            for fam in ("v22", "learner_item"):
                                arr = np.concatenate([[v], v + noise.normal(0, 0.003, B)])
                                wr[fam].add(m, arm, q, f, s, None, "week1", arr, {"n_events": 100, "n_pos": 60, "n_neg": 40,
                                                                                    "n_learners": 20}, f"m:{ds}/{m}/{arm}{q}/{f}", "x" * 64)
                aS, aG = 100 * float(np.mean(np.array(pts["S"]))), 100 * float(np.mean(np.array(pts["G"])))
                d["models"][m] = {"n_events": int(r["events"]), "n_learners": int(r["learners"]), "passes_rule": r["eligible"] == "yes",
                                  "folds": FOLDS, "gap": aS - aG, "auc": {"std": aS, "gt": aG}}
                Vb[f"{ds}__{m}__std"] = aS / 100 + noise.normal(0, 0.003, B)
                Vb[f"{ds}__{m}__gt"] = aG / 100 + noise.normal(0, 0.003, B)
            for w_ in wr.values():
                w_.close()
            J[ds] = d
        for tag in (tag_e, tag_v24):
            (P1 / f"h5_q{q}{tag}.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
            with open(P1 / f"h5_q{q}{tag}_boot.npz", "wb") as fh:
                np.savez(fh, **Vb)


for ss in ("s0", "all"):
    write_h5(ss, False, f"_v2_h5_{ss}", f"_v24_h5_{ss}")
    write_h5(ss, True, f"_v2_h5s_{ss}", f"_v24_h5s_{ss}")

# ----------------------------------------------------------------------------------------------- 2. h5_pool.py runs
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("V24_", "H5_", "TABLE63", "FITDRAWS_OUT", "CLOCK_EVIDENCE"))}


def pool(args, extra=None):
    r = subprocess.run([sys.executable, "-I", "-B", a.pool, str(K)] + args, env=dict(ENV, **(extra or {})), capture_output=True,
                       text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:])
    return r


V24E = {"H5_V24": "1", "TABLE63": str(T63P), "FITDRAWS_OUT": str(FD)}
ok = all(pool([f"_v2_h5_{ss}"]).returncode == 0 for ss in ("s0", "all"))
check(ok, "E_s0_pool, E_all_pool (run E pooled files) written")
for sfx, ref in (("_v24_h5_s0", "_v2_h5_s0"), ("_v24_h5_all", "_v2_h5_all"), ("_v24_h5s_s0", "_v2_h5s_s0"), ("_v24_h5s_all", "_v2_h5s_all")):
    r = pool([sfx], dict(V24E, H5_REF_SUFFIX=ref))
    check(r.returncode == 0 and (REC / f"h5_v24{sfx}.json").exists(), f"V24_H5 run {sfx}: Table 6.3 asserted, run E matched, records written",
          (r.stdout + r.stderr)[-300:])
r = pool(["--lead", "_v24_h5_s0", "_v24_h5_all", "_v24_h5s_s0", "_v24_h5s_all"], {"TABLE63": str(T63P), "FITDRAWS_OUT": str(FD)})
check(r.returncode == 0 and (REC / "lead_rule_v24.json").exists(), "V24_LEAD (--lead, four suffixes) written", (r.stdout + r.stderr)[-300:])

# ----------------------------------------------------------------------------------------------- 3. V24_PAIRED
# per-fit draws of the ten benchmarks for the registered statistics of V24_PAIRED (registration/v24_runs.tsv --stats):
# family v21 with the post, h4_10 and occurrence masks (U, D0, D100, rule 10) and the 3 x 3 exposure blocks of the post
# mask (rule 3 contribution); learner_item (main table, rule 7), school (section 6.7) and, on NeurIPS 2020 tasks 3-4, the
# class families (section 6.7). Values: S - G = 3 points (post), 2.5 (h4_10), 5 (unseen targets); S - PG = 2; R between.
CNT = {"n_events": 10, "n_pos": 5, "n_neg": 5, "n_learners": 4}
CNT_CL = dict(CNT, n_clusters=40, n_learners_without_school=0, n_events_without_school=0)


def blocks(v, a0):
    """3 x 3 exposure blocks (unseen, 1-9, >= 10) whose pairs sit in (0, 0) with AUC a0 and in (2, 2) with 2v - a0: the blocks
    rebuild the fit's AUC v exactly"""
    blk = np.zeros((B + 1, 3, 3, 2))
    blk[:, 0, 0, 1] = blk[:, 2, 2, 1] = 50.0
    blk[:, 0, 0, 0], blk[:, 2, 2, 0] = 50.0 * a0, 50.0 * (2 * v - a0)
    return blk


for i_ds, ds in enumerate(L["benchmarks"]):
    wr = IO.FitdrawsWriter(FD2, f"V24_FITDRAWS_{ds}", ds, "v21", B, "l" * 64, "t" * 64)
    fam = {k: IO.FitdrawsWriter(FD2, f"V24_FITDRAWS_CL_{ds}", ds, k, B, "l" * 64, "t" * 64)
           for k in ("learner_item", "school") + (("class_modal", "class_actual", "class_actual_modal") if ds == "nips_task34" else ())}
    for i, m in enumerate(ALL_MODELS):
        for f in FOLDS:
            for s in seeds(m, "all"):
                base = 0.76 + 0.006 * f + 0.001 * i + 0.002 * s
                vals = {("S", "post", None): base, ("G", "post", None): base - 0.03, ("PG", "post", None): base - 0.02,
                        ("S", "h4_10", None): base, ("G", "h4_10", None): base - 0.025,
                        ("S", "occ_0", None): base, ("G", "occ_0", None): base - 0.05,
                        ("S", "occ_10_99", None): base, ("G", "occ_10_99", None): base - 0.03,
                        ("S", "occ_100p", None): base, ("G", "occ_100p", None): base - 0.02}
                for rd in ("r70", "r70b", "r70c"):
                    vals[("R", "post", rd)] = vals[("R", "h4_10", rd)] = vals[("R", "occ_0", rd)] = base - 0.01
                for (arm, mk, rd), v in vals.items():
                    blk = blocks(v, v + 0.04 if arm == "S" else v - 0.06) if mk == "post" and arm in ("S", "G") else None
                    wr.add(m, arm, "70", f, s, rd, mk, np.full(B + 1, v), CNT, "", "x" * 64, blocks=blk)
                for k, w_ in fam.items():
                    cl = {("S", "post", None): base, ("G", "post", None): base - 0.03, ("PG", "post", None): base - 0.02,
                          ("R", "post", "r70"): base - 0.01, ("S", "h4_10", None): base, ("G", "h4_10", None): base - 0.025}
                    if k.startswith("class"):
                        cl.update({("S", "seg_pre", None): base, ("G", "seg_pre", None): base - 0.02,
                                   ("S", "seg_post", None): base, ("G", "seg_post", None): base - 0.04})
                    for (arm, mk, rd), v in cl.items():
                        w_.add(m, arm, "70", f, s, rd, mk, np.full(B + 1, v), CNT_CL, "", "x" * 64)
    wr.close()
    for w_ in fam.values():
        w_.close()
PAIRED_STATS = json.loads([r for r in csv.DictReader(open(ROOT / "registration" / "v24_runs.tsv", encoding="utf-8", newline=""),
                                                     delimiter="\t") if r["run_id"] == "V24_PAIRED"][0]["argv"])
PAIRED_STATS = PAIRED_STATS[PAIRED_STATS.index("--stats") + 1]
rp = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "analysis" / "paired_v24.py"), str(FD2), "V24_PAIRED", "--out",
                     str(REC / "V24_PAIRED.json"), "--h3-register", str(ROOT / "registration" / "h3_register.tsv"),
                     "--stats", PAIRED_STATS], env=ENV, capture_output=True, text=True)
check(rp.returncode == 0 and (REC / "V24_PAIRED.json").exists(),
      f"V24_PAIRED records written by paired_v24.py with the registered stats ({PAIRED_STATS})", rp.stderr[-400:])


# ----------------------------------------------------------------------------------------------- 4. run A, run D, manifest
def contrast(v, ci):
    return {"value": v, "ci": ci, "folds": FOLDS}


ra = {"s0": {ds: {} for ds in L["benchmarks"]}, "all": {ds: {} for ds in L["benchmarks"]}}
for m in L["h1_models"]:
    for ds in L["main_benchmarks"]:
        ra["s0"][ds].setdefault(m, {"contrasts": {}})["contrasts"]["std-pgu"] = contrast(2.0, [0.5, 3.5])
for ds in L["h2_benchmarks"]:
    for m in L["h2_models"]:
        ra[V.seed_set(m)][ds].setdefault(m, {"contrasts": {}})["contrasts"]["std-gt"] = contrast(3.0, [1.0, 5.0])
for m, ds, _ in [(V.alias(r["model"]), r["benchmark"], None) for r in V.read_tsv(ROOT / "registration" / "h3_register.tsv")]:
    e = ra[V.seed_set(m)][ds].setdefault(m, {"contrasts": {}})
    e["contrasts"]["std-r"] = contrast(1.0, [0.2, 1.8])
    e["contrasts"]["r-gt"] = contrast(3.0, [1.0, 5.0])
    e["decomposition"] = {"r": {"D": 2.0, "D_ci": [0.1, 3.9], "folds": FOLDS}}
for ds in L["h4_benchmarks"]:
    for m in L["h3_h4_h5_models"]:
        ra[V.seed_set(m)][ds].setdefault(m, {"contrasts": {}})["h4_seen"] = {"value": 1.0, "ci": [0.3, 1.7], "folds": FOLDS}
for ds in L["main_benchmarks"]:                   # rule 7: the 25 gaps of the main table (learner interval of run A)
    for m in L["main25_models"]:
        ra["all"][ds].setdefault(m, {"contrasts": {}})["contrasts"]["std-gt"] = contrast(3.0, [1.0, 5.0])
cfg = {"run_a": {"s0": [], "all": []}}
for ss in ("s0", "all"):
    for ds in L["benchmarks"]:
        p = K / "ours_results" / "gt" / f"gt_paired3_q70_v2_{ss}_{ds}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({ds: {"T": 1.0, "models": ra[ss][ds]}}), encoding="utf-8")
        cfg["run_a"][ss].append(str(p))
pair = {"folds": FOLDS, "d_std": -1.0, "d_std_ci": [-2.0, -0.2], "d_X": 1.0, "d_X_ci": [0.2, 2.0]}
for k in ("h6", "h6_all"):
    (P1 / f"p1_rank_horizon_q70_v2_{k}.json").write_text(json.dumps(
        {"nips_task34": {"pair_ci": {"pg": {"pairs": {"bestlrplus|qdkt": pair, "bestlrplus|qdktb": pair}}},
                         "pair_ci_foldboot": {"pg": {"pairs": {"bestlrplus|qdkt": pair, "bestlrplus|qdktb": pair}}}}}), encoding="utf-8")
ents = []
for ds in L["benchmarks"]:
    for m in ALL_MODELS:
        for arm, q, rd in [("S", None, None)] + [("G", q, None) for q in QS] + [("PG", "70", None)] + \
                          [("R", "70", x) for x in ("r70", "r70b", "r70c")]:
            for f in FOLDS:
                ents.append({"entry_id": f"m:{ds}/{m}/{arm}{q}{rd}/{f}", "kind": "prediction", "role": {
                    "benchmark": ds, "model_variant": m, "canonical_arm": arm, "q": q, "fold": f, "seed": 0, "R_draw": rd}})
(WD / "manifest.json").write_text(json.dumps({"entries": ents}), encoding="utf-8")
MSHA = V.sha256_file(WD / "manifest.json")


def sign(path, run_id):
    """the header sidecar that analysis/run_registered.py writes next to every output of a registered run (step 7);
    the fields verdicts.check_identity reads: run_id, output_sha256, manifest_sha256 (R3-1, D-61)"""
    Path(str(path) + ".header.json").write_text(json.dumps({"run_id": run_id, "output_sha256": V.sha256_file(path),
                                                             "manifest_sha256": MSHA}), encoding="utf-8")


# E18 (rule 17 exposure, R3-2): the real writer, secondary_v24.py e18_exposure, on a synthetic exposure table
E18P = K / "registration" / "e18" / "e18_exposure_records.json"
E18P.parent.mkdir(parents=True, exist_ok=True)
et = ["benchmark\tfold\tpartition\tshare_before_T\tshare_T_to_target\tshare_at_target\tshare_after_target\tn_added\tn_targets"]
et += [f"{ds}\t{f}\t{pt}\t0.6\t0.3\t0.05\t0.05\t100\t50" for ds in L["benchmarks"] for f in FOLDS for pt in ("fitting", "selection")]
(WD / "e18_table.tsv").write_text("\n".join(et) + "\n", encoding="utf-8")
r18 = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "analysis" / "secondary_v24.py"), "e18_exposure", str(WD / "e18_table.tsv"),
                      str(E18P)], env=ENV, capture_output=True, text=True)
check(r18.returncode == 0 and E18P.exists(), "E18 records written by secondary_v24.py e18_exposure", r18.stderr[-300:])
# the shared-S run E pool (ES_s0_pool): used below to check that the h5 and h5s pools cannot be swapped
check(pool(["_v2_h5s_s0"]).returncode == 0, "ES_s0_pool (shared-S run E pool) written")
for ss in ("s0", "all"):
    for i, ds in enumerate(L["benchmarks"]):
        sign(cfg["run_a"][ss][i], f"A_{ss}_{ds}")
    sign(P1 / f"h5_pooled_v2_h5_{ss}.json", f"E_{ss}_pool")
sign(P1 / "h5_pooled_v2_h5s_s0.json", "ES_s0_pool")
sign(P1 / "p1_rank_horizon_q70_v2_h6.json", "D_h6")
sign(P1 / "p1_rank_horizon_q70_v2_h6_all.json", "D_h6_all")
for f, rid in (("V24_PAIRED.json", "V24_PAIRED"), ("h5_v24_v24_h5_s0.json", "V24_H5_s0"), ("h5_v24_v24_h5_all.json", "V24_H5_all"),
               ("h5_v24_v24_h5s_s0.json", "V24_H5S_s0"), ("h5_v24_v24_h5s_all.json", "V24_H5S_all"), ("lead_rule_v24.json", "V24_LEAD")):
    sign(REC / f, rid)
sign(P1 / "lead_rule_v24.json", "V24_LEAD")
# run F (pykt_fidelity.py) in its output shape: sparseKT on NeurIPS 2020 tasks 3-4 against both section 14 references
RUNF = P1 / "pykt_fidelity.json"
RUNF.write_text(json.dumps({"margin_points": 1.5, "benchmarks": {"nips_task34": {
    "sparsekt": {"complete": True, "auc": 78.60, "reference": 79.97, "reference_source": "sparseKT arXiv 2407.17097v1"},
    "akt": {"complete": True, "auc": 80.10, "reference": 80.33, "reference_source": "pyKT Table 8"},
    "dtransformer": {"complete": True, "auc": 79.00, "reference": None}}}}), encoding="utf-8")
sign(RUNF, "F")
cfg.update({"run_e": {ss: str(P1 / f"h5_pooled_v2_h5_{ss}.json") for ss in ("s0", "all")},
            "run_d": str(P1 / "p1_rank_horizon_q70_v2_h6.json"), "run_d_all": str(P1 / "p1_rank_horizon_q70_v2_h6_all.json"),
            "records": [str(REC / f) for f in ("V24_PAIRED.json", "h5_v24_v24_h5_s0.json", "h5_v24_v24_h5_all.json",
                                               "h5_v24_v24_h5s_s0.json", "h5_v24_v24_h5s_all.json", "lead_rule_v24.json")]
            + [str(E18P)],
            "lead_rule": str(P1 / "lead_rule_v24.json"), "manifest": str(WD / "manifest.json"), "fidelity": str(RUNF),
            "h3_register": str(ROOT / "registration" / "h3_register.tsv"), "table_6_3": str(T63P),
            "read_before": str(ROOT / "registration" / "read_before_registration.tsv")})
(WD / "verdicts_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")

# ----------------------------------------------------------------------------------------------- 5. verdicts
n_recs = sum(len(json.loads(Path(f).read_text(encoding="utf-8"))["records"]) for f in cfg["records"] if Path(f).exists())
try:
    inp, meta = V.load_inputs(WD / "verdicts_config.json")
    err = ""
except SystemExit as e:
    inp, err = None, str(e)
check(inp is not None, "N1 verdicts.load_inputs loads the registered combination (V24_PAIRED, V24_H5 x 4, V24_LEAD)", err[:300])
if inp is not None:
    keys = [r["record_key"] for r in inp["records"]]
    check(len(keys) == len(set(keys)) == n_recs, f"N1 every record key unique across the seven records files ({n_recs} records)")
    h5recs = [r for r in inp["records"] if r["stat_id"] == "v24.h5" and r["benchmark"] == "assist2017"]
    cs = sorted((r["models"][0], r["run_id"], r["seed_set"]) for r in h5recs if r["version"] == "common_seed")
    check(cs == sorted((m, "h5_v24_v24_h5_all", "common") for m in ORIG4),
          "N1 common-seed version: the original four, written once, by the all-seed run, seed set 'common'", str(cs))
    bc = sorted({tuple(r["windows"]) for r in inp["records"] if r["stat_id"] == "v24.h5:before_closure" and r["benchmark"] == "nips_task34"})
    check(bc == [("50", "60", "70", "80")], "D-60 NeurIPS 2020 tasks 3-4: the pre-closure window set of Table 6.3 (q = 0.5-0.8)", str(bc))
    sv = sorted({(r["run_id"], r["version"]) for r in h5recs if r["run_id"].startswith("h5_v24_v24_h5s_")})
    check(sv == [("h5_v24_v24_h5s_all", "shared_s"), ("h5_v24_v24_h5s_s0", "shared_s")],
          "N1 the shared-S runs write only their own version (shared_s)", str(sv))
    try:
        S5 = V.build_verdicts(inp, meta)
        err = ""
    except SystemExit as e:
        S5, err = None, str(e)
    check(S5 is not None, "build_verdicts runs on the registered combination", err[:300])
    if S5 is not None:
        vv = {h: S5["hypotheses"][h]["verdict"] for h in SC.HYPOTHESES}
        check(all(v == "holds" for v in vv.values()), "every hypothesis holds on the synthetic statistics", str(vv))
        check(S5["title"]["label"] == "T1" and S5["title"]["n_pass"] == 10, "title T1, 10 of 10 benchmarks pass")
        s1 = [s for s in S5["sentences"] if s["rule"] == 1][0]
        check((s1["params"]["k"], s1["params"]["N"], s1["params"]["u"]) == (8, 8, 0) and s1["key"] == "lead_first_week"
              and "h5_pool" in s1["params"]["source"], "rule 1 from the V24_LEAD records agrees with h5_pool: 8 of 8, first-week lead")
        h5v = S5["hypotheses"]["H5"]["versions"]
        check(all(h5v.get(x) == "holds" for x in ("shared_s", "shared_folds", "renorm", "shared_items")) and "common_seed" not in h5v
              and [c["model"] for c in h5v["common_seed_cells"]] == list(ORIG4), "H5 versions from the four runs; common seeds cell by cell",
              str({k: v for k, v in h5v.items() if isinstance(v, str)}))
        h4v = S5["hypotheses"]["H4"]["versions"]
        check("paired_seed" not in h4v and len(h4v.get("paired_seed_cells", [])) == 8 and h4v.get("v2") == "holds",
              "H4: paired seeds cell by cell on the 8 cells of l.246; the Addendum v2 interval reported")
        check(not [s for s in S5["sentences"] if s["key"] == "versions_disagree"], "no version-disagreement sentence")
        keys_ = lambda r: sorted(s["key"] for s in S5["sentences"] if s["rule"] == r)       # noqa: E731
        r3 = keys_(3)
        check(r3.count("h4_d0_unseen") == 16 and r3.count("h4_d100_lower") == 16 and r3.count("h4_contribution") == 16
              and "h4_count" in r3 and ("h4_general" in r3 or "h4_named" in r3),
              "rule 3 end to end: D0, D100 and the block contribution for 8 implementations x 2 benchmarks, the count and the general/named sentence",
              str(sorted(set(r3))))
        hc = [T.render(s) for s in S5["sentences"] if s["key"] == "h4_contribution"]
        check(len(set(hc)) == 16, "rule 3: the contribution sentences of one model on the two H4 benchmarks differ (D-64)")
        check(keys_(7) == ["all_positive"], "rule 7 end to end: the 25 main-table gaps (run A, learner x item, fold-paired) all positive",
              str(keys_(7)))
        r10 = [s for s in S5["sentences"] if s["rule"] == 10]
        check(sorted(s["key"] for s in r10) == ["h3_count", "rg_unseen_cells"] and [s for s in r10 if s["key"] == "rg_unseen_cells"][0]["fired"],
              "rule 10 end to end: H3 count and the per-cell R-G unseen-minus-familiar sentence", str([s["key"] for s in r10]))
        check(keys_(8) == ["fidelity_depends", "fidelity_low", "fidelity_within", "fidelity_within"],
              "rule 8 end to end from run F: sparseKT against both section 14 references (depends), AKT within", str(keys_(8)))
        check([k for k in keys_(2) if k.startswith("headline_blr")] == ["headline_blr_directional", "headline_blr_short"],
              "rule 2, l.433: the summary with Best-LR+ on the named benchmark", str(keys_(2)))
        ex_ = [s for s in S5["sentences"] if s["key"] == "lead_first_week"]
        check(ex_ and ex_[0]["params"].get("uncertain_names") == "none", "rule 1 names the uncertain votes ('none' here)")
        ex = [s for s in S5["sentences"] if s["rule"] == 17 and s["key"] == "exposure"]
        check(len(ex) == len(L["benchmarks"]), "R3-2 rule 17: one exposure sentence per benchmark from the E18 records", str(len(ex)))
        check(len(meta.get("input_identity", [])) == 20 + 2 + 2 + 7 + 1 + 1, "R3-1 the run of every configured output is recorded in meta")

# ----------------------------------------------------------------------------------------------- 6. must stop
def cfg_stop(mut, name, code="MISSING_REQUIRED", build=False):
    c = json.loads(json.dumps(cfg))
    mut(c)
    (WD / "c2.json").write_text(json.dumps(c), encoding="utf-8")
    fn = (lambda: V.build_verdicts(*V.load_inputs(WD / "c2.json"))) if build else (lambda: V.load_inputs(WD / "c2.json"))
    check(stops(fn, code), name)


for f in cfg["records"]:
    cfg_stop(lambda c, f=f: c["records"].remove(f), f"N3 records file {Path(f).name} left out: stop")
cfg_stop(lambda c: c.pop("lead_rule"), "N3 lead_rule left out: stop")
cfg_stop(lambda c: c["run_a"]["s0"].pop(0), "N3 run A s0 of one benchmark left out: stop")
cfg_stop(lambda c: c.pop("run_d_all"), "N3 run D all-seed left out: stop")
cfg_stop(lambda c: c["run_e"].pop("all"), "N3 run E all left out: stop")
# R3-1: every pair of configuration roles swapped stops; the complete registered configuration does not (above)
for nm, mut in (("run A s0 <-> all", lambda c: c["run_a"].update(s0=c["run_a"]["all"], all=c["run_a"]["s0"])),
                ("run A of one benchmark s0 <-> all", lambda c: (c["run_a"]["s0"].__setitem__(3, cfg["run_a"]["all"][3]),
                                                                 c["run_a"]["all"].__setitem__(3, cfg["run_a"]["s0"][3]))),
                ("run E s0 <-> all", lambda c: c["run_e"].update(s0=c["run_e"]["all"], all=c["run_e"]["s0"])),
                ("run E s0 <-> shared-S pool (h5 <-> h5s)", lambda c: c["run_e"].update(s0=str(P1 / "h5_pooled_v2_h5s_s0.json"))),
                ("run D <-> run D all-seed", lambda c: c.update(run_d=c["run_d_all"], run_d_all=c["run_d"])),
                ("lead_rule <-> run E all", lambda c: c.update(lead_rule=c["run_e"]["all"]))):
    cfg_stop(mut, f"R3-1 configuration roles swapped ({nm}): stop", "SCHEMA")
hp = Path(cfg["run_d"] + ".header.json"); keep = hp.read_bytes(); hp.unlink()
cfg_stop(lambda c: None, "R3-1 run D output without its launcher sidecar: stop")
hp.write_bytes(keep)
cfg_stop(lambda c: c["records"].remove(str(E18P)), "R3-2 E18 records not configured: stop")
cfg_stop(lambda c: c.pop("fidelity"), "rule 8: run F not configured: stop")
cfg_stop(lambda c: c.update(fidelity=c["run_d"]), "rule 8: run D given as run F: stop", "SCHEMA")
p = Path(cfg["run_a"]["s0"][L["benchmarks"].index("nips_task34")])
o = json.loads(p.read_text(encoding="utf-8"))
o["nips_task34"]["models"]["dkt"]["contrasts"].pop("std-pgu")
p2 = WD / "alt" / p.relative_to(K)                     # the same registered path in another launcher view, signed as A_s0_nips_task34
p2.parent.mkdir(parents=True, exist_ok=True)
p2.write_text(json.dumps(o), encoding="utf-8")
sign(p2, "A_s0_nips_task34")
cfg_stop(lambda c: c["run_a"].__setitem__("s0", [x if x != str(p) else str(p2) for x in c["run_a"]["s0"]]),
         "N3 manifest complete, run A lacks dkt S-PG on nips_task34: build_verdicts stops", build=True)
lr = json.loads(Path(cfg["lead_rule"]).read_text(encoding="utf-8"))
lr["benchmarks"]["nips_task34"] = {"windows": [], "windows_scope": "pre_closure", "votes_in_rule_1": True, "status": "missing_fit",
                                   "versions": {}, "missing": [{"reason": "no eligible window has fits for all named models by design"}],
                                   "votes_registered": None, "votes_sensitivity_original_and_fold_paired": None}
LX = WD / "alt" / "ours_results" / "p1n" / "lead_rule_v24.json"
LX.parent.mkdir(parents=True, exist_ok=True)
LX.write_text(json.dumps(lr), encoding="utf-8")
sign(LX, "V24_LEAD")
cfg_stop(lambda c: c.update(lead_rule=str(LX)),
         "D-60 a lead summary that puts NeurIPS in u 'by design' while Table 6.3 has pre-closure windows with every named model: stop",
         build=True)

print(f"test_verdicts_e2e: {N_OK[0]} checks passed, {len(FAIL)} failed  (work dir {WD})")
if not a.keep:
    shutil.rmtree(WD, ignore_errors=True)
sys.exit(1 if FAIL else 0)
