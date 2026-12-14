"""Input rosters of the package-B runs (gt_analyze3.py and paired_v24.py) for the binding rules of package D
(registration/v24_run_rosters.tsv rows marked owner_B; request D-28/D-30). Reads only registration/v24_runs.tsv,
registration/h3_register.tsv and analysis/registered_params.yaml; no kit file.

Rules (from files() of gt_analyze3.py and the switches of each run): the run reads, for every benchmark of
ONLY_DS/EXTRA_DS, every model (the probe and its two ablations, the four v2.1 sequence models, EXTRA_MODELS, Best-LR+
with BESTLR, the retuned models with RETUNED), every arm of ARMS (+ EXTRA_ARMS) and every seed of SEEDS (seed 0 only
with GT_SEEDS=0; the probe, its ablations and Best-LR+ are seed 0 only) whichever files exist before FREEZE_BEFORE, so
predictions are "if present"; the seed-0 files of the registered decision cells are "yes":
  H1 (new models, five main benchmarks, S and PG), H2 (nine models, Junyi 2015 and Slepemapy, S and G), H3 (the H3 roster
  with its specified R draws, S, G and R), H4 (eleven models, ASSISTments 2017 and NeurIPS 2020 tasks 3-4, S and G) and
  the headline (six models, ten benchmarks, S and G; S and PG on ASSISTments 2017),
in the runs that read them under section 9.5 (the s0 runs for the new models and Best-LR+, the all runs for the probe and
the original four; the V24_FITDRAWS runs for every one of them). Every run also reads the test file, gt_info and the G
arm's train_valid file of each benchmark (yes), and SCHOOL_MAP, CLASS_MAP and RETUNED's selection when set.
paired_v24.py reads the fitdraws files of its benchmarks (derived) and, with --kit, the test file and the S, G and PG
train_valid files (fold correspondence).

python -I checks/rosters_b.py <repo> <out.tsv>
"""
import csv
import json
import sys
from pathlib import Path

DS8 = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m"]
CROSS = {"ours": "s_full", "pop_only": "pop_only", "marginal": "marginal"}
SEQ = ["akt", "simplekt", "sparsekt", "qdkt"]
NEW = ["dkt", "sakt", "dtransformer", "qdktb", "cokt"]
ORIG = ["ours", "akt", "simplekt", "sparsekt", "qdkt"]


def _j(x):
    return x if isinstance(x, (list, dict)) or x is None else json.loads(x or "null")


def arms(q, extra):
    a = {"std": [""], "gt": [f"_gt{q}"], "r": [f"_r{q}", f"_r{q}b", f"_r{q}c"], "p": [f"_p{q}"], "pg": [f"_pg{q}"],
         "pgu": [f"_pg{q}u"], "v": [f"_v{q}f<f>"]}
    for x in [x for x in extra.split(",") if x]:
        a[x.split(":")[0]] = [x.split(":")[1].replace("{q}", q)]
    return a


def pred(ds, m, suf, st, rt_tag=False):
    if m in CROSS:
        tag = CROSS[m]
        return (f"<kit>/ours_results/strict/{ds}_question_{tag}_test_fold<f>.npy" if tag == "s_full" else
                f"<kit>/ours_results/gt/{ds}_question_{tag}_test_fold<f>.npy") if suf == "" else \
            f"<kit>/ours_results/gt/{ds}{suf}_question_{tag}_test_fold<f>.npy"
    if m == "bestlrplus":
        return f"<kit>/ours_results/gt_bestlr/{ds}{suf}_question_bestlrplus_test_fold<f>.npy"
    if rt_tag:
        return f"<kit>/ours_results/p1n/tune/plugin_pred/{ds}{suf}_{m[:-3]}_none<selected tag>{st}_test_fold<f>.npy"
    return f"<kit>/ours_results/gt/plugin_pred/{ds}{suf}_{m}_none{st}_test_fold<f>.npy"


def required_cells(params, h3):
    L = params["lists"]; req = set()          # (ds, model, arm key, suffix or None for every suffix of the arm, seed rule)
    for ds in L["main_benchmarks"]:
        for m in L["h1_models"]:
            req |= {(ds, m, "std"), (ds, m, "pgu")}
    for ds in L["h2_benchmarks"]:
        for m in L["h2_models"]:
            req |= {(ds, m, "std"), (ds, m, "gt")}
    for ds in L["h4_benchmarks"]:
        for m in L["h3_h4_h5_models"]:
            req |= {(ds, m, "std"), (ds, m, "gt")}
    for ds in L["benchmarks"]:
        for m in L["headline_models"]:
            req |= {(ds, m, "std"), (ds, m, "gt")}
    for m in L["headline_models"]:
        req.add(("assist2017", m, "pgu"))
    r_req = set()
    for m, ds, rds in h3:
        req |= {(ds, m, "std"), (ds, m, "gt")}
        r_req |= {(ds, m, rd) for rd in rds}
    return req, r_req


def roster_gt(run, params, h3):
    argv = _j(run["argv"]); env = _j(run["env"]) or {}; q = argv[1]
    ds_all = DS8 + [d for d in env.get("EXTRA_DS", "").split(",") if d]
    ds_list = [d for d in ds_all if d in env["ONLY_DS"].split(",")] if env.get("ONLY_DS") else ds_all
    models = list(CROSS) + SEQ + [m for m in env.get("EXTRA_MODELS", "").split(",") if m] + \
        (["bestlrplus"] if env.get("BESTLR") == "1" else []) + (["akt_rt", "simplekt_rt"] if env.get("RETUNED") else [])
    seeds = [""] if env.get("GT_SEEDS") == "0" else ["", "_s1", "_s2"]
    A = arms(q, env.get("EXTRA_ARMS", ""))
    req, r_req = required_cells(params, h3)
    fitdraws = "FITDRAWS_OUT" in env
    rows = []
    for ds in ds_list:
        src = "assist2009_asof" if ds == "assist2009" else ds
        rows += [("test_file", f"<kit>/ours_data/{src}/test_sequences_quelevel.csv", "yes", ""),
                 ("gt_info", f"<kit>/pykt-toolkit/data/{ds}_gt{q}/gt_info.json", "yes", "a benchmark without it is skipped"),
                 ("split_meta", f"<kit>/pykt-toolkit/data/{ds}_gt{q}/train_valid_sequences_quelevel.csv", "yes",
                  "item occurrences of the fold's G training rows (H4 mask, strata)")]
        for m in models:
            m_seeds = [""] if (m in CROSS or m == "bestlrplus") else seeds
            for a, sufs in A.items():
                for suf in sufs:
                    for st in m_seeds:
                        need = q == "70" and st == "" and ((ds, m, a) in req or (a == "r" and (ds, m, suf[1:]) in r_req))
                        if need and not fitdraws:          # the s0 runs carry the new models and Best-LR+, the all runs the rest
                            new_side = m in NEW or m == "bestlrplus"
                            need = (env.get("GT_SEEDS") == "0") == new_side
                        note = f"model {m}, arm {a}{(' ' + suf[1:]) if a == 'r' else ''}, seed {st[2:] or 0}, folds 0-4"
                        if a == "pg":
                            note += "; arm not built by the released scripts (legacy per-row PG)"
                        if m.endswith("_rt"):
                            note += "; configuration selected in selection.json"
                        rows.append(("prediction", pred(ds, m, suf, st, m.endswith("_rt")), "yes" if need else "if present", note))
    if env.get("SCHOOL_MAP"):
        rows.append(("school_map", f"<kit>/{env['SCHOOL_MAP']}", "yes", "CLUSTER_CI=school"))
    if env.get("CLASS_MAP"):
        rows.append(("class_map", f"<kit>/{env['CLASS_MAP']}", "yes", "rebuilt by analysis/make_class_map.py from the raw inputs"))
    if env.get("RETUNED"):
        rows.append(("selection", f"<kit>/{env['RETUNED']}", "yes", "configurations of the retuned runs"))
    return rows


def roster_paired(run, params):
    argv = _j(run["argv"]); L = params["lists"]
    fdir = argv[0]; stats = argv[argv.index("--stats") + 1].split(",") if "--stats" in argv else []
    rows = [("register", "repo:registration/h3_register.tsv", "yes", "H3 roster and R draws")] if "--h3-register" in argv else []
    deps = run.get("after") or []
    deps = [d for d in (deps.split(",") if isinstance(deps, str) else deps) if d]
    for dep in deps:
        ds = dep.split("_", 3)[-1] if dep.startswith("V24_FITDRAWS_CL_") else dep.split("_", 2)[-1]
        fams = ["v21"] if not dep.startswith("V24_FITDRAWS_CL_") else ["learner_item", "school"] + \
            (["class_modal", "class_actual", "class_actual_modal"] if ds == "nips_task34" and "class" in stats else [])
        for fam in fams:
            for ext in ("npz", "json"):
                rows.append(("derived", f"{fdir}/fitdraws__{dep}__{ds}__{fam}.{ext}", "yes", f"fitdraws of run {dep}"))
    if "--kit" in argv:
        for ds in L["benchmarks"]:
            src = "assist2009_asof" if ds == "assist2009" else ds
            rows += [("test_file", f"<kit>/ours_data/{src}/test_sequences_quelevel.csv", "yes", "fold correspondence (test learners)"),
                     ("split_meta", f"<kit>/ours_data/{ds}/train_valid_sequences_quelevel.csv", "if present", "S folds"),
                     ("split_meta", f"<kit>/pykt-toolkit/data/{ds}_gt70/train_valid_sequences_quelevel.csv", "if present", "G folds"),
                     ("split_meta", f"<kit>/pykt-toolkit/data/{ds}_pg70u/train_valid_sequences_quelevel.csv", "if present", "PG folds")]
    return rows


def main(repo, out):
    repo = Path(repo)
    sys.path.insert(0, str(repo / "analysis"))
    import params as PR
    params = PR.load_params(repo / "analysis" / "registered_params.yaml")
    import v24_schema as SC
    h3 = []
    with open(repo / "registration" / "h3_register.tsv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            h3.append((SC.MODEL_ALIASES.get(r["model"], r["model"]), r["benchmark"], [d for d in r["specified_R_draws"].split(",") if d]))
    runs = SC.load_runs(repo / "registration" / "v24_runs.tsv")
    owner = [r["run_id"] for r in csv.DictReader(open(repo / "registration" / "v24_run_rosters.tsv", encoding="utf-8"), delimiter="\t")
             if r["kind"] == "owner_B"]
    byid = {r["run_id"]: r for r in runs}
    lines = ["run_id\tkind\tpattern\trequired\tnote"]
    for rid in owner:
        run = byid[rid]
        rows = roster_gt(run, params, h3) if run["script"].endswith("gt_analyze3.py") else roster_paired(run, params)
        seen = set()
        for k, p, req, note in rows:
            if (k, p) in seen:
                continue
            seen.add((k, p)); lines.append("\t".join((rid, k, p, req, note)))
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(owner)} runs, {len(lines) - 1} rows")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
