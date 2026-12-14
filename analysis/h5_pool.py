"""H5 (addendum v2.2): the gap S-G in the first seven days after the cut-off, pooled over q = 0.5, 0.6, 0.7, 0.8, 0.9.

Reads ours_results/p1n/h5_q{q}{suffix}.json and h5_q{q}{suffix}_boot.npz, written by p1_rank_horizon.py with H5=1 or
H5_ONLY=1 (one run per cut-off). For each benchmark and model:
- A window (the first seven days after one cut-off) is used only if it has at least 2,000 scored events from at least
  50 test learners.
- The pooled gap is the mean of the per-window gaps S-G weighted by the number of scored events in the window.
- Its interval is the 95% percentile interval of the same weighted mean over the bootstrap draws. The draws are
  stratified by cut-off: each cut-off resamples its own training replicates. They share one learner resample: every run
  draws the learner weights from the same seed over the same test learners, and this script stops if the SHA-256 of the
  test-learner list or of the weights differs between cut-offs.
- Weights are the observed event counts of the windows and are held fixed across draws.
- The later-time part R-G, the less-data part S-R and D = (R-G) - (S-R) are pooled over q = 0.6, 0.7 and 0.8 only, where
  R exists; one draw of R enters both parts.
- Bootstrap draws that are NaN are dropped from the percentiles and counted.
- Sensitivity (addendum v2.2): runs with H5_SHARED_S=1 draw the S replicates once for every cut-off (S files do not depend
  on the cut-off); pool them under their own suffix. The script stops if the cut-offs mix runs with and without it.
A model is "complete" only if all five cut-offs have S and G files; missing cut-offs are listed, not imputed.

python -I h5_pool.py <kit> [suffix]      -> ours_results/p1n/h5_pooled{suffix}.json

Addendum v2.4 (all off by default; off = the v2.2 output, byte for byte):
- H5_V24=1 [TABLE63=<tsv>] [FITDRAWS_OUT=<dir>] [H5_REF_SUFFIX=<suffix>]: before anything is written, the windows are checked
  against Table 6.3 (stop "V24-STOP TABLE63"); then, after the v2.2 file, ours_results/p1n/h5_v24{suffix}.json (requirement
  matrix of section 4.4, per-window draw counts, dates and units) and the S4 records ours_results/v24/records/h5_v24{suffix}.json:
  per benchmark and model the registered pooled S-G with draw numbers kept, its extreme fills (section 6.3), the version
  re-normalised over two-class windows, shared folds, common seeds and shared items (learner x item), NeurIPS 2020 tasks 3-4
  over all eligible windows and over those that end before 2020-03-20. The per-fit draws come from p1_rank_horizon.py run
  with FITDRAWS_OUT (run ID h5_q<q><suffix>). H5_REF_SUFFIX names the registered run whose per-cut-off files these must equal.
  A shared-S run (H5_SHARED_S inputs) writes only its own version (shared_s, extreme fills in nan_bound_ci); the derived
  versions come from the registered runs, the common-seed version from the all-seed run only (decision log D-51).
- V24_MANIFEST [V24_BINDING, V24_RUN_ID, V24_SNAPSHOT, ...]: every input under the kit is read through
  analysis/manifest_guard.py (the bytes used are the bytes hashed) and the outputs are written after its count check.
- H5_DROP_CELLS="<benchmark>|<model>|<q>,...": a rerun after a stop caused by one cell (section 9.6) drops those cells.
- python -I h5_pool.py <kit> --lead <suffix s0> <suffix all> [<suffix s0, shared S> <suffix all, shared S>]: rule 1 of
  section 7 (lead result) -> ours_results/p1n/lead_rule_v24.json and ours_results/v24/records/lead_rule_v24.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

kit = Path(sys.argv[1]); suffix = sys.argv[2] if len(sys.argv) > 2 else ""
P = kit / "ours_results" / "p1n"
QS = ["50", "60", "70", "80", "90"]
QD = ["60", "70", "80"]


def ci(v):
    v = np.asarray(v, dtype=np.float64); ok = ~np.isnan(v)
    if not ok.any():
        return [None, None], int(len(v))
    return [float(np.percentile(v[ok], 2.5)), float(np.percentile(v[ok], 97.5))], int((~ok).sum())


def fmt(c):
    return "[nan, nan]" if c[0] is None else f"[{c[0]:+.2f}, {c[1]:+.2f}]"


# ============ addendum v2.4: functions only; nothing below runs unless H5_V24=1 or --lead is given ============
import csv  # noqa: E402
import datetime as _dt  # noqa: E402
import hashlib  # noqa: E402
import os  # noqa: E402
import zlib  # noqa: E402

HERE = Path(__file__).resolve().parent
GUARD, PENDING = None, []                       # V24_MANIFEST: every input read through the manifest guard (S8); outputs after finish()
if os.environ.get("V24_MANIFEST"):
    sys.path.insert(0, str(HERE))
    import manifest_guard  # noqa: E402
    GUARD = manifest_guard.from_env()


def g_bytes(path):
    """bytes of an input under the kit, through the guard when it is on"""
    return GUARD.read_bytes(path, None)[1] if GUARD is not None else Path(path).read_bytes()


def g_json(path):
    return json.loads(g_bytes(path)) if GUARD is not None else json.load(open(path))


def g_npz(path):
    import io
    return np.load(io.BytesIO(g_bytes(path))) if GUARD is not None else np.load(path)


def emit(fn):
    """write an output now, or after the guard's count check when the guard is on"""
    if GUARD is None:
        fn()
    else:
        PENDING.append(fn)


def flush():
    if GUARD is not None:
        GUARD.finish()
        for fn in PENDING:
            fn()


DAY = 86400000.0
CLOSURE_MS = 1584662400000.0                    # 2020-03-20 00:00 UTC (section 8.7, closure_ms)
FEASIBLE = (-100.0, 100.0)                      # lowest / highest feasible window S-G in points: in a draw with one class, every arm
                                                # is undefined together (same keys, labels and weights), so the gap can be anything
ORIGINAL4 = ("akt", "simplekt", "sparsekt", "qdkt")
NEW_MODELS = ("dkt", "sakt", "dtransformer", "qdktb", "cokt")
ORIGINAL5 = ("ours",) + ORIGINAL4
READ_BEFORE = {("assist2017", "70"): ORIGINAL5}  # section 16 (l.917): q = 0.7 first-week S-G of these five was read before registration
ALIAS = {"probe": "ours"}


def v24_stop(code, msg):
    raise SystemExit(f"V24-STOP {code}: {msg}")


def v24_libs():
    sys.path.insert(0, str(HERE))
    import params  # noqa: E402
    import v24_schema  # noqa: E402
    return params, v24_schema


def load_table63(path):
    """registration/table_6_3.tsv keyed by (benchmark, '50'..'90')"""
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            qq = str(int(round(float(r["q"]) * 100)))
            r["eligible_b"] = r["eligible"] == "yes"
            r["design"] = [ALIAS.get(m, m) for m in r["models_with_G_by_design"].split(",") if m]
            out[(r["benchmark"], qq)] = r
    return out


def before_closure(row):
    """Table 6.3 'closure' column: the window ends before 2020-03-20. checks/eligibility_table.py writes 'before 2020-03-20',
    'spans 2020-03-20' or 'from 2020-03-20' (text_rules.lead_benchmarks reads it the same way); the earlier comparison
    with the bare word 'before' matched no row, so NeurIPS 2020 tasks 3-4 had no pre-closure window (decision log D-60)"""
    return str(row.get("closure") or "").startswith("before")


def table63_path():
    """TABLE63, relative to the installed repository root when not absolute; default registration/table_6_3.tsv"""
    t = Path(os.environ.get("TABLE63") or "registration/table_6_3.tsv")
    return t if t.is_absolute() else HERE.parent / t


def fd_dir_env():
    """FITDRAWS_OUT, relative to the kit when not absolute (as p1_rank_horizon.py writes it)"""
    d = Path(os.environ.get("FITDRAWS_OUT") or "ours_results/v24/fitdraws")
    return str(d if d.is_absolute() else kit / d)


def drop_cells(J, spec=None):
    """section 9.6 (coordinator decision on C-10): when a run stops because of one cell, the launcher reruns it with that
    cell dropped. H5_DROP_CELLS="<benchmark>|<model>|<q>,..." removes those (benchmark, model, cut-off) windows from the
    per-cut-off inputs before the Table 6.3 check and the pooling; the cell is then missing under section 4.3 (missing
    window, requirement matrix incomplete) and is listed in the outputs. Every other draw is unchanged."""
    spec = os.environ.get("H5_DROP_CELLS", "") if spec is None else spec
    dropped = []
    for item in [x for x in spec.split(",") if x]:
        ds, m, q_ = item.split("|")
        if q_ in J and ds in J[q_] and m in J[q_][ds].get("models", {}):
            del J[q_][ds]["models"][m]; dropped.append(item)
    return dropped


def assert_table63(J, tab):
    """section 6.3: the windows h5_pool.py uses must equal Table 6.3 (T exactly, events, learners, eligibility); any
    difference stops before anything is written"""
    for q_, Jq in J.items():
        for ds, d in Jq.items():
            if not isinstance(d, dict):
                continue
            row = tab.get((ds, q_))
            if row is None:
                v24_stop("TABLE63", f"{ds} q={q_}: no row in Table 6.3")
            if d.get("skipped"):
                if row["window_start_utc"]:
                    v24_stop("TABLE63", f"{ds} q={q_}: skipped here but Table 6.3 has a window")
                continue
            if float(d["T"]) != float(row["T"]):
                v24_stop("TABLE63", f"{ds} q={q_}: T {d['T']!r} differs from Table 6.3 {row['T']!r}")
            for m, e in d["models"].items():
                got = (int(e["n_events"]), int(e["n_learners"]), bool(e["passes_rule"]))
                want = (int(row["events"]), int(row["learners"]), row["eligible_b"])
                if got != want:
                    v24_stop("TABLE63", f"{ds} q={q_} model {m}: window (events, learners, eligible) {got} differs from Table 6.3 {want}")


def tail_mc(v, direction=1):
    """section 6.9 (local adapter of paired_boot.tail_share / mc_flag until package B lands them): share of the valid
    draws on the far side of zero (<= 0 for a rule that needs the interval above zero), its SE and the flag"""
    v = np.asarray(v, np.float64); v = v[~np.isnan(v)]
    if not len(v):
        return None, None, None
    p = float(np.mean(v <= 0) if direction > 0 else np.mean(v >= 0)); se = float(np.sqrt(p * (1 - p) / len(v)))
    return p, se, bool(abs(p - 0.025) < 2.0 * se)


def fill_pool(vb, w, lo_hi):
    """pooled draws with each missing window value set to the given feasible value (section 6.3)"""
    return w @ np.where(np.isnan(vb), lo_hi, vb) / w.sum()


def rep_pick(rng, nrep, F):
    """within-fold replicate draw for the drawn fold slots (interface S2, replicate_pick): one rng.random((B, 5, R_max))
    call; slot (b, j) draws nrep[F[b, j]] replicates with replacement; -1 beyond"""
    B = F.shape[0]; Rm = max(nrep.values()); U = rng.random((B, F.shape[1], Rm))
    n = np.vectorize(lambda f: nrep[int(f)])(F)
    idx = np.floor(U * n[:, :, None]).astype(np.int64)
    idx[np.arange(Rm)[None, None, :] >= n[:, :, None]] = -1
    return idx


def slots(D, idx, F):
    """D: {fold: float[n_rep, 1 + B]}; value of each drawn slot = mean of its picked replicates in draw b: [B, 5]"""
    B = F.shape[0]; out = np.empty((B, F.shape[1]))
    for j in range(F.shape[1]):
        for f in np.unique(F[:, j]):
            rows = np.where(F[:, j] == f)[0]; ix = idx[rows, j, :]; ok = ix >= 0
            vals = D[int(f)][np.where(ok, ix, 0), (rows + 1)[:, None]]
            out[rows, j] = np.where(ok, vals, 0.0).sum(1) / ok.sum(1)
    return out


def fd_load(fd_dir, run_id, ds, fam):
    npz, js = Path(fd_dir) / f"fitdraws__{run_id}__{ds}__{fam}.npz", Path(fd_dir) / f"fitdraws__{run_id}__{ds}__{fam}.json"
    if not npz.exists() or not js.exists():
        return None, None
    side = g_json(js); A = g_npz(npz)
    return {k: A[k] for k in A.files}, side


def fit_reps(A, ds, m, arm, q_, seeds=None):
    """{fold: float[n_rep, 1 + B]} of one model, arm and window, replicates ordered by seed; seeds restricts them"""
    out = {}
    for k, v in A.items():
        p = k.split("|")
        if p[0] == ds and p[1] == m and p[2] == arm and p[3] == f"q{q_}" and p[6] == "week1":
            s = int(p[5][1:])
            if seeds is None or s in seeds:
                out.setdefault(int(p[4][1:]), []).append((s, v))
    return {f: np.stack([v for _, v in sorted(L, key=lambda t: t[0])]) for f, L in out.items()}


def fit_seeds(A, ds, m, arm, q_):
    return {f: sorted(int(k.split("|")[5][1:]) for k in A if k.startswith(f"{ds}|{m}|{arm}|q{q_}|f{f}|") and k.endswith("|week1"))
            for f in range(5)}


def window_fp(DS, DG, F, idxS, idxG):
    """shared-fold window S-G in points: point = mean over the five folds of (mean S - mean G) with unit weights; draws =
    mean over the drawn slots of the per-slot means of the picked replicates"""
    pt = 100 * float(np.mean([DS[f][:, 0].mean() - DG[f][:, 0].mean() for f in range(5)]))
    return pt, 100 * (slots(DS, idxS, F) - slots(DG, idxG, F)).mean(1)


def window_cs(DS, DG):
    """common-seed window S-G (points): AUC per seed, equal weights within the fold and over the folds, learner draws only"""
    v = np.mean([DS[f].mean(0) - DG[f].mean(0) for f in range(5)], axis=0)
    return 100 * float(v[0]), 100 * v[1:]


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def make_rec(S, run_id, stat_id, section, ds, windows, models, version, seed_set, point, draws, extra=None, evaluable=True,
             reason=None, folds=None, counts=None, rng=None, nan_bound=None, contrast="S-G", direction=1, B=None):
    """one S4 record (interface S4); interval of the valid draws, NaN rule of section 6.8, tail share of section 6.9"""
    if draws is None:
        c, nn, Bv = None, int(B or 0), int(B or 0)
    else:
        c_, nn = ci(draws); c = None if c_[0] is None else c_; Bv = int(len(draws))
    if point is None or (isinstance(point, float) and not np.isfinite(point)):
        point = None; evaluable = False; reason = reason or "undefined_point"
    p, se, fl = tail_mc(draws, direction) if draws is not None else (None, None, None)
    r = {"schema": "S4/1", "stat_id": stat_id, "section": section, "run_id": run_id, "benchmark": ds, "q": None,
         "windows": [str(w) for w in windows], "models": list(models), "arms": ["S", "G"], "contrast": contrast, "mask": "week1",
         "version": version, "seed_set": seed_set, "point": point if evaluable else None, "ci": c if evaluable else None,
         "ci_level": 0.95, "B": Bv, "n_valid": Bv - nn, "n_nan": nn, "nan_flag": bool(Bv > 0 and nn / Bv > 0.01),
         "nan_bound_ci": nan_bound, "tail_share": p if evaluable else None, "tail_direction": direction,
         "mc_se": se if evaluable else None, "mc_flag": fl if evaluable else None, "evaluable": bool(evaluable),
         "reason": None if evaluable else reason, "folds": list(folds or []), "counts": counts or {}, "passes_rule": None,
         "inputs": [], "rng": rng or {}, "units": "points", "extra": extra or {}}
    if not evaluable and point is not None:
        r["extra"]["point_if_defined"] = point
    r["record_key"] = S.record_key(r)
    return r


def dates_units(ds, tab):
    """section 6.3 'Dates and units', from the test file and Table 6.3 only"""
    src = kit / "ours_data" / ds / "test_sequences_quelevel.csv"
    rows = [tab[(ds, q_)] for q_ in QS if (ds, q_) in tab and tab[(ds, q_)]["window_start_utc"]]
    if not rows or not src.exists():
        return None
    import pandas as pd
    import io
    te = pd.read_csv(io.BytesIO(g_bytes(src)), usecols=["responses", "timestamps", "selectmasks"])
    keys, tim = [], []
    for r_, (rs, ts, sm) in enumerate(zip(te["responses"].astype(str), te["timestamps"].astype(str), te["selectmasks"].astype(str))):
        y = np.array(rs.split(","), np.int64); t = np.array(ts.split(","), np.float64); s = np.array(sm.split(","), np.int64)
        p = np.arange(1, len(y))[(y[:-1] != -1) & (y[1:] != -1) & (s[1:] != -1)]
        keys.append(r_ * 1000 + p); tim.append(t[p])
    keys, tim = np.concatenate(keys), np.concatenate(tim)
    Ts = {r["q"]: float(r["T"]) for r in rows}; el = [r for r in rows if r["eligible_b"]]
    inwin = np.zeros(len(keys), bool); pairs = 0
    for r in el:
        m_ = (tim >= float(r["T"])) & (tim < float(r["T"]) + 7 * DAY); inwin |= m_; pairs += int(m_.sum())
    span = (tim >= min(Ts.values())) & (tim < max(Ts.values()) + 7 * DAY)
    day = lambda t: _dt.datetime.fromtimestamp(t / 1000, _dt.timezone.utc).date().isoformat()  # noqa: E731
    return {"cut_offs": {r["q"]: r["T"] for r in rows}, "eligible_windows": [r["q"] for r in el],
            "distinct_cut_off_times": len(set(Ts.values())), "distinct_calendar_dates": len({day(t) for t in Ts.values()}),
            "event_cut_off_pairs": pairs, "distinct_scored_events_in_eligible_windows": int(inwin.sum()),
            "share_of_scoreable_events_from_earliest_T_to_latest_T_plus_7d_in_an_eligible_window":
                float(inwin.sum() / span.sum()) if span.sum() else None}


def v24_pool(J, V, suffix):
    """the v2.4 H5 output (see the module docstring); called after the v2.2 file is written"""
    prm, S = v24_libs()
    tab = load_table63(table63_path())
    prm.assert_agree("window.days", 7); prm.assert_agree("window.min_events", 2000); prm.assert_agree("window.min_learners", 50)
    prm.assert_agree("lists.h5_required_cutoffs", sorted(q_ for (d_, q_), r in tab.items() if d_ == "assist2017" and r["eligible_b"]))
    roster = prm.get("lists.h3_h4_h5_models"); h5_ds = prm.get("lists.h5_benchmark")
    fd_dir = fd_dir_env()
    run_id = f"h5_v24{suffix}"
    recs, out = [], {"suffix": suffix, "dropped_cells": DROPPED, "table63_sha256": hashlib.sha256(table63_path().read_bytes()).hexdigest(),
                     "requirement_matrix": {}, "windows": {}, "dates_and_units": {}, "fitdraws": {}}
    shared_s = any(J[q_][d].get("shared_s") for q_ in J for d in J[q_] if isinstance(J[q_][d], dict))
    base_version = "shared_s" if shared_s else "registered"
    datasets = []
    for q_ in J:
        datasets += [d for d in J[q_] if d not in datasets]
    for ds in datasets:
        qs = [q_ for q_ in QS if q_ in J and ds in J[q_] and not J[q_][ds].get("skipped")]
        if not qs:
            continue
        out["dates_and_units"][ds] = dates_units(ds, tab)
        FD = {}
        for q_ in qs:
            A, side = fd_load(fd_dir, f"h5_q{q_}{suffix}", ds, "v22"); Ai, si = fd_load(fd_dir, f"h5_q{q_}{suffix}", ds, "learner_item")
            if A is not None:
                if side["learner_resample_sha256"] != J[q_][ds]["learner_resample_sha256"] or side["B"] != J[q_][ds]["B"]:
                    v24_stop("MIXRUN", f"{ds} q={q_}: the fitdraws were not made with the learner resample of the H5 run")
                for m, e in J[q_][ds]["models"].items():
                    for arm, a2 in (("S", "std"), ("G", "gt")):
                        D = fit_reps(A, ds, m, arm, q_); pts = [D[f][:, 0] for f in e["folds"] if f in D]
                        if not pts or abs(100 * float(np.mean(np.concatenate(pts))) - e["auc"][a2]) > 1e-9:
                            v24_stop("MIXRUN", f"{ds} q={q_} {m} {arm}: the fitdraws do not rebuild the H5 run's AUC")
            FD[q_] = (A, side, Ai, si)
        isha = {FD[q_][3]["extra"]["item_draw_sha256"] for q_ in qs if FD[q_][3] is not None}
        if len(isha) > 1:
            v24_stop("MIXRUN", f"{ds}: the cut-offs carry different item draws {sorted(isha)}")
        idsha = next(iter(isha)) if isha else None
        out["fitdraws"][ds] = {q_: {"v22": FD[q_][0] is not None, "learner_item": FD[q_][2] is not None} for q_ in qs}
        elig = [q_ for q_ in QS if (ds, q_) in tab and tab[(ds, q_)]["eligible_b"]]
        sets = {"all": elig}
        if ds == "nips_task34":
            sets["before_closure"] = [q_ for q_ in elig if before_closure(tab[(ds, q_)])]
            for q_ in sets["before_closure"]:
                assert float(tab[(ds, q_)]["T"]) + 7 * DAY <= CLOSURE_MS, "Table 6.3 closure column"
        models = []
        for q_ in qs:
            models += [m for m in J[q_][ds]["models"] if m not in models]
        rm = out["requirement_matrix"][ds] = {}
        win = out["windows"][ds] = {}
        for m in models:
            req = [q_ for q_ in elig if m in tab[(ds, q_)]["design"]]
            st = {}
            for q_ in req:
                e = J[q_][ds]["models"].get(m) if q_ in J and ds in J[q_] else None
                st[q_] = "complete" if e and e["folds"] == [0, 1, 2, 3, 4] else ("missing" if not e else f"folds {e['folds']}")
            rm[m] = {"roster": bool(ds == h5_ds and m in roster), "required_cut_offs": req, "status": st,
                     "complete": all(v == "complete" for v in st.values()), "no_eligible_window": not req,
                     "ineligible_cut_offs_with_fits": [q_ for q_ in qs if q_ not in elig and m in J[q_][ds]["models"]]}
            win[m] = {}
            for q_ in qs:
                if m in J[q_][ds]["models"]:
                    vb = 100 * (V[q_][f"{ds}__{m}__std"] - V[q_][f"{ds}__{m}__gt"]); A = FD[q_][1]
                    cls = {str(f): {k_: v_ for k_, v_ in A["entries"][k].items() if k_ in ("n_pos", "n_neg")}
                           for f in range(5) for k in A["entries"] if A["entries"][k]["model"] == m and A["entries"][k]["arm"] == "G"
                           and A["entries"][k]["fold"] == f} if A else None
                    win[m][q_] = {"gap": J[q_][ds]["models"][m]["gap"], "n_events": J[q_][ds]["models"][m]["n_events"],
                                  "eligible": q_ in elig, "n_valid": int(np.sum(~np.isnan(vb))), "n_nan": int(np.sum(np.isnan(vb))),
                                  "class_counts_G_by_fold": cls}
            for sname, wset in sets.items():
                used = [q_ for q_ in wset if m in J.get(q_, {}).get(ds, {}).get("models", {})]
                missing = [q_ for q_ in req if q_ in wset and q_ not in used]
                tag = {"window_set": sname, "requirement": rm[m]}
                sid = "v24.h5" if sname == "all" else f"v24.h5:{sname}"
                ss = "s0" if suffix.endswith("_s0") else "all"
                # N1 (decision log D-51): record keys have no run ID, so the four V24_H5 runs (s0, all and their shared-S
                # twins) must not write the same key. The derived versions of section 6.3 (extreme fills, re-normalised,
                # shared folds, shared items, common seeds) are versions of the registered interval and are written by the
                # registered runs only; a shared-S run writes its own version (shared_s) with its extreme fills in
                # nan_bound_ci. The common-seed version (original four, l.311) is written by the all-seed run only, with
                # seed set 'common'; in the seed-0 run it would be the seed-0 point again under the same key.
                derived = base_version == "registered"
                common_here = derived and ss == "all" and m in ORIGINAL4
                if not used:
                    recs.append(make_rec(S, run_id, sid, "6.3", ds, wset, [m], base_version, ss,
                                         None, None, extra=tag, evaluable=False, reason="missing_window", B=J[qs[0]][ds]["B"]))
                    continue
                w = np.array([J[q_][ds]["models"][m]["n_events"] for q_ in used], np.float64)
                g = np.array([J[q_][ds]["models"][m]["gap"] for q_ in used], np.float64)
                vb = np.stack([100 * (V[q_][f"{ds}__{m}__std"] - V[q_][f"{ds}__{m}__gt"]) for q_ in used])
                pooled = w @ vb / w.sum(); single = [q_ for q_, gg in zip(used, g) if not np.isfinite(gg)]
                pt = float(w @ g / w.sum()) if not single else None
                ev, rs = (not single and not missing), ("single_class_window" if single else "missing_window" if missing else None)
                nb = None
                if np.isnan(pooled).any():
                    nb = {"low": ci(fill_pool(vb, w, FEASIBLE[0]))[0], "high": ci(fill_pool(vb, w, FEASIBLE[1]))[0]}
                ext = dict(tag, windows_used=used, missing_required=missing, single_class_windows=single,
                           per_window_valid={q_: int(np.sum(~np.isnan(v))) for q_, v in zip(used, vb)})
                recs.append(make_rec(S, run_id, sid, "6.3", ds, used, [m], base_version, ss, pt, pooled, extra=ext,
                                     evaluable=ev, reason=rs, nan_bound=nb, rng={"learner_family": "v22",
                                     "learner_resample_sha256": J[used[0]][ds]["learner_resample_sha256"]}))
                if sname == "all" and ds == h5_ds and m in roster and base_version == "registered":
                    mir = dict(recs[-1], stat_id="v24.reg.h5", extra=dict(recs[-1]["extra"], mirror_of="h5_pooled gap / gap_ci"))
                    mir["record_key"] = S.record_key(mir); recs.append(mir)          # A-R2: the H5 decision cell with its tail share
                unread = [q_ for q_ in used if m not in READ_BEFORE.get((ds, q_), ())]
                if sname == "all" and ds == h5_ds and m in ORIGINAL5:   # A-R1: section 16 unread subset
                    if unread:
                        ku = [used.index(q_) for q_ in unread]
                        recs.append(make_rec(S, run_id, "v24.h5.unread", "16", ds, unread, [m], base_version, ss,
                                             float(w[ku] @ g[ku] / w[ku].sum()) if np.all(np.isfinite(g[ku])) else None,
                                             w[ku] @ vb[ku] / w[ku].sum(), extra=dict(ext, unread_windows=unread),
                                             evaluable=not missing, reason="missing_window" if missing else "single_class_window"))
                    else:
                        recs.append(make_rec(S, run_id, "v24.h5.unread", "16", ds, [], [m], base_version, ss, None, None,
                                             extra=ext, evaluable=False, reason="not_applicable", B=J[used[0]][ds]["B"]))
                if not derived:
                    continue
                if nb is not None:
                    for ver, fv in (("extreme_low", FEASIBLE[0]), ("extreme_high", FEASIBLE[1])):
                        recs.append(make_rec(S, run_id, sid, "6.3", ds, used, [m], ver, ss, pt, fill_pool(vb, w, fv),
                                             extra=dict(ext, fill=fv), evaluable=ev, reason=rs))
                two = [k for k, q_ in enumerate(used) if np.isfinite(g[k])]          # re-normalised over two-class windows
                if two and not missing:
                    recs.append(make_rec(S, run_id, sid, "6.3", ds, [used[k] for k in two], [m], "renorm", ss,
                                         float(w[two] @ g[two] / w[two].sum()), w[two] @ vb[two] / w[two].sum(),
                                         extra=dict(ext, renormalised_over=[used[k] for k in two])))
                # shared folds, shared items (learner x item) and common seeds, from the per-fit draws
                if any(FD[q_][0] is None for q_ in used):
                    # N7 (second half, D-51): the same versions, seed sets and models as the branch with per-fit draws
                    for ver, ss_ in (("shared_folds", ss), ("shared_items", ss)) + ((("common_seed", "common"),) if common_here else ()):
                        recs.append(make_rec(S, run_id, sid, "6.3", ds, used, [m], ver, ss_, None, None, extra=ext,
                                             evaluable=False, reason="missing_cell", B=J[used[0]][ds]["B"]))
                    continue
                Bn = J[used[0]][ds]["B"]
                F = np.random.default_rng([2026, 22, zlib.crc32(ds.encode()), zlib.crc32(b"v24.h5.folds")]).integers(0, 5, size=(Bn, 5))
                rS = np.random.default_rng([2026, 22] + [zlib.crc32(str(p_).encode()) for p_ in (ds, "v24.h5.folds", m, "S")])
                for fam, ver, Ai in (("v22", "shared_folds", 0), ("learner_item", "shared_items", 2)):
                    Dw = {q_: (fit_reps(FD[q_][Ai], ds, m, "S", q_), fit_reps(FD[q_][Ai], ds, m, "G", q_)) for q_ in used}
                    if any(len(Dw[q_][0]) < 5 or len(Dw[q_][1]) < 5 for q_ in used):
                        recs.append(make_rec(S, run_id, sid, "6.3", ds, used, [m], ver, ss, None, None, extra=ext,
                                             evaluable=False, reason="missing_fold", B=Bn)); continue
                    nS = {f: Dw[used[0]][0][f].shape[0] for f in range(5)}
                    if any({f: Dw[q_][0][f].shape[0] for f in range(5)} != nS for q_ in used):
                        v24_stop("MIXRUN", f"{ds} {m}: the S replicates differ between cut-offs")
                    idxS = rep_pick(np.random.default_rng([2026, 22] + [zlib.crc32(str(p_).encode()) for p_ in (ds, "v24.h5.folds", m, "S")]), nS, F)
                    pw, dw = [], []
                    for q_ in used:
                        nG = {f: Dw[q_][1][f].shape[0] for f in range(5)}
                        idxG = rep_pick(np.random.default_rng([2026, 22] + [zlib.crc32(str(p_).encode()) for p_ in (ds, "v24.h5.folds", m, "G", q_)]), nG, F)
                        a_, b_ = window_fp(Dw[q_][0], Dw[q_][1], F, idxS, idxG); pw.append(a_); dw.append(b_)
                    pw, dw = np.array(pw), np.stack(dw)
                    rng_ = {"learner_family": "v22" if fam == "v22" else "cl_learner", "fold_stream": "v24.h5.folds",
                            "fold_draw_sha256": sha_arr(F), "rep_stream": "v24.h5.folds"}
                    if fam == "learner_item" and idsha:
                        rng_["item_draw_sha256"] = idsha
                    recs.append(make_rec(S, run_id, sid, "6.3", ds, used, [m], ver, ss,
                                         None if not np.all(np.isfinite(pw)) else float(w @ pw / w.sum()), w @ dw / w.sum(),
                                         extra=dict(ext, per_window_points=dict(zip(used, pw.tolist())),
                                                    item_set_sha256=(FD[used[0]][3] or {}).get("extra", {}).get("item_set_sha256") if fam == "learner_item" else None),
                                         folds=[0, 1, 2, 3, 4], rng=rng_, evaluable=not missing,
                                         reason="missing_window" if missing else "single_class_window"))
                if common_here:                        # common seeds: in both arms, all five folds and every used window
                    sl = [set(v) for q_ in used for arm in ("S", "G") for v in fit_seeds(FD[q_][0], ds, m, arm, q_).values()]
                    common = sorted(set.intersection(*sl)) if sl else []
                    lists = {q_: {arm: fit_seeds(FD[q_][0], ds, m, arm, q_) for arm in ("S", "G")} for q_ in used}
                    if not common:
                        recs.append(make_rec(S, run_id, sid, "6.3", ds, used, [m], "common_seed", "common", None, None,
                                             extra=dict(ext, seeds=lists), evaluable=False, reason="empty_seed_intersection", B=Bn))
                    else:
                        cw = [window_cs(fit_reps(FD[q_][0], ds, m, "S", q_, set(common)), fit_reps(FD[q_][0], ds, m, "G", q_, set(common)))
                              for q_ in used]
                        pw = np.array([c_[0] for c_ in cw]); dw = np.stack([c_[1] for c_ in cw])
                        recs.append(make_rec(S, run_id, sid, "6.3", ds, used, [m], "common_seed", "common",
                                             float(w @ pw / w.sum()) if np.all(np.isfinite(pw)) else None, w @ dw / w.sum(),
                                             extra=dict(ext, seeds=lists, common_seeds=common), folds=[0, 1, 2, 3, 4],
                                             evaluable=not missing, reason="missing_window" if missing else "single_class_window",
                                             rng={"learner_family": "v22"}))
    rf = S.records_file(run_id, recs, {"script": "h5_pool.py", "suffix": suffix, **HEADER})
    emit(lambda: S.dump_json(rf, kit / "ours_results" / "v24" / "records" / f"{run_id}.json"))
    emit(lambda: S.dump_json(out, P / f"h5_v24{suffix}.json"))
    flush()
    print(f"H5_V24_DONE ({len(recs)} records)")


def med_draws(D):
    """median over models per draw; a draw with any undefined model value is undefined (interface S2, median_over_models)"""
    D = np.asarray(D, np.float64); bad = np.isnan(D).any(0)
    return np.where(bad, np.nan, np.median(np.where(np.isnan(D), 0.0, D), axis=0))


LEAD_DEFINITIONS = {
    "votes_registered": "registered (rule 1, l.431; coordinator decision on A-13/C-7): the original, the shared-S and the fold-paired "
                        "versions all have a median of at least +1 point and a lower end above zero",
    "votes_sensitivity_original_and_fold_paired": "sensitivity: the original and the fold-paired versions only"}


LEAD_NEED = {"votes_registered": ("registered", "shared_s", "fold_paired"),
             "votes_sensitivity_original_and_fold_paired": ("registered", "fold_paired")}


def lead_votes(votes):
    """per benchmark, each reading judged on its own versions only: a reading is None (counts in u) when one of its versions
    is missing or has an undefined median or an undefined lower end (every draw NaN: an undefined estimate, l.431; the same
    reading as text_rules.lead_vote, N7 / D-55), so an undefined shared-S median leaves the sensitivity vote defined"""
    e = {}
    for key_, need in LEAD_NEED.items():
        miss = [n_ for n_ in need if n_ not in votes or votes[n_]["median"] is None
                or ("ci" in votes[n_] and (votes[n_]["ci"] or [None])[0] is None)]
        if miss:
            e[key_] = None; e[key_ + "_reason"] = f"version missing or undefined: {miss}"
            continue
        e[key_] = all(votes[n_]["votes"] for n_ in need)
        e[key_ + "_low_fill"] = all(votes[n_]["vote_low_fill"] for n_ in need)
        e[key_ + "_high_fill"] = all(votes[n_]["vote_high_fill"] for n_ in need)
        e[key_ + "_uncertain"] = e[key_ + "_low_fill"] != e[key_ + "_high_fill"]
    return e


def lead_tally(res, key, subset=None):
    """rule 1: k voting benchmarks of N; u benchmarks missing a required fit, a required version or with an undefined
    estimate (vote None) stay in N; range [k/N, (k+u)/N]; the first week leads only if N > 0 and k > N/2. Uncertain
    benchmarks (section 6.3: the vote differs between the lowest and highest fills of missing draws) are listed, with
    k_low_fill / k_high_fill counted on the same rule"""
    ds_ = [d for d in res if subset is None or d in subset]
    k = sum(1 for d in ds_ if res[d].get(key) is True); uu = sum(1 for d in ds_ if res[d].get(key) is None); n = len(ds_)
    kl = sum(1 for d in ds_ if res[d].get(key + "_low_fill") is True); kh = sum(1 for d in ds_ if res[d].get(key + "_high_fill") is True)
    return {"definition": LEAD_DEFINITIONS.get(key, key), "k": k, "N": n, "u": uu, "share": k / n if n else None,
            "range": [k / n, (k + uu) / n] if n else None, "first_week_leads": bool(n > 0 and k > n / 2),
            "uncertain_benchmarks": sorted(d for d in ds_ if res[d].get(key + "_uncertain")),
            "k_low_fill": kl, "k_high_fill": kh, "range_fills": [kl / n, kh / n] if n else None}


def lead_main(sfx):
    """Rule 1 of section 7 (lead result). sfx: suffixes of the H5 runs [s0, all] and optionally [s0 shared S, all shared S].
    Per voting benchmark: the median over the six headline models of the pooled first-week S-G, in the original version
    (and its shared-S version when given) and in the fold-paired version (one learner resample and one draw of the five
    original fold indices per benchmark, shared by every model, by S and by the G of every window; the same within-fold
    replicate draw for the same fit; seed 0 for the new models, the common seeds of S and G over the windows and folds for
    the original ones). A benchmark votes when, in every version, the median is at least +1 point and its lower end is above
    zero. Registered reading: the original, shared-S (when given) and fold-paired versions must all pass; the reading with
    the original and fold-paired versions only is reported as a sensitivity (decision log, rule 1)."""
    prm, S = v24_libs()
    tab = load_table63(table63_path()); named = prm.get("lists.headline_models"); B_ = None
    min_pts = prm.get("lead.min_points"); prm.assert_agree("lead.min_points", 1.0)
    fd_dir = fd_dir_env()
    sets = {"s0": sfx[0], "all": sfx[1]}
    if len(sfx) >= 4:
        sets.update({"s0_shared_s": sfx[2], "all_shared_s": sfx[3]})
    JJ, VV = {}, {}
    for k, s_ in sets.items():
        JJ[k], VV[k] = {}, {}
        for q_ in QS:
            f_ = P / f"h5_q{q_}{s_}.json"
            if f_.exists():
                JJ[k][q_] = g_json(f_); VV[k][q_] = g_npz(P / f"h5_q{q_}{s_}_boot.npz")
        drop_cells(JJ[k])
        assert_table63(JJ[k], tab)
    clock = {}
    ce = Path(os.environ.get("CLOCK_EVIDENCE") or "registration/clock_evidence.tsv")
    ce = ce if ce.is_absolute() else HERE.parent / ce
    with open(ce, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            clock[r["benchmark"]] = r["order_across_learners"].startswith("supported") and r["day_units"].startswith("supported") \
                and "order only" not in r["order_across_learners"]
    bench = sorted({d for (d, q_), r in tab.items() if r["eligible_b"]})
    recs, res, run_id = [], {}, "lead_rule_v24"
    jobs = []                                  # NeurIPS 2020 votes on its pre-closure windows; the all-window version is reported (6.3)
    for ds in bench:
        for scope in (("pre_closure", "all") if ds == "nips_task34" else ("all",)):
            wins = [q_ for q_ in QS if (ds, q_) in tab and tab[(ds, q_)]["eligible_b"] and all(m in tab[(ds, q_)]["design"] for m in named)
                    and (scope != "pre_closure" or before_closure(tab[(ds, q_)]))]
            key_ = ds if (scope == "pre_closure" or ds != "nips_task34") else ds + "@all_windows"
            if wins:
                jobs.append((ds, scope, wins, key_))
            elif key_ == ds and any(tab[(ds, q_)]["eligible_b"] for q_ in QS if (ds, q_) in tab):
                res[ds] = {"windows": [], "windows_scope": scope, "votes_in_rule_1": True, "status": "missing_fit", "versions": {},
                           "clock_supports_order_and_days": clock.get(ds, False),
                           "missing": [{"reason": "no eligible window has fits for all named models by design"}]}
    for ds, scope, wins, key in jobs:
        e = res[key] = {"windows": wins, "windows_scope": scope, "votes_in_rule_1": key == ds,
                        "clock_supports_order_and_days": clock.get(ds, False), "versions": {}, "missing": []}
        src = {m: ("s0" if m in NEW_MODELS else "all") for m in named}
        for m in named:
            for q_ in wins:
                d = JJ[src[m]].get(q_, {}).get(ds, {}).get("models", {}).get(m)
                if d is None or d["folds"] != [0, 1, 2, 3, 4]:
                    e["missing"].append({"model": m, "q": q_, "reason": "missing_cell" if d is None else "missing_fold"})
        if e["missing"]:
            e["status"] = "missing_fit"; continue
        w = np.array([int(tab[(ds, q_)]["events"]) for q_ in wins], np.float64)     # fixed weights: the window's scored events
        B_ = JJ["s0"][wins[0]][ds]["B"]
        vers = [("registered", "s0", "all")] + ([("shared_s", "s0_shared_s", "all_shared_s")] if "s0_shared_s" in JJ else [])
        for ver, k0, k1 in vers:
            pts, drs, lo, hi = [], [], [], []
            for m in named:
                k = k0 if src[m] == "s0" else k1
                g = np.array([JJ[k][q_][ds]["models"][m]["gap"] for q_ in wins], np.float64)
                vb = np.stack([100 * (VV[k][q_][f"{ds}__{m}__std"] - VV[k][q_][f"{ds}__{m}__gt"]) for q_ in wins])
                pts.append(float(w @ g / w.sum())); drs.append(w @ vb / w.sum())
                lo.append(fill_pool(vb, w, FEASIBLE[0])); hi.append(fill_pool(vb, w, FEASIBLE[1]))
            e["versions"][ver] = (float(np.median(pts)) if np.all(np.isfinite(pts)) else None, med_draws(drs), med_draws(lo), med_draws(hi), pts)
        # fold-paired version
        F = np.random.default_rng([2026, 22, zlib.crc32(ds.encode()), zlib.crc32(b"v24.lead")]).integers(0, 5, size=(B_, 5))
        pts, drs, lo, hi, seeds_used, bad = [], [], [], [], {}, None
        for m in named:
            k = src[m]; A = {q_: fd_load(fd_dir, f"h5_q{q_}{sets[k]}", ds, "v22")[0] for q_ in wins}
            if any(a_ is None for a_ in A.values()):
                bad = f"no fitdraws for {m}"; break
            sl = [set(v) for q_ in wins for arm in ("S", "G") for v in fit_seeds(A[q_], ds, m, arm, q_).values()]
            common = sorted(set.intersection(*sl))
            if not common:
                bad = f"empty seed intersection for {m}"; break
            seeds_used[m] = common
            DS = fit_reps(A[wins[0]], ds, m, "S", wins[0], set(common))
            idxS = rep_pick(np.random.default_rng([2026, 22] + [zlib.crc32(str(p_).encode()) for p_ in (ds, "v24.lead", m, "S")]),
                            {f: DS[f].shape[0] for f in range(5)}, F)
            pw, dw = [], []
            for q_ in wins:
                DSq, DG = fit_reps(A[q_], ds, m, "S", q_, set(common)), fit_reps(A[q_], ds, m, "G", q_, set(common))
                idxG = rep_pick(np.random.default_rng([2026, 22] + [zlib.crc32(str(p_).encode()) for p_ in (ds, "v24.lead", m, "G", q_)]),
                                {f: DG[f].shape[0] for f in range(5)}, F)
                a_, b_ = window_fp(DSq, DG, F, idxS, idxG); pw.append(a_); dw.append(b_)
            vb = np.stack(dw); pts.append(float(w @ np.array(pw) / w.sum())); drs.append(w @ vb / w.sum())
            lo.append(fill_pool(vb, w, FEASIBLE[0])); hi.append(fill_pool(vb, w, FEASIBLE[1]))
        if bad:
            e["status"] = "undefined"; e["reason"] = bad; continue
        e["versions"]["fold_paired"] = (float(np.median(pts)) if np.all(np.isfinite(pts)) else None, med_draws(drs), med_draws(lo), med_draws(hi), pts)
        e["seeds_fold_paired"] = seeds_used; e["fold_draw_sha256"] = sha_arr(F)
        votes = {}
        for ver, (pt, dr, dlo, dhi, mp) in e["versions"].items():
            c_, nn = ci(dr); clo, chi = ci(dlo)[0], ci(dhi)[0]
            vote = lambda c: bool(pt is not None and c[0] is not None and pt >= min_pts and c[0] > 0)  # noqa: E731
            votes[ver] = {"median": pt, "ci": c_, "n_nan": nn, "model_points": dict(zip(named, mp)), "votes": vote(c_),
                          "vote_low_fill": vote(clo), "vote_high_fill": vote(chi), "uncertain": vote(clo) != vote(chi)}
            nb = {"low": clo, "high": chi} if nn else None
            recs.append(make_rec(S, run_id, "v24.lead:median", "rule 1", ds, wins, named, ver, "mixed", pt, dr, nan_bound=nb,
                                 extra={"model_points": dict(zip(named, mp)), "min_points": min_pts, "windows_scope": scope,
                                        "votes_in_rule_1": key == ds},
                                 folds=[0, 1, 2, 3, 4] if ver == "fold_paired" else None,
                                 rng={"learner_family": "v22", **({"fold_stream": "v24.lead", "fold_draw_sha256": e["fold_draw_sha256"]}
                                                                  if ver == "fold_paired" else {})}))
        e["versions"] = votes
        e["status"] = "computed" if all(v["median"] is not None and v["ci"][0] is not None for v in votes.values()) else "undefined"
        e.update(lead_votes(votes))
        e["uncertain"] = any(v["uncertain"] for v in votes.values() if v["n_nan"])
    reported = {k: res.pop(k) for k in [k for k in res if "@" in k]}
    N = len(res); u = sum(1 for d in res if res[d]["status"] != "computed")
    out = {"named_list": named, "benchmarks": res, "reported_not_voting": reported, "registered": lead_tally(res, "votes_registered"),
           "sensitivity_original_and_fold_paired": lead_tally(res, "votes_sensitivity_original_and_fold_paired"),
           "clock_supported_subset": {"benchmarks": [d for d in res if res[d]["clock_supports_order_and_days"]],
                                      **lead_tally(res, "votes_registered", {d for d in res if res[d]["clock_supports_order_and_days"]})},
           "suffixes": sets, "dropped_cells": [x for x in os.environ.get("H5_DROP_CELLS", "").split(",") if x],
           "table63_sha256": hashlib.sha256(table63_path().read_bytes()).hexdigest()}
    if u == N:
        out["registered"]["note"] = "no benchmark computable"
    rf = S.records_file(run_id, recs, {"script": "h5_pool.py --lead", "suffixes": sets})
    emit(lambda: S.dump_json(rf, kit / "ours_results" / "v24" / "records" / f"{run_id}.json"))
    emit(lambda: S.dump_json(out, P / "lead_rule_v24.json"))
    flush()
    r_ = out["registered"]
    print(f"LEAD_RULE_DONE k/N = {r_['k']}/{r_['N']}, range {r_['range']}, first week leads: {r_['first_week_leads']}")


if suffix == "--lead":                         # addendum v2.4: rule 1 only; the v2.2 pooling below does not run
    lead_main(sys.argv[3:])
    sys.exit(0)
V24 = os.environ.get("H5_V24") == "1"


J, V = {}, {}
for q in QS:
    f = P / f"h5_q{q}{suffix}.json"
    if f.exists():
        J[q] = json.load(open(f)) if GUARD is None else g_json(f)
        V[q] = np.load(P / f"h5_q{q}{suffix}_boot.npz") if GUARD is None else g_npz(P / f"h5_q{q}{suffix}_boot.npz")
print(f"cut-offs found: {list(J)}")
DROPPED = drop_cells(J) if os.environ.get("H5_DROP_CELLS") else []
HEADER = {}                                    # addendum v2.4 (A-R9): results of the two checks, written into the S4 records header
if V24:                                        # addendum v2.4: Table 6.3 and the registered run, checked before anything is written
    assert_table63(J, load_table63(table63_path()))
    HEADER["table63_assertion"] = {"status": "pass", "table63_sha256": hashlib.sha256(table63_path().read_bytes()).hexdigest()}
    HEADER["run_e_identity"] = {"status": "not_run"}
    if os.environ.get("H5_REF_SUFFIX"):
        rs = os.environ["H5_REF_SUFFIX"]; idf = []
        for q in J:
            jb = g_bytes(P / f"h5_q{q}{suffix}.json")
            if jb != g_bytes(P / f"h5_q{q}{rs}.json"):
                v24_stop("MIXRUN", f"h5_q{q}{suffix}.json differs from the registered run's h5_q{q}{rs}.json")
            Rf = g_npz(P / f"h5_q{q}{rs}_boot.npz")
            if sorted(Rf.files) != sorted(V[q].files) or any(not np.array_equal(Rf[k], V[q][k], equal_nan=True) for k in Rf.files):
                v24_stop("MIXRUN", f"h5_q{q}{suffix}_boot.npz differs from the registered run's draws")
            idf.append({"q": q, "json_sha256": hashlib.sha256(jb).hexdigest(), "npz_equal": True})
        HEADER["run_e_identity"] = {"status": "pass", "ref_suffix": rs, "files": idf}

out = {"cut_offs": QS, "decomposition_cut_offs": QD, "rule": {"days": 7, "min_events": 2000, "min_learners": 50}, "benchmarks": {},
       "shared_s": sorted({J[q][d].get("shared_s", False) for q in J for d in J[q] if isinstance(J[q][d], dict)})}
datasets = []
for q in J:
    datasets += [d for d in J[q] if d not in datasets]
for ds in datasets:
    qs = [q for q in QS if q in J and ds in J[q]]
    if any(J[q][ds].get("skipped") for q in qs):
        out["benchmarks"][ds] = {"skipped": J[qs[0]][ds].get("skipped")}
        print(f"\n=== {ds}: skipped ({J[qs[0]][ds].get('skipped')})")
        continue
    for key in ("test_learners_sha256", "learner_resample_sha256", "B", "shared_s"):
        vals = {J[q][ds].get(key, False) for q in qs}
        if len(vals) != 1:
            raise SystemExit(f"{ds}: the cut-offs do not share one learner resample ({key} differs: {vals})")
    models = []
    for q in qs:
        models += [m for m in J[q][ds]["models"] if m not in models]
    res = {}
    print(f"\n=== {ds}: first 7 days after the cut-off, pooled over q (event-weighted), B={J[qs[0]][ds]['B']}")
    for m in models:
        have = [q for q in qs if m in J[q][ds]["models"]]
        W_ = {q: J[q][ds]["models"][m] for q in have}
        used = [q for q in have if W_[q]["passes_rule"]]
        e = {"cut_offs_with_files": have, "cut_offs_missing": [q for q in QS if q not in have],
             "cut_offs_below_rule": [q for q in have if q not in used], "cut_offs_used": used, "complete": len(have) == len(QS),
             "windows": {q: {"n_events": W_[q]["n_events"], "n_learners": W_[q]["n_learners"], "gap": W_[q]["gap"]} for q in have}}
        if used:
            w = np.array([W_[q]["n_events"] for q in used], dtype=np.float64)
            g = np.array([W_[q]["gap"] for q in used])
            vb = np.stack([100 * (V[q][f"{ds}__{m}__std"] - V[q][f"{ds}__{m}__gt"]) for q in used])     # [cut-offs, B]
            e["gap"] = float(w @ g / w.sum()); e["gap_ci"], e["gap_boot_nan"] = ci(w @ vb / w.sum())
            ud = [q for q in used if q in QD and "later_time" in W_[q]]
            e["decomposition_cut_offs_used"] = ud
            if ud:
                wd = np.array([W_[q]["n_events"] for q in ud], dtype=np.float64)
                lt = np.stack([100 * (V[q][f"{ds}__{m}__r"] - V[q][f"{ds}__{m}__gt"]) for q in ud])
                ld = np.stack([100 * (V[q][f"{ds}__{m}__std"] - V[q][f"{ds}__{m}__r"]) for q in ud])
                e["later_time"] = float(wd @ np.array([W_[q]["later_time"] for q in ud]) / wd.sum())
                e["less_data"] = float(wd @ np.array([W_[q]["less_data"] for q in ud]) / wd.sum())
                e["D"] = e["later_time"] - e["less_data"]
                for name, vec in (("later_time", wd @ lt / wd.sum()), ("less_data", wd @ ld / wd.sum()), ("D", wd @ (lt - ld) / wd.sum())):
                    e[name + "_ci"], e[name + "_boot_nan"] = ci(vec)
            line = f"  {m:12s} gap {e['gap']:+.2f} {fmt(e['gap_ci'])} over q {used}"
            if ud:
                line += f"; later {e['later_time']:+.2f} less {e['less_data']:+.2f} D {e['D']:+.2f} {fmt(e['D_ci'])} over q {ud}"
        else:
            line = f"  {m:12s} no window passes the rule"
        if not e["complete"]:
            line += f"  (missing cut-offs {e['cut_offs_missing']})"
        if e["cut_offs_below_rule"]:
            line += f"  (below the rule: {e['cut_offs_below_rule']})"
        print(line)
        res[m] = e
    out["benchmarks"][ds] = res
emit(lambda: json.dump(out, open(P / f"h5_pooled{suffix}.json", "w"), indent=1))
print("\nH5_POOL_DONE")
if V24:
    v24_pool(J, V, suffix)
elif GUARD is not None:
    flush()
