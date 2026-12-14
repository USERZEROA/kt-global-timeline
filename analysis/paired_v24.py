"""Fold-paired statistics of Addendum v2.2 sections 6.2, 6.5 and 6.6, computed by Addendum v2.4 (items B03-B05 of the
v2.4 work plan) from the per-fit draw cache that gt_analyze3.py writes with FITDRAWS_OUT (interface S3). Writes S4
records (analysis/v24_interfaces.md) and the input of the title rule.

python -I paired_v24.py <fitdraws_dir> <run_id> --out <records.json> [--stats h4,h3d,h1,h2,headline_sg,headline_spg,main25]
       [--benchmarks a,b] [--src <source run id>] [--kit <kit>] [--h3-register registration/h3_register.tsv]
       [--headline-json <headline_sg_paired.json>] [--registered]

Definitions (line numbers of ADDENDUM_v2_2.md):
- Every statistic of one benchmark shares the learner draws W of the source run (family v21: default_rng(2026), B =
  1,000, the W of run A) and one draw of the five original fold indices per statistic, F = fold_draws(benchmark, key)
  (paired_boot.rng_shared, section 6.1), shared by every arm and model the statistic pairs. Draw b of a fit is its AUC
  under W[b] (fitdraws); within a drawn fold the replicates are averaged, resampled (registered H4) or paired by seed
  ID, as the section says; the statistic is the mean over the five drawn slots. The point is the mean over the five
  original folds of the within-fold replicate mean.
- Replicate draws: rng_stat(benchmark, key, model, arm) -> replicate_pick (one rng.random((B, 5, R_max)) call per arm
  and statistic). Paired seeds: rng_stat(benchmark, key + ".seedpair", model) -> seed_paired_pick, shared by the arms
  of that model. The same rng and the same replicate counts give the same picks, so the masks of one model (H4, U, D0,
  D100, blocks) use identical picks ("from the same paired draws", rule 3).
- Seed rules: "mixed" (decision log item 8) = seed 0 for the five new models and Best-LR+, every seed for the probe and
  the four original sequence models; "s0" = seed 0 for every model; "common" = the seeds present in every arm of the
  fold (paired by ID).
- A required fold that is missing, a missing specified R draw, an empty seed intersection or a fold whose mask has one
  class only (undefined point AUC) makes the record not evaluable (sections 4.3, 6.2, 6.5, 6.6); NaN draws follow
  section 6.8 (paired_boot.summarize).
Units: points (AUC x 100) for every estimate and interval.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_boot as PB  # noqa: E402
import v24_io as V  # noqa: E402
import v24_schema as SC  # noqa: E402
import manifest_guard  # noqa: E402
GUARD = manifest_guard.from_env()          # V24_MANIFEST unset: None, nothing changes; set: every fitdraws file via the guard

NEW = ("dkt", "sakt", "dtransformer", "qdktb", "cokt")
ORIG4 = ("akt", "simplekt", "sparsekt", "qdkt")
SINGLE = ("ours", "pop_only", "marginal", "bestlrplus")           # deterministic or seed-0-only fits
BENCHMARKS = ("assist2017", "nips_task34", "assist2009", "ednet", "algebra2005", "bridge2algebra2006", "assist2012",
              "xes3g5m", "junyi2015", "slepemapy")
MAIN = ("assist2017", "algebra2005", "assist2009", "nips_task34", "ednet")
H1_MODELS = NEW
H2_MODELS = ("ours", "akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer", "qdktb")
H2_BENCH = ("junyi2015", "slepemapy")
H4_BENCH = ("assist2017", "nips_task34")
H4_MODELS = ("ours", "akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer", "qdktb", "cokt", "bestlrplus")
import params  # noqa: E402
PUBLISHED8 = tuple(params.get("lists.published_implementations"))   # rule 3, l.136: the eight published implementations

HEADLINE = tuple(params.get("lists.headline_models"))   # l.136: the six headline models (registered_params.yaml)
MAIN25_MODELS = tuple(params.get("lists.main25_models"))           # rule 7, secondary 1 (l.736, l.443)
M_POINTS, M_SENS = 0.37, 1.0
Q = "70"


def seed_sel(model, rule):
    """'s0' or 'all' for a model under a seed rule."""
    if rule == "s0":
        return "s0"
    if rule == "mixed":
        return "s0" if (model in NEW or model == "bestlrplus") else "all"
    if rule == "all":
        return "all"
    raise ValueError(rule)


# ----------------------------------------------------------------------------------------------- fitdraws access
class Fits:
    """Index of one fitdraws file: (model, arm, mask) -> {fold: {rep_id: key}}."""

    def __init__(self, npz, js=None):
        self.arrays, self.side = V.read_fitdraws(npz, js, guard=GUARD)
        self.B = int(self.side["B"]); self.idx = {}
        for k, e in self.side["entries"].items():
            self.idx.setdefault((e["model"], e["arm"], e["mask"]), {}).setdefault(int(e["fold"]), {})[e["rep"]] = k

    def has(self, model, arm, mask):
        return (model, arm, mask) in self.idx

    def table(self, model, arm, mask, sel="all", rdraw=None):
        """{fold: [(seed, key)]} sorted by seed; sel 's0' keeps seed 0; rdraw selects one R draw."""
        out = {}
        for f, reps in self.idx.get((model, arm, mask), {}).items():
            lst = []
            for rep, key in reps.items():
                e = self.side["entries"][key]
                if rdraw is not None and e.get("rdraw") != rdraw:
                    continue
                if sel == "s0" and int(e["seed"]) != 0:
                    continue
                lst.append((int(e["seed"]), key))
            if lst:
                out[f] = sorted(lst)
        return out

    def arr(self, key):
        return self.arrays[key]

    def entry(self, key):
        return self.side["entries"][key]


def _status(tabs, n_folds=5):
    """None if every table has the five folds and every fit has a defined point, else (reason, detail)."""
    for name, t in tabs.items():
        miss = [f for f in range(n_folds) if f not in t]
        if miss:
            return "missing_fold", f"{name}: folds {miss} missing"
    return None


def _point_status(fits, tabs):
    for name, t in tabs.items():
        for f, lst in t.items():
            for s, k in lst:
                if not np.isfinite(fits.arr(k)[0]):
                    return "single_class_fold", f"{name}: fold {f} seed {s} has one class in the mask"
    return None


def _mat(fits, t, seeds=None):
    """{fold: float[n_rep, 1+B]} of a table, restricted to `seeds[fold]` in that order when given."""
    out = {}
    for f, lst in t.items():
        d = dict(lst)
        keys = [d[s] for s in seeds[f]] if seeds is not None else [k for _, k in lst]
        out[f] = np.stack([fits.arr(k) for k in keys])
    return out


def _common(*tabs, n_folds=5):
    """{fold: sorted common seed IDs} over the tables (one table may be a dict of several R draws)."""
    out = {}
    for f in range(n_folds):
        sets = [set(s for s, _ in t.get(f, [])) for t in tabs]
        out[f] = sorted(set.intersection(*sets)) if sets else []
    return out


def _counts(fits, t):
    """per-fold event counts of the first fit of each fold (the scored keys are common to the arms and replicates)"""
    c = {"n_events": {}, "n_pos": {}, "n_neg": {}, "n_learners": {}}
    for f, lst in sorted(t.items()):
        e = fits.entry(lst[0][1])
        for k in c:
            c[k][str(f)] = int(e[k])
    return c


# ----------------------------------------------------------------------------------------------- records
class Out:
    def __init__(self, run_id, fits_by_ds, family="v21", records=None):
        self.run_id = run_id; self.records = [] if records is None else records; self.fits = fits_by_ds
        self.family = family

    def rng(self, ds, F=None, key=None, rep=None, stream="v22"):
        f = self.fits[ds]; family = self.family
        r = {"learner_family": family, "learner_resample_sha256": f.side["learner_resample_sha256"],
             "stream_root": "[2026, 22]" if stream == "v22" else "[2026, 23]"}
        if F is not None:
            r["fold_stream"] = f"{key}:{stream}"; r["fold_draw_sha256"] = PB.sha256_array(F)
        if rep:
            r["rep_stream"] = rep
        if "item_draw_sha256" in f.side:
            r["item_draw_sha256"] = f.side["item_draw_sha256"]
        return r

    def add(self, stat_id, section, ds, models, arms, contrast, mask, version, seed_set, point=None, draws=None,
            kind="auc_diff", reason=None, detail=None, folds=(), seeds=None, counts=None, rng=None, extra=None,
            units="points", direction=None, q=Q):
        rec = {"schema": "S4/1", "stat_id": stat_id, "section": section, "run_id": self.run_id, "benchmark": ds,
               "q": q, "models": list(models), "arms": list(arms), "contrast": contrast, "mask": mask,
               "version": version, "seed_set": seed_set, "ci_level": 0.95, "folds": list(folds),
               "seeds": seeds, "counts": counts or {}, "inputs": [], "rng": rng or {}, "units": units, "passes_rule": None,
               "extra": extra or {}}
        if reason is None and point is not None and not np.isfinite(point):
            reason, detail = "undefined_point", "the point estimate is undefined"
        if reason is None and point is not None:
            s = PB.summarize(draws, kind, direction=direction, point=point) if draws is not None else None
            rec.update({"point": float(point), "evaluable": True, "reason": None, "reason_detail": None})
            if s is None:
                rec.update({"ci": None, "B": 0, "n_valid": 0, "n_nan": 0, "nan_flag": False, "nan_bound_ci": None,
                            "tail_share": None, "mc_se": None, "mc_flag": None})
            else:
                rec.update(s)
        else:
            rec.update({"point": None, "ci": None, "B": 0, "n_valid": 0, "n_nan": 0, "nan_flag": False,
                        "nan_bound_ci": None, "tail_share": None, "mc_se": None, "mc_flag": None,
                        "evaluable": False, "reason": reason or "other", "reason_detail": detail})
        rec["record_key"] = SC.record_key(rec)
        err = SC.validate_stat_record(rec)
        if err:
            raise ValueError(f"{rec['record_key']}: {err}")
        self.records.append(rec)
        return rec


def _seeds_used(fits, tabs, seeds=None):
    return {name: {str(f): ([int(s) for s in seeds[f]] if seeds is not None else [int(s) for s, _ in lst])
                   for f, lst in sorted(t.items())} for name, t in tabs.items()}


# ----------------------------------------------------------------------------------------------- contrasts
def contrast_fold_paired(fits, ds, model, armA, armB, mask, F, key, pairing, sel, tabA=None, tabB=None):
    """Two-arm fold-paired contrast A - B in points. pairing: 'resample' (registered H4: replicates of each arm
    resampled within the drawn fold), 'mean' (replicates averaged within the fold), 'seedpair' (common seeds of the
    fold drawn once with replacement and used by both arms), 'common_mean' (common seeds equally weighted, no
    resampling), 'common_all_folds' (seeds common to both arms in every fold, equally weighted).
    Returns dict {point, draws, reason, detail, seeds, counts, picks_rng}."""
    tA = tabA if tabA is not None else fits.table(model, armA, mask, sel)
    tB = tabB if tabB is not None else fits.table(model, armB, mask, sel)
    st = _status({armA: tA, armB: tB})
    if st:
        return {"reason": st[0], "detail": st[1]}
    st = _point_status(fits, {armA: tA, armB: tB})
    if st:
        return {"reason": st[0], "detail": st[1]}
    rep = None
    if pairing == "resample":
        XA, XB = _mat(fits, tA), _mat(fits, tB)
        rA, rB = PB.rng_stat(ds, key, model, armA), PB.rng_stat(ds, key, model, armB)
        pA = PB.replicate_pick(rA, {f: len(XA[f]) for f in XA}, F); pB = PB.replicate_pick(rB, {f: len(XB[f]) for f in XB}, F)
        seeds = _seeds_used(fits, {armA: tA, armB: tB}); rep = f"rng_stat({ds},{key},{model},<arm>)"
    elif pairing == "mean":
        XA, XB = _mat(fits, tA), _mat(fits, tB); pA = pB = None
        seeds = _seeds_used(fits, {armA: tA, armB: tB})
    else:
        if pairing == "common_all_folds":
            cs = sorted(set.intersection(*[set(s for s, _ in tA[f]) & set(s for s, _ in tB[f]) for f in range(5)]))
            com = {f: cs for f in range(5)}
        else:
            com = _common(tA, tB)
        if any(len(com[f]) == 0 for f in range(5)):
            return {"reason": "empty_seed_intersection", "detail": f"common seeds {com}"}
        XA, XB = _mat(fits, tA, com), _mat(fits, tB, com)
        seeds = _seeds_used(fits, {armA: tA, armB: tB}, com)
        if pairing == "seedpair":
            rep = f"rng_stat({ds},{key}.seedpair,{model})"
            pA = pB = PB.seed_paired_pick(PB.rng_stat(ds, key + ".seedpair", model), com, F)
        else:
            pA = pB = None
    ptA, dA = PB.fold_paired_arm(XA, F, pA); ptB, dB = PB.fold_paired_arm(XB, F, pB)
    return {"point": 100.0 * (ptA - ptB), "draws": 100.0 * (dA - dB), "reason": None, "seeds": seeds,
            "counts": _counts(fits, tA), "rep": rep, "armdraws": (ptA, dA, ptB, dB)}


def _emit(out, res, stat_id, section, ds, models, arms, contrast, mask, version, seed_set, F, key, extra=None,
          kind="auc_diff", stream="v22"):
    if res.get("reason"):
        return out.add(stat_id, section, ds, models, arms, contrast, mask, version, seed_set, reason=res["reason"],
                       detail=res.get("detail"), rng=out.rng(ds, F, key, stream=stream), extra=extra)
    return out.add(stat_id, section, ds, models, arms, contrast, mask, version, seed_set, point=res["point"],
                   draws=res["draws"], kind=kind, folds=list(range(5)), seeds=res.get("seeds"), counts=res.get("counts"),
                   rng=out.rng(ds, F, key, rep=res.get("rep"), stream=stream), extra=extra)


# ----------------------------------------------------------------------------------------------- section 6.2, rule 3
def stat_h4(out, fits, ds, models=H4_MODELS):
    B = fits.B; key = "v24.h4"
    F = PB.fold_draws(ds, key, B); F23 = PB.fold_draws_v23(ds, B)
    joint = {}
    for m in models:
        if not fits.has(m, "S", "h4_10"):
            out.add(key, "6.2", ds, [m], ["S", "G"], "S-G", "h4_10", "fold_paired", "mixed", reason="missing_cell",
                    detail="no fits of this model in the run", rng=out.rng(ds, F, key))
            continue
        for rule in ("mixed", "s0"):
            res = {mk: contrast_fold_paired(fits, ds, m, "S", "G", mk, F, key, "resample", None,
                                            fits.table(m, "S", mk, seed_sel(m, rule)), fits.table(m, "G", mk, seed_sel(m, rule)))
                   for mk in ("h4_10", "occ_0", "occ_10_99", "occ_100p") if fits.has(m, "S", mk)}
            r = res["h4_10"]
            ex = {}
            if not r.get("reason"):
                ex["class_counts"] = {"n_pos": r["counts"]["n_pos"], "n_neg": r["counts"]["n_neg"]}
            _emit(out, r, key, "6.2", ds, [m], ["S", "G"], "S-G", "h4_10", "fold_paired", rule, F, key, ex)
            if rule != "mixed":
                continue
            r23 = contrast_fold_paired(fits, ds, m, "S", "G", "h4_10", F23, key, "resample", None,
                                       fits.table(m, "S", "h4_10", seed_sel(m, rule)), fits.table(m, "G", "h4_10", seed_sel(m, rule)))
            _emit(out, r23, key, "6.2", ds, [m], ["S", "G"], "S-G", "h4_10", "fold_paired_v23stream", rule, F23, key,
                  stream="v23")
            # rule 3: U, F, D0 = U - F, D100 = (10-99) - (>= 100), and the 100-occurrence mask (item 20), same draws
            U, M10, M100 = res.get("occ_0"), res.get("occ_10_99"), res.get("occ_100p")
            if U is not None:
                _emit(out, U, key + ":U", "rule 3", ds, [m], ["S", "G"], "S-G", "occ_0", "fold_paired", rule, F, key)
            if M100 is not None:
                _emit(out, M100, key + ":M100", "11.20", ds, [m], ["S", "G"], "S-G", "h4_100", "fold_paired", rule, F, key)
            if U is not None and not U.get("reason") and not r.get("reason"):
                d0 = {"point": U["point"] - r["point"], "draws": U["draws"] - r["draws"], "reason": None,
                      "seeds": r["seeds"], "counts": U["counts"], "rep": r["rep"]}
                _emit(out, d0, key + ":D0", "rule 3", ds, [m], ["S", "G"], "U-F", "occ_0", "fold_paired", rule, F, key,
                      kind="diff_of_diffs")
                joint[m] = (U, r, d0)
            elif U is not None:
                why = U if U.get("reason") else r
                out.add(key + ":D0", "rule 3", ds, [m], ["S", "G"], "U-F", "occ_0", "fold_paired", rule, reason=why["reason"],
                        detail=why.get("detail"), rng=out.rng(ds, F, key))
            if M10 is not None and M100 is not None:
                if M10.get("reason") or M100.get("reason"):
                    why = M10 if M10.get("reason") else M100
                    out.add(key + ":D100", "rule 3", ds, [m], ["S", "G"], "D100", "occ_10_99", "fold_paired", rule,
                            reason=why["reason"], detail=why.get("detail"), rng=out.rng(ds, F, key))
                else:
                    d = {"point": M10["point"] - M100["point"], "draws": M10["draws"] - M100["draws"], "reason": None,
                         "seeds": M10["seeds"], "counts": M10["counts"], "rep": M10["rep"]}
                    _emit(out, d, key + ":D100", "rule 3", ds, [m], ["S", "G"], "D100", "occ_10_99", "fold_paired", rule,
                          F, key, kind="diff_of_diffs")
            stat_blocks(out, fits, ds, m, F, key, rule)
        # paired seeds (sensitivity; AKT, simpleKT, sparseKT, base qDKT) and the balanced version (every model)
        if m in ORIG4:
            r = contrast_fold_paired(fits, ds, m, "S", "G", "h4_10", F, key, "seedpair", "all")
            _emit(out, r, key, "6.2", ds, [m], ["S", "G"], "S-G", "h4_10", "paired_seed", "common", F, key)
        rb = contrast_fold_paired(fits, ds, m, "S", "G", "h4_10", F, "v24.bal.h4", "seedpair", None,
                                  fits.table(m, "S", "h4_10", seed_sel(m, "mixed")), fits.table(m, "G", "h4_10", seed_sel(m, "mixed")))
        _emit(out, rb, key, "6.5", ds, [m], ["S", "G"], "S-G", "h4_10", "balanced", "common", F, "v24.bal.h4")
    stat_maxT(out, ds, joint, F, key)


def stat_blocks(out, fits, ds, m, F, key, rule):
    """Rule 3 (rule 6 crossed by exposure class): contribution to S-G of the 3 x 3 blocks with at least one unseen side,
    and that contribution minus the other blocks', on the post-T events, from the same draws as H4 (replicate picks
    of rng_stat(ds, key, model, arm)). Each fit's blocks rebuild its AUC within 1e-8 (checked)."""
    sel = seed_sel(m, rule)
    tS, tG = fits.table(m, "S", "post", sel), fits.table(m, "G", "post", sel)
    st = _status({"S": tS, "G": tG}) or _point_status(fits, {"S": tS, "G": tG})
    if st or any(V.blocks_key(k, 3) not in fits.arrays for t in (tS, tG) for lst in t.values() for _, k in lst):
        reason, detail = st if st else ("missing_cell", "blocks not in the cache")
        for sid in (":blocks_unseen", ":blocks_unseen_minus_other", ":blocks_total"):
            out.add(key + sid, "rule 3", ds, [m], ["S", "G"], "S-G", "post", "fold_paired", rule, reason=reason,
                    detail=detail, rng=out.rng(ds, F, key))
        return
    unseen = np.zeros((3, 3), bool); unseen[0, :] = True; unseen[:, 0] = True
    worst = 0.0

    def tabs(t):
        U, O = {}, {}
        for f, lst in t.items():
            u_, o_ = [], []
            for _, k in lst:
                b = fits.arr(V.blocks_key(k, 3)); den = b[..., 1].sum((1, 2))
                with np.errstate(invalid="ignore", divide="ignore"):
                    cu = (b[..., 0] * unseen).sum((1, 2)) / den; co = (b[..., 0] * ~unseen).sum((1, 2)) / den
                nonlocal worst
                a = fits.arr(k); ok = np.isfinite(a) & np.isfinite(cu + co)
                worst = max(worst, float(np.max(np.abs((cu + co)[ok] - a[ok]))) if ok.any() else 0.0)
                u_.append(cu); o_.append(co)
            U[f] = np.stack(u_); O[f] = np.stack(o_)
        return U, O
    US, OS = tabs(tS); UG, OG = tabs(tG)
    pS = PB.replicate_pick(PB.rng_stat(ds, key, m, "S"), {f: len(US[f]) for f in US}, F)
    pG = PB.replicate_pick(PB.rng_stat(ds, key, m, "G"), {f: len(UG[f]) for f in UG}, F)
    a1, d1 = PB.fold_paired_arm(US, F, pS); a2, d2 = PB.fold_paired_arm(UG, F, pG)
    b1, e1 = PB.fold_paired_arm(OS, F, pS); b2, e2 = PB.fold_paired_arm(OG, F, pG)
    cu_p, cu_d = 100 * (a1 - a2), 100 * (d1 - d2); co_p, co_d = 100 * (b1 - b2), 100 * (e1 - e2)
    ex = {"rebuild_max_abs_auc": worst, "rebuild_ok": bool(worst <= 1e-8), "total_point": cu_p + co_p}
    out.add(key + ":blocks_total", "rule 3", ds, [m], ["S", "G"], "S-G", "post", "fold_paired", rule, point=cu_p + co_p,
            draws=cu_d + co_d, folds=list(range(5)), rng=out.rng(ds, F, key), extra=ex)
    out.add(key + ":blocks_unseen", "rule 3", ds, [m], ["S", "G"], "S-G", "post", "fold_paired", rule, point=cu_p,
            draws=cu_d, folds=list(range(5)), rng=out.rng(ds, F, key), extra=ex)
    out.add(key + ":blocks_unseen_minus_other", "rule 3", ds, [m], ["S", "G"], "S-G", "post", "fold_paired", rule,
            point=cu_p - co_p, draws=cu_d - co_d, kind="diff_of_diffs", folds=list(range(5)), rng=out.rng(ds, F, key), extra=ex)


def stat_maxT(out, ds, joint, F, key):
    """Rule 3: simultaneous one-sided 95% lower bounds by max-T over the 32 conditions D0 > 0, U > 0, F > -m, F < m
    of the eight published implementations (F < m as the lower bound of -F above -m); with fewer evaluable models the
    conditions of the evaluable ones, the others listed as missing. Pointwise k: lower ends of D0 and U above zero and
    the whole interval of F inside (-m, +m)."""
    ms = [m for m in PUBLISHED8 if m in joint]
    missing = [m for m in PUBLISHED8 if m not in joint]
    if not ms:
        out.add(key + ":maxT32", "rule 3", ds, list(PUBLISHED8), ["S", "G"], "D0,U,F", "h4_10", "fold_paired", "mixed",
                reason="missing_cell", detail="no evaluable model", units="count", rng=out.rng(ds, F, key))
        return
    for mb, label in ((M_POINTS, "m"), (M_SENS, "one_point")):
        pts, cols, names = [], [], []
        for m in ms:
            U, Fh, D0 = joint[m]
            for nm, p, d in (("D0", D0["point"], D0["draws"]), ("U", U["point"], U["draws"]), ("F_gt_minus_m", Fh["point"], Fh["draws"]),
                             ("F_lt_m", -Fh["point"], -Fh["draws"])):
                pts.append(p); cols.append(d); names.append(f"{m}:{nm}")
        thr = np.array([0.0, 0.0, -mb, -mb] * len(ms))
        mt = PB.maxT_lower(pts, np.stack(cols, 1))
        meets = {}
        for kind in ("complete", "inf"):
            lo = mt[f"lower_{kind}"]
            meets[kind] = [m for i, m in enumerate(ms) if lo is not None and all(lo[4 * i + j] > thr[4 * i + j] for j in range(4))]
        both = [m for m in meets["complete"] if m in meets["inf"]]
        point_k = []
        for m in ms:
            U, Fh, D0 = joint[m]
            ci = lambda r: PB.ci_v22(r["draws"])[0]   # noqa: E731
            cD, cU, cF = ci(D0), ci(U), ci(Fh)
            if None not in (cD[0], cU[0], cF[0]) and cD[0] > 0 and cU[0] > 0 and cF[0] > -mb and cF[1] < mb:
                point_k.append(m)
        ex = {"bound": label, "bound_points": mb, "conditions": names, "maxT": mt, "meet_all_four_complete": meets["complete"],
              "meet_all_four_inf": meets["inf"], "meet_all_four_both": both, "general_sentence": len(both) >= 4,
              "pointwise_k": point_k, "n_evaluable": len(ms), "missing": missing}
        out.add(key + ":maxT32", "rule 3", ds, list(PUBLISHED8), ["S", "G"], "D0,U,F", "h4_10", "fold_paired" if label == "m"
                else "sensitivity", "mixed", point=float(len(both)), units="count", rng=out.rng(ds, F, key),
                extra=dict(ex, sensitivity="one_point") if label != "m" else ex)


# ----------------------------------------------------------------------------------------------- section 6.5
H3_REGISTER_SHA256 = "4c16917fce2c29af0407a87d0fcf539b444a6c5a636d0612ba06735a7ba79f95"   # ADDENDUM_v2_2.md section 8.4, l.571


def load_h3_register(path, registered=False):
    """Rows of the H3 register; with registered=True (a registered run) the file's SHA-256 must equal the hash
    registered in section 8.4 (a repository file, outside the kit snapshot, so it is hash-checked at load instead of
    being read through the manifest guard); otherwise stop SCHEMA."""
    import csv
    import hashlib
    if registered and hashlib.sha256(Path(path).read_bytes()).hexdigest() != H3_REGISTER_SHA256:
        SC.stop("SCHEMA", f"{path}: SHA-256 differs from the registered h3_register.tsv")
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            m = SC.MODEL_ALIASES.get(r["model"], r["model"])
            rows.append((m, r["benchmark"], [d for d in r["specified_R_draws"].split(",") if d]))
    return rows


def stat_h3d(out, fits, ds, pairs):
    """Section 6.5 fold-paired D = 2R - S - G for the H3 roster of this benchmark: five equal folds, the seeds common
    to S, G and every specified R draw paired by ID (one seed pick per model shared by the arms), the specified R
    draws equally weighted within the fold and the same R in both parts; parts R-G and S-R from the same draws. The
    balanced H3 (one R, common seeds equally weighted within the fold, folds 1/5, seeds paired) is the same
    computation and is written with version 'balanced' as well."""
    B = fits.B; key = "v24.h3d"; F = PB.fold_draws(ds, key, B)
    tally = {"above": [], "touch_or_cross": [], "below": [], "not_evaluable": []}
    for m, rds in pairs:
        sel = seed_sel(m, "mixed")
        tS, tG = fits.table(m, "S", "post", sel), fits.table(m, "G", "post", sel)
        tR = {rd: fits.table(m, "R", "post", sel, rdraw=rd) for rd in rds}
        reason = None
        st = _status(dict({"S": tS, "G": tG}, **{f"R:{rd}": t for rd, t in tR.items()}))
        if not fits.has(m, "S", "post"):
            reason = ("missing_cell", "no fits")
        elif any(not t for t in tR.values()):
            reason = ("missing_rdraw", f"R draws present: {[rd for rd, t in tR.items() if t]}")
        elif st:
            reason = ("missing_rdraw", st[1]) if st[1].startswith("R:") else st
        else:
            reason = _point_status(fits, dict({"S": tS, "G": tG}, **{f"R:{rd}": t for rd, t in tR.items()}))
        com = None
        if reason is None:
            com = _common(tS, tG, *tR.values())
            if any(not com[f] for f in range(5)):
                reason = ("empty_seed_intersection", f"common seeds {com}")
        if reason:
            for ver in ("fold_paired", "balanced"):
                out.add(key, "6.5", ds, [m], ["S", "R", "G"], "D=2R-S-G", "post", ver, "common", reason=reason[0],
                        detail=reason[1], rng=out.rng(ds, F, key), extra={"rdraws": rds})
            tally["not_evaluable"].append(m)
            continue
        XS, XG = _mat(fits, tS, com), _mat(fits, tG, com)
        XR = {f: np.mean([_mat(fits, {f: tR[rd][f]}, {f: com[f]})[f] for rd in rds], axis=0) for f in range(5)}
        pick = PB.seed_paired_pick(PB.rng_stat(ds, key + ".seedpair", m), com, F)
        s_, ds_ = PB.fold_paired_arm(XS, F, pick); g_, dg_ = PB.fold_paired_arm(XG, F, pick); r_, dr_ = PB.fold_paired_arm(XR, F, pick)
        D, Dd = 100 * (2 * r_ - s_ - g_), 100 * (2 * dr_ - ds_ - dg_)
        seeds = {"common": {str(f): [int(x) for x in com[f]] for f in range(5)}}
        rng = out.rng(ds, F, key, rep=f"rng_stat({ds},{key}.seedpair,{m})")
        ex = {"rdraws": rds, "members": seeds}
        for ver in ("balanced", "fold_paired"):
            rec = out.add(key, "6.5", ds, [m], ["S", "R", "G"], "D=2R-S-G", "post", ver, "common", point=D, draws=Dd,
                          kind="diff_of_diffs", folds=list(range(5)), seeds=seeds, rng=rng,
                          extra=dict(ex, identical_to="fold_paired") if ver == "balanced" else ex)
        for sid, contrast, p, d in ((":RG", "R-G", 100 * (r_ - g_), 100 * (dr_ - dg_)), (":SR", "S-R", 100 * (s_ - r_), 100 * (ds_ - dr_))):
            out.add(key + sid, "6.5", ds, [m], ["R", "G"] if sid == ":RG" else ["S", "R"], contrast, "post", "fold_paired",
                    "common", point=p, draws=d, folds=list(range(5)), seeds=seeds, rng=rng, extra=ex)
        lo, hi = rec["ci"] if rec["ci"] else (None, None)
        tally["above" if lo is not None and lo > 0 else "below" if hi is not None and hi < 0 else "touch_or_cross"].append(m)
    out.add(key + ":counts", "6.5", ds, sorted({m for m, _ in pairs}) or ["ours"], ["S", "R", "G"], "D=2R-S-G", "post",
            "fold_paired", "common", point=float(len(tally["above"])), units="count", rng=out.rng(ds, F, key),
            extra={k: sorted(v) for k, v in tally.items()})


def _r_virtual(fits, m, rds, mask, sel, com):
    """{fold: float[n_common, 1+B]}: the specified R draws averaged with equal weights within the fold, per common seed"""
    tR = {rd: fits.table(m, "R", mask, sel, rdraw=rd) for rd in rds}
    return {f: np.mean([_mat(fits, {f: tR[rd][f]}, {f: com[f]})[f] for rd in rds], axis=0) for f in range(5)}


def stat_rule10(out, fits, ds, pairs):
    """Rule 10 (l.449): on the registered q = 0.7 cells, original five folds, original seeds (common to G and every
    specified R draw, paired by ID) and the same R draw: (R - G on targets unseen in the fold's G fitting rows) minus (R - G
    on familiar targets, >= 10 occurrences), one fold draw fold_draws(ds, 'v24.rule10') and one seed pick shared by both
    masks. Per cell; the sentence needs the lower end above zero."""
    B = fits.B; key = "v24.rule10"; F = PB.fold_draws(ds, key, B)
    for m, rds in pairs:
        sel = seed_sel(m, "mixed")
        tabs = {mk: (fits.table(m, "G", mk, sel), {rd: fits.table(m, "R", mk, sel, rdraw=rd) for rd in rds}) for mk in ("occ_0", "h4_10")}
        reason = None
        for mk, (tG, tR) in tabs.items():
            st = _status(dict({"G": tG}, **{f"R:{rd}": t for rd, t in tR.items()})) or \
                _point_status(fits, dict({"G": tG}, **{f"R:{rd}": t for rd, t in tR.items()}))
            if st:
                reason = st; break
        com = None
        if reason is None:
            tG, tR = tabs["occ_0"]
            com = _common(tG, *tR.values())
            if any(not com[f] for f in range(5)):
                reason = ("empty_seed_intersection", f"common seeds {com}")
        if reason:
            out.add(key + ":rg_unseen_minus_fam", "rule 10", ds, [m], ["R", "G"], "RG(occ_0)-RG(h4_10)", "occ_0", "fold_paired",
                    "common", reason=reason[0], detail=reason[1], rng=out.rng(ds, F, key), extra={"rdraws": rds})
            continue
        pick = PB.seed_paired_pick(PB.rng_stat(ds, key + ".seedpair", m), com, F)
        val = {}
        for mk in ("occ_0", "h4_10"):
            g_, dg = PB.fold_paired_arm(_mat(fits, tabs[mk][0], com), F, pick)
            r_, dr = PB.fold_paired_arm(_r_virtual(fits, m, rds, mk, sel, com), F, pick)
            val[mk] = (100 * (r_ - g_), 100 * (dr - dg))
        out.add(key + ":rg_unseen_minus_fam", "rule 10", ds, [m], ["R", "G"], "RG(occ_0)-RG(h4_10)", "occ_0", "fold_paired", "common",
                point=val["occ_0"][0] - val["h4_10"][0], draws=val["occ_0"][1] - val["h4_10"][1], kind="diff_of_diffs",
                folds=list(range(5)), seeds={"common": {str(f): [int(x) for x in com[f]] for f in range(5)}},
                rng=out.rng(ds, F, key, rep=f"rng_stat({ds},{key}.seedpair,{m})"),
                extra={"rdraws": rds, "rg_unseen": val["occ_0"][0], "rg_familiar": val["h4_10"][0],
                       "pooled": "not registered in v2.2; reported per cell only"})


def stat_rplp(out, fits, ds, models, passing, rds=("r70", "r70b", "r70c")):
    """Section 6.5, R, P and LP on common fits: seed-0 S and G, five equally weighted original folds, B = 1,000 shared
    learner and fold draws (fold_draws(ds, 'v24.rplp')); the three R draws equally weighted within the fold, the same R
    in both parts; D_M = 2M - S - G for M = R, P, LP and the paired D_P - D_R, D_LP - D_R. Only the arms that pass the
    balance check of section 10.2 (`passing`: set of 'P', 'LP' for this benchmark) are used; R is the reference."""
    key = "v24.rplp"; F = PB.fold_draws(ds, key, fits.B); com = {f: [0] for f in range(5)}
    for m in models:
        tS, tG = fits.table(m, "S", "post", "s0"), fits.table(m, "G", "post", "s0")
        tR = {rd: fits.table(m, "R", "post", "s0", rdraw=rd) for rd in rds}
        arms = {"S": tS, "G": tG}; arms.update({f"R:{rd}": t for rd, t in tR.items()})
        for M in ("P", "LP"):
            if M in passing:
                arms[M] = fits.table(m, M, "post", "s0")
        st = _status(arms) or _point_status(fits, arms)
        if st:
            out.add(key, "6.5", ds, [m], ["S", "R", "G"], "D=2R-S-G", "post", "fold_paired", "s0", reason=st[0], detail=st[1],
                    rng=out.rng(ds, F, key), extra={"balance_pass": sorted(passing)})
            continue
        s_, ds_ = PB.fold_paired_arm(_mat(fits, tS), F); g_, dg_ = PB.fold_paired_arm(_mat(fits, tG), F)
        r_, dr_ = PB.fold_paired_arm(_r_virtual(fits, m, list(rds), "post", "s0", com), F)
        Ds = {"R": (100 * (2 * r_ - s_ - g_), 100 * (2 * dr_ - ds_ - dg_))}
        for M in ("P", "LP"):
            if M in arms:
                p_, dp_ = PB.fold_paired_arm(_mat(fits, arms[M]), F)
                Ds[M] = (100 * (2 * p_ - s_ - g_), 100 * (2 * dp_ - ds_ - dg_))
        for M, (pt, dr) in Ds.items():
            out.add(key, "6.5", ds, [m], ["S", M, "G"], f"D=2{M}-S-G", "post", "fold_paired", "s0", point=pt, draws=dr,
                    kind="diff_of_diffs", folds=list(range(5)), rng=out.rng(ds, F, key), extra={"balance_pass": sorted(passing)})
            if M != "R":
                out.add(key + f":D{M}-DR", "6.5", ds, [m], ["S", M, "R", "G"], f"D_{M}-D_R", "post", "fold_paired", "s0",
                        point=pt - Ds["R"][0], draws=dr - Ds["R"][1], kind="diff_of_diffs", folds=list(range(5)),
                        rng=out.rng(ds, F, key), extra={"same_sign_as_R": bool(np.sign(pt) == np.sign(Ds["R"][0]))})


def stat_dshare(out, fits_by_ds, pairs_by_ds):
    """Section 6.5, joint share of the H3 roster pairs with D > 0 (a description of stability, section 6.10). Within
    each two-level draw (B of the fitdraws): all pairs of a benchmark share its learner resample; benchmarks are made
    independent by a permutation of that benchmark's draw numbers from rng_shared(ds, 'v24.dshare'); the drawn R sample
    is shared by every model of the benchmark trained on the same R rows (one R draw per draw from rng_shared(ds,
    'v24.dshare', 'rdraw')) and each model resamples its own seeds within it (rng_stat(ds, 'v24.dshare', model, arm));
    S and G replicates are resampled within the arm over the pooled folds, as the registered two-level interval. D =
    2R - S - G per pair; reported: the point share (pairs with point D > 0, points pooled over the replicates), the 95%
    interval of the per-draw share and P(share > 0.5)."""
    key = "v24.dshare"; shares = []; pts = []; listed = []
    for ds, fits in sorted(fits_by_ds.items()):
        pairs = pairs_by_ds.get(ds, [])
        if not pairs:
            continue
        B = fits.B
        perm = PB.rng_shared(ds, key).permutation(B)
        rpick = None
        for m, rds in pairs:
            sel = seed_sel(m, "mixed")
            tS, tG = fits.table(m, "S", "post", sel), fits.table(m, "G", "post", sel)
            tR = {rd: fits.table(m, "R", "post", sel, rdraw=rd) for rd in rds}
            if _status(dict({"S": tS, "G": tG}, **{f"R:{rd}": t for rd, t in tR.items()})) or any(not t for t in tR.values()):
                continue
            if rpick is None or len(rds) != rpick.shape[1]:
                rpick = PB.rng_shared(ds, key, "rdraw").integers(0, len(rds), size=B)[:, None] * np.ones((1, len(rds)), int)

            def pooled(tab, arm, sub=None):
                X = np.concatenate([np.stack([fits.arr(k) for _, k in tab[f]]) for f in sorted(tab)])     # [n_rep, 1+B]
                idx = PB.rng_stat(ds, key, m, arm if sub is None else f"{arm}:{sub}").integers(0, len(X), size=(B, len(X)))
                return float(X[:, 0].mean()), X[idx, 1 + np.arange(B)[:, None]].mean(1)
            sp, sd = pooled(tS, "S"); gp, gd = pooled(tG, "G")
            Rp = [pooled(tR[rd], "R", rd) for rd in rds]
            rp = float(np.mean([x[0] for x in Rp])); rd_draw = np.stack([x[1] for x in Rp])[rpick[:, 0], np.arange(B)]
            pts.append(2 * rp - sp - gp > 0)
            shares.append((ds, (2 * rd_draw - sd - gd)[perm] > 0))
            listed.append(f"{ds}:{m}")
    if not shares:
        return
    B = min(len(v) for _, v in shares)
    M = np.stack([v[:B] for _, v in shares]).astype(float)
    sh = M.mean(0)
    out.add(key, "6.5", "pooled", [], ["S", "R", "G"], "share(D>0)", "post", "fold_paired", "mixed",
            point=float(np.mean(pts)), draws=sh, kind="auc", units="fraction", rng={"stream_root": "[2026, 22]", "fold_stream": key},
            extra={"pairs": listed, "p_share_above_half": float(np.mean(sh > 0.5)), "n_pairs": len(listed),
                   "share_distribution": {repr(float(v)): int(c) for v, c in zip(*np.unique(sh, return_counts=True))},
                   "note": "point and interval are shares in [0, 1]; models = the roster listed in extra.pairs"})


# ----------------------------------------------------------------------------------------------- section 6.6
REGISTERED = False                 # set by main(--registered): a registered run needs --kit (fold correspondence)


def fold_corr(kit, ds, armB):
    """Fold correspondence of S and armB from the split metadata (sections 6.6, 6.5; decision B-13), or None without
    --kit; a registered run without --kit stops (the check is required)."""
    if kit is None:
        if REGISTERED:
            SC.stop("SCHEMA", "a registered run needs --kit for the fold-correspondence check (section 6.6)")
        return None
    try:
        return V.check_fold_correspondence(kit, ds, "S", armB, Q,
                                           test_uids=V.load_test(kit, ds, GUARD)["ul"] if armB == "PG" else (), guard=GUARD)
    except FileNotFoundError as e:
        return {"ok": False, "error": str(e)}


CORR_FAIL = ("missing_fold", "fold correspondence failed: the S and comparison-arm folds do not match in the split metadata")


def stat_h1(out, fits, ds, kit=None, models=H1_MODELS):
    """Section 6.6 H1: S - PG, seed 0, fold-paired (B = 1,000, F of 'v24.h1' shared by every model); the
    learners-only column (the five fits and their weights fixed, only the learners drawn); the common-seed column
    (seeds present in both arms and all folds, equally weighted within the fold, the same shared draws)."""
    B = fits.B; key = "v24.h1"; F = PB.fold_draws(ds, key, B); Fid = np.tile(np.arange(5), (B, 1))
    corr = fold_corr(kit, ds, "PG")
    ex = {"fold_correspondence": corr} if corr is not None else {}
    for m in models:
        r = contrast_fold_paired(fits, ds, m, "S", "PG", "post", F, key, "mean", "s0")
        if corr is not None and not corr["ok"]:
            r = {"reason": CORR_FAIL[0], "detail": CORR_FAIL[1]}
        _emit(out, r, key, "6.6", ds, [m], ["S", "PG"], "S-PG", "post", "fold_paired", "s0", F, key, ex)
        r2 = contrast_fold_paired(fits, ds, m, "S", "PG", "post", Fid, key, "mean", "s0")
        if not r2.get("reason"):
            out.add(key, "6.6", ds, [m], ["S", "PG"], "S-PG", "post", "learners_only", "s0", point=r2["point"],
                    draws=r2["draws"], folds=list(range(5)), seeds=r2["seeds"], counts=r2["counts"],
                    rng=out.rng(ds), extra=ex)
        else:
            out.add(key, "6.6", ds, [m], ["S", "PG"], "S-PG", "post", "learners_only", "s0", reason=r2["reason"],
                    detail=r2.get("detail"), rng=out.rng(ds))
        r3 = contrast_fold_paired(fits, ds, m, "S", "PG", "post", F, key, "common_all_folds", "all")
        if corr is not None and not corr["ok"]:          # N8 (D-56): the common-seed column shares the fold draw F
            r3 = {"reason": CORR_FAIL[0], "detail": CORR_FAIL[1]}
        ex3 = dict(ex)
        if not r3.get("reason"):
            ex3["no_further_replicate"] = r3["seeds"]["S"]["0"] == [0]
        _emit(out, r3, key, "6.6", ds, [m], ["S", "PG"], "S-PG", "post", "common_seed", "common", F, key, ex3)


def _seed_pairing(m):
    return ("mean", "s0") if (m in NEW or m in SINGLE) else ("seedpair", "all")


def stat_h2(out, fits, ds, kit=None, models=H2_MODELS):
    """Section 6.6 H2: S - G on the 18 cells; new models seed 0, the probe once per fold, the original four the seeds
    common to both arms in each fold paired by ID; five equal folds; B = 1,000 shared learner and fold draws."""
    key = "v24.h2"; F = PB.fold_draws(ds, key, fits.B)
    corr = fold_corr(kit, ds, "G")
    ex = {"fold_correspondence": corr} if corr is not None else {}
    for m in models:
        pairing, sel = _seed_pairing(m)
        r = contrast_fold_paired(fits, ds, m, "S", "G", "post", F, key, pairing, sel)
        if corr is not None and not corr["ok"]:
            r = {"reason": CORR_FAIL[0], "detail": CORR_FAIL[1]}
        _emit(out, r, key, "6.6", ds, [m], ["S", "G"], "S-G", "post", "fold_paired", "s0" if sel == "s0" else "common",
              F, key, ex)


def stat_median(out, fits, ds, key, armB, models, section, seed_rule="headline", kit=None, contrast=None, stream="v22"):
    """Per-model fold-paired S - <armB> and the median over the models per draw (sections 6.6 and 7, title rule).
    One F per benchmark shared by both arms and every model. A benchmark missing a required model, fold or common
    seed, or with an undefined value, is not evaluable. stream='v23': the sensitivity of decision-log item 7 (fold
    indices from the v2.3c stream; version fold_paired_v23stream; never the title input)."""
    F = PB.fold_draws(ds, key, fits.B) if stream == "v22" else PB.fold_draws_v23(ds, fits.B); contrast = contrast or f"S-{armB}"
    ver = "fold_paired" if stream == "v22" else "fold_paired_v23stream"
    corr = fold_corr(kit, ds, armB) if (kit is not None or REGISTERED) else None
    ex = {"fold_correspondence": corr} if corr is not None else {}
    if corr is not None and not corr["ok"]:
        for m in models:
            out.add(key, section, ds, [m], ["S", armB], contrast, "post", ver, "mixed", reason=CORR_FAIL[0], detail=CORR_FAIL[1],
                    rng=out.rng(ds, F, key, stream=stream), extra=ex)
        return out.add(key + ":median", section, ds, list(models), ["S", armB], contrast, "post", ver, "mixed",
                       reason=CORR_FAIL[0], detail=CORR_FAIL[1], rng=out.rng(ds, F, key, stream=stream), extra=ex)
    per = {}; why = []
    for m in models:
        pairing, sel = _seed_pairing(m) if seed_rule == "headline" else ("mean", "s0")
        r = contrast_fold_paired(fits, ds, m, "S", armB, "post", F, key, pairing, sel)
        _emit(out, r, key, section, ds, [m], ["S", armB], contrast, "post", ver, "s0" if sel == "s0" else "common",
              F, key, ex, stream=stream)
        if r.get("reason"):
            why.append(f"{m}: {r['reason']} ({r.get('detail')})")
        else:
            per[m] = (r["point"], r["draws"])
    if why:
        return out.add(key + ":median", section, ds, list(models), ["S", armB], contrast, "post", ver, "mixed",
                       reason="missing_cell", detail="; ".join(why), rng=out.rng(ds, F, key, stream=stream), extra=ex)
    p, d = PB.median_over_models(per)
    if stream == "v22" and seed_rule == "headline":            # registered (original) estimate: replicate-pooled points
        regp = {}
        for m in models:
            sel = "s0" if (m in NEW or m in SINGLE) else "all"
            tS, tB = fits.table(m, "S", "post", sel), fits.table(m, armB, "post", sel)
            regp[m] = 100 * (np.mean([fits.arr(k)[0] for t in (tS,) for l in t.values() for _, k in l])
                             - np.mean([fits.arr(k)[0] for t in (tB,) for l in t.values() for _, k in l]))
        out.add(key + ":median", section, ds, list(models), ["S", armB], contrast, "post", "registered", "mixed",
                point=float(np.median([regp[m] for m in models])), folds=list(range(5)), rng=out.rng(ds),
                extra={"model_points": regp, "interval": "point only, as registered: l.353 reports 'the original estimate, the paired "
                       "estimate and interval' (only the paired estimate has an interval); rule 2 (l.433) and the title (l.391) "
                       "take the interval of section 6.6; per-model intervals of the original are run A's (v2)"})
    return out.add(key + ":median", section, ds, list(models), ["S", armB], contrast, "post", ver, "mixed",
                   point=p, draws=d, folds=list(range(5)), rng=out.rng(ds, F, key, stream=stream),
                   extra=dict(ex, model_points={m: per[m][0] for m in sorted(per)}))


def stat_main25(out, fits, ds, key="v24.main25", models=MAIN25_MODELS, version="fold_paired", section="6.6", kit=None):
    """Section 6.6 (l.353) / rule 7: the 25 cells of the main table paired by fold. N8 (decision log D-56): the S/G fold
    correspondence is checked as for H2 and the headline S-G; a failed check makes every cell missing_fold."""
    F = PB.fold_draws(ds, key, fits.B)
    corr = fold_corr(kit, ds, "G") if (kit is not None or REGISTERED) else None
    ex = {"fold_correspondence": corr} if corr is not None else {}
    for m in models:
        pairing, sel = _seed_pairing(m)
        r = contrast_fold_paired(fits, ds, m, "S", "G", "post", F, key, pairing, sel)
        if corr is not None and not corr["ok"]:
            r = {"reason": CORR_FAIL[0], "detail": CORR_FAIL[1]}
        _emit(out, r, key, section, ds, [m], ["S", "G"], "S-G", "post", version, "s0" if sel == "s0" else "common", F, key, ex)


# ----------------------------------------------------------------------------------------------- section 6.7
CLUSTER_CONTRASTS = (("S", "G", "post"), ("S", "PG", "post"), ("S", "R", "post"), ("R", "G", "post"), ("S", "G", "h4_10"))


def stat_cluster(out, sch, ds, models, version="school", contrasts=None):
    """Section 6.7 threshold for the school intervals (run A2 family 'school'): per model and contrast, the identified
    contributing schools in the statistic's own mask (positive-weight scored events; S and G score the same events),
    the 10 and 30 thresholds (>=), learners without a school counted apart with the share of events whose school is
    unknown, and, below 30 schools, the range of the point over leaving out one school at a time and the removals
    that make it undefined. The interval itself is run A2's (v2.2 code); this record says whether it is interpreted."""
    for m in models:
        for a1, a2, mk in (contrasts or CLUSTER_CONTRASTS):
            sel = seed_sel(m, "mixed")
            t1, t2 = sch.table(m, a1, mk, sel), sch.table(m, a2, mk, sel)
            sid = f"v24.cluster:{a1}-{a2}"
            st = _status({a1: t1, a2: t2})
            if st or not t1:
                if sch.has(m, a1, mk) or sch.has(m, a2, mk):
                    out.add(sid, "6.7", ds, [m], [a1, a2], f"{a1}-{a2}", mk, version, "mixed", reason=st[0] if st else "missing_cell",
                            detail=st[1] if st else None, units="count", rng=out.rng(ds))
                continue
            e = [sch.entry(k) for t in (t1,) for lst in t.values() for _, k in lst]
            ncl = {int(x["n_clusters"]) for x in e}
            n = min(ncl)
            ex = {"n_clusters_by_fit": sorted(ncl), "passes_10": n >= 10, "passes_30": n >= 30,
                  "marked_10_to_29": 10 <= n < 30, "learners_without_school": max(int(x["n_learners_without_school"]) for x in e),
                  "share_events_without_school": max(x["n_events_without_school"] / x["n_events"] if x["n_events"] else 0.0 for x in e)}
            if n < 30:
                def fold_mean(t, school):
                    vals = []
                    for f in range(5):
                        v = [sch.entry(k).get("loo_points", {}).get(school) for _, k in t[f]]
                        if any(x is None for x in v):
                            return None
                        vals.append(np.mean(v))
                    return float(np.mean(vals))
                schools = sorted(set().union(*[set(x.get("loo_points", {})) for x in e]))
                pts, undefined = {}, []
                for sc in schools:
                    v1, v2 = fold_mean(t1, sc), fold_mean(t2, sc)
                    if v1 is None or v2 is None:
                        undefined.append(sc)
                    else:
                        pts[sc] = 100 * (v1 - v2)
                ex.update({"loo_range": [min(pts.values()), max(pts.values())] if pts else None,
                           "loo_undefined_removals": undefined, "loo_points": pts})
            rec = out.add(sid, "6.7", ds, [m], [a1, a2], f"{a1}-{a2}", mk, version, "mixed", point=float(n), units="count",
                          counts={"n_clusters": n}, rng=out.rng(ds), extra=ex)
            rec["passes_rule"] = bool(n >= 10)


# ----------------------------------------------------------------------------------------------- section 6.7 classes
CLASS_FAMILIES = (("class_modal", "class_modal"), ("class_actual", "class_actual"), ("class_actual_modal", "sensitivity"))
H6_PAIRS = (("bestlrplus", "qdkt"), ("bestlrplus", "qdktb"))


def stat_class(out_base, fams, ds):
    """Section 6.7, NeurIPS 2020 tasks 3-4: class-cluster bootstrap (B = CL_B = 2,000; one class draw rng_shared(ds,
    'v24.class') shared by every version, arm and model) of (1) H4 (the registered fold-paired statistic of section 6.2,
    mixed seeds, fold draw fold_draws(ds, 'v24.h4', B)); (2) the H6 differences Best-LR+ - base qDKT and Best-LR+ - qdktb
    under S and PG (seed 0, five folds averaged, learners/classes drawn only, as the registered H6 interval) and the
    directional flip (S upper end below zero and PG lower end above zero); (3) S - G before and from 2020-03-20 and the
    difference from minus before (seed 0, folds averaged). Versions: class_modal (learners resampled by their modal
    class), class_actual (registered actual-class version, decision B-14 (a): event weight = independent learner
    multiplicity [2026, 23] x multiplicity of the answer's class), sensitivity 'class_actual_modal' (B-14 (b): modal-class
    multiplicity x answer-class multiplicity). The threshold of section 6.7 is written by stat_cluster per version."""
    for fam, ver in CLASS_FAMILIES:
        if fam not in fams:
            continue
        fits = fams[fam]; out = Out(out_base.run_id, {ds: fits}, fam, out_base.records)
        ex = {"sensitivity": "class_actual_modal"} if ver == "sensitivity" else {}
        B = fits.B; F = PB.fold_draws(ds, "v24.h4", B); Fid = np.tile(np.arange(5), (B, 1))
        models = sorted({e["model"] for e in fits.side["entries"].values()})
        for m in [x for x in H4_MODELS if x in models]:
            r = contrast_fold_paired(fits, ds, m, "S", "G", "h4_10", F, "v24.h4", "resample", None,
                                     fits.table(m, "S", "h4_10", seed_sel(m, "mixed")), fits.table(m, "G", "h4_10", seed_sel(m, "mixed")))
            _emit(out, r, "v24.h4", "6.7", ds, [m], ["S", "G"], "S-G", "h4_10", ver, "mixed", F, "v24.h4", ex)
        for A_, B_ in H6_PAIRS:
            got = {}
            for arm in ("S", "PG"):
                tA, tB = fits.table(A_, arm, "post", "s0"), fits.table(B_, arm, "post", "s0")
                st = _status({A_: tA, B_: tB}) or _point_status(fits, {A_: tA, B_: tB})
                if st:
                    out.add("v24.class.h6", "6.7", ds, [A_, B_], [arm], f"A-B@{arm}", "post", ver, "s0", reason=st[0],
                            detail=st[1], rng=out.rng(ds), extra=ex)
                    continue
                pa, da = PB.fold_paired_arm(_mat(fits, tA), Fid); pb, db = PB.fold_paired_arm(_mat(fits, tB), Fid)
                got[arm] = out.add("v24.class.h6", "6.7", ds, [A_, B_], [arm], f"A-B@{arm}", "post", ver, "s0",
                                   point=100 * (pa - pb), draws=100 * (da - db), direction=-1 if arm == "S" else 1,
                                   folds=list(range(5)), rng=out.rng(ds), extra=ex)
            if len(got) == 2 and got["S"]["ci"] and got["PG"]["ci"]:
                flip = got["S"]["ci"][1] < 0 and got["PG"]["ci"][0] > 0
                out.add("v24.class.h6:flip", "6.7", ds, [A_, B_], ["S", "PG"], "flip", "post", ver, "s0", point=float(flip),
                        units="count", rng=out.rng(ds), extra=dict(ex, S_ci=got["S"]["ci"], PG_ci=got["PG"]["ci"]))
        for m in models:
            seg = {}
            for mk in ("seg_pre", "seg_post"):
                r = contrast_fold_paired(fits, ds, m, "S", "G", mk, Fid, "v24.class.seg", "mean", "s0")
                if not r.get("reason"):
                    seg[mk] = r
                _emit(out, r, "v24.class.seg", "6.7", ds, [m], ["S", "G"], "S-G", mk, ver, "s0", None, "v24.class.seg", ex)
            if len(seg) == 2:
                d = {"point": seg["seg_post"]["point"] - seg["seg_pre"]["point"], "draws": seg["seg_post"]["draws"] - seg["seg_pre"]["draws"],
                     "reason": None, "seeds": seg["seg_pre"]["seeds"], "counts": {}, "rep": None}
                _emit(out, d, "v24.class.seg:diff", "6.7", ds, [m], ["S", "G"], "post-pre", "seg_post", ver, "s0", None,
                      "v24.class.seg", ex, kind="diff_of_diffs")
        stat_cluster(out, fits, ds, models, version=ver, contrasts=(("S", "G", "post"), ("S", "PG", "post"), ("S", "G", "h4_10"),
                                                                     ("S", "G", "seg_pre"), ("S", "G", "seg_post")))


# ----------------------------------------------------------------------------------------------- driver
def find_fitdraws(d, ds, family, src=None):
    pat = f"fitdraws__{src or '*'}__{ds}__{family}.npz"
    hits = sorted(Path(d).glob(pat))
    if len(hits) > 1:
        raise SystemExit(f"several fitdraws files for {ds}/{family}: {[h.name for h in hits]}; give --src")
    return hits[0] if hits else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("fitdraws_dir"); ap.add_argument("run_id"); ap.add_argument("--out", required=True)
    ap.add_argument("--stats", default="h4,h3d,h1,h2,headline_sg,headline_spg,main25")
    ap.add_argument("--benchmarks", default=",".join(BENCHMARKS)); ap.add_argument("--src", default=None)
    ap.add_argument("--kit", default=None); ap.add_argument("--h3-register", default=None)
    ap.add_argument("--headline-json", default=None); ap.add_argument("--registered", action="store_true")
    ap.add_argument("--balance-pass", default=None)   # tsv: benchmark, arm (P or LP), passes (yes/no), from the section 10.2 check
    a = ap.parse_args(argv)
    stats = [s for s in a.stats.split(",") if s]; bench = [b for b in a.benchmarks.split(",") if b]
    global REGISTERED
    REGISTERED = bool(a.registered)
    fits = {}; li = {}; sch = {}; cls = {}
    for ds in bench:
        src_v21, src_cl = a.src or f"V24_FITDRAWS_{ds}", a.src or f"V24_FITDRAWS_CL_{ds}"     # as checks/rosters_b.py
        p = find_fitdraws(a.fitdraws_dir, ds, "v21", src_v21)
        if p is not None:
            fits[ds] = Fits(p)
            if a.registered:
                import params
                params.assert_agree("B.fold_paired", fits[ds].B)
        p2 = find_fitdraws(a.fitdraws_dir, ds, "learner_item", src_cl)
        if p2 is not None:
            li[ds] = Fits(p2)
        p3 = find_fitdraws(a.fitdraws_dir, ds, "school", src_cl)
        if p3 is not None:
            sch[ds] = Fits(p3)
        for fam, _ in CLASS_FAMILIES:
            p4 = find_fitdraws(a.fitdraws_dir, ds, fam, src_cl)
            if p4 is not None:
                cls.setdefault(ds, {})[fam] = Fits(p4)
    out = Out(a.run_id, fits)
    headline = {}
    for ds in bench:
        if ds not in fits:
            continue
        f = fits[ds]
        if "h4" in stats and ds in H4_BENCH:
            stat_h4(out, f, ds)
        if "h3d" in stats and a.h3_register:
            stat_h3d(out, f, ds, [(m, r) for m, b, r in load_h3_register(a.h3_register, a.registered) if b == ds])
        if "rule10" in stats and a.h3_register:
            stat_rule10(out, f, ds, [(m, r) for m, b, r in load_h3_register(a.h3_register, a.registered) if b == ds])
        if "rplp" in stats and a.balance_pass:
            bp = [l.rstrip("\n").split("\t") for l in open(a.balance_pass, encoding="utf-8")][1:]
            stat_rplp(out, f, ds, sorted({e["model"] for e in f.side["entries"].values()}), {M for b, M, ok in bp if b == ds and ok == "yes"})
        if "h1" in stats and ds in MAIN:
            stat_h1(out, f, ds, a.kit)
        if "h2" in stats and ds in H2_BENCH:
            stat_h2(out, f, ds, a.kit)
        if "headline_sg" in stats:
            rec = stat_median(out, f, ds, "v24.headline_sg", "G", HEADLINE, "6.6", kit=a.kit)
            headline[ds] = {"point": rec["point"], "lower": rec["ci"][0] if rec["ci"] else None,
                            "evaluable": bool(rec["evaluable"] and rec["ci"] is not None), "record_key": rec["record_key"]}
            stat_median(out, f, ds, "v24.headline_sg", "G", HEADLINE, "6.6", kit=a.kit, stream="v23")
            # rule 2, l.433 (decision log D-65): on benchmarks with Best-LR+ by design, the summary that includes it; written
            # for every benchmark (not evaluable, missing_cell, where Best-LR+ has no fits); text_rules reads it where Table
            # 6.3 has Best-LR+ by design at q = 0.7
            stat_median(out, f, ds, "v24.headline_sg_blr", "G", HEADLINE + ("bestlrplus",), "6.6", kit=a.kit)
        if "headline_spg" in stats and ds == "assist2017":
            stat_median(out, f, ds, "v24.headline_spg", "PG", HEADLINE, "6.6", seed_rule="s0", kit=a.kit)
        if "main25" in stats and ds in MAIN:
            stat_main25(out, f, ds, kit=a.kit)
            if ds in li:
                stat_main25(Out(a.run_id, li, "learner_item", out.records), li[ds], ds, key="v24.headline_sg.li",
                            version="learner_item", kit=a.kit)
    if "dshare" in stats and a.h3_register:
        reg_ = load_h3_register(a.h3_register, a.registered)
        stat_dshare(out, fits, {ds: [(m, r) for m, b, r in reg_ if b == ds] for ds in fits})
    if "class" in stats:
        for ds in bench:
            if ds in cls:
                stat_class(out, cls[ds], ds)
    if "cluster" in stats:
        for ds in bench:
            if ds in sch:
                stat_cluster(Out(a.run_id, sch, "school", out.records), sch[ds], ds, sorted({e["model"] for e in sch[ds].side["entries"].values()}))
    if GUARD is not None:                  # files read = the run's expected entries, before the first output (S8)
        GUARD.finish()
    SC.dump_json(SC.records_file(a.run_id, out.records, {"script": "paired_v24.py", "argv": list(argv or sys.argv[1:])}), a.out)
    if a.headline_json and headline:
        SC.dump_json({b: headline[b] for b in sorted(headline)}, a.headline_json)
    return out.records


if __name__ == "__main__":
    main()
