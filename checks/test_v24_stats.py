"""Fixture tests of the Addendum v2.4 statistics of package B (paired_boot.py, v24_io.py, paired_v24.py and the
FITDRAWS_OUT switch of gt_analyze3.py). Synthetic data only; no prediction, log or result of the study is read.

python -I checks/test_v24_stats.py lib            library and paired_v24 fixtures (numpy only; runs anywhere)
python -I checks/test_v24_stats.py kit <workdir> --gt NEW --gt-old OLD [--py PY]
                                                  runs gt_analyze3.py (needs numba) on the five-fold synthetic kit of
                                                  checks/fixtures_v24.py: byte identity of NEW against OLD with every
                                                  v2.4 switch off (no switch, run A, run A2 switch sets) and with
                                                  FITDRAWS_OUT set; fitdraws values against an independent
                                                  recomputation; paired_v24 end to end on the cache.
Exit status 1 if any check fails.
"""
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis")); sys.path.insert(0, str(HERE))
import paired_boot as PB  # noqa: E402
import v24_io as V  # noqa: E402

RES = []


def check(name, ok, detail=""):
    RES.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail and not ok else ""))


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


def all_draws(n=5):
    """every fold-index draw of n folds from n, equally likely: int[n^n, n]"""
    return np.array(list(itertools.product(range(n), repeat=n)), dtype=np.int64)


def const_tab(per_fold, B, reps=None):
    """fold table of fixed-learner fits: fold f -> [n_rep, 1+B] with every column equal to the AUC (fraction)"""
    out = {}
    for f, v in enumerate(per_fold):
        vals = v if isinstance(v, (list, tuple)) else [v]
        out[f] = np.stack([np.full(B + 1, x / 100.0) for x in vals])
    return out


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


# ----------------------------------------------------------------------------------------------- library fixtures
def lib_tests():
    F = all_draws(); B = len(F)
    S, PG = (70, 70, 70, 80, 80), (71, 71, 71, 61, 61)
    pS, dS = PB.fold_paired_arm(const_tab(S, B), F); pP, dP = PB.fold_paired_arm(const_tab(PG, B), F)
    d = 100 * (dS - dP)
    check("6.6 H1 fixture: point +7", close(100 * (pS - pP), 7.0))
    check("6.6 H1 fixture: exact 2.5% quantile with shared fold indices is -1", close(np.percentile(d, 2.5), -1.0, 1e-9),
          f"{np.percentile(d, 2.5)}")
    ind = (100 * dS)[:, None] - (100 * dP)[None, :]
    check("6.6 H1 fixture: exact 2.5% quantile with independent fold draws is +1", close(np.percentile(ind, 2.5), 1.0, 1e-9),
          f"{np.percentile(ind, 2.5)}")
    # the same through fold_paired_contrast / per_fold_values
    pf = lambda t: PB.per_fold_values(t)   # noqa: E731
    pc, dc = PB.fold_paired_contrast(pf(const_tab(S, B)), pf(const_tab(PG, B)), F)
    check("fold_paired_contrast equals fold_paired_arm difference", close(pc, 7.0) and np.allclose(dc, d, atol=1e-12))
    # copied to six models: median lower end -1, the title rule takes the descriptive branch
    med_p, med_d = PB.median_over_models({f"m{i}": (100 * (pS - pP), d) for i in range(6)})
    lo = PB.ci_v22(med_d)[0][0]
    check("6.6 headline fixture: six copies, median point +7 and lower end -1", close(med_p, 7.0) and close(lo, -1.0, 1e-9))
    import title_rule
    t = title_rule.choose_title({"assist2017": {"point": med_p, "lower": lo, "evaluable": True}})
    check("title rule on the copied fixture gives T2 (condition a fails)", t["label"] == "T2" and not t["condition_a"])
    # 6.2 paired seeds: five identical folds, S = (70, 70, 80), G = (73, 73, 63), three seed draws per fold
    Bs = 200_000
    Fz = PB.fold_draws("fx", "test.seeds", Bs)
    tS = const_tab([(70, 70, 80)] * 5, Bs); tG = const_tab([(73, 73, 63)] * 5, Bs)
    com = {f: [0, 1, 2] for f in range(5)}
    pick = PB.seed_paired_pick(np.random.default_rng(7), com, Fz)
    a1, v1 = PB.fold_paired_arm(tS, Fz, pick); a2, v2 = PB.fold_paired_arm(tG, Fz, pick)
    pr = PB.replicate_pick(np.random.default_rng(8), {f: 3 for f in range(5)}, Fz)
    pg = PB.replicate_pick(np.random.default_rng(9), {f: 3 for f in range(5)}, Fz)
    b1, w1 = PB.fold_paired_arm(tS, Fz, pr); b2, w2 = PB.fold_paired_arm(tG, Fz, pg)
    check("6.2 seed fixture: both points +3.67", close(100 * (a1 - a2), 11 / 3, 1e-9) and close(100 * (b1 - b2), 11 / 3, 1e-9))
    qp, qi = np.percentile(100 * (v1 - v2), 2.5), np.percentile(100 * (w1 - w2), 2.5)
    exact_p = binom_cdf(1, 15, 1 / 3) < 0.025 < binom_cdf(2, 15, 1 / 3)
    exact_i = binom_cdf(4, 30, 1 / 3) < 0.025 < binom_cdf(5, 30, 1 / 3)
    check("6.2 seed fixture: exact quantile -0.33 paired (k = 2 of 15) and +0.33 independent (k = 5 of 30)",
          exact_p and exact_i and close(qp, -1 / 3, 1e-9) and close(qi, 1 / 3, 1e-9), f"{qp} {qi}")
    # 6.5 D fixture: S = G = (70, 70, 70, 80, 80), R = (85, 85, 85, 75, 75)
    S5, R5 = (70, 70, 70, 80, 80), (85, 85, 85, 75, 75)
    s_, ds_ = PB.fold_paired_arm(const_tab(S5, B), F); r_, dr_ = PB.fold_paired_arm(const_tab(R5, B), F)
    D = 100 * (2 * dr_ - 2 * ds_)
    check("6.5 D fixture: point +14, shared fold indices 2.5% quantile -2",
          close(100 * (2 * r_ - 2 * s_), 14.0) and close(np.percentile(D, 2.5), -2.0, 1e-9))
    pk = np.array([binom_cdf(k, 5, 0.4) - (binom_cdf(k - 1, 5, 0.4) if k else 0) for k in range(6)])
    dist = {}
    for kr, ks, kg in itertools.product(range(6), repeat=3):
        v = 30 - 4 * kr - 2 * ks - 2 * kg; dist[v] = dist.get(v, 0) + pk[kr] * pk[ks] * pk[kg]
    cum = 0.0; q_ind = None
    for v in sorted(dist):
        cum += dist[v]
        if cum >= 0.025:
            q_ind = v; break
    check("6.5 D fixture: independent fold draws per arm give an exact 2.5% quantile of +4", q_ind == 4, f"{q_ind}")
    # 6.5 balanced fixture
    tS = {0: np.stack([np.full(B + 1, .9)] * 3)}; tG = {0: np.full((1, B + 1), .9)}
    for f in range(1, 5):
        tS[f] = np.full((1, B + 1), .6); tG[f] = np.full((1, B + 1), .6)
    filemean = 100 * (np.mean(np.concatenate([tS[f][:, 0] for f in range(5)])) - np.mean([tG[f][0, 0] for f in range(5)]))
    com = {f: [0] for f in range(5)}
    sel = {f: tS[f][:1] for f in range(5)}
    pk_ = PB.seed_paired_pick(np.random.default_rng(1), com, F)
    bp, bd = PB.fold_paired_arm(sel, F, pk_); gp, gd = PB.fold_paired_arm(tG, F, pk_)
    check("6.5 balanced fixture: file mean +6.86, balanced point and every draw 0",
          close(filemean, 48 / 7, 1e-9) and close(100 * (bp - gp), 0.0) and np.all(bd - gd == 0))
    # 6.6 H1 common seeds: S seeds 0, 1 at .75/.85, PG seeds 0, 2 at .75/.65, five identical folds
    tS = {f: np.stack([np.full(B + 1, .75), np.full(B + 1, .85)]) for f in range(5)}
    tP = {f: np.stack([np.full(B + 1, .75), np.full(B + 1, .65)]) for f in range(5)}
    a, _ = PB.fold_paired_arm(tS, F); b, _ = PB.fold_paired_arm(tP, F)
    c1, cd1 = PB.fold_paired_arm({f: tS[f][:1] for f in range(5)}, F); c2, cd2 = PB.fold_paired_arm({f: tP[f][:1] for f in range(5)}, F)
    check("6.6 common-seed fixture: all-available +10, common-seed 0 with every draw 0",
          close(100 * (a - b), 10.0, 1e-9) and close(100 * (c1 - c2), 0.0) and np.all(cd1 - cd2 == 0))
    # 6.6 population fixture: 0.20 points^2 over a new population, 0.01 expected conditional variance
    vnew, vcond = [], []
    for signs in itertools.product((-1.0, 1.0), repeat=5):
        c = np.array(signs); v = (c.sum() - c) / 4.0
        vnew.append(v.mean())
        _, dd = PB.fold_paired_mean({f: (v[f], np.full(B, v[f])) for f in range(5)}, F)
        vcond.append(dd.var())
    check("6.6 population fixture: 0.20 and 0.01 points^2", close(np.var(vnew), 0.20, 1e-12) and close(np.mean(vcond), 0.01, 1e-12),
          f"{np.var(vnew)} {np.mean(vcond)}")
    # 6.8 NaN rule and 6.9 Monte Carlo flag
    v = np.linspace(-1, 3, 1000); v16 = v.copy(); v16[:16] = np.nan; v10 = v.copy(); v10[:10] = np.nan
    s16, s10 = PB.summarize(v16, "auc_diff"), PB.summarize(v10, "auc_diff")
    nb = PB.nan_bound_ci(v16, "auc_diff")
    check("6.8: 16/1000 NaN draws flagged with bound intervals, 10/1000 (exactly 1%) not flagged",
          s16["nan_flag"] and s16["n_valid"] == 984 and s16["nan_bound_ci"] == nb and not s10["nan_flag"]
          and s10["nan_bound_ci"] is None
          and nb["low"] == [float(np.percentile(np.where(np.isnan(v16), -100.0, v16), q)) for q in (2.5, 97.5)]
          and nb["high"] == [float(np.percentile(np.where(np.isnan(v16), 100.0, v16), q)) for q in (2.5, 97.5)]
          and nb["low"][0] < s16["ci"][0] and nb["high"][1] > s16["ci"][1])
    p, n = PB.tail_share(np.r_[np.full(25, -1.0), np.full(975, 1.0)], +1)
    se, fl = PB.mc_flag(p, n); p2, n2 = PB.tail_share(np.r_[np.full(200, -1.0), np.full(800, 1.0)], +1)
    check("6.9: p = 0.025 flagged, p = 0.2 not; zero counts on the far side",
          close(p, 0.025) and fl and not PB.mc_flag(p2, n2)[1] and close(PB.tail_share(np.zeros(4), 1)[0], 1.0))
    # max-T: brute force and the incomplete-draw rule
    g = np.random.default_rng(3); Dm = g.normal(size=(2000, 4)) + np.array([1.0, 0.5, 0.2, 2.0]); pts = np.array([1.0, 0.5, 0.2, 2.0])
    mt = PB.maxT_lower(pts, Dm)
    se_ = Dm.std(0, ddof=1); c_ = np.percentile(((Dm - pts) / se_).max(1), 95)
    check("max-T: critical value and lower bounds equal the brute-force values",
          close(mt["critical_complete"], c_, 1e-12) and np.allclose(mt["lower_complete"], pts - c_ * se_)
          and close(mt["critical_inf"], c_, 1e-12))
    Dn = Dm.copy(); Dn[:30, 2] = np.nan
    mt2 = PB.maxT_lower(pts, Dn)
    check("max-T with incomplete draws: complete-draw count, +inf rule gives a larger critical value",
          mt2["n_complete"] == 1970 and mt2["critical_inf"] >= mt2["critical_complete"])
    Dn[:150, 1] = np.nan
    check("max-T: with more than 5% incomplete draws the +inf critical value is undefined",
          PB.maxT_lower(pts, Dn)["critical_inf"] is None)
    # replicate picks: one call, padding, order independence
    Fp = PB.fold_draws("fx", "test.pick", 50)
    pa = PB.replicate_pick(np.random.default_rng(5), {0: 1, 1: 3, 2: 2, 3: 3, 4: 1}, Fp)
    pb = PB.replicate_pick(np.random.default_rng(5), {4: 1, 3: 3, 2: 2, 1: 3, 0: 1}, Fp)
    n_of = np.array([1, 3, 2, 3, 1])[Fp]
    okpad = all(((pa[b, j] >= 0).sum() == n_of[b, j]) and pa[b, j][pa[b, j] >= 0].max() < n_of[b, j] for b in range(50) for j in range(5))
    check("replicate_pick: shape [B, 5, R_max], -1 beyond the fold's count, independent of dict order",
          pa.shape == (50, 5, 3) and okpad and np.array_equal(pa, pb))
    check("seed_paired_pick: empty intersection gives None",
          PB.seed_paired_pick(np.random.default_rng(1), {0: [0], 1: [], 2: [0], 3: [0], 4: [0]}, Fp) is None)
    # streams: fold draws reproduce rng_shared; v23 stream differs
    check("fold_draws = rng_shared(...).integers(0, 5, (B, 5)); the v2.3c stream differs",
          np.array_equal(PB.fold_draws("assist2017", "v24.h4", 20),
                         np.random.default_rng([2026, 22, PB._crc("assist2017"), PB._crc("v24.h4")]).integers(0, 5, (20, 5)))
          and not np.array_equal(PB.fold_draws("assist2017", "v24.h4", 20), PB.fold_draws("assist2017", "v24.h4", 20, stream="v23")))
    # rule 3 blocks: classes 5% / 50% / 45%, within-class differences +6 / +8 / +0.10, no difference across classes
    from fixtures_v24 import fixed_fold_aucs
    sS, sG, yy, cl = [], [], [], []
    for c, n, dlt in ((0, 100, 6.0), (1, 1000, 8.0), (2, 900, 0.10)):
        for arr, auc in ((sS, 0.5 + dlt / 100), (sG, 0.5)):
            pp, nn = fixed_fold_aucs(n, n, auc); arr.append(np.r_[pp, nn] + 10 * c)
        yy.append(np.r_[np.ones(n), np.zeros(n)]); cl.append(np.full(2 * n, c))
    sS, sG, yy, cl = map(np.concatenate, (sS, sG, yy, cl)); w = np.ones(len(yy))
    bS, bG = V.blocks_point(sS, yy, cl, w), V.blocks_point(sG, yy, cl, w)
    den = bS[..., 1].sum(); un = np.zeros((3, 3), bool); un[0, :] = un[:, 0] = True
    tot = 100 * (bS[..., 0].sum() - bG[..., 0].sum()) / den; cu = 100 * ((bS[..., 0] - bG[..., 0]) * un).sum() / den
    check("rule 3 blocks fixture: total S-G +2.03525, unseen blocks +0.015, contribution sentence not written",
          close(tot, 2.03525, 1e-9) and close(cu, 0.015, 1e-9) and (cu - (tot - cu)) < 0, f"{tot} {cu}")
    o = np.argsort(sS, kind="mergesort")
    check("blocks rebuild the weighted AUC (reference wauc) within 1e-12",
          close(bS[..., 0].sum() / den, wauc_np(sS, yy, w), 1e-12))
    paired_v24_tests()


def wauc_np(s, y, w):
    """weighted AUC by sorting, ties 1/2 (independent of kt_eval_common)"""
    pos = y > 0.5; sp, wp = s[pos], w[pos]; sn, wn = s[~pos], w[~pos]
    if wp.sum() == 0 or wn.sum() == 0:
        return np.nan
    o = np.argsort(sn, kind="mergesort"); sn, wn = sn[o], wn[o]; cw = np.r_[0.0, np.cumsum(wn)]
    lo = np.searchsorted(sn, sp, "left"); hi = np.searchsorted(sn, sp, "right")
    return float(np.sum(wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))) / (wp.sum() * wn.sum()))


# ----------------------------------------------------------------------------------------------- paired_v24 end to end
def write_fx(d, ds, B, spec, blocks=True, run_id=None, family="v21", nan_draws=None):
    """fitdraws file of fixed-learner fits: spec {(model, arm, mask, fold, seed, rdraw): auc in points or None (one
    class)}; blocks of the post mask are made consistent (all pairs in block (2, 2))"""
    run_id = run_id or (f"V24_FITDRAWS_{ds}" if family == "v21" else f"V24_FITDRAWS_CL_{ds}")   # the registered run names
    wr = V.FitdrawsWriter(d, run_id, ds, family, B, "w" * 64, "t" * 64)
    for (m, a, mk, f, s, rd), v in sorted(spec.items(), key=lambda kv: str(kv[0])):
        arr = np.full(B + 1, np.nan if v is None else v / 100.0)
        if nan_draws and (m, a, mk) in nan_draws:
            arr[1 + np.asarray(nan_draws[(m, a, mk)])] = np.nan
        blk = None
        if blocks and mk == "post" and a in ("S", "G"):
            blk = np.zeros((B + 1, 3, 3, 2)); blk[:, 2, 2, 1] = 100.0; blk[:, 2, 2, 0] = arr * 100.0
        wr.add(m, a, "70", f, s, rd, mk, arr, {"n_events": 10, "n_pos": 5 if v is not None else 10, "n_neg": 5 if v is not None else 0,
                                               "n_learners": 4}, "", "x" * 64, blocks=blk)
    return wr.close()


def paired_v24_tests():
    import paired_v24 as P
    import v24_schema as SC
    B = 400
    tmp = Path(tempfile.mkdtemp(prefix="v24b_"))
    try:
        spec = {}
        S5, G5 = (70, 70, 70, 80, 80), (71, 71, 71, 61, 61)
        for m in P.HEADLINE + ("qdkt", "ours", "qdktb", "cokt", "bestlrplus"):
            for f in range(5):
                for mk in ("post", "h4_10", "occ_0", "occ_10_99", "occ_100p"):
                    spec[(m, "S", mk, f, 0, None)] = S5[f]; spec[(m, "G", mk, f, 0, None)] = G5[f]
                spec[(m, "PG", "post", f, 0, None)] = G5[f]
        # akt: identical S and G within each fold, fold AUCs differ -> every registered H4 draw is exactly zero
        for f in range(5):
            for mk in ("post", "h4_10", "occ_0", "occ_10_99", "occ_100p"):
                spec[("akt", "S", mk, f, 0, None)] = spec[("akt", "G", mk, f, 0, None)] = 60 + 5 * f
        # sparsekt: one fold of the H4 mask with one class only -> not evaluable
        spec[("sparsekt", "S", "h4_10", 2, 0, None)] = None
        # cokt: fold 4 missing
        for k in [k for k in spec if k[0] == "cokt" and k[3] == 4]:
            del spec[k]
        write_fx(tmp, "nips_task34", B, spec)
        reg = tmp / "h3.tsv"
        reg.write_text("model\tbenchmark\tspecified_R_draws\nprobe\tnips_task34\tr70,r70b\n", encoding="utf-8")
        recs = P.main([str(tmp), "fx_run", "--out", str(tmp / "rec.json"), "--benchmarks", "nips_task34",
                       "--headline-json", str(tmp / "hl.json"), "--stats", "h4,headline_sg,h3d", "--h3-register", str(reg)])
        R = {r["record_key"]: r for r in recs}
        get = lambda sid, m, ver="fold_paired", ss="mixed": R.get(f"{sid}|nips_task34|70|{m}|S,G|h4_10|{ver}|{ss}")  # noqa: E731
        r = get("v24.h4", "simplekt")
        check("paired_v24 H4: point +7 from the fixed-learner fixture", r is not None and close(r["point"], 7.0, 1e-9))
        Fh = PB.fold_draws("nips_task34", "v24.h4", B)
        ref = 100 * (np.array([S5[f] - G5[f] for f in range(5)])[Fh].mean(1)) / 100
        ref_ci = PB.ci_v22(ref)[0]
        check("paired_v24 H4: interval equals an independent recomputation on the registered fold draw",
              r is not None and close(r["ci"][0], ref_ci[0], 1e-9) and close(r["ci"][1], ref_ci[1], 1e-9))
        r = get("v24.h4", "akt")
        check("6.2 fixture: S and G identical within folds, fold AUCs differ: every draw exactly zero",
              r is not None and r["ci"] == [0.0, 0.0] and r["point"] == 0.0)
        r = get("v24.h4", "sparsekt")
        check("4.3 fixture: a fold with one class makes the H4 cell not evaluable",
              r is not None and not r["evaluable"] and r["reason"] == "single_class_fold")
        r = get("v24.h4", "cokt")
        check("a missing fold makes the H4 cell not evaluable", r is not None and r["reason"] == "missing_fold")
        r23 = get("v24.h4", "simplekt", "fold_paired_v23stream")
        check("v2.3c stream sensitivity written next to the registered interval", r23 is not None and r23["evaluable"])
        d0 = R.get("v24.h4:D0|nips_task34|70|simplekt|S,G|occ_0|fold_paired|mixed")
        check("rule 3: D0 = U - F is zero when U and F are equal draw by draw", d0 is not None and d0["ci"] == [0.0, 0.0])
        mx = [r for k, r in R.items() if k.startswith("v24.h4:maxT32|nips_task34") and r["version"] == "fold_paired"]
        check("rule 3: max-T over the evaluable published implementations of l.136 (Best-LR+ in, CoKT out), missing listed",
              len(mx) == 1 and mx[0]["extra"]["missing"] == ["sparsekt"] and not any(c.startswith("cokt:") for c in mx[0]["extra"]["conditions"])
              and mx[0]["models"] == list(P.PUBLISHED8) and "bestlrplus" in P.PUBLISHED8 and len(mx[0]["extra"]["conditions"]) == 28)
        bu = R.get("v24.h4:blocks_unseen|nips_task34|70|simplekt|S,G|post|fold_paired|mixed")
        check("rule 3 blocks: rebuilt within 1e-8 and no unseen contribution when all pairs are familiar",
              bu is not None and bu["extra"]["rebuild_ok"] and bu["point"] == 0.0)
        hl = json.loads((tmp / "hl.json").read_text())
        med = R.get("v24.headline_sg:median|nips_task34|70|" + ",".join(P.HEADLINE) + "|S,G|post|fold_paired|mixed")
        check("headline median: not evaluable when a headline model (akt here has S = G) ... point is the median",
              med is not None and med["evaluable"] and close(med["point"], 7.0, 1e-9))
        check("headline json carries point and lower end for the title rule",
              hl["nips_task34"]["evaluable"] and close(hl["nips_task34"]["point"], med["point"]) and close(hl["nips_task34"]["lower"], med["ci"][0]))
        dr = R.get("v24.h3d|nips_task34|70|ours|S,R,G|post|fold_paired|common")
        check("6.5: a pair missing a specified R draw is not evaluable (missing_rdraw)",
              dr is not None and dr["reason"] == "missing_rdraw")
        # D fixture through paired_v24: S = G = (70,70,70,80,80), R = (85,85,85,75,75) for both R draws
        spec2 = {}
        for f in range(5):
            spec2[("ours", "S", "post", f, 0, None)] = (70, 70, 70, 80, 80)[f]; spec2[("ours", "G", "post", f, 0, None)] = (70, 70, 70, 80, 80)[f]
            for rd in ("r70", "r70b"):
                spec2[("ours", "R", "post", f, 0, rd)] = (85, 85, 85, 75, 75)[f]
        d2 = tmp / "d2"; write_fx(d2, "nips_task34", B, spec2, blocks=False)
        recs2 = P.main([str(d2), "fx_run", "--out", str(d2 / "rec.json"), "--benchmarks", "nips_task34", "--stats", "h3d",
                        "--h3-register", str(reg)])
        R2 = {r["record_key"]: r for r in recs2}
        dr = R2.get("v24.h3d|nips_task34|70|ours|S,R,G|post|fold_paired|common")
        FD = PB.fold_draws("nips_task34", "v24.h3d", B)
        refD = (np.array([30, 30, 30, -10, -10.0])[FD]).mean(1)
        check("6.5 D fixture through paired_v24: point +14 and the interval of the shared fold draw",
              dr is not None and close(dr["point"], 14.0, 1e-9) and close(dr["ci"][0], PB.ci_v22(refD)[0][0], 1e-9))
        # 6.7 thresholds: 7 identified schools (+25 learners without a school), exactly 10, exactly 30
        for ncl, exp10, exp30 in ((7, False, False), (10, True, False), (30, True, True)):
            d3 = tmp / f"sch{ncl}"
            wr = V.FitdrawsWriter(d3, "fx", "assist2009", "school", 20, "w" * 64, "t" * 64)
            for a_ in ("S", "G"):
                for f in range(5):
                    loo = {f"s{i}": (0.7 if a_ == "S" else 0.6) + 0.001 * i for i in range(ncl)} if ncl < 30 else None
                    if loo:
                        loo["s0"] = None                     # removing school s0 makes the statistic undefined
                    c_ = {"n_events": 100, "n_pos": 50, "n_neg": 50, "n_learners": 40, "n_clusters": ncl,
                          "n_learners_without_school": 25, "n_events_without_school": 30}
                    if loo:
                        c_["loo_points"] = loo
                    wr.add("akt", a_, "70", f, 0, None, "post", np.full(21, 0.7 if a_ == "S" else 0.6), c_, "", "x" * 64)
            wr.close()
            rc = P.main([str(d3), "fx_run", "--out", str(d3 / "rec.json"), "--benchmarks", "assist2009", "--stats", "cluster", "--src", "fx"])
            r = [x for x in rc if x["stat_id"] == "v24.cluster:S-G"]
            ok = len(r) == 1 and r[0]["point"] == ncl and r[0]["passes_rule"] is exp10 and r[0]["extra"]["passes_30"] is exp30
            if ncl < 30:
                ok = ok and r[0]["extra"]["loo_undefined_removals"] == ["s0"] and r[0]["extra"]["learners_without_school"] == 25 \
                    and close(r[0]["extra"]["share_events_without_school"], 0.3) and len(r[0]["extra"]["loo_points"]) == ncl - 1
            check(f"6.7 fixture: {ncl} identified schools -> 10-rule {exp10}, 30-rule {exp30}; leave-one-out range and undefined removal",
                  ok, str(r[0]["extra"] if r else None)[:300])
        class_tests(tmp, P)
        # rule 10, R/P/LP on common fits, joint share of D > 0, registered headline median
        spec3 = {}
        for f in range(5):
            for sd, sh in ((0, 0), (1, 10)):                       # seed 1 higher everywhere: must not enter the seed-0 R/P/LP cell
                for arm, v in (("S", 80), ("G", 74)):
                    spec3[("akt", arm, "post", f, sd, None)] = v + sh
                for rd in ("r70", "r70b", "r70c"):
                    spec3[("akt", "R", "post", f, sd, rd)] = 78 + sh
                    spec3[("akt", "R", "occ_0", f, sd, rd)] = 70; spec3[("akt", "R", "h4_10", f, sd, rd)] = 72
                spec3[("akt", "G", "occ_0", f, sd, None)] = 60; spec3[("akt", "G", "h4_10", f, sd, None)] = 70
            for M in ("P", "LP"):
                spec3[("akt", M, "post", f, 0, None)] = 78
        d3 = tmp / "d3"; write_fx(d3, "assist2017", B, spec3, blocks=False)
        reg3 = tmp / "h3b.tsv"; reg3.write_text("model\tbenchmark\tspecified_R_draws\nakt\tassist2017\tr70,r70b,r70c\n", encoding="utf-8")
        bpf = tmp / "bp.tsv"; bpf.write_text("benchmark\tarm\tpasses\nassist2017\tP\tyes\nassist2017\tLP\tyes\n", encoding="utf-8")
        r3 = P.main([str(d3), "fx3", "--out", str(d3 / "rec.json"), "--benchmarks", "assist2017", "--stats", "rule10,rplp,dshare",
                     "--h3-register", str(reg3), "--balance-pass", str(bpf)])
        R3 = {(r["stat_id"], tuple(r["arms"])): r for r in r3}
        rg = R3.get(("v24.rule10:rg_unseen_minus_fam", ("R", "G")))
        check("rule 10 fixture: R-G unseen (+10) minus R-G familiar (+2) = +8 in every draw", rg is not None and close(rg["point"], 8.0, 1e-9)
              and rg["ci"] == [8.000000000000004, 8.000000000000004] or (rg is not None and abs(rg["ci"][0] - 8) < 1e-9 and abs(rg["ci"][1] - 8) < 1e-9))
        dd = [R3.get(("v24.rplp", ("S", M, "G"))) for M in ("R", "P", "LP")]
        dp = R3.get(("v24.rplp:DP-DR", ("S", "P", "R", "G")))
        check("6.5 R/P/LP fixture: seed-0 .80/.74/.78/.78/.78 give D = +2 for all three (higher other seeds ignored); D_P - D_R = 0",
              all(x is not None and close(x["point"], 2.0, 1e-9) for x in dd) and dp is not None and close(dp["point"], 0.0, 1e-9))
        sh = R3.get(("v24.dshare", ("S", "R", "G")))
        check("6.5 joint share: one roster pair with point D = +2 gives point share 1; per-draw shares are 0 or 1 with the replicates resampled",
              sh is not None and sh["point"] == 1.0 and sh["extra"]["n_pairs"] == 1 and 0.0 <= sh["extra"]["p_share_above_half"] <= 1.0
              and sh["ci"][0] in (0.0, 1.0) and sh["ci"][1] == 1.0)
        # 6.5 copy-model fixture: a copy that differs only by its R row sample (same values) has the same sign as the
        # original in every draw, and the distribution of the positive share equals that of the single-model fixture
        def dsh(models_):
            sp = {}
            for mm in models_:
                for f in range(5):
                    sp[(mm, "S", "post", f, 0, None)] = 80; sp[(mm, "G", "post", f, 0, None)] = 74
                    for rd, v in (("r70", 79), ("r70b", 75), ("r70c", 78)):      # D = +4, -4, +2 by R draw
                        sp[(mm, "R", "post", f, 0, rd)] = v
            dd_ = tmp / f"ds_{len(models_)}"; write_fx(dd_, "assist2017", B, sp, blocks=False)
            rf = tmp / f"ds_{len(models_)}.tsv"
            rf.write_text("model\tbenchmark\tspecified_R_draws\n" + "".join(f"{mm}\tassist2017\tr70,r70b,r70c\n" for mm in models_), encoding="utf-8")
            rr = P.main([str(dd_), "fxd", "--out", str(dd_ / "rec.json"), "--benchmarks", "assist2017", "--stats", "dshare", "--h3-register", str(rf)])
            return [r for r in rr if r["stat_id"] == "v24.dshare"][0]
        one, two = dsh(["dkt"]), dsh(["dkt", "sakt"])
        check("6.5 dshare copy-model fixture: the copy has the original's sign in every draw (shares only 0 or 1) and the share distribution equals the single model's",
              set(two["extra"]["share_distribution"]) <= {"0.0", "1.0"} and two["extra"]["share_distribution"] == one["extra"]["share_distribution"]
              and two["ci"] == one["ci"] and two["extra"]["p_share_above_half"] == one["extra"]["p_share_above_half"]
              and 0 < one["extra"]["p_share_above_half"] < 1, str((one["extra"]["share_distribution"], two["extra"]["share_distribution"])))
        rg10 = [r for r in r3 if r["stat_id"] == "v24.rule10:rg_unseen_minus_fam"]
        check("rule 10 output states that no pooled combination is registered", rg10 and "reported per cell only" in rg10[0]["extra"]["pooled"])
        hm = [r for r in recs if r["stat_id"] == "v24.headline_sg:median" and r["version"] == "registered"]
        check("registered headline median: median of the replicate-pooled model points (+7 here), point only as l.353 registers",
              len(hm) == 1 and close(hm[0]["point"], 7.0, 1e-9) and hm[0]["ci"] is None and "l.353" in hm[0]["extra"]["interval"])
        guard_tests(tmp, d2)
        review_tests(tmp, P)
        try:
            P.load_h3_register(HERE.parent / "registration" / "h3_register.tsv", registered=True); ok_reg = True
        except SystemExit:
            ok_reg = False
        try:
            P.load_h3_register(reg, registered=True); ok_bad = False
        except SystemExit as e:
            ok_bad = "SCHEMA" in str(e)
        check("h3_register.tsv (repository file) hash-checked at load in registered runs: the registered file passes, another stops",
              ok_reg and ok_bad)
        allrec = SC.load_records(tmp / "rec.json")
        check("every record of the run validates against S4", all(not SC.validate_stat_record(x) for x in allrec) and len(allrec) > 20)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def review_tests(tmp, P):
    """fixtures of the independent review (2026-12-13): B1 default sources, B3 fold correspondence, F7 headline list,
    B4 missing headline model / AKT fold without a common seed / NaN draws, and the v2.3c fold draw"""
    import params as PR
    import pandas as pd
    check("F7: the headline models come from registered_params.yaml (lists.headline_models), same set of six",
          P.HEADLINE == tuple(PR.get("lists.headline_models")) and len(set(P.HEADLINE)) == 6)
    B = 300; S5, G5 = (70, 70, 70, 80, 80), (71, 71, 71, 61, 61)
    def base_spec(val_s=S5, val_g=G5, models=None):
        sp = {}
        for m in (models or P.HEADLINE):
            for f in range(5):
                for sd in ((0, 1) if m in P.ORIG4 else (0,)):
                    sp[(m, "S", "post", f, sd, None)] = val_s[f]; sp[(m, "G", "post", f, sd, None)] = val_g[f]
                    sp[(m, "PG", "post", f, sd, None)] = val_g[f]
        return sp
    # B1: every family and run in one directory, main without --src
    d = tmp / "b1"
    write_fx(d, "nips_task34", B, base_spec(), blocks=False, run_id="V24_FITDRAWS_nips_task34")
    write_fx(d, "nips_task34", B, base_spec(val_s=(90,) * 5), blocks=False, run_id="V24_FITDRAWS_CL_nips_task34")
    write_fx(d, "nips_task34", 50, base_spec(), blocks=False, run_id="V24_FITDRAWS_CL_nips_task34", family="learner_item")
    write_fx(d, "nips_task34", 50, base_spec(val_s=(95,) * 5), blocks=False, run_id="h5_q50_v24_h5_s0", family="learner_item")
    try:
        rc = P.main([str(d), "b1", "--out", str(d / "rec.json"), "--benchmarks", "nips_task34", "--stats", "headline_sg,main25"]); err = ""
    except SystemExit as e:
        rc, err = [], str(e)
    med = [r for r in rc if r["stat_id"] == "v24.headline_sg:median" and r["version"] == "fold_paired"]
    li = [r for r in rc if r["version"] == "learner_item"]
    check("B1: without --src, v21 from V24_FITDRAWS_<ds> and learner_item from V24_FITDRAWS_CL_<ds>, never the H5 file",
          len(med) == 1 and close(med[0]["point"], 7.0, 1e-9) and li and all(r["B"] == 50 for r in li if r["evaluable"])
          and all(close(r["point"], 7.0, 1e-9) for r in li if r["evaluable"] and r["models"] == ["akt"]), err)
    # B4: a missing headline model; an AKT fold without a common seed; NaN draws
    sp = base_spec(); [sp.pop(k) for k in [k for k in sp if k[0] == "dkt"]]
    d4 = tmp / "b4a"; write_fx(d4, "assist2017", B, sp, blocks=False)
    r4 = P.main([str(d4), "b4", "--out", str(d4 / "rec.json"), "--benchmarks", "assist2017", "--stats", "headline_sg"])
    m4 = [r for r in r4 if r["stat_id"] == "v24.headline_sg:median" and r["version"] == "fold_paired"][0]
    check("B4: a missing headline model makes the median not evaluable (missing_cell) and the title input not evaluable",
          not m4["evaluable"] and m4["reason"] == "missing_cell" and "dkt" in m4["reason_detail"])
    sp = base_spec(); sp.pop(("akt", "G", "post", 2, 0, None)); sp.pop(("akt", "S", "post", 2, 1, None))   # fold 2: S {0}, G {1}
    d5 = tmp / "b4b"; write_fx(d5, "assist2017", B, sp, blocks=False)
    r5 = P.main([str(d5), "b4", "--out", str(d5 / "rec.json"), "--benchmarks", "assist2017", "--stats", "headline_sg"])
    a5 = [r for r in r5 if r["stat_id"] == "v24.headline_sg" and r["models"] == ["akt"] and r["version"] == "fold_paired"][0]
    m5 = [r for r in r5 if r["stat_id"] == "v24.headline_sg:median" and r["version"] == "fold_paired"][0]
    check("B4: an AKT fold without a seed common to S and G is not evaluable (empty_seed_intersection), and so is the median",
          a5["reason"] == "empty_seed_intersection" and not m5["evaluable"])
    nd = {("sakt", "S", "post"): list(range(0, 300, 25))}                 # 12 of 300 draws NaN (4%)
    d6 = tmp / "b4c"; write_fx(d6, "assist2017", B, base_spec(), blocks=False, nan_draws=nd)
    r6 = P.main([str(d6), "b4", "--out", str(d6 / "rec.json"), "--benchmarks", "assist2017", "--stats", "headline_sg"])
    m6 = [r for r in r6 if r["stat_id"] == "v24.headline_sg:median" and r["version"] == "fold_paired"][0]
    s6 = [r for r in r6 if r["stat_id"] == "v24.headline_sg" and r["models"] == ["sakt"] and r["version"] == "fold_paired"][0]
    check("B4: NaN draws are dropped and counted (n_nan, nan_flag above 1%, bound intervals); the median draw is NaN where a model's is",
          s6["n_nan"] > 0 and s6["nan_flag"] and s6["nan_bound_ci"] is not None and m6["n_nan"] == s6["n_nan"] and m6["nan_flag"]
          and m6["n_valid"] + m6["n_nan"] == B, f"{s6['n_nan']} {m6['n_nan']}")
    # B3: fold correspondence from the split metadata
    kit = tmp / "kitc"
    for rel, rows in (("ours_data/assist2017", [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4)]),
                      ("pykt-toolkit/data/assist2017_gt70", [(1, 0), (2, 1), (3, 2), (4, 4), (5, 3)]),        # learners 4, 5 swapped
                      ("pykt-toolkit/data/assist2017_pg70u", [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (90, 2)])):
        (kit / rel).mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"fold": f, "uid": u, "questions": "1,2"} for u, f in rows]).to_csv(kit / rel / "train_valid_sequences_quelevel.csv", index=False)
    pd.DataFrame([{"fold": -1, "uid": 90, "questions": "1,2,-1", "concepts": "1,1,-1", "responses": "1,0,-1", "timestamps": "1,2,-1",
                   "selectmasks": "1,1,-1"}]).to_csv(kit / "ours_data/assist2017/test_sequences_quelevel.csv", index=False)
    d7 = tmp / "b3"; write_fx(d7, "assist2017", B, base_spec(), blocks=False)
    r7 = P.main([str(d7), "b3", "--out", str(d7 / "rec.json"), "--benchmarks", "assist2017", "--stats", "headline_sg,headline_spg,h1",
                 "--kit", str(kit)])
    sg = [r for r in r7 if r["stat_id"] == "v24.headline_sg:median" and r["version"] == "fold_paired"][0]
    spg = [r for r in r7 if r["stat_id"] == "v24.headline_spg:median"][0]
    h1 = [r for r in r7 if r["stat_id"] == "v24.h1" and r["version"] == "fold_paired"]
    check("B3: S/G folds that do not correspond make every headline S-G record not evaluable (missing_fold); S/PG folds that "
          "correspond leave S-PG and H1 evaluable",
          not sg["evaluable"] and sg["reason"] == "missing_fold" and "fold correspondence" in sg["reason_detail"]
          and spg["evaluable"] and spg["extra"]["fold_correspondence"]["ok"] and all(r["extra"]["fold_correspondence"]["ok"] for r in h1))
    d8 = tmp / "b3r"; write_fx(d8, "assist2017", 1000, base_spec(), blocks=False)
    try:
        P.main([str(d8), "b3r", "--out", str(d8 / "rec.json"), "--benchmarks", "assist2017", "--stats", "headline_sg", "--registered"]); stopped = ""
    except SystemExit as e:
        stopped = str(e)
    finally:
        P.REGISTERED = False
    check("B3: a registered run without --kit stops (the fold-correspondence check is required)", "SCHEMA" in stopped and "--kit" in stopped, stopped)
    # N8 (decision log D-56): H1's common-seed column and the 25 main-table cells (rule 7) share the fold draw, so a failed
    # fold-correspondence check makes them missing_fold like the other entries of section 6.6
    kit2 = tmp / "kitd"
    for rel, rows in (("ours_data/assist2017", [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4)]),
                      ("pykt-toolkit/data/assist2017_gt70", [(1, 0), (2, 1), (3, 2), (4, 4), (5, 3)]),        # S/G: learners 4, 5 swapped
                      ("pykt-toolkit/data/assist2017_pg70u", [(1, 0), (2, 1), (3, 2), (4, 4), (5, 3), (90, 2)])):  # S/PG too
        (kit2 / rel).mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"fold": f, "uid": u, "questions": "1,2"} for u, f in rows]).to_csv(kit2 / rel / "train_valid_sequences_quelevel.csv", index=False)
    shutil.copy(kit / "ours_data/assist2017/test_sequences_quelevel.csv", kit2 / "ours_data/assist2017/test_sequences_quelevel.csv")
    d9 = tmp / "n8"; write_fx(d9, "assist2017", B, base_spec(), blocks=False)
    r9 = P.main([str(d9), "n8", "--out", str(d9 / "rec.json"), "--benchmarks", "assist2017", "--stats", "h1,main25", "--kit", str(kit2)])
    cs9 = [r for r in r9 if r["stat_id"] == "v24.h1" and r["version"] == "common_seed" and r["models"] == ["dkt"]]
    m25 = [r for r in r9 if r["stat_id"] == "v24.main25" and r["models"] == ["akt"]]
    check("N8: failed fold correspondence makes H1's common-seed column and the main-table (rule 7) cells missing_fold",
          len(cs9) == 1 and cs9[0]["reason"] == "missing_fold" and "fold correspondence" in (cs9[0]["reason_detail"] or "")
          and len(m25) == 1 and m25[0]["reason"] == "missing_fold" and not m25[0]["evaluable"]
          and m25[0]["extra"]["fold_correspondence"]["ok"] is False,
          f"{[(r['reason'], r.get('reason_detail')) for r in cs9 + m25]}")
    d10 = tmp / "n8ok"; write_fx(d10, "assist2017", B, base_spec(), blocks=False)
    r10 = P.main([str(d10), "n8ok", "--out", str(d10 / "rec.json"), "--benchmarks", "assist2017", "--stats", "h1,main25"])
    check("N8: without --kit (fixtures) the common-seed column and main-table cells are computed as before",
          all(r["evaluable"] for r in r10 if r["stat_id"] == "v24.main25" and r["models"] == ["akt"])
          and all(r["evaluable"] for r in r10 if r["stat_id"] == "v24.h1" and r["version"] == "common_seed" and r["models"] == ["dkt"]))
    # v2.3c fold draw: the multiplicities of p1x_foldboot.multiplicities(5, B, benchmark, "folds")
    F23 = PB.fold_draws_v23("assist2017", 200)
    M = np.random.default_rng([2026, 23, PB._crc("assist2017"), PB._crc("folds")]).multinomial(5, np.full(5, 0.2), size=200)
    check("v2.3c fold draw = p1x_foldboot's fold multiplicities written as slots", np.array_equal(np.stack([np.bincount(r, minlength=5) for r in F23]), M))


def guard_tests(tmp, fdir):
    """V24_MANIFEST in paired_v24.py: fitdraws read through manifest_guard (hash and binding), finish() before output"""
    import hashlib as hl
    files = sorted(p for p in Path(fdir).iterdir() if p.name.startswith("fitdraws__"))
    def setup(tag, drop_last=False, extra_bound=False):
        man = {"schema": "S8/1", "entries": [{"entry_id": f"m:{p.name}", "path": p.name, "kind": "derived",
                                              "sha256": hl.sha256(p.read_bytes()).hexdigest()} for p in files]}
        if extra_bound:
            man["entries"].append({"entry_id": "m:other", "path": "other.npy", "kind": "derived", "sha256": "0" * 64})
        mp = tmp / f"man_{tag}.json"; mp.write_text(json.dumps(man), encoding="utf-8")
        exp = [e["entry_id"] for e in man["entries"]]
        bp = tmp / f"bind_{tag}.json"
        bp.write_text(json.dumps({"schema": "S8b/1", "manifest_sha256": hl.sha256(mp.read_bytes()).hexdigest(),
                                  "runs": {"G": {"expected_entries": exp, "statistics": {}}}}), encoding="utf-8")
        env = dict(os.environ, V24_MANIFEST=str(mp), V24_BINDING=str(bp), V24_RUN_ID="G", V24_SNAPSHOT=str(fdir))
        r = subprocess.run([sys.executable, "-I", str(HERE.parent / "analysis" / "paired_v24.py"), str(fdir), "G", "--out",
                            str(tmp / f"g_{tag}.json"), "--benchmarks", "nips_task34", "--stats", "h3d", "--h3-register",
                            str(tmp / "h3.tsv")], env=env, capture_output=True, text=True)
        return r
    ok = setup("ok")
    bad_count = setup("count", extra_bound=True)
    raw = files[0].read_bytes(); files[0].write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))   # one byte changed after the manifest
    r = subprocess.run([sys.executable, "-I", str(HERE.parent / "analysis" / "paired_v24.py"), str(fdir), "G", "--out", str(tmp / "g_h.json"),
                        "--benchmarks", "nips_task34", "--stats", "h3d", "--h3-register", str(tmp / "h3.tsv")],
                       env=dict(os.environ, V24_MANIFEST=str(tmp / "man_ok.json"), V24_BINDING=str(tmp / "bind_ok.json"), V24_RUN_ID="G",
                                V24_SNAPSHOT=str(fdir)), capture_output=True, text=True)
    files[0].write_bytes(raw)
    check("guard in paired_v24: bound and unchanged files pass; a changed file stops HASH; an unread bound entry stops COUNT (no output)",
          ok.returncode == 0 and (tmp / "g_ok.json").exists() and r.returncode != 0 and "HASH" in r.stderr + r.stdout
          and not (tmp / "g_h.json").exists() and bad_count.returncode != 0 and "COUNT" in bad_count.stderr + bad_count.stdout
          and not (tmp / "g_count.json").exists(), (ok.stderr + r.stderr + bad_count.stderr)[-600:])


def class_tests(tmp, P):
    """section 6.7 classes: make_class_map on synthetic raw files, and stat_class on synthetic class caches"""
    import pandas as pd
    import make_class_map as MCM
    from zoneinfo import ZoneInfo
    import datetime as dt
    # two learners (UserId 11, 22), modal classes A and B; each has one answer in class C
    rows = {11: [("A", 1), ("A", 2), ("C", 3), ("A", 4)], 22: [("B", 1), ("C", 2), ("B", 3), ("B", 4)]}
    base = dt.datetime(2020, 2, 1, 9, 0, 0)
    ra, am, te = [], [], []
    aid = 100
    for k, (u, evs) in enumerate(rows.items()):
        qs, ts = [], []
        for j, (g, qq) in enumerate(evs):
            when = base + dt.timedelta(minutes=10 * j + 100 * k)
            ms = int(when.replace(tzinfo=ZoneInfo("America/New_York")).timestamp() * 1000)
            ra.append((qq, u, aid)); am.append((aid, when.strftime("%Y-%m-%d %H:%M:%S.000"), {"A": 7, "B": 8, "C": 9}[g])); aid += 1
            qs.append(str(qq - 1)); ts.append(str(ms))
        te.append({"uid": k, "questions": ",".join(qs + ["-1"]), "timestamps": ",".join(ts + ["-1"])})
    keyid = {"questions": {str(q): q - 1 for q in range(1, 5)}, "uid": {"11": 0, "22": 1}}
    cm, summ = MCM.link(pd.DataFrame(ra, columns=["QuestionId", "UserId", "AnswerId"]),
                        pd.DataFrame(am, columns=["AnswerId", "DateAnswered", "GroupId"]), pd.DataFrame(te), keyid)
    c9 = cm[cm["class"] == "9"]
    check("6.7 class fixture: two learners with different modal classes, one answer each from class C; removing C removes exactly those two answers",
          summ["convention"] == "America/New_York" and summ["linked"] == 8 and list(cm.groupby("uid")["modal_class"].first()) == ["7", "8"]
          and len(c9) == 2 and set(c9["uid"]) == {0, 1} and summ["learners_multi_group"] == 2 and summ["modal_ties"] == 0, str(summ))
    # stat_class: H6 flip under the class version, versions and threshold records
    B = 50
    for fam in ("class_modal", "class_actual", "class_actual_modal"):
        wr = V.FitdrawsWriter(tmp / "cls", "fx", "nips_task34", fam, B, "w" * 64, "t" * 64)
        for m, (aS, aP) in (("bestlrplus", (70, 75)), ("qdkt", (72, 73)), ("qdktb", (69, 70))):
            for arm, v in (("S", aS), ("PG", aP), ("G", aS - 1)):
                for f in range(5):
                    for mk in ("post", "h4_10", "seg_pre", "seg_post"):
                        wr.add(m, arm, "70", f, 0, None, mk, np.full(B + 1, v / 100), {"n_events": 50, "n_pos": 25, "n_neg": 25,
                               "n_learners": 20, "n_clusters": 12, "n_learners_without_school": 0, "n_events_without_school": 0}, "", "x" * 64)
        wr.close()
    rc = P.main([str(tmp / "cls"), "fx_cls", "--out", str(tmp / "cls" / "rec.json"), "--benchmarks", "nips_task34", "--stats", "class", "--src", "fx"])
    fl = {(r["models"][1], r["version"]): r["point"] for r in rc if r["stat_id"] == "v24.class.h6:flip"}
    th = [r for r in rc if r["stat_id"] == "v24.cluster:S-G" and r["mask"] == "seg_pre" and r["version"] == "class_actual"]
    check("6.7 class versions: H6 flips (qdkt yes, qdktb no) in all three versions, H4 and segment records, 12 classes pass 10 and not 30",
          fl.get(("qdkt", "class_actual")) == 1.0 and fl.get(("qdktb", "class_actual")) == 0.0 and fl.get(("qdkt", "class_modal")) == 1.0
          and fl.get(("qdkt", "sensitivity")) == 1.0 and any(r["stat_id"] == "v24.h4" and r["version"] == "class_actual" for r in rc)
          and any(r["stat_id"] == "v24.class.seg:diff" for r in rc) and len(th) == 3 and all(r["passes_rule"] and not r["extra"]["passes_30"] for r in th),
          str(fl))


# ----------------------------------------------------------------------------------------------- kit tests (numba)
def kit_tests(a):
    from fixtures_v24 import make_kit
    import paired_v24 as P_
    WD = Path(a.workdir).resolve()
    if WD.exists():
        shutil.rmtree(WD)
    WD.mkdir(parents=True)
    kit = WD / "kit"
    info = make_kit(kit, benchmarks=("assist2017", "nips_task34"), models=("ours", "akt", "qdkt", "bestlrplus"),
                    arms=("S", "G", "PG", "R"), seeds=(0, 1), r_draws=("r70", "r70b", "r70c"),
                    kinds={("akt", "S"): "perfect", ("akt", "G"): "const", ("qdkt", "S", 3): "inv"})
    SC_ = WD / "scripts"; SC_.mkdir()
    for d, src in (("new", a.gt), ("old", a.gt_old)):
        (SC_ / d).mkdir()
        shutil.copy(src, SC_ / d / "gt_analyze3.py")
        for helper in ("kt_eval_common.py", "kt26_significance.py", "v24_io.py", "paired_boot.py", "v24_schema.py", "manifest_guard.py"):
            for base in (Path(a.gt).parent, HERE.parent / "analysis"):
                if (base / helper).exists():
                    shutil.copy(base / helper, SC_ / d / helper); break
    pd_ = __import__("pandas")
    pd_.read_csv(kit / "school_map.csv").to_csv(WD / "school_map.csv", index=False)

    def run(which, env_extra, tag):
        env = {k: v for k, v in os.environ.items() if k not in SWITCHES}
        env.update(env_extra); env["NUMBA_CACHE_DIR"] = str(WD / f"numba_{which}")
        r = subprocess.run([a.py, "-I", "gt_analyze3.py", str(kit), "70", str(a.B)], cwd=SC_ / which, env=env,
                           capture_output=True, text=True)
        js = kit / "ours_results" / "gt" / f"gt_paired3_q70{env_extra.get('OUT_SUFFIX', '')}.json"
        data = js.read_bytes() if js.exists() else b""
        if js.exists():
            js.unlink()
        return r.returncode, r.stdout, data, r.stderr[-2000:]
    sets = {"none": {},
            "runA": {"EXTRA_DS": "", "ONLY_DS": "", "H4": "1", "H4_UNSEEN": "1", "H4_DECOMP": "1", "DECOMP_CI": "r,p",
                     "BESTLR": "1", "ASSERT_KEYS": "1", "OUT_SUFFIX": "_A"},
            "runA2": {"H4": "1", "WITHIN_ITEM": "1", "CLUSTER_CI": "item,school", "CL_B": "60", "BESTLR": "1",
                      "SCHOOL_MAP": str(WD / "school_map.csv"), "OUT_SUFFIX": "_A2"}}
    sets["runA"] = {k: v for k, v in sets["runA"].items() if v}
    outs = {}
    for name, env in sets.items():
        old = run("old", env, name); new = run("new", env, name)
        check(f"byte identity, switches '{name}', every v2.4 switch off: exit, stdout and JSON",
              old[0] == 0 and new[0] == 0 and old[1] == new[1] and old[2] == new[2] and len(old[2]) > 0, old[3] + new[3])
        fdir = WD / f"fitdraws_{name}"
        fd = run("new", dict(env, FITDRAWS_OUT=str(fdir), V24_RUN_ID=f"t_{name}"), name)
        check(f"FITDRAWS_OUT changes no byte of stdout or JSON ('{name}')", fd[0] == 0 and fd[1] == old[1] and fd[2] == old[2], fd[3])
        outs[name] = fdir
        if name == "runA":                                   # A-R2 mirror records
            regf = WD / "reg_runA.json"
            rg = run("new", dict(env, V24_REG_OUT=str(regf), V24_RUN_ID="t_reg"), name)
            check("V24_REG_OUT changes no byte of stdout or JSON (run A switches)", rg[0] == 0 and rg[1] == old[1] and rg[2] == old[2], rg[3])
            import v24_schema as SC0
            js = json.loads(old[2]); recs = SC0.load_records(regf); ok = len(recs) > 0; kinds = set()
            for r in recs:
                mm = js[r["benchmark"]]["models"][r["models"][0]]; kinds.add(r["stat_id"])
                src = {"v24.reg.h1": lambda: (mm["contrasts"]["std-pgu"]["value"], mm["contrasts"]["std-pgu"]["ci"]),
                       "v24.reg.h2": lambda: (mm["contrasts"]["std-gt"]["value"], mm["contrasts"]["std-gt"]["ci"]),
                       "v24.reg.h3": lambda: (mm["decomposition"]["r"]["D"], mm["decomposition"]["r"]["D_ci"]),
                       "v24.reg.h4v2": lambda: (mm["h4_seen"]["value"], mm["h4_seen"]["ci"])}[r["stat_id"]]()
                good = (not r["evaluable"]) or (r["point"] == src[0] and r["ci"] == list(src[1]) and r["tail_share"] is not None
                                                and 0.0 <= r["tail_share"] <= 1.0
                                                and r["tail_direction"] == (1 if r["stat_id"] != "v24.reg.h3" or r["point"] >= 0 else -1)
                                                and (r["tail_direction"] < 0 or r["ci"][0] > 0 or r["tail_share"] > 0.0))
                if not good and ok:
                    bad = (r["record_key"], r["point"], src[0], r["ci"], src[1], r["tail_share"])
                ok = ok and good
            check("A-R2 mirror records: points and intervals bit-identical to the JSON, tail shares present, all four kinds",
                  ok and kinds == {"v24.reg.h1", "v24.reg.h2", "v24.reg.h3", "v24.reg.h4v2"}, str(sorted(kinds)) + (str(bad) if not ok else ""))
    # section 6.7 class families on the kit (synthetic classes): byte identity and an independent recomputation
    import pandas as pd
    te_ = pd.read_csv(kit / "ours_data" / "nips_task34" / "test_sequences_quelevel.csv"); rows_ = []
    for i, (u, qs) in enumerate(zip(te_["uid"], te_["questions"].astype(str))):
        for p_, v_ in enumerate(qs.split(",")):
            if v_ != "-1":
                rows_.append(("nips_task34", i, p_, int(u), "g9" if (i + p_) % 5 == 0 else f"g{int(u) % 4}", f"g{int(u) % 4}"))
    pd.DataFrame(rows_, columns=["dataset", "row", "pos", "uid", "class", "modal_class"]).to_csv(WD / "class_map.csv", index=False)
    envc = {"ONLY_DS": "nips_task34", "H4": "1", "BESTLR": "1", "CL_B": "40", "OUT_SUFFIX": "_C"}
    oc = run("old", envc, "cls"); fdc = WD / "fitdraws_cls"
    nc = run("new", dict(envc, FITDRAWS_OUT=str(fdc), V24_RUN_ID="t_cls", CLASS_MAP=str(WD / "class_map.csv")), "cls")
    check("CLASS_MAP with FITDRAWS_OUT changes no byte of stdout or JSON", nc[0] == 0 and nc[1] == oc[1] and nc[2] == oc[2], nc[3])
    test_ = V.load_test(kit, "nips_task34"); T_ = V.load_cutoff(kit, "nips_task34", "70")
    classes = sorted({f"g{int(u) % 4}" for u in test_["ul"]} | {"g9"}); cix = {c: i for i, c in enumerate(classes)}
    WC = PB.class_weights("nips_task34", "class_modal", len(classes), 40); WL = PB.learner_weights(test_["ul"], 40, "cl_learner")
    lm = np.array([cix[f"g{int(u) % 4}"] for u in test_["ul"]])
    okc, nchk = True, 0
    for fam in ("class_modal", "class_actual", "class_actual_modal"):
        arr, side = V.read_fitdraws(*V.fitdraws_paths(fdc, "t_cls", "nips_task34", fam))
        for key, e in list(side["entries"].items())[:12]:
            path = V.pred_path(kit, "nips_task34", e["model"], e["arm"], "70", e["fold"], e["seed"], e["rdraw"])
            x = V.load_pred(path, test_, T_, "post")
            sm = V.mask(e["mask"], x, {"T": T_, "occ": V.item_occurrences(kit, "nips_task34", "G", "70", e["fold"])})
            ec = np.array([cix["g9" if (r + p_) % 5 == 0 else f"g{int(test_['uid_row'][r]) % 4}"] for r, p_ in zip(x["row"], x["pos"])])[sm]
            li = x["li"][sm]
            wts = {"class_modal": lambda b: WC[b][lm[li]].astype(float), "class_actual": lambda b: (WL[b][li] * WC[b][ec]).astype(float),
                   "class_actual_modal": lambda b: (WC[b][lm[li]] * WC[b][ec]).astype(float)}[fam]
            ref = [wauc_np(x["p"][sm], x["y"][sm], np.ones(int(sm.sum())))] + [wauc_np(x["p"][sm], x["y"][sm], wts(b)) for b in range(40)]
            ncl = len(np.unique(lm[li] if fam == "class_modal" else ec))
            okc &= np.allclose(arr[key], ref, atol=1e-12, equal_nan=True) and e["n_clusters"] == ncl; nchk += 1
    check(f"class families: draws and contributing-class counts equal an independent recomputation ({nchk} fit x mask)", okc and nchk == 36)
    rcl = P_.main([str(fdc), "kit_cls", "--out", str(WD / "rec_cls.json"), "--benchmarks", "nips_task34", "--stats", "class", "--src", "t_cls"])
    check("kit: class statistics computed and valid (H4 under class_actual evaluable)",
          any(r["stat_id"] == "v24.h4" and r["version"] == "class_actual" and r["evaluable"] for r in rcl))
    # V24_MANIFEST in gt_analyze3.py: predictions, test file, gt_info, train_valid, school map read through the guard
    import hashlib as hl
    allf = sorted(p_ for p_ in kit.rglob("*") if p_.is_file() and "ours_results/gt/gt_paired3" not in p_.as_posix())
    import re as re_

    def role_of(rel):
        """S8 role of a kit prediction file from its name (None for other files)"""
        m_ = re_.search(r"/((?:assist2017|nips_task34))(_gt70|_pg70u|_r70[bc]?|_p70|_lp70)?_(?:question_(s_full|pop_only|marginal|bestlrplus)|(\w+?)_none(_s\d)?)_test_fold(\d)\.npy$", "/" + rel)
        if not m_:
            return None
        ds_, suf_, tag_, mod_, st_, f_ = m_.groups(); suf_ = suf_ or ""
        model_ = {"s_full": "ours"}.get(tag_, tag_) if tag_ else mod_
        arm_ = {"": "S", "_gt70": "G", "_pg70u": "PG", "_p70": "P", "_lp70": "LP"}.get(suf_, "R")
        return {"benchmark": ds_, "model_variant": model_, "canonical_arm": arm_, "q": None if arm_ == "S" else "70", "fold": int(f_),
                "seed": int(st_[2:]) if st_ else 0, "R_draw": suf_[1:] if arm_ == "R" else None}
    man = {"schema": "S8/1", "entries": [{"entry_id": "m:" + p_.relative_to(kit).as_posix(), "path": p_.relative_to(kit).as_posix(),
                                          "kind": "derived", "sha256": hl.sha256(p_.read_bytes()).hexdigest(),
                                          "role": role_of(p_.relative_to(kit).as_posix())} for p_ in allf]}
    mp = WD / "man.json"; mp.write_text(json.dumps(man), encoding="utf-8"); msha = hl.sha256(mp.read_bytes()).hexdigest()
    def bind(ids):
        bp_ = WD / "bind.json"; bp_.write_text(json.dumps({"schema": "S8b/1", "manifest_sha256": msha, "runs": {"GK": {"expected_entries": ids,
                                                         "statistics": {}}}}), encoding="utf-8"); return bp_
    envk = dict(sets["runA2"], SCHOOL_MAP=str(kit / "school_map.csv"))      # inside the snapshot
    envg = dict(envk, V24_MANIFEST=str(mp), V24_RUN_ID="GK", V24_SNAPSHOT=str(kit), V24_GUARD_REPORT=str(WD / "grep.json"))
    g1 = run("new", dict(envg, V24_BINDING=str(bind([e["entry_id"] for e in man["entries"]]))), "g1")
    readset = json.loads((WD / "grep.json").read_text())["entry_ids"] if (WD / "grep.json").exists() else []
    g2 = run("new", dict(envg, V24_BINDING=str(bind(readset))), "g2")
    base = run("old", envk, "base")
    kinds_read = {r_.split("/")[-1].split(":")[-1] for r_ in readset}
    tf = kit / "ours_data" / "nips_task34" / "test_sequences_quelevel.csv"; raw = tf.read_bytes(); tf.write_bytes(raw.replace(b",", b" ,", 1))
    g3 = run("new", dict(envg, V24_BINDING=str(bind(readset))), "g3"); tf.write_bytes(raw)
    check("guard in gt_analyze3: all-file binding stops COUNT; the read set binding passes with stdout and JSON unchanged; it covers "
          "predictions, test files, gt_info, train_valid and the school map; a changed test csv stops HASH",
          g1[0] != 0 and "COUNT" in g1[3] and g2[0] == 0 and g2[1] == base[1] and g2[2] == base[2]
          and {"test_sequences_quelevel.csv", "gt_info.json", "train_valid_sequences_quelevel.csv", "school_map.csv"} <= kinds_read
          and any(k_.endswith(".npy") for k_ in kinds_read) and g3[0] != 0 and "HASH" in g3[3], (g1[3] + g2[3] + g3[3])[-500:])
    # paired_v24 with --kit under the guard: fitdraws and the kit csv files of the fold-correspondence check
    import shutil as sh_
    snap = WD / "snap"; snap.mkdir(exist_ok=True)
    if not (snap / "kit").exists():
        sh_.copytree(kit, snap / "kit"); sh_.copytree(outs["runA"], snap / "fd")
    sf = sorted(p_ for p_ in snap.rglob("*") if p_.is_file())
    man2 = {"schema": "S8/1", "entries": [{"entry_id": "m:" + p_.relative_to(snap).as_posix(), "path": p_.relative_to(snap).as_posix(),
                                           "kind": "derived", "sha256": hl.sha256(p_.read_bytes()).hexdigest()} for p_ in sf]}
    mp2 = WD / "man2.json"; mp2.write_text(json.dumps(man2), encoding="utf-8"); m2 = hl.sha256(mp2.read_bytes()).hexdigest()
    def pv(ids, tag):
        bp_ = WD / f"bind2_{tag}.json"
        bp_.write_text(json.dumps({"schema": "S8b/1", "manifest_sha256": m2, "runs": {"PK": {"expected_entries": ids, "statistics": {}}}}), encoding="utf-8")
        return subprocess.run([a.py, "-I", str(HERE.parent / "analysis" / "paired_v24.py"), str(snap / "fd"), "PK", "--out", str(WD / f"pk_{tag}.json"),
                               "--benchmarks", "assist2017", "--stats", "h1", "--kit", str(snap / "kit"), "--src", "t_runA"],
                              env=dict(os.environ, V24_MANIFEST=str(mp2), V24_BINDING=str(bp_), V24_RUN_ID="PK", V24_SNAPSHOT=str(snap),
                                       V24_GUARD_REPORT=str(WD / f"prep_{tag}.json")), capture_output=True, text=True)
    p1 = pv([e["entry_id"] for e in man2["entries"]], "all")
    rs2 = json.loads((WD / "prep_all.json").read_text())["entry_ids"] if (WD / "prep_all.json").exists() else []
    p2 = pv(rs2, "read")
    check("guard in paired_v24 with --kit: fitdraws and the test and train_valid csv files are read through the guard; read-set binding passes",
          p1.returncode != 0 and "COUNT" in p1.stderr and p2.returncode == 0 and any(r_.endswith(".csv") for r_ in rs2)
          and any("fitdraws__" in r_ for r_ in rs2), (p1.stderr + p2.stderr)[-500:])
    # independent recomputation of the cache (run A switches: W of default_rng(2026), B = a.B)
    import pandas as pd
    fdir = outs["runA"]; ok_all = True; n_checked = 0; worst_blk = 0.0
    for ds in ("assist2017", "nips_task34"):
        arrays, side = V.read_fitdraws(*V.fitdraws_paths(fdir, "t_runA", ds, "v21"))
        test = V.load_test(kit, ds); T = V.load_cutoff(kit, ds, "70")
        W = PB.learner_weights(test["ul"], a.B, "v21")
        check(f"{ds}: sidecar learner hash = sha256 of default_rng(2026) W", side["learner_resample_sha256"] == PB.sha256_array(W))
        for key, e in list(side["entries"].items()):
            if e["mask"] not in ("post", "h4_10", "occ_0") or e["seed"] not in (0, 1):
                continue
            path = V.pred_path(kit, ds, e["model"], e["arm"], "70", e["fold"], e["seed"], e["rdraw"])
            x = V.load_pred(path, test, T, "post")
            occ = V.item_occurrences(kit, ds, "G", "70", e["fold"])
            s = V.mask(e["mask"], x, {"T": T, "occ": occ})
            ref = [wauc_np(x["p"][s], x["y"][s], np.ones(int(s.sum())))] + \
                  [wauc_np(x["p"][s], x["y"][s], W[b][x["li"][s]].astype(float)) for b in range(a.B)]
            got = arrays[key]; ok = np.allclose(got, ref, atol=1e-12, equal_nan=True)
            ok_all &= ok and e["n_events"] == int(s.sum()) and e["file_sha256"] == V.file_sha256(path); n_checked += 1
            bk = V.blocks_key(key, 3)
            if bk in arrays:
                cls = V.exposure_class(occ, x["q"][s])
                for b in (0, 1, a.B):
                    w = np.ones(int(s.sum())) if b == 0 else W[b - 1][x["li"][s]].astype(float)
                    worst_blk = max(worst_blk, float(np.abs(arrays[bk][b] - V.blocks_point(x["p"][s], x["y"][s], cls, w)).max()))
    check(f"fitdraws values, counts and hashes equal an independent recomputation ({n_checked} fit x mask)", ok_all and n_checked > 50)
    check("compiled pair blocks equal the numpy reference within 1e-9", worst_blk <= 1e-9, f"{worst_blk}")
    import paired_v24 as P
    import v24_schema as SC
    reg = WD / "h3.tsv"
    reg.write_text("model\tbenchmark\tspecified_R_draws\nprobe\tassist2017\tr70,r70b,r70c\nqdkt\tassist2017\tr70,r70b,r70c\n", encoding="utf-8")
    recs = P.main([str(outs["runA"]), "kit_run", "--out", str(WD / "rec.json"), "--benchmarks", "assist2017,nips_task34",
                   "--stats", "h4,h3d,headline_sg", "--h3-register", str(reg), "--kit", str(kit), "--src", "t_runA"])
    R = {r["record_key"]: r for r in recs}
    h = R.get("v24.h4|assist2017|70|akt|S,G|h4_10|fold_paired|mixed")
    check("kit: H4 of a model perfect under S and constant under G is exactly +50 [50, 50]",
          h is not None and close(h["point"], 50.0, 1e-9) and h["ci"] == [50.0, 50.0])
    q3 = R.get("v24.h4|assist2017|70|qdkt|S,G|h4_10|fold_paired|mixed")
    check("kit: H4 of qdkt (two seeds) evaluable with the replicates of both seeds", q3 is not None and q3["evaluable"]
          and q3["seeds"]["S"]["0"] == [0, 1])
    check("kit: every record validates", all(not SC.validate_stat_record(r) for r in SC.load_records(WD / "rec.json")))
    rc = P.main([str(outs["runA2"]), "kit_run2", "--out", str(WD / "rec2.json"), "--benchmarks", "assist2017,nips_task34",
                 "--stats", "cluster,main25,headline_sg", "--src", "t_runA2"])
    cr = [r for r in rc if r["stat_id"] == "v24.cluster:S-G" and r["benchmark"] == "assist2017" and r["models"] == ["akt"] and r["mask"] == "post"]
    n_sch = len(set(pd.read_csv(kit / "school_map.csv").query("dataset == 'assist2017'")["school"]))
    check("kit 6.7: contributing schools counted in the mask (all test schools here), below 10 -> not interpreted, LOO range given",
          len(cr) == 1 and cr[0]["point"] == n_sch and cr[0]["passes_rule"] is False and cr[0]["extra"]["learners_without_school"] == 2
          and cr[0]["extra"]["loo_range"] is not None, str(cr[0]["extra"] if cr else None)[:300])
    li = [r for r in rc if r["version"] == "learner_item" and r["stat_id"] == "v24.headline_sg.li"]
    check("kit: learner x item paired main-table cells computed from the learner_item cache (B = CL_B)",
          len(li) > 0 and all(r["B"] == 60 for r in li if r["evaluable"]) and any(r["evaluable"] for r in li))


def p1x_compare(path):
    """decision-log item 7: the v2.3c-stream versions draw exactly as analysis/p1x_foldboot.py (v2.3c, read-only copy):
    same fold multiplicities, and per-draw equality of the fold-paired contrast (1e-12) on random fits"""
    import importlib.util
    spec_ = importlib.util.spec_from_file_location("p1x_foldboot", path); X = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(X)
    B = 500; g = np.random.default_rng(11)
    for ds in ("assist2017", "nips_task34"):
        M = X.multiplicities(5, B, ds, "folds"); F = PB.fold_draws_v23(ds, B)
        A = {f: {0: (float(g.random()), g.random(B))} for f in range(5)}; Bt = {f: {0: (float(g.random()), g.random(B))} for f in range(5)}
        ref = X.paired_contrast(A, Bt, M, folds=list(range(5)), seeds="mean")
        mine_p, mine_d = PB.fold_paired_contrast({f: A[f][0] for f in range(5)}, {f: Bt[f][0] for f in range(5)}, F, scale=1.0)
        check(f"v2.3c stream ({ds}): fold multiplicities equal p1x_foldboot's and the contrast draws agree within 1e-12",
              np.array_equal(np.stack([np.bincount(r, minlength=5) for r in F]), M) and abs(ref["point"] - mine_p) < 1e-12
              and np.max(np.abs(ref["draws"] - mine_d)) < 1e-12)


SWITCHES = ("EXTRA_DS", "ONLY_DS", "ASSERT_KEYS", "H4", "H4_MIN", "H4_UNSEEN", "H4_DECOMP", "DECOMP_CI", "EXTRA_ARMS",
            "OUT_SUFFIX", "BESTLR", "RETUNED", "WITHIN_ITEM", "CLUSTER_CI", "CL_B", "SCHOOL_MAP", "EXTRA_MODELS", "GT_SEEDS",
            "FREEZE_BEFORE", "FITDRAWS_OUT", "V24_RUN_ID", "V24_REG_OUT", "CLASS_MAP", "V24_MANIFEST", "FITDRAWS_MASKS", "FITDRAWS_BLOCKS", "PYTHONPATH")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("lib", "kit")); ap.add_argument("workdir", nargs="?")
    ap.add_argument("--gt"); ap.add_argument("--gt-old"); ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--B", type=int, default=60); ap.add_argument("--p1x", default="")
    a = ap.parse_args()
    if a.p1x:
        p1x_compare(a.p1x)
    if a.mode == "lib":
        lib_tests()
    else:
        lib_tests(); kit_tests(a)
    n_fail = sum(1 for _, ok in RES if not ok)
    print(f"\n{len(RES) - n_fail}/{len(RES)} checks pass")
    sys.exit(1 if n_fail else 0)
