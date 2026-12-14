"""Shared paired-bootstrap library of Addendum v2.4 (item B01; interface S2 of analysis/v24_interfaces.md).
Owner: package B. Day-0 version: the random streams and resample constructors are the reference definitions
(they reproduce the formulas of gt_analyze3.py and p1_rank_horizon.py and may not change); every statistic
function is a stub with its agreed signature and raises NotImplementedError until package B fills it in.

Conventions (S2, S4):
- AUC values inside arrays are fractions in [0, 1]; NaN marks an AUC that is undefined (one class only).
- Differences returned to callers are in points (AUC x 100) only where a docstring says so; S4 records are always
  in points.
- Draw arrays have shape [B] (one value per draw) or [B, K]; draw b of every array that shares a resample uses
  the same learner weights W[b] and the same fold indices F[b].
- Section 6.1: training replicates (seeds, R draws within a fold) come from rng_stat(benchmark, statistic, model);
  draws shared by arms, models or cut-offs (fold indices, items, windows, classes) come from
  rng_shared(benchmark, statistic). Learner resamples keep the streams of the scripts that already use them.
"""
import hashlib
import zlib

import numpy as np

STREAM_ROOT = (2026, 22)          # v2.2 streams (gt_analyze3.rng_for, p1_rank_horizon.rng_for)
STREAM_ROOT_V23 = (2026, 23)      # v2.3c stream of analysis/p1x_foldboot.py: [2026, 23, crc32(benchmark), crc32(kind)]
LEARNER_SEEDS = {                 # family -> seed of numpy.random.default_rng for the learner multinomial
    "v21": 2026,                  # gt_analyze3.py l.195, p1_rank_horizon.py l.164 (W, B = argv)
    "v22": [2026, 22],            # p1_rank_horizon.py l.167 (W22, B = V22_B)
    "cl_learner": [2026, 23],     # gt_analyze3.py l.339 (learner x item: learners, B = CL_B)
}
ITEM_SEED = [2026, 24]            # gt_analyze3.py l.340 (learner x item: items)
SCHOOL_SEED = [2026, 25]          # gt_analyze3.py l.348 (school clusters)


def _crc(p):
    return zlib.crc32(str(p).encode())


# ----------------------------------------------------------------------------------------------- streams
def rng_stat(benchmark, statistic, model, *extra):
    """Replicate / seed stream of one statistic of one model (section 6.1). Identical to the scripts'
    rng_for(benchmark, statistic, model, *extra): default_rng([2026, 22, crc32(benchmark), crc32(statistic),
    crc32(model), crc32(e) ...]). v2.4 statistic names start with 'v24.' (registry in the spec, S2)."""
    return np.random.default_rng(list(STREAM_ROOT) + [_crc(p) for p in (benchmark, statistic, model, *extra)])


def rng_shared(benchmark, statistic, *extra, stream="v22"):
    """Stream of draws that a statistic shares across arms, models or cut-offs (fold indices, items, windows,
    classes): seeded by the benchmark and the statistic only (section 6.1).
    stream='v22' (registered): default_rng([2026, 22, crc32(benchmark), crc32(statistic), crc32(e) ...]).
    stream='v23' (sensitivity of ambiguity 7 only): default_rng([2026, 23, crc32(benchmark), crc32(statistic)]),
    the v2.3c rule with kind = statistic; `extra` is not allowed with it."""
    if stream == "v22":
        return np.random.default_rng(list(STREAM_ROOT) + [_crc(p) for p in (benchmark, statistic, *extra)])
    if stream == "v23":
        if extra:
            raise ValueError("the v2.3c stream takes only (benchmark, kind)")
        return np.random.default_rng(list(STREAM_ROOT_V23) + [_crc(benchmark), _crc(statistic)])
    raise ValueError(stream)


def test_learners(uids):
    """Sorted unique test-learner IDs, as the scripts build `ul` (numpy.unique of the uid column)."""
    return np.unique(np.asarray(uids))


def learner_weights(ul, B, family):
    """Learner multiplicities int32[B, n_learners] over the sorted unique test learners `ul`:
    default_rng(LEARNER_SEEDS[family]).multinomial(n, [1/n]*n, size=B). family 'v21' for statistics with B = 1,000
    in gt_analyze3.py's domain (H1-H4, D, headline S-G/S-PG, fold-paired and balanced columns), 'v22' for the
    B = 2,000 statistics in p1_rank_horizon.py's domain (H5, first week, lead rule, H6 and pairs), 'cl_learner'
    for the learner part of learner x item draws."""
    n = len(ul)
    return np.random.default_rng(LEARNER_SEEDS[family]).multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.int32)


def item_weights(items, B):
    """Item multiplicities int32[B, n_items] of the learner x item bootstrap over the sorted unique items `items`
    (gt_analyze3.py l.340)."""
    n = len(items)
    return np.random.default_rng(ITEM_SEED).multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.int32)


def school_weights(labels_sorted, B):
    """School-cluster multiplicities int32[B, n_clusters] (gt_analyze3.py l.348); a learner without a school is
    its own cluster 'none:<uid>'."""
    n = len(labels_sorted)
    return np.random.default_rng(SCHOOL_SEED).multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.int32)


def class_weights(benchmark, version, n_classes, B):
    """Class-cluster multiplicities int32[B, n_classes] for the NeurIPS 2020 class bootstrap (section 6.7),
    version 'class_modal' or 'class_actual'. New in v2.4, so its stream follows section 6.1:
    rng_shared(benchmark, 'v24.class').multinomial(...); both versions share the same class draw."""
    if version not in ("class_modal", "class_actual"):
        raise ValueError(version)
    return rng_shared(benchmark, "v24.class").multinomial(n_classes, np.full(n_classes, 1.0 / n_classes),
                                                          size=B).astype(np.int32)


def fold_draws(benchmark, statistic, B, n_folds=5, stream="v22"):
    """One draw of the five original fold indices with replacement per bootstrap draw: int64[B, n_folds] from
    rng_shared(benchmark, statistic).integers(0, n_folds, size=(B, n_folds)). Shared by every arm and model that
    the statistic pairs (sections 6.2, 6.5, 6.6; rule 1)."""
    return rng_shared(benchmark, statistic, stream=stream).integers(0, n_folds, size=(B, n_folds))


def fold_draws_v23(benchmark, B, n_folds=5):
    """The fold draw of the v2.3c module analysis/p1x_foldboot.py for this benchmark (sensitivity of decision-log item 7):
    multiplicities M = default_rng([2026, 23, crc32(benchmark), crc32("folds")]).multinomial(n_folds, [1/n]*n, size=B)
    (p1x_foldboot.multiplicities(n_folds, B, benchmark, "folds")), written as fold slots: draw b lists fold f M[b, f]
    times in increasing order. The mean over the slots equals p1x_foldboot's multiplicity-weighted fold mean, so a
    statistic computed on these slots draws exactly as p1x_foldboot does on the same fits (fixture, 1e-12)."""
    M = np.random.default_rng(list(STREAM_ROOT_V23) + [_crc(benchmark), _crc("folds")]).multinomial(
        n_folds, np.full(n_folds, 1.0 / n_folds), size=B)
    return np.stack([np.repeat(np.arange(n_folds), row) for row in M]).astype(np.int64)


def fold_multiplicity(F, n_folds=5):
    """Multiplicity of each original fold in each draw: int64[B, n_folds]. The fold-paired statistic is the
    multiplicity-weighted mean of per-fold values (v2.3 G10; p1x_foldboot)."""
    F = np.asarray(F)
    return np.stack([np.bincount(row, minlength=n_folds) for row in F])


def sha256_array(a):
    """SHA-256 of an array's C-order bytes (learner_resample_sha256: int32 weights; fold_draw_sha256: int64
    indices; item_draw_sha256: int32 weights), as p1_rank_horizon.py hashes W22."""
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sha256_learners(ul):
    """test_learners_sha256 as p1_rank_horizon.py l.473: SHA-256 of the newline-joined str(uid) list."""
    return hashlib.sha256("\n".join(map(str, ul)).encode()).hexdigest()


# ----------------------------------------------------------------------------------------------- intervals
def ci_v22(v):
    """95% percentile interval of the draws that are not NaN, and the number of NaN draws: ([lo, hi], n_nan), or
    ([None, None], B) if every draw is NaN. Verbatim the ci_v22 of gt_analyze3.py and p1_rank_horizon.py
    (numpy.percentile, default linear rule, at 2.5 and 97.5)."""
    v = np.asarray(v, dtype=np.float64); ok = ~np.isnan(v)
    if not ok.any():
        return [None, None], int(len(v))
    return [float(np.percentile(v[ok], 2.5)), float(np.percentile(v[ok], 97.5))], int((~ok).sum())


ATTAINABLE = {        # lowest and highest attainable value of a statistic, in points (section 6.8 bound fills)
    "auc": (0.0, 100.0),
    "auc_diff": (-100.0, 100.0),          # S-G, S-PG, per-fold means, pooled weighted means, medians of differences
    "diff_of_diffs": (-200.0, 200.0),     # D = 2R - S - G, D0 = U - F, D100, interactions, dG - dS
}


def nan_bound_ci(v, kind):
    """Section 6.8: with the NaN draws of `v` (points) set to ATTAINABLE[kind][0] and then to [1], the two 95%
    intervals: {"low": [lo, hi], "high": [lo, hi]}. Only computed when the cell is flagged (n_nan / B > 0.01).
    Window-level fills of H5 (section 6.3) are done by package C before pooling and use the same output shape."""
    lo_fill, hi_fill = ATTAINABLE[kind]
    v = np.asarray(v, dtype=np.float64); nan = np.isnan(v)
    out = {}
    for name, fill in (("low", lo_fill), ("high", hi_fill)):
        w = np.where(nan, fill, v)
        out[name] = [float(np.percentile(w, 2.5)), float(np.percentile(w, 97.5))]
    return out


def tail_share(v, direction, point=None):
    """Section 6.9 tail share p_hat over the non-NaN draws: share of draws <= 0 when the rule needs the interval
    above zero (direction=+1), share >= 0 when it needs it below zero (direction=-1). direction=None uses the sign
    of `point` (0 -> +1); the caller passes it explicitly for directional rules (H6). A draw exactly at zero counts
    on the far side (an end exactly at zero does not pass, l.163). Returns (p_hat, n_valid); (None, 0) if every
    draw is NaN."""
    v = np.asarray(v, dtype=np.float64); v = v[~np.isnan(v)]
    if direction is None:
        if point is None:
            raise ValueError("tail_share needs a direction or the point")
        direction = -1 if point < 0 else 1
    if len(v) == 0:
        return None, 0
    p = float(np.mean(v <= 0)) if direction > 0 else float(np.mean(v >= 0))
    return p, int(len(v))


def mc_flag(p_hat, n_valid, target=0.025, k_se=2.0):
    """Section 6.9: SE = sqrt(p_hat (1 - p_hat) / n_valid); flagged when |p_hat - target| < k_se * SE (strict).
    Returns (se, flagged). n_valid is the number of draws the percentile uses (= B when none is NaN)."""
    if p_hat is None or n_valid == 0:
        return None, None
    se = float(np.sqrt(p_hat * (1.0 - p_hat) / n_valid))
    return se, bool(abs(p_hat - target) < k_se * se)


def summarize(v, kind="auc_diff", direction=None, point=None, flag_share=0.01):
    """Interval summary of draws `v` (points) with the conventions of sections 6.8 and 6.9 and the S4 fields:
    {"ci", "B", "n_valid", "n_nan", "nan_flag", "nan_bound_ci", "tail_share", "tail_direction", "mc_se",
    "mc_flag"}. ci is ci_v22 (None when every draw is NaN); nan_bound_ci only when flagged (strictly above 1%)."""
    v = np.asarray(v, dtype=np.float64)
    c, n_nan = ci_v22(v)
    B = int(len(v))
    flag = bool(B > 0 and n_nan / B > flag_share)
    if direction is None and point is not None:
        direction = -1 if point < 0 else 1
    p, nv = tail_share(v, direction if direction is not None else 1)
    se, mf = mc_flag(p, nv)
    return {"ci": None if c[0] is None else c, "B": B, "n_valid": B - n_nan, "n_nan": n_nan, "nan_flag": flag,
            "nan_bound_ci": nan_bound_ci(v, kind) if flag else None, "tail_share": p,
            "tail_direction": int(direction if direction is not None else 1), "mc_se": se, "mc_flag": mf}


# ----------------------------------------------------------------------------------------------- paired statistics
# Draw arrays of one fit are float64[1 + B]: index 0 the point AUC (unit learner weights), 1..B the AUC under the
# learner weights of draw b (S3). A "fold table" of one model and arm is {fold: float[n_rep, 1 + B]}, the replicates
# of that fold in a fixed order (sorted replicate IDs). Missing replicates are never padded with NaN: an undefined
# AUC of a real fit is NaN and propagates to its draw; padding is excluded by counts.

def _stack(fold_table, n_folds):
    """(X float[n_folds, R_max, 1 + B] with zero padding, n_rep int[n_folds]); every fold 0..n_folds-1 required."""
    missing = [f for f in range(n_folds) if f not in fold_table or len(fold_table[f]) == 0]
    if missing:
        raise ValueError(f"missing folds {missing}")
    arrs = [np.atleast_2d(np.asarray(fold_table[f], dtype=np.float64)) for f in range(n_folds)]
    R_max = max(a.shape[0] for a in arrs); B1 = arrs[0].shape[1]
    if any(a.shape[1] != B1 for a in arrs):
        raise ValueError("fits with different B")
    X = np.zeros((n_folds, R_max, B1)); n_rep = np.zeros(n_folds, np.int64)
    for f, a in enumerate(arrs):
        X[f, :a.shape[0]] = a; n_rep[f] = a.shape[0]
    return X, n_rep


def per_fold_values(fit_draws, rep_pick=None):
    """Average the replicates of one model and arm within each original fold.
    fit_draws: {fold: float[n_rep, 1+B]} (column 0 point, columns 1..B the learner draws, from fitdraws S3).
    rep_pick: optional {fold: int[B, n_slots]} replicate indices within the fold (-1 = unused slot); None averages
    all replicates (seeds equally weighted within the fold). Returns {fold: (point, float[B])} in AUC fraction;
    the point is always the mean of the replicate points."""
    out = {}
    for f, a in fit_draws.items():
        a = np.atleast_2d(np.asarray(a, dtype=np.float64))
        pt = float(a[:, 0].mean())
        if rep_pick is None or f not in rep_pick:
            out[f] = (pt, a[:, 1:].mean(0))
        else:
            P = np.asarray(rep_pick[f]); B = a.shape[1] - 1; ok = P >= 0
            g = a[np.where(ok, P, 0), 1 + np.arange(B)[:, None]]
            out[f] = (pt, np.where(ok, g, 0.0).sum(1) / ok.sum(1))
    return out


def fold_paired_mean(per_fold, F, allow_missing=False):
    """Mean over the drawn folds: point = mean over the original folds 0..n-1 (n = F.shape[1]) of the per-fold
    points (equal fold weights); draw b = mean over j of per_fold[F[b, j]][1][b]. per_fold: {fold: (point,
    float[B])}. A missing fold raises ValueError unless allow_missing (then the point and every draw that uses
    the fold are NaN). Returns (point, float[B])."""
    F = np.asarray(F); n = F.shape[1]; B = F.shape[0]
    rows = []
    for f in range(n):
        if f in per_fold:
            rows.append((per_fold[f][0], np.asarray(per_fold[f][1], dtype=np.float64)))
        elif allow_missing:
            rows.append((np.nan, np.full(B, np.nan)))
        else:
            raise ValueError(f"fold {f} missing")
    V = np.stack([r[1] for r in rows])                       # [n, B]
    if V.shape[1] != B:
        raise ValueError("F and the draws have different B")
    return float(np.mean([r[0] for r in rows])), V[F, np.arange(B)[:, None]].mean(1)


def fold_paired_contrast(per_fold_a, per_fold_b, F, scale=100.0):
    """Section 6.2/6.6 contrast a - b on shared learner draws and shared fold indices F (int[B, 5]): per-fold
    differences on common keys, averaged over the drawn folds. Returns (point, float[B]) in points (scale 100)."""
    folds = sorted(set(per_fold_a) & set(per_fold_b))
    d = {f: (per_fold_a[f][0] - per_fold_b[f][0], np.asarray(per_fold_a[f][1]) - np.asarray(per_fold_b[f][1]))
         for f in folds}
    p, v = fold_paired_mean(d, F)
    return scale * p, scale * v


def fold_paired_arm(fit_draws, F, pick=None):
    """One model and arm under shared fold indices F (int[B, n_slots]) and an optional within-slot replicate pick
    (int[B, n_slots, R_max], -1 unused, from replicate_pick or seed_paired_pick, indices into the fold's replicate
    list). Slot value of draw b = mean of the picked replicates of fold F[b, j] at draw b (pick None: all
    replicates of that fold, equally weighted); draw value = mean over the slots. Point = mean over the original
    folds of the within-fold replicate mean (section 6.2). Returns (point, float[B]) in AUC fraction."""
    F = np.asarray(F); B, J = F.shape
    X, n_rep = _stack(fit_draws, J)
    if X.shape[2] != B + 1:
        raise ValueError(f"fits carry {X.shape[2] - 1} draws, F has {B}")
    pt = float(np.mean(X[:, :, 0].sum(1) / n_rep))
    D = X[:, :, 1:]                                          # [n_folds, R_max, B]
    bidx = np.arange(B)
    if pick is None:
        fold_mean = D.sum(1) / n_rep[:, None]                # [n_folds, B]; padding is zero
        slot = fold_mean[F, bidx[:, None]]                   # [B, J]
    else:
        P = np.asarray(pick); ok = P >= 0
        if P.shape[:2] != (B, J):
            raise ValueError("pick does not match F")
        if (P >= n_rep[F][:, :, None]).any():
            raise ValueError("pick index beyond the replicates of its fold")
        g = D[F[:, :, None], np.where(ok, P, 0), bidx[:, None, None]]
        slot = np.where(ok, g, 0.0).sum(2) / ok.sum(2)
    return pt, slot.mean(1)


def _slot_pick(rng, counts, F):
    F = np.asarray(F); B, J = F.shape
    n = np.asarray(counts, dtype=np.int64)
    R_max = int(n.max())
    u = rng.random((B, J, R_max))                            # one call: independent of the order of visits
    ns = n[F]                                                # [B, J]
    idx = np.floor(u * ns[:, :, None]).astype(np.int64)
    idx[np.arange(R_max)[None, None, :] >= ns[:, :, None]] = -1
    return idx


def replicate_pick(rng, n_rep_by_fold, F):
    """Within-fold replicate resampling for drawn fold slots (section 6.2): for draw b and slot j the replicates of
    fold F[b, j] are drawn with replacement. Consumes rng in this fixed order: one rng.random((B, 5, R_max)) call,
    R_max = max(n_rep_by_fold.values()); index = floor(u * n_rep) on the first n_rep columns of each slot, where
    n_rep is the replicate count of the slot's fold F[b, j]. Returns int64[B, 5, R_max], -1 beyond n_rep. The same
    rng is then not used again by the caller for this arm."""
    n_folds = np.asarray(F).shape[1]
    counts = [int(n_rep_by_fold[f]) for f in range(n_folds)]
    if min(counts) < 1:
        raise ValueError("a fold without replicates")
    return _slot_pick(rng, counts, F)


def seed_paired_pick(rng, common_seeds_by_fold, F):
    """Paired seeds (sections 6.2, 6.5, 6.6): within each drawn fold slot the common seed IDs are drawn once with
    replacement and used by every arm of the model. Same consumption rule as replicate_pick; the indices point into
    the sorted list common_seeds_by_fold[fold]. Returns None when the intersection is empty in a required fold
    (the statistic is then not evaluable, reason empty_seed_intersection)."""
    n_folds = np.asarray(F).shape[1]
    counts = [len(common_seeds_by_fold.get(f, ())) for f in range(n_folds)]
    if min(counts) < 1:
        return None
    return _slot_pick(rng, counts, F)


def median_over_models(draws_by_model):
    """Headline median (section 6.6, rule 1): per draw, the median over the models of their draw values;
    point = median of the model points. Any NaN model value makes that draw NaN. draws_by_model: {model: (point,
    float[B])}. Returns (point, float[B])."""
    ms = sorted(draws_by_model)
    pts = np.array([draws_by_model[m][0] for m in ms], dtype=np.float64)
    V = np.stack([np.asarray(draws_by_model[m][1], dtype=np.float64) for m in ms])      # [M, B]
    med = np.median(V, axis=0)                               # NaN if any model is NaN in that draw
    return float(np.median(pts)), med


def _pct_inf(x, q):
    """numpy.percentile (linear rule) of x that may hold +inf, without inf - inf: None when the quantile is +inf."""
    x = np.sort(np.asarray(x, dtype=np.float64)); n = len(x)
    pos = q / 100.0 * (n - 1); lo = int(np.floor(pos)); hi = int(np.ceil(pos)); fr = pos - lo
    if not np.isfinite(x[lo]) or (fr > 0 and not np.isfinite(x[hi])):
        return None
    return float(x[lo] + fr * (x[hi] - x[lo])) if fr > 0 else float(x[lo])


def maxT_lower(points, draws, alpha=0.05, complete_only=False):
    """One-sided simultaneous lower bounds over K conditions by max-T on shared draws (rule 3, items 33-34):
    se_k = sd of the non-NaN draws of condition k; T_bk = (draws_bk - points_k) / se_k; c = (1 - alpha) quantile
    over the draws of max_k T_bk; lower_k = points_k - c * se_k. Partial NaN (r31 stats-PC1): returns both the
    critical value on draws complete in every condition and the one with an incomplete draw's max set to +inf;
    a joint sentence needs both. Returns {"critical_complete", "critical_inf", "lower_complete", "lower_inf",
    "n_complete", "n_draws", "se"}. Upper bounds: call with the negated points and draws.
    draws: float[B, K]; points: float[K]. The quantile is numpy.percentile (linear) at 100 (1 - alpha)."""
    pts = np.asarray(points, dtype=np.float64); D = np.asarray(draws, dtype=np.float64)
    if D.ndim != 2 or D.shape[1] != len(pts):
        raise ValueError("draws must be [B, K]")
    se = np.array([np.nanstd(D[:, k], ddof=1) if np.sum(~np.isnan(D[:, k])) > 1 else np.nan for k in range(D.shape[1])])
    if np.any(~np.isfinite(se)) or np.any(se <= 0):
        res = {"critical_complete": None, "critical_inf": None, "lower_complete": None, "lower_inf": None,
               "n_complete": int((~np.isnan(D).any(1)).sum()), "n_draws": int(D.shape[0]),
               "se": [None if not np.isfinite(s) else float(s) for s in se], "reason": "zero_or_undefined_se"}
        return res
    T = (D - pts[None, :]) / se[None, :]
    complete = ~np.isnan(T).any(1)
    mx = np.where(complete, np.max(np.where(np.isnan(T), -np.inf, T), axis=1), np.inf)
    q = 100.0 * (1.0 - alpha)
    c_complete = float(np.percentile(mx[complete], q)) if complete.any() else None
    c_inf = _pct_inf(mx, q)
    lo = lambda c: None if c is None else [float(p - c * s) for p, s in zip(pts, se)]   # noqa: E731
    out = {"critical_complete": c_complete, "critical_inf": c_inf, "lower_complete": lo(c_complete),
           "lower_inf": lo(c_inf), "n_complete": int(complete.sum()), "n_draws": int(D.shape[0]),
           "se": [float(s) for s in se]}
    if complete_only:
        out["critical_inf"] = out["lower_inf"] = None
    return out


def bonferroni_bounds(points, draws, alpha=0.05):
    """Two-sided joint 95% intervals over K conditions by Bonferroni (section 6.4 interactions): percentiles at
    alpha/(2K) and 1 - alpha/(2K) of the non-NaN draws. draws float[B, K]. Returns list of [lo, hi] (None when a
    condition has no valid draw)."""
    D = np.asarray(draws, dtype=np.float64); K = D.shape[1]
    a = 100.0 * alpha / (2 * K); out = []
    for k in range(K):
        v = D[:, k][~np.isnan(D[:, k])]
        out.append([float(np.percentile(v, a)), float(np.percentile(v, 100.0 - a))] if len(v) else None)
    return out
