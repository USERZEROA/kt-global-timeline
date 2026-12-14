"""Paired original-fold bootstrap, shared by the Paper 1 addendum v2.3 analyses (decision Q10 of 2026-12-12).

One implementation serves the fold-paired intervals of P1R7-MC1 (H1, S - PG), P1R9-MC2 (H2, S - G), P1R12-MC1 (full-
period S - G headline: median of six models, learner x item version) and the addendum v2.3 items X2-X5
(analysis/p1x_newexp.py).

Draw b (addendum v2.3, rule G10)
  W[b]  test-learner multiplicities: multinomial, n draws over the n test learners of the benchmark.
  M[b]  original-fold multiplicities: multinomial, n_folds draws over the original folds (five).
  V[b]  optional item multiplicities (learner x item version of P1R12-MC1): event weight W[b, learner] * V[b, item].
  Every arm and every model of one benchmark uses the same W[b], M[b] (and V[b]).
Per fit (arm, model, fold, seed): AUC of its scored events with each event weighted by its learner's multiplicity;
ties count 1/2. wauc() below is the weighted AUC of the v2.2 analysis code (kt_eval_common.py, SHA-256 6d8b841d...),
copied unchanged, so a fold AUC here equals the v2.2 value bit for bit.
Contrast of two fit tables A and B (two arms of one model, or two models of one arm): in fold f the seeds common to A
and B are averaged with equal weight (P1R6-MC1 rule) or, with seeds="resample", resampled by seed ID with one draw
shared by A and B (P1R12-MC1); d_f = A_f - B_f; the statistic of draw b is sum_f M[b, f] d_f / sum_f M[b, f]. A fold
with M[b, f] = 0 does not enter draw b (a NaN there is ignored); a NaN in a fold with positive weight makes the draw
NaN. Point estimate: every learner and every fold once (the folds with equal weight).
Interval: 2.5 and 97.5 percentiles (numpy's default linear interpolation) of the draws that are not NaN; the number of
NaN draws is reported (the v2.2 rule, p1_rank_horizon.ci_v22). summary() scales to AUC points (x 100) before the
percentiles, as the v2.2 code does.
Random streams: numpy default_rng([2026, 23, crc32(benchmark), crc32(kind)]), kind = learners / folds / items; they
depend only on the benchmark and the sizes, so all v2.3 statistics of one benchmark share them. fold_mode="independent"
(each arm its own fold draw, stream kind "folds|<arm>") exists only for the comparison column of P1R7-MC1 / P1R9-MC2.

Exact enumeration (exact_fold_distribution, exact_quantile) gives the distribution of the fold-resampled mean with
learners fixed, for the acceptance examples of P1R7-MC1, P1R9-MC2 and P1R12-MC1.
"""
import hashlib
import math
import zlib

import numba as nb
import numpy as np

SEED_BASE = (2026, 23)


def stream(*parts):
    """random stream of one benchmark and kind (see the module docstring)"""
    return np.random.default_rng(list(SEED_BASE) + [zlib.crc32(str(p).encode()) for p in parts])


def multiplicities(n, B, *key):
    """B x n multinomial counts: n draws with replacement over n units, from the stream of key"""
    if n <= 0 or B <= 0:
        raise ValueError(f"multiplicities: n={n}, B={B}")
    return stream(*key).multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.int32)


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class Draws:
    """The shared multiplicities of one benchmark: W (learners), M (folds), optional V (items).
    learners=False / folds=False fix the learners / folds (all multiplicities 1), for fixtures."""

    def __init__(self, benchmark, n_learners, B, n_folds=5, n_items=0, learners=True, folds=True):
        self.benchmark, self.B, self.n_folds, self.n_learners = str(benchmark), int(B), int(n_folds), int(n_learners)
        self.W = multiplicities(n_learners, B, benchmark, "learners") if learners else np.ones((B, n_learners), np.int32)
        self.M = multiplicities(n_folds, B, benchmark, "folds") if folds else np.ones((B, n_folds), np.int32)
        self.V = multiplicities(n_items, B, benchmark, "items") if n_items else None
        self.learners, self.folds = bool(learners), bool(folds)

    def fold_draw_for(self, tag):
        """a separate fold draw (fold_mode="independent" only)"""
        return multiplicities(self.n_folds, self.B, self.benchmark, f"folds|{tag}")

    def info(self):
        d = {"benchmark": self.benchmark, "B": self.B, "n_learners": self.n_learners, "n_folds": self.n_folds,
             "seed": list(SEED_BASE) + ["crc32(benchmark)", "crc32(kind)"],
             "learners_resampled": self.learners, "folds_resampled": self.folds,
             "learner_resample_sha256": sha_array(self.W), "fold_resample_sha256": sha_array(self.M)}
        if self.V is not None:
            d["item_resample_sha256"] = sha_array(self.V)
        return d


# ------------------------------------------------------------------ weighted AUC (v2.2 kt_eval_common.wauc, unchanged)
@nb.njit(cache=True)
def wauc(order, s, y, w):
    """Weighted AUC with ties counted 1/2; order = argsort of s (ascending)."""
    n = len(order)
    neg_below = 0.0; num = 0.0; wp = 0.0; wn = 0.0
    i = 0
    while i < n:
        j = i
        tp = 0.0; tn = 0.0
        while j < n and s[order[j]] == s[order[i]]:
            k = order[j]
            if y[k] > 0.5:
                tp += w[k]
            else:
                tn += w[k]
            j += 1
        num += tp * (neg_below + 0.5 * tn)
        neg_below += tn; wp += tp; wn += tn
        i = j
    return num / (wp * wn) if wp > 0 and wn > 0 else np.nan


@nb.njit(parallel=True, cache=True)
def _auc_draws(order, s, y, lidx, W):
    out = np.empty(W.shape[0])
    for b in nb.prange(W.shape[0]):
        out[b] = wauc(order, s, y, W[b][lidx].astype(np.float64))
    return out


@nb.njit(parallel=True, cache=True)
def _auc_draws_items(order, s, y, lidx, W, iidx, V):
    out = np.empty(W.shape[0])
    for b in nb.prange(W.shape[0]):
        out[b] = wauc(order, s, y, W[b][lidx].astype(np.float64) * V[b][iidx].astype(np.float64))
    return out


def point_auc(p, y):
    p = np.ascontiguousarray(p, np.float64); y = np.ascontiguousarray(y, np.float64)
    o = np.argsort(p, kind="mergesort")
    return float(wauc(o, p, y, np.ones(len(y))))


def fit_auc(p, y, lidx, draws, iidx=None):
    """(point AUC with every event once, AUC of every draw) for the scored events of one fit"""
    p = np.ascontiguousarray(p, np.float64); y = np.ascontiguousarray(y, np.float64)
    lidx = np.ascontiguousarray(lidx, np.int64)
    o = np.argsort(p, kind="mergesort")
    pt = float(wauc(o, p, y, np.ones(len(y))))
    if draws.V is not None:
        if iidx is None:
            raise ValueError("fit_auc: item multiplicities set but no item index given")
        bv = _auc_draws_items(o, p, y, lidx, draws.W, np.ascontiguousarray(iidx, np.int64), draws.V)
    else:
        bv = _auc_draws(o, p, y, lidx, draws.W)
    return pt, bv


def constant_fit(value, B):
    """a fit whose AUC is value in every draw (fixtures with learners fixed)"""
    return float(value), np.full(int(B), float(value))


# ------------------------------------------------------------------ contrasts
def _fold_parts(A, B_, folds, nb_, seeds, seed_key):
    """per fold: (point of A, point of B, draws of A, draws of B) on the seeds common to A and B"""
    out = []
    for f in folds:
        if f not in A or f not in B_:
            return None, f"fold {f} missing in {'A' if f not in A else 'B'}"
        common = sorted(set(A[f]) & set(B_[f]), key=str)
        if not common:
            return None, f"fold {f}: no seed common to both"
        a_pt = np.array([A[f][s][0] for s in common], np.float64); b_pt = np.array([B_[f][s][0] for s in common], np.float64)
        a_bv = np.stack([np.asarray(A[f][s][1], np.float64) for s in common])
        b_bv = np.stack([np.asarray(B_[f][s][1], np.float64) for s in common])
        if a_bv.shape[1] != nb_ or b_bv.shape[1] != nb_:
            raise ValueError("fit draws and fold draws differ in B")
        if seeds == "resample" and len(common) > 1:
            K = multiplicities(len(common), nb_, *(tuple(seed_key or ()) + ("seeds", f))).astype(np.float64)   # [B, k]
            av = (K * a_bv.T).sum(1) / K.sum(1); bv = (K * b_bv.T).sum(1) / K.sum(1)
        elif seeds in ("mean", "resample"):
            av = a_bv.mean(0); bv = b_bv.mean(0)
        else:
            raise ValueError(f"seeds={seeds}")
        out.append((float(a_pt.mean()), float(b_pt.mean()), av, bv, common))
    return out, None


def _fold_mean(D, M):
    """sum_f M[b, f] D[f, b] / sum_f M[b, f]; NaN only where a fold with positive weight is NaN"""
    Mw = M.astype(np.float64).T                                        # [folds, B]
    num = np.where(Mw > 0, Mw * np.where(np.isnan(D), 0.0, D), 0.0).sum(0)
    out = num / Mw.sum(0)
    out[(np.isnan(D) & (Mw > 0)).any(0)] = np.nan
    return out


def paired_contrast(A, B_, M, folds=None, seeds="mean", seed_key=None, fold_mode="shared", M_b=None):
    """Contrast A - B of two fit tables {fold: {seed: (point, draws)}} (see the module docstring).
    M: [B, len(folds)] fold multiplicities, columns in the order of folds. fold_mode="independent" needs M_b, the fold
    draw of B (A uses M). Returns {"evaluable", "reason", "folds", "point", "draws", "fold_points", "seeds"} in AUC
    units (not points)."""
    folds = sorted(A) if folds is None else list(folds)
    M = np.asarray(M)
    if M.shape[1] != len(folds):
        raise ValueError(f"fold multiplicities have {M.shape[1]} columns for {len(folds)} folds")
    parts, why = _fold_parts(A, B_, folds, M.shape[0], seeds, seed_key)
    if parts is None:
        return {"evaluable": False, "reason": why, "folds": folds}
    a_pt = np.array([p[0] for p in parts]); b_pt = np.array([p[1] for p in parts])
    DA = np.stack([p[2] for p in parts]); DB = np.stack([p[3] for p in parts])
    point = float(np.mean(a_pt - b_pt))
    if fold_mode == "shared":
        draws = _fold_mean(DA - DB, M)
    elif fold_mode == "independent":
        if M_b is None:
            raise ValueError("fold_mode=independent needs M_b")
        draws = _fold_mean(DA, M) - _fold_mean(DB, np.asarray(M_b))
    else:
        raise ValueError(f"fold_mode={fold_mode}")
    nan_pt = bool(np.isnan(point))
    return {"evaluable": not nan_pt, "reason": "point estimate undefined (a fold without both classes)" if nan_pt else "",
            "folds": folds, "point": point, "draws": draws, "fold_points": (a_pt - b_pt).tolist(),
            "seeds": {str(f): [str(s) for s in p[4]] for f, p in zip(folds, parts)}}


def fold_level(A, M, folds=None, seeds="mean", seed_key=None):
    """fold-weighted level of one fit table (e.g. an AUC rather than a difference), same weights as paired_contrast"""
    folds = sorted(A) if folds is None else list(folds)
    zero = {f: {s: (0.0, np.zeros(np.asarray(M).shape[0])) for s in A[f]} for f in folds if f in A}
    return paired_contrast(A, zero, M, folds, seeds, seed_key)


def difference(c1, c2):
    """draw-by-draw difference of two contrasts computed on the same draws (e.g. (S-G)_fused - (S-G)_first)"""
    if not (c1.get("evaluable") and c2.get("evaluable")):
        return {"evaluable": False, "reason": c1.get("reason") or c2.get("reason"), "folds": c1.get("folds")}
    return {"evaluable": True, "reason": "", "folds": c1["folds"], "point": c1["point"] - c2["point"],
            "draws": c1["draws"] - c2["draws"], "fold_points": (np.array(c1["fold_points"]) - np.array(c2["fold_points"])).tolist()}


def median_of(contrasts):
    """median over models of point and of every draw (P1R12-MC1, P1R14-MC1); a draw is NaN when any model's is NaN;
    an even list takes the mean of the middle two (numpy median)"""
    if not contrasts or not all(c.get("evaluable") for c in contrasts):
        return {"evaluable": False, "reason": "a required model is not evaluable", "folds": None}
    D = np.stack([c["draws"] for c in contrasts])
    d = np.median(D, axis=0); d[np.isnan(D).any(0)] = np.nan
    return {"evaluable": True, "reason": "", "folds": contrasts[0]["folds"], "point": float(np.median([c["point"] for c in contrasts])),
            "draws": d, "fold_points": None}


# ------------------------------------------------------------------ intervals and summaries
def ci(v):
    """95% percentile interval of the values that are not NaN, and how many were NaN (v2.2 ci_v22)"""
    v = np.asarray(v, dtype=np.float64); ok = ~np.isnan(v)
    if not ok.any():
        return [None, None], int(len(v))
    return [float(np.percentile(v[ok], 2.5)), float(np.percentile(v[ok], 97.5))], int((~ok).sum())


def summary(c, scale=100.0):
    """point, interval and NaN count of a contrast, in AUC points (full precision)"""
    if not c.get("evaluable"):
        return {"evaluable": False, "reason": c.get("reason", ""), "folds": c.get("folds")}
    lohi, nan = ci(scale * np.asarray(c["draws"]))
    return {"evaluable": True, "folds": c["folds"], "point": scale * c["point"], "ci": lohi, "nan_draws": nan,
            "B": int(len(c["draws"])), "fold_points": None if c.get("fold_points") is None else [scale * x for x in c["fold_points"]]}


def lower_bound_positive(s):
    """registered direction rule: full-precision point and the paired lower bound both strictly positive"""
    return bool(s.get("evaluable") and s["ci"][0] is not None and s["point"] > 0 and s["ci"][0] > 0)


def inside(s, lo, hi):
    """the whole 95% interval strictly inside (lo, hi)"""
    return bool(s.get("evaluable") and s["ci"][0] is not None and s["ci"][0] > lo and s["ci"][1] < hi)


# ------------------------------------------------------------------ exact enumeration (learners fixed)
def compositions(n, k):
    """every k-tuple of non-negative integers that sums to n"""
    if k == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in compositions(n - i, k - 1):
            yield (i,) + rest


def multinomial_pmf(c):
    n, k = sum(c), len(c)
    return math.factorial(n) / math.prod(math.factorial(x) for x in c) / k ** n


def exact_fold_distribution(a, b, mode="shared", ndigits=9):
    """exact distribution of the fold-resampled mean difference of the per-fold values a, b (learners fixed; n draws
    over n folds). shared: one draw of fold counts for both; independent: one draw per side. -> (values, probs)"""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64); n = len(a)
    comps = list(compositions(n, n)); pr = [multinomial_pmf(c) for c in comps]
    dist = {}
    if mode == "shared":
        for c, p in zip(comps, pr):
            v = round(float(np.dot(c, a - b)) / n, ndigits); dist[v] = dist.get(v, 0.0) + p
    elif mode == "independent":
        ma, mb = {}, {}
        for c, p in zip(comps, pr):
            va = round(float(np.dot(c, a)) / n, ndigits); ma[va] = ma.get(va, 0.0) + p
            vb = round(float(np.dot(c, b)) / n, ndigits); mb[vb] = mb.get(vb, 0.0) + p
        for va, pa in ma.items():
            for vb, pb in mb.items():
                v = round(va - vb, ndigits); dist[v] = dist.get(v, 0.0) + pa * pb
    else:
        raise ValueError(mode)
    vals = sorted(dist)
    return np.array(vals), np.array([dist[v] for v in vals])


def exact_quantile(vals, probs, q):
    """smallest value whose cumulative probability reaches q"""
    c = np.cumsum(probs)
    return float(vals[int(np.searchsorted(c, q - 1e-12))])
