"""Best-LR+ (Schmucker, Wang, Hu & Mitchell, JEDM 2022, "Assessing the Performance of Online Students") on the pyKT
question-level protocol: the strongest published logistic-regression baseline, re-implemented feature by feature from
the authors' code (github.com/rschmucker/Large-Scale-Knowledge-Tracing, src/preprocessing/features/*.py; flags of
scripts/experiments/*/bestlr_plus.sh: -i -s -icA_TW -icW_TW -scA_TW -scW_TW -tcA_TW -tcW_TW -user_avg_correct -n_gram
-rpfa_F -rpfa_R -ppe).

Features at position t of a row (history = earlier positions of the same row, as for every model of the protocol):
  i      question one-hot
  s      KC one-hot of q_t (multi-hot for several KCs)
  *_TW   log(1 + count) of earlier attempts and of earlier correct answers in 5 windows (all time, < 30 d, < 7 d, < 1 d,
         < 1 h; an event counts when now - t_event < window), for the same question (5 + 5 shared columns), for each KC
         of q_t (5 + 5 columns per KC) and in total (5 + 5 shared columns)                     [time_window_features.py]
  avg    (earlier correct + 5 * r_bar) / (earlier attempts + 5), r_bar = mean correctness of the training rows of the
         fold (the authors hard-code the value of each of their datasets)                      [average_user_correct.py]
  n-gram one-hot of the last 10 responses (1024 columns), one extra column for the first 10 positions [n_gram_feature.py]
  R-PFA  per KC of q_t: F = recency-weighted failures (F <- d_F (1 - y + F)), R = recency-weighted proportion correct
         with 3 ghost attempts (P <- d_R (y + P), W <- d_R (1 + W), W_0 = sum_{i=1..3} d_R^i; R = P / W)    [rpfa.py]
  PPE    per KC of q_t: N^0.1 * T^-d with T = (sum ts^0.4)(sum ts^0.6), ts = 1e-4 + (now - t_i) in days over the earlier
         attempts on the KC, d = b + m * mean(1 / ln(e + lag)) over the gaps including the one to now; 0 without an
         earlier attempt                                                                          [ppe.py:ppe_val]
(d_F, d_R, b, m): the authors tuned them per dataset; we take their four published settings (ElemMath, EdNet, Eedi,
Junyi15; extract_features.py RPFA_PARAMS / PPE_PARAMS) and pick one on the validation fold. Learner: L2 logistic
regression, C in {0.1, 1, 10} on the validation fold, as for our Best-LR (the authors used C = 1).

Time: the same timestamps as our model (kt8 parse_ts: TS_SHIFT=3 is the strict headline timing, so this baseline sees
exactly the time information our model sees); TS_SHIFT=0 gives the raw timestamps of the original formulation (tag
suffix _ts0). Missing timestamps (-1): an event without time counts only in the all-time window, PPE is 0.

python -I kt25_bestlrplus.py <pyKT data dir> <dataset> [--folds 0 1 2 3 4] [--kinds test,test_window] [--out kt_results]

kt25_bestlrplus_fix.py (Addendum v2.4a-2) is this file, the cluster copy with SHA-256 027f079e..., plus one switch for the
PG refits of section 13.2 of Addendum v2.2: --fix_setting <elemmath|ednet|eedi|junyi15> --fix_C <0.1|1|10> skips the
search over settings and C and fits the given recipe on the fold's training rows; the validation predictions, the test
predictions and the summary are written as usual, under the same tag, and the summary's chosen field gains
"fixed": true. Without the switch every output is byte-identical to that of 027f079e.

python -I kt25_bestlrplus_fix.py <pyKT data dir> <dataset> --folds <f> --kinds test --fix_setting <name> --fix_C <C> --out DIR
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kt1_gbdt as K  # noqa: E402
import kt8_rich as K8  # noqa: E402

t0 = time.time()

# the authors' four tuned settings: (d_F, d_R, ppe_b, ppe_m)
SETTINGS = {"elemmath": (0.8, 0.8, 0.01, 0.028), "ednet": (0.9, 1.0, 0.01, 0.02), "eedi": (0.8, 1.0, 0.014, 0.02),
            "junyi15": (0.9, 0.7, 0.026, 0.02)}
WIN = np.array([np.inf, 30 * 86400.0, 7 * 86400.0, 86400.0, 3600.0])
NG = 10; NGC = 2 ** NG + 1
GHOST = 3


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


def layout(nq, nc):
    o = {}
    o["kc"] = nq; o["kca"] = o["kc"] + nc; o["kcw"] = o["kca"] + 5 * nc
    o["ita"] = o["kcw"] + 5 * nc; o["itw"] = o["ita"] + 5; o["toa"] = o["itw"] + 5; o["tow"] = o["toa"] + 5
    o["avg"] = o["tow"] + 5; o["ng"] = o["avg"] + 1; o["rf"] = o["ng"] + NGC; o["rr"] = o["rf"] + nc; o["pp"] = o["rr"] + nc
    o["n"] = o["pp"] + nc
    return o


@nb.njit(cache=True)
def _has(kc, nkc, i, c):
    for j in range(nkc[i]):
        if kc[i, j] == c:
            return True
    return False


@nb.njit(cache=True)
def _ppe(times, n, now, b, m):
    """ppe_val of the authors' code for the n earlier times (seconds) and the current time."""
    if n < 1:
        return 0.0
    s4 = 0.0; s6 = 0.0; inv = 0.0
    for i in range(n):
        d_ = 1e-4 + (now - times[i]) / 86400.0
        s4 += d_ ** 0.4; s6 += d_ ** 0.6
        nxt = now if i == n - 1 else times[i + 1]
        inv += 1.0 / np.log(np.e + (nxt - times[i]) / 86400.0)
    d = b + m * inv / n
    return (n ** 0.1) * (s4 * s6) ** (-d)


@nb.njit(cache=True)
def _row(q, kc, nkc, r, sm, ts, nc, ri, rbar, dF, dR, pb, pm, OKC, OKCA, OKCW, OITA, OITW, OTOA, OTOW, OAVG, ONG, ORF, ORR, OPP,
         R_, C_, V_, y, ro, po, k, e, win):
    L = len(r)
    Fk = np.zeros(nc); Pk = np.zeros(nc); g0 = 0.0
    for i in range(1, GHOST + 1):
        g0 += dR ** i
    Wk = np.full(nc, g0)
    tbuf = np.zeros(L)
    code = 0; n_all = 0.0; c_all = 0.0
    for t in range(L):
        if r[t] < 0:
            break
        if t >= 1 and sm[t] == 1:
            now = ts[t]
            ta = np.zeros(5); tw = np.zeros(5); ia = np.zeros(5); iw = np.zeros(5)
            for i in range(t):
                ok = now >= 0 and ts[i] >= 0
                for w in range(5):
                    if w == 0 or (ok and now - ts[i] < win[w]):
                        ta[w] += 1.0; tw[w] += r[i]
                        if q[i] == q[t]:
                            ia[w] += 1.0; iw[w] += r[i]
            R_[e] = k; C_[e] = q[t]; V_[e] = 1.0; e += 1
            for w in range(5):
                if ia[w] > 0:
                    R_[e] = k; C_[e] = OITA + w; V_[e] = np.log1p(ia[w]); e += 1
                if iw[w] > 0:
                    R_[e] = k; C_[e] = OITW + w; V_[e] = np.log1p(iw[w]); e += 1
                if ta[w] > 0:
                    R_[e] = k; C_[e] = OTOA + w; V_[e] = np.log1p(ta[w]); e += 1
                if tw[w] > 0:
                    R_[e] = k; C_[e] = OTOW + w; V_[e] = np.log1p(tw[w]); e += 1
            R_[e] = k; C_[e] = OAVG; V_[e] = (c_all + 5.0 * rbar) / (n_all + 5.0); e += 1
            R_[e] = k; C_[e] = ONG + (NGC - 1 if t < NG else code); V_[e] = 1.0; e += 1
            for j in range(nkc[t]):
                c = kc[t, j]
                R_[e] = k; C_[e] = OKC + c; V_[e] = 1.0; e += 1
                ka = np.zeros(5); kw = np.zeros(5); nt = 0
                for i in range(t):
                    if not _has(kc, nkc, i, c):
                        continue
                    ok = now >= 0 and ts[i] >= 0
                    for w in range(5):
                        if w == 0 or (ok and now - ts[i] < win[w]):
                            ka[w] += 1.0; kw[w] += r[i]
                    if ok:
                        tbuf[nt] = ts[i]; nt += 1
                for w in range(5):
                    if ka[w] > 0:
                        R_[e] = k; C_[e] = OKCA + 5 * c + w; V_[e] = np.log1p(ka[w]); e += 1
                    if kw[w] > 0:
                        R_[e] = k; C_[e] = OKCW + 5 * c + w; V_[e] = np.log1p(kw[w]); e += 1
                if Fk[c] != 0:
                    R_[e] = k; C_[e] = ORF + c; V_[e] = Fk[c]; e += 1
                if Pk[c] != 0:
                    R_[e] = k; C_[e] = ORR + c; V_[e] = Pk[c] / Wk[c]; e += 1
                if now >= 0 and nt > 0:
                    R_[e] = k; C_[e] = OPP + c; V_[e] = _ppe(tbuf, nt, now, pb, pm); e += 1
            y[k] = r[t]; ro[k] = ri; po[k] = t
            k += 1
        for j in range(nkc[t]):
            c = kc[t, j]
            Fk[c] = dF * ((1 - r[t]) + Fk[c]); Pk[c] = dR * (r[t] + Pk[c]); Wk[c] = dR * (1.0 + Wk[c])
        n_all += 1.0; c_all += r[t]
        code = ((2 * code) % (NGC - 1)) + r[t]
    return k, e


def design(rows, tss, nq, nc, rbar, setting):
    dF, dR, pb, pm = setting
    o = layout(nq, nc)
    total = 0; cap = 0
    for rr in rows:
        msk = (rr[4] >= 0) & (rr[5] == 1)
        msk[0] = False
        total += int(msk.sum()); cap += int((4 + 20 + 14 * rr[3][msk]).sum())
    R_ = np.zeros(cap, np.int32); C_ = np.zeros(cap, np.int32); V_ = np.zeros(cap, np.float64)
    y = np.zeros(total); ro = np.zeros(total, np.int64); po = np.zeros(total, np.int64)
    k = e = 0
    for i, ((c, q, kc, nkc, r, sm, f), ts) in enumerate(zip(rows, tss)):
        k, e = _row(np.maximum(q, 0), kc, nkc, r, sm, ts.astype(np.float64), nc, i, rbar, dF, dR, pb, pm, o["kc"], o["kca"], o["kcw"],
                    o["ita"], o["itw"], o["toa"], o["tow"], o["avg"], o["ng"], o["rf"], o["rr"], o["pp"], R_, C_, V_, y, ro, po, k, e, WIN)
    assert k <= total and e <= cap
    X = sp.csr_matrix((V_[:e], (R_[:e], C_[:e])), shape=(k, o["n"]))
    return X, y[:k], ro[:k], po[:k]


def read(d, f):
    df = pd.read_csv(d / f)
    rows = K.parse(df, "question")
    if "timestamps" in df.columns:
        tss = K8.parse_ts(df)
    else:
        tss = [np.full(len(rr[4]), -1.0) for rr in rows]
    return rows, tss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir"); ap.add_argument("dataset")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4]); ap.add_argument("--out", default=str(HERE / "kt_results"))
    ap.add_argument("--kinds", default="test,test_window")
    ap.add_argument("--fix_setting", default=""); ap.add_argument("--fix_C", type=float, default=None)
    a = ap.parse_args()
    if bool(a.fix_setting) != (a.fix_C is not None):
        raise SystemExit("--fix_setting and --fix_C go together")
    if a.fix_setting and (a.fix_setting not in SETTINGS or a.fix_C not in (0.1, 1.0, 10.0)):
        raise SystemExit(f"recipe ({a.fix_setting}, {a.fix_C}) is not in the search grid")
    d = Path(a.data_dir) / a.dataset
    kinds = a.kinds.replace(":", ",").split(",")
    tv_rows, tv_ts = read(d, "train_valid_sequences_quelevel.csv")
    te = {k_: read(d, f"{k_}_sequences_quelevel.csv") for k_ in kinds}
    allr = tv_rows + [r for v in te.values() for r in v[0]]
    nc = int(max((r[2][r[2] >= 0].max() if (r[2] >= 0).any() else 0) for r in allr)) + 1
    nq = max(int(max(r[1].max() for r in allr)) + 1, 1)
    has_t = any((t_ >= 0).any() for t_ in tv_ts)
    mode = os.environ.get("TS_SHIFT", "0")
    suffix = "" if mode == "3" else f"_ts{mode}"
    if os.environ.get("NO_TS") == "1":
        suffix += "_nots"
    tag = f"{a.dataset}_question_bestlrplus{suffix}"
    log(f"{a.dataset}: {nq} questions, {nc} KCs, timestamps {'yes' if has_t else 'none'} (TS_SHIFT={mode}), {layout(nq, nc)['n']} columns; tag {tag}")
    out = Path(a.out)
    res = {k_: [] for k_ in kinds}
    chosen = {}
    for fold in a.folds:
        idx_tr = [i for i, r in enumerate(tv_rows) if r[6] != fold]; idx_va = [i for i, r in enumerate(tv_rows) if r[6] == fold]
        tr, tr_ts = [tv_rows[i] for i in idx_tr], [tv_ts[i] for i in idx_tr]
        va, va_ts = [tv_rows[i] for i in idx_va], [tv_ts[i] for i in idx_va]
        rbar = float(np.mean(np.concatenate([r[4][r[4] >= 0] for r in tr])))
        if a.fix_setting:                                      # Addendum v2.4a-2: the given recipe, no search
            name = a.fix_setting; st = SETTINGS[name]
            Xtr, ytr, _, _ = design(tr, tr_ts, nq, nc, rbar, st)
            Xva, yva, vro, vpo = design(va, va_ts, nq, nc, rbar, st)
            bC = float(a.fix_C)
            bm = LogisticRegression(C=bC, max_iter=2000, solver="lbfgs").fit(Xtr, ytr)
            bauc = roc_auc_score(yva, bm.decision_function(Xva))
            log(f"fold {fold}: fixed setting {name} C {bC} valid AUC {bauc:.4f}")
        else:
            best = None
            for name, st in SETTINGS.items():                      # their four settings at C = 1, then C on the best one
                Xtr, ytr, _, _ = design(tr, tr_ts, nq, nc, rbar, st)
                Xva, yva, vro, vpo = design(va, va_ts, nq, nc, rbar, st)
                m = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(Xtr, ytr)
                auc = roc_auc_score(yva, m.decision_function(Xva))
                log(f"fold {fold}: setting {name} {st} C 1 valid AUC {auc:.4f}")
                if best is None or auc > best[0]:
                    best = (auc, name, 1.0, m, Xtr, ytr, Xva, yva, vro, vpo)
                del Xtr, Xva
            auc0, name, _, m0, Xtr, ytr, Xva, yva, vro, vpo = best
            st = SETTINGS[name]
            bC, bm, bauc = 1.0, m0, auc0
            for C in (0.1, 10.0):
                m = LogisticRegression(C=C, max_iter=2000, solver="lbfgs").fit(Xtr, ytr)
                auc = roc_auc_score(yva, m.decision_function(Xva))
                log(f"fold {fold}: setting {name} C {C} valid AUC {auc:.4f}")
                if auc > bauc:
                    bC, bm, bauc = C, m, auc
        chosen[fold] = {"setting": name, "params": st, "C": bC, "valid_auc": bauc, "r_bar": rbar}
        if a.fix_setting:
            chosen[fold]["fixed"] = True
        np.save(out / f"{tag}_valid_fold{fold}.npy", np.stack([vro, vpo, bm.predict_proba(Xva)[:, 1], yva]))
        line = f"fold {fold}: setting {name} C {bC} valid AUC {bauc:.4f}"
        for k_, (rows_, ts_) in te.items():
            X, y, ro, po = design(rows_, ts_, nq, nc, rbar, st)
            p = bm.predict_proba(X)[:, 1]
            res[k_].append((roc_auc_score(y, p), accuracy_score(y, p >= 0.5)))
            np.save(out / f"{tag}_{k_}_fold{fold}.npy", np.stack([ro, po, p, y]))
            line += f" | {k_} AUC {res[k_][-1][0]:.4f} ACC {res[k_][-1][1]:.4f}"
        log(line)
    summ = {k_: {"auc": float(np.mean([x[0] for x in v])), "acc": float(np.mean([x[1] for x in v])),
                 "auc_folds": [float(x[0]) for x in v]} for k_, v in res.items()}
    summ["folds"] = a.folds; summ["chosen"] = chosen
    log(json.dumps(summ))
    json.dump(summ, open(out / (f"{tag}_summary.json" if a.folds == [0, 1, 2, 3, 4] else f"{tag}_summary_f{''.join(map(str, a.folds))}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
