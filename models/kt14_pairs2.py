"""The probe: gradient-boosted trees over population transition statistics and per-learner history features.

For position t: how did TRAINING learners do on question q_t right after the same recent steps? Seven population keys,
each a target encoding shrunk to the training difficulty of q_t (m = 20), with log counts:
(q_{t-1}, r_{t-1}) -> q_t, (q_{t-2}, r_{t-2}) -> q_t, (q*, r*) -> q_t with q* the most similar earlier question,
(q_{t-1}, r_{t-1}, q_{t-2}, r_{t-2}) -> q_t, (c_{t-1}, r_{t-1}) -> q_t, (q**, r**) -> q_t with q** the second most
similar earlier question, (q_{t-3}, r_{t-3}) -> q_t. Tables come only from training rows; rows used to fit the booster get
out-of-fold tables (other inner folds). These are added to the features of kt9_rich2 (and through it kt8, kt7, kt1).
Booster: XGBoost, depth 8, eta 0.03, subsample 0.8, colsample 0.7, min_child_weight 20, lambda 2, early stopping (150
rounds) on the validation fold.

Run it through kt12b_generic.py, which fills the three similarity arguments with "kc_q kc_q kc_c" (KC-set similarity of
questions, twice, and concept co-occurrence). Environment options used in the paper:
  FOLDS=0:1:...   outer folds to run (default all five)
  KEEP_ONLY=a:b   keep only these features (the population-only and item-difficulty ablations)
  KT_KINDS=test   test files to score (default test,test_window)
  XGB_DEVICE      cpu (default) or cuda
  ASOF_BLOCKS / ASOF_MODE / ASOF_SEED   the one-sided as-of audit of Appendix B (default off)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kt1_gbdt as K  # noqa: E402
import kt7_semantic as K7  # noqa: E402
import kt8_rich as K8  # noqa: E402
import kt9_rich2 as K9  # noqa: E402

NK = 7
PAIRS = [f"{a}{j}" for j in range(1, NK + 1) for a in ("pt", "pn")] + ["pt1_d", "pt3_d"]


@nb.njit(cache=True)
def _keys_row(c, q, r, sm, S, nq, out_k, out_y, out_e, k0, gq):
    L = c.shape[0]
    k = k0
    for t in range(L):
        if c[t] < 0:
            break
        if t >= 1 and sm[t] == 1 and r[t] >= 0:
            qt = q[t]
            for j in range(7):
                out_k[k, j] = -1
            if q[t - 1] >= 0 and r[t - 1] >= 0:
                out_k[k, 0] = (q[t - 1] * 2 + r[t - 1]) * nq + qt
                if c[t - 1] >= 0:
                    out_k[k, 4] = (c[t - 1] * 2 + r[t - 1]) * nq + qt
            if t >= 2 and q[t - 2] >= 0 and r[t - 2] >= 0:
                out_k[k, 1] = (q[t - 2] * 2 + r[t - 2]) * nq + qt
                if q[t - 1] >= 0 and r[t - 1] >= 0:
                    out_k[k, 3] = (((q[t - 1] * 2 + r[t - 1]) * (2 * nq)) + (q[t - 2] * 2 + r[t - 2])) * nq + qt
            if t >= 3 and q[t - 3] >= 0 and r[t - 3] >= 0:
                out_k[k, 6] = (q[t - 3] * 2 + r[t - 3]) * nq + qt
            b1 = -2.0; b2 = -2.0; j1 = -1; j2 = -1
            for j in range(t):
                if r[j] < 0 or q[j] < 0:
                    continue
                s = S[gq[qt], gq[q[j]]]
                if s > b1:
                    b2 = b1; j2 = j1; b1 = s; j1 = j
                elif s > b2:
                    b2 = s; j2 = j
            if j1 >= 0:
                out_k[k, 2] = (q[j1] * 2 + r[j1]) * nq + qt
            if j2 >= 0:
                out_k[k, 5] = (q[j2] * 2 + r[j2]) * nq + qt
            out_y[k] = r[t]; out_e[k] = qt
            k += 1
    return k


def keys(rows, S, nq):
    total = sum(len(r[4]) for r in rows)
    Kk = np.full((total, NK), -1, np.int64); y = np.zeros(total, np.float32); qt = np.zeros(total, np.int64)
    gq = (K7.GQ if K7.GQ is not None else np.arange(S.shape[0], dtype=np.int64))
    k = 0
    for c, q, kc, nkc, r, sm, f in rows:
        k = _keys_row(c, q, r, sm, S, nq, Kk, y, qt, k, gq)
    return Kk[:k], y[:k], qt[:k]


def tables(Kk, y):
    out = []
    for j in range(NK):
        m = Kk[:, j] >= 0
        u, inv = np.unique(Kk[m, j], return_inverse=True)
        out.append((u, np.bincount(inv, weights=y[m]), np.bincount(inv).astype(np.float64)))
    return out


def lookup(tabs, Kk, prior):
    F = np.full((len(Kk), len(PAIRS)), np.nan, np.float32)
    for j, (u, s, n) in enumerate(tabs):
        kk = Kk[:, j]
        pos = np.clip(np.searchsorted(u, kk), 0, len(u) - 1)
        hit = (kk >= 0) & (u[pos] == kk)
        ss = np.where(hit, s[pos], 0.0); nn = np.where(hit, n[pos], 0.0)
        F[:, 2 * j] = np.where(kk >= 0, (ss + 20 * prior) / (nn + 20), np.nan); F[:, 2 * j + 1] = np.log1p(nn)
    F[:, 2 * NK] = F[:, 0] - prior; F[:, 2 * NK + 1] = F[:, 4] - prior
    return F


def main():
    ap = argparse.ArgumentParser()
    # sim_q / sim_q2 / sim_c: names passed to kt8_rich.sim_from, which kt12b_generic.py replaces ("kc_q", "kc_q", "kc_c")
    ap.add_argument("data_dir"); ap.add_argument("dataset"); ap.add_argument("emb"); ap.add_argument("emb2"); ap.add_argument("cemb")
    ap.add_argument("--out", default="kt_results"); ap.add_argument("--tag", default="pairs2"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--depth", type=int, default=8); ap.add_argument("--colsample", type=float, default=0.7)
    a = ap.parse_args()
    d = Path(a.data_dir) / a.dataset
    t0 = time.time()
    tv = pd.read_csv(d / "train_valid_sequences_quelevel.csv")
    tests = {k: pd.read_csv(d / f"{k}_sequences_quelevel.csv") for k in __import__("os").environ.get("KT_KINDS", "test,test_window").split(",")}   # KT_KINDS=test: plain test only (very large window files)
    tv_rows = K.parse(tv, "question"); tv_ts = K8.parse_ts(tv)
    test_rows = {k: K.parse(v, "question") for k, v in tests.items()}; test_ts = {k: K8.parse_ts(v) for k, v in tests.items()}
    allr = tv_rows + [r for v in test_rows.values() for r in v]
    ncon = int(max((r[2][r[2] >= 0].max() if (r[2] >= 0).any() else 0) for r in allr)) + 1
    nq = max(int(max(r[1].max() for r in allr)) + 1, 1)
    E, S = K8.sim_from(a.emb, nq)
    Ec = E - E.mean(0)
    P = (Ec @ np.linalg.svd(Ec, full_matrices=False)[2][:8].T).astype(np.float32)
    S2 = K8.sim_from(a.emb2, nq)[1]; CS = K8.sim_from(a.cemb, ncon)[1]
    print(f"{a.dataset}: prepared in {time.time() - t0:.0f}s", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.dataset}_question_{a.tag}"
    res = {k: [] for k in tests}

    import os as _os
    all_names = K.FEATS + K7.SEM + K8.EXTRA + K9.EXTRA2 + PAIRS
    keep = np.ones(len(all_names), bool)
    # KEEP_ONLY=a:b:... (ablation): keep only these features, e.g. the pre-registered population-only model
    # q_te:pt1:pn1:pt2:pn2:pt4:pn4:pt1_d (item difficulty + transition tables of the last 1-2 steps) or the marginal q_te
    _only = [x for x in __import__("re").split(r"[,:;]", _os.environ.get("KEEP_ONLY", "")) if x]
    if _only:
        assert all(x in all_names for x in _only), [x for x in _only if x not in all_names]
        keep = np.array([n in _only for n in all_names])
        print("ablation: keeping only", [n for n, k_ in zip(all_names, keep) if k_], flush=True)

    # ASOF_BLOCKS=B (strict check; default 0 = off, the default computation is unchanged). "As-of" population statistics:
    # the training/validation events' own timestamps are cut into B blocks at their quantiles; a position whose event
    # time falls in block b reads ALL population statistics (kt1 difficulty / KC tables and KC transitions, and this
    # script's transition tables) built only from training events strictly before block b starts. Earlier events of the
    # same block are not used either, so this is stricter than an exact as-of join. Rows that fit the booster (still
    # out-of-fold), validation and test rows are treated the same way. Events without a timestamp never enter a table
    # and are read in block 0 (no population information). The block only selects which past training events may be
    # counted; no timestamp becomes a feature.
    _asof = int(_os.environ.get("ASOF_BLOCKS", "0"))
    if _asof:

        def raw_ts(df):
            # "asof_time" (if present) is a time-order column used ONLY to choose which training events may enter the
            # tables, e.g. raw order_id for AS2009, whose pyKT files have no timestamps; features never read it
            col = "asof_time" if "asof_time" in df.columns else "timestamps"
            if col not in df.columns:
                raise SystemExit("ASOF_BLOCKS needs timestamps (or an asof_time column) in the pyKT files")
            return [np.where(a >= 0, a / 1000.0, -1.0)
                    for a in (np.array([float(v) for v in s.split(",")]) for s in df[col].astype(str))]
        tv_raw = raw_ts(tv); test_raw = {k: raw_ts(v) for k, v in tests.items()}
        ev = np.concatenate([t_[(r[0] >= 0) & (r[4] >= 0) & (t_ >= 0)] for r, t_ in zip(tv_rows, tv_raw)])
        edges = np.quantile(ev, np.arange(1, _asof) / _asof); starts = np.r_[-np.inf, edges]
        n_miss = int(sum(((r[0] >= 0) & (t_ < 0)).sum() for r, t_ in zip(tv_rows, tv_raw)))
        print(f"as-of: {_asof} time blocks over {len(ev)} training/validation events, {n_miss} events without a timestamp", flush=True)

        def blk(t_):
            b = np.searchsorted(edges, t_, side="right"); b[t_ < 0] = 0
            return b

        def before(rows, raws, start):
            out_ = []
            for (c, q, kc, nkc, r, sm, f), t_ in zip(rows, raws):
                r2 = r.copy(); r2[((t_ >= start) | (t_ < 0)) & (r2 >= 0)] = -1
                out_.append((c, q, kc, nkc, r2, sm, f))
            return out_

        def tables_nz(Kk, yk):
            return [(u, s, n) if len(u) else (np.array([-2], np.int64), np.zeros(1), np.zeros(1)) for u, s, n in tables(Kk, yk)]

        # ASOF_MODE (amount-matched control of the as-of audit; default "past" = the as-of tables above):
        #   samesize: for block b, tables from a random subset of whole training ROWS (all times, future included) holding
        #             about as many events as the as-of tables of block b ("same amount of data, any time"); rows are
        #             kept whole so transition keys stay intact; the subset is fixed by a per-row random number (seed 7)
        #   withblock: as-of but the table cut is the END of block b (events of the test event's own period allowed)
        _amode = _os.environ.get("ASOF_MODE", "past")
        assert _amode in ("past", "samesize", "withblock")
        _row_u = np.random.default_rng(int(_os.environ.get("ASOF_SEED", "7"))).random(len(tv_rows))   # other draws: ASOF_SEED

        def src_for(src_rows, src_raws, b):
            if _amode == "withblock":
                return before(src_rows, src_raws, edges[b] if b < _asof - 1 else np.inf)
            if _amode == "past":
                return before(src_rows, src_raws, starts[b])
            n_all = sum(int(((r[0] >= 0) & (r[4] >= 0)).sum()) for r in src_rows)
            n_b = sum(int(((r[0] >= 0) & (r[4] >= 0) & (t_ >= 0) & (t_ < starts[b])).sum()) for r, t_ in zip(src_rows, src_raws))
            frac = n_b / max(n_all, 1)
            out_ = []
            for (c, q, kc, nkc, r, sm, f), uu in zip(src_rows, src_u_cur[0]):
                if uu >= frac:
                    r = np.where(r >= 0, -1, r)
                out_.append((c, q, kc, nkc, r, sm, f))
            return out_
        src_u_cur = [None]

        def build_asof(qrows, qraws, qtss, src_rows, src_raws, src_u=None):
            src_u_cur[0] = src_u
            qb = [blk(t_) for t_ in qraws]
            parts = []
            for b in range(_asof):
                idx = [i for i, (r, bb) in enumerate(zip(qrows, qb)) if ((bb == b) & (r[0] >= 0)).any()]
                if not idx:
                    continue
                src = src_for(src_rows, src_raws, b)
                Kb, yb, _ = keys(src, S, nq)
                X_, y_, ro_, po_ = build5([qrows[i] for i in idx], [qtss[i] for i in idx], K.te_tables(src, ncon, nq), tables_nz(Kb, yb))
                gro = np.asarray(idx, np.int64)[ro_]
                m = np.fromiter((qb[i][p] == b for i, p in zip(gro, po_)), bool, len(gro))
                parts.append((X_[m], y_[m], gro[m], po_[m]))
            X_ = np.concatenate([p_[0] for p_ in parts]); y_ = np.concatenate([p_[1] for p_ in parts])
            ro_ = np.concatenate([p_[2] for p_ in parts]); po_ = np.concatenate([p_[3] for p_ in parts])
            o = np.lexsort((po_, ro_))
            return X_[o], y_[o], ro_[o], po_[o]

    def build5(rows, tss, tabs_kt, ptabs):
        X, y, ro, po = K9.build4(rows, tss, tabs_kt, ncon, nq, S, P, S2, CS)
        Kk, yk, qt = keys(rows, S, nq)
        assert len(Kk) == len(X) and (yk == y).all()
        return np.hstack([X, lookup(ptabs, Kk, tabs_kt[1][qt])])[:, keep], y, ro, po

    # FOLDS=0:1 runs only those outer folds (e.g. one job per fold on the largest dataset); default all five.
    # Colon-separated because some job schedulers split exported values at commas.
    for fold in [int(x) for x in _os.environ.get("FOLDS", "0:1:2:3:4").replace(",", ":").split(":")]:
        idx_tr = [i for i, r in enumerate(tv_rows) if r[6] != fold]; idx_va = [i for i, r in enumerate(tv_rows) if r[6] == fold]
        tr = [tv_rows[i] for i in idx_tr]
        tabs = K.te_tables(tr, ncon, nq)
        Ktr, ytr_k, _ = keys(tr, S, nq)
        ptabs = tables(Ktr, ytr_k)
        Xs, ys = [], []
        for inner in range(5):
            if inner == fold:
                continue
            ip = [i for i in idx_tr if tv_rows[i][6] == inner]
            if _asof:
                rest_i = [i for i in idx_tr if tv_rows[i][6] != inner]
                Xp, yp, _, _ = build_asof([tv_rows[i] for i in ip], [tv_raw[i] for i in ip], [tv_ts[i] for i in ip],
                                          [tv_rows[i] for i in rest_i], [tv_raw[i] for i in rest_i], [_row_u[i] for i in rest_i])
                Xs.append(Xp); ys.append(yp)
                continue
            rest = [r for r in tr if r[6] != inner]
            Kr, yr, _ = keys(rest, S, nq)
            pt_inner = tables(Kr, yr)                              # out-of-fold: tables from the other inner folds
            Xp, yp, _, _ = build5([tv_rows[i] for i in ip], [tv_ts[i] for i in ip], K.te_tables(rest, ncon, nq), pt_inner)
            Xs.append(Xp); ys.append(yp)
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        if _asof:
            tr_raw = [tv_raw[i] for i in idx_tr]; tr_u = [_row_u[i] for i in idx_tr]
            Xva, yva, vro, vpo = build_asof([tv_rows[i] for i in idx_va], [tv_raw[i] for i in idx_va], [tv_ts[i] for i in idx_va], tr, tr_raw, tr_u)
        else:
            Xva, yva, vro, vpo = build5([tv_rows[i] for i in idx_va], [tv_ts[i] for i in idx_va], tabs, ptabs)
        params = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": _os.environ.get("XGB_DEVICE", "cpu"), "max_depth": a.depth,
                  "eta": 0.03, "subsample": 0.8, "colsample_bytree": a.colsample, "min_child_weight": 20, "lambda": 2.0, "seed": a.seed}
        dva = xgb.DMatrix(Xva, yva)
        bst = xgb.train(params, xgb.DMatrix(Xtr, ytr), 8000, evals=[(dva, "valid")], early_stopping_rounds=150, verbose_eval=False)
        it = (0, bst.best_iteration + 1)
        np.save(out / f"{tag}_valid_fold{fold}.npy", np.stack([vro, vpo, bst.predict(dva, iteration_range=it), yva]))
        line = f"fold {fold}: best round {bst.best_iteration + 1} valid AUC {bst.best_score:.4f}"

        def predict(Z):
            return bst.predict(xgb.DMatrix(Z), iteration_range=it)
        for kind, rows in test_rows.items():
            Xte, yte, ro, po = (build_asof(rows, test_raw[kind], test_ts[kind], tr, tr_raw, tr_u) if _asof
                                else build5(rows, test_ts[kind], tabs, ptabs))
            p = predict(Xte)
            res[kind].append((roc_auc_score(yte, p), accuracy_score(yte, p >= 0.5)))
            np.save(out / f"{tag}_{kind}_fold{fold}.npy", np.stack([ro, po, p, yte]))
            line += f" | {kind} AUC {res[kind][-1][0]:.4f} ACC {res[kind][-1][1]:.4f}"
        print(line + f" ({time.time() - t0:.0f}s)", flush=True)
    summ = {k: {"auc": float(np.mean([x[0] for x in v])), "acc": float(np.mean([x[1] for x in v]))} for k, v in res.items()}
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(out / (f"{tag}_summary.json" if "FOLDS" not in _os.environ else f"{tag}_summary_folds{_os.environ['FOLDS'].replace(':', '')}.json"), "w"))
    names = [n for n, k_ in zip(all_names, keep) if k_]
    imp = bst.get_score(importance_type="total_gain")
    print("top features:", ", ".join(names[int(k[1:])] for k, _ in sorted(imp.items(), key=lambda kv: -kv[1])[:20]))


if __name__ == "__main__":
    main()
