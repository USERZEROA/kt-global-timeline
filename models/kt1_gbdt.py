"""Feature module of the probe: per-learner history features and training-fold difficulty tables.

Same information as pyKT's deep models: every row of a pyKT sequence file is processed on its own, and the features at
position t use only positions < t of that row, plus statistics learned from the training folds (difficulty of each
question and concept, concept-to-concept transitions). Evaluated positions are pyKT's: t >= 1 with selectmask == 1.
Used by kt7_semantic, kt8_rich, kt9_rich2 and kt14_pairs2 (the probe is run through kt12b_generic.py), and by
kt25_bestlrplus.py for parsing.
"""
import math

import numba as nb
import numpy as np

FEATS = ["t", "c_te", "q_te", "c_freq", "q_freq", "n_c_te", "n", "acc", "ew5", "ew2", "ew05", "r1", "r2", "r3", "r4", "r5",
         "cn", "cc", "cacc", "cr1", "cr2", "c_since", "c_ew", "c_streak", "qn", "qr1", "q_since",
         "elo", "elo_c", "elo_p", "res_ew", "res_c", "uniq_c", "c_first", "same_c_prev", "kc_n", "kc_minacc", "kc_meanacc",
         "q_te_resid", "elo_q", "t_frac",
         # practice runs (consecutive attempts on the same concept), mastery events, transfer from the previous concept
         "run_len", "run_correct", "run_wrong", "run_streak", "n_mastered", "c_mastered", "prev_c_acc", "prev_r_same_c",
         "c_wrong_since_last_correct", "trans_te"]
NF = len(FEATS)
MAXC = 8          # max KCs per question handled for multi-KC features


@nb.njit(cache=True)
def _row_feats(c, q, kc, nkc, r, sm, c_te, q_te, c_freq, q_freq, n_c_te, out_X, out_y, out_k, row_id, out_row, out_pos, ncon, nq, trans):
    """Features for all evaluated positions of one row. c: main concept per position, q: question (-1 if none),
    kc: [L, MAXC] concepts of the question (-1 padded), r: responses. Returns number of rows written."""
    L = c.shape[0]
    k = out_k
    cn = np.zeros(ncon); cc = np.zeros(ncon); clast = np.full(ncon, -1); cr1 = np.full(ncon, -1.0); cr2 = np.full(ncon, -1.0)
    cew = np.full(ncon, np.nan); cstreak = np.zeros(ncon); elo_c = np.zeros(ncon); resc = np.zeros(ncon); resn = np.zeros(ncon)
    qn_a = np.zeros(nq); qr1_a = np.full(nq, -1.0); qlast = np.full(nq, -1)
    n = 0.0; s = 0.0; ew5 = np.nan; ew2 = np.nan; ew05 = np.nan
    h = np.full(5, -1.0)
    elo = 0.0; res_ew = np.nan; uniq = 0.0; prev_c = -1
    run_c = -1; run_len = 0.0; run_cor = 0.0; run_wr = 0.0; run_st = 0.0; n_mast = 0.0
    c_mast = np.zeros(ncon); c_wsl = np.zeros(ncon)
    for t in range(L):
        ct = c[t]
        if ct < 0:
            break
        qt = q[t]
        if t >= 1 and sm[t] == 1 and r[t] >= 0:
            x = out_X[k]
            x[0] = t; x[1] = c_te[ct]; x[2] = q_te[qt] if qt >= 0 else np.nan; x[3] = c_freq[ct]; x[4] = q_freq[qt] if qt >= 0 else np.nan
            x[5] = n_c_te[ct]; x[6] = n; x[7] = (s + 0.7 * 2) / (n + 2); x[8] = ew5; x[9] = ew2; x[10] = ew05
            for j in range(5):
                x[11 + j] = h[j]
            x[16] = cn[ct]; x[17] = cc[ct]; x[18] = (cc[ct] + c_te[ct] * 2) / (cn[ct] + 2); x[19] = cr1[ct]; x[20] = cr2[ct]
            x[21] = t - clast[ct] if clast[ct] >= 0 else -1; x[22] = cew[ct]; x[23] = cstreak[ct]
            if qt >= 0:
                x[24] = qn_a[qt]; x[25] = qr1_a[qt]; x[26] = t - qlast[qt] if qlast[qt] >= 0 else -1
            else:
                x[24] = np.nan; x[25] = np.nan; x[26] = np.nan
            beta = -math.log(max(q_te[qt], 1e-3) / max(1 - q_te[qt], 1e-3)) if qt >= 0 else -math.log(max(c_te[ct], 1e-3) / max(1 - c_te[ct], 1e-3))
            x[27] = elo; x[28] = elo_c[ct]; x[29] = 1.0 / (1.0 + math.exp(-(elo + elo_c[ct] - beta)))
            x[30] = res_ew; x[31] = resc[ct] / resn[ct] if resn[ct] > 0 else np.nan; x[32] = uniq
            x[33] = 1.0 if cn[ct] == 0 else 0.0; x[34] = 1.0 if prev_c == ct else 0.0
            # multi-KC questions: aggregate over the question's KCs
            m = nkc[t]; mn = 1e9; sm_acc = 0.0; tot = 0.0
            for j in range(m):
                kk = kc[t, j]
                a = (cc[kk] + c_te[kk] * 2) / (cn[kk] + 2)
                mn = min(mn, a); sm_acc += a; tot += cn[kk]
            x[35] = tot; x[36] = mn if m > 0 else np.nan; x[37] = sm_acc / m if m > 0 else np.nan
            x[38] = (q_te[qt] - c_te[ct]) if qt >= 0 else np.nan
            x[39] = -beta; x[40] = t / L
            same = run_c == ct
            x[41] = run_len if same else 0.0; x[42] = run_cor if same else 0.0; x[43] = run_wr if same else 0.0
            x[44] = run_st if same else 0.0; x[45] = n_mast; x[46] = c_mast[ct]
            x[47] = (cc[prev_c] + c_te[prev_c] * 2) / (cn[prev_c] + 2) if prev_c >= 0 else np.nan
            x[48] = cr1[ct]; x[49] = c_wsl[ct]
            x[50] = trans[prev_c, ct] if prev_c >= 0 else np.nan
            out_y[k] = r[t]; out_row[k] = row_id; out_pos[k] = t
            k += 1
        # ---- update with the response at t
        rt = r[t]
        if rt < 0:
            continue
        beta = -math.log(max(q_te[qt], 1e-3) / max(1 - q_te[qt], 1e-3)) if qt >= 0 else -math.log(max(c_te[ct], 1e-3) / max(1 - c_te[ct], 1e-3))
        pe = 1.0 / (1.0 + math.exp(-(elo + elo_c[ct] - beta)))
        g = rt - pe
        elo += 0.4 / (1 + 0.05 * n) * g
        mm = nkc[t]
        for j in range(mm):
            kk = kc[t, j]
            elo_c[kk] += 0.3 / (1 + 0.1 * cn[kk]) * g
        res = rt - (q_te[qt] if qt >= 0 else c_te[ct])
        res_ew = res if res_ew != res_ew else 0.7 * res_ew + 0.3 * res
        for j in range(mm):
            kk = kc[t, j]
            if cn[kk] == 0:
                uniq += 1
            cn[kk] += 1; cc[kk] += rt; cr2[kk] = cr1[kk]; cr1[kk] = rt; clast[kk] = t
            cew[kk] = rt if cew[kk] != cew[kk] else 0.6 * cew[kk] + 0.4 * rt
            cstreak[kk] = cstreak[kk] + 1 if rt > 0 else 0
            resc[kk] += res; resn[kk] += 1
        if qt >= 0:
            qn_a[qt] += 1; qr1_a[qt] = rt; qlast[qt] = t
        if run_c == ct:
            run_len += 1; run_cor += rt; run_wr += 1 - rt; run_st = run_st + 1 if rt > 0 else 0
        else:
            run_c = ct; run_len = 1; run_cor = rt; run_wr = 1 - rt; run_st = 1 if rt > 0 else 0
        if run_st == 3:
            n_mast += 1; c_mast[ct] += 1
        c_wsl[ct] = 0 if rt > 0 else c_wsl[ct] + 1
        n += 1; s += rt
        ew5 = rt if ew5 != ew5 else 0.5 * ew5 + 0.5 * rt
        ew2 = rt if ew2 != ew2 else 0.8 * ew2 + 0.2 * rt
        ew05 = rt if ew05 != ew05 else 0.95 * ew05 + 0.05 * rt
        for j in range(4, 0, -1):
            h[j] = h[j - 1]
        h[0] = rt
        prev_c = ct
    return k


def parse(df, level):
    """Arrays per row: main concept, question, KC matrix, responses, selectmasks."""
    rows = []
    has_q = "questions" in df.columns
    for _, row in df.iterrows():
        cs = [x for x in str(row["concepts"]).split(",")]
        rs = np.array([int(x) for x in str(row["responses"]).split(",")], dtype=np.int64)
        sm = np.array([int(x) for x in str(row["selectmasks"]).split(",")], dtype=np.int64)
        qs = np.array([int(x) for x in str(row["questions"]).split(",")], dtype=np.int64) if has_q else np.full(len(rs), -1, np.int64)
        L = len(rs)
        kc = np.full((L, MAXC), -1, np.int64); nkc = np.zeros(L, np.int64); c = np.full(L, -1, np.int64)
        for t, s in enumerate(cs):
            if s == "-1":
                continue
            parts = [int(p) for p in s.split("_")][:MAXC]
            kc[t, :len(parts)] = parts; nkc[t] = len(parts); c[t] = parts[0]
        rows.append((c, qs, kc, nkc, rs, sm, int(row["fold"]) if "fold" in row else -1))
    return rows


def te_tables(rows, ncon, nq, prior_w=5.0):
    """Difficulty (mean correctness) per concept and per question from training rows only, shrunk to the global mean."""
    cs = np.zeros(ncon); cn = np.zeros(ncon); qs = np.zeros(nq); qn = np.zeros(nq); tot = 0.0; num = 0.0
    for c, q, kc, nkc, r, sm, f in rows:
        ok = (c >= 0) & (r >= 0)
        for t in np.flatnonzero(ok):
            for j in range(nkc[t]):
                cs[kc[t, j]] += r[t]; cn[kc[t, j]] += 1
            if q[t] >= 0:
                qs[q[t]] += r[t]; qn[q[t]] += 1
            tot += r[t]; num += 1
    g = tot / max(num, 1)
    c_te = (cs + prior_w * g) / (cn + prior_w)
    q_te = (qs + prior_w * g) / (qn + prior_w)
    ts = np.zeros((ncon, ncon)); tn = np.zeros((ncon, ncon))
    for c, q, kc, nkc, r, sm, f in rows:
        for t in range(1, len(c)):
            if c[t] < 0 or c[t - 1] < 0 or r[t] < 0:
                continue
            ts[c[t - 1], c[t]] += r[t]; tn[c[t - 1], c[t]] += 1
    trans = (ts + 10 * c_te[None, :]) / (tn + 10)
    return c_te, q_te, np.log1p(cn), np.log1p(qn), cn, trans


def build(rows, tabs, ncon, nq):
    c_te, q_te, c_freq, q_freq, cnt, trans = tabs
    n_c_te = np.log1p(cnt)
    total = sum(len(r[4]) for r in rows)
    X = np.full((total, NF), np.nan, np.float32); y = np.zeros(total, np.float32); ro = np.zeros(total, np.int64); po = np.zeros(total, np.int64)
    k = 0
    for i, (c, q, kc, nkc, r, sm, f) in enumerate(rows):
        k = _row_feats(c, q, kc, nkc, r, sm, c_te, q_te, c_freq, q_freq, n_c_te, X, y, k, i, ro, po, ncon, nq, trans)
    return X[:k], y[:k], ro[:k], po[:k]

