"""Feature module of the probe: further relation and pace features on top of kt8_rich.

Extra features at position t (history = positions < t of the same row):
  concept relations: accuracy weighted by the similarity of past questions' main concepts to the current one, and its
    residual against training-fold concept difficulty (in this repository the concept similarity CS is co-occurrence of
    concepts across questions, built by kt12b_generic.py);
  sharper / broader question similarity weights (sim^8, sim^1), the same over the last 20 interactions only;
  session pace: log time since the session started, mean log gap inside the session, and in-session accuracy on the
    current main concept; decayed similarity-weighted residual against training-fold question difficulty.
"""
import sys
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kt1_gbdt as K  # noqa: E402
import kt7_semantic as K7  # noqa: E402
import kt8_rich as K8  # noqa: E402

EXTRA2 = ["csem_wacc", "csem_wres", "sem8_wacc", "sem1_wacc", "sem_wacc_last20", "sem_wres_decay", "log_t_sess", "sess_mean_gap",
          "sess_c_acc", "sess_c_n"]


@nb.njit(cache=True)
def _extra2_row(c, q, r, sm, ts, S, CS, q_te, c_te, out, k0, gq):
    L = c.shape[0]
    k = k0
    for t in range(L):
        if c[t] < 0:
            break
        if t >= 1 and sm[t] == 1 and r[t] >= 0:
            qt = q[t]; ct = c[t]
            x = out[k]
            sess_start = 0
            for j in range(1, t + 1):
                if ts[j] >= 0 and ts[j - 1] >= 0 and ts[j] - ts[j - 1] > 3600.0:
                    sess_start = j
            cw = 0.0; cwr = 0.0; cwres = 0.0; w8 = 0.0; w8r = 0.0; w1 = 0.0; w1r = 0.0; wl = 0.0; wlr = 0.0
            wdres = 0.0; wd = 0.0; scn = 0.0; scc = 0.0; gsum = 0.0; gn = 0.0
            for j in range(t):
                if r[j] < 0 or q[j] < 0 or c[j] < 0:
                    continue
                cs = CS[ct, c[j]]
                if cs > 0:
                    w = cs * cs * cs * cs
                    cw += w; cwr += w * r[j]; cwres += w * (r[j] - c_te[c[j]])
                s = S[gq[qt], gq[q[j]]]
                if s > 0:
                    s2 = s * s; s4 = s2 * s2
                    w8 += s4 * s4; w8r += s4 * s4 * r[j]; w1 += s; w1r += s * r[j]
                    if t - j <= 20:
                        wl += s4; wlr += s4 * r[j]
                    dec = 0.95 ** (t - j)
                    wd += s4 * dec; wdres += s4 * dec * (r[j] - q_te[q[j]])
                if j >= sess_start:
                    if c[j] == ct:
                        scn += 1; scc += r[j]
                    if j > sess_start and ts[j] >= 0 and ts[j - 1] >= 0:
                        gsum += np.log1p(max(ts[j] - ts[j - 1], 0.0)); gn += 1
            x[0] = (cwr + 0.7 * 0.5) / (cw + 0.5); x[1] = cwres / (cw + 0.5)
            x[2] = (w8r + 0.7 * 0.5) / (w8 + 0.5); x[3] = (w1r + 0.7 * 0.5) / (w1 + 0.5); x[4] = (wlr + 0.7 * 0.5) / (wl + 0.5)
            x[5] = wdres / (wd + 0.5)
            x[6] = np.log1p(max(ts[t] - ts[sess_start], 0.0)) if (ts[t] >= 0 and ts[sess_start] >= 0) else np.nan
            x[7] = gsum / gn if gn > 0 else np.nan
            x[8] = (scc + 0.7) / (scn + 1); x[9] = scn
            k += 1
    return k


def build4(rows, tss, tabs, ncon, nq, S, P, S2, CS):
    X, y, ro, po = K8.build3(rows, tss, tabs, ncon, nq, S, P, S2)
    gq = (K7.GQ if K7.GQ is not None else np.arange(S.shape[0], dtype=np.int64))
    total = sum(len(r[4]) for r in rows)
    Z = np.full((total, len(EXTRA2)), np.nan, np.float32)
    k = 0
    for (c, q, kc, nkc, r, sm, f), ts in zip(rows, tss):
        k = _extra2_row(c, q, r, sm, ts, S, CS, tabs[1], tabs[0], Z, k, gq)
    assert k == len(X)
    return np.hstack([X, Z[:k]]), y, ro, po

