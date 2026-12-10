"""Feature module of the probe: timing features and further question-relation features on top of kt7_semantic.

Extra features at position t (history = positions < t of the same row; all inputs are in pyKT's sequence files):
  timing (timestamps column, see parse_ts): log gap to the previous interaction, position and accuracy inside the
  current session (gap > 1 h starts a new session), number of sessions so far, log time since the last attempt of the
  same question, log time since the row started, log time since the most similar past question;
  relations: second and third most similar past questions (similarity, result), decayed similarity-weighted accuracy
  (w = sim^4 * 0.95^(t-j)), similarity-weighted accuracy inside the current session, and the same max / result /
  weighted accuracy under a second similarity matrix S2. In this repository kt12b_generic.py passes the same KC-set
  similarity as S and S2, so the three sem2_* features repeat kt7's sem_* features.
"""
import sys
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kt1_gbdt as K  # noqa: E402
import kt7_semantic as K7  # noqa: E402

EXTRA = ["log_dt_prev", "sess_pos", "sess_acc", "n_sess", "log_t_since_q", "log_t_since_start", "log_t_since_sim",
         "sim2", "r2_sim", "sim3", "r3_sim", "sem_wacc_decay", "sem_wacc_sess", "sem2_max", "sem2_r_at_max", "sem2_wacc"]


@nb.njit(cache=True)
def _extra_row(c, q, r, sm, ts, S, S2, out, k0, gq):
    L = c.shape[0]
    k = k0
    for t in range(L):
        if c[t] < 0:
            break
        if t >= 1 and sm[t] == 1 and r[t] >= 0:
            qt = q[t]
            x = out[k]
            # sessions up to t
            sess_start = 0; n_sess = 1.0
            for j in range(1, t + 1):
                if ts[j] >= 0 and ts[j - 1] >= 0 and ts[j] - ts[j - 1] > 3600.0:
                    sess_start = j; n_sess += 1
            s1 = -2.0; s2 = -2.0; s3 = -2.0; r1 = -1.0; r2 = -1.0; r3 = -1.0; j1 = -1
            wd = 0.0; wdr = 0.0; wsn = 0.0; wsr = 0.0; sc = 0.0; sn = 0.0; last_q = -1.0
            b2 = -2.0; rb2 = -1.0; w2 = 0.0; w2r = 0.0
            for j in range(t):
                if r[j] < 0 or q[j] < 0:
                    continue
                s = S[gq[qt], gq[q[j]]]
                if s > s1:
                    s3 = s2; r3 = r2; s2 = s1; r2 = r1; s1 = s; r1 = r[j]; j1 = j
                elif s > s2:
                    s3 = s2; r3 = r2; s2 = s; r2 = r[j]
                elif s > s3:
                    s3 = s; r3 = r[j]
                if s > 0:
                    w = s * s * s * s
                    dec = 0.95 ** (t - j)
                    wd += w * dec; wdr += w * dec * r[j]
                    if j >= sess_start:
                        wsn += w; wsr += w * r[j]
                if j >= sess_start:
                    sn += 1; sc += r[j]
                if q[j] == qt:
                    last_q = j
                s_b = S2[gq[qt], gq[q[j]]]
                if s_b > b2:
                    b2 = s_b; rb2 = r[j]
                if s_b > 0:
                    w = s_b * s_b * s_b * s_b
                    w2 += w; w2r += w * r[j]
            has_t = ts[t] >= 0 and ts[t - 1] >= 0
            x[0] = np.log1p(max(ts[t] - ts[t - 1], 0.0)) if has_t else np.nan
            x[1] = t - sess_start; x[2] = (sc + 0.7) / (sn + 1); x[3] = n_sess
            x[4] = np.log1p(max(ts[t] - ts[int(last_q)], 0.0)) if (last_q >= 0 and has_t) else -1.0
            x[5] = np.log1p(max(ts[t] - ts[0], 0.0)) if has_t else np.nan
            x[6] = np.log1p(max(ts[t] - ts[j1], 0.0)) if (j1 >= 0 and has_t) else -1.0
            x[7] = s2; x[8] = r2; x[9] = s3; x[10] = r3
            x[11] = (wdr + 0.7 * 0.5) / (wd + 0.5); x[12] = (wsr + 0.7 * 0.5) / (wsn + 0.5)
            x[13] = b2; x[14] = rb2; x[15] = (w2r + 0.7 * 0.5) / (w2 + 0.5)
            k += 1
    return k


def parse_ts(df):
    """Timestamps in seconds (-1 = missing).
    TS_SHIFT=0: the raw timestamps.
    TS_SHIFT=2 (strict): position t sees, as "now", only the last timestamp STRICTLY EARLIER than its own, i.e. the time
      of the previous answer batch. Needed where the recorded time is the answer/submission time (e.g. NIPS34
      DateAnswered, KDD Cup First Transaction Time): ts[t] - ts[t-1] contains the time spent on question t, and when
      items are submitted in batches even ts[t-1] can be the submission time of the batch that contains t. Earlier
      positions are transformed the same way, so no feature ever reads a time that is not known before question t is
      attempted.
    TS_SHIFT=3 (used for all results, fully causal): the TS_SHIFT=2 value of position t-1, so features at t depend only
      on ts[0..t-1] and never on the time of the batch containing t-1; any change of ts[t], ts[t+1], ... leaves them
      unchanged (TS_SHIFT=2 still reads ts[t] to see whether t shares a batch with t-1)."""
    import os
    mode = os.environ.get("TS_SHIFT", "0")
    out = []
    for s in df["timestamps"].astype(str):
        a = np.array([float(v) for v in s.split(",")])
        a = np.where(a >= 0, a / 1000.0, -1.0)
        if mode in ("2", "3"):
            b = np.full(len(a), -1.0); prev_run = -1.0
            for t in range(len(a)):
                if a[t] < 0:
                    continue
                if t > 0 and a[t - 1] >= 0 and a[t] != a[t - 1]:
                    prev_run = a[t - 1]
                b[t] = prev_run
            if mode == "3":          # position t: the value computed for t-1, so only ts[0..t-1] are ever read
                b = np.r_[-1.0, b[:-1]]
                b[a < 0] = -1.0
            a = b
        out.append(a)
    return out


def sim_from(path, nq):
    """Placeholder: kt12b_generic.py replaces this function with the KC-set similarity before the probe runs."""
    raise RuntimeError("run the probe through kt12b_generic.py, which supplies the similarity matrices")


def build3(rows, tss, tabs, ncon, nq, S, P, S2):
    X, y, ro, po = K7.build2(rows, tabs, ncon, nq, S, P)
    gq = (K7.GQ if K7.GQ is not None else np.arange(S.shape[0], dtype=np.int64))
    total = sum(len(r[4]) for r in rows)
    Z = np.full((total, len(EXTRA)), np.nan, np.float32)
    k = 0
    for (c, q, kc, nkc, r, sm, f), ts in zip(rows, tss):
        k = _extra_row(c, q, r, sm, ts, S, S2, Z, k, gq)
    assert k == len(X)
    return np.hstack([X, Z[:k]]), y, ro, po

