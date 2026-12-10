"""Feature module of the probe: question-relation features on top of kt1_gbdt's features.

For position t (history = positions < t of the same row): the largest similarity of a past question to q_t and the
result there, similarity-weighted accuracy (w = max(sim, 0)^4), similarity-weighted residual against training-fold
question difficulty, count / accuracy of past questions with sim >= 0.8, the same over the last 10 interactions, and 8
coordinates of a question representation. The similarity matrix S and the representation P are supplied by the caller;
in this repository kt12b_generic.py builds them from shared knowledge components (cosine of the KC-set indicator
vectors), so no question text is used.

Four features read the numeric order of question ids (near_n, near_acc, qid_gap, qid). With NO_IDORDER=1, which every
run in the paper uses, they are blanked, so the model sees question ids only as identities.
"""
import sys
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kt1_gbdt as K  # noqa: E402

SEM = ["sem_max", "sem_r_at_max", "sem_wacc", "sem_wres", "sem_n80", "sem_acc80", "near_n", "near_acc", "qid_gap", "qid",
       "sem_recent_max", "sem_recent_r"] + [f"pca{i}" for i in range(8)]


@nb.njit(cache=True)
def _sem_row(c, q, r, sm, S, q_te, P, out, k0, gq):
    L = c.shape[0]
    k = k0
    for t in range(L):
        if c[t] < 0:
            break
        if t >= 1 and sm[t] == 1 and r[t] >= 0:
            qt = q[t]
            x = out[k]
            best = -2.0; rbest = -1.0; ws = 0.0; wr = 0.0; wres = 0.0; n80 = 0.0; c80 = 0.0; nn = 0.0; nc = 0.0
            rb = -2.0; rr = -1.0
            for j in range(t):
                if r[j] < 0 or q[j] < 0:
                    continue
                s = S[gq[qt], gq[q[j]]]
                if s > best:
                    best = s; rbest = r[j]
                if t - j <= 10 and s > rb:
                    rb = s; rr = r[j]
                if s > 0:
                    w = s * s * s * s
                    ws += w; wr += w * r[j]; wres += w * (r[j] - q_te[q[j]])
                if s >= 0.8:
                    n80 += 1; c80 += r[j]
                d = q[j] - qt
                if d <= 10 and d >= -10 and d != 0:
                    nn += 1; nc += r[j]
            x[0] = best; x[1] = rbest
            x[2] = (wr + 0.7 * 0.5) / (ws + 0.5); x[3] = wres / (ws + 0.5)
            x[4] = n80; x[5] = (c80 + 0.7) / (n80 + 1); x[6] = nn; x[7] = (nc + 0.7) / (nn + 1)
            x[8] = qt - q[t - 1] if q[t - 1] >= 0 else np.nan
            x[9] = qt; x[10] = rb; x[11] = rr
            for i in range(8):
                x[12 + i] = P[gq[qt], i]
            k += 1
    return k


# question -> row of the similarity matrix; None = identity. Lets datasets with very many questions use a small
# matrix over KC sets (generic mode) without changing any value of the features.
GQ = None


def sem_build(rows, S, q_te, P):
    gq = GQ if GQ is not None else np.arange(S.shape[0], dtype=np.int64)
    total = sum(len(r[4]) for r in rows)
    Z = np.full((total, len(SEM)), np.nan, np.float32)
    k = 0
    for c, q, kc, nkc, r, sm, f in rows:
        k = _sem_row(c, q, r, sm, S, q_te, P, Z, k, gq)
    return Z[:k]


IDORDER = ["near_n", "near_acc", "qid_gap", "qid"]   # use the numeric order of question ids


def build2(rows, tabs, ncon, nq, S, P):
    X, y, ro, po = K.build(rows, tabs, ncon, nq)
    Z = sem_build(rows, S, tabs[1], P)
    assert len(Z) == len(X)
    import os
    if os.environ.get("NO_IDORDER") == "1":
        # pyKT numbers questions by first appearance over ALL learners (test learners included) and, on KDD Cup data,
        # adjacent ids are steps of one problem: features that read the numeric id order are blanked (constant, missing),
        # so the model sees ids only as identities, like the embedding-based baselines
        Z = Z.copy()
        Z[:, [SEM.index(n) for n in IDORDER]] = np.nan
    return np.hstack([X, Z]), y, ro, po

