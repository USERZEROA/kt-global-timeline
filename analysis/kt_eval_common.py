"""Weighted AUC used by the paired bootstrap in gt_analyze3.py and p1_rank_horizon.py."""
import numba as nb
import numpy as np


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
