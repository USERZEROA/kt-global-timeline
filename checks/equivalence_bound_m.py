"""Equivalence bound m of Addendum v2.2, section 7 (U6; coordinator decision 2026-12-12: pooled definition).

Source: pyKT (Liu et al., NeurIPS 2022 Datasets and Benchmarks; arXiv 2206.11460v5, 9 Jan 2023), Table 8, "The question
level AUC and accuracy scores of AS2009, AL2005, BD2006 and NIPS34", AUC means (the +/- parts are not used). DKT-F has no
AS2009 value ("-"). The DKT, SAKT and AKT values equal analysis/pykt_reference_auc.csv.
On each benchmark the models with a value are sorted by AUC; the differences between neighbours (in AUC points, x100) are
pooled over the four benchmarks; m is their median. Exact decimal arithmetic. Ties count as a zero difference.
python -I m_pykt.py
"""
from decimal import Decimal as D
from statistics import median

T8 = {  # model: (AS2009, AL2005, BD2006, NIPS34)
    "DKT": ("0.7541", "0.8149", "0.8015", "0.7689"),
    "DKT+": ("0.7547", "0.8156", "0.8020", "0.7696"),
    "DKT-F": (None, "0.8147", "0.7985", "0.7733"),
    "KQN": ("0.7477", "0.8027", "0.7936", "0.7684"),
    "DKVMN": ("0.7473", "0.8054", "0.7983", "0.7673"),
    "ATKT": ("0.7470", "0.7995", "0.7889", "0.7665"),
    "GKT": ("0.7424", "0.8110", "0.8046", "0.7689"),
    "SAKT": ("0.7246", "0.7880", "0.7740", "0.7517"),
    "SAINT": ("0.6958", "0.7775", "0.7781", "0.7873"),
    "AKT": ("0.7853", "0.8306", "0.8208", "0.8033"),
}
BENCH = ["ASSISTments 2009", "Algebra 2005", "Bridge to Algebra 2006", "NeurIPS 2020 tasks 3-4"]
pool, per = [], {}
for j, b in enumerate(BENCH):
    vals = sorted(((D(v[j]), m) for m, v in T8.items() if v[j] is not None), reverse=True)
    diffs = [((vals[i][0] - vals[i + 1][0]) * 100, f"{vals[i][1]}-{vals[i + 1][1]}") for i in range(len(vals) - 1)]
    per[b] = diffs
    pool += [d for d, _ in diffs]
    print(f"{b} ({len(vals)} models): " + ", ".join(f"{m} {v}" for v, m in vals))
    print("   adjacent differences (points): " + ", ".join(f"{lab} {d:.2f}" for d, lab in diffs))
    print(f"   median on this benchmark: {median(sorted(d for d, _ in diffs)):.3f}")
s = sorted(pool)
m = median(s)
print(f"\npooled differences: n = {len(s)}; sorted: " + ", ".join(f"{x:.2f}" for x in s))
print(f"m = median of the pooled differences = {m:.2f} AUC points ({m / 100:.4f} AUC); "
      f"positions {len(s) // 2} and {len(s) // 2 + 1} of {len(s)} (1-based): {s[len(s) // 2 - 1]:.2f}, {s[len(s) // 2]:.2f}")
print(f"for comparison only (not the registered definition): median of the four per-benchmark medians = "
      f"{median([median(sorted(d for d, _ in per[b])) for b in BENCH]):.3f} points")
print("sensitivity bound (Addendum v2.2, section 7): +/-1.00 point")
print(f"zero differences in the pool: {sum(1 for x in s if x == 0)}; m without them: {median([x for x in s if x != 0]):.3f}")
