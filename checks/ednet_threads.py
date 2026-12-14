"""BLAS thread settings of paired EdNet probe fits (Addendum v2.2, section 17 "EdNet probe threads"). Code of Addendum
v2.4b, item D13. Metadata only: contemporaneous configuration records bound to each fit; no prediction is read.

A fit's setting is known only from a configuration record bound to it that fixes the thread count: an environment
variable OMP_NUM_THREADS, OPENBLAS_NUM_THREADS or MKL_NUM_THREADS (the smallest one that is set governs, since numpy's
BLAS takes the most restrictive), or a wrapper that fixes it (column 'fixed_threads'). A record of allocated cores alone
gives 'unknown'. A pair is 'same' if both settings are known and equal, 'different' if both are known and differ, and
'unknown' otherwise. Pairs with a different or unknown setting are reported next to their registered values, which are
not changed. For H3, with N the registered evaluable denominator, k the cells with D > 0 among the cells that do not
involve the issue or whose settings are proven the same, and u the involved cells whose settings differ or are
unknown, the range k/N to (k + u)/N is reported next to the registered count.

python -I ednet_threads.py --fits fits.tsv --pairs pairs.tsv --out DIR
fits.tsv:  fit_id, allocated_cores, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, fixed_threads, record_sha256
pairs.tsv: pair_id, fit_a, fit_b
"""
import argparse
import csv
import sys
from pathlib import Path

ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def setting(fit):
    """thread count fixed by a bound configuration record, or None (unknown)"""
    if fit is None or not fit.get("record_sha256"):
        return None
    if fit.get("fixed_threads"):
        return int(fit["fixed_threads"])
    vals = [int(fit[k]) for k in ENV if fit.get(k)]
    return min(vals) if vals else None              # allocated cores alone: unknown


def classify(a, b):
    sa, sb = setting(a), setting(b)
    if sa is None or sb is None:
        return "unknown"
    return "same" if sa == sb else "different"


def h3_range(k, u, n):
    """(k/N, (k+u)/N) next to the registered H3 count"""
    return (k / n, (k + u) / n) if n else (None, None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", required=True); ap.add_argument("--pairs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fits = {r["fit_id"]: r for r in csv.DictReader(open(a.fits, encoding="utf-8"), delimiter="\t")}
    rows = []
    for p in csv.DictReader(open(a.pairs, encoding="utf-8"), delimiter="\t"):
        fa, fb = fits.get(p["fit_a"]), fits.get(p["fit_b"])
        rows.append({"pair_id": p["pair_id"], "fit_a": p["fit_a"], "fit_b": p["fit_b"],
                     "threads_a": setting(fa) if setting(fa) is not None else "unknown",
                     "threads_b": setting(fb) if setting(fb) is not None else "unknown", "class": classify(fa, fb)})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "ednet_threads.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["pair_id", "fit_a", "fit_b", "threads_a", "threads_b", "class"], delimiter="\t", lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    print({c: sum(r["class"] == c for r in rows) for c in ("same", "different", "unknown")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
