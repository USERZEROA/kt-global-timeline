"""Addendum v2.4, package C: S4 records (interface S4) from the JSON of the v2.4 H6 run (registration/v24_runs.tsv, V24_H6).

reg_h6 <kit> [suffix=_v24_h6] [registered_suffix=_v2_h6]
    For the two H6 pairs (Best-LR+ minus base qDKT and minus qdktb), one record per arm: stat_id v24.reg.h6, contrast
    "A-B@S" or "A-B@PG", version registered, the point and interval of `pair_ci` (which equal run D's, checked here byte for
    byte against the registered run's values when its file exists), the tail share of section 6.9 in the direction the rule
    of section 4.5 needs (S: draws >= 0; PG: draws <= 0), its SE and the flag. Written to
    ours_results/v24/records/reg_h6<suffix>.json.

manifest_sums <out txt> [<S8 manifest> ...]
    The freeze manifest (S8 JSON; default: the manifests named by V24_MANIFEST and, comma-separated, V24_SUPPLEMENT_MANIFESTS)
    written as sha256sum text, "<sha256>  <absolute path under V24_SNAPSHOT or the kit>", the manifest form that the
    stamped v2.3 tools p1x_shadow_kit.py (N9) and p1x_newexp.py (N10) read. Entries are copied, never re-hashed here; N9
    and N10 hash every file they link or read against these lines.

e18_exposure <table> <out json>
    Rule 17 (request A-R5): from registration/e18/e18_rule17_exposure.tsv (split metadata only), one record per benchmark,
    stat_id v24.e18:exposure, units fraction: the shares of the positions that S adds to G (fitting and validation
    partitions of the five folds) that lie before T, between T and the target, at the target's time and after it, averaged
    over the scored targets within each fold and partition and pooled with weights n_added; point = the share after the
    target. extra carries before, between, at, after and the per-partition, per-fold values. No bootstrap (B = 0).
"""
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v24_schema as S  # noqa: E402

GUARD = None                                   # V24_MANIFEST: the run JSONs are read through the manifest guard (S8)
if os.environ.get("V24_MANIFEST"):
    import manifest_guard  # noqa: E402
    GUARD = manifest_guard.from_env()


def g_json(path):
    return json.loads(GUARD.read_bytes(path, None)[1]) if GUARD is not None else json.load(open(path))

H6_PAIRS = (("bestlrplus", "qdkt"), ("bestlrplus", "qdktb"))


def reg_h6(kit, suffix="_v24_h6", reg_suffix="_v2_h6"):
    kit = Path(kit); P = kit / "ours_results" / "p1n"
    d = g_json(P / f"p1_rank_horizon_q70{suffix}.json")["nips_task34"]["pair_ci"]["pg"]
    ref_p = P / f"p1_rank_horizon_q70{reg_suffix}.json"
    ref = g_json(ref_p)["nips_task34"]["pair_ci"]["pg"] if ref_p.exists() else None
    B = int(d["B"]); recs = []
    for i, j in H6_PAIRS:
        e = d["pairs"].get(f"{i}|{j}")
        for tag, arm, need in (("d_std", "S", -1), ("d_X", "PG", +1)):
            if e is None:
                rec = _rec(i, j, arm, need, None, None, B, B, None, False, "missing_cell", [])
            else:
                if ref is not None:
                    r = ref["pairs"][f"{i}|{j}"]
                    if r[tag] != e[tag] or r[tag + "_ci"] != e[tag + "_ci"]:
                        S.stop("MIXRUN", f"{i}|{j} {tag}: the v2.4 H6 run differs from the registered run D")
                p_hat = e.get(tag + "_tail_ge0" if need < 0 else tag + "_tail_le0")
                ci = e[tag + "_ci"] if e[tag + "_ci"][0] is not None else None
                rec = _rec(i, j, arm, need, e[tag], ci, B, e[tag + "_boot_nan"], p_hat, ci is not None,
                           None if ci is not None else "undefined_point", e["folds"])
            recs.append(rec)
    if GUARD is not None:
        GUARD.finish()
    out = kit / "ours_results" / "v24" / "records" / f"reg_h6{suffix}.json"
    S.dump_json(S.records_file(f"reg_h6{suffix}", recs, {"script": "secondary_v24.py reg_h6", "suffix": suffix}), out)
    print(f"REG_H6_DONE ({len(recs)} records)")


def _rec(i, j, arm, need, point, ci, B, n_nan, p_hat, ev, reason, folds):
    n_valid = B - n_nan
    se = math.sqrt(p_hat * (1 - p_hat) / n_valid) if (p_hat is not None and n_valid > 0) else None
    r = {"schema": "S4/1", "stat_id": "v24.reg.h6", "section": "4.5", "run_id": "V24_H6", "benchmark": "nips_task34", "q": "70",
         "models": [i, j], "arms": [arm], "contrast": f"A-B@{arm}", "mask": "post", "version": "registered", "seed_set": "s0",
         "point": point if ev else None, "ci": ci if ev else None, "ci_level": 0.95, "B": B, "n_valid": n_valid, "n_nan": n_nan,
         "nan_flag": bool(n_nan / B > 0.01), "tail_share": p_hat if ev else None, "tail_direction": need,
         "mc_se": se if ev else None, "mc_flag": (abs(p_hat - 0.025) < 2.0 * se) if (ev and se is not None) else None,
         "evaluable": bool(ev), "reason": reason, "folds": list(folds), "counts": {}, "passes_rule": None, "inputs": [],
         "rng": {"learner_family": "v22"}, "units": "points", "extra": {"mirror_of": "run D pair_ci pg"}}
    r["record_key"] = S.record_key(r)
    return r


def e18_exposure(table, out):
    import csv
    by = {}
    with open(table, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            by.setdefault(r["benchmark"], []).append(r)
    recs = []
    for ds, rows in sorted(by.items()):
        ok = [r for r in rows if r["share_after_target"] != "" and int(r["n_added"]) > 0]
        w = sum(int(r["n_added"]) for r in ok)
        sh = {k: (sum(float(r["share_" + k]) * int(r["n_added"]) for r in ok) / w if w else None)
              for k in ("before_T", "T_to_target", "at_target", "after_target")}
        rec = {"schema": "S4/1", "stat_id": "v24.e18:exposure", "section": "rule 17", "run_id": "E18", "benchmark": ds, "q": "70",
               "models": [], "arms": ["S", "G"], "contrast": "S-G", "mask": "post", "version": "registered", "seed_set": "s0",
               "point": sh["after_target"], "ci": None, "ci_level": 0.95, "B": 0, "n_valid": 0, "n_nan": 0, "nan_flag": False,
               "tail_share": None, "mc_se": None, "mc_flag": None, "evaluable": bool(w), "reason": None if w else "not_applicable",
               "folds": sorted({int(r["fold"]) for r in ok}), "counts": {"n_events": int(max((int(r["n_targets"]) for r in rows), default=0))},
               "passes_rule": None, "inputs": [], "rng": {}, "units": "fraction",
               "extra": {"before": sh["before_T"], "between": sh["T_to_target"], "at": sh["at_target"], "after": sh["after_target"],
                         "n_added": w, "by_partition_fold": [{k: r[k] for k in r} for r in rows],
                         "source": "registration/e18/e18_rule17_exposure.tsv"}}
        if not w:
            rec["point"] = None
        rec["record_key"] = S.record_key(rec); recs.append(rec)
    S.dump_json(S.records_file("E18", recs, {"script": "secondary_v24.py e18_exposure", "table": str(table)}), out)
    print(f"E18_EXPOSURE_DONE ({len(recs)} records)")


def manifest_sums(out, *manifests):
    ms = list(manifests) or [m for m in [os.environ.get("V24_MANIFEST", "")] + os.environ.get("V24_SUPPLEMENT_MANIFESTS", "").split(",") if m]
    if not ms:
        raise SystemExit("V24-STOP BINDING: no manifest given")
    root = Path(os.environ.get("V24_SNAPSHOT") or Path(out).resolve().parents[2])
    lines, seen = [], {}
    for m in ms:
        for e in json.loads(Path(m).read_text(encoding="utf-8"))["entries"]:
            p_ = (root / e["path"]).absolute().as_posix()
            if seen.get(p_, e["sha256"]) != e["sha256"]:
                raise SystemExit(f"V24-STOP HASH: {e['path']} listed twice with different SHA-256")
            if p_ not in seen:
                seen[p_] = e["sha256"]; lines.append(f"{e['sha256']}  {p_}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"MANIFEST_SUMS_DONE ({len(lines)} entries from {len(ms)} manifest(s))")


if __name__ == "__main__":
    if sys.argv[1] == "manifest_sums":
        manifest_sums(*sys.argv[2:])
    elif sys.argv[1] == "reg_h6":
        reg_h6(*sys.argv[2:])
    elif sys.argv[1] == "e18_exposure":
        e18_exposure(*sys.argv[2:])
    else:
        raise SystemExit(f"unknown mode {sys.argv[1]}")
