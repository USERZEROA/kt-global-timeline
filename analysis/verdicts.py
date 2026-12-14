"""Verdicts of H1-H6, missing cells, unread subsets, evidence labels, the verified version, Monte Carlo flags, the
title and the sentences that the rules of section 7 select (Addendum v2.2, sections 1.5, 1.7, 4.3-4.6, 6.8-6.10, 7,
8.6, 9.5, 12, 16; work items A02-A04 and A09; interface S5 of analysis/v24_interfaces.md). Owner: package A.

Inputs (full-precision JSON and TSV only; no prediction file is read). The command line takes a JSON configuration
that names every input file; each file read is hashed into meta.inputs:
  run_a       {"s0": [gt_paired3_q70_v2_s0_<ds>.json, ...], "all": [...]}     run A (H1-H3, H4 version of Addendum v2)
  run_e       {"s0": h5_pooled_v2_h5_s0.json, "all": h5_pooled_v2_h5_all.json}  run E (H5)
  run_d       p1_rank_horizon_q70_v2_h6.json; run_d_all: ..._v2_h6_all.json      run D (H6)
  records     [S4 records files]           v2.4 statistics (H4 fold-paired, headline S-G/S-PG, lead rule, ...); required,
              non-empty; a record_key may occur once; the headers of the V24_H5 files carry the checks of decision C-1
  lead_rule   lead_rule_v24.json of h5_pool.py --lead (the registered rule 1 votes; cross-checked with the records)
  manifest    S8 manifest (cell completeness at V2_FREEZE); failed_entries: [entry IDs that failed a check]
Required (N3, decision log D-52; coordinator decision A-43): run_a s0 and all covering the ten benchmarks once each,
run_e s0 and all, run_d, run_d_all, lead_rule (with the four suffixes), fidelity (run F), manifest, and records files
with the run IDs
REQUIRED_RECORD_RUNS (V24_PAIRED, the four V24_H5 runs, V24_LEAD, E18), each once; otherwise the run stops before reading.
Every run output in the configuration (run A, run E, run D, lead_rule, the records files of launcher runs) must have the
launcher's <output>.header.json next to it, naming the run its role requires, on the manifest read here (R3-1, D-61).
A cell may be missing only if the manifest has it incomplete at V2_FREEZE (l.152): a run output that lacks a cell
the manifest has complete stops the run.
  h3_register, table_6_3, read_before (registration/*.tsv), audit_hits (S12), c12 (S11, merged)
  timeline    optional overrides of TIMELINE below (ISO times, UTC)
Output: verdicts.json (S5), written with v24_schema.dump_json (sorted keys, no NaN, floats unrounded).

python -I analysis/verdicts.py <config.json> <out verdicts.json>

Every comparison with zero uses the stored full-precision value; an end exactly at zero does not pass (l.163).
Implementation choices that the text leaves open are recorded in the decision log (summarised in section 5 of Addendum v2.4, package A
section) and cited here as "choice A-n".
"""
import csv
import fnmatch
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import params as P            # noqa: E402
import title_rule              # noqa: E402
import v24_schema as SC        # noqa: E402

FOLDS = (0, 1, 2, 3, 4)
ORIGINAL = ("ours", "akt", "simplekt", "sparsekt", "qdkt")       # section 10.3: every seed ("all" runs)
NEW = ("dkt", "sakt", "dtransformer", "qdktb", "cokt")           # section 10.3: seed 0
RULE_LINES = {"H1": "ADDENDUM_v2_2.md l.156", "H2": "ADDENDUM_v2_2.md l.157", "H3": "ADDENDUM_v2_2.md l.158, l.189",
              "H4": "ADDENDUM_v2_2.md l.159, l.242", "H5": "ADDENDUM_v2_2.md l.160, l.173", "H6": "ADDENDUM_v2_2.md l.161, l.183"}

# Section 1.7 timeline (l.96) and pushes. Times in UTC. "fixed": time at which the roster, seeds, statistic and
# criterion of the registered version were first uniquely fixed (choice A-5); "public": first recorded public access.
TIMELINE = {
    "arxiv_v1": {"submitted": "2026-12-10T18:53:47Z", "first_visible": "2026-12-11T04:14:00Z"},
    # push times (decision log D-67): the local record of the remote branch (git reflog refs/remotes/origin/main, written
    # when a push completes), as NOTES_2026-12-13 section 1 states; never commit times. Addendum v2: 1619e7e pushed
    # 14:41:07 US Eastern; v2.1: 5510ec9 pushed 15:52:24; v2.2: 29a4b1d (text) pushed 07:56:57 and 9de01ea (the
    # registration tables with the bytes whose SHA-256 section 8.4 gives) pushed 07:57:58 on 2026-12-13. The push of
    # Addendum v2.2 is the later one, when the registration was complete as hashed (NOTES section 1 and condition (b)).
    "addendum_v2": {"committed": "2026-12-10T19:41:05Z", "pushed": "2026-12-10T19:41:07Z"},
    "addendum_v21": {"committed": "2026-12-10T20:52:22Z", "pushed": "2026-12-10T20:52:24Z"},
    "addendum_v22": {"committed": "2026-12-13T12:56:55Z", "pushed": "2026-12-13T12:57:58Z"},
    "fixed": {"H1": "2026-12-10T20:52:24Z",    # lists of Addendum v2 (l.132) and the seed-0 rule of v2.1 (l.722): v2.1 push
              "H2": "2026-12-10T20:52:24Z",
              "H3": "2026-12-13T12:57:58Z",    # roster of 106 pairs with Best-LR+ (sections 4.1, 4.6 of v2.2): v2.2 push
              "H4": "2026-12-13T12:57:58Z", "H5": "2026-12-13T12:57:58Z", "H6": "2026-12-13T12:57:58Z"},
    "public": {"H1": "2026-12-11T04:14:00Z", "H2": "2026-12-11T04:14:00Z", "H3": "2026-12-11T04:14:00Z",
               "H4": None, "H5": None, "H6": None},    # H4-H6: push of Addendum v2, from the push record
}
# Base labels of section 1.7 and section 16 before audit hits are applied (choice A-4 for H4).
BASE_LABEL = {"H1": "prospective", "H2": "prospective", "H3": "mixed", "H4": "mixed", "H5": "mixed", "H6": "mixed"}
READ_DISCLOSURES = ("disclosed", "undetermined")    # choice A-6: undetermined counts as read; "disclosed" only = sensitivity


# ----------------------------------------------------------------------------------------------- small helpers
def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def clean(x):
    """NaN/inf -> None, recursively (json.load of the v2.1 outputs can return NaN)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def ci_ok(ci):
    return isinstance(ci, (list, tuple)) and len(ci) == 2 and finite(ci[0]) and finite(ci[1])


def above(ci):
    """lower end strictly above zero (l.163)"""
    return ci_ok(ci) and ci[0] > 0


def below(ci):
    """upper end strictly below zero (l.163)"""
    return ci_ok(ci) and ci[1] < 0


def inside(ci, m):
    """whole interval inside the open band (-m, +m) (l.429)"""
    return ci_ok(ci) and ci[0] > -m and ci[1] < m


def alias(m):
    return SC.MODEL_ALIASES.get(m, m)


def q2(q):
    """'0.7' / 0.7 / '70' -> '70'"""
    s = str(q).strip()
    return s if s.isdigit() else f"{int(round(float(s) * 100)):d}"


def ts(s):
    return None if not s else datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)


def seed_set(model):
    """section 9.5 / 10.3: s0 for the new models and Best-LR+, all for the probe and the original four"""
    return "all" if model in ORIGINAL else "s0"


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_tsv(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


# ----------------------------------------------------------------------------------------------- adapters (v2.2 JSON)
def read_v22_run_a(objs):
    """Run A JSON objects (one per benchmark, or merged) -> {ds: {model: {"contrasts": {name: {"value", "ci",
    "folds"}}, "h4_seen": {...} | None, "decomposition": {...}}}}, values untouched apart from NaN -> None.
    A benchmark that occurs in two objects stops the run (N4, decision log D-54): which output decides must never depend
    on the order of the configuration."""
    out = {}
    for obj in objs if isinstance(objs, list) else [objs]:
        for ds, res in clean(obj).items():
            if not isinstance(res, dict) or "models" not in res:
                continue
            if ds in out:
                SC.stop("SCHEMA", f"run A: benchmark {ds} in two output objects of the same seed set")
            out[ds] = dict(res["models"])
    return out


def read_v22_h5_pooled(obj):
    """h5_pooled_v2_h5_<s0|all>.json -> {ds: {model: entry}}; entry has gap, gap_ci, gap_boot_nan, cut_offs_used, ..."""
    return {ds: v for ds, v in clean(obj).get("benchmarks", {}).items()}


def read_v22_run_d(obj):
    """p1_rank_horizon_q70_v2_h6*.json -> {"pair_ci": pairs under pg, "pair_ci_foldboot": ...} for nips_task34."""
    d = clean(obj).get("nips_task34", {})
    return {k: (d.get(k) or {}).get("pg", {}).get("pairs", {}) for k in ("pair_ci", "pair_ci_foldboot", "pair_ci_seen10")}


def pair_entry(pairs, a, b):
    """Best-LR+ (a) minus comparison model (b). The script keys a pair 'i|j' with d = i - j; a reversed key is
    negated with its interval mirrored (choice A-9)."""
    if f"{a}|{b}" in pairs:
        return dict(pairs[f"{a}|{b}"])
    if f"{b}|{a}" in pairs:
        e = pairs[f"{b}|{a}"]
        neg = lambda c: [-c[1], -c[0]] if ci_ok(c) else c          # noqa: E731
        return {"folds": e.get("folds"), "d_std": -e["d_std"] if finite(e.get("d_std")) else None,
                "d_std_ci": neg(e.get("d_std_ci")), "d_X": -e["d_X"] if finite(e.get("d_X")) else None,
                "d_X_ci": neg(e.get("d_X_ci")), "d_std_boot_nan": e.get("d_std_boot_nan"),
                "d_X_boot_nan": e.get("d_X_boot_nan"), "key_reversed": True}
    return None


# ----------------------------------------------------------------------------------------------- cell completeness
class Completeness:
    """Cell completeness at V2_FREEZE from the S8 manifest (sections 4.2(c), 4.3, 5.3): a cell (model, benchmark,
    canonical arm, q, seed 0, R draw) is complete when prediction entries exist for its five folds and none of them is
    in `failed` (blind key check, finiteness check, failed attestation). Without a manifest every cell counts as
    present and only the statistic's own folds decide (fixtures only; the command line requires a manifest)."""

    def __init__(self, manifest=None, failed=()):
        self.have = None
        self.failed = set(failed or ())
        if manifest is not None:
            self.have = {}
            for e in manifest.get("entries", []):
                r = e.get("role")
                if e.get("kind") != "prediction" or not r or e.get("submanifest") == "post_freeze":
                    continue
                if e["entry_id"] in self.failed:
                    continue
                k = (alias(r["model_variant"]), r["benchmark"], r["canonical_arm"],
                     q2(r["q"]) if r.get("q") not in (None, "") else None, int(r.get("seed") or 0), r.get("R_draw") or None)
                self.have.setdefault(k, set()).add(int(r["fold"]))

    def cell(self, model, ds, arm, q="70", seed=0, rdraw=None):
        if self.have is None:
            return True, None
        for qq in ((q2(q), None) if arm == "S" else (q2(q),)):
            f = self.have.get((model, ds, arm, qq, seed, rdraw), set())
            if set(FOLDS) <= f:
                return True, None
        return False, "missing_fold"


# ----------------------------------------------------------------------------------------------- cell evaluation
def contrast_cell(run_a, ds, model, name, comp=None, arms=(), q="70", rdraws=None):
    """One registered contrast of run A as a cell: status ok / missing / not_evaluable, point, ci, reason.
    Missing: incomplete at V2_FREEZE (section 4.3, l.152: the manifest, after the entries that failed a check); not
    evaluable: undefined value. A cell that the manifest has complete (or every cell, without a manifest) but that the run
    A output lacks, or has with fewer than five folds, is a fault of the run, not a missing cell: the run stops (N3,
    decision log D-52; coordinator decision A-43)."""
    cell = {"model": model, "benchmark": ds, "contrast": name, "q": q, "status": "ok", "point": None, "ci": None,
            "reason": None}
    if comp is not None:
        for arm in arms:
            for rd in (rdraws if arm == "R" and rdraws else [None]):
                ok, why = comp.cell(model, ds, arm, q, 0, rd)
                if not ok:
                    cell.update(status="missing", reason=why if rd is None else "missing_rdraw",
                                reason_detail=f"{arm}{'/' + rd if rd else ''} incomplete at V2_FREEZE")
                    return cell
    e = (((run_a or {}).get(ds) or {}).get(model) or {}).get("contrasts", {}).get(name)
    if not e or sorted(e.get("folds") or []) != list(FOLDS):
        SC.stop("MISSING_REQUIRED", f"run A has no five-fold {name} contrast for {model}|{ds} (got "
                                    f"{'no entry' if not e else 'folds ' + str(e.get('folds'))}), but its cells "
                                    f"{'+'.join(arms) or '(checked by the caller)'} are complete at V2_FREEZE")
    cell.update(point=e.get("value"), ci=e.get("ci"))
    if not finite(e.get("value")) or not ci_ok(e.get("ci")):
        cell.update(status="not_evaluable", reason="undefined_point")
    return cell


def record_index(records):
    """(stat_id, benchmark, models as a sorted tuple, version) -> [records]. The model list is matched as a set, so a
    writer that lists the six headline models in another order is still found (reviewer probe P4)."""
    idx = {}
    for r in records or []:
        idx.setdefault((r["stat_id"], r["benchmark"], tuple(sorted(r["models"])), r["version"]), []).append(r)
    return idx


def find_record(idx, stat_id, ds, models, version, seed_set=None, q="70", where=None):
    """The one S4 record of a statistic, or None (fix F1, decision log A-43).
    q: the cut-off of the record, matched exactly ("70" for the q = 0.7 statistics, None for statistics over first-week
    windows, whose record carries `windows`); there is never a fallback to another cut-off. seed_set: the seed set,
    matched exactly; None accepts any seed set. where: an optional further filter (e.g. the NeurIPS 2020 voting record of
    rule 1). More than one matching record is ambiguous and stops the run (V24-STOP SCHEMA): which record decides must
    never depend on the order in which records were read."""
    c = [r for r in idx.get((stat_id, ds, tuple(sorted(models)), version), [])
         if (seed_set is None or r["seed_set"] == seed_set) and r.get("q") == q and (where is None or where(r))]
    if len(c) > 1:
        SC.stop("SCHEMA", f"{len(c)} S4 records for {stat_id}|{ds}|q={q}|{','.join(models)}|{version}|"
                          f"{seed_set or 'any seed set'}: {sorted(r['record_key'] + ' (' + r['run_id'] + ')' for r in c)}")
    return c[0] if c else None


def record_cell(rec, model, ds, label):
    if rec is None:
        return {"model": model, "benchmark": ds, "contrast": label, "status": "missing", "point": None, "ci": None,
                "reason": "missing_cell", "reason_detail": "no S4 record"}
    st = "ok" if rec["evaluable"] and finite(rec["point"]) and ci_ok(rec["ci"]) else (
        "missing" if rec["reason"] in ("missing_fold", "missing_cell", "missing_rdraw", "missing_window") else "not_evaluable")
    return {"model": model, "benchmark": ds, "contrast": label, "status": st, "point": rec["point"], "ci": rec["ci"],
            "reason": None if st == "ok" else (rec["reason"] or "undefined_point"), "record_key": rec["record_key"],
            "nan_flag": rec["nan_flag"], "nan_bound_ci": rec.get("nan_bound_ci"), "B": rec["B"], "n_valid": rec["n_valid"],
            "tail_share": rec["tail_share"], "mc_se": rec["mc_se"]}


def nan_uncertain(cell, test):
    """section 6.8: a flagged cell whose verdict changes between the lowest and highest fill is uncertain"""
    nb = cell.get("nan_bound_ci")
    if not cell.get("nan_flag") or not nb:
        return False
    return test(nb.get("low")) != test(nb.get("high"))


def missing_list(cells):
    return [{"model": c["model"], "benchmark": c["benchmark"], "arm": c.get("contrast"), "q": c.get("q", "70"),
             "reason": c["reason"], "status": c["status"]} for c in cells if c["status"] != "ok"]


# ----------------------------------------------------------------------------------------------- H1-H6
def decide_h1(inp, cells_override=None):
    p = inp["params"]["lists"]
    run_a = (inp.get("run_a") or {}).get("s0")
    cells = cells_override or [contrast_cell(run_a, ds, m, "std-pgu", inp.get("comp"), ("S", "PG"))
                               for m in p["h1_models"] for ds in p["main_benchmarks"]]
    per = {}
    for m in p["h1_models"]:
        mc = [c for c in cells if c["model"] == m]
        npass = sum(1 for c in mc if c["status"] == "ok" and above(c["ci"]))
        per[m] = {"passes": npass, "of": len(p["main_benchmarks"]), "model_passes": npass >= 4,
                  "missing": sum(1 for c in mc if c["status"] != "ok")}
    verdict = "holds" if all(v["model_passes"] for v in per.values()) else "does_not_hold"
    return {"verdict": verdict, "counts": {"per_model": per, "models_passing": sum(v["model_passes"] for v in per.values())},
            "cells": cells, "missing_cells": missing_list(cells)}


def decide_h2(inp, cells_override=None):
    p = inp["params"]["lists"]
    ra = inp.get("run_a") or {}
    cells = cells_override or [contrast_cell(ra.get(seed_set(m)), ds, m, "std-gt", inp.get("comp"), ("S", "G"))
                               for ds in p["h2_benchmarks"] for m in p["h2_models"]]
    npass = sum(1 for c in cells if c["status"] == "ok" and above(c["ci"]))
    verdict = "holds" if npass == len(cells) and cells else "does_not_hold"
    return {"verdict": verdict, "counts": {"pass": npass, "cells": len(cells)}, "cells": cells,
            "missing_cells": missing_list(cells)}


def h3_roster(inp):
    """registration/h3_register.tsv -> [(model, benchmark, [R draws])]; 106 pairs (section 4.6)"""
    return [(alias(r["model"]), r["benchmark"], [x for x in r["specified_R_draws"].split(",") if x])
            for r in inp["h3_register"]]


def h3_counts(k, n, u):
    """section 4.6: k/n, bounds [k/(n+u), (k+u)/(n+u)], strict majority of the roster only if k/(n+u) > 1/2"""
    out = {"k": k, "n": n, "u": u, "share": (k / n) if n else None,
           "bounds": [k / (n + u), (k + u) / (n + u)] if n + u else None,
           "roster_majority": None if n + u == 0 else ("yes" if k / (n + u) > 0.5 else
                                                     ("no" if (k + u) / (n + u) <= 0.5 else "undetermined"))}
    out["verdict"] = "not_evaluable" if n == 0 else ("holds" if k / n > 0.5 else "does_not_hold")
    return out


def decide_h3(inp, pairs_override=None):
    ra = inp.get("run_a") or {}
    cells = []
    for m, ds, rd in pairs_override or h3_roster(inp):
        src = ra.get(seed_set(m))
        a = contrast_cell(src, ds, m, "std-r", inp.get("comp"), ("S", "G", "R"), rdraws=rd)
        b = contrast_cell(src, ds, m, "r-gt", None) if a["status"] == "ok" else a
        c = {"model": m, "benchmark": ds, "contrast": "D=(R-G)-(S-R)", "q": "70", "rdraws": rd, "status": "ok",
             "point": None, "ci": None, "reason": None}
        if a["status"] != "ok" or b["status"] != "ok":
            bad = a if a["status"] != "ok" else b
            c.update(status=bad["status"], reason=bad["reason"])
        else:
            c["S-R"], c["R-G"] = a["point"], b["point"]
            c["point"] = b["point"] - a["point"]
            dec = ((((src or {}).get(ds) or {}).get(m) or {}).get("decomposition") or {}).get("r") or {}
            c["ci"] = dec.get("D_ci") if ci_ok(dec.get("D_ci")) else None
            if finite(dec.get("D")) and abs(dec["D"] - c["point"]) > 1e-6:
                c["flag"] = f"decomposition D {dec['D']!r} differs from (r-gt)-(std-r) {c['point']!r}"
        cells.append(c)
    k = sum(1 for c in cells if c["status"] == "ok" and c["point"] > 0)
    n = sum(1 for c in cells if c["status"] == "ok")
    res = h3_counts(k, n, len(cells) - n)
    return {"verdict": res.pop("verdict"), "counts": res, "cells": cells, "missing_cells": missing_list(cells)}


REGISTERED_H4 = ("fold_paired", "mixed")       # choice A-26: S4 v24.h4, fold-paired interval, seed set mixed (item 8)


def decide_h4(inp, cells_override=None, version="fold_paired", seed_set_="mixed"):
    """H4 on the 22 cells (11 models x 2 benchmarks). In the registered version (fold_paired, mixed) every cell must have
    an S4 record: a record that is absent is a fault of the code that writes the statistic, not a missing cell of
    section 4.3, so the run stops (MISSING_REQUIRED; section 9.1 step 4, l.642; fix B2, decision log A-43). A record
    that says the cell is missing (missing_fold, ...) or not evaluable (single-class fold, l.165) keeps its place."""
    p = inp["params"]["lists"]
    idx = inp["rec_idx"]
    cells = cells_override or []
    if not cells:
        absent = []
        for ds in p["h4_benchmarks"]:
            for m in p["h3_h4_h5_models"]:
                r = find_record(idx, "v24.h4", ds, [m], version, seed_set_)
                if r is None and (version, seed_set_) == REGISTERED_H4:
                    absent.append(f"{m}|{ds}")
                c = record_cell(r, m, ds, "S-G@h4_10")
                if inp.get("comp") is not None and c["status"] == "ok":
                    for arm in ("S", "G"):
                        ok, why = inp["comp"].cell(m, ds, arm)
                        if not ok:
                            c.update(status="missing", reason=why)
                cells.append(c)
        if absent:
            SC.stop("MISSING_REQUIRED", f"no S4 record v24.h4 ({version}, {seed_set_}) for {len(absent)} of the 22 H4 "
                                        f"cells: {absent}")
    npass = sum(1 for c in cells if c["status"] == "ok" and above(c["ci"]))
    unc = [c for c in cells if c["status"] == "ok" and nan_uncertain(c, above)]
    verdict = "holds" if cells and npass == len(cells) else "does_not_hold"
    out = {"verdict": verdict, "counts": {"pass": npass, "cells": len(cells), "nan_uncertain": len(unc)}, "cells": cells,
           "missing_cells": missing_list(cells)}
    # choice A-3: a cell that is not evaluable makes H4 "cannot hold" -> does_not_hold; the hypothesis-level label
    # "not_evaluable" when only such cells block it is kept as a reported alternative
    if verdict == "does_not_hold" and all(c["status"] == "not_evaluable" for c in cells
                                          if not (c["status"] == "ok" and above(c["ci"]))):
        out["alt_not_evaluable"] = True
    return out


def h4_v2_version(inp):
    """section 6.2 (l.244) / 9.5: run A h4_seen, the interval of Addendum v2, reported next to the registered one. The
    same cell rules as decide_h4 (fix F6): a cell is missing if run A has no h4_seen with five folds or if S or G is
    incomplete at V2_FREEZE; it is not evaluable unless both the point and the interval are finite. Per-cell point and
    interval are returned so that both readings can be reported when they disagree (fix F4)."""
    p = inp["params"]["lists"]
    ra = inp.get("run_a") or {}
    comp = inp.get("comp")
    cells = []
    for ds in p["h4_benchmarks"]:
        for m in p["h3_h4_h5_models"]:
            h = (((ra.get(seed_set(m)) or {}).get(ds) or {}).get(m) or {}).get("h4_seen")
            c = {"model": m, "benchmark": ds, "status": "ok", "point": None, "ci": None, "reason": None}
            if comp is not None:
                for arm in ("S", "G"):
                    ok, why = comp.cell(m, ds, arm)
                    if not ok and c["status"] == "ok":
                        c.update(status="missing", reason=why)
            if c["status"] == "ok":
                if not h or sorted(h.get("folds") or []) != list(FOLDS):
                    # N3 (D-52): S and G complete at V2_FREEZE, so run A must have the five-fold h4_seen of l.244
                    SC.stop("MISSING_REQUIRED", f"run A has no five-fold h4_seen for {m}|{ds} although S and G are "
                                                f"complete at V2_FREEZE (got {'no entry' if not h else h.get('folds')})")
                c.update(point=h.get("value"), ci=h.get("ci"))
                if not (finite(h.get("value")) and ci_ok(h.get("ci"))):
                    c.update(status="not_evaluable", reason="undefined_point")
            cells.append(c)
    npass = sum(1 for c in cells if c["status"] == "ok" and above(c["ci"]))
    return {"verdict": "holds" if cells and npass == len(cells) else "does_not_hold", "pass": npass, "cells": len(cells),
            "per_cell": cells}


def h5_eligible(inp, ds="assist2017"):
    return sorted(q2(r["q"]) for r in inp["table_6_3"] if r["benchmark"] == ds and r["eligible"] == "yes")


H5_CHECK_KEYS = ("table63_assertion", "run_e_identity")


def h5_preconditions(inp):
    """Coordinator decision C-1 (2026-12-13): before H5 is read, every records file that carries v24.h5 statistics
    (the V24_H5 runs of h5_pool.py) must record in its header that (1) its windows were asserted equal to Table 6.3,
    with the SHA-256 of the same Table 6.3 that verdicts.py reads, and (2) its per-cut-off inputs were checked byte for
    byte against those of run E (H5_REF_SUFFIX). At least one such file must exist. Otherwise the run stops.
    Header format (interface request A-R9 to package C):
      "table63_assertion": {"status": "pass", "table63_sha256": <hex>}
      "run_e_identity":    {"status": "pass", "ref_suffix": <run E suffix>, "files": [...]}"""
    files = [f for f in inp.get("records_files") or [] if any(s.startswith("v24.h5") for s in f["stat_ids"])]
    if not files:
        SC.stop("MISSING_REQUIRED", "no records file of a V24_H5 run: the Table 6.3 assertion and the byte check "
                                    "against run E are required before H5 is read (decision C-1)")
    t63 = inp.get("table_6_3_sha256")
    for f in files:
        h = f.get("header") or {}
        for k in H5_CHECK_KEYS:
            if (h.get(k) or {}).get("status") != "pass":
                SC.stop("MISSING_REQUIRED", f"{f['path']}: header has no passing {k} (decision C-1); got {h.get(k)!r}")
        if t63 is not None and h["table63_assertion"].get("table63_sha256") != t63:
            SC.stop("TABLE63", f"{f['path']}: Table 6.3 asserted by the H5 run ({h['table63_assertion'].get('table63_sha256')})"
                               f" is not the Table 6.3 read here ({t63})")
    return [f["path"] for f in files]


def decide_h5(inp, entries_override=None):
    """section 4.4: every roster model's pooled first-week S-G above zero on ASSISTments 2017, with every eligible
    cut-off complete (S and G, five folds); a missing roster model or eligible cut-off makes H5 fail; an undefined
    pooled value makes it unable to hold."""
    p = inp["params"]["lists"]
    ds = p["h5_benchmark"]
    if not entries_override:
        h5_preconditions(inp)
    elig = h5_eligible(inp, ds)
    re_ = inp.get("run_e") or {}
    Bh5 = inp["params"]["B"]["h5_lead_h6"]
    cells = []
    for m in p["h3_h4_h5_models"]:
        e = (entries_override or {}).get(m) if entries_override else ((re_.get(seed_set(m)) or {}).get(ds) or {}).get(m)
        c = {"model": m, "benchmark": ds, "contrast": "pooled first-week S-G", "q": "+".join(elig), "status": "ok",
             "point": None, "ci": None, "reason": None}
        if inp.get("comp") is not None and not entries_override:
            for q in elig:
                for arm in ("S", "G"):
                    ok, why = inp["comp"].cell(m, ds, arm, q)
                    if not ok:
                        c.update(status="missing", reason="missing_window", reason_detail=f"{arm} q={q} incomplete")
        if c["status"] == "ok":
            if not e:
                if not entries_override:
                    # N3 (D-52): every eligible window of the model is complete at V2_FREEZE, so run E must have it
                    SC.stop("MISSING_REQUIRED", f"H5 {m}: no run E entry although its eligible windows {elig} are "
                                                f"complete at V2_FREEZE")
                c.update(status="missing", reason="missing_cell")          # a sensitivity version without this model
            else:
                used = sorted(q2(q) for q in e.get("cut_offs_used") or [])
                if [q for q in used if q not in elig]:
                    SC.stop("TABLE63", f"H5 {m}: cut-offs used {used} differ from Table 6.3 ({elig})")
                if used != elig and not entries_override:
                    SC.stop("MISSING_REQUIRED", f"H5 {m}: run E used {used}, Table 6.3 has eligible {elig}, and the "
                                                f"windows are complete at V2_FREEZE (N3, D-52)")
                if used != elig:
                    c.update(status="missing", reason="missing_window", reason_detail=f"used {used}, eligible {elig}")
                elif not finite(e.get("gap")) or not ci_ok(e.get("gap_ci")):
                    c.update(status="not_evaluable", reason="undefined_point")
                else:
                    nn = int(e.get("gap_boot_nan") or 0)
                    c.update(point=e["gap"], ci=e["gap_ci"], n_nan=nn, B=Bh5, nan_flag=nn / Bh5 > inp["params"]["nan"]["flag_share"])
                    if entries_override:
                        # a version's own extreme fills (section 6.3), carried in its record (D-51)
                        nb = e.get("nan_bound_ci") or {}
                        if c["nan_flag"] and ci_ok(nb.get("low")) and ci_ok(nb.get("high")):
                            c["nan_bound_ci"] = {"low": nb["low"], "high": nb["high"]}
                    else:
                        rec_lo = find_record(inp["rec_idx"], "v24.h5", ds, [m], "extreme_low", seed_set(m), q=None)
                        rec_hi = find_record(inp["rec_idx"], "v24.h5", ds, [m], "extreme_high", seed_set(m), q=None)
                        if c["nan_flag"] and rec_lo and rec_hi:
                            c["nan_bound_ci"] = {"low": rec_lo["ci"], "high": rec_hi["ci"]}
        cells.append(c)
    if not elig:
        verdict = "does_not_hold"                        # a roster model with no eligible window makes H5 fail
    else:
        verdict = "holds" if all(c["status"] == "ok" and above(c["ci"]) for c in cells) else "does_not_hold"
    unc = [c["model"] for c in cells if c["status"] == "ok" and nan_uncertain(c, above)]
    return {"verdict": verdict, "counts": {"eligible_cut_offs": elig, "pass": sum(1 for c in cells if c["status"] == "ok"
                                                                                  and above(c["ci"])),
                                           "cells": len(cells), "nan_uncertain": unc},
            "cells": cells, "missing_cells": missing_list(cells)}


def h6_pair(e):
    """section 4.5: directional rule and the wording of Addendum v2 for one pair (Best-LR+ minus comparison)"""
    if not e:
        return {"directional": False, "v2_wording": False, "status": "missing", "reason": "missing_cell"}
    dS, dPG, cS, cPG = e.get("d_std"), e.get("d_X"), e.get("d_std_ci"), e.get("d_X_ci")
    if sorted(e.get("folds") or []) != list(FOLDS):
        return {"directional": False, "v2_wording": False, "status": "missing", "reason": "missing_fold",
                "folds": e.get("folds")}
    if not (finite(dS) and finite(dPG) and ci_ok(cS) and ci_ok(cPG)):
        return {"directional": False, "v2_wording": False, "status": "not_evaluable", "reason": "undefined_point",
                "dS": dS, "dPG": dPG, "ci_S": cS, "ci_PG": cPG}
    s_ok = dS < 0 and cS[1] < 0
    pg_ok = dPG > 0 and cPG[0] > 0
    excl = lambda c: c[0] > 0 or c[1] < 0                                  # noqa: E731
    v2 = (dS > 0 > dPG or dS < 0 < dPG) and excl(cS) and excl(cPG)
    return {"directional": bool(s_ok and pg_ok), "s_side": bool(s_ok), "pg_side": bool(pg_ok), "v2_wording": bool(v2),
            "status": "ok", "reason": None, "dS": dS, "dPG": dPG, "ci_S": cS, "ci_PG": cPG}


def decide_h6(inp, pairs_override=None, which="pair_ci", run="run_d"):
    """Section 4.5: both pairs pass the directional rule. Registered reading (run D, pair_ci): a pair whose four cells
    (Best-LR+ and the comparison model under S and PG, seed 0) are complete at V2_FREEZE must be in the run D output,
    otherwise the run stops (N3, decision log D-52); a pair with an incomplete cell is missing (section 4.3). The other
    readings (shared fold draw, all seeds) are sensitivities: a pair they lack is a missing cell there."""
    p = inp["params"]["lists"]
    registered = pairs_override is None and (which, run) == ("pair_ci", "run_d")
    src = pairs_override if pairs_override is not None else ((inp.get(run) or {}).get(which))
    comp = inp.get("comp") if registered else None
    ds6 = p.get("h6_benchmark", "nips_task34")
    res = {}
    for a, b in p["h6_pairs"]:
        bad = [f"{m}/{arm}" for m in (a, b) for arm in ("S", "PG") if comp is not None and not comp.cell(m, ds6, arm)[0]]
        if bad:
            res[f"{a}-{b}"] = {"directional": False, "v2_wording": False, "status": "missing", "reason": "missing_fold",
                               "reason_detail": f"incomplete at V2_FREEZE: {bad}"}
            continue
        e = pair_entry(src, a, b) if src is not None else None
        if registered and (e is None or sorted(e.get("folds") or []) != list(FOLDS)):
            SC.stop("MISSING_REQUIRED", f"H6 {a}-{b}: run D ({which}) has no five-fold entry for the pair although its "
                                        f"cells are complete at V2_FREEZE")
        res[f"{a}-{b}"] = h6_pair(e)
    if src is None:
        for v in res.values():
            if v["status"] != "missing" or v["reason"] != "missing_fold":
                v["reason"] = "missing_cell"
                v["reason_detail"] = "the output of this version is not in the inputs"
    verdict = "holds" if all(v["directional"] for v in res.values()) else "does_not_hold"
    wording = "holds" if all(v["v2_wording"] for v in res.values()) else "does_not_hold"
    cells = [{"model": k, "benchmark": "nips_task34", "contrast": "dS,dPG", "q": "70", "status": v["status"],
              "reason": v["reason"]} for k, v in res.items()]
    return {"verdict": verdict, "wording_v2": wording, "counts": {"pairs": res}, "cells": cells,
            "missing_cells": missing_list(cells)}


# ----------------------------------------------------------------------------------------------- section 16 and 1.7
def hit_families(h):
    """the families of an audit hit: checks/audit_reads.py writes several as a comma-joined string ("H1,H3,H4,H5"), one,
    or "other" (decision log D-66: compared as a set, never as the joined string)"""
    return {x.strip() for x in str(h.get("family") or "").split(",") if x.strip()}


def qualifying_hits(inp, hyp=None, disclosures=READ_DISCLOSURES):
    return [h for h in inp.get("audit_hits") or [] if h["disclosure"] in disclosures and (hyp is None or hyp in hit_families(h))]


L94_EXEMPTION_COLUMNS = ("exemption_id", "model", "benchmark", "arm", "q", "fold", "window_start_utc", "window_end_utc", "source")


def l94_exempt(h, rows):
    """the exemption row that an audit hit matches, or None (decision log D-68; the author's decision of 2026-12-13): a
    smoke read disclosed in section 16 (l.909) is not a read of a v2 output before the push in the sense of l.94. A hit
    matches only if model, benchmark, canonical arm, cut-off (when the row gives one), fold and time all agree with one
    row of registration/l94_disclosed_smoke_reads.tsv; a hit without a time or a fold never matches."""
    t = ts(h.get("time"))
    if t is None:
        return None
    for r in rows or []:
        if alias(h.get("model") or "") == alias(r["model"]) and h.get("benchmark") == r["benchmark"] and h.get("arm") == r["arm"] \
                and (not r["q"] or (h.get("q") not in (None, "") and q2(h["q"]) == q2(r["q"]))) \
                and str(h.get("fold", "")) == str(r["fold"]) and ts(r["window_start_utc"]) <= t <= ts(r["window_end_utc"]):
            return r["exemption_id"]
    return None


def read_set(inp, hyp):
    """cells read before registration for one hypothesis: the section 16 table (read = yes) plus the audit hits of
    the family, cell by cell (section 1.5)."""
    rows = [r for r in inp.get("read_before") or [] if r["hypothesis"] == hyp and r["read"] == "yes"]
    cells = {(alias(r["model"]), r["benchmark"], r["arm"], q2(r["q"]) if r["q"] else "") for r in rows}
    for h in qualifying_hits(inp, hyp):
        cells.add((alias(h["model"]) if h["model"] else "*", h["benchmark"] or "*", h["arm"] or "*",
                   q2(h["q"]) if h["q"] else ""))
    return cells


def is_read(cell_key, rs):
    """a cell (model, benchmark, arms 'S+PG', q) counts as read if any of its arms is in the read set"""
    m, ds, arms, q = cell_key
    for rm, rds, rarm, rq in rs:
        if rm in (m, "*") and rds in (ds, "*") and (rarm == "*" or set(rarm.split("+")) & set(arms.split("+"))) \
                and rq in (q, "", "*"):
            return True
    return False


ARM_OF = {"H1": "S+PG", "H2": "S+G", "H3": "S+R+G", "H4": "S+G", "H5": "S+G", "H6": "S+PG"}
H6_PROVENANCE = [   # section 16, l.919-924
    {"row": "S, bestlrplus - qdkt", "point": "read", "components": "both read", "interval": "new"},
    {"row": "S, bestlrplus - qdktb", "point": "new", "components": "bestlrplus under S read, qdktb under S not read", "interval": "new"},
    {"row": "PG, bestlrplus - qdkt", "point": "new", "components": "qdkt under PG read, bestlrplus under PG not read", "interval": "new"},
    {"row": "PG, bestlrplus - qdktb", "point": "new", "components": "neither read", "interval": "new"},
]


def unread_subset(inp, hyp, res):
    """section 16: the hypothesis on the cells not read before registration (and not hit by the audit)."""
    rs = read_set(inp, hyp)
    if hyp == "H6":
        pairs = res["counts"]["pairs"]
        return {"verdict": "no_unread_conjunction", "pg_side_new": {k: v.get("pg_side") for k, v in pairs.items()},
                "rows": H6_PROVENANCE}
    if hyp == "H5":
        cells = []
        for c in res["cells"]:
            m = c["model"]
            if is_read((m, "assist2017", "S+G", "70"), rs):
                # the q = 0.7 window was read: pool the unread eligible windows only, event weights unchanged; the
                # statistic needs the draws, so it comes from package C as S4 'v24.h5.unread' (interface request A-R1)
                r = find_record(inp["rec_idx"], "v24.h5.unread", "assist2017", [m], "registered", seed_set(m), q=None)
                cells.append(record_cell(r, m, "assist2017", "pooled unread windows"))
            else:
                cells.append(c)
        ok = [c for c in cells if c["status"] == "ok"]
        v = "holds" if all(c["status"] == "ok" and above(c["ci"]) for c in cells) else "does_not_hold"
        return {"verdict": v, "denominator": len(cells), "pass": sum(1 for c in ok if above(c["ci"])),
                "cells": [{k: c.get(k) for k in ("model", "status", "point", "ci", "reason")} for c in cells]}
    keep = [c for c in res["cells"] if not is_read((c["model"], c["benchmark"], ARM_OF[hyp], "70"), rs)]
    if not keep:
        return "not_evaluable"
    if hyp == "H3":
        k = sum(1 for c in keep if c["status"] == "ok" and c["point"] > 0)
        n = sum(1 for c in keep if c["status"] == "ok")
        cnt = h3_counts(k, n, len(keep) - n)
        return {"verdict": cnt.pop("verdict"), "denominator": n, **cnt}
    if hyp == "H1":
        per = {}
        for m in sorted({c["model"] for c in keep}):
            mc = [c for c in keep if c["model"] == m]
            per[m] = {"passes": sum(1 for c in mc if c["status"] == "ok" and above(c["ci"])), "of": len(mc)}
        # a model keeps the rule "at least four of the five main benchmarks"; with fewer unread benchmarks it can pass
        # only if every unread one passes and at least four remain
        return {"verdict": "holds" if per and all(v["passes"] >= 4 for v in per.values()) else "does_not_hold",
                "denominator": len(keep), "per_model": per}
    npass = sum(1 for c in keep if c["status"] == "ok" and above(c["ci"]))
    return {"verdict": "holds" if npass == len(keep) else "does_not_hold", "denominator": len(keep), "pass": npass,
            "cells": [f"{c['model']}|{c['benchmark']}" for c in keep]}


def classify_disclosure(t, doc="arxiv_v1", timeline=TIMELINE):
    """section 1.7 fixture: a disclosure between a documented submission and the first recorded visibility, with no
    earlier public evidence, is 'submitted before' and 'order of public access unresolved'."""
    d, s, v = ts(t), ts(timeline[doc].get("submitted")), ts(timeline[doc].get("first_visible"))
    if d is None:
        return ["timing unresolved"]
    if s is not None and d < s:
        return ["before submission"]
    if v is not None and d < v:
        return ["submitted before", "order of public access unresolved"]
    return ["after first recorded public access"]


def evidence_label(inp, hyp, disclosures=READ_DISCLOSURES, strict_l94=False):
    """section 1.7 (choice A-5): base label of sections 1.7 and 16, then each qualifying audit hit:
    - a hit of any family before the push of Addendum v2.2 makes H2, H4, H5 and H6 exploratory (l.94), except a hit that
      matches the table of smoke reads disclosed in section 16 (D-68): such a hit is a read cell of its own families
      (read set, section 16) and makes their label at least mixed; strict_l94=True ignores the table (the literal reading,
      reported next to the registered one);
    - for H1 and H3 a hit of their own family before the time their version was fixed makes them mixed; a hit after
      that time keeps the timeline (the cell is still added to the read set);
    - a hit of the family after the push and before the manifest hash makes the label at least mixed;
    - a hit of the family without a time makes the label timing_unresolved (unless exploratory)."""
    tl = inp.get("timeline") or TIMELINE
    push = ts(tl["addendum_v22"]["pushed"])
    fixed = ts(tl["fixed"][hyp])
    label = BASE_LABEL[hyp]
    notes = []
    for h in qualifying_hits(inp, None, disclosures):
        t = ts(h.get("time"))
        own = hyp in hit_families(h)
        if t is None:
            if own and label != "exploratory":
                label = "timing_unresolved"
                notes.append(f"{h['hit_id']}: no time")
            continue
        ex = None if strict_l94 else l94_exempt(h, inp.get("l94_exemptions"))
        if ex and t < push:
            if own:
                if label == "prospective":
                    label = "mixed"
                notes.append(f"{h['hit_id']}: smoke read disclosed in section 16 ({ex}); read cell, not an l.94 exposure")
            continue
        if t < push and hyp in ("H2", "H4", "H5", "H6"):
            label = "exploratory"
            notes.append(f"{h['hit_id']}: v2 output read before the push of Addendum v2.2")
        elif own and hyp in ("H1", "H3") and t < fixed:
            if label == "prospective":
                label = "mixed"
            notes.append(f"{h['hit_id']}: read before the {hyp} version was fixed")
        elif own and t >= push and label == "prospective":
            label = "mixed"
            notes.append(f"{h['hit_id']}: read after the push and before the manifest hash")
        elif own:
            notes.append(f"{h['hit_id']}: read after the {hyp} version was fixed; the timeline is kept")
    return label, notes


# ----------------------------------------------------------------------------------------------- section 12 verified version
def applicable_checks(model, ds, hyp):
    """section 12(b): 12.1-12.4 for every fit; 12.5 for CoKT (H1 and H4 scope; decision log item 25); 12.8 for
    sparseKT and DTransformer; 12.15 for ASSISTments 2009. 12.10/12.11 and 12.13 concern presentation-time and
    deployment readings and do not enter the verdict cells (choice A-8)."""
    c = ["12.1", "12.2", "12.3", "12.4"]
    if model == "cokt" and hyp in ("H1", "H4"):
        c.append("12.5")
    if model in ("sparsekt", "dtransformer"):
        c.append("12.8")
    if ds == "assist2009":
        c.append("12.15")
    return c


ARMS_OF = {"H1": ("S", "PG"), "H2": ("S", "G"), "H3": ("S", "R", "G"), "H4": ("S", "G"), "H5": ("S", "G"), "H6": ("S", "PG")}


def c12_index(rows):
    idx = {}
    for r in rows or []:
        if r.get("granularity") != "fold" or r.get("fold") in ("", None):
            continue
        idx.setdefault((r["check"], r["benchmark"], alias(r["model"]), r["arm"]), {}).setdefault(int(r["fold"]), []).append(r["status"])
    return idx


def cell_checks(cidx, model, ds, hyp):
    """per check: the cell status (aggregate_c12 over the fold rows of every arm); per fold: pass if every applicable
    check of every arm passed, mismatch if any found an error, other otherwise (section 12(d))."""
    st, fold_state = {}, {f: "pass" for f in FOLDS}
    for chk in applicable_checks(model, ds, hyp):
        fs = []
        for arm in ARMS_OF[hyp]:
            per = cidx.get((chk, ds, model, arm), {})
            for f in FOLDS:
                s = per.get(f, ["not_verifiable"])
                fs += s
                a = SC.aggregate_c12(s)
                if a == "mismatch":
                    fold_state[f] = "mismatch"
                elif a not in ("pass", "not_applicable") and fold_state[f] == "pass":
                    fold_state[f] = "other"
        st[chk] = SC.aggregate_c12(fs)
    return st, fold_state


def verified_version(inp, hyp, res):
    """section 12(b)-(d): the registered rule recomputed with every cell that has a mismatch counted as missing;
    counts of pass / mismatch / not verifiable per check; per cell the folds passed jointly, with a mismatch, other."""
    cidx = inp.get("c12_idx") or {}
    per_check, cells_out, mism = {}, [], set()
    for c in res["cells"]:
        models = ("bestlrplus", c["model"].split("-")[1]) if hyp == "H6" else (c["model"],)
        ds = c["benchmark"]
        fold_joint = {f: "pass" for f in FOLDS}
        for m in models:
            st, fs = cell_checks(cidx, m, ds, hyp)
            for chk, s in st.items():
                per_check.setdefault(chk, {"pass": 0, "mismatch": 0, "not_verifiable": 0, "not_applicable": 0})[s] += 1
                if s == "mismatch":
                    mism.add((c["model"], ds))
            for f, s in fs.items():
                if s == "mismatch" or (s == "other" and fold_joint[f] == "pass"):
                    fold_joint[f] = s
        cells_out.append({"model": c["model"], "benchmark": ds,
                          "folds_passed_jointly": sum(1 for v in fold_joint.values() if v == "pass"),
                          "folds_with_mismatch": sum(1 for v in fold_joint.values() if v == "mismatch"),
                          "folds_other": sum(1 for v in fold_joint.values() if v == "other"),
                          "fully_verified": all(v == "pass" for v in fold_joint.values())})
    vcells = [({**c, "status": "missing", "reason": "input_failed_check", "reason_detail": "section 12 mismatch"}
               if (c["model"], c["benchmark"]) in mism else c) for c in res["cells"]]
    if hyp == "H6":
        verdict = "holds" if all(v["directional"] and (k, "nips_task34") not in mism
                                 for k, v in res["counts"]["pairs"].items()) else "does_not_hold"
    elif hyp == "H3":
        k = sum(1 for c in vcells if c["status"] == "ok" and c["point"] > 0)
        n = sum(1 for c in vcells if c["status"] == "ok")
        verdict = h3_counts(k, n, len(vcells) - n)["verdict"]
    elif hyp == "H5":
        verdict = "holds" if all(c["status"] == "ok" and above(c["ci"]) for c in vcells) else "does_not_hold"
    else:
        verdict = {"H1": decide_h1, "H2": decide_h2, "H4": decide_h4}[hyp](inp, cells_override=vcells)["verdict"]
    return {"verdict": verdict, "denominator": sum(1 for c in vcells if c["status"] == "ok"),
            "pass": sum(v["pass"] for v in per_check.values()), "mismatch": sum(v["mismatch"] for v in per_check.values()),
            "not_verifiable": sum(v["not_verifiable"] for v in per_check.values()),
            "mismatch_cells": sorted(f"{m}|{d}" for m, d in mism), "per_check": per_check, "cells": cells_out,
            "label": "excluding detected mismatches"}


# ----------------------------------------------------------------------------------------------- section 6.9 / 6.10
def mc_report(cell, params):
    """section 6.9: tail share p, SE = sqrt(p(1-p)/B), flagged when |p - 0.025| < 2 SE (strict)"""
    p, B = cell.get("tail_share"), cell.get("B")
    if not finite(p) or not B:
        return None
    se = math.sqrt(p * (1 - p) / B)
    return {"p_hat": p, "se": se, "flag": abs(p - params["mc"]["tail_target"]) < params["mc"]["flag_se"] * se}


def majority_label(k, n):
    """section 6.10: a strict-majority point count is a descriptive majority, never a significant result"""
    return "descriptive majority" if n and k / n > 0.5 else "no majority"


def holm_h1_model(pvals):
    """section 6.10 (used only if valid directional p-values are registered): missing cells set to 1,
    min(1, 2 * p(4)) with p(4) the fourth smallest of five"""
    ps = sorted(1.0 if p is None else p for p in pvals)
    return min(1.0, 2 * ps[3])


def holm_h3(pvals):
    """section 6.10: r = floor(n/2) + 1, min(1, (n - r + 1) * p(r))"""
    ps = sorted(pvals)
    n = len(ps)
    r = n // 2 + 1
    return min(1.0, (n - r + 1) * ps[r - 1])


# ----------------------------------------------------------------------------------------------- versions
def versions(inp, hyp, res):
    v = {"registered": res["verdict"]}
    idx = inp["rec_idx"]
    p = inp["params"]["lists"]
    if hyp == "H4":
        # l.244: the interval of Addendum v2 next to the registered one; if the two verdicts differ, both verdicts and
        # both counts of criteria met are reported (fix F4; the counts are in S5 'criteria_met*')
        h4v2 = h4_v2_version(inp)
        v["v2"] = h4v2["verdict"]
        v["v2_pass"], v["v2_cells"] = h4v2["pass"], h4v2["cells"]
        v["v2_per_cell"] = [{k: c.get(k) for k in ("model", "benchmark", "status", "point", "ci", "reason")}
                            for c in h4v2["per_cell"]]

        def present(ver, ss):
            return any(r["stat_id"] == "v24.h4" and r["version"] == ver and (ss is None or r["seed_set"] == ss)
                       for rs in idx.values() for r in rs)
        # sensitivity versions are reported only where their records exist (item 8: s0; item 7: v2.3c stream; l.341:
        # balanced); within a version a missing record is a missing cell, not a stop
        for name, ver, ss in (("fold_paired_s0", "fold_paired", "s0"), ("fold_paired_v23stream", "fold_paired_v23stream", None),
                              ("balanced", "balanced", None)):
            if present(ver, ss):
                v[name] = decide_h4(inp, version=ver, seed_set_=ss)["verdict"]
        # N2 (decision log D-53): paired seeds are defined only for AKT, simpleKT, sparseKT and base qDKT on both
        # benchmarks (l.246, 8 of the 22 cells), and "the text states a direction for such a cell only for the versions
        # that pass": reported cell by cell next to the registered cell, never as an H4 verdict over 22 cells
        if present("paired_seed", None):
            v["paired_seed_cells"] = version_cells(
                res["cells"], [(m, ds) for ds in p["h4_benchmarks"] for m in H4_PAIRED_SEED_MODELS],
                lambda m, ds: find_record(idx, "v24.h4", ds, [m], "paired_seed", None), "S-G@h4_10")
        if res.get("alt_not_evaluable"):
            # choice A-3 as decided by the coordinator: an alternative label reported in Appendix A only; it is not a
            # version and text_rules.version_disagreement never names it (APPENDIX_ONLY there)
            v["undefined_as_not_evaluable"] = "not_evaluable"
    if hyp == "H1":
        for ver in ("fold_paired", "learners_only", "common_seed"):
            cells = [record_cell(find_record(idx, "v24.h1", ds, [m], ver), m, ds, "S-PG")
                     for m in p["h1_models"] for ds in p["main_benchmarks"]]
            if any(c.get("reason_detail") != "no S4 record" for c in cells):
                r = decide_h1(inp, cells_override=cells)
                v[ver] = r["verdict"]
                v[ver + "_per_model"] = {m: x["passes"] for m, x in r["counts"]["per_model"].items()}
    if hyp == "H2":
        for ver in ("fold_paired", "balanced"):
            cells = [record_cell(find_record(idx, "v24.h2", ds, [m], ver), m, ds, "S-G")
                     for ds in p["h2_benchmarks"] for m in p["h2_models"]]
            if any(c.get("reason_detail") != "no S4 record" for c in cells):
                r = decide_h2(inp, cells_override=cells)
                v[ver] = r["verdict"]
                v[ver + "_pass"] = r["counts"]["pass"]
    if hyp == "H3":
        # decision log item 19 as decided by the coordinator: the H3 sensitivity is the balanced version of section 6.5
        # (l.341), read from the v24.h3d records of package B; no separate "equal weights within the fold" version
        for ver in ("fold_paired", "balanced"):
            cells = []
            for c in res["cells"]:
                r = find_record(idx, "v24.h3d", c["benchmark"], [c["model"]], ver)
                if r is not None:
                    cells.append(record_cell(r, c["model"], c["benchmark"], "D"))
            if cells:
                k = sum(1 for c in cells if c["status"] == "ok" and c["point"] > 0)
                n = sum(1 for c in cells if c["status"] == "ok")
                v[ver] = h3_counts(k, n, len(res["cells"]) - n)["verdict"]
                if ver == "fold_paired":
                    ok = [c for c in cells if c["status"] == "ok"]
                    v["fold_paired_interval_counts"] = {
                        "above": sum(1 for c in ok if above(c["ci"])), "below": sum(1 for c in ok if below(c["ci"])),
                        "touch_or_cross": sum(1 for c in ok if not above(c["ci"]) and not below(c["ci"]))}
        r = find_record(idx, "v24.dshare", "pooled", [], "fold_paired", "mixed")     # as package B writes it
        if r is not None and ci_ok(r["ci"]):
            v["robust_majority"] = r["ci"][0] > 0.5                    # section 6.10: lower end of the share interval
    if hyp == "H6":
        v["wording_v2"] = res["wording_v2"]
        if (inp.get("run_d") or {}).get("pair_ci_foldboot"):
            fb = decide_h6(inp, which="pair_ci_foldboot")
            v["shared_fold"] = fb["verdict"]
            v["robust_to_fold_draw"] = {k: bool(x["directional"] and fb["counts"]["pairs"][k]["directional"])
                                        for k, x in res["counts"]["pairs"].items()}
        if inp.get("run_d_all"):
            v["all_seed"] = decide_h6(inp, run="run_d_all")["verdict"]
    if hyp == "H5":
        # version names as package C writes them (interface file, C's reply to A-R1): the learner x item version is
        # 'shared_items'; common seeds carry seed set 'common'; the others the seed set of the model's run
        for ver in ("shared_s", "shared_folds", "renorm", "shared_items"):
            ent = {}
            for m in p["h3_h4_h5_models"]:
                r = find_record(idx, "v24.h5", p["h5_benchmark"], [m], ver, seed_set(m), q=None)
                if r is not None:
                    ent[m] = {"gap": r["point"], "gap_ci": r["ci"], "gap_boot_nan": r["n_nan"],
                              "nan_bound_ci": r.get("nan_bound_ci"),
                              "cut_offs_used": h5_eligible(inp) if r["evaluable"] else []}
            if ent:
                v[ver] = (decide_h5(inp, entries_override=ent)["verdict"] if len(ent) == len(p["h3_h4_h5_models"])
                          else "not_evaluable")
        # N2 (D-53): the common-seed version is defined for the original four models only (section 6.3, l.311), written by
        # the all-seed run with seed set 'common' (D-51): reported model by model next to the registered cell, never as an
        # H5 verdict over the eleven roster models
        if any(find_record(idx, "v24.h5", p["h5_benchmark"], [m], "common_seed", "common", q=None) is not None
               for m in H5_COMMON_SEED_MODELS):
            v["common_seed_cells"] = version_cells(
                res["cells"], [(m, p["h5_benchmark"]) for m in H5_COMMON_SEED_MODELS],
                lambda m, ds: find_record(idx, "v24.h5", ds, [m], "common_seed", "common", q=None), "pooled first-week S-G")
    return v


H4_PAIRED_SEED_MODELS = ("akt", "simplekt", "sparsekt", "qdkt")      # l.246
H5_COMMON_SEED_MODELS = ("akt", "simplekt", "sparsekt", "qdkt")      # section 6.3, l.311: "the original four models"


def version_cells(reg_cells, scope, find, label):
    """N2 (decision log D-53): a sensitivity version defined only on some cells, reported cell by cell next to the
    registered cell of the same model and benchmark. Per cell: both statuses, points and intervals, whether each passes
    (lower end above zero), the versions that pass (l.246: a direction is stated only for these) and whether the two
    disagree. No verdict over the hypothesis is formed, so no version-disagreement sentence compares unlike sets."""
    reg = {(c["model"], c["benchmark"]): c for c in reg_cells}
    out = []
    for m, ds in scope:
        a = reg.get((m, ds)) or {"status": "missing", "point": None, "ci": None, "reason": "missing_cell"}
        b = record_cell(find(m, ds), m, ds, label)
        pa, pb = a["status"] == "ok" and above(a["ci"]), b["status"] == "ok" and above(b["ci"])
        out.append({"model": m, "benchmark": ds,
                    "registered": {k: a.get(k) for k in ("status", "point", "ci", "reason")},
                    "version": {k: b.get(k) for k in ("status", "point", "ci", "reason", "record_key")},
                    "registered_passes": pa, "version_passes": pb,
                    "versions_passing": [n for n, x in (("registered", pa), ("version", pb)) if x], "disagree": pa != pb})
    return out


# ----------------------------------------------------------------------------------------------- headline / title
TITLE_KEYS = ("point", "lower", "evaluable")


def headline_input(inp):
    """section 7 Title (l.391) / 9.5: fold-paired headline medians (S4 stat 'v24.headline_sg:median', version
    fold_paired, seed set mixed, q = 70, the six headline models) -> {benchmark: {"point", "lower", "evaluable",
    "reason", "nan_flag", "nan_bound_ci"}}; choose_title receives only point, lower and evaluable (TITLE_KEYS).
    - A benchmark without its record stops the run (fix B2; decision log A-43 supersedes A-27): l.391 makes a benchmark
      not evaluable only when a required model, fold or common seed is missing or a value is undefined, which the record
      states; an absent record is a code fault (section 9.1 step 4, l.642).
    - Completeness (fix F9; l.152, l.353): a benchmark on which any of the six headline models has an S or G cell that is
      incomplete at V2_FREEZE (or failed a check) is not evaluable, whatever its record says.
    - The NaN flag and the extreme-fill intervals of section 6.8 (l.371) are carried for the report (fix F3); they do not
      enter choose_title."""
    L = inp["params"]["lists"]
    out, absent = {}, []
    for ds in L["benchmarks"]:
        r = find_record(inp["rec_idx"], "v24.headline_sg:median", ds, list(L["headline_models"]), "fold_paired", "mixed")
        if r is None:
            absent.append(ds)
            continue
        e = {"point": r["point"], "lower": r["ci"][0] if r["ci"] else None, "evaluable": bool(r["evaluable"]),
             "reason": r["reason"], "nan_flag": bool(r["nan_flag"]), "nan_bound_ci": r.get("nan_bound_ci"),
             "record_key": r["record_key"]}
        bad = headline_incomplete(inp, ds)
        if bad:
            e.update(evaluable=False, reason="missing_cell", reason_detail=f"incomplete at V2_FREEZE: {bad}")
        out[ds] = e
    if absent:
        SC.stop("MISSING_REQUIRED", f"no S4 record v24.headline_sg:median (fold_paired, mixed, q = 70) for {absent}")
    return out


def headline_incomplete(inp, ds):
    """fix F9 (l.152, l.353): the S and G cells of the six headline models on one benchmark that are incomplete at
    V2_FREEZE (or failed a check); [] without a manifest. Used by the title input and by rule 2 (N5, D-58)."""
    comp = inp.get("comp")
    if comp is None:
        return []
    return [f"{m}/{arm}" for m in inp["params"]["lists"]["headline_models"] for arm in ("S", "G") if not comp.cell(m, ds, arm)[0]]


def title_nan_report(head):
    """Fix F3 (section 6.8, l.371): for benchmarks whose headline median drops more than 1% of its draws, the title rule
    is evaluated again with the lower ends of the lowest and the highest fill. Report only: the label and choose_title
    are not changed; a label that differs between the two fills is reported as uncertain."""
    base = {b: {k: v[k] for k in TITLE_KEYS} for b, v in head.items()}
    flagged = sorted(b for b, v in head.items() if v.get("nan_flag"))
    lo_in, hi_in, no_bounds = json.loads(json.dumps(base)), json.loads(json.dumps(base)), []
    for b in flagged:
        nb = head[b].get("nan_bound_ci") or {}
        lo, hi = nb.get("low"), nb.get("high")
        if not (ci_ok(lo) and ci_ok(hi)):
            no_bounds.append(b)
            continue
        lo_in[b]["lower"], hi_in[b]["lower"] = lo[0], hi[0]
    t_lo, t_hi = title_rule.choose_title(lo_in), title_rule.choose_title(hi_in)
    per = sorted(b for b in flagged if b not in no_bounds
                 and t_lo["per_benchmark"][b]["passes"] != t_hi["per_benchmark"][b]["passes"])
    return {"flagged": flagged, "flagged_without_bounds": no_bounds, "benchmarks_uncertain": per,
            "label_low_fill": t_lo["label"], "label_high_fill": t_hi["label"],
            "uncertain": t_lo["label"] != t_hi["label"],
            "note": "section 6.8 report only; the title label is chosen on the valid draws"}


# ----------------------------------------------------------------------------------------------- build
DECIDE = {"H1": decide_h1, "H2": decide_h2, "H3": decide_h3, "H4": decide_h4, "H5": decide_h5, "H6": decide_h6}


def prepare(inp):
    inp = dict(inp)
    inp.setdefault("params", P.load_params())
    inp["rec_idx"] = record_index(inp.get("records"))
    inp["c12_idx"] = c12_index(inp.get("c12"))
    if "comp" not in inp:
        inp["comp"] = Completeness(inp["manifest"], inp.get("failed_entries")) if inp.get("manifest") is not None else None
    return inp


def decide(hyp, inp):
    """One hypothesis -> its S5 entry."""
    inp = prepare(inp) if "rec_idx" not in inp else inp
    res = DECIDE[hyp](inp)
    label, notes = evidence_label(inp, hyp)
    strict, strict_notes = evidence_label(inp, hyp, strict_l94=True)
    vers = versions(inp, hyp, res)
    vers["evidence_label_disclosed_only"] = evidence_label(inp, hyp, ("disclosed",))[0]
    mc = {}
    for c in res["cells"]:
        r = mc_report(c, inp["params"])
        if r is not None:
            mc[f"{c['model']}|{c['benchmark']}"] = r
    counts = dict(res["counts"])
    counts["monte_carlo"] = mc or "tail shares not supplied"
    if hyp == "H3":
        counts["majority_label"] = majority_label(counts["k"], counts["n"])
    counts["multiplicity"] = "registered verdict and descriptive summaries only (no Holm: no validated p-values)"
    return {"verdict": res["verdict"], "rule": RULE_LINES[hyp], "missing_cells": res["missing_cells"], "counts": counts,
            "versions": vers, "unread_subset": unread_subset(inp, hyp, res), "evidence_label": label,
            "evidence_notes": notes,
            # D-68: the literal reading of l.94 (disclosed smoke reads also trigger it), reported next to the registered label
            "evidence_label_l94_strict": strict, "evidence_notes_l94_strict": strict_notes, "verified_version": verified_version(inp, hyp, res),
            "records": sorted({c["record_key"] for c in res["cells"] if c.get("record_key")}),
            "wording_v2": res.get("wording_v2"), "cells": res["cells"]}


WORD = {"holds": "holds", "does_not_hold": "does not hold", "not_evaluable": "not evaluable"}
NUM = ("Zero", "One", "Two", "Three", "Four", "Five", "Six")


def macros(S5):
    mac = {}
    for i, h in enumerate(SC.HYPOTHESES, 1):
        e = S5["hypotheses"][h]
        mac[f"\\vH{NUM[i]}Verdict"] = WORD[e["verdict"]]
        mac[f"\\vH{NUM[i]}Label"] = e["evidence_label"].replace("_", " ")
        mac[f"\\vH{NUM[i]}Missing"] = str(len(e["missing_cells"]))
        us = e["unread_subset"]
        mac[f"\\vH{NUM[i]}Unread"] = (us.replace("_", " ") if isinstance(us, str) else WORD.get(us["verdict"],
                                      us["verdict"].replace("_", " ")))
        mac[f"\\vH{NUM[i]}Verified"] = WORD[e["verified_version"]["verdict"]]
    h3 = S5["hypotheses"]["H3"]["counts"]
    mac["\\vHThreeK"], mac["\\vHThreeN"], mac["\\vHThreeU"] = str(h3["k"]), str(h3["n"]), str(h3["u"])
    mac["\\vCriteriaMet"] = str(sum(1 for h in SC.HYPOTHESES if S5["hypotheses"][h]["verdict"] == "holds"))
    h4v = S5["hypotheses"]["H4"]["versions"]
    mac["\\vHFourVTwoVerdict"] = WORD[h4v["v2"]]
    mac["\\vHFourVTwoPass"], mac["\\vHFourVTwoCells"] = str(h4v["v2_pass"]), str(h4v["v2_cells"])
    mac["\\vCriteriaMetWithHFourVTwo"] = str(S5["criteria_met_with_h4_v2"])
    mac["\\vTitle"] = S5["title"]["title"]
    mac["\\vTitleLabel"] = S5["title"]["label"]
    mac["\\vTitlePass"] = str(S5["title"]["n_pass"])
    for k in mac:
        assert SC.MACRO_RE.match(k), k
    return mac


def build_verdicts(inp, meta=None):
    """All of S5: meta, H1-H6, title, sentences (text_rules), completeness, macros."""
    import text_rules
    inp = prepare(inp)
    hyps = {h: decide(h, inp) for h in SC.HYPOTHESES}
    head_full = headline_input(inp)
    head = {b: {k: v[k] for k in TITLE_KEYS} for b, v in head_full.items()}
    title = title_rule.choose_title(head)
    title["input"] = head
    title["input_sha256"] = hashlib.sha256(SC.dumps(head).encode("utf-8")).hexdigest()
    title["input_records"] = {b: {k: v.get(k) for k in ("record_key", "reason", "reason_detail", "nan_flag", "nan_bound_ci")}
                              for b, v in head_full.items()}
    title["nan_uncertain"] = title_nan_report(head_full)
    S5 = {"schema": "S5/1", "meta": meta or {}, "hypotheses": hyps, "title": title}
    # D-68: the registered reading exempts the smoke reads of registration/l94_disclosed_smoke_reads.tsv from l.94; the
    # literal reading is reported apart (Appendix A)
    S5["l94_smoke_exemption"] = {
        "matched_hits": sorted(f"{h['hit_id']}:{l94_exempt(h, inp.get('l94_exemptions'))}" for h in qualifying_hits(inp)
                               if l94_exempt(h, inp.get("l94_exemptions"))),
        "table_rows": len(inp.get("l94_exemptions") or []),
        "labels_registered": {h: hyps[h]["evidence_label"] for h in SC.HYPOTHESES},
        "labels_l94_strict": {h: hyps[h]["evidence_label_l94_strict"] for h in SC.HYPOTHESES},
        "differ": sorted(h for h in SC.HYPOTHESES if hyps[h]["evidence_label"] != hyps[h]["evidence_label_l94_strict"])}
    # l.244: the number of registered criteria met, and the same count with the H4 verdict of the Addendum v2 interval
    S5["criteria_met"] = sum(1 for h in SC.HYPOTHESES if hyps[h]["verdict"] == "holds")
    S5["criteria_met_with_h4_v2"] = S5["criteria_met"] - (hyps["H4"]["verdict"] == "holds") + \
        (hyps["H4"]["versions"]["v2"] == "holds")
    S5["h4_versions_disagree"] = (hyps["H4"]["verdict"] == "holds") != (hyps["H4"]["versions"]["v2"] == "holds")
    S5["sentences"] = text_rules.select_all(inp, S5)
    S5["completeness"] = text_rules.completeness(inp, S5)
    S5["macros"] = macros(S5)
    return S5


RUN_A_SETS = ("s0", "all")
# S4 records files that verdicts.py needs, by the run ID in their header (N3, decision log D-52): V24_PAIRED (H1-H4
# fold-paired, headline S-G and S-PG, rule 3 and rule 10 statistics), the four V24_H5 runs of h5_pool.py (run ID
# h5_v24<suffix>: H5 versions, unread subset), V24_LEAD (rule 1) and E18 (rule 17).
REQUIRED_RECORD_RUNS = ("V24_PAIRED", "h5_v24_v24_h5_s0", "h5_v24_v24_h5_all", "h5_v24_v24_h5s_s0", "h5_v24_v24_h5s_all",
                        "lead_rule_v24", "E18")       # E18: rule 17 exposure (l.463), R3-2 / D-62
# R3-1 (D-61): the launcher run that must have written each configured output (its <output>.header.json run_id)
RECORD_LAUNCHER_RUN = {"V24_PAIRED": "V24_PAIRED", "h5_v24_v24_h5_s0": "V24_H5_s0", "h5_v24_v24_h5_all": "V24_H5_all",
                       "h5_v24_v24_h5s_s0": "V24_H5S_s0", "h5_v24_v24_h5s_all": "V24_H5S_all", "lead_rule_v24": "V24_LEAD",
                       "E18": None}
ROLE_RUN = {"run_e.s0": "E_s0_pool", "run_e.all": "E_all_pool", "run_d": "D_h6", "run_d_all": "D_h6_all",
            "lead_rule": "V24_LEAD", "fidelity": "F"}     # run A: A_<s0|all>_<benchmark>, from the benchmark in the file
E18_SCRIPT = "secondary_v24.py e18_exposure"
LEAD_SUFFIX_KEYS = ("s0", "all", "s0_shared_s", "all_shared_s")


# Section 14, dated correction of 2026-12-13 (ADDENDUM_v2_2.md l.861): for sparseKT on NeurIPS 2020 tasks 3-4 the CSV value
# 0.7997 (arXiv 2407.17097v1, top-K) that run F reads and the version-of-record value 0.8043 (SIGIR 2023, Table 1, top-K)
# are two qualifying references; pykt_fidelity.py reads one reference per pair, so the second is added here (D-64).
SECOND_REFERENCES = {("sparsekt", "nips_task34"): ("sparseKT (Huang et al., SIGIR 2023, DOI 10.1145/3539618.3592073), "
                                                   "Table 1, sparseKT-topK", 0.8043)}


def fidelity_rows(run_f):
    """rule 8 (l.445) inputs from run F (ours_results/p1n/pykt_fidelity.json): per benchmark and model with all five folds,
    the five-fold mean of the seed-0 all-event S AUC (fraction) and its comparable references [(source, AUC)] (the CSV
    reference that run F read, plus SECOND_REFERENCES). Pairs without a reference are left out (no comparable source)."""
    rows = []
    for ds, res in sorted(((run_f or {}).get("benchmarks") or {}).items()):
        for m, e in sorted(res.items()):
            if not isinstance(e, dict) or not e.get("complete") or not finite(e.get("auc")):
                continue
            refs = []
            if finite(e.get("reference")):
                refs.append((e.get("reference_source") or "reference", e["reference"] / 100.0))
            if (m, ds) in SECOND_REFERENCES:
                refs.append(SECOND_REFERENCES[(m, ds)])
            if refs:
                rows.append({"model": m, "benchmark": ds, "local": e["auc"] / 100.0, "references": [list(r) for r in refs]})
    return rows


def check_config(cfg):
    """N3 (decision log D-52; coordinator decision A-43): the configuration names every input that a verdict or a rule
    needs, otherwise the run stops before anything is read. A missing input is never read as a missing cell, 'not
    evaluable' or 'does not hold'."""
    miss = []
    ra = cfg.get("run_a")
    if not isinstance(ra, dict) or any(not isinstance(ra.get(ss), list) or not ra.get(ss) for ss in RUN_A_SETS):
        miss.append("run_a {s0: [...], all: [...]}")
    re_ = cfg.get("run_e")
    if not isinstance(re_, dict) or any(not isinstance(re_.get(ss), str) or not re_.get(ss) for ss in RUN_A_SETS):
        miss.append("run_e {s0, all}")
    for k in ("run_d", "run_d_all", "lead_rule", "manifest", "fidelity"):
        if not isinstance(cfg.get(k), str) or not cfg.get(k):
            miss.append(k)
    if not cfg.get("records"):
        miss.append("records")
    if miss:
        SC.stop("MISSING_REQUIRED", f"verdicts.py configuration lacks {miss} (N3)")


def load_runs_table(cfg, base):
    """registration/v24_runs.tsv (or cfg['runs']) as {run_id: row}: the registered outputs of every run (R3-1)"""
    rp = cfg.get("runs") or str(HERE.parent / "registration" / "v24_runs.tsv")
    rp = Path(rp) if Path(rp).is_absolute() else base / rp
    return {r["run_id"]: r for r in SC.load_runs(rp)}, rp


def check_identity(path, want_run, role, runs, man_sha, seen):
    """R3-1 (decision log D-61): the identity of a configured run output. The launcher (analysis/run_registered.py, step
    7) writes <output>.header.json next to every output of a registered run, with run_id, output_sha256 and
    manifest_sha256. The sidecar must exist (MISSING_REQUIRED), name the run that the configuration role requires, hash
    to the bytes of the file, come from a run on the manifest read here, and the file must be one of that run's
    registered outputs in registration/v24_runs.tsv (SCHEMA otherwise). So s0 / all, run D / run D all-seed or the H5 and
    shared-S runs cannot be swapped in the configuration without a stop."""
    hp = Path(str(path) + ".header.json")
    if not hp.is_file():
        SC.stop("MISSING_REQUIRED", f"{role}: {path} has no launcher header sidecar ({hp.name}); run identity cannot be checked")
    h = json.loads(hp.read_text(encoding="utf-8"))
    seen.append({"path": str(hp), "sha256": sha256_file(hp)})
    if h.get("run_id") != want_run:
        SC.stop("SCHEMA", f"{role}: {path} was written by run {h.get('run_id')!r}, the configuration role needs {want_run!r}")
    if h.get("output_sha256") != sha256_file(path):
        SC.stop("SCHEMA", f"{role}: {path} differs from the output its header sidecar records (SHA-256)")
    if h.get("manifest_sha256") != man_sha:
        SC.stop("SCHEMA", f"{role}: run {want_run} ran on manifest {h.get('manifest_sha256')}, verdicts reads {man_sha}")
    outs = (runs.get(want_run) or {}).get("outputs") or []
    posix = Path(path).as_posix()
    if not any(posix.endswith("/" + o) or posix == o or fnmatch.fnmatchcase(posix, "*/" + o) for o in outs):
        SC.stop("SCHEMA", f"{role}: {path} is not a registered output of run {want_run} ({outs})")
    return {"role": role, "path": str(path), "run_id": want_run, "header_sha256": seen[-1]["sha256"]}


def load_inputs(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    base = Path(cfg_path).resolve().parent
    seen = []

    def path_of(p):
        return Path(p) if Path(p).is_absolute() else base / p

    def rd(p, kind="json"):
        q = path_of(p)
        seen.append({"path": str(p), "sha256": sha256_file(q)})
        return read_tsv(q) if kind == "tsv" else json.loads(q.read_text(encoding="utf-8"))

    inp = {"params": P.load_params(cfg.get("params"))}
    check_config(cfg)
    bench = list(inp["params"]["lists"]["benchmarks"])
    runs, runs_path = load_runs_table(cfg, base)
    man_sha = sha256_file(path_of(cfg["manifest"]))        # the manifest every run output must come from (R3-1)
    ident = []

    def rd_run(p, want_run, role):
        d = rd(p)
        ident.append(check_identity(path_of(p), want_run, role, runs, man_sha, seen))
        return d

    inp["run_a"] = {}
    for ss in RUN_A_SETS:
        objs = []
        for f in cfg["run_a"][ss]:
            d = rd(f)
            dss = [k for k, v in d.items() if isinstance(v, dict) and "models" in v]
            if len(dss) != 1:
                SC.stop("SCHEMA", f"run A ({ss}): {f} holds benchmarks {dss}; a registered run A output holds exactly one")
            ident.append(check_identity(path_of(f), f"A_{ss}_{dss[0]}", f"run_a.{ss}", runs, man_sha, seen))
            objs.append(d)
        inp["run_a"][ss] = read_v22_run_a(objs)
    for ss in RUN_A_SETS:
        got = sorted(b for b in inp["run_a"][ss] if b in bench)
        if got != sorted(bench) or set(inp["run_a"][ss]) - set(bench):
            SC.stop("MISSING_REQUIRED", f"run A ({ss}) covers {sorted(inp['run_a'][ss])}; the ten benchmarks {sorted(bench)} "
                                        f"are required, each once (N3, D-52)")
    inp["run_e"] = {ss: read_v22_h5_pooled(rd_run(cfg["run_e"][ss], ROLE_RUN[f"run_e.{ss}"], f"run_e.{ss}")) for ss in RUN_A_SETS}
    inp["run_d"] = read_v22_run_d(rd_run(cfg["run_d"], ROLE_RUN["run_d"], "run_d"))
    inp["run_d_all"] = read_v22_run_d(rd_run(cfg["run_d_all"], ROLE_RUN["run_d_all"], "run_d_all"))
    recs, files, keys = [], [], {}
    for f in cfg.get("records") or []:
        d = rd(f)
        if d.get("schema") != "S4F/1":
            SC.stop("SCHEMA", f"{f}: not an S4 records file")
        rid = d.get("run_id")
        if rid in RECORD_LAUNCHER_RUN and RECORD_LAUNCHER_RUN[rid] is not None:
            ident.append(check_identity(path_of(f), RECORD_LAUNCHER_RUN[rid], f"records.{rid}", runs, man_sha, seen))
        elif rid == "E18":
            # a registration table computed before the reading from split metadata (secondary_v24.py e18_exposure), not a
            # launcher run: identified by its writer in the file header (D-62)
            if (d.get("header") or {}).get("script") != E18_SCRIPT:
                SC.stop("SCHEMA", f"records.E18: {f} was not written by {E18_SCRIPT!r} (header {d.get('header')})")
            ident.append({"role": "records.E18", "path": str(f), "run_id": "E18 (registration table)",
                          "header_sha256": None})
        else:
            # any further records file: its sidecar must name a registered run that has this file as an output
            hp = Path(str(path_of(f)) + ".header.json")
            want = json.loads(hp.read_text(encoding="utf-8")).get("run_id") if hp.is_file() else None
            if want not in runs:
                SC.stop("MISSING_REQUIRED" if want is None else "SCHEMA",
                        f"records: {f} (run_id {rid!r}) has no launcher header naming a registered run")
            ident.append(check_identity(path_of(f), want, f"records.{rid}", runs, man_sha, seen))
        recs += d["records"]
        files.append({"path": str(f), "run_id": rid, "header": d.get("header") or {},
                      "stat_ids": sorted({r.get("stat_id", "") for r in d["records"]})})
    if not recs:
        # fix B2: the registered H4 cells and the title need v2.4 records; none at all is a fault, not "not evaluable"
        SC.stop("MISSING_REQUIRED", "no S4 records: the H4 verdict and the title need the v2.4 statistics")
    rids = [f["run_id"] for f in files]
    dup = sorted({r for r in rids if rids.count(r) > 1})
    absent = [r for r in REQUIRED_RECORD_RUNS if r not in rids]
    if dup or absent:
        # N3 (D-52), R3-2 (D-62): the records of V24_PAIRED, the four V24_H5 runs, V24_LEAD and E18, each exactly once
        SC.stop("MISSING_REQUIRED" if absent else "SCHEMA",
                f"records files by run ID: missing {absent}, given twice {dup} (required: {list(REQUIRED_RECORD_RUNS)})")
    for r in recs:
        e = SC.validate_stat_record(r)
        if e:
            SC.stop("SCHEMA", f"{r.get('record_key')}: {e}")
        if r["record_key"] in keys:
            SC.stop("SCHEMA", f"record_key {r['record_key']} in two records (runs {keys[r['record_key']]}, {r['run_id']})")
        keys[r["record_key"]] = r["run_id"]
    inp["records"] = recs
    inp["records_files"] = files
    inp["lead_rule"] = rd_run(cfg["lead_rule"], ROLE_RUN["lead_rule"], "lead_rule")   # h5_pool.py --lead summary (A-13/C-7)
    if sorted((inp["lead_rule"].get("suffixes") or {})) != sorted(LEAD_SUFFIX_KEYS):
        # the registered reading of rule 1 needs the shared-S runs (A-13/C-7): a lead run without them is not the V24_LEAD run
        SC.stop("MISSING_REQUIRED", f"lead_rule: suffixes {sorted(inp['lead_rule'].get('suffixes') or {})}, "
                                    f"required {sorted(LEAD_SUFFIX_KEYS)} (N3, D-52)")
    # rule 8 (l.445; D-64): run F (pykt_fidelity.py) and the references of section 14
    inp["fidelity"] = fidelity_rows(rd_run(cfg["fidelity"], ROLE_RUN["fidelity"], "fidelity"))
    inp["manifest"] = rd(cfg["manifest"])
    inp["failed_entries"] = cfg.get("failed_entries") or []
    # D-68: the smoke reads disclosed in section 16 (registration table; default path in the repository)
    l94 = cfg.get("l94_exemptions") or str(HERE.parent / "registration" / "l94_disclosed_smoke_reads.tsv")
    if not path_of(l94).is_file():
        SC.stop("MISSING_REQUIRED", f"l94_exemptions: {l94} not found (registration table of decision D-68)")
    inp["l94_exemptions"] = rd(l94, "tsv")
    if not inp["l94_exemptions"] or tuple(inp["l94_exemptions"][0]) != L94_EXEMPTION_COLUMNS:
        SC.stop("SCHEMA", f"l94_exemptions: columns must be {L94_EXEMPTION_COLUMNS}")
    for k in ("h3_register", "table_6_3", "read_before", "audit_hits", "c12"):
        inp[k] = rd(cfg[k], "tsv") if cfg.get(k) else []
        if k == "table_6_3" and cfg.get(k):
            inp["table_6_3_sha256"] = seen[-1]["sha256"]
    for k in ("h3_register", "table_6_3", "read_before"):
        if not inp[k]:
            SC.stop("MISSING_REQUIRED", f"{k} is required")
    if cfg.get("timeline"):
        tl = json.loads(json.dumps(TIMELINE))
        for k, v in cfg["timeline"].items():
            tl[k].update(v)
        inp["timeline"] = tl
    for k in ("completeness_registry", "read_log", "c12_status"):
        if cfg.get(k):
            inp[k] = rd(cfg[k])
    meta = {"script_sha256": sha256_file(__file__), "params_sha256": P.params_sha256(cfg.get("params")),
            "manifest_sha256": man_sha, "inputs": seen, "input_identity": ident,
            "runs_table_sha256": sha256_file(runs_path),
            "generated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return inp, meta


READ_BEFORE_COLUMNS = ("hypothesis", "model", "benchmark", "arm", "q", "statistic", "read", "source", "note")


def read_before_rows(params=None):
    """registration/read_before_registration.tsv: the table of section 16 (l.905-926) expanded cell by cell at the
    grain (hypothesis, model, benchmark, arm, q, statistic) (decision log item 21). Every cell of every roster gets a
    row; read = yes only where section 16 lists it. Audit hits are added by verdicts.py from audit_hits.tsv, not here."""
    pr = params or P.load_params()
    L = pr["lists"]
    v1 = [b for b in L["benchmarks"] if b not in ("junyi2015", "slepemapy")]
    rows = []

    def add(h, m, b, arm, stat, read, src, note=""):
        rows.append({"hypothesis": h, "model": m, "benchmark": b, "arm": arm, "q": "70", "statistic": stat,
                     "read": "yes" if read else "no", "source": src, "note": note})
    for m in L["h1_models"]:
        for b in L["main_benchmarks"]:
            add("H1", m, b, "S+PG", "S-PG", False, f"{ADD_} l.909", "smoke-test AUCs and the pyKT pool are covered by the audit")
    for b in L["h2_benchmarks"]:
        for m in L["h2_models"]:
            add("H2", m, b, "S+G", "S-G", False, f"{ADD_} l.910", "subject to the audit (sealed training logs)")
    for m, b, _ in [(alias(r["model"]), r["benchmark"], None) for r in _h3_register_default()]:
        read = (m in ORIGINAL and b in v1) or (m == "bestlrplus" and b in L["main_benchmarks"])
        stat = "S-R, R-G" if m != "bestlrplus" else "S, G, R point estimates (ranking output)"
        # A-22 as signed off by the coordinator (2026-12-13): section 16 does not record which R draw v1 read, so the
        # whole pair counts as read (the conservative direction for the evidence label)
        add("H3", m, b, "S+R+G", stat, read, f"{ADD_} l.911",
            "inferred: the R draw read in v1 is not recorded, so the whole pair counts as read" if read and m in ORIGINAL else "")
    for b in L["h4_benchmarks"]:
        for m in L["h3_h4_h5_models"]:
            add("H4", m, b, "S+G", "10-99 and 100+ strata, share-weighted >=10 column", m in ORIGINAL, f"{ADD_} l.912",
                "proxy read: the strata were read, the H4 statistic itself was never computed (l.912)" if m in ORIGINAL else "")
    for m in L["h3_h4_h5_models"]:
        add("H5", m, "assist2017", "S+G", "first-week S-G at q = 0.7 (learner-only interval)", m in ORIGINAL,
            f"{ADD_} l.913", "q = 0.7 window only; windows at q = 0.5, 0.8 not read" if m in ORIGINAL else "")
    for m, arm, read in (("bestlrplus", "S", True), ("bestlrplus", "G", True), ("bestlrplus", "R", True),
                         ("bestlrplus", "PG", False), ("qdkt", "S", True), ("qdkt", "G", True), ("qdkt", "R", True),
                         ("qdkt", "PG", True), ("qdktb", "S", False), ("qdktb", "G", False), ("qdktb", "R", False),
                         ("qdktb", "PG", False)):
        add("H6", m, "nips_task34", arm, "point estimate" + (" (std-pgu, pgu-gt, PG ranking)" if (m, arm) == ("qdkt", "PG") else ""),
            read, f"{ADD_} l.914", "")
    return rows


ADD_ = "ADDENDUM_v2_2.md"


def _h3_register_default():
    return read_tsv(HERE.parent / "registration" / "h3_register.tsv")


def write_read_before(path):
    rows = read_before_rows()
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=READ_BEFORE_COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--write-read-before":
        rows = write_read_before(sys.argv[2])
        print(f"{len(rows)} rows, {sum(r['read'] == 'yes' for r in rows)} read")
        sys.exit(0)
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    inp, meta = load_inputs(sys.argv[1])
    S5 = build_verdicts(inp, meta)
    SC.dump_json(S5, sys.argv[2])
    for h in SC.HYPOTHESES:
        print(f"{h}: {S5['hypotheses'][h]['verdict']} ({S5['hypotheses'][h]['evidence_label']})")
    print(f"title: {S5['title']['label']}")
