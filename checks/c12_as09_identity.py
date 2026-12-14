"""Section 12.15 of Addendum v2.2 (l.825): ASSISTments 2009 response identity. Owner: package A (item E15).

Each processed position is linked to its raw response (order_id of the Skill Builder release). Per fold the report
counts raw responses with several scored positions, own answers entering the predecessors through another record,
held-out responses entering fitting or early stopping, and unlinked or ambiguous positions. The source-verified
version requires one raw response per scored position, each raw response once in the cell, and zero self-feedback and
role overlap. Without the raw release (version or digest named) every fold is not verifiable.

python -I checks/c12_as09_identity.py --selftest
python -I checks/c12_as09_identity.py --links <links.tsv> --out registration/c12/12.15.tsv
  links.tsv: fold, arm, role (fit | valid | test), row, pos, scored (0/1), raw_id (empty if unlinked), pred_raw_ids
  (comma list of the raw IDs of the visible predecessors), built from the raw release and the split metadata.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import v24_schema as SC   # noqa: E402


def identity_counts(links):
    """links: dicts with role, scored, raw_id, pred_raw_ids. Returns the four counts of 12.15 and the verdict of the
    source-verified version for the fold."""
    scored = [l_ for l_ in links if l_["scored"] and l_["role"] == "test"]
    per_raw = Counter(l_["raw_id"] for l_ in scored if l_["raw_id"])
    multi = sum(1 for c in per_raw.values() if c > 1)
    self_fb = sum(1 for l_ in scored if l_["raw_id"] and l_["raw_id"] in set(l_["pred_raw_ids"]))
    fit_raw = {l_["raw_id"] for l_ in links if l_["role"] in ("fit", "valid") and l_["raw_id"]}
    overlap = sum(1 for r in per_raw if r in fit_raw)
    unlinked = sum(1 for l_ in scored if not l_["raw_id"])
    c = {"raw_with_several_scored": multi, "self_feedback": self_fb, "heldout_in_fit": overlap, "unlinked": unlinked}
    c["source_verified"] = all(v == 0 for v in c.values())
    return c


def collapse_skill_records(records):
    """two skill-tagged records of the same raw response count as one response; a repeat of the same item with a
    different raw ID is kept"""
    seen, out = set(), []
    for r in records:
        if r["raw_id"] in seen:
            continue
        seen.add(r["raw_id"])
        out.append(r)
    return out


def selftest():
    ok, fails = 0, []

    def chk(c, n):
        nonlocal ok
        ok += 1 if c else 0
        if not c:
            fails.append(n)
    recs = [{"raw_id": "o1", "item": 5, "skill": "a"}, {"raw_id": "o1", "item": 5, "skill": "b"},
            {"raw_id": "o2", "item": 5, "skill": "a"}]
    out = collapse_skill_records(recs)
    chk(len(out) == 2 and [r["raw_id"] for r in out] == ["o1", "o2"],
        "12.15 two skill records of one raw response count once; a repeat with another raw ID is kept")
    links = [{"role": "test", "scored": 1, "raw_id": "o1", "pred_raw_ids": []},
             {"role": "test", "scored": 1, "raw_id": "o1", "pred_raw_ids": ["o1"]},
             {"role": "fit", "scored": 1, "raw_id": "o9", "pred_raw_ids": []}]
    c = identity_counts(links)
    chk(c["raw_with_several_scored"] == 1 and c["self_feedback"] == 1 and not c["source_verified"],
        "12.15 a duplicated raw response and its own answer as a predecessor are counted")
    c = identity_counts([{"role": "test", "scored": 1, "raw_id": "o1", "pred_raw_ids": []},
                         {"role": "fit", "scored": 1, "raw_id": "o2", "pred_raw_ids": []}])
    chk(c["source_verified"], "12.15 clean fold is source-verified")
    return ok, fails


def _rows(path, time_col):
    """rows of a pyKT question-level csv: (fold, uid, responses, times); padding = -1"""
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            yield (r.get("fold", ""), r["uid"], [int(x) for x in r["responses"].split(",")],
                   [int(float(x)) for x in r[time_col].split(",")] if time_col in r and r[time_col] else None)


def build(a):
    """12.15 from the kit: ours_data/assist2009_asof carries asof_time = raw order_id * 1000 position by position
    (ours/as09_asof_map.py, which checks every position against pyKT's data.txt), so each processed position links to
    its raw response. Counts per cut-off, arm and fold on the post-T scored targets of the test file."""
    kit = Path(a.kit)
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # the csv uid is pyKT's index of the raw user_id (keyid2idx.json, written by pyKT's id_mapping)
    uid_idx = json.loads((kit / "pykt-toolkit" / "data" / "assist2009" / "keyid2idx.json").read_text())["uid"]
    raw_mult = defaultdict(Counter)
    with open(a.raw, encoding="ISO-8859-1", newline="") as fh:
        for r in csv.DictReader(fh):
            if all(r.get(k) for k in ("user_id", "problem_id", "skill_id", "correct", "order_id")) and r["user_id"] in uid_idx:
                raw_mult[str(uid_idx[r["user_id"]])][r["order_id"]] += 1
    test = list(_rows(kit / "ours_data" / "assist2009_asof" / "test_sequences_quelevel.csv", "asof_time"))
    test_uids = {u for _, u, _, _ in test}
    rows = []
    for q in ("50", "60", "70", "80", "90"):
        gi = json.loads((kit / "pykt-toolkit" / "data" / f"assist2009_gt{q}" / "gt_info.json").read_text())
        T = float(gi["T"])
        scored, unlinked, self_fb = [], 0, 0
        for _, uid, resp, tm in test:
            for t in range(1, len(resp)):
                if resp[t] < 0 or resp[t - 1] < 0 or tm[t] < T:
                    continue
                oid = str(tm[t] // 1000) if tm[t] >= 0 else None
                if oid is None or oid not in raw_mult.get(uid, {}):
                    unlinked += 1
                    continue
                scored.append((uid, oid))
                if any(tm[j] // 1000 == tm[t] // 1000 for j in range(t) if resp[j] >= 0):
                    self_fb += 1
        multi = sum(1 for c in Counter(scored).values() if c > 1)
        skill_dup = sum(1 for u, o in set(scored) if raw_mult[u][o] > 1)
        arms = [("G", f"_gt{q}")] + ([("S", ""), ("R", "_r70"), ("R", "_r70b"), ("R", "_r70c"), ("PG", "_pg70u")] if q == "70" else [])
        held = {(u, o) for u, o in scored}
        for arm, tag in arms:
            src = kit / "ours_data" / "assist2009_asof" / "train_valid_sequences_quelevel.csv" if arm == "S" else \
                kit / "pykt-toolkit" / "data" / f"assist2009{tag}" / "train_valid_sequences_quelevel.csv"
            if not src.exists():
                continue
            with open(src, encoding="utf-8", newline="") as fh:
                hdr = next(csv.reader(fh))
            has_time = "asof_time" in hdr
            fit_rows = list(_rows(src, "asof_time" if has_time else "__none__"))
            for f in range(5):
                over, undet = 0, False
                for fold, uid, resp, tm in fit_rows:
                    if uid not in test_uids:
                        continue                                   # other learners cannot carry a test response
                    if tm is None:
                        undet = True
                        continue
                    over += sum(1 for t in range(len(resp)) if resp[t] >= 0 and (uid, str(tm[t] // 1000)) in held)
                c = {"raw_with_several_scored": multi, "self_feedback": self_fb, "heldout_in_fit_or_valid": over,
                     "unlinked": unlinked, "scored": len(scored), "skill_duplicated_raw_rows": skill_dup}
                bad = multi or self_fb or over or unlinked
                st = "mismatch" if bad else ("not_verifiable" if undet else "pass")
                rows.append({"check": "12.15", "granularity": "fold", "benchmark": "assist2009", "model": "", "arm": arm,
                             "q": q, "fold": str(f), "seed": "", "R_draw": tag.lstrip("_") if arm == "R" else "",
                             "path": f"post-T scored targets, link asof_time // 1000 = raw order_id",
                             "evidence_sha256": hashlib.sha256(Path(a.raw).read_bytes()).hexdigest()[:64],
                             "check_script_sha256": sha, "status": st,
                             "reason": "" if st == "pass" else "; ".join(f"{k} {v}" for k, v in c.items())
                             + ("; fit rows of test learners carry no raw id" if undet and not bad else "")})
        print(f"q={q}: scored {len(scored)}, unlinked {unlinked}, duplicated raw responses {multi}, self-feedback {self_fb}, "
              f"raw responses with several skill rows {skill_dup}")
    SC.write_c12_rows(rows, a.out)
    print(f"{len(rows)} rows written")


def missing(a):
    """no linkage table: one path row, not verifiable, naming the raw release and its SHA-256 if present"""
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    raw = Path(a.raw) if a.raw else None
    ev = hashlib.sha256(raw.read_bytes()).hexdigest() if raw and raw.exists() else ""
    why = (f"raw release {raw.name} present (SHA-256 {ev}) but no table links processed positions to raw response IDs"
           if ev else "raw Skill Builder release not found") + "; source-verified version not formed"
    SC.write_c12_rows([{"check": "12.15", "granularity": "path", "benchmark": "assist2009", "model": "", "arm": "", "q": "",
                        "fold": "", "seed": "", "R_draw": "", "path": "raw-response linkage", "evidence_sha256": ev,
                        "check_script_sha256": sha, "status": "not_verifiable", "reason": why}], a.out)
    print(why)


def real(a):
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    by = defaultdict(list)
    with open(a.links, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r["scored"] = int(r["scored"])
            r["pred_raw_ids"] = [x for x in r["pred_raw_ids"].split(",") if x]
            by[(r["arm"], r["fold"])].append(r)
    rows = []
    for (arm, fold), links in sorted(by.items()):
        c = identity_counts(links)
        rows.append({"check": "12.15", "granularity": "fold", "benchmark": "assist2009", "model": "", "arm": arm, "q": "70",
                     "fold": fold, "seed": "", "R_draw": "", "path": "", "evidence_sha256": hashlib.sha256(
                         Path(a.links).read_bytes()).hexdigest(), "check_script_sha256": sha,
                     "status": "pass" if c["source_verified"] else "mismatch",
                     "reason": "" if c["source_verified"] else "; ".join(f"{k} {v}" for k, v in c.items() if k != "source_verified")})
    SC.write_c12_rows(rows, a.out)
    print(f"{len(rows)} rows written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--links")
    ap.add_argument("--raw", default="")
    ap.add_argument("--kit", default="")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        o, f = selftest()
        print(f"c12_as09_identity: {o} passed, {len(f)} failed {f}")
        sys.exit(1 if f else 0)
    if a.kit:
        build(a)
    elif a.links:
        real(a)
    else:
        missing(a)
