"""Section 12.12 of Addendum v2.2 (l.819): held-out targets of the pre-T control. Owner: package A (item E12).

The arms of the pre-T control are S-G and R-G (rule 17). With keys traceable across arms to the same raw response, no
target called held out may have entered the training or early-stopping records of the corresponding fit. A pre-T
response already used by PG cannot be a held-out target; a truly held-out post-T response of the same learner can
still be scored.

python -I checks/c12_pret_holdout.py --selftest
python -I checks/c12_pret_holdout.py --kit <kit> --ds <benchmark> --q 70 --out registration/c12/12.12.tsv
  (split metadata only: the uid columns of the test file and of each arm's train_valid file)
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import v24_schema as SC   # noqa: E402

CONTROL_ARMS = ("S", "G", "R")       # rule 17 / section 12.12: S-G and R-G only


def heldout_status(target_keys, fit_keys):
    """targets (raw response IDs) called held out against the raw responses a fit consumed for fitting or early
    stopping: pass if disjoint, mismatch otherwise (with the overlapping keys)"""
    bad = sorted(set(target_keys) & set(fit_keys))
    return ("pass", []) if not bad else ("mismatch", bad)


def control_targets(test_events, T, arm, pg_used=()):
    """pre-T targets of the control for one arm: the test learners' pre-T responses; under PG those that PG used are
    not held out (they are dropped and listed)"""
    pre = [k for k, t in test_events if t < T]
    if arm == "PG":
        return [k for k in pre if k not in set(pg_used)], [k for k in pre if k in set(pg_used)]
    return pre, []


def selftest():
    ok, fails = 0, []

    def chk(c, n):
        nonlocal ok
        ok += 1 if c else 0
        if not c:
            fails.append(n)
    ev = [("u1:r1", 5), ("u1:r2", 15)]                 # T = 10: r1 pre-T, r2 post-T, same learner
    pg_fit = ["u1:r1", "u9:r3"]
    tg, dropped = control_targets(ev, 10, "PG", pg_used=pg_fit)
    chk(tg == [] and dropped == ["u1:r1"], "12.12 a pre-T response used by PG is not a held-out target")
    chk(heldout_status(["u1:r1"], pg_fit)[0] == "mismatch", "12.12 calling it held out is detected")
    chk(heldout_status(["u1:r2"], pg_fit)[0] == "pass", "12.12 the post-T response of the same learner can be scored")
    chk(heldout_status(control_targets(ev, 10, "G")[0], ["u9:r3"])[0] == "pass", "12.12 G fit disjoint from the targets")
    chk(set(CONTROL_ARMS) == {"S", "G", "R"}, "12.12 control arms S, G, R (S-G and R-G)")
    return ok, fails


def uids(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return {r["uid"] for r in csv.DictReader(fh)}


def real(a):
    rows = []
    for ds in a.ds.split(","):
        rows += real_one(a, ds)
    SC.write_c12_rows(rows, a.out)
    print(f"{len(rows)} rows written")


def real_one(a, ds):
    kit = Path(a.kit)
    test = uids(kit / "ours_data" / ds / "test_sequences_quelevel.csv")
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = []
    for arm, tags in (("S", [""]), ("G", [f"_gt{a.q}"]), ("R", [f"_r{a.q}", f"_r{a.q}b", f"_r{a.q}c"])):
        for tag in tags:
            p = kit / "pykt-toolkit" / "data" / f"{ds}{tag}" / "train_valid_sequences_quelevel.csv"
            base = {"check": "12.12", "granularity": "path", "benchmark": ds, "model": "", "arm": arm, "q": a.q,
                    "fold": "", "seed": "", "R_draw": tag.lstrip("_") if arm == "R" else "", "evidence_sha256": "",
                    "check_script_sha256": sha, "path": f"{ds}{tag} train_valid"}
            if not p.exists():
                rows.append({**base, "status": "not_applicable", "reason": "arm not built for this benchmark"})
                continue
            st, bad = heldout_status(test, uids(p))
            rows.append({**base, "status": st, "reason": "" if st == "pass" else f"{len(bad)} test learners in the fit rows"})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--kit")
    ap.add_argument("--ds")
    ap.add_argument("--q", default="70")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        o, f = selftest()
        print(f"c12_pret_holdout: {o} passed, {len(f)} failed {f}")
        sys.exit(1 if f else 0)
    real(a)
