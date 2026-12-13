"""Fixtures of the scripts of Addendum v2.4a and v2.4a-2: expected_keys.py (D01), write_attest.py (D02), read_chosen.py (D05),
c12_bestlr.py (E10) and freeze_time.py (D08). Synthetic files only, written to a temporary folder that is removed at the
end. With --bestlr-src DIR (the folder holding kt25_bestlrplus.py and the modules it imports) the E10 fixtures also run,
on the given source and on mutated copies of it, and so do the fixtures of models/kt25_bestlrplus_fix.py (v2.4a-2).
Version of Addendum v2.4a-2: the Best-LR+ tag follows TS_SHIFT as the cluster copy reads it (unset = _ts0); new
fixtures for kt25_bestlrplus_fix.py and for the corrections g1 and g2 of freeze_time.py.

python -I test_v24a_fixtures.py [--bestlr-src DIR] [--keep]
"""
import argparse
import contextlib
import csv
import datetime as dt
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expected_keys as EK  # noqa: E402
import freeze_time as FT  # noqa: E402
import read_chosen as RC  # noqa: E402
import write_attest as WA  # noqa: E402

ET = ZoneInfo("America/New_York")
RESULTS = []


def check(section, name, cond, detail=""):
    RESULTS.append((section, name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  [{section}] {name}" + (f"  ({detail})" if detail and not cond else ""), flush=True)


def epoch(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=ET).timestamp()


def set_mtime(p, s):
    t = epoch(s); os.utime(p, (t, t))


# ------------------------------------------------------------------ synthetic split files
def write_csv(path, rows, time_col="timestamps"):
    """rows: [(fold, uid, q[], r[], t[], s[])]; padded to the longest row with -1"""
    path.parent.mkdir(parents=True, exist_ok=True)
    Lmax = max(len(r[2]) for r in rows)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["fold", "uid", "questions", "concepts", "responses"] + ([time_col] if time_col else []) + ["selectmasks"])
        for fold, uid, q, r, t, s in rows:
            pad = Lmax - len(q)
            f = lambda x: ",".join(str(v) for v in list(x) + [-1] * pad)
            w.writerow([fold, uid, f(q), f([v % 3 if v >= 0 else -1 for v in q]), f(r)] + ([f(t)] if time_col else []) + [f(s)])


def rand_rows(rng, n, fold_of, T, L=(4, 12)):
    rows = []
    for i in range(n):
        m = int(rng.integers(*L))
        q = rng.integers(0, 9, m).tolist(); r = rng.integers(0, 2, m).tolist()
        t0 = T - 5 * 86400000 + int(rng.integers(0, 8 * 86400000))
        t = sorted(t0 + int(x) for x in rng.integers(0, 6 * 86400000, m))
        s = [1] * m
        rows.append((fold_of(i), f"u{i}", q, r, t, s))
    return rows


def brute_keys(rows, fold_sel):
    """independent recomputation: (row index among the selected rows, position, label)"""
    out = []
    sel = [r for r in rows if fold_sel(r[0])]
    for i, (_f, _u, q, r, t, s) in enumerate(sel):
        for p in range(1, len(r)):
            if r[p - 1] != -1 and r[p] != -1 and s[p] != -1:
                out.append((i, p, r[p]))
    return out


# ------------------------------------------------------------------ D01
def test_d01(tmp):
    S = "D01"
    rng = np.random.default_rng(1)
    T = 1_600_000_000_000
    test_rows = rand_rows(rng, 30, lambda i: -1, T)
    test_rows[3] = (-1, "u3", [1, 2, 3, 4, 5], [1, -1, 0, 1, 1], [T - 9, T - 8, T + 1, T + 2, T + 3], [1, 1, 1, -1, 1])
    p = tmp / "d01" / "test_sequences_quelevel.csv"; write_csv(p, test_rows)
    e = EK.expected_keys(p, "test")
    bk = brute_keys(test_rows, lambda f: f == -1)
    check(S, "expected keys equal an independent recomputation (t >= 1, r[t-1], r[t], s[t] != -1)",
          list(zip(e["row"].tolist(), e["pos"].tolist(), e["label"].tolist())) == bk)
    check(S, "count of the 'all' domain equals the number of keys", EK.expected_count(p, "test") == len(bk))
    n_post = EK.expected_count(p, "test", domain="post_T", T=T); n_pre = EK.expected_count(p, "test", domain="pre_T", T=T)
    check(S, "post_T + pre_T = all", n_post + n_pre == len(bk))
    wk = EK.expected_keys(p, "test", domain="week1", T=T)
    check(S, "week1 keys lie in [T, T + 7 days)", bool(((wk["time"] >= T) & (wk["time"] < T + 7 * 86400000)).all())
          and len(wk["row"]) == sum(1 for i, pp, _y in bk if T <= test_rows[i][4][pp] < T + 7 * 86400000))
    tv_rows = rand_rows(rng, 25, lambda i: i % 5, T)
    pv = tmp / "d01" / "train_valid_sequences_quelevel.csv"; write_csv(pv, tv_rows)
    ev = EK.expected_keys(pv, "valid", fold=2)
    check(S, "validation keys: rows of the validation fold, indexed in file order",
          list(zip(ev["row"].tolist(), ev["pos"].tolist(), ev["label"].tolist())) == brute_keys(tv_rows, lambda f: f == 2))
    bad = list(test_rows); bad[0] = (0,) + bad[0][1:]
    pb = tmp / "d01b" / "test_sequences_quelevel.csv"; write_csv(pb, bad)
    try:
        EK.expected_keys(pb, "test"); raised = False
    except ValueError:
        raised = True
    check(S, "a test file with a row outside fold -1 is refused (row indexes would differ between writers)", raised)
    # comparison (also the rule of blind_keys.py)
    ok = EK.compare_keys(e["row"], e["pos"], e["label"], e)
    check(S, "the expected keys themselves pass the comparison", ok["pass"])
    r2, p2, y2 = e["row"].copy(), e["pos"].copy(), e["label"].copy()
    r2[5], p2[5], y2[5] = r2[6], p2[6], y2[6]      # one key missing, another duplicated (same label): same length
    c = EK.compare_keys(r2, p2, y2, e)
    check(S, "a missing key plus a duplicated key with the same label fails, though the count is unchanged",
          (not c["pass"]) and c["duplicated_keys"] == 1 and c["missing"] == 1 and c["n_observed"] == c["n_expected"])
    y3 = e["label"].copy(); y3[0] = 1 - y3[0]
    check(S, "a label that differs from the test file fails", not EK.compare_keys(e["row"], e["pos"], y3, e)["pass"])
    # unscored post-T interactions (the 51,903 / 51,668 / 235 rule of section 1.3(b))
    us_rows = [(-1, "a", [1, 2, 3], [1, 0, 1], [T + 1, T + 2, T + 3], [1, 1, 1]),
               (-1, "b", [4, 5], [0, 1], [T + 5, T + 6], [1, 1]),
               (-1, "c", [6, 7, 8], [1, 1, 0], [T - 5, T + 1, T + 2], [1, 1, 1])]
    pu = tmp / "d01u" / "test_sequences_quelevel.csv"; write_csv(pu, us_rows)
    n_i, n_s, lst = EK.unscored_post_T(pu, T)
    check(S, "post-T interactions 7 = scored 5 + not scored 2, both row starts",
          (n_i, n_s, len(lst)) == (7, 5, 2) and all(x["reason"].startswith("row start") for x in lst))
    us_rows[1] = (-1, "b", [4, 5], [0, 1], [T + 5, T + 6], [1, -1])
    write_csv(pu, us_rows)
    n_i, n_s, lst = EK.unscored_post_T(pu, T)
    check(S, "a not-scored key that is not a row start is reported with its reason",
          sorted(x["reason"] for x in lst) == ["row start (t = 0): input-only first position"] * 2 + ["selectmask -1"])
    dc = EK.domaincheck(p, "test")
    check(S, "domaincheck: an inner -1 response makes the Best-LR+ rule (stop at the first -1) and the declared domain differ",
          dc["positions_that_differ"] == 1 and dc["rows_with_inner_-1_response"] == 1 and dc["rows"] == 30)
    good = [r for i, r in enumerate(test_rows) if i != 3]
    pg = tmp / "d01g" / "test_sequences_quelevel.csv"; write_csv(pg, good)
    dg = EK.domaincheck(pg, "test")
    check(S, "domaincheck: on well-formed rows the two definitions select the same keys", dg["positions_that_differ"] == 0)
    inner = list(good); inner[0] = (-1, "x", [1, 2, 3, 4], [1, -1, 1, 1], [1, 2, 3, 4], [1, 1, 1, 1])
    pi = tmp / "d01i" / "test_sequences_quelevel.csv"; write_csv(pi, inner)
    di = EK.domaincheck(pi, "test")
    check(S, "domaincheck: an inner -1 response is flagged", di["rows_with_inner_-1_response"] == 1 and di["positions_that_differ"] > 0)


# ------------------------------------------------------------------ D02
FAKE_WRITER = r'''
import os, sys, json, numpy as np
from pathlib import Path
a = sys.argv[1:]
repo, ds, model, fold = a[0], a[1], a[2], int(a[3])
out = a[a.index("--out") + 1]; tag = a[a.index("--tag") + 1] if "--tag" in a else ""
mode = os.environ.get("FAKE_MODE", "ok")
Path(os.environ["FAKE_MARK"]).write_text("ran")
if mode == "fail_rc":
    sys.exit(1)
os.chdir(Path(repo).resolve() / "examples")
dc = json.load(open(Path("..") / "configs" / "data_config.json"))[ds]
dp = Path(dc["dpath"])
import csv as _csv
def keys(fn, sel):
    out_ = []
    rows = [r for r in _csv.DictReader(open(dp / fn)) if sel(int(r["fold"]))]
    for i, r in enumerate(rows):
        rr = [int(x) for x in r["responses"].split(",")]; ss = [int(x) for x in r["selectmasks"].split(",")]
        for p in range(1, len(rr)):
            if rr[p-1] != -1 and rr[p] != -1 and ss[p] != -1:
                out_.append((i, p, rr[p]))
    return out_
pdir = Path(out) / "plugin_pred"; pdir.mkdir(parents=True, exist_ok=True)
if mode == "nowrite":
    sys.exit(0)
for split, fn, sel in (("valid", dc["train_valid_file_quelevel"], lambda f: f == fold), ("test", dc["test_file_quelevel"], lambda f: f == -1)):
    k = keys(fn, sel)
    A = np.array([[r for r, _p, _y in k], [p for _r, p, _y in k], [0.123456789] * len(k), [y for _r, _p, y in k]], dtype=np.float32)
    if split == "test" and mode == "nan":
        A[2, 3] = np.nan
    if split == "test" and mode == "short":
        A = A[:, :-1]
    if split == "test" and mode == "poor":
        A[2] = 1.0 - A[3]
    np.save(pdir / f"{ds}_{model}_none{tag}_{split}_fold{fold}.npy", A)
print("fake training done")
'''


def make_kit(tmp):
    kit = tmp / "kit"
    rng = np.random.default_rng(7)
    T = 1_600_000_000_000
    for ds in ("syn_gt70", "syn_pg70u"):
        write_csv(kit / "pykt-toolkit" / "data" / ds / "test_sequences_quelevel.csv", rand_rows(rng, 20, lambda i: -1, T))
        write_csv(kit / "pykt-toolkit" / "data" / ds / "train_valid_sequences_quelevel.csv", rand_rows(rng, 40, lambda i: i % 5, T))
        (kit / "ours_data").mkdir(parents=True, exist_ok=True)
    (kit / "pykt-toolkit" / "examples").mkdir(parents=True, exist_ok=True)
    (kit / "pykt-toolkit" / "configs").mkdir(parents=True, exist_ok=True)
    dc = {ds: {"dpath": f"../data/{ds}", "test_file_quelevel": "test_sequences_quelevel.csv",
               "train_valid_file_quelevel": "train_valid_sequences_quelevel.csv",
               "test_window_file_quelevel": "test_sequences_quelevel.csv"} for ds in ("syn_gt70", "syn_pg70u")}
    (kit / "pykt-toolkit" / "configs" / "data_config.json").write_text(json.dumps(dc))
    (kit / "ours").mkdir(exist_ok=True)
    (kit / "ours" / "kt17_more.py").write_text(FAKE_WRITER)
    return kit


def run_wrapper(kit, ledger, fold, mode, extra_env=None, model="dkt", ds="syn_gt70"):
    env = dict(os.environ, FAKE_MODE=mode, FAKE_MARK=str(kit / "mark.txt"))
    env.update(extra_env or {})
    out = kit / "ours_results" / "gt"
    cmd = [sys.executable, "-I", str(HERE / "write_attest.py"), "run", "--kit", str(kit), "--ledger", str(ledger), "--",
           "kt17_more.py", "../pykt-toolkit", ds, model, str(fold), "--prior", "none", "--save_pred", "--out", str(out)]
    r = subprocess.run(cmd, cwd=str(kit / "ours"), env=env, capture_output=True, text=True)
    return r


def ledger_lines(ledger):
    return [json.loads(x) for x in open(ledger)] if Path(ledger).exists() else []


def test_d02(tmp):
    S = "D02"
    kit = make_kit(tmp)
    led = kit / "p1n" / "attest" / "blind_ledger.jsonl"
    r0 = run_wrapper(kit, led, 0, "ok")
    L = ledger_lines(led)
    check(S, "normal run: exit 0, two attestations (valid and test), both pass", r0.returncode == 0 and len(L) == 2 and all(x["pass"] for x in L),
          r0.stdout + r0.stderr)
    tp = kit / "ours_results" / "gt" / "plugin_pred" / "syn_gt70_dkt_none_test_fold0.npy"
    rec = [x for x in L if x["fit"]["kind"] == "test"][0]
    check(S, "the attested SHA-256 is that of the written bytes", rec["sha256"] == WA.sha256_file(tp))
    check(S, "the record holds the check version, the fit identity and the expected count",
          rec["check_version_sha256"] == WA.CHECK_VERSION and rec["fit"]["model"] == "dkt" and rec["fit"]["arm"] == "gt70"
          and rec["fit"]["fold"] == 0 and rec["n_expected"] == rec["n_scores"])
    allowed = {"file", "fit", "check_version_sha256", "expected_keys_sha256", "split_file", "job_id", "task", "host", "n_expected",
               "n_scores", "finite_all", "pass", "sha256", "reason", "size", "mtime_ns", "time"}
    check(S, "the ledger receives nothing but the attestation fields", set(rec) <= allowed)
    check(S, "no score is printed", "0.123456789" not in r0.stdout and "0.12345" not in r0.stdout)
    r1 = run_wrapper(kit, led, 1, "nan")
    L = ledger_lines(led)
    t1 = [x for x in L if x["fit"]["fold"] == 1 and x["fit"]["kind"] == "test"][0]
    check(S, "fixture 4.2(d): of two folds with the same length, keys, labels and a normal exit, the one with a non-finite value "
             "fails (exit 3)", r1.returncode == 3 and not t1["pass"] and not t1["finite_all"] and t1["n_scores"] == t1["n_expected"])
    r2 = run_wrapper(kit, led, 2, "poor")
    t2 = [x for x in ledger_lines(led) if x["fit"]["fold"] == 2 and x["fit"]["kind"] == "test"][0]
    check(S, "fixture 4.2(d): a structurally valid fold with poor performance passes (no retry)", r2.returncode == 0 and t2["pass"])
    r3 = run_wrapper(kit, led, 3, "short")
    t3 = [x for x in ledger_lines(led) if x["fit"]["fold"] == 3 and x["fit"]["kind"] == "test"][0]
    check(S, "one score fewer than the expected targets fails", r3.returncode == 3 and not t3["pass"] and t3["n_scores"] == t3["n_expected"] - 1)
    n_before = len(ledger_lines(led))
    r4 = run_wrapper(kit, led, 4, "fail_rc")
    check(S, "a command that exits non-zero keeps its exit code and is not attested", r4.returncode == 1 and len(ledger_lines(led)) == n_before)
    r5 = run_wrapper(kit, led, 0, "nowrite")
    L5 = ledger_lines(led)[n_before:]
    check(S, "a file left from an earlier run (not rewritten) fails", r5.returncode == 3 and all((not x["pass"]) and x["reason"] == "not rewritten by this run" for x in L5))
    # attest CLI and the dry run of the outputs of a Best-LR+ command
    rc = WA.main(["attest", "--kit", str(kit), "--ledger", str(led), "--pred", str(tp), "--csv",
                  str(kit / "pykt-toolkit" / "data" / "syn_gt70" / "test_sequences_quelevel.csv"), "--kind", "test", "--fit", "{}"])
    check(S, "attest on one file: passes on a valid file", rc == 0)
    os.environ["TS_SHIFT"] = "3"
    outs = WA.fit_outputs(["kt25_bestlrplus.py", "../ours_data", "nips_task34_pg70u", "--folds", "2", "--kinds", "test", "--out",
                           "../ours_results/gt_bestlr"], kit / "ours")
    outs_fix = WA.fit_outputs(["kt25_bestlrplus_fix.py", "../ours_data", "nips_task34_pg70u", "--folds", "2", "--kinds", "test",
                               "--fix_setting", "eedi", "--fix_C", "10", "--out", "../ours_results/p1x/refit132"], kit / "ours")
    del os.environ["TS_SHIFT"]
    outs_unset = WA.fit_outputs(["kt25_bestlrplus.py", "../ours_data", "nips_task34", "--folds", "1", "--kinds", "test", "--out", "x"], kit / "ours")
    os.environ["NO_TS"] = "1"; os.environ["TS_SHIFT"] = "3"
    outs_nots = WA.fit_outputs(["kt25_bestlrplus.py", "../ours_data", "nips_task34", "--folds", "1", "--kinds", "test", "--out", "x"], kit / "ours")
    del os.environ["NO_TS"]; del os.environ["TS_SHIFT"]
    check(S, "v2.4a-2: with TS_SHIFT unset the cluster copy writes the _ts0 tag; NO_TS=1 adds _nots",
          all("_ts0_" in Path(o[1]).name for o in outs_unset) and all("bestlrplus_nots_" in Path(o[1]).name for o in outs_nots))
    check(S, "v2.4a-2: the refit script writes the same names under its own output folder",
          sorted(Path(o[1]).name for o in outs_fix) == sorted(Path(o[1]).name for o in outs)
          and all("p1x/refit132" in Path(o[1]).as_posix() for o in outs_fix))
    names = sorted(Path(o[1]).name for o in outs)
    check(S, "Best-LR+ command: valid and test files of fold 2 with the writer's names",
          names == ["nips_task34_pg70u_question_bestlrplus_test_fold2.npy", "nips_task34_pg70u_question_bestlrplus_valid_fold2.npy"])
    os.environ["TS_SHIFT"] = "0"
    outs0 = WA.fit_outputs(["kt25_bestlrplus.py", "../ours_data", "nips_task34", "--folds", "1", "--kinds", "test", "--out", "x"], kit / "ours")
    del os.environ["TS_SHIFT"]
    check(S, "Best-LR+ with TS_SHIFT=0 writes the _ts0 tag", all("_ts0_" in Path(o[1]).name for o in outs0))
    cok = WA.fit_outputs(["kt17_cokt.py", "../pykt-toolkit", "syn_gt70", "3", "--save_pred", "--out", str(kit / "x")], kit / "ours")
    check(S, "CoKT command: names of kt17_cokt.py l.483", sorted(Path(o[1]).name for o in cok) ==
          ["syn_gt70_cokt_none_test_fold3.npy", "syn_gt70_cokt_none_valid_fold3.npy"])
    # after V2_FREEZE: a command that writes under a registered root is refused before it starts
    fr = WA.default_freeze_record(kit); fr.parent.mkdir(parents=True, exist_ok=True); fr.write_text('{"v2_freeze": "2026-12-14T10:00:00-05:00"}')
    (kit / "mark.txt").unlink(missing_ok=True)
    r6 = run_wrapper(kit, led, 0, "ok")
    check(S, "after V2_FREEZE a run writing under a registered root is refused (exit 4) and does not start",
          r6.returncode == 4 and not (kit / "mark.txt").exists())
    fr.unlink()
    return kit


# ------------------------------------------------------------------ D05
def write_summary(p, chosen, test_auc, mtime=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    body = {"test": {"auc": test_auc, "acc": test_auc - 0.1, "auc_folds": [test_auc] * len(chosen)}, "folds": sorted(chosen),
            "chosen": {str(f): {"setting": s, "params": [0.8, 0.8, 0.01, 0.028], "C": C, "valid_auc": va, "r_bar": 0.6}
                       for f, (s, C, va) in chosen.items()}}
    p.write_text(json.dumps(body, indent=1))
    if mtime:
        set_mtime(p, mtime)


def run_d05(sealed, kit, log, out):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        RC.main(["--sealed", str(sealed), "--kit", str(kit), "--read-log", str(log), "--out", str(out)])
    return buf.getvalue()


def test_d05(tmp):
    S = "D05"
    kit = tmp / "kit5"; sealed = tmp / "sealed5"; log = tmp / "readlog5.jsonl"
    g = "ours_results/gt_bestlr"
    s_ch = {0: ("elemmath", 1.0, 0.701), 1: ("elemmath", 10.0, 0.702), 2: ("elemmath", 1.0, 0.703), 3: ("ednet", 0.1, 0.704),
            4: ("eedi", 1.0, 0.705)}
    p_ch = {0: ("elemmath", 1.0, 0.711), 1: ("ednet", 1.0, 0.712), 2: ("junyi15", 1.0, 0.713), 3: ("ednet", 10.0, 0.714)}
    SENT = 0.9876543212345
    for f, v in s_ch.items():     # S: frozen v1 summaries, not sealed, written before 2026-12-10 12:00
        write_summary(kit / g / f"nips_task34_question_bestlrplus_summary_f{f}.json", {f: v}, SENT, "2026-12-09 10:00:00")
    for f, v in p_ch.items():     # PG: sealed; fold 4 missing
        write_summary(sealed / g / f"nips_task34_pg70u_question_bestlrplus_summary_f{f}.json", {f: v}, SENT)
    write_summary(sealed / g / "assist2017_pg70u_question_bestlrplus_summary.json", {0: ("eedi", 1.0, 0.5)}, SENT)
    out = tmp / "d05out"
    stdout = run_d05(sealed, kit, log, out)
    res = json.load(open(out / "read_chosen.json"))
    br = {r["fold"]: r for r in res["branch"]}
    check(S, "agreeing fold reuses PG", br[0]["branch"] == "reuse PG" and br[0]["rank_of_S_choice_in_PG_search"] == "1")
    check(S, "fixture 13.2: S selects (A, 10), PG's first stage selects B: (A, 10) is 'not tried' in PG; PG refitted with S's recipe",
          br[1]["branch"] == "refit PG with S's setting and C" and br[1]["rank_of_S_choice_in_PG_search"] == "not tried")
    check(S, "a choice the other arm evaluated but did not select has rank 'unknown'",
          br[1]["rank_of_PG_choice_in_S_search"].startswith("unknown") and br[2]["rank_of_S_choice_in_PG_search"].startswith("unknown")
          and br[3]["rank_of_S_choice_in_PG_search"].startswith("unknown"))
    check(S, "a fold without a PG summary is 'not evaluated'", br[4]["branch"].startswith("not evaluated") and res["evaluated"] is False)
    check(S, "refits listed: folds 1, 2, 3 with S's setting and C",
          [(r["fold"], r["setting"], r["C"]) for r in res["refits_needed"]] == [(1, "elemmath", 10.0), (2, "elemmath", 1.0), (3, "ednet", 0.1)])
    blob = stdout + (out / "read_chosen.json").read_text() + (out / "branch_13_2.tsv").read_text() + log.read_text()
    check(S, "no test field is printed or written (sentinel test AUC and accuracy absent)",
          "0.98765" not in blob and "0.88765" not in blob and "auc_folds" not in blob and '"test"' not in blob)
    check(S, "only the chosen fields are printed (setting, C, validation AUC)", "r_bar" not in stdout and "params" not in stdout
          and "valid_auc 0.712" in stdout)
    check(S, "only the summaries of the 13.2 check are read (the assist2017 summary is not)",
          len(res["files"]) == 9 and not any("assist2017" in f["file"] for f in res["files"]))
    check(S, "the unsealed S summaries of the frozen v1 analysis are read at their original path",
          sum(f["source"] == "original path" for f in res["files"]) == 5)
    L = [json.loads(x) for x in open(log)]
    check(S, "one read-log line per run, with the files and their SHA-256", len(L) == 1 and len(L[0]["files"]) == 9 and L[0]["status"] == "ok")
    for f, v in p_ch.items():     # only the test performance changes
        write_summary(sealed / g / f"nips_task34_pg70u_question_bestlrplus_summary_f{f}.json", {f: v}, 0.5111)
    out2 = tmp / "d05out2"
    run_d05(sealed, kit, log, out2)
    check(S, "changing only synthetic test performance cannot change the branch",
          (out / "branch_13_2.tsv").read_bytes() == (out2 / "branch_13_2.tsv").read_bytes())
    check(S, "a second run appends a second read-log line", len(open(log).read().splitlines()) == 2)
    write_summary(kit / g / "nips_task34_question_bestlrplus_summary_f4.json", {4: s_ch[4]}, SENT, "2026-12-11 10:00:00")
    try:
        run_d05(sealed, kit, log, tmp / "d05out3"); stopped = False
    except SystemExit:
        stopped = True
    L = [json.loads(x) for x in open(log)]
    check(S, "a summary at its original path written after the v1 cutoff stops the run; the attempt is still logged",
          stopped and len(L) == 3 and L[-1]["status"] != "ok")


# ------------------------------------------------------------------ D08
def npy(p, n, fill=0.5, mtime=None, truncate=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    A = np.vstack([np.arange(n), np.ones(n), np.full(n, fill), np.zeros(n)]).astype(np.float32)
    np.save(p, A)
    if truncate:
        b = p.read_bytes(); p.write_bytes(b[:len(b) - 40])
    if mtime:
        set_mtime(p, mtime)


def status(kit, tmp, tag, **kw):
    args = ["status", "--kit", str(kit), "--out", str(tmp / f"st_{tag}")]
    for k, v in kw.items():
        args += ["--" + k.replace("_", "-"), str(v)]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        FT.main(args)
    return json.load(open(tmp / f"st_{tag}" / "freeze_status.json")), list(csv.DictReader(open(tmp / f"st_{tag}" / "freeze_cells.tsv"), delimiter="\t"))


def test_d08(tmp, kit):
    S = "D08"
    pd_ = kit / "ours_results" / "gt" / "plugin_pred"
    shutil.rmtree(kit / "ours_results", ignore_errors=True)
    n = EK.expected_count(kit / "pykt-toolkit" / "data" / "syn_gt70" / "test_sequences_quelevel.csv", "test")
    led = tmp / "ledger8.jsonl"
    nc = tmp / "named8.tsv"
    with open(nc, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["groups", "model", "benchmark", "arm", "fold", "seed", "state", "records"])
        for f in range(5):
            w.writerow(["H3", "akt", "syn", "gt70", f, 0, "completed", "x"])
        for f in range(4):
            w.writerow(["H1", "dkt", "syn", "gt70", f, 0, "completed", "x"])
        w.writerow(["H1", "dkt", "syn", "gt70", 0, 0, "completed", "repeated job"])
    for f in range(5):
        npy(pd_ / f"syn_gt70_akt_none_test_fold{f}.npy", n, mtime="2026-12-12 10:00:00")
    for f in range(4):
        npy(pd_ / f"syn_gt70_dkt_none_test_fold{f}.npy", n, mtime="2026-12-12 11:00:00")
    st, cells = status(kit, tmp, "a", named_cells=nc, ledger=led)
    check(S, "fixture 5.1: five-fold and four-fold cells and one repeated job give nine distinct fold fits",
          st["distinct_fold_fits"] == 9 and st["named_rows_read"] == 10)
    check(S, "fixture 5.1: only the five-fold cell can be complete", st["complete_cells"] == 1 and st["open_cells"] == 1)
    # the fifth fold of dkt is written after the push: without an attestation it is not complete
    f4 = pd_ / "syn_gt70_dkt_none_test_fold4.npy"
    npy(f4, n, mtime="2026-12-14 09:59:00")
    with open(nc, "a", newline="") as fh:
        csv.writer(fh, delimiter="\t", lineterminator="\n").writerow(["H1", "dkt", "syn", "gt70", 4, 0, "completed", "x"])
    st, cells = status(kit, tmp, "b", named_cells=nc, ledger=led)
    dkt = [c for c in cells if c["cell"].startswith("dkt")][0]
    check(S, "a file written after the push without an attestation is not complete", dkt["complete"] == "False"
          and "without a passing write-time attestation" in dkt["open_reasons"])
    WA.append_ledger(led, {"file": WA._rel(f4, kit), "sha256": WA.sha256_file(f4), "pass": True, "n_scores": n, "n_expected": n,
                           "finite_all": True, "time": "2026-12-14T09:59:00-05:00", "fit": {}})
    st, cells = status(kit, tmp, "c", named_cells=nc, ledger=led)
    check(S, "with its attestation every cell is complete, but (a) waits for the checks of 13.2 and 12.10",
          st["open_cells"] == 0 and st["condition_a"]["holds"] is False and st["frozen"] is False)
    d05 = tmp / "d05.json"; d05.write_text(json.dumps({"time": "2026-12-14T09:00:00-05:00", "refits_needed": [], "evaluated": True}))
    e10 = tmp / "e10.json"; e10.write_text(json.dumps({"time": "2026-12-14T09:10:00-05:00", "section_13_4_named_cells": False}))
    cb = tmp / "condb.json"
    cb.write_text(json.dumps({"push_time": "2026-12-13T07:56:55-05:00", "rfc3161_time": "2026-12-14T10:00:00-05:00",
                              "rfc3161_verified": True, "ots_submitted": True, "commit_record_saved": True}))
    st, _ = status(kit, tmp, "d", named_cells=nc, ledger=led, d05=d05, e10=e10, cond_b=cb, now="2026-12-14T10:30:00")
    check(S, "fixture 5.6: last required cell 09:59, first receipt 10:00: V2_FREEZE = 10:00",
          st["frozen"] and st["v2_freeze"] == "2026-12-14T10:00:00-05:00" and st["condition_a"]["time"] == "2026-12-14T09:59:00-05:00")
    st, _ = status(kit, tmp, "d2", named_cells=nc, ledger=led, d05=d05, e10=e10, cond_b=cb, now="2026-12-14T09:59:30")
    check(S, "before the later of (a) and (b) the freeze is not reached", not st["frozen"])
    b = bytearray(f4.read_bytes()); b[-1] ^= 1; f4.write_bytes(bytes(b)); set_mtime(f4, "2026-12-14 09:59:00")
    st, cells = status(kit, tmp, "e", named_cells=nc, ledger=led, d05=d05, e10=e10, cond_b=cb, now="2026-12-14T10:30:00")
    check(S, "bytes changed after the attestation: the fold is not complete", not st["frozen"] and st["open_cells"] == 1)
    npy(f4, n, mtime="2026-12-14 09:59:00")
    WA.append_ledger(led, {"file": WA._rel(f4, kit), "sha256": WA.sha256_file(f4), "pass": True, "time": "2026-12-14T09:59:00-05:00", "fit": {}})
    npy(pd_ / "syn_gt70_akt_none_test_fold2.npy", n - 1, mtime="2026-12-12 10:00:00")
    st, cells = status(kit, tmp, "f", named_cells=nc, ledger=led)
    akt = [c for c in cells if c["cell"].startswith("akt")][0]
    check(S, "a header whose n differs from the expected targets is not complete", akt["complete"] == "False" and "differs from the expected" in akt["open_reasons"])
    npy(pd_ / "syn_gt70_akt_none_test_fold2.npy", n, mtime="2026-12-12 10:00:00", truncate=True)
    st, cells = status(kit, tmp, "g", named_cells=nc, ledger=led)
    check(S, "completion reads the header only: a pre-push file with a damaged data block but a correct header counts "
             "(its values are checked after the manifest hash)", st["complete_cells"] == 2)
    npy(pd_ / "syn_gt70_akt_none_test_fold2.npy", n, mtime="2026-12-12 10:00:00")
    # a task still running that writes a named file
    q = tmp / "wq"; (q / "running" / "pair").mkdir(parents=True, exist_ok=True)
    (q / "running" / "pair" / "0029_p1n_akt_rerun__99").write_text(
        f"NAME=p1n_akt_rerun\nCMD=kt17_more.py ../pykt-toolkit syn_gt70 akt 1 --prior none --save_pred --out {kit / 'ours_results' / 'gt'}\n")
    st, cells = status(kit, tmp, "h", named_cells=nc, ledger=led, queue_root=q)
    check(S, "a running task that writes a named file keeps its cell open", st["open_cells"] == 1)
    shutil.rmtree(q / "running")
    # 13.4 required by 12.10: its fits become named cells
    e10b = tmp / "e10b.json"; e10b.write_text(json.dumps({"time": "2026-12-14T09:10:00-05:00", "section_13_4_named_cells": True}))
    st, _ = status(kit, tmp, "i", named_cells=nc, ledger=led, d05=d05, e10=e10b, cond_b=cb, now="2026-12-14T10:30:00")
    check(S, "if 12.10 calls for section 13.4, its ten fold fits are named and hold the freeze",
          st["distinct_fold_fits"] == 20 and st["open_cells"] == 2 and not st["frozen"])
    d05b = tmp / "d05b.json"
    d05b.write_text(json.dumps({"time": "2026-12-14T09:00:00-05:00", "evaluated": True,
                                "refits_needed": [{"benchmark": "syn", "arm": "gt70", "fold": 1, "setting": "ednet", "C": 1.0}]}))
    st, _ = status(kit, tmp, "j", named_cells=nc, ledger=led, d05=d05b, e10=e10, cond_b=cb, now="2026-12-14T10:30:00")
    check(S, "a PG refit of section 13.2 is a named fold fit and holds the freeze", st["distinct_fold_fits"] == 11 and not st["frozen"])
    fails = tmp / "fails.tsv"
    refit = kit / FT.REFIT_132_DIR / "syn_gt70_question_bestlrplus_test_fold1.npy"
    fails.write_text(f"path\tfailed_runs\tlast_failed\n{refit}\t3\t2026-12-14T10:20:00\n")
    st, cells = status(kit, tmp, "k", named_cells=nc, ledger=led, d05=d05b, e10=e10, cond_b=cb, failures=fails, now="2026-12-14T10:30:00")
    check(S, "a fold that failed its run and two retries resolves its cell as failed (missing); the freeze follows at that time",
          st["frozen"] and st["v2_freeze"] == "2026-12-14T10:20:00-05:00" and any(c["state"].startswith("failed") for c in cells))
    open_cell = tmp / "named8b.tsv"
    shutil.copy(nc, open_cell)
    with open(open_cell, "a", newline="") as fh:
        csv.writer(fh, delimiter="\t", lineterminator="\n").writerow(["H2", "sakt", "syn", "gt70", 0, 0, "queued", "x"])
    st, _ = status(kit, tmp, "l", named_cells=open_cell, ledger=led, d05=d05, e10=e10, cond_b=cb, now="2027-02-01T00:00:00")
    check(S, "at the hard cap V2_FREEZE is the cap even with an open cell", st["frozen"] and st["v2_freeze"] == "2027-01-31T23:59:00-05:00")
    st, _ = status(kit, tmp, "m", named_cells=nc, ledger=led, d05=d05, e10=e10, now="2026-12-15T10:00:00")
    check(S, "without the record of condition (b) there is no freeze", not st["frozen"] and st["condition_b"]["holds"] is False)
    # experiments of Addendum v2.3: resolved through the queue task file; a smoke test without test predictions does not block
    v23 = tmp / "v23.tsv"
    v23.write_text("groups\tmodel\tbenchmark\tarm\tfold\tseed\tstate\trecords\n"
                   "Addendum v2.3 experiment\t\t\t\t\t0\tcompleted\tqueue 0038 p1x_rs_dkt_f0 [done]\n"
                   "Addendum v2.3 experiment\t\t\t\t\t0\tcompleted\tqueue 0037 p1x_mkc_smoke [done]\n")
    (q / "done" / "pair").mkdir(parents=True, exist_ok=True)
    (q / "done" / "pair" / "0038_p1x_rs_dkt_f0__123").write_text(
        f"NAME=p1x_rs_dkt_f0\nCMD=kt17_more.py ../pykt-toolkit syn_pg70u dkt 0 --prior none --save_pred --out {kit / 'ours_results' / 'p1x' / 'rs'}\n")
    (q / "done" / "pair" / "0037_p1x_mkc_smoke__124").write_text(
        "NAME=p1x_mkc_smoke\nCMD=kt17_mkc.py ../pykt-toolkit syn_gt70 dkt 0 --no_test --kc_expand\n")
    st, _ = status(kit, tmp, "n", named_cells=nc, named_v23=v23, queue_root=q, ledger=led, d05=d05, e10=e10, cond_b=cb, now="2026-12-14T10:30:00")
    check(S, "a v2.3 fold fit is resolved from its task command; its missing file holds the freeze; a smoke test does not",
          st["distinct_fold_fits"] == 11 and st["open_cells"] == 1 and st["v23_tasks_without_test_prediction"] == ["p1x_mkc_smoke"])
    xp = kit / "ours_results" / "p1x" / "rs" / "plugin_pred" / "syn_pg70u_dkt_none_test_fold0.npy"
    npy(xp, EK.expected_count(kit / "pykt-toolkit" / "data" / "syn_pg70u" / "test_sequences_quelevel.csv", "test"), mtime="2026-12-12 09:00:00")
    st, _ = status(kit, tmp, "o", named_cells=nc, named_v23=v23, queue_root=q, ledger=led, d05=d05, e10=e10, cond_b=cb,
                   now="2026-12-14T10:30:00", commit_record=WA.default_freeze_record(kit))
    check(S, "with the v2.3 fold fit present the freeze is reached and its record written", st["frozen"] and WA.default_freeze_record(kit).exists())
    # capture (section 5.6)
    vr = tmp / "versions.tsv"; store = tmp / "store"
    s1 = pd_ / "syn_gt70_akt_none_s1_test_fold0.npy"; npy(s1, n, mtime="2026-12-14 09:59:00")
    FT.main(["record", "--kit", str(kit), "--version-record", str(vr), "--store", str(store)])
    A = pd_ / "syn_gt70_akt_none_test_fold0.npy"; sha_A = WA.sha256_file(A)
    npy(A, n, fill=0.25, mtime="2026-12-14 10:05:00")                          # replaced by B at 10:05
    s2 = pd_ / "syn_gt70_akt_none_s2_test_fold0.npy"; npy(s2, n, mtime="2026-12-14 10:05:00")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        FT.main(["capture", "--kit", str(kit), "--freeze-record", str(WA.default_freeze_record(kit)), "--snapshot", str(tmp / "snap1" / "files"),
                 "--version-record", str(vr), "--store", str(store)])
    cap = {r["path"]: r for r in csv.DictReader(open(tmp / "snap1" / "capture_record.tsv"), delimiter="\t")}
    rel = lambda p: WA._rel(p, kit)
    check(S, "fixture 5.6: file A replaced at 10:05 by B enters as A (from the version record)",
          cap[rel(A)]["status"] == "captured" and cap[rel(A)]["sha256"] == sha_A
          and WA.sha256_file(tmp / "snap1" / "files" / rel(A)) == sha_A)
    check(S, "fixture 5.6: an optional seed completed at 09:59 enters", cap[rel(s1)]["status"] == "captured")
    check(S, "fixture 5.6: one completed at 10:05 does not", cap[rel(s2)]["status"].startswith("not entered"))
    later = list(csv.DictReader(open(tmp / "snap1" / "capture_later_versions.tsv"), delimiter="\t"))
    check(S, "the later version of A is listed apart with its cause", any(r["path"] == rel(A) and r["cause"] == "modified after V2_FREEZE" for r in later))
    snapf = tmp / "snap1" / "files" / rel(pd_ / "syn_gt70_akt_none_test_fold1.npy")
    check(S, "the snapshot is read-only", not os.access(snapf, os.W_OK))
    src1 = pd_ / "syn_gt70_akt_none_test_fold1.npy"; before = WA.sha256_file(snapf)
    npy(src1, n, fill=0.9)
    check(S, "fixture 9.3: a source modified in place after the capture leaves the snapshot unchanged", WA.sha256_file(snapf) == before)
    npy(src1, n, mtime="2026-12-12 10:00:00")
    with contextlib.redirect_stdout(io.StringIO()):
        FT.main(["capture", "--kit", str(kit), "--freeze-record", str(WA.default_freeze_record(kit)), "--snapshot", str(tmp / "snap2" / "files")])
    cap2 = {r["path"]: r for r in csv.DictReader(open(tmp / "snap2" / "capture_record.tsv"), delimiter="\t")}
    check(S, "fixture 5.6: without the contemporaneous version record the entry is 'timing to be verified'",
          cap2[rel(A)]["status"] == "timing to be verified")
    # redirect of a later run
    task = tmp / "task_post"
    task.write_text(f"NAME=late\nCMD=kt17_more.py ../pykt-toolkit syn_gt70 akt 0 --prior none --save_pred --out {kit / 'ours_results' / 'gt'}\n")
    with contextlib.redirect_stdout(io.StringIO()):
        FT.main(["redirect", "--kit", str(kit), "--task", str(task)])
    new_out = task.read_text().split("--out ")[1].split()[0]
    check(S, "after V2_FREEZE a task's output is redirected to a new path (section 5.5)",
          Path(new_out) == (kit / FT.POSTFREEZE / "gt").resolve() and not FT.under_registered_root(new_out, kit))
    test_d08_v24a2(tmp, kit, nc, led, d05, e10, cb, q)
    for root in (tmp / "snap1", tmp / "snap2"):
        for dp, dn, fns in os.walk(root):
            os.chmod(dp, stat.S_IRWXU)
            for fn in fns:
                os.chmod(Path(dp, fn), stat.S_IRUSR | stat.S_IWUSR)
    if WA.default_freeze_record(kit).exists():
        os.chmod(WA.default_freeze_record(kit), stat.S_IRUSR | stat.S_IWUSR)


def test_d08_v24a2(tmp, kit, nc, led, d05, e10, cb, q):
    S = "D08-2"
    if WA.default_freeze_record(kit).exists():
        os.chmod(WA.default_freeze_record(kit), stat.S_IRUSR | stat.S_IWUSR); WA.default_freeze_record(kit).unlink()
    n = EK.expected_count(kit / "pykt-toolkit" / "data" / "syn_gt70" / "test_sequences_quelevel.csv", "test")
    for f in range(5):     # every named file as it was before the capture fixtures
        npy(kit / "ours_results" / "gt" / "plugin_pred" / f"syn_gt70_akt_none_test_fold{f}.npy", n, mtime="2026-12-12 10:00:00")
    # (g1) four refitted folds; fold 0 reuses the original PG file
    (kit / "ours_data" / "syn_gt70").mkdir(parents=True, exist_ok=True)
    shutil.copy(kit / "pykt-toolkit" / "data" / "syn_gt70" / "test_sequences_quelevel.csv", kit / "ours_data" / "syn_gt70")
    d05r = tmp / "d05r.json"
    d05r.write_text(json.dumps({"time": "2026-12-14T09:00:00-05:00", "evaluated": True, "refits_needed": [
        {"benchmark": "syn", "arm": "gt70", "fold": f, "setting": "eedi", "C": 1.0} for f in (1, 2, 3, 4)]}))
    for f in (1, 2, 3):
        p = kit / FT.REFIT_132_DIR / f"syn_gt70_question_bestlrplus_test_fold{f}.npy"
        npy(p, n, mtime="2026-12-14 09:40:00")
        WA.append_ledger(led, {"file": WA._rel(p, kit), "sha256": WA.sha256_file(p), "pass": True, "time": "2026-12-14T09:40:00-05:00", "fit": {}})
    st, cells = status(kit, tmp, "g1a", named_cells=nc, ledger=led, d05=d05r, e10=e10, cond_b=cb, now="2026-12-14T11:00:00")
    rc = [c for c in cells if "refit 13.2" in c["cell"]][0]
    check(S, "(g1) a 13.2 cell with three of its four refitted folds is open", rc["complete"] == "False" and not st["frozen"])
    p4 = kit / FT.REFIT_132_DIR / "syn_gt70_question_bestlrplus_test_fold4.npy"
    npy(p4, n, mtime="2026-12-14 10:15:00")
    WA.append_ledger(led, {"file": WA._rel(p4, kit), "sha256": WA.sha256_file(p4), "pass": True, "time": "2026-12-14T10:15:00-05:00", "fit": {}})
    st, cells = status(kit, tmp, "g1b", named_cells=nc, ledger=led, d05=d05r, e10=e10, cond_b=cb, now="2026-12-14T11:00:00")
    rc = [c for c in cells if "refit 13.2" in c["cell"]][0]
    check(S, "(g1) with its four refitted folds attested the 13.2 cell is complete without a refit of fold 0",
          rc["complete"] == "True" and rc["distinct_folds"] == "4" and st["frozen"] and st["v2_freeze"] == "2026-12-14T10:15:00-05:00")
    # (g2) second-stage templates of X6 and X8
    dc = json.load(open(kit / "pykt-toolkit" / "configs" / "data_config.json"))
    for ds in ("nips_task34", "nips_task34_gt70", "nips_task34_pg70u"):
        dc[ds] = dict(dc["syn_gt70"])
    (kit / "pykt-toolkit" / "configs" / "data_config.json").write_text(json.dumps(dc))
    q2 = tmp / "wq2"; dd = q2 / "done" / "pair"; dd.mkdir(parents=True, exist_ok=True)
    out = kit / "ours_results" / "p1x"

    def task(name, cmd, jid):
        (dd / f"0037_{name}__{jid}").write_text(f"NAME={name}\nCMD={cmd}\n")
    jid = 500
    rows = ["groups\tmodel\tbenchmark\tarm\tfold\tseed\tstate\trecords"]
    for arm in ("", "pg70u_"):
        for m in ("qdkt", "qdktb"):
            ds = "nips_task34" + ("_pg70u" if arm else "")
            for c in (1, 2):              # stage 1, listed by name
                nm = f"p1x_tuneq_nips_task34_{arm}{m}_c{c}_f0"; jid += 1
                task(nm, f"kt17_tune_q.py ../pykt-toolkit {ds} {m} 0 --prior none --save_pred --tag _c{c} --out {out}/tuneq", jid)
                rows.append(f"Addendum v2.3 experiment\t\t\t\t\t0\tcompleted\tqueue 0037 {nm} [done]")
            rows.append(f"Addendum v2.3 experiment\t\t\t\t\t0\tstaging_r1\tqueue 0037 p1x_tuneq_nips_task34_{arm}{m}_@C@_f@F@ [staging_r1]")
            for f in (1, 2, 3, 4):      # stage 2
                jid += 1
                task(f"p1x_tuneq_nips_task34_{arm}{m}_c2_f{f}", f"kt17_tune_q.py ../pykt-toolkit {ds} {m} {f} --prior none --save_pred --tag _c2 --out {out}/tuneq", jid)
    for arm, folds in (("", (1, 2, 3, 4)), ("gt70_", range(5)), ("pg70u_", range(5))):
        ds = "nips_task34" + ("_" + arm[:-1] if arm else "")
        nm = f"p1x_tunesp_nips_task34_{arm}sparsekt_t1_f0"
        if not arm:
            jid += 1
            task(nm, f"kt17_tune.py ../pykt-toolkit {ds} sparsekt 0 --prior none --save_pred --tag _t1 --out {out}/tunesp", jid)
            rows.append(f"Addendum v2.3 experiment\tsparsekt\tnips_task34\t\t0\t0\tcompleted\tqueue 0037 {nm} [done]")
        rows.append(f"Addendum v2.3 experiment\tsparsekt\t{ds}\t\t@F@\t0\tstaging_r1\tqueue 0037 p1x_tunesp_nips_task34_{arm}sparsekt_@T@_f@F@ [staging_r1]")
        for f in folds:
            jid += 1
            task(f"p1x_tunesp_nips_task34_{arm}sparsekt_t3_f{f}", f"kt17_tune.py ../pykt-toolkit {ds} sparsekt {f} --prior none --save_pred --tag _t3 --out {out}/tunesp", jid)
    v23t = tmp / "v23t.tsv"; v23t.write_text("\n".join(rows) + "\n")
    st, _ = status(kit, tmp, "g2a", named_v23=v23t, queue_root=q2, ledger=led)
    check(S, "(g2) the templates expand to 16 X6 and 14 X8 second-stage tasks; with the 9 listed tasks, 39 fold fits, none unresolved",
          st["distinct_fold_fits"] == 39 and not st["unresolved_v23_tasks"])
    check(S, "(g2) tasks listed by name are not counted again by a template", st["named_rows_read"] == 16)
    victim = sorted(dd.glob("0037_p1x_tunesp_nips_task34_gt70_sparsekt_t3_f4__*"))[0]; victim.unlink()
    try:
        status(kit, tmp, "g2b", named_v23=v23t, queue_root=q2, ledger=led); stopped = False
    except SystemExit:
        stopped = True
    check(S, "(g2) one second-stage task missing from the queue: the expansion gives 13, not 14, and the run stops", stopped)
    task("p1x_tunesp_nips_task34_gt70_sparsekt_t3_f4", "kt17_tune.py ../pykt-toolkit nips_task34_gt70 sparsekt 4 --save_pred --out x", 999)
    task("p1x_tuneq_nips_task34_qdkt_c5_f1", "kt17_tune_q.py ../pykt-toolkit nips_task34 qdkt 1 --save_pred --out x", 998)
    try:
        status(kit, tmp, "g2c", named_v23=v23t, queue_root=q2, ledger=led); stopped = False
    except SystemExit:
        stopped = True
    check(S, "(g2) an extra second-stage task (17 for X6) also stops the run", stopped)


# ------------------------------------------------------------------ kt25_bestlrplus_fix.py (v2.4a-2)
def test_fix(tmp, src):
    S = "FIX"
    import c12_bestlr as E
    fix = HERE.parent / "models" / "kt25_bestlrplus_fix.py"
    R = E.Runner(src, tmp / "fixw")
    (R.src / "kt25_bestlrplus_fix.py").write_bytes(fix.read_bytes())
    train, test, T, _key = E.nips_like(5)
    d = tmp / "fixdata"
    E.write_split(d / "syn" / "train_valid_sequences_quelevel.csv", E.arm_rows(train, test, T, "PG"))
    E.write_split(d / "syn" / "test_sequences_quelevel.csv", test)
    env = dict(os.environ, TS_SHIFT="3", NUMBA_CACHE_DIR=str(tmp / "fixw" / "numba"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def run(script, folds, extra, outd):
        outd.mkdir(parents=True)
        r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(R.src / script), str(d), "syn", "--folds", *map(str, folds),
                            "--kinds", "test", "--out", str(outd)] + extra, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        return {p.name: p.read_bytes() for p in sorted(outd.iterdir())}
    for folds in ((0, 1, 2, 3, 4), (2,)):
        a = run("kt25_bestlrplus.py", folds, [], tmp / f"fx_orig_{len(folds)}")
        b = run("kt25_bestlrplus_fix.py", folds, [], tmp / f"fx_new_{len(folds)}")
        check(S, f"without the switch every output is byte-identical to 027f079e (folds {folds}: {len(a)} files)",
              a == b and len(a) == 2 * len(folds) + 1)
    orig = json.loads(a["syn_question_bestlrplus_summary_f2.json"])["chosen"]["2"]
    other = ("ednet" if orig["setting"] != "ednet" else "eedi", 10.0 if orig["C"] != 10.0 else 0.1)
    c = run("kt25_bestlrplus_fix.py", (2,), ["--fix_setting", other[0], "--fix_C", str(other[1])], tmp / "fx_fixed")
    ch = json.loads(c["syn_question_bestlrplus_summary_f2.json"])["chosen"]["2"]
    check(S, "with the switch the recipe is the given (setting, C), marked fixed", (ch["setting"], ch["C"], ch.get("fixed")) == (other[0], other[1], True))
    check(S, "with the switch the same file names are written", sorted(c) == sorted(a))
    same = run("kt25_bestlrplus_fix.py", (2,), ["--fix_setting", orig["setting"], "--fix_C", str(orig["C"])], tmp / "fx_same")
    check(S, "fixing the recipe the search selected gives byte-identical predictions",
          same["syn_question_bestlrplus_test_fold2.npy"] == a["syn_question_bestlrplus_test_fold2.npy"]
          and same["syn_question_bestlrplus_valid_fold2.npy"] == a["syn_question_bestlrplus_valid_fold2.npy"])
    r = subprocess.run([sys.executable, "-I", str(R.src / "kt25_bestlrplus_fix.py"), str(d), "syn", "--fix_setting", "eedi"],
                       env=env, capture_output=True, text=True)
    r2 = subprocess.run([sys.executable, "-I", str(R.src / "kt25_bestlrplus_fix.py"), str(d), "syn", "--fix_setting", "eedi", "--fix_C", "3"],
                        env=env, capture_output=True, text=True)
    check(S, "a setting without C, or a C outside the grid, is refused", r.returncode != 0 and r2.returncode != 0)


# ------------------------------------------------------------------ E10
MUTANTS = {
    "raw time": ("kt8_rich.py", 'if mode in ("2", "3"):', "if False:", "A"),
    "prior from the whole history": ("kt25_bestlrplus.py", "rbar = float(np.mean(np.concatenate([r[4][r[4] >= 0] for r in tr])))",
                                     "rbar = float(np.mean(np.concatenate([r[4][r[4] >= 0] for r in tr + [x for v in te.values() for x in v[0]]])))", "B"),
    "learner-dependent input": ("kt1_gbdt.py", '        L = len(rs)\n',
                                '        L = len(rs)\n        qs = np.where(qs >= 0, qs + (sum(map(ord, str(row["uid"]))) % 2), qs)\n', "C"),
}


def run_e10(src, tmp, tag, parts, headers=()):
    import c12_bestlr as E
    out = tmp / f"e10_{tag}"
    args = ["--src", str(src), "--clock-evidence", str(HERE.parent / "registration" / "clock_evidence.tsv"), "--work", str(tmp / f"e10w_{tag}"),
            "--out", str(out), "--parts", parts]
    for h in headers:
        args += ["--as09-header", str(h)]
    with contextlib.redirect_stdout(io.StringIO()):
        E.main(args)
    return json.load(open(out / "c12_bestlr_decision.json"))


def test_e10(tmp, src):
    S = "E10"
    hdr = tmp / "as09_header.csv"; hdr.write_text("fold,uid,questions,concepts,responses,selectmasks,asof_time\n1,a,1,1,1,1,1\n")
    d = run_e10(src, tmp, "real", "ABCD", [hdr])
    st = {p["check"] + "|" + p["fit_or_path"]: p["status"] for p in d["parts"]}
    check(S, "registered source: presentation time, prior and learner-ID checks pass on S, G and PG", all(v == "pass" for v in st.values()), str(st))
    check(S, "registered source: 12.10 passes for NeurIPS 2020 tasks 3-4, so section 13.4 adds no named cell",
          d["passes_for_nips34"] is True and d["section_13_4_named_cells"] is False and d["inputs"]["source_is_registered"])
    check(S, "learner-ID rows cover S and PG folds 0-4", sum("learner-ID" in k for k in st) == 10)
    check(S, "ASSISTments 2009 without a timestamps column: ordinal path passes", any("ASSISTments 2009" in k and v == "pass" for k, v in st.items()))
    for name, (fn, old, new, part) in MUTANTS.items():
        m = tmp / f"mut_{part}"
        shutil.copytree(src, m)
        s = (m / fn).read_text()
        assert old in s, (name, fn)
        (m / fn).write_text(s.replace(old, new, 1))
        dm = run_e10(m, tmp, f"mut{part}", part)
        stat_ = [p["status"] for p in dm["parts"]]
        check(S, f"mutant '{name}' is detected by part {part}", stat_ and all(x == "mismatch" for x in stat_), str(stat_))
    hdr2 = tmp / "as09_header_ts.csv"; hdr2.write_text("fold,uid,questions,concepts,responses,timestamps,selectmasks\n")
    dd = run_e10(src, tmp, "as09ts", "D", [hdr2])
    check(S, "ASSISTments 2009 with order ids in a timestamps column: spacing enters, labelled the adapted version",
          dd["parts"][0]["status"] == "mismatch" and "adapted version" in dd["parts"][0]["reason"])
    m = tmp / "mut_A"
    dm = run_e10(m, tmp, "mutsha", "ABC")
    check(S, "any source other than the registered kt25_bestlrplus.py cannot pass: section 13.4 becomes named",
          dm["section_13_4_named_cells"] is True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bestlr-src", default=""); ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="v24a_fx_"))
    try:
        test_d01(tmp)
        kit = test_d02(tmp)
        test_d05(tmp)
        test_d08(tmp, kit)
        if a.bestlr_src:
            test_e10(tmp, Path(a.bestlr_src))
            test_fix(tmp, Path(a.bestlr_src))
        else:
            print("E10 fixtures skipped (no --bestlr-src)")
    finally:
        if not a.keep:
            for dp, dn, fns in os.walk(tmp):
                for x in dn + fns:
                    try:
                        os.chmod(Path(dp, x), stat.S_IRWXU)
                    except OSError:
                        pass
            shutil.rmtree(tmp, ignore_errors=True)
    n_ok = sum(r[2] for r in RESULTS)
    by = {}
    for s, _n, ok in RESULTS:
        by.setdefault(s, [0, 0]); by[s][0] += ok; by[s][1] += 1
    print("summary: " + ", ".join(f"{s} {v[0]}/{v[1]}" for s, v in by.items()) + f"; total {n_ok}/{len(RESULTS)}")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
