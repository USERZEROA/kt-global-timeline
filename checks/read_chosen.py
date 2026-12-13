"""The 'chosen' fields of the Best-LR+ summaries, for the check of section 13.2 only (Addendum v2.2, section 1.3(d)).
Code of Addendum v2.4a.

Section 1.3(d) allows, before the manifest hash, "for the check of section 13.2 only, the chosen field (setting, C,
validation AUC) of each Best-LR+ *_summary.json, read by a committed script that prints that field and nothing else;
each run is recorded in the read log". Section 13.2 concerns NeurIPS 2020 tasks 3-4 at q = 0.7, so the script reads
the summaries of the two arms of that check, S (std) and PG (pg70u), and no other Best-LR+ summary.

What it reads. kt25_bestlrplus.py (l.211, l.254) writes <ds>[_<arm>]_question_bestlrplus_summary.json for a run over
the five folds and ..._summary_f<folds>.json for a run over some folds (scripts/05_train_bestlrplus.sh runs one fold
at a time). The summaries are looked up by these names in the sealed directory, under the relative path they had
before sealing (ours_results/gt_bestlr/, seal_v2_outputs.py apply). A summary of the frozen v1 analysis that was not
sealed (Best-LR+ under S on the main benchmarks, written before 2026-12-10 12:00 US Eastern, section 1.1) is read
at its original path; a summary there that was written later is not read and the run stops. From each file the
script takes the 'chosen' object and, from it, only 'setting', 'C' and 'valid_auc' of each fold; it never accesses
another key of the file, and prints nothing else. It records the SHA-256 of each file it reads.

What it writes. The chosen fields, one line per arm, file and fold; the branch table of section 13.2 (per fold: S's
and PG's choice; if they agree, PG is reused; if not, PG is refitted on that fold with S's setting and C); the rank of
each arm's choice in the other arm's search, where kt25_bestlrplus.py tries the four settings at C = 1 and then
C = 0.1 and 10 on the setting it selects (l.215-238): a choice the other arm never evaluated is "not tried"; a choice
it evaluated but did not select has rank "unknown", because the validation AUCs of the other candidates are not in
the chosen field and no other record may be read before the manifest hash. A fold whose summary is missing, or with
two summaries that disagree, is "not evaluated". Outputs: <out>/branch_13_2.tsv and <out>/read_chosen.json, and one
line appended to the read log (JSON lines; the log is never read by this script).

python -I read_chosen.py --sealed SEALED_ROOT --kit KIT --read-log LOG --out DIR [--benchmark nips_task34]
                         [--s-arm std] [--pg-arm pg70u]
"""
import argparse
import csv
import datetime as dt
import getpass
import hashlib
import json
import re
import socket
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
V1_CUTOFF = dt.datetime(2026, 12, 10, 12, 0, tzinfo=ET).timestamp()     # section 1.1(b)
REL_DIR = "ours_results/gt_bestlr"
SETTINGS = ("elemmath", "ednet", "eedi", "junyi15")                     # kt25_bestlrplus.py l.53-54
C_FIRST, C_SECOND = 1.0, (0.1, 10.0)                                     # kt25_bestlrplus.py l.218, l.232
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def tag_of(bench, arm):
    return f"{bench}{'' if arm == 'std' else '_' + arm}_question_bestlrplus"


def find_summaries(sealed, kit, bench, arm):
    """[(path, source)]: summaries of this arm in the sealed directory; unsealed ones only if written before the v1 cutoff"""
    tag = tag_of(bench, arm)
    rx = re.compile(r"^" + re.escape(tag) + r"_summary(?:_f(\d+))?\.json$")
    found = []
    for root, src in ((Path(sealed) / REL_DIR, "sealed"), (Path(kit) / REL_DIR, "original path")):
        if not root.is_dir():
            continue
        for p in sorted(root.glob(tag + "_summary*.json")):
            if not rx.match(p.name):
                continue
            if src == "original path" and p.stat().st_mtime >= V1_CUTOFF:
                raise SystemExit(f"stop: {p.name} at its original path was written after 2026-12-10 12:00 US Eastern; "
                                 f"a v2 summary must be in the sealed directory. Nothing printed.")
            found.append((p, src))
    return found


def read_chosen_fields(path):
    """{fold: (setting, C, valid_auc)} and the SHA-256 of the bytes; no other key is accessed"""
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    ch = json.loads(raw)["chosen"]
    out = {}
    for f, v in ch.items():
        out[int(f)] = (str(v["setting"]), float(v["C"]), float(v["valid_auc"]))
    del ch, raw
    return out, sha


def tried(choice):
    """candidates that kt25_bestlrplus.py evaluated in an arm whose final choice is `choice`"""
    s, _c = choice
    return {(x, C_FIRST) for x in SETTINGS} | {(s, c) for c in C_SECOND}


def rank_in_other(mine, other):
    if mine == other:
        return "1"
    if mine not in tried(other):
        return "not tried"
    return "unknown (validation AUCs of the other candidates are not in the chosen field; section 1.3(d))"


def branch_table(chosen_s, chosen_pg, folds=(0, 1, 2, 3, 4)):
    rows = []
    for f in folds:
        cs, cp = chosen_s.get(f, []), chosen_pg.get(f, [])
        row = {"fold": f, "S_setting": "", "S_C": "", "PG_setting": "", "PG_C": "", "agree": "",
               "branch": "", "rank_of_S_choice_in_PG_search": "", "rank_of_PG_choice_in_S_search": ""}
        ds = {(s, C) for s, C, _a in cs}; dp = {(s, C) for s, C, _a in cp}
        if not cs or not cp:
            row["branch"] = "not evaluated (summary missing for " + ("S" if not cs else "PG") + ")"
        elif len(ds) > 1 or len(dp) > 1:
            row["branch"] = "not evaluated (summaries of one arm disagree on this fold)"
        else:
            s_ch, p_ch = next(iter(ds)), next(iter(dp))
            row.update({"S_setting": s_ch[0], "S_C": repr(s_ch[1]), "PG_setting": p_ch[0], "PG_C": repr(p_ch[1])})
            row["agree"] = "yes" if s_ch == p_ch else "no"
            row["branch"] = "reuse PG" if s_ch == p_ch else "refit PG with S's setting and C"
            row["rank_of_S_choice_in_PG_search"] = rank_in_other(s_ch, p_ch)
            row["rank_of_PG_choice_in_S_search"] = rank_in_other(p_ch, s_ch)
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed", required=True); ap.add_argument("--kit", required=True)
    ap.add_argument("--read-log", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--benchmark", default="nips_task34"); ap.add_argument("--s-arm", default="std")
    ap.add_argument("--pg-arm", default="pg70u"); ap.add_argument("--reader", default="")
    a = ap.parse_args(argv)
    t0 = dt.datetime.now(tz=ET)
    files, status = [], "error before any file was read"
    chosen = {"S": {}, "PG": {}}
    lines = []
    try:
        for lab, arm in (("S", a.s_arm), ("PG", a.pg_arm)):
            for p, src in find_summaries(a.sealed, a.kit, a.benchmark, arm):
                fields, sha = read_chosen_fields(p)
                files.append({"arm": lab, "file": f"{REL_DIR}/{p.name}", "source": src, "sha256": sha})
                for f in sorted(fields):
                    chosen[lab].setdefault(f, []).append(fields[f])
                    s, C, auc = fields[f]
                    lines.append(f"chosen\t{lab}\t{p.name}\tfold {f}\tsetting {s}\tC {C!r}\tvalid_auc {auc!r}")
        status = "ok"
    finally:
        rec = {"time": t0.isoformat(timespec="seconds"), "end": dt.datetime.now(tz=ET).isoformat(timespec="seconds"),
               "reader": a.reader or f"{getpass.getuser()}@{socket.gethostname()}", "script": "checks/read_chosen.py",
               "script_sha256": SCRIPT_SHA, "run_id": f"read_chosen_{t0.strftime('%Y%m%d_%H%M%S')}",
               "files": files, "status": status,
               "shown": "chosen fields (setting, C, validation AUC) of the files listed; the section 13.2 branch table",
               "purpose": "Addendum v2.2 section 1.3(d), check of section 13.2"}
        Path(a.read_log).parent.mkdir(parents=True, exist_ok=True)
        with open(a.read_log, "a") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
    rows = branch_table(chosen["S"], chosen["PG"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(out / "branch_13_2.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    refits = [{"benchmark": a.benchmark, "arm": a.pg_arm, "fold": r["fold"], "setting": r["S_setting"], "C": float(r["S_C"])}
              for r in rows if r["branch"].startswith("refit")]
    res = {"time": t0.isoformat(timespec="seconds"), "script_sha256": SCRIPT_SHA, "benchmark": a.benchmark,
           "arms": {"S": a.s_arm, "PG": a.pg_arm}, "files": files,
           "chosen": {lab: {str(f): [list(x) for x in v] for f, v in d.items()} for lab, d in chosen.items()},
           "branch": rows, "refits_needed": refits,
           "evaluated": all(not r["branch"].startswith("not evaluated") for r in rows)}
    (out / "read_chosen.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    for ln in lines:
        print(ln)
    print("branch table (section 13.2)")
    print("\t".join(cols))
    for r in rows:
        print("\t".join(str(r[c]) for c in cols))
    print(f"files read: {len(files)}; PG refits needed: {len(refits)}; read log: {a.read_log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
