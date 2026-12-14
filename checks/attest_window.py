"""Files written between the push of Addendum v2.2 and the deployment of the write-time attestation (coordinator decision
on ambiguity 2; Addendum v2.2 section 4.2(d)). Package D, Addendum v2.4b. Metadata only: names, sizes, modification
and change times of the files under the registered output roots (checks/freeze_time.py REG_ROOTS); no file is opened.

A file whose modification time lies in [push, deployment) was written in the window: it is listed as 'not verifiable
(written before attestation deployment)' for Appendix A. A file whose change time (inode) lies in the window but whose
modification time does not was renamed, moved or had its permissions changed then; it is listed apart, as context.
Prediction files (name ending in _<split>_fold<k>.npy) are flagged as such.

python -I attest_window.py <kit> <out.tsv> [--start ISO] [--end ISO]
"""
import argparse
import csv
import datetime as dt
import os
import re
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
ROOTS = ("ours_results/strict", "ours_results/gt", "ours_results/gt_bestlr", "ours_results/p1n/tune", "ours_results/p1x")
PRED_RX = re.compile(r"_(valid|test|test_window)_fold\d+\.npy$")


def scan(kit, start, end):
    rows = []
    for r in ROOTS:
        for dp, dn, fns in os.walk(Path(kit) / r):
            dn[:] = [d for d in dn if not d.startswith("sealed")]
            for fn in fns:
                p = Path(dp, fn)
                st = os.lstat(p)
                m_in, c_in = start <= st.st_mtime < end, start <= st.st_ctime < end
                if m_in or c_in:
                    rows.append({"path": p.relative_to(kit).as_posix(), "size": st.st_size,
                                 "mtime": dt.datetime.fromtimestamp(st.st_mtime, ET).isoformat(timespec="seconds"),
                                 "ctime": dt.datetime.fromtimestamp(st.st_ctime, ET).isoformat(timespec="seconds"),
                                 "prediction": "yes" if PRED_RX.search(fn) else "no",
                                 "class": "not verifiable (written before attestation deployment)" if m_in
                                 else "metadata change only (renamed, moved or permissions)"})
    return sorted(rows, key=lambda x: x["path"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kit"); ap.add_argument("out")
    ap.add_argument("--start", default="2026-12-13T07:56:55-05:00"); ap.add_argument("--end", default="2026-12-13T09:03:22-05:00")
    a = ap.parse_args(argv)
    s, e = dt.datetime.fromisoformat(a.start).timestamp(), dt.datetime.fromisoformat(a.end).timestamp()
    rows = scan(a.kit, s, e)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["path", "size", "mtime", "ctime", "prediction", "class"], delimiter="\t", lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    n_w = sum(r["class"].startswith("not verifiable") for r in rows)
    print(f"window {a.start} to {a.end}: {n_w} files written ({sum(r['class'].startswith('not') and r['prediction'] == 'yes' for r in rows)} "
          f"predictions), {len(rows) - n_w} with a metadata change only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
