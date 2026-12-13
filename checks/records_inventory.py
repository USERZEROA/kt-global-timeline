"""Inventory of queue task files and scheduler records (metadata only).

Reads, from every wq task file, only the lines NAME=, CMD=, GPUS=, MEM=, EST=, ENV= (never any other line), and
parses the scheduler accounting export (job names, times, states, submit lines). Writes tasks.tsv and jobs.tsv.
No prediction, log or result file is opened.

python -I inv.py <kit> <sacct psv> <out dir>
"""
import csv
import os
import re
import sys
from pathlib import Path

kit, sacct_psv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
WQ = kit / "wq"
KEEP = ("NAME=", "CMD=", "GPUS=", "MEM=", "EST=", "ENV=", "RAM=")
STATE_DIRS = []
for st in ("todo", "running", "done", "failed"):
    for cls in ("big", "pair", "solo"):
        STATE_DIRS.append((st, cls, WQ / st / cls))
for extra in sorted(WQ.glob("staging*")) + [WQ / "hold_p1n", WQ / "grace_hold_20261210", WQ / "drain", WQ / "editing"]:
    if extra.is_dir():
        for p in sorted(extra.rglob("*")):
            if p.is_dir():
                STATE_DIRS.append((extra.name, str(p.relative_to(extra)), p))
        STATE_DIRS.append((extra.name, ".", extra))

POS = {"kt17_plugin.py": ("repo", "dataset", "model", "fold"), "kt17_more.py": ("repo", "dataset", "model", "fold"),
       "kt17_backoff.py": ("repo", "dataset", "model", "fold"), "kt17_tune.py": ("repo", "dataset", "model", "fold"),
       "kt17_cokt.py": ("repo", "dataset", "fold")}


def parse_cmd(cmd):
    t = cmd.split()
    d = {"script": "", "dataset": "", "model": "", "fold": "", "tag": "", "seed": "", "out": "", "flags": ""}
    if not t:
        return d
    d["script"] = os.path.basename(t[0])
    names = POS.get(d["script"])
    if names:
        pos = [x for x in t[1:1 + len(names)]]
        for n, v in zip(names, pos):
            if n != "repo":
                d[n] = v
        if d["script"] == "kt17_cokt.py":
            d["model"] = "cokt"
    flags = []
    i = 1 + (len(names) if names else 0)
    while i < len(t):
        if t[i] == "--tag" and i + 1 < len(t):
            d["tag"] = t[i + 1]; i += 2; continue
        if t[i] == "--seed" and i + 1 < len(t):
            d["seed"] = t[i + 1]; i += 2; continue
        if t[i] == "--out" and i + 1 < len(t):
            d["out"] = t[i + 1]; i += 2; continue
        flags.append(t[i]); i += 1
    d["flags"] = " ".join(flags)
    return d


rows = []
seen = set()
for st, cls, d in STATE_DIRS:
    if not d.is_dir():
        continue
    for p in sorted(d.iterdir()):
        if not p.is_file() or p in seen:
            continue
        seen.add(p)
        m = re.match(r"^(\d{4})_(.+?)(?:__(\d+))?$", p.name)
        if not m:
            continue
        kv = {}
        try:
            with open(p, errors="ignore") as fh:
                for line in fh:
                    if line.startswith(KEEP):
                        k, v = line.rstrip("\n").split("=", 1)
                        kv.setdefault(k, v)
        except OSError:
            continue
        c = parse_cmd(kv.get("CMD", ""))
        rows.append({"state": st, "cls": cls, "prefix": m.group(1), "file": p.name, "jobid": m.group(3) or "",
                     "NAME": kv.get("NAME", ""), **c, "gpus": kv.get("GPUS", ""), "mem": kv.get("MEM", ""),
                     "ram": kv.get("RAM", ""), "est": kv.get("EST", ""), "env": kv.get("ENV", ""),
                     "mtime": int(p.stat().st_mtime)})
cols = ["state", "cls", "prefix", "file", "jobid", "NAME", "script", "dataset", "model", "fold", "tag", "seed", "out",
        "flags", "gpus", "mem", "ram", "est", "env", "mtime"]
with open(out / "tasks.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols, delimiter="\t"); w.writeheader(); w.writerows(rows)

# scheduler export: JobID|JobName|Submit|Start|End|State|ExitCode|WorkDir|SubmitLine (submit lines may wrap)
recs, cur = [], None
for line in open(sacct_psv, errors="ignore"):
    line = line.rstrip("\n")
    if re.match(r"^\d+(?:_\d+)?(?:\.\w+)?\|", line):
        if cur:
            recs.append(cur)
        cur = line
    elif cur is not None:
        cur += " " + line
if cur:
    recs.append(cur)
jrows = []
for r in recs:
    f = r.split("|", 8)
    f += [""] * (9 - len(f))
    sl = f[8]
    jrows.append({"jobid": f[0], "jobname": f[1], "submit": f[2], "start": f[3], "end": f[4], "state": f[5],
                  "exit": f[6], "workdir": f[7], "submitline": re.sub(r"\s+", " ", sl)[:3000]})
with open(out / "jobs.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, ["jobid", "jobname", "submit", "start", "end", "state", "exit", "workdir", "submitline"], delimiter="\t")
    w.writeheader(); w.writerows(jrows)
print(f"tasks {len(rows)}  jobs {len(jrows)}")
