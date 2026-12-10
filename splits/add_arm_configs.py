"""Add a pyKT data_config entry for each arm directory, copied from its base dataset's entry with a new dpath.

python -I add_arm_configs.py <pyKT repo> <arm dir name> [<arm dir name> ...]
e.g.  python -I add_arm_configs.py pykt-toolkit assist2017_gt70 assist2017_r70 assist2009_schA_grp

The base entry is the longest key k of pyKT's original config such that the arm name starts with k + "_".
A backup of data_config.json is written once (data_config.json.orig).
"""
import json
import shutil
import sys
from pathlib import Path

repo, names = Path(sys.argv[1]), sys.argv[2:]
p = repo / "configs" / "data_config.json"
if not (p.parent / "data_config.json.orig").exists():
    shutil.copy(p, p.parent / "data_config.json.orig")
c = json.load(open(p))
orig = json.load(open(p.parent / "data_config.json.orig"))      # base datasets = pyKT's own entries
added = []
for b in names:
    if b in c:
        continue
    base = max((k for k in orig if b.startswith(k + "_")), key=len, default=None)
    assert base is not None, f"no base dataset entry for {b}"
    assert (repo / "data" / b).is_dir(), f"missing directory {repo / 'data' / b}"
    e = dict(c[base]); e["dpath"] = "../data/" + b; c[b] = e; added.append(b)
json.dump(c, open(p, "w"), indent=4)
print("added", added)
