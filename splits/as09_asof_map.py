"""Attach a time-order column (raw order_id) to pyKT's AS2009 question-level files; pyKT's AS2009 files have no
timestamps, so this order is the time used to set T and to cut every AS2009 arm.

Replicates pyKT's assist2009_preprocess ordering (dropna on user_id/problem_id/skill_id/correct/order_id; group by
user in file order; sort by (order_id as STRING, tmp_index), exactly as pyKT does), checks every user's problem and
answer sequence against pyKT's data.txt, then maps each pyKT row (uid, 200-step chunk) to its users' positions and
checks question ids (via keyid2idx) and responses position by position. Writes copies of the csv files with an extra
column "asof_time" = order_id * 1000 (the probe's time parser divides by 1000), -1 on padding. Nothing else changes.
The window test file, test_quelevel.csv and keyid2idx.json are linked unchanged into the output directory.

python -I as09_asof_map.py <raw csv> <pyKT dir with data.txt, keyid2idx.json, *_quelevel.csv> <out dir>
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

raw, pdir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(raw, encoding="ISO-8859-1", dtype=str)   # key columns are ASCII; only free-text columns hold non-UTF-8 bytes
df["tmp_index"] = range(len(df))
_df = df.dropna(subset=["user_id", "problem_id", "skill_id", "correct", "order_id"])
seqs = {}
for user, g in _df.groupby("user_id", sort=False):
    g = g.sort_values(by=["order_id", "tmp_index"])
    seqs[str(user)] = (g["problem_id"].tolist(), g["correct"].tolist(), [int(x) for x in g["order_id"]])

# 1) data.txt: 6 lines per user (uid,len / problems / skills / answers / times / costs)
lines = open(pdir / "data.txt", encoding="utf-8").read().splitlines()
n_users = 0
for i in range(0, len(lines), 6):
    uid, L = lines[i].split(",")
    probs, ans = lines[i + 1].split(","), lines[i + 3].split(",")
    p, a, o = seqs[uid]
    assert len(p) == int(L) == len(probs), uid
    assert p == probs and a == ans, f"sequence mismatch for user {uid}"
    n_users += 1
print(f"data.txt: {n_users} users match the raw file exactly (problems and answers, same order)")

# 2) pyKT rows: uid index -> original user id; chunks of 200 in order
k2i = json.load(open(pdir / "keyid2idx.json"))
idx2uid = {v: k for k, v in k2i["uid"].items()}
qmap = k2i["questions"]
for name in ("train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv"):
    fr = pd.read_csv(pdir / name)
    chunk_no = {}
    col, n_pos, n_rows = [], 0, 0
    for _, row in fr.iterrows():
        u = idx2uid[int(row["uid"])]
        k = chunk_no.get(u, 0); chunk_no[u] = k + 1
        qs = [int(x) for x in str(row["questions"]).split(",")]
        rs = [int(x) for x in str(row["responses"]).split(",")]
        p, a, o = seqs[u]
        t_out = []
        for t, (q, r) in enumerate(zip(qs, rs)):
            if q == -1:
                t_out.append("-1"); continue
            g = 200 * k + t
            assert qmap[p[g]] == q and int(a[g]) == r, f"{name}: user {u} chunk {k} position {t} does not match"
            t_out.append(str(o[g] * 1000)); n_pos += 1
        col.append(",".join(t_out)); n_rows += 1
    for u, k in chunk_no.items():   # every user's chunks must cover the whole sequence (pyKT drops tails < 3)
        n = len(seqs[u][0])
        assert 200 * (k - 1) < n and n - min(n, 200 * k) < 3, u
    fr["asof_time"] = col
    fr.to_csv(out / name, index=False)
    print(f"{name}: {n_rows} rows, {n_pos} positions matched one by one; asof_time written")
for name in ("test_window_sequences_quelevel.csv", "test_quelevel.csv", "keyid2idx.json"):   # needed by the arm builders
    if (pdir / name).exists() and not (out / name).exists():
        os.symlink((pdir / name).resolve(), out / name)
