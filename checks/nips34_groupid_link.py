"""U15 (Addendum v2.2, section 6.7): can the GroupId of NeurIPS 2020 tasks 3-4 be linked to pyKT's question-level rows?

Inputs: the challenge's raw files train_task_3_4.csv (QuestionId, UserId, AnswerId) and answer_metadata_task_3_4.csv
(AnswerId, DateAnswered, GroupId); pyKT's test_sequences_quelevel.csv and keyid2idx.json; T of nips_task34_gt70.
A released position is linked by (UserId, QuestionId, timestamp) to AnswerId and then to GroupId. pyKT builds the
timestamp with datetime.strptime(DateAnswered).timestamp() (local time of the machine that ran the preprocessing;
pykt/preprocess/utils.py l.48-53), so three conventions are tried and the one that reproduces the released timestamps
is reported. Scored positions as in elig.py. No prediction, log or result file is opened; only counts are printed.

python -I groupid.py <kit> <raw dir>
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo
import datetime as dt

import numpy as np
import pandas as pd

kit, raw = Path(sys.argv[1]), Path(sys.argv[2])
D = kit / "pykt-toolkit" / "data"
pr = pd.read_csv(raw / "train_task_3_4.csv", usecols=["QuestionId", "UserId", "AnswerId"])
am = pd.read_csv(raw / "answer_metadata_task_3_4.csv", usecols=["AnswerId", "DateAnswered", "GroupId"])
m = pr.merge(am, on="AnswerId", how="left")
print(f"raw answers {len(m)}; without answer metadata {int(m['DateAnswered'].isna().sum())}; without GroupId {int(m['GroupId'].isna().sum())}")
m = m.dropna(subset=["DateAnswered"])
naive = pd.to_datetime(m["DateAnswered"], format="%Y-%m-%d %H:%M:%S.%f")
conv = {}
for name, tz in (("UTC", "UTC"), ("America/New_York", "America/New_York"), ("Europe/London", "Europe/London")):
    loc = naive.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    conv[name] = ((loc.dt.tz_convert("UTC") - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() * 1000).round().to_numpy()
kid = json.load(open(D / "nips_task34" / "keyid2idx.json"))
idx2q = {int(v): int(k) for k, v in kid["questions"].items()}
idx2u = {int(v): int(k) for k, v in kid["uid"].items()}      # the uid column of pyKT's files is an index (keyid2idx["uid"])
te = pd.read_csv(kit / "ours_data" / "nips_task34" / "test_sequences_quelevel.csv")
T = float(json.load(open(D / "nips_task34_gt70" / "gt_info.json"))["T"])
CLOSURE = 1584662400000.0
ev = []   # (uid, QuestionId, ms, scored, postT)
for u, qs, rs, ts, sm in zip(te["uid"], te["questions"].astype(str), te["responses"].astype(str), te["timestamps"].astype(str), te["selectmasks"].astype(str)):
    q = np.array(qs.split(","), dtype=np.int64); r = np.array(rs.split(","), dtype=np.int64)
    t = np.array(ts.split(","), dtype=np.float64); s = np.array(sm.split(","), dtype=np.int64)
    sc = np.zeros(len(q), bool); sc[1:] = (r[:-1] != -1) & (r[1:] != -1) & (s[1:] != -1)
    for p in range(len(q)):
        if q[p] >= 0:
            ev.append((idx2u[int(u)], idx2q[int(q[p])], int(t[p]), bool(sc[p]), bool(t[p] >= T), bool(t[p] >= CLOSURE)))
ev = pd.DataFrame(ev, columns=["uid", "qid", "ms", "scored", "post", "after_closure"])
print(f"released test positions {len(ev)}; scored post-T at q=0.7: {int((ev.scored & ev.post).sum())}; test learners {ev.uid.nunique()}")
best = None
for name, ms in conv.items():
    key = pd.DataFrame({"uid": m["UserId"].to_numpy(), "qid": m["QuestionId"].to_numpy(), "ms": ms, "AnswerId": m["AnswerId"].to_numpy(), "GroupId": m["GroupId"].to_numpy()})
    key = key.dropna(subset=["ms"]); key["ms"] = key["ms"].astype("int64")
    cnt = key.groupby(["uid", "qid", "ms"]).size().rename("n").reset_index()
    j = ev.merge(cnt, on=["uid", "qid", "ms"], how="left")
    share = float((j["n"] >= 1).mean())
    print(f"convention {name}: share of released test positions with a raw match {share:.6f}")
    if best is None or share > best[1]:
        best = (name, share, key)
name, share, key = best
print(f"timestamps of the released file reproduce DateAnswered read as {name} local time")
grp = key.groupby(["uid", "qid", "ms"]).agg(n=("AnswerId", "size"), AnswerId=("AnswerId", "first"), GroupId=("GroupId", "first"),
                                            ngroups=("GroupId", "nunique")).reset_index()
j = ev.merge(grp, on=["uid", "qid", "ms"], how="left")
j["linked"] = (j["n"] == 1) & j["GroupId"].notna()
j["ambiguous"] = j["n"] > 1
for lab, sel in (("all released test positions", np.ones(len(j), bool)), ("scored post-T positions, q=0.7", (j.scored & j.post).to_numpy()),
                 ("scored post-T before 2020-03-20", (j.scored & j.post & ~j.after_closure).to_numpy()),
                 ("scored post-T from 2020-03-20", (j.scored & j.post & j.after_closure).to_numpy())):
    x = j[sel]
    print(f"{lab}: {len(x)}; uniquely linked with a GroupId {int(x.linked.sum())} ({x.linked.mean():.4%}); ambiguous "
          f"{int(x.ambiguous.sum())} (of which with one GroupId: {int((x.ambiguous & (x.ngroups == 1)).sum())}); unlinked {int(x['n'].isna().sum())}")
L = j[j.linked]
per = L.groupby("uid")["GroupId"].agg(lambda s: Counter(s).most_common())
modal = {u: c[0][0] for u, c in per.items()}
multi = sum(1 for c in per.values if len(c) > 1)
post = j[(j.scored & j.post) & j.linked].copy()
post["modal"] = post["uid"].map(modal)
print(f"test learners with linked positions {len(per)}; in more than one group {multi}")
print(f"scored post-T positions whose own group differs from the learner's modal group: {int((post.GroupId != post.modal).sum())} "
      f"({(post.GroupId != post.modal).mean():.4%})")
for lab, x in (("all", post), ("before 2020-03-20", post[~post.after_closure]), ("from 2020-03-20", post[post.after_closure])):
    print(f"groups with scored post-T positions ({lab}): modal {x['modal'].nunique()}, own {x['GroupId'].nunique()}; learners {x['uid'].nunique()}")
sizes = post.groupby("modal")["uid"].nunique()
print(f"test learners per modal group (post-T scored): median {sizes.median():.0f}, min {sizes.min()}, max {sizes.max()}")
