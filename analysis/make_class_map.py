"""Class map of NeurIPS 2020 tasks 3-4 for the class-cluster bootstrap of Addendum v2.2 section 6.7 (Addendum v2.4,
item B06). Metadata only: no prediction, log or result file is read.

Inputs: the challenge's raw train_task_3_4.csv (QuestionId, UserId, AnswerId) and answer_metadata_task_3_4.csv (AnswerId,
DateAnswered, GroupId); pyKT's test_sequences_quelevel.csv and keyid2idx.json of nips_task34. A released test position
is linked by (UserId, QuestionId, timestamp) to AnswerId and then to GroupId, as checks/nips34_groupid_link.py does:
the timestamp convention is the one that reproduces the released timestamps (DateAnswered read as America/New_York
local time; the script recomputes the share of each convention and stops below 0.99). A position counts as linked when
exactly one raw answer matches. The learner's modal class is the GroupId of most of the learner's linked released test
positions (ties: the smallest GroupId; the number of tied learners is reported).

Output: <out>.csv with one row per released test position, columns dataset, row, pos, uid (the uid column of the
test file), class (GroupId of the answer, empty if unlinked), modal_class (the learner's modal class), and <out>.json
with the counts. The map is deterministic: the same inputs give the same bytes, so a registered run can rebuild it
from the manifest's raw inputs (S8 kind derived).

python -I make_class_map.py <kit> <raw dir> <out prefix>
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

CONVENTIONS = ("UTC", "America/New_York", "Europe/London")
CLOSURE = 1584662400000.0


def released_positions(test_df, idx2u, idx2q):
    """every non-padding released test position: row, pos, uid (file value), UserId, QuestionId, ms"""
    out = []
    for i, (u, qs, ts) in enumerate(zip(test_df["uid"], test_df["questions"].astype(str), test_df["timestamps"].astype(str))):
        q = np.array(qs.split(","), dtype=np.int64); t = np.array(ts.split(","), dtype=np.float64)
        for p in range(len(q)):
            if q[p] >= 0:
                out.append((i, p, int(u), idx2u[int(u)], idx2q[int(q[p])], int(t[p])))
    return pd.DataFrame(out, columns=["row", "pos", "uid", "UserId", "QuestionId", "ms"])


def link(raw_answers, meta, test_df, keyid, min_share=0.99):
    """(map DataFrame, summary dict). raw_answers: QuestionId, UserId, AnswerId; meta: AnswerId, DateAnswered, GroupId."""
    m = raw_answers.merge(meta, on="AnswerId", how="left").dropna(subset=["DateAnswered"])
    naive = pd.to_datetime(m["DateAnswered"], format="%Y-%m-%d %H:%M:%S.%f")
    idx2q = {int(v): int(k) for k, v in keyid["questions"].items()}
    idx2u = {int(v): int(k) for k, v in keyid["uid"].items()}
    ev = released_positions(test_df, idx2u, idx2q)
    shares, best = {}, None
    for tz in CONVENTIONS:
        loc = naive.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
        ms = ((loc.dt.tz_convert("UTC") - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() * 1000).round()
        key = pd.DataFrame({"UserId": m["UserId"].to_numpy(), "QuestionId": m["QuestionId"].to_numpy(), "ms": ms.to_numpy(),
                            "GroupId": m["GroupId"].to_numpy()}).dropna(subset=["ms"])
        key["ms"] = key["ms"].astype("int64")
        g = key.groupby(["UserId", "QuestionId", "ms"]).agg(n=("GroupId", "size"), GroupId=("GroupId", "first")).reset_index()
        j = ev.merge(g, on=["UserId", "QuestionId", "ms"], how="left")
        shares[tz] = float((j["n"] >= 1).mean()) if len(j) else 0.0
        if best is None or shares[tz] > shares[best[0]]:
            best = (tz, j)
    tz, j = best
    if shares[tz] < min_share:
        raise SystemExit(f"V24-STOP LINK: best convention {tz} links only {shares[tz]:.4%} of the released positions")
    j = j.sort_values(["row", "pos"]).reset_index(drop=True)
    j["linked"] = (j["n"] == 1) & j["GroupId"].notna()
    j["class"] = np.where(j["linked"], j["GroupId"].astype("Int64").astype(str), "")
    modal, ties = {}, 0
    for u, s in j[j.linked].groupby("uid")["class"]:
        c = Counter(s).most_common(); top = c[0][1]
        cands = sorted((k for k, v in c if v == top), key=lambda x: int(x))
        ties += len(cands) > 1; modal[u] = cands[0]
    j["modal_class"] = j["uid"].map(modal).fillna("")
    out = pd.DataFrame({"dataset": "nips_task34", "row": j["row"], "pos": j["pos"], "uid": j["uid"], "class": j["class"],
                        "modal_class": j["modal_class"]})
    lk = j[j.linked]
    per = lk.groupby("uid")["class"].nunique()
    summ = {"convention": tz, "convention_shares": shares, "released_positions": int(len(j)), "linked": int(j.linked.sum()),
            "ambiguous": int((j["n"] > 1).sum()), "unlinked": int(j["n"].isna().sum()), "learners": int(j["uid"].nunique()),
            "learners_multi_group": int((per > 1).sum()), "modal_ties": int(ties),
            "share_class_differs_from_modal": float((lk["class"] != lk["uid"].map(modal)).mean()) if len(lk) else 0.0,
            "n_classes": int(len(set(lk["class"]))), "n_modal_classes": int(len(set(modal.values())))}
    return out, summ


def main(kit, raw, prefix):
    kit, raw = Path(kit), Path(raw)
    ra = pd.read_csv(raw / "train_task_3_4.csv", usecols=["QuestionId", "UserId", "AnswerId"])
    am = pd.read_csv(raw / "answer_metadata_task_3_4.csv", usecols=["AnswerId", "DateAnswered", "GroupId"])
    keyid = json.load(open(kit / "pykt-toolkit" / "data" / "nips_task34" / "keyid2idx.json"))
    te = pd.read_csv(kit / "ours_data" / "nips_task34" / "test_sequences_quelevel.csv")
    out, summ = link(ra, am, te, keyid)
    import hashlib
    summ["inputs"] = {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                      (raw / "train_task_3_4.csv", raw / "answer_metadata_task_3_4.csv",
                       kit / "pykt-toolkit" / "data" / "nips_task34" / "keyid2idx.json",
                       kit / "ours_data" / "nips_task34" / "test_sequences_quelevel.csv")}
    summ["inputs"] = {Path(k).name: v for k, v in summ["inputs"].items()}
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(f"{prefix}.csv", index=False, lineterminator="\n")
    Path(f"{prefix}.json").write_text(json.dumps(summ, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "inputs"}, sort_keys=True))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
