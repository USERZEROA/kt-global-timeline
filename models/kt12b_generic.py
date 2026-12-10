"""Entry point of the probe (key "ours" in the analysis): runs kt14_pairs2 on any pyKT question-level dataset.

Question similarity comes from shared knowledge components: questions are grouped by their KC set, the similarity
matrix is built over KC sets (cosine of KC indicator vectors) and each question is mapped to its set (kt7_semantic.GQ),
so datasets with 10^5 questions (Algebra 2005, Bridge 2006) need only a small matrix. Concept similarity: co-occurrence
of concepts across questions. The question -> KC table is item metadata without responses, read from the training and
test files (deep models also read the current question's KCs). This module replaces kt8_rich.sim_from and
kt8_rich.parse_ts (datasets without timestamps get missing timing features) and then calls kt14_pairs2.main.

python -I kt12b_generic.py <pyKT data dir> <dataset> [--out DIR] [--tag s_full]
(scripts/03_train_probe.sh lists the environment settings used in the paper)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kt7_semantic as K7  # noqa: E402
import kt8_rich as K8  # noqa: E402
import kt14_pairs2 as K14  # noqa: E402

data_dir, ds = sys.argv[1], sys.argv[2]
rest = sys.argv[3:]
d = Path(data_dir) / ds
qk = {}
for f in ("train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv"):
    fr = pd.read_csv(d / f, usecols=["questions", "concepts"])
    for qs, cs in zip(fr["questions"].astype(str), fr["concepts"].astype(str)):
        for q, c in zip(qs.split(","), cs.split(",")):
            if q != "-1" and c != "-1" and int(q) not in qk:
                qk[int(q)] = tuple(sorted(set(int(x) for x in c.split("_"))))
nq_seen = max(qk) + 1
ncon = max(max(v) for v in qk.values()) + 1
sets = {}
gq = np.zeros(nq_seen + 1, np.int64)                    # last row: questions never seen with KCs -> empty set
for q in range(nq_seen):
    gq[q] = sets.setdefault(qk.get(q, ()), len(sets))
gq[nq_seen] = sets.setdefault((), len(sets))
G = np.zeros((len(sets), ncon), np.float32)
for ks, g in sets.items():
    if ks:
        G[g, list(ks)] = 1.0
Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)
Q = G[gq[:nq_seen]]
Cn = Q.T / (np.linalg.norm(Q.T, axis=1, keepdims=True) + 1e-9)
print(f"{ds}: {len(qk)} questions, {len(sets)} distinct KC sets, {ncon} concepts; similarity from shared KCs", flush=True)


def sim_from(path, n):
    if path == "kc_q":
        return Gn, (Gn @ Gn.T).astype(np.float32)
    if path == "kc_c":
        E = np.zeros((n, Cn.shape[1]), np.float32); E[: min(n, ncon)] = Cn[: min(n, ncon)]
        return E, (E @ E.T).astype(np.float32)
    raise ValueError(path)


def set_gq(nq):
    m = np.full(nq, gq[nq_seen], np.int64); m[: min(nq, nq_seen)] = gq[: min(nq, nq_seen)]
    K7.GQ = m


_orig_parse_ts = K8.parse_ts


def parse_ts(df):
    if "timestamps" not in df.columns:
        return [np.full(len(str(s).split(",")), -1.0) for s in df["responses"]]
    return _orig_parse_ts(df)


K8.sim_from = sim_from
K8.parse_ts = parse_ts
if __name__ == "__main__":
    # kt14.main computes nq itself; the mapping must cover it, so size it generously from the data files
    allq = 0
    for f in ["train_valid_sequences_quelevel.csv"] + [f"{k}_sequences_quelevel.csv" for k in __import__("os").environ.get("KT_KINDS", "test,test_window").split(",")]:
        fr = pd.read_csv(d / f, usecols=["questions"])
        allq = max(allq, max(max(int(x) for x in s.split(",")) for s in fr["questions"].astype(str)))
    set_gq(allq + 1)
    sys.argv = [sys.argv[0], data_dir, ds, "kc_q", "kc_q", "kc_c"] + rest + (["--tag", "s_full"] if "--tag" not in rest else [])
    K14.main()
