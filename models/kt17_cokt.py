"""P1-21: CoKT (Long et al., "Improving Knowledge Tracing with Collaborative Information", WSDM 2022; official code
github.com/githubg0/CoKT, read as text only) in the kt17 question-level harness: same data files, folds, early stopping on the
validation fold, scoring positions (t >= 1, mask & selectmask) and prediction-file layout as kt17_plugin.py / kt17_more.py.

Network: as the official models.CoKT / modules.py (dim 48, 4 peer heads, 1 MLP layer, dropout 0, lr 1e-3, see_ref 10 peers),
with one bug fixed: the official code creates its embeddings as nn.Parameter(...).to(device), which on a GPU returns a plain tensor
that is not registered as a module parameter (so it is never trained); here they are registered parameters.

Peer retrieval (the official code uses Elasticsearch; here a GPU re-implementation, documented deviations):
  * index = every interaction of the training rows (folds != k), as in the official training index;
  * question query: training interactions on the same question by another learner, ranked by similarity of the learners'
    histories before the interaction; concept query (fills the list when fewer than see_ref question hits): same first concept;
    question hits come first, as the official merge keeps them first and the model reads only the first see_ref = 10;
  * history similarity: cosine of idf-weighted bags of the official history tokens (p<question>, c<concept>, R/W) over the
    last W = 50 interactions, via a fixed random projection to D = 128 dims (official: Elasticsearch BM25 over the whole
    history text, query truncated to 1024 characters);
  * --peer_mode causal (default): a peer interaction must lie strictly before the predicted interaction in time (timestamps,
    or the AS2009 order-id time "asof_time"); official: no time restriction (as the official code). Both exclude the predicted
    learner's own interactions;
  * asserted for every retrieved peer: different learner, a training-row interaction, and (causal) earlier in time; test
    learners never appear in the index.
Training: the official code recomputes the stored peer states after every optimiser step; here they are recomputed at the
start of every epoch and every --upd_every steps. Batch size 32 (official 6). The window test file is not scored (None).

python -I kt17_cokt.py <pyKT repo> <dataset> <fold> [--peer_mode causal|official] [--epochs 200] [--save_pred] [--out DIR]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("dataset"); ap.add_argument("fold", type=int)
ap.add_argument("--peer_mode", default="causal", choices=["causal", "official"])
ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--patience", type=int, default=5); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--dim", type=int, default=48); ap.add_argument("--heads", type=int, default=4); ap.add_argument("--see_ref", type=int, default=10)
ap.add_argument("--W", type=int, default=50); ap.add_argument("--D", type=int, default=128); ap.add_argument("--upd_every", type=int, default=100)
ap.add_argument("--max_steps", type=int, default=0, help="debug only: cap optimiser steps per epoch")
ap.add_argument("--save_pred", action="store_true"); ap.add_argument("--tag", default="")
ap.add_argument("--out", default=str(HERE / "kt_results"))
ap.add_argument("--cache", default=str(HERE.parent / "ours_results" / "cokt_peers"))
ap.add_argument("--asof_root", default=str(HERE.parent / "ours_data" / "assist2009_asof"))
ap.add_argument("--audit", action="store_true")
a = ap.parse_args()
repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo)); os.chdir(repo / "examples")
from pykt.datasets.que_data_loader import KTQueDataset  # noqa: E402

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda"
dc = json.load(open(repo / "configs" / "data_config.json"))[a.dataset]
dpath = Path(dc["dpath"]); NQ, NC, MC = dc["num_q"], dc["num_c"], dc["max_concepts"]
files = {"tv": dc["train_valid_file_quelevel"], "test": dc["test_file_quelevel"], "test_window": dc["test_window_file_quelevel"]}
t0 = time.time()
tag = a.tag + ("" if a.peer_mode == "causal" else "_official")


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


# ---------------------------------------------------------------- raw rows (same order as KTQueDataset: file order, fold filter)
def parse(path, folds, time_path=None):
    df = pd.read_csv(path)
    tcol = "timestamps" if "timestamps" in df.columns else ("asof_time" if "asof_time" in df.columns else None)
    if tcol is None:
        assert time_path is not None, f"no time column in {path}"
        tf = pd.read_csv(time_path)
        assert len(tf) == len(df) and (tf["uid"].values == df["uid"].values).all() and (tf["questions"].values == df["questions"].values).all(), \
            "time source rows differ from the data rows"
        df["asof_time"] = tf["asof_time"].values; tcol = "asof_time"
    df = df[df["fold"].isin(folds)]
    R = {"uid": df["uid"].values.astype(np.int64), "fold": df["fold"].values}
    q = np.array([np.array(s.split(","), dtype=np.int64) for s in df["questions"]])
    r = np.array([np.array(s.split(","), dtype=np.int64) for s in df["responses"]])
    tt = np.array([np.array(str(s).split(","), dtype=np.float64) for s in df[tcol]])
    c = np.full(q.shape + (MC,), -1, dtype=np.int64)
    for i, s in enumerate(df["concepts"]):
        for j, cc in enumerate(s.split(",")):
            if cc != "-1":
                v = [int(x) for x in cc.split("_")]; c[i, j, :len(v)] = v
    R.update(q=q, r=r, t=tt, c=c, tcol=tcol)
    return R


asof_tv = asof_te = None
if a.dataset == "assist2009":                        # AS2009 has no timestamps; order-id time from the row-aligned asof copy
    asof_tv = str(Path(a.asof_root) / files["tv"]); asof_te = str(Path(a.asof_root) / files["test"])
allf = set(range(5))
RAW = {"train": parse(dpath / files["tv"], allf - {a.fold}, asof_tv), "valid": parse(dpath / files["tv"], {a.fold}, asof_tv),
       "test": parse(dpath / files["test"], {-1}, asof_te)}
L = RAW["train"]["q"].shape[1]
log({k: v["q"].shape for k, v in RAW.items()}, "time column:", RAW["train"]["tcol"])

# ---------------------------------------------------------------- peer retrieval (cached per dataset / fold / mode)
cache = Path(a.cache) / f"{a.dataset}_f{a.fold}_{a.peer_mode}_W{a.W}_D{a.D}_K{a.see_ref}.npz"


def retrieve():
    g = torch.Generator(device="cpu").manual_seed(2026)
    V = NQ + NC + 2
    P = (torch.randn(V, a.D, generator=g) / a.D ** 0.5)
    # interactions in learner order: train+valid share the tv file (a learner's rows are consecutive and in one fold), test separate
    segs = []                                       # (split, row) in file order per source file
    for src, splits in (("tv", ("train", "valid")), ("te", ("test",))):
        rows = []
        for sp in splits:
            for i in range(len(RAW[sp]["uid"])):
                rows.append((sp, i))
        segs.append(rows)
    # reconstruct file order for tv: train rows and valid rows were filtered out of one file; uid blocks are fold-pure, so
    # concatenating per uid in within-split order keeps each learner's own row order
    inter = {"sp": [], "row": [], "pos": [], "uid": [], "q": [], "c0": [], "r": [], "t": [], "conc": []}
    for rows in segs:
        by_uid = {}
        for sp, i in rows:
            by_uid.setdefault(int(RAW[sp]["uid"][i]), []).append((sp, i))
        for u, lst in by_uid.items():
            for sp, i in lst:
                R = RAW[sp]; ok = np.flatnonzero(R["q"][i] >= 0)
                inter["sp"].append(np.full(len(ok), {"train": 0, "valid": 1, "test": 2}[sp])); inter["row"].append(np.full(len(ok), i))
                inter["pos"].append(ok); inter["uid"].append(np.full(len(ok), u)); inter["q"].append(R["q"][i][ok])
                inter["c0"].append(R["c"][i][ok, 0]); inter["r"].append(R["r"][i][ok]); inter["t"].append(R["t"][i][ok])
                inter["conc"].append(R["c"][i][ok])
    I = {k: np.concatenate(v) for k, v in inter.items()}
    n = len(I["q"]); log("interactions", n)
    is_doc = I["sp"] == 0
    # idf from the training interactions
    cnt = np.zeros(V); np.add.at(cnt, I["q"][is_doc], 1)
    cc_ = I["conc"][is_doc]; np.add.at(cnt, NQ + cc_[cc_ >= 0], 1)
    np.add.at(cnt, NQ + NC + I["r"][is_doc].clip(0, 1), 1)
    idf = torch.tensor(np.log1p(is_doc.sum() / (1.0 + cnt)), dtype=torch.float32)
    Pw = (P * idf[:, None]).to(dev)
    # per-interaction token vector, then exclusive cumulative sums within each learner (float64 in chunks)
    starts = np.r_[0, np.flatnonzero(np.diff(I["uid"]) != 0) + 1]  # learner blocks are contiguous by construction
    blk = np.zeros(n, np.int64); blk[starts] = 1; blk = np.cumsum(blk) - 1; bstart = starts[blk]
    H = torch.empty(n, a.D, dtype=torch.float16)
    CH = 1 << 20
    s = 0
    while s < n:
        e = min(n, s + CH)
        if e < n:                                    # align the chunk end to a learner boundary (chunks start at a learner)
            j_ = np.searchsorted(starts, e); e = int(starts[j_]) if j_ < len(starts) else n
        q_ = torch.tensor(I["q"][s:e], device=dev); c_ = torch.tensor(I["conc"][s:e], device=dev); r_ = torch.tensor(I["r"][s:e].clip(0, 1), device=dev)
        E = Pw[q_] + (Pw[(NQ + c_).clamp(max=V - 1)] * (c_ >= 0).unsqueeze(-1)).sum(1) + Pw[NQ + NC + r_]
        Sx = torch.cat([torch.zeros(1, a.D, device=dev, dtype=torch.float64), torch.cumsum(E.double(), 0)])
        idx = torch.arange(s, e, device=dev); lo = torch.maximum(torch.tensor(bstart[s:e], device=dev), idx - a.W)
        h = Sx[idx - s] - Sx[lo - s]
        H[s:e] = F.normalize(h.float(), dim=1).half().cpu()
        s = e
    log("history vectors built")
    doc_ix = np.flatnonzero(is_doc)                  # doc id = 1 + rank in doc_ix
    doc_id_of = np.zeros(n, np.int64); doc_id_of[doc_ix] = np.arange(1, len(doc_ix) + 1)
    K = a.see_ref
    peers = np.zeros((n, K), np.int64)
    Hd = H[doc_ix].to(dev); d_uid = torch.tensor(I["uid"][doc_ix], device=dev); d_t = torch.tensor(I["t"][doc_ix], device=dev)
    d_q = I["q"][doc_ix]; d_c0 = I["c0"][doc_ix]
    causal = a.peer_mode == "causal"

    def topk_bucket(tgt, dsel, extra_mask_q=None):
        """tgt: target interaction ids; dsel: indices into doc_ix. returns (n_tgt, K) doc ids (0 = none)."""
        out = np.zeros((len(tgt), K), np.int64)
        if len(dsel) == 0 or len(tgt) == 0:
            return out
        dsel_t = torch.as_tensor(dsel, device=dev)
        Dh = Hd[dsel_t]; Du = d_uid[dsel_t]; Dt = d_t[dsel_t]
        Dq = torch.as_tensor(d_q[dsel], device=dev) if extra_mask_q is not None else None
        for b in range(0, len(tgt), 2048):
            tb = tgt[b:b + 2048]
            Th = H[torch.as_tensor(tb)].to(dev); Tu = torch.tensor(I["uid"][tb], device=dev); Tt = torch.tensor(I["t"][tb], device=dev)
            best_s = torch.full((len(tb), K), -1e9, device=dev); best_i = torch.zeros((len(tb), K), dtype=torch.long, device=dev)
            for c0_ in range(0, len(dsel), 1 << 16):
                sl = slice(c0_, c0_ + (1 << 16))
                S = (Th @ Dh[sl].T).float()
                bad = Tu[:, None] == Du[sl][None, :]
                if causal:
                    bad |= ~(Dt[sl][None, :] < Tt[:, None])
                if Dq is not None:
                    bad |= Dq[sl][None, :] == torch.tensor(extra_mask_q[b:b + 2048], device=dev)[:, None]
                S = S.masked_fill(bad, -1e9)
                k_ = min(K, S.shape[1])
                vs, ix = S.topk(k_, dim=1)
                cs = torch.cat([best_s, vs], 1); ci = torch.cat([best_i, ix + c0_], 1)
                o = cs.topk(K, dim=1)
                best_s = o.values; best_i = torch.gather(ci, 1, o.indices)
            ok = best_s > -1e8
            ids = dsel_t[best_i] + 1
            out[b:b + len(tb)] = torch.where(ok, ids, torch.zeros_like(ids)).cpu().numpy()
        return out

    # question buckets
    tq = I["q"]; order_d = np.argsort(d_q, kind="stable"); dq_sorted = d_q[order_d]
    ut, inv = np.unique(tq, return_inverse=True)
    lo_ = np.searchsorted(dq_sorted, ut, "left"); hi_ = np.searchsorted(dq_sorted, ut, "right")
    tgt_by_q = np.argsort(inv, kind="stable"); bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(ut)))]
    for j in range(len(ut)):
        tg = tgt_by_q[bounds[j]:bounds[j + 1]]
        peers[tg] = topk_bucket(tg, order_d[lo_[j]:hi_[j]])
    log("question peers done")
    # concept fill for targets with < K question peers (docs on the same question excluded: already considered)
    need = np.flatnonzero((peers > 0).sum(1) < K)
    if len(need):
        order_c = np.argsort(d_c0, kind="stable"); dc_sorted = d_c0[order_c]
        uc, invc = np.unique(I["c0"][need], return_inverse=True)
        loc = np.searchsorted(dc_sorted, uc, "left"); hic = np.searchsorted(dc_sorted, uc, "right")
        byc = np.argsort(invc, kind="stable"); bc = np.r_[0, np.cumsum(np.bincount(invc, minlength=len(uc)))]
        for j in range(len(uc)):
            tg = need[byc[bc[j]:bc[j + 1]]]
            if uc[j] < 0:
                continue
            fill = topk_bucket(tg, order_c[loc[j]:hic[j]], extra_mask_q=I["q"][tg])
            for k_i, ti in enumerate(tg):
                have = [x for x in peers[ti] if x > 0]
                more = [x for x in fill[k_i] if x > 0 and x not in have][:K - len(have)]
                peers[ti] = np.array((have + more + [0] * K)[:K])
    log("concept fill done; targets with no peer:", int((peers.max(1) == 0).sum()), "of", n)
    # assertions on every retrieved peer
    tt_, kk_ = np.nonzero(peers)
    di = doc_ix[peers[tt_, kk_] - 1]
    assert (I["sp"][di] == 0).all(), "a peer is not a training interaction"
    assert (I["uid"][di] != I["uid"][tt_]).all(), "a peer belongs to the predicted learner"
    if causal:
        assert (I["t"][di] < I["t"][tt_]).all(), "a peer lies at or after the predicted interaction"
    n_ov = int(np.intersect1d(np.unique(I["uid"][I["sp"] == 2]), np.unique(I["uid"][is_doc])).size)
    if "_pg" in a.dataset:   # pure-global arm: test learners' pre-T events are training rows by design (make_pg_learner_folds.py)
        log("pure-global arm: test learners with pre-T events in the index:", n_ov)
    else:
        assert n_ov == 0, "test learners in the index"
    log(f"assertions passed on {len(tt_)} retrieved peers ({a.peer_mode})")
    # scatter to (split, row, position)
    out = {}
    for sp, code in (("train", 0), ("valid", 1), ("test", 2)):
        arr = np.zeros(RAW[sp]["q"].shape + (K,), np.int32); m = I["sp"] == code
        arr[I["row"][m], I["pos"][m]] = peers[m]; out["peers_" + sp] = arr
    docid = np.zeros(RAW["train"]["q"].shape, np.int64); docid[I["row"][doc_ix], I["pos"][doc_ix]] = np.arange(1, len(doc_ix) + 1)
    out["docid_train"] = docid
    out["meta"] = np.array([len(doc_ix), len(tt_), int((peers.max(1) == 0).sum())])
    return out


if cache.exists():
    PE = dict(np.load(cache)); log("peers loaded from cache", cache)
else:
    PE = retrieve(); cache.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(cache, **PE); log("peers cached", cache)
NDOC = int(PE["meta"][0])

# ---------------------------------------------------------------- doc tables (static parts)
tr = RAW["train"]; did = PE["docid_train"]; okd = did > 0
doc_prob = torch.zeros(NDOC + 1, dtype=torch.long); doc_prob[did[okd]] = torch.tensor(tr["q"][okd] + 1)
doc_conc = torch.zeros(NDOC + 1, MC, dtype=torch.long); doc_conc[did[okd]] = torch.tensor((tr["c"][okd] + 1).clip(min=0))
doc_resp = torch.zeros(NDOC + 1, dtype=torch.long); doc_resp[did[okd]] = torch.tensor(tr["r"][okd].clip(0, 1))
doc_prob, doc_conc, doc_resp = doc_prob.to(dev), doc_conc.to(dev), doc_resp.to(dev)
states = torch.zeros(NDOC + 1, a.dim, device=dev)


# ---------------------------------------------------------------- model (official modules.py / models.CoKT)
class Funcs(nn.Module):
    def __init__(self, n_layer, hidden, out, dpo):
        super().__init__()
        self.lins = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layer)]); self.dropout = nn.Dropout(dpo); self.out = nn.Linear(hidden, out)

    def forward(self, x):
        for lin in self.lins:
            x = F.relu(lin(x))
        return self.out(self.dropout(x))


class MyGRU(nn.Module):
    def __init__(self, n_layer, inp, hid):
        super().__init__()
        self.g_ir, self.g_iz, self.g_in = (Funcs(n_layer, inp, hid, 0) for _ in range(3))
        self.g_hr, self.g_hz, self.g_hn = (Funcs(n_layer, hid, hid, 0) for _ in range(3))

    def forward(self, x, h):
        r = torch.sigmoid(self.g_ir(x) + self.g_hr(h)); z = torch.sigmoid(self.g_iz(x) + self.g_hz(h))
        nn_ = torch.tanh(self.g_in(x) + self.g_hn(h) * r)
        return (1 - z) * nn_ + z * h


class CoKT(nn.Module):
    def __init__(self, nq, nc, dim, heads, n_layer=1, dropout=0.0):
        super().__init__()
        self.dim, self.heads = dim, heads
        self.predictor = Funcs(n_layer, 9 * dim, 1, dropout); self.gru_cell = MyGRU(0, 4 * dim, dim)
        self.bg_emb = nn.ModuleList([nn.Linear(3 * dim, dim) for _ in range(heads)]); self.batch_emb = nn.ModuleList([nn.Linear(3 * dim, dim) for _ in range(heads)])
        self.bg_integrate = Funcs(n_layer, 6 * dim, 6 * dim, dropout); self.his_integrate = Funcs(n_layer, 2 * dim, 6 * dim, dropout)
        self.direction_weight = nn.Parameter(torch.randn(2, 1)); self.in_map = Funcs(n_layer, 10 * dim, 4 * dim, dropout)
        self.heads_map = nn.Parameter(torch.randn(heads, 1))
        self.concept_emb = nn.Parameter(torch.randn(nc, dim)); self.prob_emb = nn.Parameter(torch.randn(nq, dim))

    def prob_rep(self, prob, skills):                 # prob: 0 = pad else q + 1; skills: 0 = pad else c + 1
        z = torch.zeros(1, self.dim, device=prob.device)
        pr = torch.cat([z, self.prob_emb])[prob]
        ce = torch.cat([z, self.concept_emb])[skills]
        cnt = (skills > 0).sum(-1, keepdim=True).clamp(min=1).float()
        return torch.cat([ce.sum(-2) / cnt, pr], -1)

    def step_state(self, h, prob, skills, resp):     # official cell_prop: state update without peers
        v = self.prob_rep(prob, skills); rr = resp.float().unsqueeze(-1)
        return self.gru_cell(torch.cat([v * rr, v * (1 - rr)], -1), h)

    def forward(self, prob, skills, resp, peers):
        B, Ln = prob.shape; d = self.dim
        H = torch.zeros(B, Ln + 1, d, device=prob.device); Rb = torch.zeros(B, Ln + 1, device=prob.device); Vb = torch.zeros(B, Ln + 1, 2 * d, device=prob.device)
        h = torch.zeros(B, d, device=prob.device); logits = []
        Hl, Rl, Vl = [H[:, 0]], [Rb[:, 0]], [Vb[:, 0]]
        for i in range(Ln):
            v = self.prob_rep(prob[:, i], skills[:, i]); hv = torch.cat([h, v], -1)
            pi = peers[:, i]
            bh = states[pi]; bv = self.prob_rep(doc_prob[pi], doc_conc[pi]); br = doc_resp[pi].float().unsqueeze(-1)
            ahv = torch.cat([bh, bv], -1); ctx = torch.cat([ahv * br, ahv * (1 - br)], -1)
            reps = []
            for k in range(self.heads):
                w = F.softmax(self.batch_emb[k](hv.unsqueeze(1)) @ self.bg_emb[k](ahv).transpose(2, 1) / d ** 0.5, dim=2)
                reps.append(w @ ctx)
            bg = (torch.cat(reps, 1).transpose(2, 1) @ self.heads_map).squeeze(2)
            Ht, Rt, Vt = torch.stack(Hl, 1), torch.stack(Rl, 1), torch.stack(Vl, 1)
            hr = torch.cat([Ht * Rt.unsqueeze(-1), Ht * (1 - Rt).unsqueeze(-1)], -1)
            w = F.softmax(v.unsqueeze(1) @ Vt.transpose(2, 1) / (2 * d) ** 0.5, dim=2)
            his = (w @ hr).squeeze(1)
            ds = torch.stack([self.bg_integrate(bg), self.his_integrate(his)], -1)
            peer = (ds @ F.softmax(self.direction_weight, 0)).squeeze(-1)
            logits.append(self.predictor(torch.cat([peer, v, h], -1)).squeeze(-1))
            rr = resp[:, i].float().unsqueeze(-1)
            h = self.gru_cell(self.in_map(torch.cat([peer, v * rr, v * (1 - rr)], -1)), h)
            Hl.append(h); Rl.append(resp[:, i].float()); Vl.append(v)
        return torch.stack(logits, 1)


net = CoKT(NQ, NC, a.dim, a.heads).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=a.lr)


@torch.no_grad()
def update_states():
    net.eval()
    q = torch.tensor(tr["q"]); c = torch.tensor(tr["c"]); r = torch.tensor(tr["r"]); dd = torch.tensor(did)
    for b in range(0, len(q), 2000):
        qb = q[b:b + 2000].to(dev); cb = c[b:b + 2000].to(dev); rb = r[b:b + 2000].to(dev); db = dd[b:b + 2000].to(dev)
        prob = torch.where(qb >= 0, qb + 1, torch.zeros_like(qb)); sk = (cb + 1).clamp(min=0) * (qb >= 0).unsqueeze(-1); rs = rb.clamp(0, 1)
        h = torch.zeros(len(qb), a.dim, device=dev)
        for i in range(qb.shape[1]):
            m = db[:, i] > 0
            states[db[m, i]] = h[m]
            h = net.step_state(h, prob[:, i], sk[:, i], rs[:, i])
    net.train()


# ---------------------------------------------------------------- data (KTQueDataset for masks / labels / audit perturbations)
mk = lambda f, folds: KTQueDataset(str(dpath / f), input_type=dc["input_type"], folds=folds, concept_num=NC, max_concepts=MC)
DS = {"train": mk(files["tv"], allf - {a.fold}), "valid": mk(files["tv"], {a.fold}), "test": mk(files["test"], {-1})}
for k in DS:
    assert len(DS[k]) == RAW[k]["q"].shape[0], (k, len(DS[k]), RAW[k]["q"].shape)
    for i_ in range(0, len(DS[k]), max(1, len(DS[k]) // 7)):      # parsed rows align with KTQueDataset rows
        it = DS[k][i_]; mq = it["masks"].bool().numpy()
        assert (it["shft_qseqs"].numpy()[mq] == RAW[k]["q"][i_][1:][mq]).all(), ("row misaligned", k, i_)
PEERS = {k: torch.tensor(PE["peers_" + k].astype(np.int64)) for k in ("train", "valid", "test")}


class Idx(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i], i


def forward(d, idx, split):
    d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()}
    cq = torch.cat((d["qseqs"][:, 0:1], d["shft_qseqs"]), 1).long(); cr = torch.cat((d["rseqs"][:, 0:1], d["shft_rseqs"]), 1).long()
    cc = torch.cat((d["cseqs"][:, 0:1], d["shft_cseqs"]), 1).long()
    vf = torch.cat((torch.ones_like(d["masks"][:, :1]), d["masks"]), 1).bool()
    prob = torch.where(vf, cq + 1, torch.zeros_like(cq)); sk = (cc + 1).clamp(min=0) * vf.unsqueeze(-1); rs = cr.clamp(0, 1) * vf
    z = net(prob, sk, rs, PEERS[split][idx].to(dev))[:, 1:]
    m = (d["masks"] & d["smasks"]).bool()
    return z, d["shft_rseqs"].float(), m


def evaluate(split, keep=False):
    net.eval(); P, Y, RO, PO = [], [], [], []
    with torch.no_grad():
        for d, idx in torch.utils.data.DataLoader(Idx(DS[split]), batch_size=64, shuffle=False):
            z, y, m = forward(d, idx, split)
            P.append(torch.sigmoid(z)[m].cpu().numpy()); Y.append(y[m].cpu().numpy())
            if keep:
                mm = m.cpu().numpy()
                RO.append(np.repeat(idx.numpy()[:, None], mm.shape[1], 1)[mm]); PO.append(np.tile(np.arange(1, mm.shape[1] + 1), (mm.shape[0], 1))[mm])
    net.train()
    p, y = np.concatenate(P), np.concatenate(Y)
    if keep:
        return roc_auc_score(y, p), accuracy_score(y, p >= 0.5), len(y), np.stack([np.concatenate(RO), np.concatenate(PO), p, y])
    return roc_auc_score(y, p), accuracy_score(y, p >= 0.5), len(y)


def audit(tag_):
    """kt17 prefix-invariance audit on one test batch (peers fixed: they depend only on history before each position)."""
    net.eval()
    d, idx = next(iter(torch.utils.data.DataLoader(Idx(DS["test"]), batch_size=32, shuffle=False)))
    rng = np.random.default_rng(0)
    m = d["masks"].bool(); vf = torch.cat((torch.ones_like(m[:, :1]), m), 1)
    lens = vf.sum(1).numpy(); B, Ln = vf.shape
    u = np.array([rng.integers(2, l - 2) if l >= 6 else -1 for l in lens])
    pos = torch.arange(Ln)[None, :].expand(B, Ln); ut = torch.tensor(u)[:, None]; has = torch.tensor(u >= 0)[:, None]
    after = (pos > ut) & vf & has; at = (pos == ut) & vf & has; before = (pos < ut) & vf & has

    def full(dd, k):
        return torch.cat((dd[k][:, 0:1], dd["shft_" + k]), 1).clone()

    def put(dd, k, f):
        dd[k] = f[:, :-1].to(dd[k].dtype); dd["shft_" + k] = f[:, 1:].to(dd["shft_" + k].dtype)

    def flip(mask):
        dd = dict(d); r = full(d, "rseqs"); r[mask] = 1 - r[mask]; put(dd, "rseqs", r); return dd

    def new_q(mask):
        dd = dict(d); q = full(d, "qseqs"); c = full(d, "cseqs")
        src = torch.nonzero(vf.reshape(-1)).squeeze(1); pick = src[torch.randint(len(src), (int(mask.sum()),), generator=torch.Generator().manual_seed(0))]
        q[mask] = q.reshape(-1)[pick]; c[mask] = c.reshape(-1, c.shape[-1])[pick]
        put(dd, "qseqs", q); put(dd, "cseqs", c); return dd
    with torch.no_grad():
        P_ = lambda dd: torch.sigmoid(forward(dd, idx, "test")[0]).cpu()
        y0 = P_(d); ya = P_(flip(after)); yb = P_(flip(at)); yc = P_(flip(before)); yd = P_(new_q(after))
    sp = pos[:, 1:]; upto = (sp <= ut) & has & m; at_u = (sp == ut) & has
    mx = lambda yy, sel: float((yy - y0).abs()[sel].max()) if sel.any() else None
    r_ = {"tag": tag_, "rows": int((u >= 0).sum()), "a_future_flip": mx(ya, upto), "b_label_flip": mx(yb, at_u),
          "c_control_share_changed": float(((yc - y0).abs()[at_u] > 1e-6).float().mean()) if at_u.any() else None,
          "d_future_questions": mx(yd, upto)}
    r_["causal"] = all(v is not None and v < 1e-6 for v in (r_["a_future_flip"], r_["b_label_flip"], r_["d_future_questions"]))
    net.train(); log("audit " + json.dumps(r_)); return r_


update_states()
AUD = [audit("random_init")] if a.audit else []
best, bad, best_state = -1, 0, None
for ep in range(a.epochs):
    update_states(); steps = 0
    for d, idx in torch.utils.data.DataLoader(Idx(DS["train"]), batch_size=a.batch, shuffle=True):
        z, y, m = forward(d, idx, "train")
        loss = F.binary_cross_entropy_with_logits(z[m], y[m])
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        if a.upd_every and steps % a.upd_every == 0:
            update_states()
        if a.max_steps and steps >= a.max_steps:
            break
    update_states()
    auc, acc, _ = evaluate("valid")
    log(f"epoch {ep + 1}: valid AUC {auc:.4f} ({steps} steps)")
    if auc > best + 1e-4:
        best, bad = auc, 0
        best_state = ({k: v.detach().clone() for k, v in net.state_dict().items()}, states.clone())
    else:
        bad += 1
        if bad >= a.patience:
            break
net.load_state_dict(best_state[0]); states.copy_(best_state[1])
if a.audit:
    AUD.append(audit("trained"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(AUD, open(Path(a.out) / f"audit_{a.dataset}_cokt{tag}_f{a.fold}.json", "w"), indent=1)
res = {"dataset": a.dataset, "model": "cokt", "prior": "none", "fold": a.fold, "valid_auc": best, "peer_mode": a.peer_mode,
       "max_epochs": a.epochs, "epochs_run": ep + 1, "n_docs": NDOC, "batch": a.batch, "W": a.W, "D": a.D, "upd_every": a.upd_every}
auc, acc, n = evaluate("test")
res["test"] = {"auc": auc, "acc": acc, "n": n}; res["test_window"] = None
log(json.dumps(res))
Path(a.out).mkdir(parents=True, exist_ok=True)
json.dump(res, open(Path(a.out) / f"plugin_{a.dataset}_cokt_none{tag}_f{a.fold}.json", "w"))
if a.save_pred:
    pdir = Path(a.out) / "plugin_pred"; pdir.mkdir(parents=True, exist_ok=True)
    for split in ("valid", "test"):
        np.save(pdir / f"{a.dataset}_cokt_none{tag}_{split}_fold{a.fold}.npy", evaluate(split, keep=True)[3])
    log("predictions saved")
