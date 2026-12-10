"""Train one pyKT sequence model (AKT, simpleKT, sparseKT or qDKT) on one arm and fold, and save per-position predictions.

The models are pyKT's own classes, trained on pyKT's question-level files: four folds for training, the fifth for early
stopping on validation AUC (patience 5, at most 200 epochs), then scored on the test file (and on pyKT's window test file
for the JSON summary). Scored positions are t >= 1 with selectmask 1. AKT, simpleKT and sparseKT take the question's
first knowledge component as their concept input. The saved predictions are what the paired analysis reads:
<out>/plugin_pred/<dataset>_<model>_none<tag>_<split>_fold<f>.npy with rows (row index, position, p, y).

python -I kt17_plugin.py <pyKT repo> <dataset config name> <akt|simplekt|sparsekt|qdkt> <fold> [--epochs 200]
    [--seed 42] [--tag _s1] [--save_pred] [--out DIR]
Env EVAL_BS (default 128) lowers the evaluation batch size for large item vocabularies (memory only).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("dataset"); ap.add_argument("model"); ap.add_argument("fold", type=int)
# --prior is kept only so that output file names match the original runs ("..._none_..."); "none" is the only value.
ap.add_argument("--prior", default="none", choices=["none"]); ap.add_argument("--save_pred", action="store_true"); ap.add_argument("--tag", default="")
ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--patience", type=int, default=5); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default=str(HERE / "kt_results"))
a = ap.parse_args()
repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo)); os.chdir(repo / "examples")
from pykt.datasets.que_data_loader import KTQueDataset  # noqa: E402
from pykt.models.akt import AKT  # noqa: E402
from pykt.models.qdkt import QDKTNet  # noqa: E402

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda"
dc = json.load(open(repo / "configs" / "data_config.json"))[a.dataset]
dpath = Path(dc["dpath"])
files = {"tv": dc["train_valid_file_quelevel"], "test": dc["test_file_quelevel"], "test_window": dc["test_window_file_quelevel"]}
t0 = time.time()


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


# ---------------------------------------------------------------- data
mk = lambda f, folds: KTQueDataset(str(dpath / f), input_type=dc["input_type"], folds=folds, concept_num=dc["num_c"], max_concepts=dc["max_concepts"])
DS = {"train": mk(files["tv"], set(range(5)) - {a.fold}), "valid": mk(files["tv"], {a.fold}), "test": mk(files["test"], {-1}), "test_window": mk(files["test_window"], {-1})}


class Idx(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i], i


# ---------------------------------------------------------------- model
if a.model == "qdkt":
    net = QDKTNet(num_q=dc["num_q"], num_c=dc["num_c"], emb_size=300, dropout=0.2).to(dev); lr = 1e-3
elif a.model in ("simplekt", "sparsekt"):
    from pykt.models.simplekt import simpleKT
    from pykt.models.sparsekt import sparseKT
    kw = dict(n_question=dc["num_c"], n_pid=dc["num_q"], d_model=256, n_blocks=2, dropout=0.1, d_ff=256, final_fc_dim=256, final_fc_dim2=256,
              num_attn_heads=4, seq_len=200)
    net = (simpleKT(emb_type="qid", **kw) if a.model == "simplekt" else sparseKT(emb_type="qid_sparseattn", sparse_ratio=0.8, k_index=5, stride=1, **kw)).to(dev)
    lr = 1e-4
else:
    net = AKT(n_question=dc["num_c"], n_pid=dc["num_q"], d_model=256, n_blocks=1, dropout=0.05, d_ff=256).to(dev); lr = 1e-4
opt = torch.optim.Adam(list(net.parameters()), lr=lr)


def forward(d):
    d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()}
    cq = torch.cat((d["qseqs"][:, 0:1], d["shft_qseqs"]), 1).long(); cr = torch.cat((d["rseqs"][:, 0:1], d["shft_rseqs"]), 1).long()
    cc = torch.cat((d["cseqs"][:, 0:1], d["shft_cseqs"]), 1).long()
    if a.model == "qdkt":
        y = net(cq, cc, cr, data={"qshft": d["shft_qseqs"]})["y"]; reg = 0.0
    elif a.model in ("simplekt", "sparsekt"):                # KC-level input: the question's first concept, as for AKT
        dd = {"qseqs": d["qseqs"].long(), "shft_qseqs": d["shft_qseqs"].long(), "rseqs": d["rseqs"].long(), "shft_rseqs": d["shft_rseqs"].long(),
              "cseqs": d["cseqs"][:, :, 0].clamp(min=0).long(), "shft_cseqs": d["shft_cseqs"][:, :, 0].clamp(min=0).long(),
              "masks": d["masks"], "smasks": d["smasks"]}
        out = net(dd)
        y = (out[0] if isinstance(out, tuple) else out)[:, 1:]; reg = 0.0
    else:
        main_c = cc[:, :, 0].clamp(min=0)
        y, reg = net(main_c, cr, cq); y = y[:, 1:]
    z = torch.logit(y.clamp(1e-5, 1 - 1e-5))
    m = (d["masks"] & d["smasks"]).bool()
    return z, d["shft_rseqs"].float(), m, reg


def evaluate(split, keep=False):
    net.eval(); P, Y, RO, PO = [], [], [], []
    with torch.no_grad():
        for d, idx in torch.utils.data.DataLoader(Idx(DS[split]), batch_size=int(os.environ.get("EVAL_BS", "128")), shuffle=False):  # EVAL_BS: memory only
            z, y, m, _ = forward(d)
            P.append(torch.sigmoid(z)[m].cpu().numpy()); Y.append(y[m].cpu().numpy())
            if keep:                                   # row index in the split's file order, position t = shifted index + 1
                mm = m.cpu().numpy()
                RO.append(np.repeat(idx.numpy()[:, None], mm.shape[1], 1)[mm]); PO.append(np.tile(np.arange(1, mm.shape[1] + 1), (mm.shape[0], 1))[mm])
    net.train()
    p, y = np.concatenate(P), np.concatenate(Y)
    if keep:
        return roc_auc_score(y, p), accuracy_score(y, p >= 0.5), len(y), np.stack([np.concatenate(RO), np.concatenate(PO), p, y])
    return roc_auc_score(y, p), accuracy_score(y, p >= 0.5), len(y)


best, bad, best_state = -1, 0, None
for ep in range(a.epochs):
    for d, idx in torch.utils.data.DataLoader(Idx(DS["train"]), batch_size=64, shuffle=True):
        z, y, m, reg = forward(d)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z[m], y[m]) + reg
        opt.zero_grad(); loss.backward(); opt.step()
    auc, acc, _ = evaluate("valid")
    log(f"epoch {ep + 1}: valid AUC {auc:.4f}")
    if auc > best + 1e-4:
        best, bad = auc, 0
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience:
            break
net.load_state_dict(best_state)
# kc_mode / train_frac / fe_groups are constant here; they are kept so the JSON has the same fields as the original runs.
res = {"dataset": a.dataset, "model": a.model, "prior": a.prior, "fold": a.fold, "valid_auc": best,
       "kc_mode": "orig", "max_epochs": a.epochs, "epochs_run": ep + 1, "train_frac": 1.0,
       "fe_groups": "est,cnt,miss,dif"}
for split in ("test", "test_window"):
    auc, acc, n = evaluate(split)
    res[split] = {"auc": auc, "acc": acc, "n": n}
log(json.dumps(res))
Path(a.out).mkdir(parents=True, exist_ok=True)
json.dump(res, open(Path(a.out) / f"plugin_{a.dataset}_{a.model}_{a.prior}{a.tag}_f{a.fold}.json", "w"))
if a.save_pred:                                         # per-position predictions in the (row, position, p, y) layout of the boosters
    pdir = Path(a.out) / "plugin_pred"; pdir.mkdir(parents=True, exist_ok=True)
    for split in ("valid", "test"):
        np.save(pdir / f"{a.dataset}_{a.model}_{a.prior}{a.tag}_{split}_fold{a.fold}.npy", evaluate(split, keep=True)[3])
    log("predictions saved")
