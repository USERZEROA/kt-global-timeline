"""Check 12.8 of Addendum v2.2 (sparseKT selector and DTransformer loss), Addendum v2.4 (item E08, package B). Source
code and synthetic data only.

1. Configuration from the wrapper that wrote the sparseKT and DTransformer predictions (`kt17_more.py`): sparseKT is
   built with emb_type "qid_sparseattn" and k_index 5 (pyKT's top-K selector, K = k_index); DTransformer with
   emb_type "qid_cl" and lambda_cl 0.1, and its training branch calls get_cl_loss and adds the returned term to the
   loss. The wrapper's SHA-256 is recorded.
2. sparseKT: pyKT's attention() with emb_type "qid_sparseattn" on a synthetic query with more than K distinct eligible
   scores keeps exactly the K highest (non-zero weights on those keys only) for every query row beyond k_index.
3. DTransformer: with a fixed minibatch and fixed random state (torch and python's random, which pyKT's augmentation
   uses), the term returned by get_cl_loss changes
   by exactly lambda_cl x the contrastive loss when the coefficient is switched (within 1e-6), and the contrastive loss
   is non-zero.
The binding of the historical fits to this wrapper version is not established by these checks (no run-time code
hash, section 12 inventory); those rows are "not_verifiable" until package D's version proof binds the fits, and the
text then names the models with "variant not verified".
Writes registration/c12/12.8.tsv (S11) and 12.8_evidence.json.

python -I checks/c12_variants.py <wrapper kt17_more.py> <pykt-toolkit dir> <out_dir>
"""
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import v24_schema as SC  # noqa: E402

TOL = 1e-6
SRC_SPARSE = 'sparseKT(emb_type="qid_sparseattn", sparse_ratio=0.8, k_index=5, stride=1, **kw)'
SRC_DTR = ['lambda_cl=0.1, proj=True, hard_neg=False, window=1, emb_type="qid_cl"',
           'preds, reg = net.get_cl_loss(c0, r0, q0)',
           'loss = torch.nn.functional.binary_cross_entropy_with_logits(z[m], y[m]) + reg']


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main(wrapper, pykt_dir, out_dir):
    import torch
    sys.path.insert(0, str(Path(pykt_dir)))
    from pykt.models import sparsekt as SK
    from pykt.models.dtransformer import DTransformer
    raw = Path(wrapper).read_bytes(); src = raw.decode("utf-8")
    ev = {"wrapper": Path(wrapper).resolve().parent.name + "/" + Path(wrapper).name, "wrapper_sha256": sha(raw),
          "pykt_sparsekt_sha256": sha((Path(pykt_dir) / "pykt/models/sparsekt.py").read_bytes()),
          "pykt_dtransformer_sha256": sha((Path(pykt_dir) / "pykt/models/dtransformer.py").read_bytes()), "checks": {}}
    # sparseKT top-K
    r = {"wrapper_config": SRC_SPARSE in src}
    torch.manual_seed(0)
    bs, h, L, d, K = 2, 2, 12, 8, 5
    q = torch.randn(bs, h, L, d, dtype=torch.float64); k = torch.randn(bs, h, L, d, dtype=torch.float64)
    v = torch.eye(L, dtype=torch.float64).expand(bs, h, L, L)          # output = attention weights
    mask = torch.tril(torch.ones(L, L)).reshape(1, 1, L, L)            # causal, diagonal included
    out, _w = SK.attention(q, k, v, d, mask, torch.nn.Dropout(0.0), False, emb_type="qid_sparseattn", k_index=K)
    raw_s = torch.matmul(q, k.transpose(-2, -1)) / d ** 0.5
    raw_s = raw_s.masked_fill(mask == 0, float("-inf"))
    ok_rows, n_rows = 0, 0
    for i in range(K + 1, L):
        top = torch.topk(raw_s[:, :, i, :], K, dim=-1).indices
        sel = torch.zeros_like(out[:, :, i, :], dtype=torch.bool).scatter_(-1, top, True)
        n_rows += 1
        ok_rows += int(bool(((out[:, :, i, :] > 1e-12) == sel).all()) and (i + 1 > K))
    r.update({"rows_checked": n_rows, "rows_top_k_exact": ok_rows, "top_k_kept": ok_rows == n_rows and n_rows > 0})
    ev["checks"]["sparsekt"] = r
    # DTransformer contrastive term
    r2 = {"wrapper_config": all(s in src for s in SRC_DTR)}
    num_c, num_q, L2 = 6, 20, 15
    g = torch.Generator().manual_seed(1)
    c0 = torch.randint(0, num_c, (4, L2), generator=g); r0 = torch.randint(0, 2, (4, L2), generator=g)
    q0 = torch.randint(0, num_q, (4, L2), generator=g)
    torch.manual_seed(2)
    net = DTransformer(num_c, num_q, d_model=32, d_ff=32, num_attn_heads=4, n_know=4, n_blocks=2, dropout=0.0,
                       lambda_cl=0.1, proj=True, hard_neg=False, window=1, emb_type="qid_cl").double()
    net.train()
    terms = {}
    for lam in (0.0, 0.1, 1.0):
        net.lambda_cl = lam; torch.manual_seed(3); random.seed(3)        # pyKT augments with python's random
        _, reg = net.get_cl_loss(c0, r0, q0)
        terms[lam] = float(reg.detach()) if torch.is_tensor(reg) else float(reg)
    cl = terms[1.0] - terms[0.0]
    r2.update({"term_lambda0": terms[0.0], "term_lambda01": terms[0.1], "cl_loss": cl,
               "switch_equals_weighted_term": abs((terms[0.1] - terms[0.0]) - 0.1 * cl) <= TOL, "cl_nonzero": abs(cl) > TOL})
    ev["checks"]["dtransformer"] = r2
    status = {}
    for m, res in (("sparsekt", r), ("dtransformer", r2)):
        bad = [k_ for k_, v_ in res.items() if v_ is False]
        status[m] = ("pass", "") if not bad else ("mismatch", "; ".join(bad))
    outd = Path(out_dir); outd.mkdir(parents=True, exist_ok=True)
    evp = outd / "12.8_evidence.json"
    evp.write_text(json.dumps(ev, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    esha, csha = sha(evp.read_bytes()), sha(Path(__file__).read_bytes())
    base = {"granularity": "path", "benchmark": "", "arm": "", "q": "", "fold": "", "seed": "", "R_draw": "",
            "evidence_sha256": esha, "check_script_sha256": csha, "check": "12.8"}
    rows = []
    for m in ("sparsekt", "dtransformer"):
        rows.append(dict(base, model=m, path=f"kt17_more.py@{ev['wrapper_sha256'][:16]}", status=status[m][0], reason=status[m][1]))
        rows.append(dict(base, model=m, path="historical fits -> wrapper version", status="not_verifiable",
                         reason="no run-time code hash binds the historical fits to this wrapper version (section 12 "
                                "inventory); pending the version proof of package D"))
    SC.write_c12_rows(rows, outd / "12.8.tsv")
    for m in status:
        print(f"12.8 {m}: {status[m][0]} {status[m][1]}")
    return status


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    st = main(*sys.argv[1:])
    sys.exit(0 if all(s == "pass" for s, _ in st.values()) else 1)
