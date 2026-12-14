"""Check 12.7 of Addendum v2.2 (back-off labels) for AKT, simpleKT, sparseKT and DTransformer, Addendum v2.4 (item E07,
package B). Source code and synthetic data only.

For each model, built with the configuration of the wrapper that wrote its predictions (`kt17_more.py`; the forward
branch is extracted from the wrapper's source and executed as is), a short Adam fit on synthetic rows never uses two
reserved item IDs r1, r2, whose concept is seen. With the fitted object in eval mode:
  (a) changing only the target ID between r1 and r2, or only one predecessor's ID, leaves every score unchanged (1e-6);
  (b) the same scoring path with the item term of r1 and r2 set to neutral explicitly (every parameter row indexed by
      item ID, i.e. with n_pid + 1 rows, zeroed for r1 and r2) gives the same scores (1e-6);
  (c) fixture: a non-zero item contribution introduced after the zero initialisation (row r1 of those parameters
      moved by 0.5) must fail (a).
A model passes when (a) and (b) hold and (c) is detected. This verifies the code path; the historical fits are bound to
this wrapper version only by package D's version proof, so a second row per model is "not_verifiable" until then, and
without that evidence the six models are named without the back-off label (section 12.7).
Writes registration/c12/12.7.tsv (S11) and 12.7_evidence.json.

python -I checks/c12_backoff_label.py <wrapper kt17_more.py> <pykt-toolkit dir> <out_dir>
"""
import copy
import hashlib
import json
import random
import re
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import v24_schema as SC  # noqa: E402

TOL = 1e-6
HEAD = {"akt": "    else:\n        main_c", "simplekt": '    elif a.model in ("simplekt", "sparsekt"):',
        "sparsekt": '    elif a.model in ("simplekt", "sparsekt"):', "dtransformer": '    elif a.model == "dtransformer":'}
CONSTRUCT = {"akt": 'AKT(n_question=n_concept, n_pid=dc["num_q"], d_model=256, n_blocks=1, dropout=0.05, d_ff=256)',
             "simplekt": 'simpleKT(emb_type="qid", **kw)',
             "sparsekt": 'sparseKT(emb_type="qid_sparseattn", sparse_ratio=0.8, k_index=5, stride=1, **kw)',
             "dtransformer": 'lambda_cl=0.1, proj=True, hard_neg=False, window=1, emb_type="qid_cl"'}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def branch(src, model):
    fw = src[src.index("def forward(d, idx, split):"):]
    h = HEAD[model]; i = fw.index(h)
    first = fw[i:].split("\n", 1)
    body_start = i + len(first[0]) + 1 if model != "akt" else i + len("    else:\n")
    lines = []
    for line in fw[body_start:].split("\n"):
        if line.startswith("        ") or not line.strip():
            lines.append(line)
        else:
            break
    return textwrap.dedent("\n".join(lines))


def build(model, num_c, num_q):
    from pykt.models.akt import AKT
    from pykt.models.simplekt import simpleKT
    from pykt.models.sparsekt import sparseKT
    from pykt.models.dtransformer import DTransformer
    kw = dict(n_question=num_c, n_pid=num_q, d_model=32, n_blocks=2, dropout=0.1, d_ff=32, final_fc_dim=32, final_fc_dim2=32,
              num_attn_heads=4, seq_len=200)
    if model == "akt":
        return AKT(n_question=num_c, n_pid=num_q, d_model=32, n_blocks=1, dropout=0.05, d_ff=32)
    if model == "simplekt":
        return simpleKT(emb_type="qid", **kw)
    if model == "sparsekt":
        return sparseKT(emb_type="qid_sparseattn", sparse_ratio=0.8, k_index=5, stride=1, **kw)
    return DTransformer(num_c, num_q, d_model=32, d_ff=32, num_attn_heads=4, n_know=4, n_blocks=2, dropout=0.3, lambda_cl=0.1,
                        proj=True, hard_neg=False, window=1, emb_type="qid_cl")


def main(wrapper, pykt_dir, out_dir):
    import torch
    sys.path.insert(0, str(Path(pykt_dir)))
    raw = Path(wrapper).read_bytes(); src = raw.decode("utf-8").replace("\r\n", "\n")   # the wrapper has CRLF line ends
    ev = {"wrapper": Path(wrapper).resolve().parent.name + "/" + Path(wrapper).name, "wrapper_sha256": sha(raw),
          "pykt_sha256": {m: sha((Path(pykt_dir) / f"pykt/models/{m}.py").read_bytes()) for m in ("akt", "simplekt", "sparsekt", "dtransformer")},
          "checks": {}}
    num_c, num_q, L, nb = 6, 30, 20, 8
    r1, r2, c_r = 28, 29, 2
    status = {}
    for model in ("akt", "simplekt", "sparsekt", "dtransformer"):
        res = {"constructor_in_wrapper": CONSTRUCT[model] in src}
        body = branch(src, model)
        res["branch_found"] = bool(body.strip())
        torch.manual_seed(0); random.seed(0)
        net = build(model, num_c, num_q)
        g = torch.Generator().manual_seed(1)

        def batch(n):
            q = torch.randint(0, num_q - 2, (n, L + 1), generator=g)              # r1, r2 never in the fitting rows
            c = (q % num_c)[:, :, None].repeat(1, 1, 4); c[:, :, 1:] = -1
            r = torch.randint(0, 2, (n, L + 1), generator=g)
            return q, c, r

        class A:
            pass
        a = A(); a.model = model; a.kc_mode = "orig"

        def run(q, c, r, net_):
            d = {"qseqs": q[:, :-1], "shft_qseqs": q[:, 1:], "rseqs": r[:, :-1], "shft_rseqs": r[:, 1:], "cseqs": c[:, :-1],
                 "shft_cseqs": c[:, 1:], "masks": torch.ones(q.shape[0], L, dtype=torch.bool), "smasks": torch.ones(q.shape[0], L, dtype=torch.bool)}
            cq = q.long(); cr = r.long(); cc = c.long()
            ns = {"net": net_, "cq": cq, "cr": cr, "cc": cc, "d": d, "a": a, "torch": torch, "dc": {"num_c": num_c}}
            exec(compile(body, f"<{model} branch>", "exec"), ns)
            return ns["y"], ns.get("reg", 0.0)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        net.train()
        for _ in range(30):
            q, c, r = batch(nb)
            y, reg = run(q, c, r, net)
            tgt = r[:, -y.shape[1]:].double()
            loss = torch.nn.functional.binary_cross_entropy(y.double().clamp(1e-6, 1 - 1e-6), tgt) + reg
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        q, c, r = batch(4)
        q[:, 10] = r1; c[:, 10, 0] = c_r                                            # a predecessor with a reserved ID
        q[:, 15] = r1; c[:, 15, 0] = c_r                                            # target position 15 (score index 14)
        with torch.no_grad():
            y0, _ = run(q, c, r, net)
            qa = q.clone(); qa[:, 15] = r2
            qb = q.clone(); qb[:, 10] = r2
            d_target = float((run(qa, c, r, net)[0] - y0).abs().max())
            d_pred = float((run(qb, c, r, net)[0] - y0).abs().max())
            neutral = copy.deepcopy(net)
            rows = [p for p in neutral.parameters() if p.dim() >= 1 and p.shape[0] == num_q + 1]
            for p in rows:
                p[r1] = 0; p[r2] = 0
            d_neutral = float((run(q, c, r, neutral)[0] - y0).abs().max())
            bad = copy.deepcopy(net)
            for p in [p for p in bad.parameters() if p.dim() >= 1 and p.shape[0] == num_q + 1]:
                p[r1] += 0.5
            d_fixture = float((run(qa, c, r, bad)[0] - run(q, c, r, bad)[0]).abs().max())
        res.update({"item_param_rows": len(rows), "d_target_swap": d_target, "d_predecessor_swap": d_pred, "d_vs_neutral": d_neutral,
                    "fixture_change": d_fixture, "target_swap_ok": d_target <= TOL, "predecessor_swap_ok": d_pred <= TOL,
                    "neutral_ok": d_neutral <= TOL, "fixture_detected": d_fixture > TOL, "has_item_rows": len(rows) > 0})
        bad_keys = [k for k, v in res.items() if v is False]
        status[model] = ("pass", "") if not bad_keys else ("mismatch", "; ".join(bad_keys))
        ev["checks"][model] = res
    outd = Path(out_dir); outd.mkdir(parents=True, exist_ok=True)
    evp = outd / "12.7_evidence.json"
    evp.write_text(json.dumps(ev, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    esha, csha = sha(evp.read_bytes()), sha(Path(__file__).read_bytes())
    base = {"check": "12.7", "granularity": "path", "benchmark": "", "arm": "", "q": "", "fold": "", "seed": "", "R_draw": "",
            "evidence_sha256": esha, "check_script_sha256": csha}
    rows_out = []
    for m in status:
        rows_out.append(dict(base, model=m, path=f"kt17_more.py@{ev['wrapper_sha256'][:16]}", status=status[m][0], reason=status[m][1]))
        rows_out.append(dict(base, model=m, path="historical fits -> wrapper version", status="not_verifiable",
                             reason="no run-time code hash binds the historical S, G and PG fits to this wrapper version (section 12 "
                                    "inventory); without package D's version proof the back-off label is not used"))
    SC.write_c12_rows(rows_out, outd / "12.7.tsv")
    for m in status:
        print(f"12.7 {m}: {status[m][0]} {status[m][1]}")
    return status


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    st = main(*sys.argv[1:])
    sys.exit(0 if all(s == "pass" for s, _ in st.values()) else 1)
