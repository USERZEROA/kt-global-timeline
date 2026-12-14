"""Check 12.9 of Addendum v2.2 (DKT and SAKT inputs) with the fixture of secondary analysis 13, Addendum v2.4 (item E09,
package B). Source code and synthetic data only: no split file, prediction or result of the study is read.

1. Documentation from the wrapper (section 10.5): the DKT and SAKT branches of forward() in the training wrapper
   (`kt17_more.py`, the file that wrote the DKT and SAKT predictions) are extracted from its source and must contain
   the input and target lines listed below; the wrapper's SHA-256 is recorded.
2. The extracted lines are executed on synthetic rows with pyKT's DKT and SAKT classes (eval mode, CPU):
   DKT: the state after position t scores the target's first concept (one-hot selection of c[t+1]); the item IDs of
   the rows do not enter (changing every item ID leaves each target probability unchanged within 1e-6); secondary 13
   fixture: changing the input embedding of a concept that has not yet occurred at an input position changes the
   probability of its first target by at most 1e-6, while a target after the concept has occurred as input changes
   (positive control).
   SAKT: the query of each target is that target's first concept (changing the query embedding of one concept changes
   exactly the targets with that concept); item IDs do not enter; a later input does not change an earlier target
   (causal mask), within 1e-6.
Writes registration/c12/12.9.tsv (interface S11; granularity path) and an evidence JSON next to it.

python -I checks/c12_dkt_sakt.py <wrapper kt17_more.py> <pykt-toolkit dir> <out_dir>
"""
import hashlib
import json
import re
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import v24_schema as SC  # noqa: E402

EXPECT = {
    "dkt": ['c0 = cc[:, :, 0].clamp(min=0); r0 = cr.clamp(min=0)', 'yall = net(c0, r0)',
            'y = (yall[:, :-1] * torch.nn.functional.one_hot(c0[:, 1:], dc["num_c"]).float()).sum(-1); reg = 0.0'],
    "sakt": ['c0 = cc[:, :, 0].clamp(min=0); r0 = cr.clamp(min=0)', 'y = net(c0[:, :-1], r0[:, :-1], c0[:, 1:]); reg = 0.0'],
}
CONSTRUCT = {"dkt": 'net = DKT(dc["num_c"], 200, dropout=0.2).to(dev)', "sakt": 'net = SAKT(dc["num_c"], 200, 256, 8, 0.2, num_en=1).to(dev)'}
TOL = 1e-6


def sha(b):
    return hashlib.sha256(b).hexdigest()


def branch(src, model):
    """body of `elif a.model == "<model>":` inside def forward(...)"""
    fw = src[src.index("def forward(d, idx, split):"):]
    m = re.search(rf'\n    elif a\.model == "{model}":[^\n]*\n((?:        [^\n]*\n)+)', fw)
    if not m:
        return None
    return textwrap.dedent(m.group(1))


def main(wrapper, pykt_dir, out_dir):
    import numpy as np
    import torch
    sys.path.insert(0, str(Path(pykt_dir)))
    from pykt.models.dkt import DKT
    from pykt.models.sakt import SAKT
    raw = Path(wrapper).read_bytes(); src = raw.decode("utf-8")
    ev = {"wrapper": Path(wrapper).resolve().parent.name + "/" + Path(wrapper).name, "wrapper_sha256": sha(raw), "pykt_dkt_sha256": sha((Path(pykt_dir) / "pykt/models/dkt.py").read_bytes()),
          "pykt_sakt_sha256": sha((Path(pykt_dir) / "pykt/models/sakt.py").read_bytes()), "checks": {}}
    status = {}
    torch.manual_seed(0); np.random.seed(0)
    num_c, L, Bt = 12, 30, 4
    g = np.random.default_rng(20261213)
    c = g.integers(0, num_c - 2, size=(Bt, L)); c[:, 0] = 0                    # concepts 10 and 11 unused so far
    c[0, 10] = 10; c[0, 20] = 10                                                 # concept 10: first target at 10, input at 10, target at 20
    c[1, 15] = 11                                                                # concept 11: a single target at 15
    r = g.integers(0, 2, size=(Bt, L)); q = g.integers(100, 200, size=(Bt, L))
    cc = torch.tensor(c)[:, :, None].repeat(1, 1, 4); cc[:, :, 1:] = -1          # pyKT keeps up to 4 concepts per question
    cr = torch.tensor(r); cq = torch.tensor(q)
    dc = {"num_c": num_c}
    for model in ("dkt", "sakt"):
        body = branch(src, model); res = {}
        res["branch_found"] = body is not None
        res["expected_lines"] = all(line in (body or "") for line in EXPECT[model])
        res["constructor"] = CONSTRUCT[model] in src
        if body is None:
            status[model] = ("mismatch", "branch not found in the wrapper"); ev["checks"][model] = res; continue
        net = DKT(num_c, 200, dropout=0.2) if model == "dkt" else SAKT(num_c, 200, 256, 8, 0.2, num_en=1)
        net.eval()

        def run(cc_, cr_, cq_, net_=net):
            ns = {"net": net_, "cc": cc_, "cr": cr_, "cq": cq_, "dc": dc, "torch": torch}
            with torch.no_grad():
                exec(compile(body, f"<{model} branch of {Path(wrapper).name}>", "exec"), ns)
            return ns["y"].double()
        y0 = run(cc, cr, cq)
        res["items_do_not_enter"] = float((run(cc, cr, torch.randint(200, 300, cq.shape)) - y0).abs().max()) <= TOL
        if model == "dkt":
            with torch.no_grad():
                yall = net(cc[:, :, 0].clamp(min=0), cr.clamp(min=0)).double()
            sel = yall[:, :-1].gather(2, cc[:, 1:, 0].clamp(min=0)[:, :, None]).squeeze(-1)
            res["target_first_concept_selected"] = float((sel - y0).abs().max()) <= TOL
            import copy
            net2 = copy.deepcopy(net)
            with torch.no_grad():
                for k in (10, 10 + num_c):
                    net2.interaction_emb.weight[k] += 1.0
            y2 = run(cc, cr, cq, net2)
            d_first, d_later = float(abs(y2[0, 9] - y0[0, 9])), float(abs(y2[0, 19] - y0[0, 19]))
            res.update({"s13_first_target_change": d_first, "s13_later_target_change": d_later,
                        "s13_first_target_unchanged": d_first <= TOL, "s13_positive_control": d_later > TOL})
        else:
            import copy
            net2 = copy.deepcopy(net)
            with torch.no_grad():
                net2.exercise_emb.weight[11] += 1.0
            y2 = run(cc, cr, cq, net2); diff = (y2 - y0).abs() > TOL
            tgt = (cc[:, 1:, 0] == 11)
            res["query_is_target_concept"] = bool(torch.equal(diff, tgt)) and bool(tgt.any())
            cr3 = cr.clone(); cr3[:, 25:] = 1 - cr3[:, 25:]
            y3 = run(cc, cr3, cq)
            res["causal_earlier_targets_unchanged"] = float((y3[:, :25] - y0[:, :25]).abs().max()) <= TOL
        ok = all(v for k, v in res.items() if isinstance(v, bool))
        status[model] = ("pass", "") if ok else ("mismatch", "; ".join(k for k, v in res.items() if v is False))
        ev["checks"][model] = res
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    evp = out / "12.9_evidence.json"
    evp.write_text(json.dumps(ev, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    esha = sha(evp.read_bytes()); csha = sha(Path(__file__).read_bytes())
    rows = [{"check": "12.9", "granularity": "path", "benchmark": "", "model": m, "arm": "", "q": "", "fold": "", "seed": "",
             "R_draw": "", "path": f"kt17_more.py@{ev['wrapper_sha256'][:16]}", "status": status[m][0], "reason": status[m][1],
             "evidence_sha256": esha, "check_script_sha256": csha} for m in ("dkt", "sakt")]
    SC.write_c12_rows(rows, out / "12.9.tsv")
    for m in ("dkt", "sakt"):
        print(f"12.9 {m}: {status[m][0]} {status[m][1]}")
    return status


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    st = main(*sys.argv[1:])
    sys.exit(0 if all(s == "pass" for s, _ in st.values()) else 1)
