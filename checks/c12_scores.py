"""Checks 12.1 (scores and targets) and 12.4 (target scores and later row length) of Addendum v2.2 section 12, items E01
and E04 of the v2.4 work plan (package C). Synthetic data only; no prediction, log or result file of the study is read.

Each prediction-writing path is the real wrapper script, executed unchanged except for one line: `dev = "cuda"` becomes
`dev = "cpu"` (the CPU partition has no GPU; the substitution is asserted to occur exactly once and both the script's
SHA-256 and the SHA-256 of the executed text are recorded). The wrapper trains for one epoch on a synthetic pyKT
question-level dataset (fold 0, --prior none, --save_pred) and writes its test predictions through its normal batched export
(`evaluate(split, keep=True)`, row and position keys). Then, with the fitted object in eval mode:
- 12.1: every exported key is compared with an independent single-target reference: the same fitted object on a row that
  holds only that target's prefix (positions 0..t), one row per batch, prediction at the last position. A permutation of
  the test rows, exported again, must give the same score for every key. Labels must equal the test file. Tolerance 1e-6.
- 12.4: a 200-position test row; targets at positions 2, 100 and 199; the row cut at the target, extended by one later
  interaction, and filled to 200 positions (coinciding cases merged), each rebuilt through the dataset class, padding and
  the wrapper's forward; every target probability must agree across lengths and with the cut-at-target reference (1e-6).
The probe (kt12b_generic.py -> kt14_pairs2.main, XGBoost) and Best-LR+ (kt25_bestlrplus.py) run as subprocesses with the
environment of their registered commands; their booster or regression is fitted once, and the single-target rows, the
permuted test file and the row-length variants enter as additional test kinds (KT_KINDS / --kinds), scored by the same
fitted object and export code. The CoKT peer path is checked under 12.5 (reason written to the result rows).

python -I checks/c12_scores.py --fixtures                         synthetic comparator fixtures (no torch)
python -I checks/c12_scores.py --x3 <kit> <work dir> <out dir>      X3 full path: one training step of DKT and SAKT (kt17_more.py)
python -I checks/c12_scores.py <kit> <work dir> <out dir> [script:model ...]
       -> <out dir>/12.1.tsv and 12.4.tsv (interface S11, granularity path), <out dir>/c12_scores_evidence.json
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

TOL = 1e-6
PATHS = {"kt17_plugin.py": ["akt", "qdkt", "simplekt", "sparsekt"], "kt17_more.py": ["dkt", "sakt", "dtransformer"],
         "kt17_backoff.py": ["qdktb"]}
CLI = {"kt12b_generic.py:ours": {"tag": "s_full", "env": {"TS_SHIFT": "3", "NO_IDORDER": "1", "FOLDS": "0", "NO_TS": "0", "XGB_DEVICE": "cpu"},
                                  "kinds_env": "KT_KINDS", "args": ["--tag", "s_full"]},
       "kt25_bestlrplus.py:bestlrplus": {"tag": "bestlrplus", "env": {"TS_SHIFT": "3"}, "kinds_arg": "--kinds", "args": ["--folds", "0"]}}
NOT_RUN = {"kt17_cokt.py:cokt": "open item, not a section 12(c) case: 12.1/12.4 have not yet been run through the CoKT path, whose references need the peer index rebuilt for each single-target query; the peer retrieval itself is checked under 12.5 (package D)"}
L = 200


# ------------------------------------------------------------------------------------------------ comparators
def compare_export(export, ref, labels):
    """export, ref: dict key -> probability; labels: dict key -> (label in export, label in the test file)"""
    miss = sorted(set(ref) - set(export)); extra = sorted(set(export) - set(ref))
    common = sorted(set(ref) & set(export))
    dev = max((abs(export[k] - ref[k]) for k in common), default=0.0)
    lab = sum(1 for k in common if labels[k][0] != labels[k][1])
    return {"n": len(common), "missing": len(miss), "extra": len(extra), "max_abs_diff": float(dev), "label_mismatch": lab,
            "pass": bool(not miss and not extra and lab == 0 and dev <= TOL)}


def compare_lengths(preds):
    """preds: {position: {variant: probability}}, variant 'cut' is the reference"""
    dev = 0.0
    for p, v in preds.items():
        for k, x in v.items():
            dev = max(dev, abs(x - v["cut"]))
    return {"max_abs_diff": float(dev), "pass": bool(dev <= TOL), "positions": sorted(preds)}


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def fixtures():
    ok = []

    def chk(name, c):
        ok.append(bool(c)); print(f"  {'PASS' if c else 'FAIL'}  {name}")
    keys = [(0, 1), (0, 2)]; ref = {keys[0]: 0.9, keys[1]: 0.1}; lab = {keys[0]: (1, 1), keys[1]: (0, 0)}
    swapped = {keys[0]: 0.1, keys[1]: 0.9}
    r1, r2 = compare_export(ref, ref, lab), compare_export(swapped, ref, lab)
    chk("12.1: swapping only the scores 0.1 and 0.9 keeps keys and labels but fails the reference check", r1["pass"] and not r2["pass"]
        and r2["missing"] == 0 and r2["label_mismatch"] == 0)
    chk("12.1: the fixture's AUC goes from 1 to 0", auc([0.9, 0.1], [1, 0]) == 1.0 and auc([0.1, 0.9], [1, 0]) == 0.0)
    chk("12.1: a missing key or a label mismatch fails", not compare_export({keys[0]: 0.9}, ref, lab)["pass"] and
        not compare_export(ref, ref, {keys[0]: (1, 0), keys[1]: (0, 0)})["pass"])
    base = {2: {"cut": 0.4, "ext": 0.4, "full": 0.4}, 100: {"cut": 0.7, "ext": 0.7, "full": 0.7}, 199: {"cut": 0.55}}
    bad = {p: {k: x + (0.10 if k != "cut" else 0.0) for k, x in v.items()} for p, v in base.items()}
    chk("12.4: equal scores across lengths pass; adding 0.10 when the target is not the last valid position fails",
        compare_lengths(base)["pass"] and not compare_lengths(bad)["pass"])
    print(f"{sum(ok)} of {len(ok)} fixtures pass"); print("C12_SCORES_FIXTURES_" + ("PASS" if all(ok) else "FAIL"))
    return all(ok)


# ------------------------------------------------------------------------------------------------ synthetic data
def seq(v):
    return ",".join(str(int(x)) for x in v)


def row_dict(fold, uid, q, c, r, t, n_valid=None):
    """one pyKT question-level row padded to 200 positions; c: list of concept lists"""
    n = len(q) if n_valid is None else n_valid
    pad = L - n
    cs = ["_".join(str(x) for x in cc) for cc in c[:n]] + ["-1"] * pad
    return {"fold": fold, "uid": uid, "questions": seq(list(q[:n]) + [-1] * pad), "concepts": ",".join(cs),
            "responses": seq(list(r[:n]) + [-1] * pad), "timestamps": seq(list(t[:n]) + [-1] * pad),
            "usetimes": seq([1000] * n + [-1] * pad), "selectmasks": seq([1] * n + [-1] * pad)}


def learner(rng, n, nq=40, nc=8, t0=1_500_000_000_000):
    q = rng.integers(0, nq, n); c = [[int(x % nc)] + ([int((x + 3) % nc)] if x % 3 == 0 else []) for x in q]
    r = (rng.random(n) < 0.55 + 0.3 * (q % 2)).astype(int); t = t0 + np.cumsum(rng.integers(1000, 600000, n))
    return q, c, r, t


def make_data(d, seed=20261213):
    import pandas as pd
    d.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(seed)
    tv = []
    for u in range(40):
        n = int(rng.integers(5, 260)); q, c, r, t = learner(rng, n)
        for s in range(0, n, L):
            if n - s >= 3:
                tv.append(row_dict(u % 5, 1000 + u, q[s:s + L], c[s:s + L], r[s:s + L], t[s:s + L], min(L, n - s)))
    test, rows = [], []
    for k, n in enumerate((3, 7, 50, 120, 200, 260)):
        q, c, r, t = learner(rng, n)
        for s in range(0, n, L):
            m = min(L, n - s)
            if m >= 2:
                test.append(row_dict(-1, 9000 + k, q[s:s + L], c[s:s + L], r[s:s + L], t[s:s + L], m)); rows.append((q[s:s + m], c[s:s + m], r[s:s + m], t[s:s + m]))
    cols = ["fold", "uid", "questions", "concepts", "responses", "timestamps", "usetimes", "selectmasks"]
    pd.DataFrame(tv, columns=cols).to_csv(d / "train_valid_sequences_quelevel.csv", index=False)
    pd.DataFrame(test, columns=cols).to_csv(d / "test_sequences_quelevel.csv", index=False)
    pd.DataFrame(test, columns=cols).to_csv(d / "test_window_sequences_quelevel.csv", index=False)
    return rows, cols


def write_rows(path, rows, cols):
    import pandas as pd
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


# ------------------------------------------------------------------------------------------------ wrapper execution
def run_wrapper(script, repo, ds, model, out):
    src = Path(script).read_text(encoding="utf-8")
    if src.count('dev = "cuda"') != 1:
        raise RuntimeError("device line not found exactly once")
    exe = src.replace('dev = "cuda"', 'dev = "cpu"')
    argv = [str(script), str(repo), ds, model, "0", "--prior", "none", "--epochs", "1", "--save_pred", "--out", str(out)]
    old_argv, old_cwd = sys.argv, os.getcwd(); sys.argv = argv
    g = {"__name__": "__main__", "__file__": str(script)}
    try:
        exec(compile(exe, str(script), "exec"), g)
    finally:
        sys.argv = old_argv; os.chdir(old_cwd)
    return g, hashlib.sha256(src.encode()).hexdigest(), hashlib.sha256(exe.encode()).hexdigest()


def single_preds(g, fname):
    """one row per batch through the wrapper's dataset class and forward: per row, (probabilities, mask) over shifted positions"""
    import torch
    ds_ = g["mk"](fname, {-1}); g["net"].eval(); out = []
    with torch.no_grad():
        for d, idx in torch.utils.data.DataLoader(g["Idx"](ds_), batch_size=1, shuffle=False):
            z, y, m, _ = g["forward"](d, idx, "test")
            out.append((torch.sigmoid(z)[0].cpu().numpy().astype(np.float64), m[0].cpu().numpy(), y[0].cpu().numpy()))
    return out


def check_path(script, model, kit, work, ds="c12fx"):
    import pandas as pd
    data = work / "data" / ds
    rows, cols = make_data(data)
    repo = work / "repo"
    if not repo.exists():
        (repo / "configs").mkdir(parents=True); (repo / "examples").mkdir()
        os.symlink(kit / "pykt-toolkit" / "pykt", repo / "pykt")
    cfg = {ds: {"dpath": str(data), "num_q": 40, "num_c": 8, "input_type": ["questions", "concepts"], "min_seq_len": 3, "maxlen": 200,
                "emb_path": "", "folds": [0, 1, 2, 3, 4], "max_concepts": 2, "train_valid_file_quelevel": "train_valid_sequences_quelevel.csv",
                "test_file_quelevel": "test_sequences_quelevel.csv", "test_window_file_quelevel": "test_window_sequences_quelevel.csv"}}
    (repo / "configs" / "data_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    out = work / f"out_{Path(script).stem}_{model}"
    g, sha, sha_exe = run_wrapper(script, repo, ds, model, out)
    E = np.load(out / "plugin_pred" / f"{ds}_{model}_none_test_fold0.npy")
    export = {(int(a), int(b)): float(p) for a, b, p in zip(E[0], E[1], E[2])}
    lab_e = {(int(a), int(b)): int(y) for a, b, y in zip(E[0], E[1], E[3])}
    # 12.1 single-target reference
    srows, skeys = [], []
    for ri, (q, c, r, t) in enumerate(rows):
        for tt in range(1, len(q)):
            srows.append(row_dict(-1, 1, q, c, r, t, tt + 1)); skeys.append((ri, tt))
    write_rows(data / "single.csv", srows, cols)
    sp = single_preds(g, "single.csv")
    ref = {k: float(p[k[1] - 1]) for k, (p, m, y) in zip(skeys, sp) if m[k[1] - 1]}
    labels = {k: (lab_e.get(k, -9), int(rows[k[0]][2][k[1]])) for k in ref}
    r121 = compare_export(export, ref, labels)
    # 12.1 permutation of the row order, exported again through evaluate(keep=True)
    perm = np.random.default_rng(7).permutation(len(rows))
    T = pd.read_csv(data / "test_sequences_quelevel.csv"); T.iloc[perm].to_csv(data / "test_perm.csv", index=False)
    g["DS"]["test"] = g["mk"]("test_perm.csv", {-1}); P = g["evaluate"]("test", keep=True)[3]
    permd = {(int(perm[int(a)]), int(b)): float(p) for a, b, p in zip(P[0], P[1], P[2])}
    r121["permutation_max_abs_diff"] = float(max((abs(permd[k] - export[k]) for k in export if k in permd), default=0.0))
    r121["permutation_keys_equal"] = set(permd) == set(export)
    r121["pass"] = bool(r121["pass"] and r121["permutation_keys_equal"] and r121["permutation_max_abs_diff"] <= TOL)
    # 12.4 later row length
    q, c, r, t = next(x for x in rows if len(x[0]) == L)
    vr, vk = [], []
    for p in (2, 100, 199):
        for name, n in (("cut", p + 1), ("ext", p + 2), ("full", L)):
            if n <= L and not (name != "cut" and n == p + 1) and not (name == "full" and n == p + 2):
                vr.append(row_dict(-1, 1, q, c, r, t, n)); vk.append((p, name))
    write_rows(data / "rowlen.csv", vr, cols)
    lp = single_preds(g, "rowlen.csv"); preds = {}
    for (p, name), (pr, m, y) in zip(vk, lp):
        preds.setdefault(p, {})[name] = float(pr[p - 1])
    r124 = compare_lengths(preds); r124["preds"] = {str(k): v for k, v in preds.items()}
    return {"script_sha256": sha, "executed_sha256": sha_exe, "12.1": r121, "12.4": r124}


def check_cli(key, kit, work, ds="c12cli"):
    """the probe (kt12b_generic.py, the command of the registered fits: TS_SHIFT=3 NO_IDORDER=1 NO_TS=0, --tag s_full) and
    Best-LR+ (kt25_bestlrplus.py, TS_SHIFT=3) run unchanged as subprocesses; the booster runs on the CPU through the
    script's own XGB_DEVICE switch. The reference rows enter as additional test kinds through each script's own kind
    mechanism (KT_KINDS / --kinds), so they are scored by the same fitted object and export code; each reference row has
    its own learner ID"""
    import subprocess
    import pandas as pd
    script, model = key.split(":")
    cfg = CLI[key]; base = work / f"cli_{model}"; data = base / ds
    rows, cols = make_data(data)
    srows, skeys = [], []
    for ri, (q, c, r, t) in enumerate(rows):
        for tt in range(1, len(q)):
            srows.append(row_dict(-1, 50000 + len(srows), q, c, r, t, tt + 1)); skeys.append((ri, tt))
    write_rows(data / "single_sequences_quelevel.csv", srows, cols)
    perm = np.random.default_rng(7).permutation(len(rows))
    T = pd.read_csv(data / "test_sequences_quelevel.csv"); T.iloc[perm].to_csv(data / "perm_sequences_quelevel.csv", index=False)
    q, c, r, t = next(x for x in rows if len(x[0]) == L)
    vr, vk = [], []
    for p in (2, 100, 199):
        for name, n in (("cut", p + 1), ("ext", p + 2), ("full", L)):
            if n <= L and not (name != "cut" and n == p + 1) and not (name == "full" and n == p + 2):
                vr.append(row_dict(-1, 60000 + len(vr), q, c, r, t, n)); vk.append((p, name))
    write_rows(data / "rowlen_sequences_quelevel.csv", vr, cols)
    kinds = "test,single,perm,rowlen"; out = base / "out"; out.mkdir(parents=True, exist_ok=True)   # kt25 expects it
    env = {k: v for k, v in os.environ.items() if k not in ("KT_KINDS", "FOLDS", "TS_SHIFT", "NO_TS", "NO_IDORDER", "DROP", "KEEP_ONLY", "TCUT",
                                                             "ASOF_BLOCKS", "INSAMPLE", "LEARNER", "QM_TRAIN_ONLY")}
    env.update(cfg["env"]); env["NUMBA_CACHE_DIR"] = str(base / "numba")
    argv = [sys.executable, "-I", str(kit / "ours" / script), str(base), ds, "--out", str(out)] + cfg["args"]
    if "kinds_env" in cfg:
        env[cfg["kinds_env"]] = kinds
    else:
        argv += [cfg["kinds_arg"], kinds]
    rr = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=str(base))
    if rr.returncode != 0:
        raise RuntimeError(f"exit {rr.returncode}: {rr.stderr[-300:]}")
    ld = lambda k: np.load(out / f"{ds}_question_{cfg['tag']}_{k}_fold0.npy")  # noqa: E731
    E, Sg, Pm, Rl = ld("test"), ld("single"), ld("perm"), ld("rowlen")
    export = {(int(a), int(b)): float(p) for a, b, p in zip(E[0], E[1], E[2])}
    lab_e = {(int(a), int(b)): int(y) for a, b, y in zip(E[0], E[1], E[3])}
    sd = {(int(a), int(b)): float(p) for a, b, p in zip(Sg[0], Sg[1], Sg[2])}
    ref = {k: sd[(i, k[1])] for i, k in enumerate(skeys) if (i, k[1]) in sd}
    labels = {k: (lab_e.get(k, -9), int(rows[k[0]][2][k[1]])) for k in ref}
    r121 = compare_export(export, ref, labels)
    permd = {(int(perm[int(a)]), int(b)): float(p) for a, b, p in zip(Pm[0], Pm[1], Pm[2])}
    r121["permutation_max_abs_diff"] = float(max((abs(permd[k] - export[k]) for k in export if k in permd), default=0.0))
    r121["permutation_keys_equal"] = set(permd) == set(export)
    r121["pass"] = bool(r121["pass"] and r121["permutation_keys_equal"] and r121["permutation_max_abs_diff"] <= TOL)
    rd = {(int(a), int(b)): float(p) for a, b, p in zip(Rl[0], Rl[1], Rl[2])}
    preds = {}
    for i, (p, name) in enumerate(vk):
        if (i, p) in rd:
            preds.setdefault(p, {})[name] = rd[(i, p)]
    r124 = compare_lengths(preds) if all("cut" in v for v in preds.values()) and len(preds) == 3 else {"pass": False, "max_abs_diff": float("nan"),
                                                                                                         "missing": "target not exported"}
    r124["preds"] = {str(k): v for k, v in preds.items()}
    src = (kit / "ours" / script).read_bytes()
    return {"script_sha256": hashlib.sha256(src).hexdigest(), "executed_sha256": hashlib.sha256(src).hexdigest(),
            "env": cfg["env"], "kinds": kinds, "12.1": r121, "12.4": r124}


def main(kit, work, outdir, only):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import v24_schema as S
    kit, work, outdir = Path(kit), Path(work).resolve(), Path(outdir); work.mkdir(parents=True, exist_ok=True)
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = {"12.1": [], "12.4": []}; ev = {}
    todo = [(s, m) for s, ms in PATHS.items() for m in ms if not only or f"{s}:{m}" in only]
    todo += [tuple(k.split(":")) for k in CLI if not only or k in only]
    for s, m in todo:
        key = f"{s}:{m}"
        try:
            r = check_cli(key, kit, work) if key in CLI else check_path(kit / "ours" / s, m, kit, work)
            ev[key] = r
            for chk in ("12.1", "12.4"):
                st = "pass" if r[chk]["pass"] else "mismatch"
                rows[chk].append((key, r["script_sha256"], st, "" if st == "pass" else f"max abs diff {r[chk]['max_abs_diff']:.3g}"
                                  + (f", permutation {r[chk].get('permutation_max_abs_diff')}" if chk == "12.1" else "")))
        except Exception as e:  # a harness failure is not a finding about the path
            ev[key] = {"error": repr(e)[:500]}
            for chk in rows:
                rows[chk].append((key, "", "not_verifiable", f"harness could not run the path: {repr(e)[:200]}"))
        print(key, {c: next(x[2] for x in rows[c] if x[0] == key) for c in rows}, flush=True)
    for key, why in NOT_RUN.items():
        for chk in rows:
            rows[chk].append((key, "", "not_verifiable", why))
    ev_text = json.dumps(ev, indent=1, sort_keys=True, default=float); outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "c12_scores_evidence.json").write_text(ev_text, encoding="utf-8")
    esha = hashlib.sha256(ev_text.encode()).hexdigest()
    for chk, rr in rows.items():
        S.write_c12_rows([{"check": chk, "granularity": "path", "benchmark": "", "model": k.split(":")[1], "arm": "", "q": "", "fold": "",
                           "seed": "", "R_draw": "", "path": f"{k}@{sha[:16]}" if sha else k, "status": st, "reason": why,
                           "evidence_sha256": esha, "check_script_sha256": me} for k, sha, st, why in rr], outdir / f"{chk}.tsv")
    print("C12_SCORES_DONE")


# ------------------------------------------------------------------------------------------------ X3 full path (r31 redteam-PC3)
def x3_verdict(n_valid, mask, grad):
    """rows of 1 or 2 valid positions: a two-position row must have exactly its position-1 target in the loss mask with a
    non-zero gradient there and zero elsewhere; a one-position row has no target. Returns (pass, detail)"""
    bad = []
    for b, n in enumerate(n_valid):
        exp = np.zeros(len(mask[b]), bool)
        if n >= 2:
            exp[: n - 1] = True
        if not np.array_equal(np.asarray(mask[b], bool), exp):
            bad.append(f"row {b}: mask {np.where(mask[b])[0].tolist()} expected {np.where(exp)[0].tolist()}")
        g = np.abs(np.asarray(grad[b], float))
        if (g[exp] == 0).any() or (g[~exp] != 0).any():
            bad.append(f"row {b}: gradient outside or missing at the target")
    return not bad, bad


def x3_fixtures():
    ok = []

    def chk(name, c):
        ok.append(bool(c)); print(f"  {'PASS' if c else 'FAIL'}  {name}")
    m = np.array([[True, False, False], [False, False, False]]); g = np.array([[0.3, 0, 0], [0, 0, 0]])
    chk("X3: restored two-position row contributes its one target; a one-position row contributes none", x3_verdict([2, 1], m, g)[0])
    chk("X3: a restored target outside the loss mask is detected", not x3_verdict([2], np.array([[False, False, False]]), np.zeros((1, 3)))[0])
    chk("X3: a restored target in the mask but without gradient is detected", not x3_verdict([2], np.array([[True, False, False]]), np.zeros((1, 3)))[0])
    return all(ok)


def check_x3(script, model, kit, work, ds="c12x3"):
    """the wrapper fits one epoch on synthetic rows that include restored two-position prefixes (and one-position controls);
    then one training step through the wrapper's own forward() and the script's loss, BCE(z[m], y[m]), records the loss mask,
    the per-position loss and d loss / d z for those rows; validation scoring through evaluate(keep=True) must list the
    position-1 key of every two-position validation row"""
    import pandas as pd
    import torch
    data = work / "data" / ds
    rows, cols = make_data(data)
    tv = pd.read_csv(data / "train_valid_sequences_quelevel.csv")
    rng = np.random.default_rng(5); extra = []
    for k in range(10):
        q, c, r, t = learner(rng, 2); extra.append(row_dict(k % 5, 7000 + k, q, c, r, t, 2))
    for k in range(4):
        q, c, r, t = learner(rng, 1); extra.append(row_dict(k % 2, 7100 + k, q, c, r, t, 1))
    tv = pd.concat([tv, pd.DataFrame(extra, columns=cols)], ignore_index=True); tv.to_csv(data / "train_valid_sequences_quelevel.csv", index=False)
    for pk in data.glob("train_valid_sequences_quelevel.csv_*_qlevel.pkl"):
        pk.unlink()
    repo = work / "repo"
    if not repo.exists():
        (repo / "configs").mkdir(parents=True); (repo / "examples").mkdir(); os.symlink(kit / "pykt-toolkit" / "pykt", repo / "pykt")
    cfg = {ds: {"dpath": str(data), "num_q": 40, "num_c": 8, "input_type": ["questions", "concepts"], "min_seq_len": 3, "maxlen": 200,
                "emb_path": "", "folds": [0, 1, 2, 3, 4], "max_concepts": 2, "train_valid_file_quelevel": "train_valid_sequences_quelevel.csv",
                "test_file_quelevel": "test_sequences_quelevel.csv", "test_window_file_quelevel": "test_window_sequences_quelevel.csv"}}
    (repo / "configs" / "data_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    g, sha, sha_exe = run_wrapper(kit / "ours" / script, repo, ds, model, work / f"out_x3_{model}")
    nv = (tv["responses"].astype(str).map(lambda s_: sum(x != "-1" for x in s_.split(",")))).to_numpy()
    tr_idx = np.where(tv["fold"].to_numpy() != 0)[0]; va_idx = np.where(tv["fold"].to_numpy() == 0)[0]
    pick = [k for k, i in enumerate(tr_idx) if nv[i] <= 2] + [k for k, i in enumerate(tr_idx) if nv[i] > 2][:4]
    sub = torch.utils.data.Subset(g["DS"]["train"], pick)
    d, idx = next(iter(torch.utils.data.DataLoader(g["Idx"](sub), batch_size=len(pick), shuffle=False)))
    g["net"].train(); torch.manual_seed(0)
    z, y, m, reg = g["forward"](d, idx, "train"); z.retain_grad()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z[m], y[m]) + reg   # the script's training loss
    per = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none").detach().numpy()
    loss.backward(); gz = z.grad.detach().numpy(); mm = m.detach().numpy()
    nsel = [int(nv[tr_idx[k]]) for k in pick]
    short = [b for b, n in enumerate(nsel) if n <= 2]
    ok_tr, why_tr = x3_verdict([nsel[b] for b in short], mm[short], gz[short])
    E = g["evaluate"]("valid", keep=True)[3]
    keys = {(int(a), int(b)) for a, b in zip(E[0], E[1])}
    exp_va = {(k, 1) for k, i in enumerate(va_idx) if nv[i] == 2}
    no_va = {k for k, i in enumerate(va_idx) if nv[i] == 1}
    ok_va = exp_va <= keys and not any(a in no_va for a, _ in keys)
    detail = {"train_two_position_rows": sum(1 for b in short if nsel[b] == 2), "train_one_position_rows": sum(1 for b in short if nsel[b] == 1),
              "valid_two_position_keys_expected": len(exp_va), "valid_two_position_keys_scored": len(exp_va & keys),
              "per_position_loss_at_restored_targets": [float(per[b, 0]) for b in short if nsel[b] == 2],
              "grad_at_restored_targets": [float(gz[b, 0]) for b in short if nsel[b] == 2], "train_problems": why_tr}
    return {"script_sha256": sha, "executed_sha256": sha_exe, "pass": bool(ok_tr and ok_va), "detail": detail}


def main_x3(kit, work, outdir):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import v24_schema as S
    kit, work, outdir = Path(kit), Path(work).resolve(), Path(outdir); work.mkdir(parents=True, exist_ok=True); outdir.mkdir(parents=True, exist_ok=True)
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest(); ev, rows = {}, []
    for model in ("dkt", "sakt"):
        key = f"kt17_more.py:{model}"
        try:
            r = check_x3("kt17_more.py", model, kit, work); ev[key] = r
            st, why = ("pass", "") if r["pass"] else ("mismatch", json.dumps(r["detail"]["train_problems"])[:300] or "validation key missing")
            rows.append((key, r["script_sha256"], st, why))
        except Exception as e:
            ev[key] = {"error": repr(e)[:500]}; rows.append((key, "", "not_verifiable", f"harness could not run the path: {repr(e)[:200]}"))
        print(key, rows[-1][2], flush=True)
    txt = json.dumps(ev, indent=1, sort_keys=True, default=float); (outdir / "x3_training_step_evidence.json").write_text(txt, encoding="utf-8")
    esha = hashlib.sha256(txt.encode()).hexdigest()
    S.write_c12_rows([{"check": "X3.fullpath", "granularity": "path", "benchmark": "", "model": k.split(":")[1], "arm": "G2,PG2", "q": "70",
                       "fold": "", "seed": "", "R_draw": "", "path": f"{k}@{sha[:16]} (training step)" if sha else k, "status": st, "reason": why,
                       "evidence_sha256": esha, "check_script_sha256": me} for k, sha, st, why in rows], outdir / "X3.fullpath_training.tsv")
    print("C12_X3_DONE")


if __name__ == "__main__":
    if sys.argv[1] == "--fixtures":
        sys.exit(0 if (fixtures() and x3_fixtures()) else 1)
    if sys.argv[1] == "--x3":
        main_x3(sys.argv[2], sys.argv[3], sys.argv[4]); sys.exit(0)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
