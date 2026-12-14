"""Check 12.5 (CoKT peers) of Addendum v2.2 section 12, item E05 of the v2.4 work plan (package D). Code of Addendum
v2.4b. Only source code, synthetic data, split metadata (uids, folds, times; never a response or a prediction) and queue
records without test scores are read; no prediction, log or result file of the study is opened.

Scope (decision log item 25, registered reading): the seed-0, five-fold CoKT fits behind H1 (five main benchmarks, S and
PG) and H4 (ASSISTments 2017 and NeurIPS 2020 tasks 3-4, S and G): 12 cells, 60 fold fits. The CoKT cells of H5 that
lie outside these (ASSISTments 2017, q = 0.5 and 0.8) get 'not_applicable (outside the scope of section 12.5)'.

Real path. The wrapper models/kt17_cokt.py (cluster copy ours/kt17_cokt.py, same SHA-256) is executed as text with one
change, `dev = "cuda"` -> `dev = "cpu"` (asserted to occur once; the SHA-256 of the script and of the executed text are
recorded), up to its training loop (the text before `update_states()\\nAUD = `, asserted to occur once), on synthetic
pyKT data, with the actual retrieval configuration (defaults W = 50, D = 128, see_ref = 10, upd_every = 100, causal
mode; the queue CMD lines of the scoped fits are checked for overrides). The peer index and its cache are rebuilt through
the real retrieve(); a second execution loads the cache written by the first and must give the same peers. Weights are
fixed: the same two checkpoints (initial weights, and the weights after 20 Adam steps on the base S data) are loaded into
every execution and the doc states are recomputed by the real update_states().

Synthetic timeline (T = cut-off; days after T written +d):
  Q   test learner, target on the rare item q* at T+1.5d (the second day after T)
  A   training learner a (fold 1), q* at T+0.5d (first day after T): retrievable in S only
  Z   test learner, q* at T-1d, assigned to fitting fold 2 in PG: retrievable in PG only
  c   training learner (fold 2), q* at T-3d: the training query of the fitting path
  v   validation learner (fold 0), q* at T-3.5d: the validation query
  a'  training learner (fold 3), q* at T-4d (eligible for c and v) and q* at T-2d (after their queries, before T)
  b   training learner (uid 1099, fold 4, last in the index) whose history copies Q's; v2 validation learner
      (fold 0) likewise
Arms: S = full-period rows of the development learners; G = their rows cut at T; PG = G plus the test learners' pre-T
prefixes, one fold per learner. The validation fold is 0 (fitting folds 1-4).
Perturbations, each compared with the base on every query to which the changed record is not available:
  ins_after_query   a highly similar record after Q's query (b, q* at T+3d); compared on queries before T+3d (b is the
                    last learner of the index, so no other doc changes its position, which breaks exact score ties)
  ins_outside_folds a highly similar record of v2 (fold 0, outside the fitting folds; q* at T-0.5d); compared on every
                    query except v2's own later ones
  flip_after_query  only the answer of a's q* record at T+2.5d is changed (eligible peer, not yet available)
  flip_before_T_c   only the answer of a''s q* record at T-2d is changed (after the training query of c, before T)
  flip_before_T_v   only the answer of a3's q* record at T-1.95d is changed (a3, fold 3, copies v's history; after the
                    validation query, before T)
  flip_before_T_balanced  both of the last two at once, one 1 -> 0 and one 0 -> 1 (diagnostic: the counts of correct
                    and wrong answers in the index stay the same)
Compared per query (the real path's own query set of the train, valid and test rows): the ordered top-k list of selected
peers (identified by learner, time and item; the top-k order is the candidate order the model reads), the peer features
(the first 6*dim inputs of the predictor, i.e. the peer block), the target probability; in validation, the
probabilities under each checkpoint and the checkpoint selected by validation AUC; in fitting, the single training
query of c: features, logit, loss and gradient. Tolerance 1e-6, and order and keys must be identical.
Fixture of 12.5: A is eligible only in S and Z only in PG; both pass the three checks (another learner, a training row
of a fitting fold, strictly earlier than the query); every retrieved peer of every query passes them.
Fault detection (the harness must find each fault on its designated query while the real path is unchanged there):
  filter_after_topk  top-k taken before the causal filter;           designated: Q's target, ins_after_query, S
  whole_future_state a doc's state is the state after its whole row; designated: Q's target, flip_after_query, S
  valid_only_leak    validation queries retrieve without the time filter (model selection only); designated: v,
                     flip_before_T_v, S (the test path stays unchanged)
  train_cache_leak   training queries retrieve without the time filter (training cache only); designated: c,
                     flip_before_T_c, S (the test path stays unchanged)
A fault counts as found when it changes its designated query and the harness tells it from the real path there (the
real path is unchanged at that query, or changed differently).
The mutants also drop the wrapper's causal assertion, so that it is the harness, not the wrapper, that finds them.
If a fault is not found, the harness is not sensitive and every row is 'not_verifiable'.
Diagnostic (evidence only, never the status): the same comparisons and faults with the idf weights of the history
similarity set to 1, to show which dependence the comparisons find.

Split metadata of the real arms (per benchmark and arm, all folds): S, no test learner in the training rows; G, every
training interaction before T (gt_info.json of the q = 0.7 arm); PG, every interaction of the training rows before T
and each test learner's prefix in one fold. A violation is a mismatch of the input actually used.

Status of a fit (coordinator decision of 2026-12-13 11:40, registered reading of section 12(b)(c)): the synthetic
result proves a code path for one wrapper version; the binding of each fit to versions is shown from scheduler and file
metadata (binding subcommand: the queue task's enqueue time, the peer cache the fit wrote or loaded, the frozen
prediction's time, and registration/c12/cokt_versions.tsv, the versions that existed with their periods). A fit whose
every possible version has a path 'mismatch' is a 'mismatch' (missing in the causal-retrieval version); a fit that may
have run under a version not accounted for, or under a version not proven, is 'not_verifiable' with the reason. The
reading that requires a contemporaneous credential (every fit 'not_verifiable') is written in each reason as the
sensitivity note of Appendix A; it is not a second verified version. A split-metadata violation of the fit's arm makes
the fit a 'mismatch' whatever version ran.

python -I c12_cokt.py fixtures
python -I c12_cokt.py path  <kit> <work dir> <out dir> [<wrapper version> <arms>]   (torch, the kit's pykt; CPU)
python -I c12_cokt.py fits  <kit> <out dir>                      (split metadata, queue CMD lines, peer caches)
python -I c12_cokt.py binding <kit> <capture_record.tsv> registration/c12/cokt_versions.tsv <out dir>   (metadata)
python -I c12_cokt.py scores <kit> <work dir> <out dir> [<wrapper version> ...]   (12.1 and 12.4 through CoKT; torch)
python -I c12_cokt.py scores-rows <scores evidence> registration/c12          (CoKT rows of 12.1.tsv and 12.4.tsv)
python -I c12_cokt.py rows  <fits evidence> <binding evidence> <out dir> <path evidence> [<path evidence> ...]
                                                                 -> <out dir>/12.5.tsv
"""
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

TOL = 1e-6
DAY = 86_400_000
BASE = 1_500_000_000_000
T_CUT = BASE + 10 * DAY
L = 200
NQ, NC, MC = 40, 8, 2
QSTAR = 39
VAL_FOLD = 0
CHECK = "12.5"
SCOPE = [(b, "S", "") for b in ("algebra2005", "assist2009", "assist2017", "ednet", "nips_task34")] + \
        [(b, "PG", "70") for b in ("algebra2005", "assist2009", "assist2017", "ednet", "nips_task34")] + \
        [(b, "G", "70") for b in ("assist2017", "nips_task34")]
OUT_OF_SCOPE = [("assist2017", "G", "50"), ("assist2017", "G", "80")]
TAG = {"S": "", "G": "_gt{q}", "PG": "_pg{q}u"}
DEFAULTS = {"--W": "50", "--D": "128", "--see_ref": "10", "--upd_every": "100", "--peer_mode": "causal", "--batch": "32",
            "--dim": "48", "--heads": "4", "--seed": "42"}
ANCHOR_DEV = 'dev = "cuda"'
ANCHOR_CUT = "\nupdate_states()\nAUD = "
MUTANTS = {
    "filter_after_topk": [(
        "                S = S.masked_fill(bad, -1e9)\n                k_ = min(K, S.shape[1])\n"
        "                vs, ix = S.topk(k_, dim=1)\n",
        "                k_ = min(K, S.shape[1])\n                vs, ix = S.topk(k_, dim=1)\n"
        "                vs = vs.masked_fill(torch.gather(bad, 1, ix), -1e9)\n")],
    "whole_future_state": [(
        "        for i in range(qb.shape[1]):\n            m = db[:, i] > 0\n            states[db[m, i]] = h[m]\n"
        "            h = net.step_state(h, prob[:, i], sk[:, i], rs[:, i])\n",
        "        hl = torch.zeros(len(qb), a.dim, device=dev)\n"
        "        for i in range(qb.shape[1]):\n            h = net.step_state(h, prob[:, i], sk[:, i], rs[:, i])\n"
        "            hl = torch.where((prob[:, i] > 0).unsqueeze(-1), h, hl)\n"
        "        for i in range(qb.shape[1]):\n            m = db[:, i] > 0\n            states[db[m, i]] = hl[m]\n")],
    "valid_only_leak": [(
        "                    bad |= ~(Dt[sl][None, :] < Tt[:, None])\n",
        "                    bad |= ~(Dt[sl][None, :] < Tt[:, None]) & torch.tensor(I[\"sp\"][tb] != 1, device=dev)[:, None]\n"),
        ('        assert (I["t"][di] < I["t"][tt_]).all(), "a peer lies at or after the predicted interaction"\n',
         "        pass\n")],
    "train_cache_leak": [(
        "                    bad |= ~(Dt[sl][None, :] < Tt[:, None])\n",
        "                    bad |= ~(Dt[sl][None, :] < Tt[:, None]) & torch.tensor(I[\"sp\"][tb] != 0, device=dev)[:, None]\n"),
        ('        assert (I["t"][di] < I["t"][tt_]).all(), "a peer lies at or after the predicted interaction"\n',
         "        pass\n")],
}
DESIGNATED = {"filter_after_topk": ("ins_after_query", "S", "test", "Q"),
              "whole_future_state": ("flip_after_query", "S", "test", "Q"),
              "valid_only_leak": ("flip_before_T_v", "S", "valid", "v"),
              "train_cache_leak": ("flip_before_T_c", "S", "train", "c")}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


# ================================================================================================ comparators (no torch)
def compare_queries(base, pert, keep):
    """base, pert: {query id: {"peers": [peer id or None, ...], "feat": array or None, "prob": float}};
    keep(query id) -> True if the changed record is not available to that query. Returns counts and maxima; the
    comparison passes only if the compared set is not empty, no peer list (keys or order) changed and every feature and
    probability agrees within TOL."""
    ids = sorted(k for k in set(base) & set(pert) if keep(k))
    out = {"n": len(ids), "keys_changed": 0, "order_changed": 0, "max_feat": 0.0, "max_prob": 0.0, "missing": 0,
           "examples": []}
    out["missing"] = sum(1 for k in base if keep(k) and k not in pert)
    for k in ids:
        b, p = base[k], pert[k]
        if set(x for x in b["peers"] if x) != set(x for x in p["peers"] if x):
            out["keys_changed"] += 1
            if len(out["examples"]) < 5:
                out["examples"].append({"query": list(k), "base": [list(x) if x else None for x in b["peers"]],
                                        "perturbed": [list(x) if x else None for x in p["peers"]]})
        elif list(b["peers"]) != list(p["peers"]):
            out["order_changed"] += 1
        if b.get("feat") is not None and p.get("feat") is not None:
            out["max_feat"] = max(out["max_feat"], float(np.max(np.abs(np.asarray(b["feat"]) - np.asarray(p["feat"])))))
        out["max_prob"] = max(out["max_prob"], abs(float(b["prob"]) - float(p["prob"])))
    out["pass"] = bool(out["n"] > 0 and out["missing"] == 0 and out["keys_changed"] == 0 and out["order_changed"] == 0
                       and out["max_feat"] <= TOL and out["max_prob"] <= TOL)
    return out


def three_checks(query, peers, fitting_rows):
    """query: (uid, t, item); peers: [(uid, t, item)]; fitting_rows: set of (uid, t, item) of the training rows of the
    fitting folds. Returns [(peer, another_learner, training_row, strictly_earlier)]."""
    return [(p, p[0] != query[0], p in fitting_rows, p[1] < query[1]) for p in peers if p]


def path_status(results):
    """results: {"sensitive": bool, "comparisons": {name: {"pass": bool}}, "fixture": bool, "harness_error": str|None}"""
    if results.get("harness_error"):
        return "not_verifiable", f"harness could not run the path: {results['harness_error'][:200]}"
    if not results.get("sensitive"):
        return "not_verifiable", "the harness did not detect every injected fault, so a pass would prove nothing"
    bad = sorted(k for k, v in results["comparisons"].items() if not v["pass"])
    if not results.get("fixture"):
        bad.append("fixture of 12.5 (eligibility per arm or the three checks)")
    if bad:
        note = ""
        bal = [v["pass"] for k, v in results["comparisons"].items() if k.startswith("flip_before_T_balanced")]
        if bal and all(bal) and any(k.startswith(("flip_", "ins_")) for k in bad):
            note = ("; two opposite answer changes that keep the counts of correct and wrong answers pass, which points "
                    "to the idf weights of the history similarity, computed over every training interaction including "
                    "those after the query")
        return "mismatch", "selected keys, order, features or probabilities changed for queries to which the changed " \
                           "record is not available, under: " + "; ".join(bad) + note
    return "pass", ""


def fit_status(path_st, split_st, split_why, cfg_why, cache_why):
    """registered reading of 12(c): binding not shown -> not_verifiable unless the input itself is wrong"""
    if split_st == "mismatch":
        return "mismatch", f"split metadata of this arm: {split_why}"
    why = (f"code path status {path_st}; the binding of this fit to the tested kt17_cokt.py version and to its peer "
           f"cache is not shown by a contemporaneous credential (section 12(c); inventory of section 12); "
           f"split metadata {split_st}{': ' + split_why if split_why else ''}; {cfg_why}; {cache_why}; "
           f"sensitivity without the binding: {path_st if split_st == 'pass' else 'not_verifiable'}")
    return "not_verifiable", why


def sensitive(mutant_results):
    """every mutant changes its designated query, and the harness tells the mutant from the real path there (the real
    path is unchanged at that query, or its result there differs from the mutant's)"""
    return all(m.get("designated_changed") and (m.get("real_designated_unchanged") or m.get("differs_from_real"))
               for m in mutant_results.values()) and len(mutant_results) == len(MUTANTS)


def fixtures():
    ok = []

    def chk(name, c):
        ok.append(bool(c)); print(f"  {'PASS' if c else 'FAIL'}  {name}")
    f = np.zeros(3)
    base = {("q1",): {"peers": [(1, 5, 2), (2, 4, 2), None], "feat": f, "prob": 0.4},
            ("q2",): {"peers": [(3, 1, 2)], "feat": f, "prob": 0.6}}
    same = json.loads(json.dumps({k[0]: v for k, v in base.items()}, default=lambda x: x.tolist()))
    same = {(k,): {"peers": [tuple(x) if x else None for x in v["peers"]], "feat": np.array(v["feat"]), "prob": v["prob"]}
            for k, v in same.items()}
    chk("identical peers, features and probabilities pass", compare_queries(base, same, lambda k: True)["pass"])
    sw = {k: dict(v) for k, v in same.items()}; sw[("q1",)] = dict(sw[("q1",)], peers=[(2, 4, 2), (1, 5, 2), None])
    r = compare_queries(base, sw, lambda k: True)
    chk("same keys in another order fail (candidate order)", not r["pass"] and r["order_changed"] == 1 and r["keys_changed"] == 0)
    nk = {k: dict(v) for k, v in same.items()}; nk[("q1",)] = dict(nk[("q1",)], peers=[(1, 5, 2), (9, 9, 2), None])
    chk("one selected key replaced fails", compare_queries(base, nk, lambda k: True)["keys_changed"] == 1)
    ft = {k: dict(v) for k, v in same.items()}; ft[("q2",)] = dict(ft[("q2",)], feat=np.array([0, 2e-6, 0]))
    chk("a peer feature off by 2e-6 fails, 5e-7 passes", not compare_queries(base, ft, lambda k: True)["pass"] and
        compare_queries(base, {**ft, ("q2",): dict(ft[("q2",)], feat=np.array([0, 5e-7, 0]))}, lambda k: True)["pass"])
    chk("queries to which the record is available are not compared", compare_queries(base, nk, lambda k: k != ("q1",))["pass"])
    chk("an empty comparison does not pass", not compare_queries(base, same, lambda k: False)["pass"])
    q = (100, 50, 39)
    fit = {(101, 40, 39), (102, 49, 39)}
    tc = three_checks(q, [(101, 40, 39), (100, 30, 39), (103, 45, 39), (102, 60, 39)], fit | {(102, 60, 39)})
    chk("three checks: another learner / training row / strictly earlier", [t[1:] for t in tc] ==
        [(True, True, True), (False, False, True), (True, False, True), (True, True, False)])
    good = {"sensitive": True, "fixture": True, "comparisons": {"a": {"pass": True}}}
    chk("path status pass / mismatch / insensitive harness -> not_verifiable",
        path_status(good)[0] == "pass" and path_status(dict(good, comparisons={"a": {"pass": False}}))[0] == "mismatch"
        and path_status(dict(good, sensitive=False))[0] == "not_verifiable"
        and path_status(dict(good, fixture=False))[0] == "mismatch")
    st, why = fit_status("pass", "pass", "", "cfg default", "cache c")
    chk("a fit without a binding credential is not_verifiable with the path status as sensitivity",
        st == "not_verifiable" and why.endswith("sensitivity without the binding: pass"))
    chk("a split-metadata violation makes the fit a mismatch", fit_status("pass", "mismatch", "3 rows after T", "", "")[0] == "mismatch")
    mut = {m: {"designated_changed": True, "real_designated_unchanged": True} for m in MUTANTS}
    chk("harness sensitive only if every fault is found on its designated query and the real path is unchanged there",
        sensitive(mut) and not sensitive(dict(mut, whole_future_state={"designated_changed": False, "real_designated_unchanged": True}))
        and not sensitive(dict(mut, valid_only_leak={"designated_changed": True, "real_designated_unchanged": False,
                                                     "differs_from_real": False})))
    V = [{"sha256": "a", "from": 10.0, "until": 20.0, "runs_pg": "no"}, {"sha256": "b", "from": 20.0, "until": float("inf"), "runs_pg": "yes"}]
    ids = lambda r: [v["sha256"] for v in r[0]]                # noqa: E731
    chk("binding: a start window inside one version's period binds to it; across the change, to both",
        ids(bind_fit("S", 12, 15, V)) == ["a"] and ids(bind_fit("S", 18, 25, V)) == ["a", "b"] and bind_fit("S", 18, 25, V)[1])
    chk("binding: a window before every version accounted for is not accounted",
        not bind_fit("S", 5, 12, V)[1] and not bind_fit("S", 5, 8, V)[1])
    chk("binding: a completed PG fit excludes a version that cannot run PG; if only such versions remain, not accounted",
        ids(bind_fit("PG", 18, 25, V)) == ["b"] and not bind_fit("PG", 12, 15, V)[1])
    Vg = [dict(V[0], until=18.0), V[1]]
    chk("binding: a window that meets a gap between versions is not accounted", not bind_fit("S", 17, 19, Vg)[1]
        and bind_fit("S", 12, 15, Vg)[1])
    chk("each mutant substitution is defined on text of the wrapper",
        all(len(v) >= 1 and all(a != b for a, b in v) for v in MUTANTS.values()))
    print(f"{sum(ok)} of {len(ok)} fixtures pass"); print("C12_COKT_FIXTURES_" + ("PASS" if all(ok) else "FAIL"))
    return all(ok)


# ================================================================================================ synthetic data
def _random_events(rng, n, t0, t1):
    t = np.sort(rng.integers(int(t0), int(t1), size=n))
    t = t + np.arange(n)                                       # strictly increasing within the learner
    q = rng.integers(0, NQ - 2, size=n)                         # q* and its neighbour are never drawn at random
    r = (rng.random(n) < 0.55 + 0.3 * (q % 2)).astype(int)
    return [(int(a), int(b), int(c)) for a, b, c in zip(t, q, r)]


def raw_learners(seed=20261213):
    """{uid: {"fold": dev fold or None for test learners, "pg_fold": fold in PG (test learners), "ev": [(t, q, r)]}}"""
    rng = np.random.default_rng(seed)
    D = lambda x: int(T_CUT + x * DAY)                          # noqa: E731

    def copy(ev, before, shift):
        return [(t + shift, q, r) for t, q, r in ev if t < before]
    L_ = {}
    q_hist = _random_events(rng, 100, BASE + DAY, D(1.4))
    L_[9000] = {"fold": None, "pg_fold": 1, "ev": q_hist + [(D(1.5), QSTAR, 1)] + _random_events(rng, 20, D(1.6), D(4))}
    L_[9001] = {"fold": None, "pg_fold": 2, "ev": copy(q_hist, D(-1.1), 4) + [(D(-1.0), QSTAR, 0)]
                + _random_events(rng, 30, D(-0.9), D(5))}
    for u in range(9002, 9008):
        L_[u] = {"fold": None, "pg_fold": u % 5, "ev": _random_events(rng, int(rng.integers(40, 120)), BASE, D(8))}
    L_[1001] = {"fold": 1, "ev": copy(q_hist, D(0.4), 3) + [(D(0.5), QSTAR, 1)] + _random_events(rng, 10, D(0.6), D(2.4))
                + [(D(2.5), QSTAR, 1)] + _random_events(rng, 10, D(2.6), D(6))}
    c_hist = _random_events(rng, 60, BASE, D(-3.1))
    L_[1002] = {"fold": 2, "ev": c_hist + [(D(-3.0), QSTAR, 1)] + _random_events(rng, 30, D(-2.9), D(5))}
    L_[1003] = {"fold": 3, "ev": sorted(copy(c_hist, D(-3.0), 5) + [(D(-4.0), QSTAR, 1), (D(-2.0), QSTAR, 1)]
                                        + _random_events(rng, 20, D(-1.9), D(5)))}
    L_[1099] = {"fold": 4, "ev": copy(q_hist, D(9), 1)}       # b: last training learner, so an inserted record shifts no other doc index
    v_hist = _random_events(rng, 60, BASE, D(-3.6))
    L_[1005] = {"fold": 0, "ev": v_hist + [(D(-3.5), QSTAR, 0)] + _random_events(rng, 20, D(-3.4), D(5))}
    L_[1023] = {"fold": 3, "ev": sorted(copy(v_hist, D(-3.5), 5) + [(D(-4.2), QSTAR, 0), (D(-1.95), QSTAR, 0)]
                                        + _random_events(rng, 20, D(-1.8), D(5)))}
    L_[1010] = {"fold": 0, "ev": copy(q_hist, D(-0.5), 2)}
    for u in list(range(1006, 1010)) + list(range(1011, 1023)) + list(range(1024, 1030)):
        ev = _random_events(rng, int(rng.integers(40, 150)), BASE, D(8))
        if 1011 <= u <= 1022:                                    # other q* records, after the pre-T queries of c and v
            ev = sorted([e for e in ev if abs(e[0] - D(-1.5 + 0.1 * (u - 1011))) > 1000] + [(D(-1.5 + 0.1 * (u - 1011)), QSTAR, int(u % 2))])
        L_[u] = {"fold": u % 5, "ev": ev}
    for u, v in L_.items():
        ts = [e[0] for e in v["ev"]]
        assert ts == sorted(ts) and len(set(ts)) == len(ts), u
    return L_


SPECIAL = {"Q": (9000, 1.5), "A": (1001, 0.5), "Z": (9001, -1.0), "c": (1002, -3.0), "v": (1005, -3.5),
           "a2_early": (1003, -4.0), "a2_late": (1003, -2.0), "a3_late": (1023, -1.95), "a_late": (1001, 2.5)}


def special_id(name):
    u, d = SPECIAL[name]
    return (u, int(T_CUT + d * DAY), QSTAR)


VARIANTS = {"base": None,
            "ins_after_query": {"op": "insert", "records": [(1099, int(T_CUT + 3 * DAY), 1)], "rule": "before"},
            "ins_outside_folds": {"op": "insert", "records": [(1010, int(T_CUT - 0.5 * DAY), 1)], "rule": "never"},
            "flip_after_query": {"op": "flip", "records": [(1001, int(T_CUT + 2.5 * DAY))], "rule": "before"},
            "flip_before_T_c": {"op": "flip", "records": [(1003, int(T_CUT - 2.0 * DAY))], "rule": "before"},
            "flip_before_T_v": {"op": "flip", "records": [(1023, int(T_CUT - 1.95 * DAY))], "rule": "before"},
            "flip_before_T_balanced": {"op": "flip", "records": [(1003, int(T_CUT - 2.0 * DAY)), (1023, int(T_CUT - 1.95 * DAY))],
                                       "rule": "before"}}
# flip_before_T_balanced changes two answers in opposite directions (1 -> 0 and 0 -> 1), so the counts of correct and
# wrong answers in the index are unchanged; it separates a dependence through those counts (the idf weights of the
# history similarity) from any other dependence on answers not yet available.


def apply_variant(L_, var):
    L2 = {u: dict(v, ev=list(v["ev"])) for u, v in L_.items()}
    if var is None:
        return L2
    for rec in var["records"]:
        ev = L2[rec[0]]["ev"]
        if var["op"] == "insert":
            ev.append((rec[1], QSTAR, rec[2])); ev.sort()
        else:
            i = next(i for i, e in enumerate(ev) if e[0] == rec[1] and e[1] == QSTAR)
            ev[i] = (ev[i][0], ev[i][1], 1 - ev[i][2])
    return L2


def keep_rule(var):
    if var is None:
        return lambda k: True
    t0 = min(r[1] for r in var["records"])
    if var["rule"] == "before":
        return lambda k: k[1] < t0
    us = {r[0] for r in var["records"]}
    return lambda k: not (k[0] in us and k[1] >= t0)


def _row(fold, uid, ev):
    n = len(ev); pad = L - n
    assert 1 <= n <= L
    seqs = lambda v: ",".join(str(int(x)) for x in v)           # noqa: E731
    conc = [str(q % NC) + (f"_{(q + 3) % NC}" if q % 3 == 0 else "") for _t, q, _r in ev]
    return {"fold": fold, "uid": uid, "questions": seqs([q for _t, q, _r in ev] + [-1] * pad),
            "concepts": ",".join(conc + ["-1"] * pad), "responses": seqs([r for _t, _q, r in ev] + [-1] * pad),
            "timestamps": seqs([t for t, _q, _r in ev] + [-1] * pad), "usetimes": seqs([1000] * n + [-1] * pad),
            "selectmasks": seqs([1] * n + [-1] * pad)}


def write_arms(L_, root):
    """S, G and PG datasets of one variant under root; returns {arm: (dataset name, dir)}"""
    import pandas as pd
    cols = ["fold", "uid", "questions", "concepts", "responses", "timestamps", "usetimes", "selectmasks"]
    dev = {u: v for u, v in L_.items() if v["fold"] is not None}
    test = {u: v for u, v in L_.items() if v["fold"] is None}
    test_rows = [_row(-1, u, v["ev"]) for u, v in sorted(test.items())]
    arms = {}
    for arm, ds in (("S", "cx"), ("G", "cx_gt70"), ("PG", "cx_pg70u")):
        tv = []
        for u, v in sorted(dev.items()):
            ev = v["ev"] if arm == "S" else [e for e in v["ev"] if e[0] < T_CUT]
            if len(ev) >= 3:
                tv.append(_row(v["fold"], u, ev))
        if arm == "PG":
            for u, v in sorted(test.items()):
                ev = [e for e in v["ev"] if e[0] < T_CUT]
                if len(ev) >= 3:
                    tv.append(_row(v["pg_fold"], u, ev))
        d = Path(root) / ds; d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(tv, columns=cols).to_csv(d / "train_valid_sequences_quelevel.csv", index=False)
        pd.DataFrame(test_rows, columns=cols).to_csv(d / "test_sequences_quelevel.csv", index=False)
        pd.DataFrame(test_rows, columns=cols).to_csv(d / "test_window_sequences_quelevel.csv", index=False)
        arms[arm] = (ds, d)
    return arms


# ================================================================================================ real-path execution
DIAG_NO_IDF = [("    idf = torch.tensor(np.log1p(is_doc.sum() / (1.0 + cnt)), dtype=torch.float32)\n",
                "    idf = torch.ones(V, dtype=torch.float32)  # diagnostic only: idf weights removed\n")]
_EXTRA = []                                                      # substitutions of the diagnostic run (never of the check)


def executed_text(script, mutant=None):
    src = Path(script).read_text(encoding="utf-8")
    if src.count(ANCHOR_DEV) != 1 or src.count(ANCHOR_CUT) != 1:
        raise RuntimeError("anchor lines not found exactly once in the wrapper")
    exe = src.replace(ANCHOR_DEV, 'dev = "cpu"')
    for old, new in list(_EXTRA) + list(MUTANTS[mutant] if mutant else ()):
        if exe.count(old) != 1:
            raise RuntimeError(f"mutant {mutant}: text not found exactly once")
        exe = exe.replace(old, new)
    exe = exe[:exe.index(ANCHOR_CUT)] + "\n"
    return src, exe


def run_prefix(script, repo, ds, cache, mutant=None):
    src, exe = executed_text(script, mutant)
    argv = [str(script), str(repo), ds, str(VAL_FOLD), "--cache", str(cache), "--out", str(Path(cache).parent / "out")]
    old_argv, old_cwd = sys.argv, os.getcwd(); sys.argv = argv
    g = {"__name__": "__main__", "__file__": str(script)}
    try:
        exec(compile(exe, str(script), "exec"), g)
    finally:
        sys.argv = old_argv; os.chdir(old_cwd)
    return g, sha_bytes(src.encode()), sha_bytes(exe.encode())


def identities(g):
    """query ids per split and row/pos, and doc id -> peer id"""
    R = g["RAW"]; out = {}
    for sp in ("train", "valid", "test"):
        q, t, u = R[sp]["q"], R[sp]["t"], R[sp]["uid"]
        out[sp] = {(i, p): (int(u[i]), int(t[i, p]), int(q[i, p])) for i in range(q.shape[0]) for p in range(q.shape[1]) if q[i, p] >= 0}
    did = g["PE"]["docid_train"]; tr = R["train"]
    docs = {int(did[i, p]): (int(tr["uid"][i]), int(tr["t"][i, p]), int(tr["q"][i, p]))
            for i in range(did.shape[0]) for p in range(did.shape[1]) if did[i, p] > 0}
    fitting = set(docs.values())
    return out, docs, fitting


def collect(g, split):
    """{query id: {"peers": [...], "feat": peer block, "prob", "logit", "row", "pos"}} for every masked position"""
    import torch
    ids, docs, _fit = identities(g)
    net = g["net"]; feats = []
    hk = net.predictor.register_forward_hook(lambda mod, inp, out: feats.append(inp[0].detach().clone()))
    net.eval()
    try:
        with torch.no_grad():
            ds_ = g["Idx"](g["DS"][split])
            d, idx = next(iter(torch.utils.data.DataLoader(ds_, batch_size=len(ds_), shuffle=False)))
            z, y, m = g["forward"](d, idx, split)
    finally:
        hk.remove()
    Fm = torch.stack(feats, 1)                                   # (B, L, 9 dim), step i = position i
    dim = g["a"].dim; P = g["PE"]["peers_" + split]; out = {}
    zz = z.cpu().numpy().astype(np.float64); mm = m.cpu().numpy()
    for bi, i in enumerate(idx.numpy()):
        for p in range(1, zz.shape[1] + 1):
            if not mm[bi, p - 1]:
                continue
            k = ids[split].get((int(i), p))
            if k is None:
                continue
            out[k] = {"peers": [docs.get(int(x)) if x > 0 else None for x in P[i, p]],
                      "feat": Fm[bi, p, :6 * dim].cpu().numpy().astype(np.float64), "logit": float(zz[bi, p - 1]),
                      "prob": float(1 / (1 + np.exp(-zz[bi, p - 1]))), "row": int(i), "pos": p}
    return out


def single_train_query(g, qid):
    """features, logit, loss and gradient of one training query (identified by learner, time, item)"""
    import torch
    import torch.nn.functional as F_
    ids, _d, _f = identities(g)
    (i, p) = next(k for k, v in ids["train"].items() if v == qid)
    net = g["net"]; net.train(); feats = []
    hk = net.predictor.register_forward_hook(lambda mod, inp, out: feats.append(inp[0]))
    try:
        sub = torch.utils.data.Subset(g["Idx"](g["DS"]["train"]), [i])
        d, idx = next(iter(torch.utils.data.DataLoader(sub, batch_size=1, shuffle=False)))
        z, y, m = g["forward"](d, idx, "train")
        assert bool(m[0, p - 1]), "the training query is not a supervised position"
        loss = F_.binary_cross_entropy_with_logits(z[0, p - 1], y[0, p - 1])
        net.zero_grad(); loss.backward()
        grad = torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten() for q in net.parameters()])
    finally:
        hk.remove()
    dim = g["a"].dim
    return {"feat": feats[p][0, :6 * dim].detach().numpy().astype(np.float64), "logit": float(z[0, p - 1]),
            "loss": float(loss), "grad": grad.detach().numpy().astype(np.float64)}


def evaluate_all(g, ckpts):
    """per checkpoint: train/valid/test collections (states recomputed by the real update_states)"""
    res = {}
    for name, sd in ckpts.items():
        g["net"].load_state_dict(sd); g["update_states"]()
        res[name] = {sp: collect(g, sp) for sp in ("train", "valid", "test")}
        res[name]["train_query"] = single_train_query(g, special_id("c"))
    return res


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    if y.min() == y.max():
        return float("nan")
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                       # mid-ranks for ties
        w = s == v; r[w] = r[w].mean()
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def compare_variant(E0, E1, var, labels0):
    keep = keep_rule(var); out = {}
    for ck in E0:
        for sp in ("train", "valid", "test"):
            out[f"{ck}:{sp}"] = compare_queries(E0[ck][sp], E1[ck][sp], keep)
        a, b = E0[ck]["train_query"], E1[ck]["train_query"]
        tq = {"max_feat": float(np.max(np.abs(a["feat"] - b["feat"]))), "logit": abs(a["logit"] - b["logit"]),
              "loss": abs(a["loss"] - b["loss"]), "max_grad": float(np.max(np.abs(a["grad"] - b["grad"])))}
        cq = special_id("c")
        tq["pass"] = (not keep(cq)) or all(v <= TOL for v in tq.values())
        tq["applies"] = bool(keep(cq))
        out[f"{ck}:train_query"] = tq
    sel = {}
    common = sorted(k for k in E0["ck0"]["valid"] if keep(k) and k in E1["ck0"]["valid"] and k in labels0)
    y = [labels0[k] for k in common]
    for tag, E in (("base", E0), ("perturbed", E1)):
        aucs = {ck: auc(y, [E[ck]["valid"][k]["prob"] for k in common]) for ck in sorted(E)}
        sel[tag] = {"auc": aucs, "selected": max(sorted(aucs), key=lambda c: (aucs[c] if aucs[c] == aucs[c] else -1.0))}
    out["selection"] = {"pass": sel["base"]["selected"] == sel["perturbed"]["selected"], **sel}
    return out


def designated_changed(E0, E1, sp, name):
    k = special_id(name)
    if sp == "train":
        a, b = E0["ck1"]["train_query"], E1["ck1"]["train_query"]
        return bool(np.max(np.abs(a["feat"] - b["feat"])) > TOL or abs(a["logit"] - b["logit"]) > TOL
                    or np.max(np.abs(a["grad"] - b["grad"])) > TOL)
    a, b = E0["ck1"][sp].get(k), E1["ck1"][sp].get(k)
    if a is None or b is None:
        return True
    return bool(list(a["peers"]) != list(b["peers"]) or np.max(np.abs(a["feat"] - b["feat"])) > TOL
                or abs(a["prob"] - b["prob"]) > TOL)


def path_run(kit, work, outdir, script=None, arms="S,G,PG"):
    """script: the wrapper version to test (default <kit>/ours/kt17_cokt.py); arms: the arms to run (a version that
    cannot run an arm, as the pre-pgscope version cannot run PG, is tested on the others and the PG attempt is
    recorded in pg_attempt)"""
    import torch
    kit, work, outdir = Path(kit), Path(work).resolve(), Path(outdir); work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    script = Path(script) if script else kit / "ours" / "kt17_cokt.py"
    ARMS_RUN = tuple(a for a in ("S", "G", "PG") if a in arms.split(","))
    repo = work / "repo"
    if not repo.exists():
        (repo / "configs").mkdir(parents=True); (repo / "examples").mkdir()
        os.symlink(kit / "pykt-toolkit" / "pykt", repo / "pykt")
    raw = raw_learners()
    conf, arms_by_var = {}, {}
    for vname, var in VARIANTS.items():
        arms = write_arms(apply_variant(raw, var), work / "data" / vname)
        arms_by_var[vname] = arms
        for arm, (ds, d) in arms.items():
            conf[ds if vname == "base" else f"{ds}_{vname}"] = {
                "dpath": str(d), "num_q": NQ, "num_c": NC, "input_type": ["questions", "concepts"], "min_seq_len": 3,
                "maxlen": L, "emb_path": "", "folds": [0, 1, 2, 3, 4], "max_concepts": MC,
                "train_valid_file_quelevel": "train_valid_sequences_quelevel.csv",
                "test_file_quelevel": "test_sequences_quelevel.csv",
                "test_window_file_quelevel": "test_window_sequences_quelevel.csv"}
    (repo / "configs" / "data_config.json").write_text(json.dumps(conf), encoding="utf-8")

    def ds_name(vname, arm):
        ds = arms_by_var[vname][arm][0]
        return ds if vname == "base" else f"{ds}_{vname}"
    ev = {"script": str(script), "arms": list(ARMS_RUN), "torch": torch.__version__, "config": {k: v for k, v in DEFAULTS.items()},
          "timeline": {k: list(special_id(k)) for k in SPECIAL}, "T": T_CUT}
    try:
        # checkpoints: initial weights, and 20 Adam steps on the base S data
        g, sha, sha_exe = run_prefix(script, repo, ds_name("base", "S"), work / "cache_ck" / "c.npz")
        ev["script_sha256"], ev["executed_sha256"] = sha, sha_exe     # SHA-256 of the text as read (newlines normalised)
        ev["script_file_sha256"] = sha_file(script)                    # SHA-256 of the file bytes (the version's identity)
        ck0 = {k: v.detach().clone() for k, v in g["net"].state_dict().items()}
        import torch.nn.functional as F_
        g["update_states"](); g["net"].train(); steps = 0
        for d, idx in torch.utils.data.DataLoader(g["Idx"](g["DS"]["train"]), batch_size=8, shuffle=False):
            z, y, m = g["forward"](d, idx, "train")
            loss = F_.binary_cross_entropy_with_logits(z[m], y[m])
            g["opt"].zero_grad(); loss.backward(); g["opt"].step(); steps += 1
            if steps >= 20:
                break
        ck1 = {k: v.detach().clone() for k, v in g["net"].state_dict().items()}
        CK = {"ck0": ck0, "ck1": ck1}
        ev["checkpoints"] = {"ck0": "initial weights (torch seed 42)", "ck1": f"after {steps} Adam steps on the base S data"}
        E = {}; G = {}
        for vname in VARIANTS:
            for arm in ARMS_RUN:
                gg, _s, _e = run_prefix(script, repo, ds_name(vname, arm), work / f"cache_{vname}_{arm}" / "c.npz")
                E[(vname, arm)] = evaluate_all(gg, CK); G[(vname, arm)] = gg
        # cache: a second execution loads the cache written by the first
        cache_ok = {}
        for arm in ARMS_RUN:
            g2, _s, _e = run_prefix(script, repo, ds_name("base", arm), work / f"cache_base_{arm}" / "c.npz")
            g1 = G[("base", arm)]
            cache_ok[arm] = all(np.array_equal(g1["PE"][k], g2["PE"][k]) for k in g1["PE"]) and \
                all(torch.equal(g1["PEERS"][k], g2["PEERS"][k]) for k in g1["PEERS"])
        ev["cache_reload_equal"] = cache_ok
        # fixture of 12.5 and the three checks on the base data
        fx = {}; all_three = {}
        for arm in ARMS_RUN:
            gb = G[("base", arm)]; _ids, _docs, fitting = identities(gb)
            sel = E[("base", arm)]["ck1"]["test"][special_id("Q")]["peers"]
            fx[arm] = {"A_selected": special_id("A") in sel, "Z_selected": special_id("Z") in sel,
                       "peers_of_Q_target": [list(p) if p else None for p in sel],
                       "last_event_used_per_peer": [{"peer": list(p), "key_events_before": p[1], "value_event": p[1],
                                                     "query_time": special_id("Q")[1]} for p in sel if p],
                       "three_checks_Q": [list(map(bool, t[1:])) for t in three_checks(special_id("Q"), sel, fitting)]}
            bad = 0; n = 0
            for sp in ("train", "valid", "test"):
                for k, v in E[("base", arm)]["ck1"][sp].items():
                    for t in three_checks(k, v["peers"], fitting):
                        n += 1; bad += not all(t[1:])
            all_three[arm] = {"peers": n, "failing": bad}
        fixture_ok = (fx["S"]["A_selected"] and not fx["S"]["Z_selected"]
                      and ("PG" not in fx or (fx["PG"]["Z_selected"] and not fx["PG"]["A_selected"]))
                      and not fx["G"]["A_selected"] and not fx["G"]["Z_selected"]
                      and all(all(all(t) for t in fx[a]["three_checks_Q"]) for a in fx)
                      and all(v["failing"] == 0 and v["peers"] > 0 for v in all_three.values())
                      and all(cache_ok.values()))
        ev["fixture"] = {"per_arm": fx, "three_checks_all_queries": all_three, "pass": bool(fixture_ok)}
        labels = {}
        for arm in ARMS_RUN:
            R = G[("base", arm)]["RAW"]["valid"]
            labels[arm] = {(int(R["uid"][i]), int(R["t"][i, p]), int(R["q"][i, p])): int(R["r"][i, p])
                           for i in range(R["q"].shape[0]) for p in range(R["q"].shape[1]) if R["q"][i, p] >= 0}
        comps = {}
        for vname, var in VARIANTS.items():
            if var is None:
                continue
            for arm in ARMS_RUN:
                c = compare_variant(E[("base", arm)], E[(vname, arm)], var, labels[arm])
                comps[f"{vname}|{arm}"] = c
        ev["comparisons"] = {k: {kk: {x: y for x, y in vv.items() if x != "examples"} | ({"examples": vv["examples"]} if vv.get("examples") else {})
                                 for kk, vv in v.items()} for k, v in comps.items()}
        summary = {}
        for k, v in comps.items():
            summary[k] = {"pass": all(x["pass"] for x in v.values())}
        ev["comparison_pass"] = summary
        # mutants
        mres = {}
        for mname, (vname, arm, sp, qname) in DESIGNATED.items():
            gm0, _s, se0 = run_prefix(script, repo, ds_name("base", arm), work / f"cache_m_{mname}_base" / "c.npz", mname)
            Em0 = evaluate_all(gm0, CK)
            gm1, _s, se1 = run_prefix(script, repo, ds_name(vname, arm), work / f"cache_m_{mname}_{vname}" / "c.npz", mname)
            Em1 = evaluate_all(gm1, CK)
            test_unchanged = compare_queries(Em0["ck1"]["test"], Em1["ck1"]["test"], keep_rule(VARIANTS[vname]))["pass"]
            mres[mname] = {"executed_sha256": se0, "variant": vname, "arm": arm, "path": sp, "query": list(special_id(qname)),
                           "designated_changed": designated_changed(Em0, Em1, sp, qname),
                           "real_designated_unchanged": not designated_changed(E[("base", arm)], E[(vname, arm)], sp, qname),
                           "test_path_unchanged_under_mutant": bool(test_unchanged),
                           "differs_from_real": designated_changed(E[(vname, arm)], Em1, sp, qname)}
        if "PG" not in ARMS_RUN:
            try:
                run_prefix(script, repo, ds_name("base", "PG"), work / "cache_pg_attempt" / "c.npz")
                ev["pg_attempt"] = "the PG arm ran"
            except AssertionError as e_:
                ev["pg_attempt"] = f"the PG arm stops in retrieve(): AssertionError {e_}"
        ev["mutants"] = mres
        ev["sensitive"] = sensitive(mres)
        # diagnostic (not part of the status): the same suite with the idf weights of the history similarity removed
        _EXTRA[:] = DIAG_NO_IDF
        try:
            Ed = {}
            for vname in VARIANTS:
                for arm in ARMS_RUN:
                    gg, _s, sed = run_prefix(script, repo, ds_name(vname, arm), work / f"cache_d_{vname}_{arm}" / "c.npz")
                    Ed[(vname, arm)] = evaluate_all(gg, CK)
            dcomp, dex = {}, {}
            for v in VARIANTS:
                if not VARIANTS[v]:
                    continue
                for a_ in ARMS_RUN:
                    cv = compare_variant(Ed[("base", a_)], Ed[(v, a_)], VARIANTS[v], labels[a_])
                    dcomp[f"{v}|{a_}"] = all(x["pass"] for x in cv.values())
                    if not dcomp[f"{v}|{a_}"]:
                        dex[f"{v}|{a_}"] = {kk: {x: y for x, y in vv.items() if x in ("n", "keys_changed", "order_changed", "max_feat",
                                                                                      "max_prob", "examples")}
                                            for kk, vv in cv.items() if kk.startswith("ck1") and not vv.get("pass", True)}
            dm = {}
            for mname, (vname, arm, sp, qname) in DESIGNATED.items():
                g0, _s, _e = run_prefix(script, repo, ds_name("base", arm), work / f"cache_dm_{mname}_base" / "c.npz", mname)
                E0 = evaluate_all(g0, CK)
                g1, _s, _e = run_prefix(script, repo, ds_name(vname, arm), work / f"cache_dm_{mname}_{vname}" / "c.npz", mname)
                E1 = evaluate_all(g1, CK)
                dm[mname] = {"designated_changed": designated_changed(E0, E1, sp, qname),
                             "real_designated_unchanged": not designated_changed(Ed[("base", arm)], Ed[(vname, arm)], sp, qname),
                             "test_path_unchanged_under_mutant": bool(compare_queries(E0["ck1"]["test"], E1["ck1"]["test"],
                                                                                      keep_rule(VARIANTS[vname]))["pass"])}
            ev["diagnostic_without_idf"] = {"executed_sha256": sed, "comparison_pass": dcomp, "mutants": dm, "failing": dex,
                                            "note": "diagnostic only; the check's status uses the wrapper as it is"}
        finally:
            _EXTRA[:] = []
        ev["harness_error"] = None
    except Exception as e:                                       # a harness failure is not a finding about the path
        import traceback
        ev["harness_error"] = repr(e)[:500]; ev["traceback"] = traceback.format_exc()[-3000:]
        ev.setdefault("sensitive", False); ev.setdefault("comparison_pass", {}); ev.setdefault("fixture", {"pass": False})
    per_arm = {}
    for arm in ARMS_RUN:
        res = {"harness_error": ev.get("harness_error"), "sensitive": ev.get("sensitive"),
               "fixture": ev.get("fixture", {}).get("pass"),
               "comparisons": {k: v for k, v in ev.get("comparison_pass", {}).items() if k.endswith("|" + arm)}}
        per_arm[arm] = path_status(res)
    ev["path_status"] = {a: list(v) for a, v in per_arm.items()}
    ev["check_script_sha256"] = sha_file(__file__)
    outdir.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(ev, indent=1, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    (outdir / "c12_cokt_path_evidence.json").write_text(txt, encoding="utf-8")
    print("path status", json.dumps(ev["path_status"]), "sensitive", ev.get("sensitive"), "fixture", ev.get("fixture", {}).get("pass"))
    print("C12_COKT_PATH_DONE")


# ================================================================================================ real fits: metadata only
def _times(cell):
    return [float(x) for x in str(cell).split(",") if x not in ("-1", "-1.0", "")]


def split_meta(kit, bench, arm):
    """S: no test learner in the training rows; G: every training interaction before T; PG: every training interaction
    before T and each test learner in one fold. Reads uid, fold and time columns only."""
    import pandas as pd
    kit = Path(kit)
    ds = bench + TAG[arm].format(q="70")
    dc = json.loads((kit / "pykt-toolkit" / "configs" / "data_config.json").read_text(encoding="utf-8"))[ds]
    dp = Path(dc["dpath"]); dp = dp if dp.is_absolute() else (kit / "pykt-toolkit" / "examples" / dp)
    tvf, tef = dp / dc["train_valid_file_quelevel"], dp / dc["test_file_quelevel"]
    head = pd.read_csv(tvf, nrows=0).columns
    tcol = "timestamps" if "timestamps" in head else ("asof_time" if "asof_time" in head else None)
    tsrc = tvf
    if tcol is None and bench == "assist2009":
        tsrc = kit / "ours_data" / "assist2009_asof" / dc["train_valid_file_quelevel"]; tcol = "asof_time"
    tv = pd.read_csv(tvf, usecols=["uid", "fold"])
    test_uids = set(pd.read_csv(tef, usecols=["uid"])["uid"].tolist())
    out = {"dataset": ds, "train_valid_sha256": sha_file(tvf), "test_sha256": sha_file(tef), "time_column": tcol,
           "time_source": str(tsrc.relative_to(kit)) if tcol else None}
    T = json.loads((kit / "pykt-toolkit" / "data" / f"{bench}_gt70" / "gt_info.json").read_text())["T"]
    out["T"] = T
    tu = tv["uid"].isin(test_uids)
    out["test_learners_in_training_rows"] = int(tv.loc[tu, "uid"].nunique())
    probs = []
    if arm == "S":
        if out["test_learners_in_training_rows"]:
            probs.append(f"{out['test_learners_in_training_rows']} test learners in the training rows")
    else:
        if tcol is None:
            return dict(out, status="not_verifiable", reason="no time column for the training rows")
        tt = pd.read_csv(tsrc, usecols=[tcol])[tcol]
        if len(tt) != len(tv):
            return dict(out, status="not_verifiable", reason="time source rows differ from the training rows")
        late = 0; n = 0
        for s in tt.astype(str):
            v = _times(s); n += len(v); late += sum(1 for x in v if x >= T)
        out["interactions"] = n; out["at_or_after_T"] = late
        if late:
            probs.append(f"{late} training interactions at or after T")
        if arm == "PG":
            folds = tv.loc[tu].groupby("uid")["fold"].nunique()
            out["test_learners_multi_fold"] = int((folds > 1).sum())
            if out["test_learners_multi_fold"]:
                probs.append(f"{out['test_learners_multi_fold']} test learners in more than one fold")
        elif out["test_learners_in_training_rows"]:
            probs.append(f"{out['test_learners_in_training_rows']} test learners in the training rows")
    out["status"] = "mismatch" if probs else "pass"; out["reason"] = "; ".join(probs)
    return out


def queue_cmd(kit, name):
    """CMD= line of the done queue task NAME (only the NAME= and CMD= lines are read)"""
    hits = sorted(Path(kit, "wq", "done").glob(f"*/*_{name}__*"))
    for h in hits:
        nm = cmd = None
        for line in open(h, encoding="utf-8", errors="replace"):
            if line.startswith("NAME="):
                nm = line[5:].strip()
            elif line.startswith("CMD="):
                cmd = line[4:].strip()
        if nm == name:
            return str(h.relative_to(kit)), cmd
    return None, None


def config_of(cmd):
    if not cmd:
        return "not_verifiable", "no queue record with this task name"
    t = cmd.split(); flags = {}
    for i, x in enumerate(t):
        if x.startswith("--") and x != "--save_pred" and i + 1 < len(t):
            flags[x] = t[i + 1]
    diff = {k: v for k, v in flags.items() if k in DEFAULTS and v != DEFAULTS[k]}
    other = sorted(k for k in flags if k not in DEFAULTS and k not in ("--out", "--tag", "--cache", "--asof_root", "--epochs", "--patience"))
    if diff or other:
        return "mismatch", f"configuration differs from the tested one: {diff} {other}"
    return "pass", "queue CMD uses the tested retrieval configuration (" + " ".join(f"{k} {v}" for k, v in sorted(flags.items()) if k != "--out") + ")"


def fits_run(kit, outdir):
    kit, outdir = Path(kit), Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    ev = {"script_versions": {}, "splits": {}, "fits": []}
    for p in sorted((kit / "ours").glob("kt17_cokt.py*")):
        st = p.stat()
        ev["script_versions"][p.name] = {"sha256": sha_file(p), "mtime": st.st_mtime, "size": st.st_size}
    for bench, arm, q in SCOPE:
        try:
            ev["splits"][f"{bench}|{arm}"] = split_meta(kit, bench, arm)
        except Exception as e:
            ev["splits"][f"{bench}|{arm}"] = {"status": "not_verifiable", "reason": f"split metadata unreadable: {repr(e)[:200]}"}
        ds = bench + TAG[arm].format(q=q or "70")
        for f in range(5):
            name = (f"p1n_cokt_{bench}_f{f}" if arm == "S" else
                    f"p1n_pg_cokt_{ds}_f{f}" if arm == "PG" else f"p1n_cokt_{ds}_f{f}")
            task, cmd = queue_cmd(kit, name)
            if task is None and arm == "G":
                for alt in (f"p1n_gt_cokt_{ds}_f{f}", f"gt_cokt_{ds}_f{f}"):
                    task, cmd = queue_cmd(kit, alt)
                    if task:
                        name = alt; break
            cst, cwhy = config_of(cmd)
            cache = kit / "ours_results" / "cokt_peers" / f"{ds}_f{f}_causal_W50_D128_K10.npz"
            cinfo = None
            if cache.exists():
                s = cache.stat(); cinfo = {"file": str(cache.relative_to(kit)), "size": s.st_size, "mtime": s.st_mtime,
                                           "sha256": sha_file(cache)}
            ev["fits"].append({"benchmark": bench, "arm": arm, "q": q, "fold": f, "task": task, "task_name": name,
                               "cmd": cmd, "config_status": cst, "config_reason": cwhy, "cache": cinfo})
    ev["check_script_sha256"] = sha_file(__file__)
    txt = json.dumps(ev, indent=1, sort_keys=True)
    (outdir / "c12_cokt_fits_evidence.json").write_text(txt, encoding="utf-8")
    print("splits", {k: v.get("status") for k, v in ev["splits"].items()})
    print("fits", len(ev["fits"]), "config", {s: sum(1 for x in ev["fits"] if x["config_status"] == s) for s in ("pass", "mismatch", "not_verifiable")},
          "caches found", sum(1 for x in ev["fits"] if x["cache"]))
    print("C12_COKT_FITS_DONE")


def _ts(iso_or_epoch):
    import datetime as dt
    if isinstance(iso_or_epoch, (int, float)):
        return float(iso_or_epoch)
    return dt.datetime.fromisoformat(iso_or_epoch).timestamp()


def load_versions(path):
    """registration/c12/cokt_versions.tsv: sha256, label, present_from, present_until (empty = still present),
    runs_pg (yes/no), basis"""
    rows = list(csv.DictReader((ln for ln in open(path, encoding="utf-8") if not ln.startswith("#")), delimiter="\t"))
    for r in rows:
        r["from"] = _ts(r["present_from"]); r["until"] = _ts(r["present_until"]) if r["present_until"] else float("inf")
    return sorted(rows, key=lambda r: r["from"])


def bind_fit(arm, lo, hi, versions):
    """versions that can have run a fit whose process started in [lo, hi]; (candidates, accounted, why)"""
    first = versions[0]["from"]
    if lo < first:
        return [], False, "the fit may have started before the earliest version accounted for"
    for x, y in zip(versions, versions[1:]):
        if x["until"] < y["from"] and not (hi < x["until"] or lo > y["from"]):
            return [], False, "the start window meets a period with no version accounted for"
    cand = [v for v in versions if v["from"] <= hi and lo < v["until"]]
    if arm == "PG":
        cand = [v for v in cand if v["runs_pg"] == "yes"]
        if not cand:
            return [], False, "only versions that cannot complete a PG fit are possible"
    return cand, True, ""


def binding_run(kit, capture_record, versions_tsv, outdir):
    """Binding of the scoped fits to wrapper versions from scheduler and file metadata (coordinator decision of
    2026-12-13 11:40; section 12(c)): task file (enqueue time), the peer cache the fit loaded (written by the fit
    if newer than the enqueue time), the test prediction's modification time in the V2_FREEZE capture record (end);
    the process start lies in [enqueue, cache time] when the fit wrote its cache, else in [enqueue, end]."""
    kit, outdir = Path(kit), Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    vers = load_versions(versions_tsv)
    cap = {r["path"]: r for r in csv.DictReader(open(capture_record, encoding="utf-8"), delimiter="\t")}
    out = {"versions": [{k: v for k, v in r.items() if k not in ("from", "until")} for r in vers], "fits": [],
           "versions_tsv_sha256": sha_file(versions_tsv), "capture_record_sha256": sha_file(capture_record), "context": {}}
    for bench, arm, q in SCOPE + OUT_OF_SCOPE:
        ds = bench + TAG[arm].format(q=q or "70")
        in_scope = (bench, arm, q) in SCOPE
        for f in range(5):
            name = (f"p1n_cokt_{bench}_f{f}" if arm == "S" else f"p1n_pg_cokt_{ds}_f{f}" if arm == "PG"
                    else f"p1n_cokt_{ds}_f{f}" if in_scope else f"p1n_h5_{ds}_cokt_f{f}")
            task, cmd = queue_cmd(kit, name)
            rec = {"benchmark": bench, "arm": arm, "q": q, "fold": f, "task": task, "in_scope": in_scope,
                   "config_status": config_of(cmd)[0]}
            pred = cap.get(f"ours_results/gt/plugin_pred/{ds}_cokt_none_test_fold{f}.npy")
            cache = kit / "ours_results" / "cokt_peers" / f"{ds}_f{f}_causal_W50_D128_K10.npz"
            if not task or not pred or not cache.exists():
                rec.update(accounted=False, candidates=[], why="task record, frozen prediction or peer cache missing")
                out["fits"].append(rec); continue
            enq = (kit / task).stat().st_mtime; cm = cache.stat().st_mtime; end = _ts(pred["mtime"])
            built = cm >= enq
            lo, hi = enq, (cm if built else end)
            cand, ok, why = bind_fit(arm, lo, hi, vers)
            rec.update(enqueue=enq, cache=str(cache.relative_to(kit)), cache_mtime=cm, cache_written_by_fit=built,
                       prediction_mtime=pred["mtime"], start_window=[lo, hi], accounted=ok, why=why,
                       candidates=[v["sha256"] for v in cand])
            if not built:                                    # the cache was written earlier by another process
                wlo, whi = _first_writer_window(kit, cache)
                b_cand, b_ok, b_why = bind_fit(arm, wlo, whi, vers)
                rec["cache_writer"] = {"window": [wlo, whi], "candidates": [v["sha256"] for v in b_cand],
                                       "accounted": b_ok, "why": b_why}
                rec["accounted"] = rec["accounted"] and b_ok
                rec["candidates"] = sorted(set(rec["candidates"]) | {v["sha256"] for v in b_cand})
            out["fits"].append(rec)
    done = sorted(Path(kit, "wq").glob("*/*/*cokt*")) + sorted(Path(kit, "wq").glob("failed/.bak_cokt_pgassert_*/*"))
    first = min((p for p in done if p.is_file()), key=lambda p: p.stat().st_mtime, default=None)
    if first:
        out["context"]["first_cokt_task"] = {"task": str(first.relative_to(kit)), "mtime": first.stat().st_mtime,
                                             "cmd": queue_cmd_file(first)}
    fails = sorted(Path(kit, "wq", "failed").glob(".bak_cokt_pgassert_*/*_p1n_pg_cokt_*"))
    out["context"]["failed_pg_attempts_before_the_edit"] = [{"task": str(p.relative_to(kit)), "mtime": p.stat().st_mtime}
                                                            for p in fails]
    out["check_script_sha256"] = sha_file(__file__)
    (outdir / "c12_cokt_binding_evidence.json").write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    print("fits", len(out["fits"]), "accounted", sum(r["accounted"] for r in out["fits"]),
          "candidates", sorted({tuple(r["candidates"]) for r in out["fits"]}))
    print("C12_COKT_BINDING_DONE")


def queue_cmd_file(p):
    for line in open(p, encoding="utf-8", errors="replace"):
        if line.startswith("CMD="):
            return line[4:].strip()
    return None


def _first_writer_window(kit, cache):
    """start window of the process that wrote a cache before the fit was enqueued: the earliest CoKT queue task on the
    same dataset and fold enqueued before the cache was written (start >= its enqueue time, <= the cache time)"""
    cm = cache.stat().st_mtime
    stem = cache.name.split("_causal_")[0]                    # e.g. assist2009_f0
    ds, f = stem.rsplit("_f", 1)
    cands = [p for p in Path(kit, "wq").glob(f"*/*/*cokt*_{ds}_f{f}__*") if p.stat().st_mtime <= cm]
    if not cands:
        return (0.0, cm)
    return (min(p.stat().st_mtime for p in cands), cm)


def rows_run(fits_ev, binding_ev, outdir, *path_evs):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import v24_schema as S
    blobs = [Path(fits_ev).read_bytes(), Path(binding_ev).read_bytes()] + [Path(p).read_bytes() for p in path_evs]
    fe, be = json.loads(blobs[0]), json.loads(blobs[1])
    pes = {json.loads(b)["script_file_sha256"]: json.loads(b) for b in blobs[2:]}
    esha = sha_bytes(b"".join(blobs)); me = sha_file(__file__)
    label = {v["sha256"]: v["label"] for v in be["versions"]}
    rows = []
    for sha, pe in sorted(pes.items()):
        for arm, (st, why) in sorted(pe["path_status"].items()):
            rows.append({"check": CHECK, "granularity": "path", "benchmark": "", "model": "cokt", "arm": arm, "q": "", "fold": "",
                         "seed": "", "R_draw": "", "path": f"kt17_cokt.py@{sha[:16]} ({label.get(sha, '?')}):{arm} (synthetic, real retrieval path)",
                         "status": st, "reason": why, "evidence_sha256": esha, "check_script_sha256": me})
        if "PG" not in pe["path_status"] and pe.get("pg_attempt"):
            rows.append({"check": CHECK, "granularity": "path", "benchmark": "", "model": "cokt", "arm": "PG", "q": "", "fold": "",
                         "seed": "", "R_draw": "", "path": f"kt17_cokt.py@{sha[:16]} ({label.get(sha, '?')}):PG",
                         "status": "not_applicable", "reason": f"this version cannot complete a PG fit: {pe['pg_attempt'][:160]}",
                         "evidence_sha256": esha, "check_script_sha256": me})
    binds = {(b["benchmark"], b["arm"], str(b["q"]), str(b["fold"])): b for b in be["fits"]}
    for fit in fe["fits"]:
        sp = fe["splits"].get(f"{fit['benchmark']}|{fit['arm']}", {})
        b = binds.get((fit["benchmark"], fit["arm"], str(fit["q"]), str(fit["fold"])), {})
        cache = fit.get("cache")
        cwhy = (f"peer cache {cache['file']} (SHA-256 {cache['sha256'][:16]}…)" if cache else "peer cache not found")
        sens = ("sensitivity (Appendix A, not a verified version): if the binding from scheduler and file metadata is not "
                "accepted and a contemporaneous credential is required, this fit is not verifiable")
        if sp.get("status") == "mismatch":
            st, why = "mismatch", f"split metadata of this arm: {sp.get('reason')}"
        elif fit["config_status"] == "mismatch":
            st, why = "not_verifiable", f"{fit['config_reason']}; the tested configuration does not cover this fit"
        elif not b.get("accounted"):
            st, why = "not_verifiable", f"binding to a wrapper version not shown: {b.get('why', 'no binding record')}"
        else:
            sts = {c: pes[c]["path_status"].get(fit["arm"], ["not_verifiable"])[0] if c in pes else "not_verifiable"
                   for c in b["candidates"]}
            vtxt = ", ".join(f"{label.get(c, c[:12])} {c[:12]}: {s_}" for c, s_ in sts.items())
            wtxt = (f"start window {_iso(b['start_window'][0])} to {_iso(b['start_window'][1])}, task {b['task']}, "
                    f"cache written {'by this fit' if b.get('cache_written_by_fit') else 'by an earlier run'}, frozen prediction "
                    f"written {b['prediction_mtime']}")
            if all(s_ == "mismatch" for s_ in sts.values()):
                st = "mismatch"
                why = (f"bound by scheduler and file metadata to {vtxt} ({wtxt}); every version it can have run carries the "
                       f"idf-over-all-training retrieval path, which fails 12.5; split metadata {sp.get('status')}; "
                       f"{fit['config_reason']}; {cwhy}; {sens}")
            else:
                st = "not_verifiable"
                why = f"bound to {vtxt} ({wtxt}), not all of which are proven; {cwhy}"
        rows.append({"check": CHECK, "granularity": "fold", "benchmark": fit["benchmark"], "model": "cokt", "arm": fit["arm"],
                     "q": fit["q"], "fold": str(fit["fold"]), "seed": "0", "R_draw": "", "path": f"{fit['task_name']}",
                     "status": st, "reason": why, "evidence_sha256": esha, "check_script_sha256": me})
    for bench, arm, q in OUT_OF_SCOPE:
        for f in range(5):
            b = binds.get((bench, arm, str(q), str(f)), {})
            if b.get("accounted") and b.get("candidates"):
                sts = {c: pes[c]["path_status"].get(arm, ["not_verifiable"])[0] if c in pes else "not_verifiable" for c in b["candidates"]}
                sens_st = "mismatch" if all(x == "mismatch" for x in sts.values()) else "not_verifiable"
                stxt = (f"bound by scheduler and file metadata to " + ", ".join(f"{label.get(c, c[:12])} {c[:12]}: {x}" for c, x in sts.items())
                        + f" (start window {_iso(b['start_window'][0])} to {_iso(b['start_window'][1])}, task {b['task']}, queue "
                        f"configuration {b.get('config_status')}); under 12.5 this fit would be {sens_st}")
            else:
                stxt = f"binding to a wrapper version not shown ({b.get('why', 'no binding record')}); under 12.5 this fit would be not_verifiable"
            rows.append({"check": CHECK, "granularity": "fold", "benchmark": bench, "model": "cokt", "arm": arm, "q": q,
                         "fold": str(f), "seed": "0", "R_draw": "", "path": b.get("task") or "H5 cut-off outside 12.5",
                         "status": "not_applicable",
                         "reason": "outside the scope of section 12.5 (H1 and H4 fits only; decision log item 25); "
                                   f"Appendix A sensitivity column (coordinator decision of 2026-12-13 on item 25): {stxt}",
                         "evidence_sha256": esha, "check_script_sha256": me})
    S.write_c12_rows(rows, Path(outdir) / "12.5.tsv")
    n = {}
    for r in rows:
        n[(r["granularity"], r["status"])] = n.get((r["granularity"], r["status"]), 0) + 1
    print("12.5 rows", len(rows), n)


def _iso(t):
    import datetime as dt
    from zoneinfo import ZoneInfo
    return dt.datetime.fromtimestamp(float(t), ZoneInfo("America/New_York")).isoformat(timespec="seconds")


# ================================================================================================ 12.1 and 12.4 for CoKT
def _test_rows(path):
    import pandas as pd
    return pd.read_csv(path)


def scores_run(kit, work, outdir, *scripts):
    """Checks 12.1 and 12.4 (section 12; criteria and comparators of checks/c12_scores.py, package C) through CoKT's real
    path: the wrapper text (cpu line only) up to its training loop, the S arm of the synthetic data above plus one test
    learner with 200 positions, weights fixed (initial weights and 20 Adam steps). Every reference is a separate execution
    whose test file holds the reference rows, so the real retrieve() rebuilds the peer index and the peers of each
    reference query from scratch (the training rows, hence the index, are the same bytes). Each reference row gets a learner
    ID of its own (the history vector of a query is built over the rows of its learner, so prefixes must not share one).
    12.1: the batched export of the test rows against single-target rows (prefix 0..t), and a permutation of the rows;
    labels against the test file. 12.4: targets at positions 2, 100 and 199 of the 200-position row, the row cut at the
    target, extended by one interaction, or filled to 200. Tolerance 1e-6. Writes the CoKT rows of 12.1.tsv and 12.4.tsv
    (other rows of those files are kept) and c12_cokt_scores_evidence.json."""
    import torch
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import c12_scores as CS
    kit, work, outdir = Path(kit), Path(work).resolve(), Path(outdir); work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    scripts = [Path(x) for x in scripts] or [kit / "ours" / "kt17_cokt.py"]
    repo = work / "repo"
    if not repo.exists():
        (repo / "configs").mkdir(parents=True); (repo / "examples").mkdir()
        os.symlink(kit / "pykt-toolkit" / "pykt", repo / "pykt")
    raw = raw_learners()
    rng = np.random.default_rng(7)
    raw[9100] = {"fold": None, "pg_fold": 0, "ev": _random_events(rng, L, BASE, T_CUT + 5 * DAY)}
    base = write_arms(raw, work / "data" / "base")["S"][1]
    tv = base / "train_valid_sequences_quelevel.csv"
    te = _test_rows(base / "test_sequences_quelevel.csv")
    cols = list(te.columns)
    seqs = []
    for _i, r in te.iterrows():
        q = [int(x) for x in str(r["questions"]).split(",")]; n = sum(1 for x in q if x >= 0)
        seqs.append({k: str(r[k]).split(",")[:n] for k in ("questions", "concepts", "responses", "timestamps", "usetimes", "selectmasks")})

    def row_from(sq, n, uid):
        pad = L - n
        d = {"fold": -1, "uid": uid}
        for k in ("questions", "responses", "timestamps", "usetimes", "selectmasks"):
            d[k] = ",".join(sq[k][:n] + ["-1"] * pad)
        d["concepts"] = ",".join(sq["concepts"][:n] + ["-1"] * pad)
        return d
    variants = {"exp": te.to_dict("records")}
    perm = np.random.default_rng(11).permutation(len(te)); variants["perm"] = [te.iloc[int(i)].to_dict() for i in perm]
    single, skeys, uid = [], [], 900000
    for i, sq in enumerate(seqs):
        for t in range(1, len(sq["questions"])):
            single.append(row_from(sq, t + 1, uid)); skeys.append((i, t)); uid += 1
    variants["single"] = single
    long_i = next(i for i, sq in enumerate(seqs) if len(sq["questions"]) == L)
    rl, rkeys = [], []
    for p_ in (2, 100, 199):
        for name, n in (("cut", p_ + 1), ("ext", p_ + 2), ("full", L)):
            if n <= L and not (name != "cut" and n == p_ + 1) and not (name == "full" and n == p_ + 2):
                rl.append(row_from(seqs[long_i], n, uid)); rkeys.append((p_, name)); uid += 1
    variants["rowlen"] = rl
    conf = {}
    for vn, rows in variants.items():
        d = work / "data" / f"cxs_{vn}"; d.mkdir(parents=True, exist_ok=True)
        shutil_copy(tv, d / "train_valid_sequences_quelevel.csv")
        pd.DataFrame(rows, columns=cols).to_csv(d / "test_sequences_quelevel.csv", index=False)
        pd.DataFrame(rows, columns=cols).to_csv(d / "test_window_sequences_quelevel.csv", index=False)
        conf[f"cxs_{vn}"] = {"dpath": str(d), "num_q": NQ, "num_c": NC, "input_type": ["questions", "concepts"], "min_seq_len": 3,
                             "maxlen": L, "emb_path": "", "folds": [0, 1, 2, 3, 4], "max_concepts": MC,
                             "train_valid_file_quelevel": "train_valid_sequences_quelevel.csv",
                             "test_file_quelevel": "test_sequences_quelevel.csv",
                             "test_window_file_quelevel": "test_window_sequences_quelevel.csv"}
    (repo / "configs" / "data_config.json").write_text(json.dumps(conf), encoding="utf-8")
    ev = {"torch": torch.__version__, "versions": {}}
    rows_out = {"12.1": [], "12.4": []}
    for script in scripts:
        fsha = sha_file(script); rec = {"script": str(script), "script_file_sha256": fsha}
        try:
            import torch.nn.functional as F_
            g, _sha, exe = run_prefix(script, repo, "cxs_exp", work / f"sc_{fsha[:8]}_exp" / "c.npz")
            rec["executed_sha256"] = exe
            ck0 = {k: v.detach().clone() for k, v in g["net"].state_dict().items()}
            g["update_states"](); g["net"].train(); steps = 0
            for d, idx in torch.utils.data.DataLoader(g["Idx"](g["DS"]["train"]), batch_size=8, shuffle=False):
                z, y, m = g["forward"](d, idx, "train"); loss = F_.binary_cross_entropy_with_logits(z[m], y[m])
                g["opt"].zero_grad(); loss.backward(); g["opt"].step(); steps += 1
                if steps >= 20:
                    break
            ck1 = {k: v.detach().clone() for k, v in g["net"].state_dict().items()}
            res = {}
            for ckn, ck in (("ck0", ck0), ("ck1", ck1)):
                out = {}
                for vn in variants:
                    gv = g if vn == "exp" else run_prefix(script, repo, f"cxs_{vn}", work / f"sc_{fsha[:8]}_{vn}" / "c.npz")[0]
                    gv["net"].load_state_dict(ck); gv["update_states"]()
                    A = gv["evaluate"]("test", keep=True)[3]
                    out[vn] = {(int(a_), int(b_)): (float(p), int(y)) for a_, b_, p, y in zip(A[0], A[1], A[2], A[3])}
                exp = {k: v[0] for k, v in out["exp"].items()}
                ref = {}
                for j, (i, t) in enumerate(skeys):
                    if (j, t) in out["single"]:
                        ref[(i, t)] = out["single"][(j, t)][0]
                labels = {k: (out["exp"][k][1] if k in out["exp"] else -9, int(seqs[k[0]]["responses"][k[1]])) for k in ref}
                r121 = CS.compare_export(exp, ref, labels)
                permd = {(int(perm[a_]), b_): v[0] for (a_, b_), v in out["perm"].items()}
                r121["permutation_keys_equal"] = set(permd) == set(exp)
                r121["permutation_max_abs_diff"] = float(max((abs(permd[k] - exp[k]) for k in exp if k in permd), default=0.0))
                r121["pass"] = bool(r121["pass"] and r121["permutation_keys_equal"] and r121["permutation_max_abs_diff"] <= TOL)
                preds = {}
                for j, (p_, name) in enumerate(rkeys):
                    if (j, p_) in out["rowlen"]:
                        preds.setdefault(p_, {})[name] = out["rowlen"][(j, p_)][0]
                r124 = CS.compare_lengths(preds); r124["preds"] = {str(k): v for k, v in preds.items()}
                res[ckn] = {"12.1": r121, "12.4": r124}
            rec["results"] = res
            for chk in ("12.1", "12.4"):
                ok = all(res[c][chk]["pass"] for c in res)
                why = "" if ok else "; ".join(f"{c}: max abs diff {res[c][chk]['max_abs_diff']:.3g}" +
                                                (f", permutation {res[c][chk].get('permutation_max_abs_diff'):.3g}" if chk == "12.1" else "")
                                                for c in res if not res[c][chk]["pass"])
                rows_out[chk].append((fsha, "pass" if ok else "mismatch", why))
        except Exception as e:
            import traceback
            rec["error"] = repr(e)[:400]; rec["traceback"] = traceback.format_exc()[-2000:]
            for chk in rows_out:
                rows_out[chk].append((fsha, "not_verifiable", f"harness could not run the CoKT path: {repr(e)[:160]}"))
        ev["versions"][fsha] = rec
    ev["check_script_sha256"] = sha_file(__file__)
    outdir.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(ev, indent=1, sort_keys=True, default=str)
    (outdir / "c12_cokt_scores_evidence.json").write_text(txt, encoding="utf-8")
    print("12.1/12.4 CoKT", {k: [(s_[:12], st) for s_, st, _w in v] for k, v in rows_out.items()})
    print("C12_COKT_SCORES_DONE")


def shutil_copy(a_, b_):
    import shutil
    shutil.copyfile(a_, b_)


def scores_rows(evidence, c12_dir):
    """replace the CoKT rows of 12.1.tsv and 12.4.tsv (package C's files) by the rows of this check; keep the others"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import v24_schema as S
    raw = Path(evidence).read_bytes(); ev = json.loads(raw); esha = sha_bytes(raw); me = sha_file(__file__)
    for chk in ("12.1", "12.4"):
        f = Path(c12_dir) / f"{chk}.tsv"
        keep = [r for r in csv.DictReader(open(f, encoding="utf-8", newline=""), delimiter="\t") if r["model"] != "cokt"]
        new = []
        for fsha, rec in sorted(ev["versions"].items()):
            if "error" in rec:
                st, why = "not_verifiable", f"harness could not run the CoKT path: {rec['error'][:160]}"
            else:
                res = rec["results"]; ok = all(res[c][chk]["pass"] for c in res)
                st = "pass" if ok else "mismatch"
                why = "" if ok else "; ".join(f"{c}: max abs diff {res[c][chk]['max_abs_diff']:.3g}" for c in res if not res[c][chk]["pass"])
            new.append({"check": chk, "granularity": "path", "benchmark": "", "model": "cokt", "arm": "", "q": "", "fold": "",
                        "seed": "", "R_draw": "", "path": f"kt17_cokt.py:cokt@{fsha[:16]}", "status": st, "reason": why,
                        "evidence_sha256": esha, "check_script_sha256": me})
        S.write_c12_rows(keep + new, f)
        print(chk, "CoKT rows", [(r["path"], r["status"]) for r in new])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fixtures":
        sys.exit(0 if fixtures() else 1)
    if cmd == "path":
        path_run(*sys.argv[2:5], *(sys.argv[5:7]))
    elif cmd == "fits":
        fits_run(*sys.argv[2:4])
    elif cmd == "binding":
        binding_run(*sys.argv[2:6])
    elif cmd == "rows":
        rows_run(*sys.argv[2:])
    elif cmd == "scores":
        scores_run(*sys.argv[2:])
    elif cmd == "scores-rows":
        scores_rows(*sys.argv[2:4])
    else:
        print(__doc__); sys.exit(2)
