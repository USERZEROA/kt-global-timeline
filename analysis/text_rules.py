"""Rules for the text (Addendum v2.2, section 7, l.387-463): which sentence each reading rule selects, where it goes
(placement tables, l.397-421), and the registration completeness table of Appendix A (section 8.6, l.602). Work item
A05a (T1 part: placement, one-sentence summaries, the wording when versions disagree, rules 1, 2, 3, 4, 7, 8, 10, 14,
15, 17 and the title). Rules 5, 6, 9, 11, 12, 13, 16 and the X1-X8 readings are work item A05b (T2) and are listed in
the completeness table as "registered by description" until their code is committed (section 8.6).

Owner: package A. Imported by analysis/verdicts.py. Pure: reads nothing, writes nothing.

A selected sentence is {"rule", "item", "key", "params", "location", "appendix", "fired"}. The key names a template in
TEMPLATES; the params fill it. The templates are fixed here once; the registered part is the key that a rule selects
and its parameters, never the prose (the prose of the paper is revised with the paper-prose skill without changing a
claim or a number). Numbers in params are the full-precision values; display rounding is done by gen_tables_v2.py.
"""
import math

ADD = "ADDENDUM_v2_2.md"
PUBLISHED = ("dkt", "sakt", "akt", "simplekt", "sparsekt", "dtransformer", "qdkt", "bestlrplus")   # l.136
MAIN25_MODELS = ("ours", "akt", "simplekt", "sparsekt", "qdkt")                                 # secondary 1, l.736

# --------------------------------------------------------------------------------------------- placement (l.397-421)
PLACEMENT = {
    "Summary": ("Table 2 (tab:hyp), sec:reg", "app:dev (tab:prov), app:confirm"),
    "Headline": ("abstract, introduction (sixth paragraph), discussion (first paragraph), conclusion; Table 3",
                 "app:res-h1 (tab:gapfull)"),
    "H1": ("sec:h1, second paragraph; lower half of Table 3", "app:res-h1"),
    "H2": ("sec:h1, paragraph after H1; Junyi 2015 and Slepemapy rows of Table 3", "app:res-h1, app:res-h2"),
    "H3": ("sec:h3, second paragraph; abstract or introduction", "app:res-h3 (tab:decompv2)"),
    "H4": ("sec:h4, second paragraph; abstract or introduction", "app:res-h4 (tab:seenv2)"),
    "H5": ("sec:h5, second paragraph; Figure 1(b)", "app:res-h5 (tab:h5full)"),
    "H6": ("sec:h6, second paragraph; Table 4 (tab:rankv2); abstract or introduction", "app:res-h6 (tab:rankfull)"),
    "X1": ("end of the H6 paragraph", "app:x1"), "X2": ("last sentence of the H2 paragraph in sec:h1", "app:x2"),
    "X3": ("none", "app:x3"), "X4": ("last sentence of the second paragraph of the discussion", "app:x4"),
    "X5": ("none", "app:x5"), "X6": ("one clause of the H6 paragraph", "app:x6"),
    "X7": ("with the H5 verdict (Table 2, sec:h5)", "app:x7, app:res-h5"), "X8": ("none", "app:x8"),
    "Secondary": ("none (no main-text sentence of its own)", "app:secondary (tab:sec44)"),
    "Title": ("title", "app:dev"),
    "Estimand": ("positioning paragraph of the introduction; abstract; contributions", "app:protocol"),
}
RULE_ITEM = {1: "Headline", 2: "Headline", 3: "H4", 4: "H6", 5: "H6", 6: "H4", 7: "Headline", 8: "Secondary",
             9: "Secondary", 10: "H3", 11: "Secondary", 12: "Secondary", 13: "H3", 14: "Summary", 15: "H6", 16: "H6",
             17: "Estimand"}

TEMPLATES = {
    # summary slot of each hypothesis (l.395, l.423): same length whatever the result
    "verdict": "{hyp} {verdict_word} ({label}; {denominator}; unread subset: {unread}).",
    "versions_disagree": "{hyp}: the registered version {verdict_word}; {others}.",
    # title (l.391)
    "title": "Title {label}: {title}",
    # rule 1 (l.431)
    # the two lead sentences have the same length apart from their parameters (l.423, D-64); "uncertain votes" names the
    # benchmarks whose vote differs between the lowest and highest fills of missing draws (l.431, section 6.3; D-69)
    "lead_first_week": "Lead: first-week gap first, full-period gap second: {k} of {N} benchmarks vote (range {k}/{N} to {kpu}/{N}); uncertain votes: {uncertain_names}.",
    "lead_full_period": "Lead: full-period gap first, first-week gap second: {k} of {N} benchmarks vote (range {k}/{N} to {kpu}/{N}); uncertain votes: {uncertain_names}.",
    "lead_none": "No timed benchmark has an eligible window; the full-period gap is reported.",
    # rule 2 (l.433) and section 6.6
    # each directional/observed pair differs only in one clause of the same length (l.423: a sentence does not change its
    # length because of its result; D-64)
    "headline_directional": "On {named} the median S-G over the six headline models is {point} [{lower}, {upper}] (positive: paired lower end is above 0); across benchmarks the observed range is {lo} to {hi}.",
    "headline_observed": "On {named} the median S-G over the six headline models is {point} [{lower}, {upper}] (undetermined: the lower end at most 0); across benchmarks the observed range is {lo} to {hi}.",
    "headline_spg_directional": "On {named} the median S-PG over the six headline models ({models} of 6 complete) is {point} [{lower}, {upper}] (positive: paired lower end is above 0).",
    "headline_spg_observed": "On {named} the median S-PG over the six headline models ({models} of 6 complete) is {point} [{lower}, {upper}] (undetermined: the lower end at most 0).",
    # l.433: on benchmarks that have Best-LR+ by design, the summary that includes it; a version that includes qdktb is
    # labelled as using this study's back-off ({backoff}: empty, or the label when the roster includes qdktb) (D-65)
    "headline_blr_directional": "On {named} the median S-G over the six headline models and Best-LR+ (a local re-implementation){backoff} is {point} [{lower}, {upper}] (positive: paired lower end is above 0); across the benchmarks with Best-LR+ by design the observed range is {lo} to {hi}.",
    # the short form for the abstract and the conclusion (l.433; author's decision after review, D-70): one template whatever
    # the result (l.423); a value that is not evaluable is written "--"
    "headline_blr_short": "(With Best-LR+ where it exists by design: {point} [{lower}, {upper}]{backoff}.)",
    "headline_blr_observed": "On {named} the median S-G over the six headline models and Best-LR+ (a local re-implementation){backoff} is {point} [{lower}, {upper}] (undetermined: the lower end at most 0); across the benchmarks with Best-LR+ by design the observed range is {lo} to {hi}.",
    # rule 3 (l.435)
    "h4_d0_unseen": "{model} on {benchmark}: the gap is larger on items without a training history (D0 {point} [{lower}, {upper}]).",
    "h4_d0_familiar": "{model} on {benchmark}: the gap is larger on familiar items (D0 {point} [{lower}, {upper}]).",
    "h4_d0_undetermined": "{model} on {benchmark}: the difference between items without a training history and familiar items is undetermined (D0 {point} [{lower}, {upper}]).",
    "h4_d100_lower": "{model} on {benchmark}: the gap on familiar items comes mainly from items with fewer occurrences (D100 {point} [{lower}, {upper}]).",
    "h4_d100_higher": "{model} on {benchmark}: the gap is larger on items with at least 100 occurrences (D100 {point} [{lower}, {upper}]).",
    "h4_d100_undetermined": "{model} on {benchmark}: D100 is undetermined ({point} [{lower}, {upper}]).",
    "h4_count": "On NeurIPS 2020 tasks 3-4, {k} of 8 implementations have a positive gap on items without a training history and a negligible one on familiar targets ({n} evaluable; pointwise, descriptive).",
    "h4_general": "On NeurIPS 2020 tasks 3-4 the gap sits on items without a training history, and random learner splits hide item cold start ({k} models meet all four simultaneous conditions).",
    "h4_named": "The models that meet the four conditions one by one are {models}.",
    "h4_contribution": "{model} on {benchmark}: pairs of events involving unseen targets contribute most of the gap.",
    "h4_contribution_not_written": "{model} on {benchmark}: the contribution of pairs involving unseen targets is not established.",
    # rule 4 (l.437)
    "h6_pairs": "Best-LR+ (a local re-implementation) falls below {pairs} under S and rises above them under PG, on seed 0 and the given five-fold fits.",
    "h6_census": "H6 does not hold; in the census, {k} published-model pairs flip under the directional rule.",
    "h6_not_evaluable": "H6 does not hold; no census pair can be evaluated.",
    "h6_census_pending": "H6 does not hold; the number of published-model pairs that flip in the census (secondary analysis 34) is given once the census code, registered by description, is committed (registration section 8.6).",
    "h6_fold_qualifier": "The reversal of {pair} is not robust to the fold draw (seed 0 and the given five-fold fits; see the appendix).",
    "presentation_not_verified": "The presentation-time ranking is not verified.",
    "census_descriptive": "{k} of {n} census pairs met the per-pair screen (descriptive count).",
    "leader_changes": "The leader changes between the protocols.",
    "pairs_reversed": "{n} pair{s} reversed; this is not a change of leader.",
    # rule 7 (l.443)
    "all_positive": "Every one of the 25 gaps is positive with an interval that excludes zero.",
    "not_all_positive": "Of the 25 gaps, {other_side} have an interval on the other side of zero, {containing} contain zero, {missing} are missing, and {conflict} show a conflict of direction.",
    "conflict_of_direction": "{cell}: conflict of direction between the learner and the clustered interval.",
    # rule 8 (l.445)
    "fidelity_low": "{model} on {benchmark}: {diff} points from {source} (more than 1.5 points below).",
    "fidelity_high": "{model} on {benchmark}: {diff} points from {source} (numerical difference of unknown cause).",
    "fidelity_within": "{model} on {benchmark}: within 1.5 AUC points of {source} ({diff}).",
    "fidelity_depends": "{model} on {benchmark}: the mark depends on the reference.",
    # rule 10 (l.449)
    "h3_count": "D > 0 in {k} of {n} evaluable pairs ({u} incomplete; full-roster range {lo} to {hi}); S > G in {sg}; G <= R <= S in {grs}.",
    "rg_unseen_cells": "In {k} of {n} H3 cells with an evaluable interval ({cells}), R-G is larger on target items that do not occur in the fold's G fitting rows; this is stated for each of these cells, not across cells.",
    "constructions_robust": "R, P and LP agree in sign ({n} cells): robustness across constructions.",
    # rule 14 (l.457)
    "deployment": "A deployment reading is made for {k} of {n} benchmarks or windows ({names}).",
    "deployment_none": "The events are described as recorded on the released clock; no deployment reading is made.",
    # rule 15 (l.459)
    "protocol_depends": "The ordering of models depends on the protocol.",
    "protocol_margins": "Between the two protocols, the margins between published models change by at most {x} points, {k} of {n} pairs change significance, and no pair reverses under the registered rule.",
    # rule 17 (l.463)
    "estimand": "The quantity is the cut-off policy difference: the paired AUC difference, on the same scored responses at and after T, between models fitted and selected on the full period (S) and on data before T only (G).",
    "exposure": "On {benchmark}, of the added fitting and validation positions, {before} lie before T, {between} between T and the target, {at} at the target's time and {after} after it.",
}


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def ci_ok(c):
    return isinstance(c, (list, tuple)) and len(c) == 2 and finite(c[0]) and finite(c[1])


def S(rule, item, key, params=None, fired=True):
    """one selected sentence entry with its fixed location"""
    loc, app = PLACEMENT[item]
    assert key in TEMPLATES, key
    return {"rule": rule, "item": item, "key": key, "params": params or {}, "location": loc, "appendix": app,
            "fired": bool(fired)}


def render(entry):
    """the template with its parameters (full precision; display formatting is gen_tables_v2's)"""
    return TEMPLATES[entry["key"]].format(**{k: v for k, v in entry["params"].items()})


# --------------------------------------------------------------------------------------------- shared readings
def direction(ci):
    """rule 3: 'above' if the lower end is above zero, 'below' if the upper end is below zero, else 'undetermined';
    an end exactly at zero is undetermined (l.163)"""
    if not ci_ok(ci):
        return "undetermined"
    return "above" if ci[0] > 0 else ("below" if ci[1] < 0 else "undetermined")


def within_bound(ci, m):
    """registered reading of no difference / within a bound: the whole interval inside (-m, +m) (l.427, l.429)"""
    return ci_ok(ci) and -m < ci[0] and ci[1] < m


def equivalence(ci, params):
    """registered reading with +-m and the +-1 point sensitivity, reported side by side; only the registered reading
    selects a sentence (l.429)"""
    return {"registered": within_bound(ci, params["m_points"]),
            "sensitivity_1pt": within_bound(ci, params["m_sensitivity_points"])}


# Entries of S5 'versions' that are not versions of the analysis: alternative labels reported in Appendix A only
# (coordinator decision on A-3) and the evidence label counted on disclosed hits only (A-6). They never select or
# enter the sentence on disagreeing versions.
APPENDIX_ONLY = ("undefined_as_not_evaluable", "evidence_label_disclosed_only")


def _names(ks):
    return ks[0] if len(ks) == 1 else ", ".join(ks[:-1]) + " and " + ks[-1]


def version_disagreement(hyp, versions):
    """l.423: when the registered version and another version disagree on whether the hypothesis holds, the registered
    version comes first and the version that does not hold is named. Two versions disagree only if one holds and the
    other does not (does not hold and not evaluable both fail to hold). Appendix-only entries are ignored (A-3)."""
    reg = versions.get("registered")
    names = sorted(k for k, v in versions.items() if k != "registered" and k not in APPENDIX_ONLY
                   and v in ("holds", "does_not_hold", "not_evaluable") and (v == "holds") != (reg == "holds"))
    # sorted (D-64): S5 is written with sorted keys, so replaying select_all from verdicts.json gives the same string
    if not names:
        return None
    if reg == "holds":                       # the other versions do not hold
        others = f"the {_names(names)} version{'s' if len(names) > 1 else ''} " + \
            ("do not hold" if len(names) > 1 else "does not hold")
    else:                                    # the registered version is the one that does not hold
        others = f"the {_names(names)} version{'s' if len(names) > 1 else ''} " + ("hold" if len(names) > 1 else "holds")
    return S(None, hyp, "versions_disagree",
             {"hyp": hyp, "verdict_word": reg.replace("_", " "), "versions": {k: versions[k] for k in names},
              "others": others})


# --------------------------------------------------------------------------------------------- rule 1
def lead_benchmarks(table_6_3):
    """rule 1: N = timed benchmarks with at least one eligible window; NeurIPS 2020 tasks 3-4 with its windows before
    2020-03-20 only (Table 6.3 'closure' = before)."""
    out = {}
    for r in table_6_3:
        if r["eligible"] != "yes":
            continue
        if r["benchmark"] == "nips_task34" and not str(r.get("closure", "")).startswith("before"):
            continue
        out.setdefault(r["benchmark"], []).append(r["q"])
    return out


# Rule 1 versions (l.431; coordinator decision on A-13 / C-7, 2026-12-13): the registered reading needs the original
# analysis, its version with S shared across windows and the fold-paired version all to pass; the original and the
# fold-paired versions alone are the sensitivity. Names as h5_pool.py --lead writes them (record version in brackets):
# votes_registered = original (registered) + shared_s (shared_s) + fold_paired (fold_paired);
# votes_sensitivity_original_and_fold_paired = original + fold_paired.
LEAD_REGISTERED = ("original", "shared_s", "fold_paired")
LEAD_SENSITIVITY = ("original", "fold_paired")
LEAD_RECORD_VERSION = {"original": "registered", "shared_s": "shared_s", "fold_paired": "fold_paired"}


def _lead_entry(x):
    if x is None:
        return None
    if isinstance(x, (tuple, list)):
        x = {"point": x[0], "lower": x[1]}
    return x if finite(x.get("point")) and finite(x.get("lower")) else None


def lead_vote(e, need, thr):
    """one benchmark: (vote, vote at the lowest fill, vote at the highest fill) over the versions in `need`, or
    (None, None, None) if a version is missing or its median or lower end is undefined (the benchmark is then in u).
    A version passes when its median is at least `thr` points and its lower end above zero (an end at zero fails);
    the fills of section 6.3 replace the lower end when the record carries them (lower_low_fill, lower_high_fill)."""
    xs = [_lead_entry((e or {}).get(v)) for v in need]
    if any(x is None for x in xs):
        return None, None, None

    def ok(x, key):
        lo = x.get(key) if finite(x.get(key)) else x["lower"]
        return x["point"] >= thr and lo > 0
    return (all(ok(x, "lower") for x in xs), all(ok(x, "lower_low_fill") for x in xs),
            all(ok(x, "lower_high_fill") for x in xs))


def rule1(per_bench, N_names, params, need=LEAD_REGISTERED):
    """per_bench: {benchmark: {version: (point, lower) | {"point", "lower"[, "lower_low_fill", "lower_high_fill"]} |
    None}}. k = benchmarks that vote; u = benchmarks of N missing a required version or with an undefined estimate;
    the report gives k/N and the range [k/N, (k+u)/N]; a benchmark whose vote differs between the two fills of missing
    draws is marked uncertain (l.431, section 6.3). The first week leads only if N > 0 and k > N/2."""
    thr = params["lead"]["min_points"]
    k, u, votes, unc = 0, 0, {}, []
    for b in N_names:
        v, vlo, vhi = lead_vote(per_bench.get(b), need, thr)
        if v is None:
            u += 1
            votes[b] = "missing"
            continue
        votes[b] = "votes" if v else "no"
        k += v
        if vlo != vhi:
            unc.append(b)
    N = len(N_names)
    par = {"k": k, "N": N, "u": u, "kpu": k + u, "range": [k / N, (k + u) / N] if N else None, "votes": votes,
           "uncertain": unc, "uncertain_names": ", ".join(sorted(unc)) or "none", "versions_required": list(need)}
    if N == 0:
        return S(1, "Headline", "lead_none", par), par
    return S(1, "Headline", "lead_first_week" if k > N / 2 else "lead_full_period", par), par


# --------------------------------------------------------------------------------------------- rule 2 / 6.6
def _directional(r):
    return bool(r and r.get("evaluable") and finite(r.get("point")) and ci_ok(r.get("ci")) and r["point"] > 0 and r["ci"][0] > 0)


def _pci(r):
    r = r or {}
    ci = r.get("ci") or [None, None]
    return {"point": r.get("point"), "lower": ci[0], "upper": ci[1]}


def rule2(named, rec_named, points_by_bench, spg=None):
    """headline S-G (and S-PG): a directional sentence needs the full-precision point and paired lower end both above
    zero on an evaluable record; otherwise the observed value. The two templates of a pair have the same length apart
    from their parameters (l.423, D-64)."""
    vals = [v for v in points_by_bench.values() if finite(v)]
    rng = {"lo": min(vals) if vals else None, "hi": max(vals) if vals else None}
    out = [S(2, "Headline", "headline_directional" if _directional(rec_named) else "headline_observed",
             {"named": named, **_pci(rec_named), **rng})]
    if spg is not None or rec_named is not None:
        r = spg or {}
        cm = (r.get("extra") or {}).get("complete_models", 6 if r.get("evaluable") else None)
        ok = _directional(r) and cm == 6
        out.append(S(2, "Headline", "headline_spg_directional" if ok else "headline_spg_observed",
                     {"named": named, **_pci(r), "models": cm}))
    return out


BACKOFF_LABEL = ", where qdktb uses this study's back-off"


def rule2_blr_short(rec_named, models):
    """l.433, short form for the abstract and the conclusion (D-70): the same record and roster as headline_blr_*; the
    point and interval, or "--" when the record is not evaluable (no direction word, so the sentence has one template)"""
    ok = bool(rec_named and rec_named.get("evaluable") and finite(rec_named.get("point")) and ci_ok(rec_named.get("ci")))
    pc = _pci(rec_named) if ok else {"point": "--", "lower": "--", "upper": "--"}
    return S(2, "Headline", "headline_blr_short", {**pc, "evaluable": ok, "models": list(models),
                                                   "backoff": BACKOFF_LABEL if "qdktb" in models else ""})


def rule2_blr(named, rec_named, points_by_bench, models, design=None):
    """l.433: on benchmarks that have Best-LR+ by design, the summary that includes it (median over the six headline models
    and Best-LR+, fold-paired as in section 6.6), with the same directional rule; a roster that includes qdktb is labelled
    as using this study's back-off. points_by_bench: the benchmarks with Best-LR+ by design only (D-65)."""
    vals = [v for v in points_by_bench.values() if finite(v)]
    rng = {"lo": min(vals) if vals else None, "hi": max(vals) if vals else None}
    return S(2, "Headline", "headline_blr_directional" if _directional(rec_named) else "headline_blr_observed",
             {"named": named, **_pci(rec_named), **rng, "models": list(models),
              "backoff": BACKOFF_LABEL if "qdktb" in models else "", "benchmarks": sorted(design or points_by_bench),
              "range_benchmarks": sorted(points_by_bench)})


# --------------------------------------------------------------------------------------------- rule 3
def rule3_direction(model, ds, rec, kind="D0"):
    d = direction(rec.get("ci") if rec else None)
    key = {("D0", "above"): "h4_d0_unseen", ("D0", "below"): "h4_d0_familiar", ("D0", "undetermined"): "h4_d0_undetermined",
           ("D100", "above"): "h4_d100_lower", ("D100", "below"): "h4_d100_higher",
           ("D100", "undetermined"): "h4_d100_undetermined"}[(kind, d)]
    ci = (rec or {}).get("ci") or [None, None]
    return S(3, "H4", key, {"model": model, "benchmark": ds, "point": (rec or {}).get("point"), "lower": ci[0], "upper": ci[1]})


def rule3_count(per_model, params, m_key="m_points"):
    """NeurIPS 2020 tasks 3-4: a model counts only if the lower ends of D0 and U are above zero and the whole interval
    of F lies in (-m, +m); returns (k, n evaluable, names)"""
    m = params[m_key]
    k, n, names = 0, 0, []
    for model in PUBLISHED:
        e = per_model.get(model)
        if not e or not all(ci_ok(e.get(x)) for x in ("D0", "U", "F")):
            continue
        n += 1
        if e["D0"][0] > 0 and e["U"][0] > 0 and within_bound(e["F"], m):
            k += 1
            names.append(model)
    return k, n, names


def block_decomposition(pos_share, neg_share, delta, unseen=0):
    """rule 3 / rule 6 decomposition: total = sum_ij p_i n_j delta_ij; contribution of the blocks with at least one
    unseen side counted once, and of the others"""
    K = len(pos_share)
    tot = sum(pos_share[i] * neg_share[j] * delta[i][j] for i in range(K) for j in range(K))
    un = sum(pos_share[i] * neg_share[j] * delta[i][j] for i in range(K) for j in range(K) if unseen in (i, j))
    return {"total": tot, "unseen_blocks": un, "other_blocks": tot - un}


def rule3_contribution(model, total_ci, diff_ci, benchmark=None):
    """written only if the lower ends of the total and of (unseen blocks - other blocks) are above zero; the benchmark is
    named, so the sentences of one model on the two H4 benchmarks differ (D-64)"""
    ok = ci_ok(total_ci) and ci_ok(diff_ci) and total_ci[0] > 0 and diff_ci[0] > 0
    return S(3, "H4", "h4_contribution" if ok else "h4_contribution_not_written", {"model": model, "benchmark": benchmark},
             fired=ok)


# --------------------------------------------------------------------------------------------- rule 4
def rule4(h6, census=None):
    """the H6 statement names only the pairs that pass; if H6 fails, the census count (secondary 34) or not evaluable.
    N6 (decision log D-57): secondary analysis 34 is a T2 item (code committed after the first reading, section 8.6), so
    before its code runs there is no census record; the sentence then says that the census count awaits that code (l.437),
    never that no census pair can be evaluated. "Not evaluable" is kept for a census record with no evaluable pair."""
    pairs = h6["counts"]["pairs"]
    passing = [k.split("-")[1] for k, v in pairs.items() if v["directional"]]
    out = []
    if h6["verdict"] == "holds":
        names = {"qdkt": "base qDKT", "qdktb": "qdktb (a local back-off variant)"}
        out.append(S(4, "H6", "h6_pairs", {"pairs": " and ".join(names[p] for p in passing)}))
        for k, robust in (h6.get("versions", {}).get("robust_to_fold_draw") or {}).items():
            if not robust:
                out.append(S(4, "H6", "h6_fold_qualifier", {"pair": k}))
    elif census is None:
        out.append(S(4, "H6", "h6_census_pending", {"item": "secondary 34", "tier": "T2"}))
    elif not census.get("n_evaluable"):
        out.append(S(4, "H6", "h6_not_evaluable", {}))
    else:
        out.append(S(4, "H6", "h6_census", {"k": census["flips"], "n": census["n_evaluable"]}))
    return out


def leader_change(order_s, order_pg, simultaneous_leader=False):
    """rule 4: 'the leader changes' needs pre-specified simultaneous intervals over the complete roster; otherwise the
    number of reversed pairs"""
    if simultaneous_leader and order_s[0] != order_pg[0]:
        return S(4, "H6", "leader_changes", {})
    pos = {m: i for i, m in enumerate(order_pg)}
    n = sum(1 for i in range(len(order_s)) for j in range(i + 1, len(order_s)) if pos[order_s[i]] > pos[order_s[j]])
    return S(4, "H6", "pairs_reversed", {"n": n, "s": "" if n == 1 else "s"})


# --------------------------------------------------------------------------------------------- rule 7
def rule7(cells):
    """cells: {name: {"point", "learner", "item"[, "paired"]}}; the all-positive sentence only if every one of the 25
    has an unrounded point and every listed lower end above zero"""
    other, containing, missing, conflict = [], [], [], []
    for name, c in cells.items():
        ints = [c.get(k) for k in ("learner", "item", "paired") if k in c]
        if not finite(c.get("point")) or not all(ci_ok(i) for i in ints):
            missing.append(name)
            continue
        dirs = {direction(i) for i in ints}
        if "above" in dirs and "below" in dirs:
            conflict.append(name)
        elif dirs == {"above"} and c["point"] > 0:
            continue
        elif dirs == {"below"}:                       # every interval on the other side of zero
            other.append(name)
        else:
            containing.append(name)
    allpos = len(cells) == 25 and not (other or containing or missing or conflict)
    if allpos:
        return [S(7, "Headline", "all_positive", {})]
    out = [S(7, "Headline", "not_all_positive", {"other_side": len(other), "containing": len(containing),
                                                  "missing": len(missing), "conflict": len(conflict), "n": len(cells)})]
    out += [S(7, "Headline", "conflict_of_direction", {"cell": c}) for c in conflict]
    return out


# --------------------------------------------------------------------------------------------- rule 8
def fidelity_mark(local, ref, margin=1.5):
    """signed difference local - reference in points; 'low' if more than 1.5 below, 'high' if more than 1.5 above,
    'within' if the absolute difference is at most 1.5 (inputs in AUC)"""
    d = 100 * (local - ref)
    if d < -margin:
        return "low", d
    if d > margin:
        return "high", d
    return "within", d


def rule8(model, ds, local, refs, margin=1.5):
    """refs: [(source, value)] of comparable references; two that disagree on the mark give 'depends on the reference'"""
    marks = [(src,) + fidelity_mark(local, v, margin) for src, v in refs]
    out = [S(8, "Secondary", {"low": "fidelity_low", "high": "fidelity_high", "within": "fidelity_within"}[mk],
             {"model": model, "benchmark": ds, "diff": d, "source": src}) for src, mk, d in marks]
    if len({mk for _, mk, _ in marks}) > 1:
        out.append(S(8, "Secondary", "fidelity_depends", {"model": model, "benchmark": ds}))
    return out


def fusion_auc_difference(pos, neg):
    """rule 8 fixture: AUC with the first concept's score minus AUC with the mean over concepts, for one positive and
    one negative event (+1, -1 or 0)"""
    def auc(p, n):
        return 1.0 if p > n else (0.0 if p < n else 0.5)
    return auc(pos[0], neg[0]) - auc(sum(pos) / len(pos), sum(neg) / len(neg))


def filtered_column(required, removed, verdict_fn):
    """rule 8: the registered verdict stays; the filtered column re-counts the kept members (descriptive)"""
    kept = [m for m in required if m not in removed]
    return {"registered": verdict_fn(required), "kept": kept, "count": f"{sum(1 for m in kept if verdict_fn([m]) == 'holds')}/{len(kept)}"}


# --------------------------------------------------------------------------------------------- rule 10
def rule10_rg_unseen(cells):
    """Rule 10 (l.449), coordinator decision 2026-12-13 (B-18: no pooled combination is registered): the sentence "R-G is
    larger on target items that do not occur in the fold's G fitting rows" is supported cell by cell, by a paired interval
    of (R-G on G-unseen targets) - (R-G on familiar targets) whose lower end is above zero. cells: [{"cell", "status",
    "ci"}] over the H3 roster (status ok = an evaluable record). The sentence names the cells that pass with the count
    k/n of evaluable cells; it is never a general statement across cells. Fired only if k > 0."""
    ok = [c for c in cells if c["status"] == "ok"]
    passing = [c["cell"] for c in ok if direction(c["ci"]) == "above"]
    return S(10, "H3", "rg_unseen_cells", {"k": len(passing), "n": len(ok), "cells": ", ".join(passing) or "none",
                                           "passing": passing, "missing": len(cells) - len(ok)}, fired=bool(passing))


def rule10(h3, params, rg_cells=None, plp=None):
    """H3 counts and marks: D > 0 count; S > G; G <= R <= S; cells with a non-positive total gap or offsetting parts;
    with rg_cells, the per-cell R-G unseen-minus-familiar sentence (rule10_rg_unseen)"""
    ok = [c for c in h3["cells"] if c["status"] == "ok"]
    marks = []
    sg = grs = 0
    for c in ok:
        tot = c["S-R"] + c["R-G"]
        sg += tot > 0
        grs += c["R-G"] >= 0 and c["S-R"] >= 0
        if tot <= 0:
            marks.append({"cell": f"{c['model']}|{c['benchmark']}", "mark": "non-positive total gap"})
        elif (c["S-R"] > 0) != (c["R-G"] > 0):
            marks.append({"cell": f"{c['model']}|{c['benchmark']}", "mark": "parts offset each other"})
    cnt = h3["counts"]
    b = cnt.get("bounds") or [None, None]
    out = [S(10, "H3", "h3_count", {"k": cnt["k"], "n": cnt["n"], "u": cnt["u"], "lo": b[0], "hi": b[1], "sg": sg,
                                    "grs": grs, "marks": marks})]
    if rg_cells is not None:
        out.append(rule10_rg_unseen(rg_cells))
    if plp is not None:
        out.append(S(10, "H3", "constructions_robust", {"n": plp.get("same_sign", 0)}, fired=bool(plp.get("balanced"))))
    return out


# --------------------------------------------------------------------------------------------- rule 14
def rule14(c12_rows, windows):
    """deployment readings only for benchmarks/windows whose contributing folds all pass 12.13 and whose window
    membership is the same under both clocks; H6 presentation-time ranking needs 12.10 and 12.11 to pass for the
    scoring paths of Best-LR+, base qDKT and qdktb on NeurIPS 2020 tasks 3-4 (or the fits of 13.4)."""
    ok = []
    for w in windows:
        rows = [r for r in c12_rows if r["check"] == "12.13" and r["benchmark"] == w["benchmark"]
                and str(r.get("q", "")) in (w["q"], "")]
        if rows and all(r["status"] in ("pass", "not_applicable") for r in rows) and w.get("same_under_both_clocks"):
            ok.append(f"{w['benchmark']} q={w['q']}")
    out = [S(14, "Summary", "deployment", {"k": len(ok), "n": len(windows), "names": ", ".join(ok)}) if ok else
           S(14, "Summary", "deployment_none", {"n": len(windows)})]
    pres = [r for r in c12_rows if r["check"] in ("12.10", "12.11")
            and (r.get("benchmark") in ("nips_task34", "") or r.get("granularity") == "path")]
    models_ok = {m: [r for r in pres if r.get("model") in (m, "")] for m in ("bestlrplus", "qdkt", "qdktb")}
    verified = bool(pres) and all(rows and all(r["status"] == "pass" for r in rows) for rows in models_ok.values())
    if not verified:
        out.append(S(14, "H6", "presentation_not_verified", {}))
    return out


# --------------------------------------------------------------------------------------------- rule 15 / 17
def rule15(n_reversed, max_dmargin=None, k_changed=None, n_pairs=None):
    if n_reversed and n_reversed > 0:
        return S(15, "H6", "protocol_depends", {"n_reversed": n_reversed})
    return S(15, "H6", "protocol_margins", {"x": max_dmargin, "k": k_changed, "n": n_pairs})


def rule17(exposures=None):
    """the estimand sentence, and the exposure description of rule 17 (l.463) per benchmark as secondary_v24.py
    e18_exposure writes it (one v24.e18:exposure record per benchmark; N6, decision log D-57: no pooled combination is
    registered, so none is formed). exposures: [{"benchmark", "before", "between", "at", "after", ...}]"""
    out = [S(17, "Estimand", "estimand", {})]
    for ex in exposures or []:
        out.append(S(17, "Estimand", "exposure", ex))
    return out


def policy_difference_fixture():
    """rule 17 fixture: T on day 10, added records on day 15, targets on day 20; G scores both equally, S scores the
    correct one 0.75 and the incorrect 0.25: policy difference +50 points, zero added records after the targets"""
    auc_s, auc_g = 1.0, 0.5
    added_days, target_day = [15], 20
    return 100 * (auc_s - auc_g), sum(1 for d in added_days if d > target_day)


def quantile_lower(times, q):
    """rule 14 fixture: the lower empirical q quantile of a history"""
    t = sorted(times)
    return t[max(0, math.ceil(q * len(t)) - 1)]


# --------------------------------------------------------------------------------------------- driver
H4_SEED_SET = "mixed"     # every v24.h4* record that a rule reads: the seed set of the registered H4 (item 8, A-26; fix F2)


def _rec(inp, stat_id, ds, models, version, seed_set=None, q="70"):
    """the one S4 record (verdicts.find_record: exact q, exact seed set when given, ambiguity stops). Every v24.h4
    statistic is read with seed set 'mixed', so the U, F, D0, D100 and block records of rule 3 come from the same paired
    draws as the registered H4 interval (l.435)."""
    import verdicts as V
    if stat_id == "v24.h4" or stat_id.startswith("v24.h4:"):
        seed_set = H4_SEED_SET
    return V.find_record(inp["rec_idx"], stat_id, ds, list(models), version, seed_set, q=q)


def _lead(inp, b, models, version):
    """{"point", "lower", "lower_low_fill", "lower_high_fill"} of the lead statistic of one benchmark and record version,
    or None (no record, or not evaluable). Records of h5_pool.py --lead: seed set mixed, over windows (q None); only the
    record that votes counts (extra.votes_in_rule_1), on NeurIPS 2020 tasks 3-4 the one over the windows before
    2020-03-20 (extra.windows_scope = 'pre_closure', l.306)."""
    import verdicts as V

    def voting(r):
        ex = r.get("extra") or {}
        return ex.get("votes_in_rule_1", True) is True and (b != "nips_task34" or ex.get("windows_scope") == "pre_closure")
    r = V.find_record(inp["rec_idx"], "v24.lead:median", b, list(models), version, "mixed", q=None, where=voting)
    if not r or not r["evaluable"] or not ci_ok(r["ci"]):
        return None
    nb = r.get("nan_bound_ci") or {}
    lo, hi = nb.get("low") or [None, None], nb.get("high") or [None, None]
    return {"point": r["point"], "lower": r["ci"][0], "lower_low_fill": lo[0], "lower_high_fill": hi[0]}


LEAD_RULE_KEYS = {"registered": "votes_registered", "sensitivity": "votes_sensitivity_original_and_fold_paired"}


def lead_missing_unjustified(inp, b, e):
    """N3 (decision log D-52; l.152, l.431): a benchmark that h5_pool.py --lead keeps in u because a required fit is missing
    (status missing_fit, or no per-fit draws for a model) is in u legitimately only if that fit is incomplete at V2_FREEZE
    in the manifest (verdicts.Completeness; without a manifest every cell counts as present). Fits absent by design
    (Table 6.3: no eligible window with fits for every named model) and undefined estimates (an empty seed intersection,
    an undefined median or lower end) are not missing fits. Returns the unjustified entries."""
    comp = inp.get("comp")

    def complete(m, q):
        return comp is None or all(comp.cell(m, b, arm, q)[0] for arm in ("S", "G"))
    bad = []
    if e.get("status") == "missing_fit":
        for x in e.get("missing") or []:
            if x.get("model") and complete(x["model"], x.get("q")):
                bad.append(f"{b}:{x['model']}@q{x.get('q')} ({x.get('reason')})")
            elif not x.get("model"):
                # "no eligible window has fits for all named models by design": checked against Table 6.3 itself (D-60)
                named = set(inp["params"]["lists"]["headline_models"])
                alias = {"probe": "ours"}
                wins = [r for r in inp.get("table_6_3") or [] if r["benchmark"] == b and r["q"] in lead_benchmarks(inp["table_6_3"]).get(b, [])
                        and named <= {alias.get(m, m) for m in r["models_with_G_by_design"].split(",") if m}]
                if wins:
                    bad.append(f"{b}: 'by design' but Table 6.3 has windows {[r['q'] for r in wins]} with every named model")
    elif e.get("status") == "undefined" and str(e.get("reason") or "").startswith("no fitdraws for "):
        m = str(e["reason"])[len("no fitdraws for "):]
        if all(complete(m, q) for q in e.get("windows") or []):
            bad.append(f"{b}:{m} (no fitdraws)")
    return bad


def rule1_from_inputs(inp, Nb, pr):
    """Rule 1 from the S4 records of h5_pool.py --lead, checked against the votes that h5_pool.py itself wrote in
    lead_rule_v24.json (inp['lead_rule'], when supplied): a registered vote or uncertain mark that differs, or a voting
    benchmark outside N, stops the run (V24-STOP SCHEMA), so the two modules cannot read rule 1 differently."""
    import v24_schema as SC
    L = pr["lists"]
    per = {b: {v: _lead(inp, b, L["headline_models"], LEAD_RECORD_VERSION[v]) for v in LEAD_REGISTERED} for b in Nb}
    s1, par = rule1(per, sorted(Nb), pr, LEAD_REGISTERED)
    _, par_s = rule1(per, sorted(Nb), pr, LEAD_SENSITIVITY)
    s1["params"]["sensitivity_original_and_fold_paired"] = {k: par_s[k] for k in ("k", "N", "u", "range", "votes", "uncertain")}
    lr = inp.get("lead_rule")
    if not lr:
        # N3 (decision log D-52): without h5_pool's lead summary every benchmark would fall into u and rule 1 would pick
        # the full-period lead silently; the summary is required
        SC.stop("MISSING_REQUIRED", "rule 1 needs lead_rule_v24.json of h5_pool.py --lead (V24_LEAD)")
    s1["params"]["source"] = "S4 records v24.lead:median = h5_pool lead_rule_v24.json votes"
    if lr:
        bench = lr.get("benchmarks") or {}
        extra = sorted(set(bench) - set(Nb))
        if extra:
            SC.stop("SCHEMA", f"rule 1: h5_pool voting benchmarks {extra} are not in N (Table 6.3: {sorted(Nb)})")
        absent = sorted(set(Nb) - set(bench))
        if absent:
            SC.stop("MISSING_REQUIRED", f"rule 1: benchmarks of N {absent} have no entry in lead_rule_v24.json (N3)")
        unjust = [x for b in sorted(Nb) for x in lead_missing_unjustified(inp, b, bench[b])]
        if unjust:
            SC.stop("MISSING_REQUIRED", f"rule 1: h5_pool counts fits as missing that are complete at V2_FREEZE: {unjust} "
                                        f"(only cells incomplete at V2_FREEZE may be missing, l.152; N3)")
        want = {True: "votes", False: "no", None: "missing"}
        diff = []
        for b in sorted(Nb):
            e = bench.get(b) or {}
            hv = want[e.get(LEAD_RULE_KEYS["registered"])]
            if hv != par["votes"][b]:
                diff.append(f"{b}: h5_pool {hv}, records {par['votes'][b]}")
            elif hv != "missing" and bool(e.get(LEAD_RULE_KEYS["registered"] + "_uncertain")) != (b in par["uncertain"]):
                diff.append(f"{b}: uncertain mark differs")
        if diff:
            SC.stop("SCHEMA", f"rule 1: h5_pool votes and the S4 records disagree: {diff}")
        sens = {b: want[(bench.get(b) or {}).get(LEAD_RULE_KEYS["sensitivity"])] for b in sorted(Nb)}
        s1["params"]["sensitivity_original_and_fold_paired"]["agrees_with_h5_pool"] = sens == par_s["votes"]
    return s1, par


def blr_by_design(table_6_3, q="0.7"):
    """benchmarks whose q = 0.7 design has Best-LR+ fits (Table 6.3, models_with_G_by_design), for rule 2 (l.433)"""
    return sorted({r["benchmark"] for r in table_6_3 if str(r.get("q")) == q
                   and "bestlrplus" in str(r.get("models_with_G_by_design", "")).split(",")})


def select_all(inp, S5):
    """every sentence that the T1 rules select, from the S5 hypotheses and the S4 records present"""
    import verdicts as V
    import v24_schema as SC_
    pr = inp["params"]
    L = pr["lists"]
    out = []
    # summary slot of every hypothesis and the wording when versions disagree
    for h in ("H1", "H2", "H3", "H4", "H5", "H6"):
        e = S5["hypotheses"][h]
        us = e["unread_subset"]
        den = (f"{e['counts']['k']}/{e['counts']['n']}" if h == "H3" else f"{len(e['missing_cells'])} missing cells")
        out.append(S(None, h, "verdict", {"hyp": h, "verdict_word": V.WORD[e["verdict"]],
                                          "label": e["evidence_label"], "denominator": den,
                                          "unread": us if isinstance(us, str) else us["verdict"]}))
        d = version_disagreement(h, e["versions"])
        if d:
            out.append(d)
    # title
    t = S5["title"]
    out.append(S(None, "Title", "title", {"label": t["label"], "title": t["title"], "condition_a": t["condition_a"],
                                          "condition_b": t["condition_b"], "n_pass": t["n_pass"]}))
    # rule 1
    Nb = lead_benchmarks(inp.get("table_6_3") or [])
    s1, _ = rule1_from_inputs(inp, Nb, pr)
    out.append(s1)
    # rule 2
    # N5 (decision log D-58): the named-benchmark sentence takes the evaluable flag of the title input
    # (verdicts.headline_input: the record's flag and the V2_FREEZE completeness of the six headline models, l.353, F9),
    # so rule 2 never calls the gap positive on a benchmark the title rule counts as not evaluable; the observed range
    # leaves out benchmarks with an incomplete headline cell in the same way
    named = L["named_benchmark"]
    tin = (S5.get("title") or {}).get("input") or {}
    hs = _rec(inp, "v24.headline_sg:median", named, L["headline_models"], "fold_paired")
    if hs is not None:
        hs = dict(hs, evaluable=bool(hs["evaluable"] and (tin.get(named) or {}).get("evaluable")))
    pts, excl = {}, []
    for b in L["benchmarks"]:
        r = _rec(inp, "v24.headline_sg:median", b, L["headline_models"], "registered")
        if r and r["evaluable"]:
            if V.headline_incomplete(inp, b):
                excl.append(b)
                continue
            pts[b] = r["point"]
    s2 = rule2(named, hs, pts, _rec(inp, "v24.headline_spg:median", named, L["headline_models"], "fold_paired"))
    s2[0]["params"]["range_leaves_out_incomplete"] = excl
    out += s2
    # l.433 (D-65): the summary that includes Best-LR+, on the benchmarks that have Best-LR+ by design at q = 0.7 (Table 6.3);
    # its fold-paired median record (v24.headline_sg_blr:median, written by paired_v24 with headline_sg) is required there
    blr_models = list(L["headline_models"]) + ["bestlrplus"]
    blr_bench = blr_by_design(inp.get("table_6_3") or [])
    absent = [b for b in blr_bench if _rec(inp, "v24.headline_sg_blr:median", b, blr_models, "fold_paired") is None]
    if absent:
        SC_.stop("MISSING_REQUIRED", f"rule 2 (l.433): no v24.headline_sg_blr:median record for {absent} (Best-LR+ by design)")
    if named in blr_bench:
        def blr_incomplete(b):         # the six headline models and Best-LR+, S and G, at V2_FREEZE (as F9 / N5)
            comp = inp.get("comp")
            return bool(V.headline_incomplete(inp, b)) or (comp is not None and not (
                comp.cell("bestlrplus", b, "S")[0] and comp.cell("bestlrplus", b, "G")[0]))
        pts_b = {}
        for b in blr_bench:
            r = _rec(inp, "v24.headline_sg_blr:median", b, blr_models, "registered")
            if r and r["evaluable"] and not blr_incomplete(b):
                pts_b[b] = r["point"]
        hb = _rec(inp, "v24.headline_sg_blr:median", named, blr_models, "fold_paired")
        if hb is not None and blr_incomplete(named):
            hb = dict(hb, evaluable=False)
        out.append(rule2_blr(named, hb, pts_b, blr_models, blr_bench))
        out.append(rule2_blr_short(hb, blr_models))
    # rule 3
    # stat IDs as package B writes them (interface request file, B item 3/5): U = v24.h4:U, F = the H4 statistic
    # itself (v24.h4, S-G on >= 10 occurrences), D0, D100, the 32-condition max-T record v24.h4:maxT32 and the block
    # contribution v24.h4:blocks_unseen_minus_other
    pub = L["published_implementations"]
    per_model = {}
    for ds in L["h4_benchmarks"]:
        for m in pub:
            r0 = _rec(inp, "v24.h4:D0", ds, [m], "fold_paired")
            r1 = _rec(inp, "v24.h4:D100", ds, [m], "fold_paired")
            if r0:
                out.append(rule3_direction(m, ds, r0, "D0"))
            if r1:
                out.append(rule3_direction(m, ds, r1, "D100"))
            rb, rt = _rec(inp, "v24.h4:blocks_unseen_minus_other", ds, [m], "fold_paired"), _rec(inp, "v24.h4", ds, [m], "fold_paired")
            if rb:
                out.append(rule3_contribution(m, (_rec(inp, "v24.h4:blocks_total", ds, [m], "fold_paired") or rt or {}).get("ci"),
                                              rb.get("ci"), ds))
            if ds == "nips_task34":
                ru = _rec(inp, "v24.h4:U", ds, [m], "fold_paired")
                per_model[m] = {"D0": (r0 or {}).get("ci"), "U": (ru or {}).get("ci"), "F": (rt or {}).get("ci")}
    k, n, names = rule3_count(per_model, pr)
    k1, _, _ = rule3_count(per_model, pr, "m_sensitivity_points")
    out.append(S(3, "H4", "h4_count", {"k": k, "n": n, "k_sensitivity_1pt": k1}))
    # the 32-condition max-T record of package B: version fold_paired (bound m; the +-1 point bound is version
    # 'sensitivity' and never selects the sentence, l.429), seed set mixed; the models meeting all four conditions are
    # extra.meet_all_four_both (simultaneous bounds of both constructions)
    mt = _rec(inp, "v24.h4:maxT32", "nips_task34", pub, "fold_paired")
    both = list((mt.get("extra") or {}).get("meet_all_four_both") or []) if mt and mt["evaluable"] else []
    k_sim = len(both)
    out.append(S(3, "H4", "h4_general", {"k": k_sim, "models": ", ".join(both)}) if k_sim >= 4 else
               S(3, "H4", "h4_named", {"models": ", ".join(names) or "none", "k_simultaneous": k_sim}))
    # rule 4
    cen = _rec(inp, "v24.census", "pooled", pub, "registered")
    census = {"flips": int(cen["point"]), "n_evaluable": (cen.get("extra") or {}).get("n_evaluable", 0)} if cen and cen["evaluable"] else None
    out += rule4({**S5["hypotheses"]["H6"], "versions": S5["hypotheses"]["H6"]["versions"]}, census)
    # rule 7
    cells = {}
    for ds in L["main_benchmarks"]:
        for m in L["main25_models"]:
            ra = (((inp.get("run_a") or {}).get("all") or {}).get(ds) or {}).get(m, {}).get("contrasts", {}).get("std-gt", {})
            li = _rec(inp, "v24.headline_sg.li", ds, [m], "learner_item")
            pa = _rec(inp, "v24.main25", ds, [m], "fold_paired")
            c = {"point": ra.get("value"), "learner": ra.get("ci"), "item": (li or {}).get("ci")}
            if pa is not None:
                c["paired"] = pa.get("ci")
            cells[f"{m}|{ds}"] = c
    out += rule7(cells)
    # rule 10
    # per cell, as package B writes it (v24.rule10:rg_unseen_minus_fam, one record per H3 roster cell, fold_paired,
    # seed set common, q = 70); no pooled lookup (no pooled combination is registered, B-18)
    rg_cells = []
    for c in S5["hypotheses"]["H3"]["cells"]:
        r = _rec(inp, "v24.rule10:rg_unseen_minus_fam", c["benchmark"], [c["model"]], "fold_paired", "common")
        ev = bool(r and r["evaluable"] and ci_ok(r["ci"]))
        rg_cells.append({"cell": f"{c['model']}|{c['benchmark']}", "status": "ok" if ev else "missing",
                         "ci": r["ci"] if ev else None})
    out += rule10(S5["hypotheses"]["H3"], pr, rg_cells if any(c["status"] == "ok" for c in rg_cells) else None)
    # rule 14
    wins = [{"benchmark": b, "q": "70", "same_under_both_clocks": False} for b in sorted(Nb)]
    for w in inp.get("deployment_windows") or []:
        wins = [x for x in wins if (x["benchmark"], x["q"]) != (w["benchmark"], w["q"])] + [w]
    out += rule14(inp.get("c12") or [], wins)
    # rule 15
    s33 = _rec(inp, "v24.s33", "pooled", pub, "registered")
    if s33:
        ex = s33.get("extra") or {}
        out.append(rule15(ex.get("n_reversed"), ex.get("max_abs_dmargin"), ex.get("k_changed"), ex.get("n_pairs")))
    # rule 17
    exps = []
    for b in L["benchmarks"]:
        e18 = _rec(inp, "v24.e18:exposure", b, [], "registered")
        if e18 and e18["evaluable"]:
            ex = e18.get("extra") or {}
            exps.append({"benchmark": b, "record_key": e18["record_key"],
                         **{k: ex.get(k) for k in ("before", "between", "at", "after", "n_added")}})
    out += rule17(exps)
    # rule 8 (only where run F's references and local values are supplied)
    for f in inp.get("fidelity") or []:
        out += rule8(f["model"], f["benchmark"], f["local"], [tuple(x) for x in f["references"]])
    return out


# --------------------------------------------------------------------------------------------- completeness (l.602)
# Items of tier T2 of the v2.4 work breakdown (the author's local work breakdown, rows with layer T2): registered by
# description, code committed after the first v2 reading (section 8.6, l.592). Secondary analyses by breakdown row:
# A10: 44; B08: 2; B09: 13; B10: 21; B11: 22, 26, 29, 32, 39, 41; B12: 28; C05: 11; C06: 14; C07: 15;
# C08: 23, 24, 25, 27, 42; C09: 33, 34, 38, 40; C10: 18; C11: 31; C12: 30, 43. Rules (row A05b): 5, 6, 9, 11, 12, 13, 16.
# The same list is registration/v24_t2_items.tsv; checks/test_verdicts.py (F21) keeps the two equal.
SECONDARY_T2 = {2, 11, 13, 14, 15, 18, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 38, 39, 40, 41, 42, 43, 44}
RULES_T2 = {5, 6, 9, 11, 12, 13, 16}


def registry():
    """every registered item of section 8.6 (l.602): H1-H6, the four secondary analyses of Addendum v2.1, the 44
    secondary analyses of section 11, each rule of section 7 and the title, with the file and line that register it"""
    items = [(h, f"{ADD} l.{l}", h) for h, l in (("H1", 156), ("H2", 157), ("H3", 158), ("H4", 159), ("H5", 160), ("H6", 161))]
    items += [(f"v2.1 secondary {k}", f"ADDENDUM_v2_1.md, secondary analysis {k}", "Secondary") for k in (1, 2, 3, 4)]
    items += [(f"secondary {k}", f"{ADD} l.{735 + k}", "Secondary") for k in range(1, 45)]
    items += [(f"rule {k}", f"{ADD} l.{429 + 2 * k}", RULE_ITEM[k]) for k in range(1, 18)]
    items += [("title", f"{ADD} l.391", "Title")]
    return items


def completeness(inp, S5):
    """Appendix A registration completeness rows; code/commit/output fields come from inp['completeness_registry']
    ({item: {code_sha256, commit_time, output, output_sha256, reason_not_run}}) and the first reading from
    inp['read_log'] when supplied; every item gets a location, or a reason when it was not run."""
    reg = inp.get("completeness_registry") or {}
    fired_rules = {s["rule"] for s in S5.get("sentences", []) if s["fired"] and s["rule"]}
    first_read = (inp.get("read_log") or {}).get("first_v2_reading")
    rows = []
    for item, at, place in registry():
        r = reg.get(item, {})
        loc = PLACEMENT[place]
        rule_no = int(item.split()[1]) if item.startswith("rule ") else None
        reason = r.get("reason_not_run")
        if not r.get("output") and not reason:
            k = int(item.split()[-1]) if item.startswith("secondary ") else None
            reason = ("registered by description; code committed after the first v2 reading"
                      if (k in SECONDARY_T2 or rule_no in RULES_T2) else "output not supplied")
        rows.append({"item": item, "registered_at": at, "code_sha256": r.get("code_sha256"),
                     "commit_time": r.get("commit_time"), "first_read_time": first_read, "output": r.get("output"),
                     "output_sha256": r.get("output_sha256"), "location": f"{loc[0]} | {loc[1]}",
                     "rule_fired": (rule_no in fired_rules) if rule_no else None, "reason_not_run": reason})
    return rows
