"""Check every directional claim in the paper text against the frozen outputs. Prints PASS / FAIL per claim.

usage: python -I verify_claims.py <gt_an3 q70 text> <rank json> <school json> <cutoff_numbers.tex>
"""
import json, re, sys

an3, rkp, schp, cutn = sys.argv[1:5]
an, cur, mod = {}, None, None
for line in open(an3, encoding="utf-8"):
    m = re.match(r"=== (\S+) \(q=(\d+)%", line)
    if m: cur = m.group(1); an[cur] = {}; continue
    m = re.match(r"  (\w+)\s+std ([\d.]+)\((\d+)\)", line)
    if m and cur: mod = m.group(1); an[cur][mod] = {}; continue
    m = re.match(r"\s+(\w+)-(\w+)\s+([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", line)
    if m and cur and mod: an[cur][mod][f"{m.group(1)}-{m.group(2)}"] = (float(m.group(3)), float(m.group(4)), float(m.group(5)))
    m = re.match(r"\s+cold start \(std/gt/delta, share\): (.*)", line)
    if m and cur and mod: an[cur][mod]["cold"] = {k: (float(d), int(s)) for k, _, _, d, s in re.findall(r"(unseen|1-9|10-99|100\+) ([\d.]+)/([\d.]+)/([+-][\d.]+) \((\d+)%\)", m.group(1))}
rk = json.load(open(rkp, encoding="utf-8")); sch = json.load(open(schp, encoding="utf-8"))
DS = ["assist2017", "nips_task34", "assist2009", "ednet", "algebra2005"]
MOD = ["ours", "akt", "simplekt", "sparsekt", "qdkt"]; SEQ = MOD[1:]
res = []
def chk(name, ok, detail=""): res.append(ok); print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

g = {(ds, m): an[ds][m]["std-gt"] for ds in DS for m in MOD if "std-gt" in an.get(ds, {}).get(m, {})}
chk("abstract: every S-G gap positive (5 ds x models)", all(v[0] > 0 for v in g.values()), f"n={len(g)}, min={min(v[0] for v in g.values()):.2f}")
chk("INFO (text uses gapCIphrase): every S-G interval excludes zero", all(v[1] > 0 for v in g.values()), str([k for k, v in g.items() if v[1] <= 0]))
for ds in ["assist2017", "nips_task34", "ednet"]:
    o = an[ds]["ours"]; chk(f"decomp {ds}: probe later-time R-G > less-data S-R", o["r-gt"][0] > o["std-r"][0], f"R-G {o['r-gt'][0]:.2f} vs S-R {o['std-r'][0]:.2f}")
    s = [(m, an[ds][m]["r-gt"][0], an[ds][m]["std-r"][0]) for m in SEQ if "r-gt" in an[ds].get(m, {})]
    if ds != "ednet": chk(f"decomp {ds}: R-G > S-R for every sequence model", all(a > b for _, a, b in s), str([(m, round(a, 2), round(b, 2)) for m, a, b in s]))
    else: chk("decomp ednet: sequence models have parts of similar size (|R-G - (S-R)| < 1 each)", all(abs(a - b) < 1 for _, a, b in s), str([(m, round(a, 2), round(b, 2)) for m, a, b in s]))
q = an["assist2009"]["qdkt"].get("r-gt"); lts = {m: an["assist2009"][m]["r-gt"] for m in MOD if "r-gt" in an["assist2009"].get(m, {})}
chk("AS2009: smallest later-time part is qDKT and its CI includes zero", min(lts, key=lambda m: lts[m][0]) == "qdkt" and q[1] <= 0 <= q[2], str({m: tuple(round(x, 2) for x in v) for m, v in lts.items()}))
alg = [abs(an["algebra2005"][m][k][0]) for m in MOD for k in ("r-gt", "std-r") if k in an["algebra2005"].get(m, {})]
chk("Algebra: both parts small (|x| < 1)", max(alg) < 1, f"max {max(alg):.2f}")
for ds in ["assist2017", "nips_task34", "ednet"]:
    p = rk[ds]["pre_T_control"]["ours"]; chk(f"pre-T {ds}: probe pre-T gap < 1/3 of post-T", p["pre_T"]["gap"] < p["post_T"]["gap"] / 3, f"{p['pre_T']['gap']:.2f} vs {p['post_T']['gap']:.2f}")
exc = [(ds, m) for ds in DS for m, p in rk[ds].get("pre_T_control", {}).items() if p.get("pre_T") and p.get("post_T") and p["pre_T"]["gap"] > p["post_T"]["gap"]]
chk("pre-T exceeds post-T only for AS2009 qDKT", exc == [("assist2009", "qdkt")], str(exc))
for ds in ["assist2017", "nips_task34"]:
    c = an[ds]["ours"]["cold"]; cq = an[ds]["qdkt"]["cold"]
    seen = [c[k][0] for k in ("10-99", "100+") if k in c]
    chk(f"cold {ds}: unseen-item gap > overall probe gap", c["unseen"][0] > an[ds]["ours"]["std-gt"][0], f"{c['unseen'][0]:.1f} vs {an[ds]['ours']['std-gt'][0]:.2f}")
    chk(f"cold {ds}: gap also positive on frequent items (>=10)", all(x > 0 for x in seen), str(seen))
rare = []
for ds in DS:
    for m in ("ours", "qdkt"):
        if ds == "algebra2005": continue
        c = an.get(ds, {}).get(m, {}).get("cold")
        if not c: continue
        def pool(keys):
            ks = [k for k in keys if k in c]; w = sum(c[k][1] for k in ks)
            return sum(c[k][0] * c[k][1] for k in ks) / w if w else None
        lo, hi = pool(["unseen", "1-9"]), pool(["10-99", "100+"])
        if lo is not None and hi is not None: rare.append((ds, m, round(lo, 2), round(hi, 2)))
chk("abstract: where the gap is large (not Algebra05), larger on rare/unseen items (<10) than on frequent (>=10)", all(a > b for _, _, a, b in rare), str([r for r in rare if r[2] <= r[3]]) + f" n={len(rare)}")
for ds in ["nips_task34", "ednet"]:
    h = rk[ds]["horizon"]["ours"]; ks = [k for k in ("0-7d", "7-30d", "30d+") if k in h]
    chk(f"horizon {ds}: probe gap grows with time since T", all(h[a]["gap"] < h[b]["gap"] for a, b in zip(ks, ks[1:])), str([(k, round(h[k]["gap"], 2)) for k in ks]))
fa = [v["gap"] for k, v in rk["assist2017"]["repeat_split"]["ours"].items() if k.startswith("first attempt")]
chk("first attempts AS2017: gap still clearly positive", fa and fa[0] > 1, str(fa))
co = rk["assist2009"]["cohort"]["ours"]; nl = [v["gap"] for k, v in co.items() if k.startswith("new learner")]; cl = [v["gap"] for k, v in co.items() if k.startswith("continuing")]
chk("AS2009 cohort: new-learner gap > continuing", nl and cl and nl[0] > cl[0], f"{nl} vs {cl}")
for ds in DS:
    r = rk[ds]["ranking"]["gt"]; n = len(r["models"]); fl = r["pairs_flipped_point"]
    top_s = max(r["auc_std"], key=r["auc_std"].get); top_g = max(r["auc_gt"], key=r["auc_gt"].get)
    chk(f"rank {ds}: probe first under S and G (or tied within 0.1)", r["auc_std"]["ours"] >= r["auc_std"][top_s] - 0.1 and r["auc_gt"]["ours"] >= r["auc_gt"][top_g] - 0.1, f"S top {top_s}, G top {top_g}; flips {fl}/{n*(n-1)//2}, n={n}")
for ds, exp in (("assist2017", 0), ("algebra2005", 0), ("ednet", 1)):
    chk(f"rank {ds}: flips as stated ({exp})", rk[ds]["ranking"]["gt"]["pairs_flipped_point"] == exp, str(rk[ds]["ranking"]["gt"]["pairs_flipped_point"]))
r = rk["nips_task34"]["ranking"]["gt"]; seq = [m for m in SEQ if m in r["auc_std"]]
chk("NIPS: Best-LR+ below every sequence model under S", all(r["auc_std"]["bestlrplus"] < r["auc_std"][m] for m in seq), str({m: round(r["auc_std"][m], 2) for m in seq + ["bestlrplus"]}))
chk("NIPS: Best-LR+ above every sequence model under G", all(r["auc_gt"]["bestlrplus"] > r["auc_gt"][m] for m in seq), str({m: round(r["auc_gt"][m], 2) for m in seq + ["bestlrplus"]}))
r9 = rk["assist2009"]["ranking"]["gt"]; pp = r9["pairs"].get("ours|bestlrplus") or r9["pairs"].get("bestlrplus|ours")
oth = {m: v for m, v in r9["auc_gt"].items() if m not in ("ours", "bestlrplus")}
chk("AS2009 G: probe and Best-LR+ tied (<0.1, flip prob 0.3-0.7) and both above the rest", abs(pp["d_X"]) < 0.1 and 0.3 <= pp["flip_prob_boot"] <= 0.7 and min(r9["auc_gt"]["ours"], r9["auc_gt"]["bestlrplus"]) > max(oth.values()), str(pp))
for ds in ("assist2017", "nips_task34", "ednet", "algebra2005"):
    rr = rk[ds]["ranking"]["gt"]; chk(f"rank {ds}: probe strictly first under S and G", all(rr[a]["ours"] == max(rr[a].values()) for a in ("auc_std", "auc_gt")), "")
a9 = an["assist2009"]; w = [m for m in MOD if "r-gt" in a9.get(m, {}) and a9[m]["r-gt"][0] > a9[m]["std-r"][0]]
chk("AS2009: later-time part dominates for every model except qDKT", sorted(w) == sorted(m for m in MOD if m != "qdkt"), str(w))
ef = [k for k, v in rk["ednet"]["ranking"]["gt"]["pairs"].items() if v["flip_point"]]
chk("EdNet: the only flipped pair is between probe ablations (pop_only, marginal)", ef == ["pop_only|marginal"] or ef == ["marginal|pop_only"], str(ef))
chk("ranking: 8 models on the five main benchmarks", all(len(rk[ds]["ranking"]["gt"]["models"]) == 8 for ds in DS), str({ds: len(rk[ds]["ranking"]["gt"]["models"]) for ds in DS}))
nm = [(k, m, v["grp_minus_rnd"]) for k, s in sch.items() for m, v in s["models"].items()]
chk("school: grp < rnd in every model-split pair", all(x < 0 for _, _, x in nm), str([t for t in nm if t[2] >= 0]))
for k, s in sch.items():
    kt = {m: v["auc_grp"] for m, v in s["models"].items() if m in MOD}
    chk(f"school {k}: probe highest grp AUC among KT models", max(kt, key=kt.get) == "ours", str({m: round(v, 1) for m, v in kt.items()}))
chk("school: AS2017 splits hold out one school each", all(sch[k]["held_out_schools"] == 1 for k in sch if k.startswith("assist2017")), "")
print(open(cutn, encoding="utf-8").read().strip())
print(f"\n{sum(res)}/{len(res)} claims pass")
