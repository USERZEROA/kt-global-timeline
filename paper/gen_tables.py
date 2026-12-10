"""Build the LaTeX tables of the paper from the frozen analysis outputs (no numbers are typed by hand).

usage: python -I gen_tables.py <gt_an3 text> <p1_rank_horizon json> <out .tex>
"""
import json, re, sys

an3_path, rank_path, out_path = sys.argv[1:4]
DS = ["assist2017", "nips_task34", "assist2009", "ednet", "algebra2005"]
DSN = {"assist2017": "AS2017", "nips_task34": "NIPS34", "assist2009": "AS2009", "ednet": "EdNet", "algebra2005": "Algebra05",
       "assist2012": "AS2012", "bridge2algebra2006": "Bridge06", "xes3g5m": "XES3G5M"}
MOD = ["ours", "akt", "simplekt", "sparsekt", "qdkt"]
MODN = {"ours": "Probe (tree)", "pop_only": "Population-only", "marginal": "Item-difficulty", "akt": "AKT", "simplekt": "simpleKT",
        "sparsekt": "sparseKT", "qdkt": "qDKT", "bestlrplus": "Best-LR+"}

# ---- parse gt_analyze3 text ------------------------------------------------------------------------------------
an = {}
cur = mod = None
for line in open(an3_path, encoding="utf-8"):
    m = re.match(r"=== (\S+) \(q=70%", line)
    if m:
        cur = m.group(1); an[cur] = {}; continue
    m = re.match(r"  (\w+)\s+std ([\d.]+)\((\d+)\)(.*)", line)
    if m and cur:
        mod = m.group(1); an[cur][mod] = {"std": float(m.group(2)), "n_std": int(m.group(3))}
        for arm, v, n in re.findall(r"(\w+) ([\d.]+)\((\d+)\)", m.group(4)):
            an[cur][mod][arm] = float(v); an[cur][mod]["n_" + arm] = int(n)
        continue
    m = re.match(r"\s+(\w+)-(\w+)\s+([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] folds \[([\d, ]+)\]", line)
    if m and cur and mod:
        an[cur][mod][f"{m.group(1)}-{m.group(2)}"] = (float(m.group(3)), float(m.group(4)), float(m.group(5)), len(m.group(6).split(",")))
        continue
    m = re.match(r"\s+cold start \(std/gt/delta, share\): (.*)", line)
    if m and cur and mod:
        an[cur][mod]["cold"] = re.findall(r"(unseen|1-9|10-99|100\+) ([\d.]+)/([\d.]+)/([+-][\d.]+) \((\d+)%\)", m.group(1))

rk = json.load(open(rank_path, encoding="utf-8"))
f1 = lambda x: f"{x:.1f}"
f2 = lambda x: f"{x:+.2f}"
ci = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
out = []

# ---- Table 2: gap on post-T events -----------------------------------------------------------------------------
out.append(r"\begin{table}[t]\centering\small")
out.append(r"\caption{AUC ($\times100$) on the same post-$T$ test events ($q=0.7$) under the standard random learner split (S) and the global-timeline arm (G), and the gap $\Delta=S-G$ with a 95\% two-level bootstrap interval (learners $\times$ training replicates). Folds paired per contrast.}\label{tab:gap}")
out.append(r"\begin{tabular}{llrrl}\toprule Dataset & Model & S & G & $\Delta$ [95\% CI] \\ \midrule")
for ds in DS:
    for i, mo in enumerate(m for m in MOD if m in an.get(ds, {}) and "std-gt" in an[ds][m]):
        r = an[ds][mo]
        out.append(f"{DSN[ds] if i == 0 else ''} & {MODN[mo]} & {f1(r['std'])} & {f1(r['gt'])} & {ci(r['std-gt'])} \\\\")
    out.append(r"\addlinespace")
out.append(r"\bottomrule\end{tabular}\end{table}")

# ---- Table 3: decomposition ----------------------------------------------------------------------------------------
out.append(r"\begin{table}[t]\centering\small")
out.append(r"\caption{Decomposition of the gap: $\Delta=(S-R)+(R-G)$, where R is trained on randomly chosen whole training rows with the same number of positions as G (all calendar times). $S-R$ is the effect of having less data, $R-G$ the effect of training only on the past.}\label{tab:decomp}")
out.append(r"\begin{tabular}{llll}\toprule Dataset & Model & Less data $S-R$ & Later time $R-G$ \\ \midrule")
for ds in DS:
    for i, mo in enumerate(m for m in MOD if m in an.get(ds, {}) and "std-r" in an[ds][m] and "r-gt" in an[ds][m]):
        r = an[ds][mo]
        out.append(f"{DSN[ds] if i == 0 else ''} & {MODN[mo]} & {ci(r['std-r'])} & {ci(r['r-gt'])} \\\\")
    out.append(r"\addlinespace")
out.append(r"\bottomrule\end{tabular}\end{table}")

# ---- Table 4: item cold start ---------------------------------------------------------------------------------------
out.append(r"\begin{table}[t]\centering\small")
out.append(r"\caption{Gap $S-G$ by how often the item occurs in the G arm's training rows of the same fold (share of post-$T$ events in brackets).}\label{tab:cold}")
out.append(r"\begin{tabular}{lllll}\toprule Dataset & Model & unseen & 1--9 & $\ge$10 \\ \midrule")
for ds in DS:
    for i, mo in enumerate(m for m in ["ours", "qdkt"] if m in an.get(ds, {}) and an[ds][m].get("cold")):
        c = {k: (float(d), int(s)) for k, _, _, d, s in an[ds][mo]["cold"]}
        def cell(keys):
            ks = [k for k in keys if k in c]
            if not ks: return "--"
            share = sum(c[k][1] for k in ks)
            d = sum(c[k][0] * c[k][1] for k in ks) / max(share, 1)
            return f"{d:+.1f} ({share}\\%)"
        out.append(f"{DSN[ds] if i == 0 else ''} & {MODN[mo]} & {cell(['unseen'])} & {cell(['1-9'])} & {cell(['10-99', '100+'])} \\\\")
out.append(r"\bottomrule\end{tabular}\end{table}")

# ---- Table 5: rankings -------------------------------------------------------------------------------------------
out.append(r"\begin{table}[t]\centering\small")
_xn = sorted({len(rk[d]["ranking"]["gt"]["models"]) for d in ("assist2012", "bridge2algebra2006", "xes3g5m") if rk.get(d, {}).get("ranking", {}).get("gt")})
RKCAP = "8 models on the five main benchmarks; " + (f"{_xn[0]} models" if len(_xn) == 1 else "/".join(map(str, _xn)) + " models") + " on the three added benchmarks"
out.append(r"\caption{Agreement of model rankings between S and G: Kendall $\tau$ with a learner-bootstrap interval, and the number of model pairs whose order flips (" + RKCAP + r").}\label{tab:rank}")
out.append(r"\begin{tabular}{lrlr}\toprule Dataset & Models & Kendall $\tau$ [95\% CI] & Flipped pairs \\ \midrule")
for ds in DS + ["assist2012", "bridge2algebra2006", "xes3g5m"]:
    g = rk.get(ds, {}).get("ranking", {}).get("gt")
    if not g: continue
    n = len(g["models"])
    out.append(f"{DSN[ds]} & {n} & {g['kendall_tau']:.2f} [{g['tau_ci'][0]:.2f}, {g['tau_ci'][1]:.2f}] & {g['pairs_flipped_point']}/{n*(n-1)//2} \\\\")
out.append(r"\bottomrule\end{tabular}\end{table}")

# ---- Table 6: pre-T control and horizon (probe) ------------------------------------------------------------------
out.append(r"\begin{table}[t]\centering\small")
out.append(r"\caption{Negative control and horizon for the probe: the gap on test events before $T$ (for these events both arms' training data contain other learners' later interactions, so a gap that reflects training on the future should be small) and after $T$, and the post-$T$ gap by time since $T$. ASSISTments 2009 has an event order but no clock, so its time columns are empty.}\label{tab:pret}")
out.append(r"\begin{tabular}{lllll}\toprule Dataset & before $T$ & after $T$ & 0--7 d & 30 d+ \\ \midrule")
for ds in DS:
    d = rk.get(ds, {})
    pre = d.get("pre_T_control", {}).get("ours", {}); hz = d.get("horizon", {}).get("ours", {})
    def g(x, key="gap"):
        if not x or key not in x: return "--"
        c = x.get(key + "_ci")
        return f"{x[key]:+.2f}" + (f" [{c[0]:+.2f}, {c[1]:+.2f}]" if c else "")
    out.append(f"{DSN[ds]} & {g(pre.get('pre_T', pre.get('before')))} & {g(pre.get('post_T', pre.get('after')))} & {g(hz.get('0-7d'))} & {g(hz.get('30d+'))} \\\\")
out.append(r"\bottomrule\end{tabular}\end{table}")

# ---- Table 7: school-grouped split (optional 4th argument) ----------------------------------------------------
sch = json.load(open(sys.argv[4], encoding="utf-8")) if len(sys.argv) > 4 else {}
SCHN = {"assist2009_schA": "AS2009, split A", "assist2017_sch1": "AS2017, split 1", "assist2017_sch3": "AS2017, split 3"}
SMOD = ["ours", "akt", "simplekt", "sparsekt", "qdkt", "pop_only", "marginal"]
mm = lambda x: f"{x:+.2f}".replace("-", "$-$")
if sch:
    out.append(r"\begin{table}[t]\centering\small")
    out.append(r"\caption{School-grouped split: AUC ($\times100$) of the same held-out test learners when no training row comes from their schools (grp) and when an equal amount of training rows is drawn at random from all schools (rnd), with the paired difference and a 95\% learner-bootstrap interval.}\label{tab:school}")
    out.append(r"\begin{tabular}{llrrl}\toprule Split (eval.\ learners) & Model & grp & rnd & grp$-$rnd [95\% CI] \\ \midrule")
    for k in SCHN:
        if k not in sch: continue
        ms = [m for m in SMOD if m in sch[k]["models"]]
        for i, mo in enumerate(ms):
            r = sch[k]["models"][mo]
            lab = f"{SCHN[k]} ({sch[k]['eval_learners']})" if i == 0 else ""
            out.append(f"{lab} & {MODN[mo]} & {f1(r['auc_grp'])} & {f1(r['auc_rnd'])} & {mm(r['grp_minus_rnd'])} [{mm(r['ci'][0])}, {mm(r['ci'][1])}] \\\\")
        out.append(r"\addlinespace")
    out.append(r"\bottomrule\end{tabular}\end{table}")

_neg = re.compile(r"(?<=[\s\[(])-(?=\d)")   # proper minus signs in table cells (captions untouched)
out = [l if "caption{" in l else _neg.sub("$-$", l) for l in out]
open(out_path, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("datasets parsed:", {k: sorted(v) for k, v in an.items() if k in DS})
print("pre_T keys example:", list(rk.get("assist2017", {}).get("pre_T_control", {}).get("ours", {}).keys())[:6])

# ---- numbers.tex: every number quoted in the text, as macros -------------------------------------------------
num_path = out_path.replace(".tex", "_numbers.tex")
mac = {}
gaps = [an[ds][m]["std-gt"][0] for ds in DS for m in MOD if m in an.get(ds, {}) and "std-gt" in an[ds][m]]
mac["GapLo"] = f"{min(gaps):.1f}"; mac["GapHi"] = f"{max(gaps):.1f}"
L = {"assist2017": "AS", "nips_task34": "NIPS", "assist2009": "ASnine", "ednet": "EdNet", "algebra2005": "Alg"}
for ds, tag in L.items():
    r = an.get(ds, {}).get("ours", {})
    if "std-gt" in r: mac[f"gap{tag}Probe"] = f"{r['std-gt'][0]:.2f}"
    if "r-gt" in r: mac[f"lt{tag}Probe"] = f"{r['r-gt'][0]:.2f}"
    if "std-r" in r: mac[f"ld{tag}Probe"] = f"{r['std-r'][0]:.2f}"
    seq = [an[ds][m]["std-gt"][0] for m in ["akt", "simplekt", "sparsekt", "qdkt"] if m in an.get(ds, {}) and "std-gt" in an[ds][m]]
    if seq: mac[f"gap{tag}SeqLo"] = f"{min(seq):.2f}"; mac[f"gap{tag}SeqHi"] = f"{max(seq):.2f}"
    lts = [an[ds][m]["r-gt"][0] for m in MOD if m in an.get(ds, {}) and "r-gt" in an[ds][m]]
    lds = [an[ds][m]["std-r"][0] for m in MOD if m in an.get(ds, {}) and "std-r" in an[ds][m]]
    if lts: mac[f"lt{tag}Lo"] = f"{min(lts):.2f}"; mac[f"lt{tag}Hi"] = f"{max(lts):.2f}"
    if lds: mac[f"ld{tag}Lo"] = f"{min(lds):.2f}"; mac[f"ld{tag}Hi"] = f"{max(lds):.2f}"
    g = rk.get(ds, {}).get("ranking", {}).get("gt")
    if g: mac[f"tau{tag}"] = f"{g['kendall_tau']:.2f}"; mac[f"flip{tag}"] = str(g["pairs_flipped_point"])
    pre = rk.get(ds, {}).get("pre_T_control", {}).get("ours", {})
    if pre.get("pre_T"): mac[f"pre{tag}Probe"] = f"{pre['pre_T']['gap']:.2f}"
    if pre.get("post_T"): mac[f"post{tag}Probe"] = f"{pre['post_T']['gap']:.2f}"; mac[f"nPost{tag}"] = f"{pre['post_T']['n_events']:,}".replace(",", "{,}")
    for mo, mt in (("ours", "Probe"), ("qdkt", "Qdkt")):
        c = {k: (float(d), int(s)) for k, _, _, d, s in an.get(ds, {}).get(mo, {}).get("cold", [])}
        if "unseen" in c: mac[f"cold{tag}{mt}"] = f"{c['unseen'][0]:.1f}"; mac[f"coldShare{tag}"] = str(c["unseen"][1])

# extra numbers quoted in the text
LONG = {"assist2017": "ASSISTments 2017", "nips_task34": "NeurIPS tasks 3--4", "assist2009": "ASSISTments 2009", "ednet": "EdNet", "algebra2005": "Algebra 2005"}
nz = [(ds, m) for ds in DS for m in MOD if m in an.get(ds, {}) and "std-gt" in an[ds][m] and an[ds][m]["std-gt"][1] <= 0]
if not nz: mac["gapCIphrase"] = "every 95" + chr(92) + "% interval excludes zero"
else: mac["gapCIphrase"] = "every 95" + chr(92) + "% interval excludes zero except " + ", ".join(f"that of {MODN[m]} on {LONG[ds]}" for ds, m in nz)
dec = [(an[ds][m]["r-gt"][0] > an[ds][m]["std-r"][0]) for ds in DS for m in MOD if "r-gt" in an.get(ds, {}).get(m, {}) and "std-r" in an[ds][m]]
mac["decMaj"] = str(sum(dec)); mac["decAll"] = str(len(dec))
ed = [m for m in MOD[1:] if "r-gt" in an.get("ednet", {}).get(m, {}) and "std-r" in an["ednet"][m]]
mac["edSeqLtWins"] = str(sum(an["ednet"][m]["r-gt"][0] > an["ednet"][m]["std-r"][0] for m in ed)); mac["edSeqN"] = str(len(ed))
a = an.get("assist2017", {}).get("ours", {})
if "p-gt" in a: mac["pRecAS"] = f"{a['p-gt'][0]:.2f}"
vs = [abs(an["assist2017"][m]["std-v"][0]) for m in MOD if m in an.get("assist2017", {}) and "std-v" in an["assist2017"][m]]
if vs: mac["vMaxAS"] = f"{max(vs):.2f}"
pg = [an["assist2017"][m].get("pgu-gt", an["assist2017"][m].get("pg-gt", (None,)))[0] for m in MOD if m in an.get("assist2017", {})]
pg = [x for x in pg if x is not None]
if pg: mac["pgMaxAS"] = f"{max(pg):.2f}"
rp = rk.get("assist2017", {}).get("repeat_split", {}).get("ours", {})
for k, v in rp.items():
    if k.startswith("first attempt"): mac["firstAttAS"] = f"{v['gap']:.2f}"
co = rk.get("assist2009", {}).get("cohort", {}).get("ours", {})
for k, v in co.items():
    if k.startswith("new learner"): mac["newLearnASnine"] = f"{v['gap']:.2f}"
    if k.startswith("continuing"): mac["contLearnASnine"] = f"{v['gap']:.2f}"
pr = rk.get("nips_task34", {}).get("ranking", {}).get("gt", {}).get("pairs", {}).get("bestlrplus|qdkt")
if pr: mac["blrQdktStd"] = f"{-pr['d_std']:.2f}"; mac["blrQdktGt"] = f"{pr['d_X']:.2f}"
_xm = sorted({len(rk[d]["ranking"]["gt"]["models"]) for d in ("assist2012", "bridge2algebra2006", "xes3g5m") if rk.get(d, {}).get("ranking", {}).get("gt")})
mac["nModExtra"] = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}.get(_xm[0], str(_xm[0])) if len(_xm) == 1 else "four to seven"
xt = [rk[d]["ranking"]["gt"]["kendall_tau"] for d in ("assist2012", "bridge2algebra2006", "xes3g5m") if rk.get(d, {}).get("ranking", {}).get("gt")]
if xt: mac["tauExtraLo"] = f"{min(xt):.2f}"; mac["tauExtraHi"] = f"{max(xt):.2f}"
hz = rk.get("xes3g5m", {}).get("horizon", {})
if hz.get("akt", {}).get("30d+"): mac["xesAkt"] = f"{hz['akt']['30d+']['gap']:.1f}"; mac["xesNew"] = f"{100*hz['akt']['30d+']['new_item_share_fold0']:.0f}"
if hz.get("qdkt", {}).get("30d+"): mac["xesQdkt"] = f"{hz['qdkt']['30d+']['gap']:.1f}"

if sch:
    d = [r["grp_minus_rnd"] for k in SCHN if k in sch for r in sch[k]["models"].values()]
    nm = [r for k in SCHN if k in sch for m, r in sch[k]["models"].items() if m in SMOD]
    mac["schNeg"] = str(sum(r["grp_minus_rnd"] < 0 for r in nm)); mac["schAll"] = str(len(nm))
    mac["schLo"] = f"{min(abs(x) for x in d):.2f}"; mac["schHi"] = f"{max(abs(x) for x in d):.2f}"
    for k, tag in (("assist2009_schA", "ASnine"), ("assist2017_sch1", "ASone"), ("assist2017_sch3", "ASthree")):
        r = sch.get(k, {}).get("models", {})
        if "ours" in r: mac[f"sch{tag}Probe"] = f"{abs(r['ours']['grp_minus_rnd']):.2f}"
        if "qdkt" in r: mac[f"sch{tag}Qdkt"] = f"{abs(r['qdkt']['grp_minus_rnd']):.2f}"
        if k in sch: mac[f"schN{tag}"] = str(sch[k]["eval_learners"])
        kt = [m for m in ("ours", "akt", "simplekt", "sparsekt", "qdkt") if m in r]
        if kt: mac[f"schTop{tag}"] = MODN[max(kt, key=lambda m: r[m]["auc_grp"])]
    mac["schASnineHeld"] = str(sch.get("assist2009_schA", {}).get("held_out_schools", ""))

BS = chr(92)
lines =[BS + "newcommand{" + BS + k + "}{" + v + "}" for k, v in sorted(mac.items())]
open(num_path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("macros:", len(mac))
