"""Appendix table of the paper: the gap S-G at cut-offs q = 0.6, 0.7, 0.8, from the frozen gt_analyze3 outputs.

usage: python -I gen_cutoff.py <out .tex> <gt_an3 q60 text> <gt_an3 q70 text> <gt_an3 q80 text>
Writes <out>.tex (table tab:cutoff) and <out>_numbers.tex (macros cutLo, cutHi, cutNeg, cutAll).
"""
import re, sys

out_path, paths = sys.argv[1], sys.argv[2:5]
DS = ["assist2017", "nips_task34", "assist2009", "ednet", "algebra2005"]
DSN = {"assist2017": "AS2017", "nips_task34": "NIPS34", "assist2009": "AS2009", "ednet": "EdNet", "algebra2005": "Algebra05"}
SEQ = ["akt", "simplekt", "sparsekt", "qdkt"]


def parse(path):
    an, cur, mod = {}, None, None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"=== (\S+) \(q=(\d+)%", line)
        if m:
            cur = m.group(1); an[cur] = {}; continue
        m = re.match(r"  (\w+)\s+std ([\d.]+)\((\d+)\)", line)
        if m and cur:
            mod = m.group(1); an[cur][mod] = {}; continue
        m = re.match(r"\s+(\w+)-(\w+)\s+([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] folds \[([\d, ]+)\]", line)
        if m and cur and mod:
            an[cur][mod][f"{m.group(1)}-{m.group(2)}"] = (float(m.group(3)), float(m.group(4)), float(m.group(5)), len(m.group(6).split(",")))
    return an


A = [parse(p) for p in paths]
rows, allg = [], []
for ds in DS:
    pc, sc = [], []
    for an in A:
        d = an.get(ds, {})
        pr = d.get("ours", {}).get("std-gt")
        sq = [d[m]["std-gt"][0] for m in SEQ if "std-gt" in d.get(m, {})]
        allg += ([pr[0]] if pr else []) + sq
        pc.append(f"{pr[0]:+.2f} [{pr[1]:+.2f}, {pr[2]:+.2f}]".replace("-", "$-$") if pr else "--")
        sc.append((f"{min(sq):+.2f} to {max(sq):+.2f}".replace("-", "$-$") + f" ({len(sq)})") if sq else "--")
    rows.append(f"{DSN[ds]} & Probe & " + " & ".join(pc) + r" \\")
    rows.append(r" & Sequence models & " + " & ".join(sc) + r" \\ \addlinespace")

tex = [r"\begin{table}[h]\centering\footnotesize",
       r"\caption{Gap $S-G$ (AUC $\times100$) at three cut-offs: the probe with its 95\% two-level bootstrap interval, then the range over the sequence models (number of models with complete runs at the freeze in brackets).}\label{tab:cutoff}",
       r"\begin{tabular}{lllll}\toprule Dataset & & $q=0.6$ & $q=0.7$ & $q=0.8$ \\ \midrule"] + rows + [r"\bottomrule\end{tabular}\end{table}"]
open(out_path, "w", encoding="utf-8").write("\n".join(tex) + "\n")
BS = chr(92)
neg = sum(g < 0 for g in allg)
phr = (f"all {len(allg)} model--benchmark--cut-off gaps are positive" if neg == 0 else
       f"all but one of the {len(allg)} model--benchmark--cut-off gaps are positive" if neg == 1 else
       f"{len(allg) - neg} of the {len(allg)} model--benchmark--cut-off gaps are positive")
mac = {"cutLo": f"{min(allg):.1f}".replace("-", "$-$"), "cutHi": f"{max(allg):.1f}".replace("-", "$-$"), "cutNeg": str(neg), "cutAll": str(len(allg)), "cutPosPhrase": phr}
open(out_path.replace(".tex", "_numbers.tex"), "w", encoding="utf-8").write("\n".join(BS + "newcommand{" + BS + k + "}{" + v + "}" for k, v in mac.items()) + "\n")
print("parsed:", [{ds: sorted(a.get(ds, {})) for ds in DS} for a in A]); print(mac)
