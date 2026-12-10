"""Figure 1 of the paper (teaser): (a) the two training protocols on a calendar timeline; (b) the gap S-G on the same
post-T interactions per benchmark, next to the AUC margin between the two best sequence models under the standard split.

usage: python -I gen_fig1.py <gt_an3 q70 text> <out.pdf>
Writes <out>.pdf and <out>_numbers.tex (macro marginBeat: benchmarks where every sequence model's gap exceeds the
AUC margin between the two best sequence models under S).
"""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

an3, out = sys.argv[1], sys.argv[2]
DS = ["assist2017", "nips_task34", "assist2009", "ednet", "algebra2005"]
DSN = {"assist2017": "ASSISTments 2017", "nips_task34": "NeurIPS 3-4", "assist2009": "ASSISTments 2009", "ednet": "EdNet", "algebra2005": "Algebra 2005"}
SEQ = ["akt", "simplekt", "sparsekt", "qdkt"]
an, cur, mod = {}, None, None
for line in open(an3, encoding="utf-8"):
    m = re.match(r"=== (\S+) \(q=(\d+)%", line)
    if m: cur = m.group(1); an[cur] = {}; continue
    m = re.match(r"  (\w+)\s+std ([\d.]+)\((\d+)\)", line)
    if m and cur: mod = m.group(1); an[cur][mod] = {"S": float(m.group(2))}; continue
    m = re.match(r"\s+(\w+)-(\w+)\s+([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", line)
    if m and cur and mod: an[cur][mod][f"{m.group(1)}-{m.group(2)}"] = (float(m.group(3)), float(m.group(4)), float(m.group(5)))

BLUE, ORANGE, GREY, INK = "#0072B2", "#E69F00", "#9A9A9A", "#222222"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.42})

# (a) schematic -----------------------------------------------------------------------------------------------------
T = 6.0
rows = [("training learner", 0.5, 9.5), ("training learner", 2.0, 8.5), ("training learner", 4.5, 9.8), ("test learner", 1.0, 9.0)]
for i, (lab, a, b) in enumerate(rows):
    y = 3 - i
    if lab == "test learner":
        axa.add_patch(Rectangle((a, y - 0.18), T - a, 0.36, color=GREY, lw=0))
        axa.add_patch(Rectangle((T, y - 0.18), b - T, 0.36, facecolor="white", edgecolor=INK, hatch="////", lw=0.6))
    else:
        axa.add_patch(Rectangle((a, y - 0.18), max(0, min(b, T) - a), 0.36, color=BLUE, lw=0))
        if b > T: axa.add_patch(Rectangle((T, y - 0.18), b - T, 0.36, color=ORANGE, lw=0))
    axa.text(-0.2, y, lab, ha="right", va="center", fontsize=7, color=INK)
axa.axvline(T, color=INK, lw=0.8, ls="--")
axa.text(T, 3.75, "cut-off T", ha="center", va="bottom", fontsize=7, color=INK)
axa.set_xlim(-4.2, 10.2); axa.set_ylim(-1.0, 4.3); axa.axis("off")
axa.legend(handles=[Rectangle((0, 0), 1, 1, color=BLUE, label="trained on by S and G"),
                    Rectangle((0, 0), 1, 1, color=ORANGE, label="trained on by S only"),
                    Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK, hatch="////", lw=0.6, label="scored (same for S and G)")],
           fontsize=6.3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, handlelength=1.2, columnspacing=0.8)
axa.set_title("(a) Two protocols, one scored set", fontsize=8, loc="left", color=INK)

# (b) gap vs spread between models ------------------------------------------------------------------------------------
beat = 0
for i, ds in enumerate(DS):
    y = len(DS) - 1 - i
    d = an.get(ds, {})
    seq = [m for m in SEQ if "std-gt" in d.get(m, {})]
    sS = [d[m]["S"] for m in seq]
    top = sorted(sS, reverse=True)
    spread = top[0] - top[1] if len(top) > 1 else 0.0   # margin between the two best sequence models under S
    gaps = [d[m]["std-gt"][0] for m in seq]
    if gaps and min(gaps) > spread: beat += 1
    axb.add_patch(Rectangle((0, y - 0.32), spread, 0.18, color=GREY, lw=0))
    for g in gaps: axb.plot([g], [y + 0.08], marker="o", ms=4, mfc=ORANGE, mec="white", mew=0.6, ls="none")
    if "std-gt" in d.get("ours", {}):
        g, lo, hi = d["ours"]["std-gt"]
        axb.plot([lo, hi], [y + 0.08, y + 0.08], color=BLUE, lw=1.0)
        axb.plot([g], [y + 0.08], marker="D", ms=4, mfc=BLUE, mec="white", mew=0.6, ls="none")
axb.set_yticks(range(len(DS))); axb.set_yticklabels([DSN[d] for d in DS][::-1], fontsize=7)
axb.axvline(0, color="#BBBBBB", lw=0.6)
axb.set_xlabel("AUC points", fontsize=7)
axb.grid(axis="x", color="#E5E5E5", lw=0.5); axb.set_axisbelow(True)
for s in ("top", "right"): axb.spines[s].set_visible(False)
axb.plot([], [], marker="D", ms=4, mfc=BLUE, mec="white", ls="none", label="probe: gap S$-$G (95% CI)")
axb.plot([], [], marker="o", ms=4, mfc=ORANGE, mec="white", ls="none", label="sequence models: gap S$-$G")
axb.add_patch(Rectangle((0, 0), 0, 0, color=GREY, label="AUC margin between the two best sequence models under S"))
axb.legend(fontsize=6.3, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, handletextpad=0.4, columnspacing=0.8)
axb.set_title("(b) Gap on future interactions vs. model differences", fontsize=8, loc="left", color=INK)
fig.savefig(out, bbox_inches="tight")
BS = chr(92)
phrase = "on every benchmark" if beat == len(DS) else f"on {beat} of the {len(DS)} benchmarks"
open(out.replace(".pdf", "_numbers.tex"), "w", encoding="utf-8").write(BS + "newcommand{" + BS + "marginBeat}{" + str(beat) + "}\n"
                                                                      + BS + "newcommand{" + BS + "marginPhrase}{" + phrase + "}\n")
print("marginBeat", beat)
