"""Results figures for the paper, drawn ONLY from the committed metrics receipts
(work/outputs/validation_metrics.json), so every bar traces back to an executed notebook.

Run from the repo root:  python work/scripts/make_paper_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
M = json.load(open(ROOT / "work" / "outputs" / "validation_metrics.json"))
OUT = ROOT / "work" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {"rule": "#9aa0a6", "logreg": "#4C72B0", "gbt": "#55A868"}
NAMES = {"rule": "Rule baseline", "logreg": "Logistic regression", "gbt": "Gradient-boosted trees"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# Figure: average precision of the trees under three validation designs
fig, ax = plt.subplots(figsize=(6.4, 3.0))
designs = ["Random 80/20 split\n(naive)", "Rolling time split\n(honest)", "Time + unseen clients\n(honest)"]
vals = [M["naive_random_split"]["gbt"]["ap"], M["dev_time_split_mean"]["gbt"]["ap"], M["dev_time_client_mean"]["gbt"]["ap"]]
bars = ax.bar(designs, vals, color=["#C44E52", "#55A868", "#8172B3"], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center")
ax.set_ylabel("Average precision")
ax.set_title("Same model, three validation designs (gradient-boosted trees)")
ax.set_ylim(0, max(vals) * 1.2)
plt.tight_layout(); fig.savefig(OUT / "split_inflation.png", dpi=160)

# Figure: sealed month, precision@50 and average precision per method
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
methods = ["rule", "logreg", "gbt"]
s = M["sealed_2026_05"]
for ax, metric, label in [(axes[0], "p@50", "Precision@50"), (axes[1], "ap", "Average precision")]:
    vals = [s[m][metric] for m in methods]
    bars = ax.bar([NAMES[m].replace(" ", "\n", 1) for m in methods], vals, color=[COLORS[m] for m in methods], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:.2f}" if metric == "p@50" else f"{v:.3f}", ha="center")
    ax.axhline(s["rule"]["base_rate"], ls="--", color="grey", lw=1)
    ax.set_title(label); ax.set_ylim(0, max(vals) * 1.25)
axes[0].text(-0.45, s["rule"]["base_rate"] + 0.012, "base rate 1.6%", color="grey", ha="left", fontsize=8)
fig.suptitle("Sealed month (May 2026 features, June 2026 outcomes)", y=1.0)
plt.tight_layout(); fig.savefig(OUT / "sealed_month.png", dpi=160, bbox_inches="tight")
print("wrote split_inflation.png, sealed_month.png")
