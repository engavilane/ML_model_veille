"""Figures for the case study. Run after case_study.py."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/claude/cas"
SCHEMES = [("random",   "Random",                            "#257de0"),
           ("scaffold", "By scaffold",                       "#f47230"),
           ("repaired", "By scaffold, acyclic kept separate","#00b894")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "xtick.bottom": False, "ytick.left": False})

def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)

# --- Figure 1: metrics by splitting scheme -----------------------------
METRICS = [("accuracy", "Accuracy"), ("roc_auc", "ROC-AUC"),
           ("f1", "F1"), ("mcc", "MCC")]
folds = {k: pd.read_csv(f"{OUT}/folds_{k}.csv") for k, _, _ in SCHEMES}

fig, ax = plt.subplots(figsize=(7.2, 3.4))
x = np.arange(len(METRICS)); w = 0.26
for i, (key, label, colour) in enumerate(SCHEMES):
    m = [folds[key][c].mean() for c, _ in METRICS]
    s = [folds[key][c].std()  for c, _ in METRICS]
    pos = x + (i - 1) * (w + 0.015)          # ~2px gap between adjacent bars
    ax.bar(pos, m, w, yerr=s, capsize=2.5, label=label, color=colour,
           edgecolor="white", linewidth=0.8,
           error_kw=dict(ecolor=MUTED, lw=1))
    for p, v, sd_ in zip(pos, m, s):                  # direct labels (relief rule)
        ax.text(p, v + sd_ + 0.025, f"{v:.2f}", ha="center", va="bottom",
                fontsize=7.5, color=TEXT)

ax.set_xticks(x); ax.set_xticklabels([n for _, n in METRICS])
ax.set_ylim(0, 1.0); ax.set_ylabel("Score (mean ± SD over 25 folds)")
ax.yaxis.grid(True, color=GRID, lw=0.8); style(ax)
ax.legend(frameon=False, loc="upper right", fontsize=8, labelcolor=TEXT)
ax.set_title("Measured performance depends on how the data are split",
             fontsize=10, loc="left", pad=10)
fig.tight_layout(); fig.savefig(f"{OUT}/figure_metrics.png", dpi=300)

# --- Figure 2: similarity to the nearest training compound -------------
fig, ax = plt.subplots(figsize=(7.2, 3.0))
bins = np.linspace(0, 1, 41)
for key, label, colour in SCHEMES:
    sim = np.load(f"{OUT}/sim_{key}.npy")
    ax.hist(sim, bins=bins, histtype="step", lw=2, color=colour,
            density=True, label=f"{label} (mean {sim.mean():.2f})")
ax.set_xlabel("Tanimoto similarity to the nearest training compound")
ax.set_ylabel("Density"); ax.set_xlim(0, 1)
ax.yaxis.grid(True, color=GRID, lw=0.8); style(ax)
ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
ax.set_title("Why the schemes disagree: how close test compounds sit to the training set",
             fontsize=10, loc="left", pad=10)
fig.tight_layout(); fig.savefig(f"{OUT}/figure_similarity.png", dpi=300)
print("figures written")
