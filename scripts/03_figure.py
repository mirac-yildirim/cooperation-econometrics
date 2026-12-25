"""Step 3: how cooperation changes as subjects gain experience."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_stata(ROOT / "data" / "dal_bo_2010a_data.dta")

# Round 1 of the first 23 matches (every session played at least 23)
early = df[(df["round"] == 1) & (df["match"] <= 23)]

# Cooperation rate in each match, for each combination of delta and R
rates = early.groupby(["delta", "r", "match"])["coop"].mean() * 100

# One panel per delta, one line per R
colors = {32: "#257de0", 40: "#f47230", 48: "#00b894"}
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, delta in zip(axes, [0.5, 0.75]):
    for r, color in colors.items():
        line = rates.loc[(delta, r)]
        ax.plot(line.index, line.values, color=color, linewidth=2, label=f"R = {r}")
    ax.set_title(f"delta = {delta}")
    ax.set_xlabel("Match")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Round 1 cooperation (%)")
axes[0].legend(frameon=False, loc="upper right")

# Save the figure
(ROOT / "figures").mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "learning.png", dpi=200)
print("Saved figures/learning.png")

