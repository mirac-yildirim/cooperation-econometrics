"""Step 1: reproduce part of Table 3 in Dal Bó and Fréchette (2011).

Cooperation rate in round 1 of all matches, by delta and R.
"""

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "dal_bo_2010a_data.dta"

df = pd.read_stata(DATA)
print(df[["id", "date", "match", "round", "delta", "r", "coop"]].head())
print("Rows:", len(df), "| Subjects:", df["id"].nunique())

# Keep only the first round of each match
first = df[df["round"] == 1]
print("Round 1 rows:", len(first))

# Average cooperation for each combination of delta and R
table = first.pivot_table(values="coop", index="delta", columns="r", aggfunc="mean")

# Show the averages as percentages
print((table * 100).round(1)) 