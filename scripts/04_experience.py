"""Step 4: does past experience affect cooperation?"""

from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

DATA = Path(__file__).resolve().parents[1] / "data" / "dal_bo_2010a_data.dta"
df = pd.read_stata(DATA)

# One row per subject and match, in the order they were played
first = df[df["round"] == 1].sort_values(["id", "match"])

# Did the previous partner cooperate in round 1?
first["partner_prev"] = first.groupby("id")["ocoop"].shift(1)

# The first match has no previous partner, so drop it
later = first[first["match"] > 1]


def fit(formula):
    """OLS with standard errors clustered by session."""
    return smf.ols(formula, data=later).fit(
        cov_type="cluster", cov_kwds={"groups": later["date"]}, use_t=True
    )


# Model A: only the previous partner; Model B: also the rules of the game
model_a = fit("coop ~ partner_prev")
model_b = fit("coop ~ partner_prev + C(r) * C(delta)")

for name, m in [("A", model_a), ("B", model_b)]:
    coef = m.params["partner_prev"] * 100
    se = m.bse["partner_prev"] * 100
    print(f"Model {name}: coef = {coef:.1f}, se = {se:.1f}, n = {int(m.nobs)}")


# Model C: a dummy for every session (this absorbs the rules too)
model_c = fit("coop ~ partner_prev + C(date)")
coef = model_c.params["partner_prev"] * 100
se = model_c.bse["partner_prev"] * 100
p = model_c.pvalues["partner_prev"]
print(f"Model C: coef = {coef:.1f}, se = {se:.1f}, p = {p:.4f}")

# Model D: also let every session have its own time trend
model_d = fit("coop ~ partner_prev + C(date) * match")
coef = model_d.params["partner_prev"] * 100
se = model_d.bse["partner_prev"] * 100
p = model_d.pvalues["partner_prev"]
print(f"Model D: coef = {coef:.1f}, se = {se:.1f}, p = {p:.4f}")