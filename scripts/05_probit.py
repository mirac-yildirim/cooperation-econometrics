"""Step 5: robustness check, OLS versus probit."""

from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

DATA = Path(__file__).resolve().parents[1] / "data" / "dal_bo_2010a_data.dta"
df = pd.read_stata(DATA)

# Same sample as in step 4
first = df[df["round"] == 1].sort_values(["id", "match"])
first["partner_prev"] = first.groupby("id")["ocoop"].shift(1)
later = first[first["match"] > 1]

formula = "coop ~ partner_prev + C(date)"
cluster = {"cov_type": "cluster", "cov_kwds": {"groups": later["date"]}}

# The same model estimated in two ways
ols = smf.ols(formula, data=later).fit(**cluster)
probit = smf.probit(formula, data=later).fit(disp=False, **cluster)

# Turn the probit coefficients into effects on the probability
effects = probit.get_margeff(dummy=True).summary_frame()

print("OLS effect:        ", round(ols.params["partner_prev"] * 100, 1))
print("Probit coefficient:", round(probit.params["partner_prev"], 3))
print("Probit effect:     ", round(effects.loc["partner_prev", "dy/dx"] * 100, 1))

# Does OLS ever predict a probability outside 0-1?
pred = ols.fittedvalues
print("OLS predictions: min", round(pred.min(), 3), "| max", round(pred.max(), 3))
print("Outside 0-1:", int(((pred < 0) | (pred > 1)).sum()))