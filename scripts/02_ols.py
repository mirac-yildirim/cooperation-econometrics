"""Step 2: OLS with dummy variables."""

from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

DATA = Path(__file__).resolve().parents[1] / "data" / "dal_bo_2010a_data.dta"
df = pd.read_stata(DATA)

# Round 1 decisions in the short game (delta = 0.50)
short = df[(df["round"] == 1) & (df["delta"] == 0.5)]

# OLS with dummies for R; R = 32 is the reference group
model = smf.ols("coop ~ C(r)", data=short).fit()

# Show the coefficients as percentage points
print((model.params * 100).round(1))

# All round 1 decisions, both short and long games
first = df[df["round"] == 1]

# Main model: dummies for R and delta, plus their interaction
full = smf.ols("coop ~ C(r) * C(delta)", data=first).fit()
print((full.params * 100).round(1))


# Same model, but standard errors clustered by session
clustered = smf.ols("coop ~ C(r) * C(delta)", data=first).fit(
    cov_type="cluster", cov_kwds={"groups": first["date"]}, use_t=True
)

# Compare the two sets of standard errors
compare = pd.DataFrame({
    "coef": full.params * 100,
    "se_naive": full.bse * 100,
    "se_cluster": clustered.bse * 100,
    "p_cluster": clustered.pvalues,
})
print(compare.round(3))
# 95% confidence intervals, in percentage points
print((clustered.conf_int() * 100).round(1))
# Joint F test: are both interaction terms zero?
test = clustered.f_test(
    "C(r)[T.40.0]:C(delta)[T.0.75] = 0, C(r)[T.48.0]:C(delta)[T.0.75] = 0"
)
print("F =", round(float(test.fvalue), 2), "| p =", round(float(test.pvalue), 4))

