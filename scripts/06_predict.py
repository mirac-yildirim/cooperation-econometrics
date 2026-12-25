"""Step 6: do the rules or past experience predict cooperation better?"""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

DATA = Path(__file__).resolve().parents[1] / "data" / "dal_bo_2010a_data.dta"
df = pd.read_stata(DATA)
first = df[df["round"] == 1].sort_values(["id", "match"])

# Experience: what the subject has seen in earlier matches only
by_subject = first.groupby("id")
first["partner_prev"] = by_subject["ocoop"].shift(1)
first["partner_avg"] = by_subject["ocoop"].transform(
    lambda s: s.shift(1).expanding().mean()
)
first["length_prev"] = by_subject["maxround"].shift(1)
later = first[first["match"] > 1]

# Two competing sets of predictors
rules = pd.get_dummies(later["treatment"], drop_first=True, dtype=float)
rules.columns = [f"treat_{int(c)}" for c in rules.columns]
experience = later[["partner_prev", "partner_avg", "length_prev"]]


def evaluate(name, X):
    """Predict each session with a model trained on the other 17."""
    pred = cross_val_predict(
        LinearRegression(), X, later["coop"],
        groups=later["date"], cv=LeaveOneGroupOut(),
    )
    mspe = ((later["coop"] - pred) ** 2).mean()
    correct = ((pred > 0.5) == (later["coop"] == 1)).mean() * 100
    print(f"{name:<12} MSPE = {mspe:.3f} | correct = {correct:.1f}%")


print(f"None         MSPE = {(later['coop'] ** 2).mean():.3f} | correct = {(later['coop'] == 0).mean() * 100:.1f}%")
evaluate("Rules", rules)
evaluate("Experience", experience)
evaluate("Both", pd.concat([rules, experience], axis=1))

# Habit: what the subject did in earlier matches
by_subject = first.groupby("id")
first["own_prev"] = by_subject["coop"].shift(1)
first["own_avg"] = by_subject["coop"].transform(
    lambda s: s.shift(1).expanding().mean()
)
later = first[first["match"] > 1]
habit = later[["own_prev", "own_avg"]]

evaluate("Habit", habit)
evaluate("All three", pd.concat([rules, experience, habit], axis=1))

# A long list of predictors: every variable, its square and all interactions
base = pd.concat([rules, experience, habit, later[["match"]]], axis=1).astype(float)
poly = PolynomialFeatures(degree=2, include_bias=False)
big = pd.DataFrame(
    poly.fit_transform(base), index=base.index, columns=poly.get_feature_names_out()
)
big = big.loc[:, big.std() > 0]       # drop columns that are always zero
big = big.T.drop_duplicates().T       # drop copies, such as a dummy and its square
print("Number of predictors:", big.shape[1])


def fit_model(name, X, y, sessions):
    """Standardize X, then fit; the penalty is chosen by CV over sessions."""
    folds = list(GroupKFold(n_splits=5).split(X, y, sessions))
    models = {
        "OLS": LinearRegression(),
        "Ridge": RidgeCV(alphas=[1, 10, 100, 1000, 10000], cv=folds),
        "Lasso": LassoCV(alphas=[0.0003, 0.001, 0.003, 0.01, 0.03], cv=folds),
    }
    return make_pipeline(StandardScaler(), models[name]).fit(X, y)


y, sessions = later["coop"], later["date"]
for name in ["OLS", "Ridge", "Lasso"]:
    pred = pd.Series(0.0, index=later.index)
    for s in sessions.unique():
        out = sessions == s
        model = fit_model(name, big[~out], y[~out], sessions[~out])
        pred[out] = model.predict(big[out])
    print(f"{name:<6} MSPE = {((y - pred) ** 2).mean():.4f}")

# Which predictors does Lasso keep when it sees all the data?
lasso = fit_model("Lasso", big, y, sessions)[-1]
weights = pd.Series(lasso.coef_, index=big.columns)
print("Lasso kept", (weights != 0).sum(), "of", len(weights))
print(weights.sort_values(key=abs, ascending=False).head(5).round(3))