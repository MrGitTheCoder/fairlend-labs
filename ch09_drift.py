# Chapter 9 lab (as printed in the book) + section 9.3 conformal code
from common import X_tr, X_te, y_tr, y_te, s_te, model
from sklearn.model_selection import train_test_split
import numpy as np

# Section 9.3 needs a calibration set the model never trained on
_, X_cal, _, y_cal = train_test_split(X_tr, y_tr, test_size=0.2, random_state=0)

def disaster_shock(X, groups, region="rural", income_drop=0.4, missed_bills=2, seed=0):
    rng = np.random.default_rng(seed)
    Xs = X.copy()
    hit = (groups == region).values & (rng.random(len(X)) < 0.6)
    Xs.loc[hit, "monthly_income"] *= (1 - income_drop)
    Xs.loc[hit, "missed_utility_bills"] += missed_bills
    return Xs, hit

X_shock, hit = disaster_shock(X_te, s_te["location"])

def psi(expected, actual, bins=10):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))

for col in ["monthly_income", "missed_utility_bills"]:
    print(col, round(psi(X_tr[col], X_shock[col]), 3))

before = model.predict(X_te)
after = model.predict(X_shock)
for g in ["urban", "rural"]:
    m = (s_te["location"] == g).values
    print(g, "approval before:", before[m].mean().round(3),
          "after:", after[m].mean().round(3))

# --- Section 9.3 split conformal, as printed ---
p_cal = model.predict_proba(X_cal)
scores = 1 - p_cal[np.arange(len(y_cal)), y_cal.values]
alpha = 0.10
n = len(scores)
q = np.quantile(scores, np.ceil((n + 1) * (1 - alpha)) / n, method="higher")

for name, X_new in [("before", X_te), ("after", X_shock)]:
    p_new = model.predict_proba(X_new)
    sets = p_new >= 1 - q
    unsure = sets.sum(axis=1) == 2
    print(name, "unsure share:", round(unsure.mean(), 3))
