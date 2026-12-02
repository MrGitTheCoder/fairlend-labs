# Chapter 5 lab (as printed in the book)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier

df = pd.read_csv("data/fairlend_applications.csv")

# Missing income (Chapter 4): keep a flag, fill with the median
df["income_missing"] = df["monthly_income"].isna().astype(int)
for col in ["monthly_income", "loan_to_income"]:
    df[col] = df[col].fillna(df[col].median())

PROTECTED = ["gender", "location", "race_ethnicity_proxy", "age", "age_band"]
sensitive = df[["gender", "location"]]
X = pd.get_dummies(df.drop(columns=["repaid"] + PROTECTED))
y = df["repaid"]

X_tr, X_te, y_tr, y_te, s_tr, s_te = train_test_split(
    X, y, sensitive, test_size=0.3, random_state=42, stratify=y)

model = GradientBoostingClassifier(random_state=42).fit(X_tr, y_tr)
y_pred = model.predict(X_te)

from fairlearn.metrics import (MetricFrame, selection_rate,
    true_positive_rate, false_positive_rate)
from sklearn.metrics import accuracy_score, precision_score

metrics = {
    "accuracy": accuracy_score,
    "selection_rate": selection_rate,
    "tpr": true_positive_rate,
    "fpr": false_positive_rate,
    "precision": precision_score,
}

mf = MetricFrame(metrics=metrics, y_true=y_te, y_pred=y_pred,
                 sensitive_features=s_te["location"])
print(mf.by_group.round(3))
print("Gaps (max - min):")
print(mf.difference().round(3))

mf_x = MetricFrame(metrics=metrics, y_true=y_te, y_pred=y_pred,
                   sensitive_features=s_te[["gender", "location"]])
print(mf_x.by_group.round(3))

import numpy as np

def bootstrap_gap(y_true, y_pred, groups, metric, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    gaps = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        mf = MetricFrame(metrics=metric, y_true=y_true[idx],
                         y_pred=y_pred[idx], sensitive_features=groups[idx])
        gaps.append(mf.difference())
    return np.percentile(gaps, [2.5, 97.5])

lo, hi = bootstrap_gap(y_te, y_pred, s_te["location"], true_positive_rate, n=200)
print(f"TPR gap 95% CI: {lo:.3f} to {hi:.3f}")
