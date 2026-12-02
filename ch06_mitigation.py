# Chapter 6 lab (as printed in the book)
from common import X_tr, X_te, y_tr, y_te, s_tr, s_te, model

from fairlearn.metrics import MetricFrame, true_positive_rate, selection_rate
from sklearn.metrics import accuracy_score

def evaluate(name, y_pred, groups):
    mf = MetricFrame(metrics={"tpr": true_positive_rate, "sel": selection_rate},
                     y_true=y_te, y_pred=y_pred, sensitive_features=groups)
    return {"method": name,
            "accuracy": round(accuracy_score(y_te, y_pred), 3),
            "tpr_gap": round(mf.difference()["tpr"], 3),
            "tpr_by_group": mf.by_group["tpr"].round(3).to_dict()}

g_tr, g_te = s_tr["location"], s_te["location"]
results = [evaluate("baseline", model.predict(X_te), g_te)]

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

def reweigh(groups, y):
    df = pd.DataFrame({"a": groups.values, "y": y.values})
    p_a = df["a"].value_counts(normalize=True)
    p_y = df["y"].value_counts(normalize=True)
    p_ay = df.groupby(["a", "y"]).size() / len(df)
    return df.apply(lambda r: p_a[r.a] * p_y[r.y] / p_ay[(r.a, r.y)], axis=1).values

rw = GradientBoostingClassifier(random_state=42)
rw.fit(X_tr, y_tr, sample_weight=reweigh(g_tr, y_tr))
results.append(evaluate("reweighing", rw.predict(X_te), g_te))

from fairlearn.reductions import ExponentiatedGradient, TruePositiveRateParity

eg = ExponentiatedGradient(GradientBoostingClassifier(random_state=42),
                           constraints=TruePositiveRateParity(difference_bound=0.05))
eg.fit(X_tr, y_tr, sensitive_features=g_tr)
results.append(evaluate("exp. gradient", eg.predict(X_te), g_te))

from fairlearn.postprocessing import ThresholdOptimizer

to = ThresholdOptimizer(estimator=model, constraints="true_positive_rate_parity",
                        predict_method="predict_proba", prefit=True)
to.fit(X_tr, y_tr, sensitive_features=g_tr)
results.append(evaluate("threshold opt.", to.predict(X_te, sensitive_features=g_te, random_state=42), g_te))

print(pd.DataFrame(results))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
Path("reports").mkdir(exist_ok=True)

bounds = [0.20, 0.10, 0.02]   # book uses five bounds; three here to keep the run short
points = []
for b in bounds:
    m = ExponentiatedGradient(GradientBoostingClassifier(random_state=42),
                              constraints=TruePositiveRateParity(difference_bound=b))
    m.fit(X_tr, y_tr, sensitive_features=g_tr)
    r = evaluate(f"bound {b}", m.predict(X_te), g_te)
    points.append((r["tpr_gap"], r["accuracy"]))

gaps, accs = zip(*points)
plt.plot(gaps, accs, marker="o")
plt.xlabel("TPR gap (lower is fairer)")
plt.ylabel("Accuracy")
plt.title("FairLend fairness-accuracy trade-off")
plt.gca().invert_xaxis()
plt.savefig("reports/tradeoff.png")
print(points)
