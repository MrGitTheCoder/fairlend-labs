# tests/test_ethics.py  (Chapter 2, as printed)
import yaml
import pandas as pd

REQS = yaml.safe_load(open("ethics/requirements.yaml"))["requirements"]

def tpr(y_true, y_pred):
    pos = y_true == 1
    return (y_pred[pos] == 1).mean() if pos.any() else float("nan")

def tpr_difference(df, group_col):
    rates = df.groupby(group_col).apply(lambda g: tpr(g["y_true"], g["y_pred"]))
    return rates.max() - rates.min(), rates

def test_fairness_requirements():
    df = pd.read_parquet("artifacts/eval_predictions.parquet")
    for r in REQS:
        if r.get("metric") == "true_positive_rate_difference":
            gap, rates = tpr_difference(df, r["sensitive_feature"])
            assert gap <= r["threshold"], (
                f"{r['id']} failed: gap {gap:.3f} > {r['threshold']}\n{rates}"
            )

def test_privacy_requirements():
    features = open("artifacts/feature_list.txt").read().split()
    for r in REQS:
        for f in r.get("forbidden_features", []):
            assert f not in features, f"{r['id']} failed: forbidden feature {f}"
