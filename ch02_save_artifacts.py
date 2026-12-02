# Saves the two files tests/test_ethics.py reads (run after the Chapter 5 model exists)
from common import df, X, X_te, model
out = df.loc[X_te.index, ["gender", "race_ethnicity_proxy", "location"]].copy()
out["y_true"] = df.loc[X_te.index, "repaid"].values
out["y_pred"] = model.predict(X_te)
out.to_parquet("artifacts/eval_predictions.parquet")
open("artifacts/feature_list.txt", "w").write("\n".join(X.columns))
print("saved artifacts")
