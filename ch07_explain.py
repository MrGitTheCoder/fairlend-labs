# Chapter 7 lab (as printed in the book)
from common import X_tr, X_te, y_tr, y_te, model
import matplotlib
matplotlib.use("Agg")

import shap

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_te)
shap.plots.beeswarm(shap_values, max_display=10, show=False)

rejected = X_te[model.predict(X_te) == 0]
i = rejected.index[0]
sv = explainer(X_te.loc[[i]])
shap.plots.waterfall(sv[0], max_display=8, show=False)

import dice_ml

train_df = X_tr.assign(repaid=y_tr.values)
# Every numeric column must be listed as continuous; DiCE treats the rest as categories
numeric = X_tr.select_dtypes("number").columns.tolist()
data = dice_ml.Data(dataframe=train_df,
                    continuous_features=numeric,
                    outcome_name="repaid")
m = dice_ml.Model(model=model, backend="sklearn")
exp = dice_ml.Dice(data, m, method="random")

cf = exp.generate_counterfactuals(
    X_te.loc[[i]], total_CFs=3, desired_class=1,
    features_to_vary=["loan_amount", "history_months"])
cfs = cf.cf_examples_list[0].final_cfs_df   # in Jupyter: cf.visualize_as_dataframe(show_only_changes=True)
print(cfs[["loan_amount", "history_months", "repaid"]])

REASON_CODES = {
    "loan_to_income": {"en": "The loan amount is high compared with your income.",
                        "es": "El monto del préstamo es alto en comparación con sus ingresos."},
    "history_months": {"en": "We have little payment history for you.",
                        "es": "Tenemos poco historial de pagos suyo."},
}
NEVER_SHOW = {"race", "sex", "age", "zip_code", "marital_status"}

def applicant_message(shap_row, feature_names, lang="en", k=2):
    contribs = sorted(zip(feature_names, shap_row.values), key=lambda t: t[1])
    reasons = [REASON_CODES[f][lang] for f, v in contribs
               if v < 0 and f in REASON_CODES and f not in NEVER_SHOW][:k]
    return reasons

print(applicant_message(sv[0], X_te.columns, "en"))
print(applicant_message(sv[0], X_te.columns, "es"))
