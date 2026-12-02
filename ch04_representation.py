# Chapter 4 lab, steps 1-3 (as printed in the book)
import pandas as pd

df = pd.read_csv("data/fairlend_applications.csv")

# Reference shares: replace with figures from a census or financial inclusion survey
reference = {
    "gender":   {"male": 0.51, "female": 0.49},
    "location": {"urban": 0.80, "rural": 0.20},
}

def representation_report(df, reference, min_ratio=0.8):
    rows = []
    for col, ref in reference.items():
        observed = df[col].value_counts(normalize=True)
        for group, ref_share in ref.items():
            obs = observed.get(group, 0.0)
            ratio = obs / ref_share
            rows.append({"attribute": col, "group": group,
                         "dataset_share": round(obs, 3),
                         "reference_share": ref_share,
                         "ratio": round(ratio, 2),
                         "flag": "UNDER" if ratio < min_ratio else ""})
    return pd.DataFrame(rows)

report = representation_report(df, reference)
print(report)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
Path("reports").mkdir(exist_ok=True)

ax = report.set_index(["attribute", "group"])[["dataset_share", "reference_share"]].plot.barh()
ax.set_xlabel("Share of population")
ax.set_title("FairLend data vs reference population")
plt.tight_layout()
plt.savefig("reports/representation.png")

missing_income = df["monthly_income"].isna()
print(df.groupby("employment_type")["monthly_income"].apply(lambda s: s.isna().mean()).round(3))
