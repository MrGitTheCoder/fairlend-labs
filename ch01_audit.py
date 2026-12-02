# Chapter 1 lab (as printed in the book)
import pandas as pd
from sklearn.datasets import fetch_openml

adult = fetch_openml("adult", version=2, as_frame=True)
df = adult.frame
df["high_income"] = (df["class"] == ">50K").astype(int)
print(df.shape)

for col in ["sex", "race", "native-country"]:
    print(df[col].value_counts(normalize=True).round(3).head(10), "\n")

for col in ["sex", "race"]:
    print(df.groupby(col)["high_income"].mean().round(3), "\n")

print(pd.crosstab(df["relationship"], df["sex"], normalize="index").round(2))
print(pd.crosstab(df["occupation"], df["sex"], normalize="index").round(2))

missing = df.isna().groupby(df["race"]).mean().round(3)
print(missing[["workclass", "occupation", "native-country"]])
