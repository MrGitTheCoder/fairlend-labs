"""Chapter 5, Step 1 — the shared split and baseline model reused by later labs."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier

df = pd.read_csv("data/fairlend_applications.csv")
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
