# Chapter 14 metrics/alerts and Chapter 15 impact ratios, as printed
import pandas as pd

# ---- Chapter 14, Steps 1-2 and 4 ----
log = pd.read_parquet("data/decision_log.parquet")
log["date"] = pd.to_datetime(log["date"]).dt.date

def daily_by(group_col):
    g = log.groupby(["date", group_col])
    return g.agg(applications=("approved", "size"),
                 approval_rate=("approved", "mean"),
                 unsure_rate=("unsure", "mean"),
                 appeal_rate=("appealed", "mean"),
                 reversal_rate=("appeal_reversed", "mean")).reset_index()

by_age = daily_by("age_band")

def selection_ratio(df, group_col):
    wide = df.pivot(index="date", columns=group_col, values="approval_rate")
    return (wide.min(axis=1) / wide.max(axis=1)).rename("ratio")

# Weekly windows with a minimum group size: daily groups are too small and noisy
log["week"] = pd.to_datetime(log["date"]).dt.to_period("W").dt.start_time
weekly = log.groupby(["week", "age_band"]).agg(n=("approved", "size"),
                                              rate=("approved", "mean")).reset_index()
rates = weekly.pivot(index="week", columns="age_band", values="rate")
sizes = weekly.pivot(index="week", columns="age_band", values="n")
ratio = rates.min(axis=1) / rates.max(axis=1)

ALERTS = []
for week, r in ratio.items():
    if r < 0.8 and sizes.loc[week].min() >= 100:
        ALERTS.append({"date": week.date(), "type": "fairness",
                       "detail": f"weekly age selection ratio {r:.2f} < 0.80",
                       "owner": "ml-lead"})

appeals = log[log["appealed"] == 1]                 # reversal rate among appeals only
recent = appeals[appeals["date"] >= max(log["date"]) - pd.Timedelta(days=14)]
for band, r in recent.groupby("age_band")["appeal_reversed"].mean().items():
    if r > 0.20:
        ALERTS.append({"type": "appeals",
                       "detail": f"{band}: {r:.0%} of recent appeals reversed",
                       "owner": "operations"})

fair = [a for a in ALERTS if a["type"] == "fairness"]
print("fairness alerts:", len(fair), "first on", fair[0]["date"] if fair else None)
print("appeal alerts:", [a["detail"] for a in ALERTS if a["type"] == "appeals"])

# ---- Chapter 15, Step 1 ----
df = pd.read_csv("data/candidates.csv")

def impact_ratios(df, group_cols, selected="stage_screen"):
    rates = df.groupby(group_cols)[selected].agg(n="size", rate="mean")
    rates["impact_ratio"] = rates["rate"] / rates["rate"].max()
    rates["flag"] = rates["impact_ratio"] < 0.8
    return rates.round(3)

print(impact_ratios(df, ["sex"]))
print(impact_ratios(df, ["sex", "race_ethnicity"]).head())
print(impact_ratios(df, ["age_40_plus"]))
print(df[["grad_year", "age_40_plus"]].corr().round(2))
print(df.groupby("age_40_plus")["employment_gap_months"].describe().round(1))
