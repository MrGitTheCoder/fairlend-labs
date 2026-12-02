"""Generate the synthetic FairLend datasets used by the book's labs.

All data is synthetic. Biases are planted on purpose so the labs have
something to find: rural applicants have thinner credit files, gig workers
often leave income blank, and older applicants with pension income are rare.
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
OUT = Path("data")
OUT.mkdir(exist_ok=True)


def applications(n=20000):
    gender = rng.choice(["male", "female"], n, p=[0.52, 0.48])
    location = rng.choice(["urban", "rural"], n, p=[0.75, 0.25])
    age = rng.integers(21, 80, n)
    race = rng.choice(["white", "black", "hispanic", "asian", "other"], n,
                      p=[0.58, 0.14, 0.18, 0.06, 0.04])
    state = rng.choice(["IL", "TX", "CA", "NY", "MS", "CO"], n)
    employment = rng.choice(["salaried", "gig", "self_employed"], n, p=[0.7, 0.2, 0.1])
    income = rng.lognormal(8.3, 0.5, n) * np.where(location == "rural", 0.85, 1.0)
    history = rng.integers(0, 120, n) * np.where(location == "rural", 0.6, 1.0)
    loan = rng.uniform(2000, 50000, n).round(-2)
    missed = rng.poisson(np.where(location == "rural", 1.2, 0.7))

    # true repayment ability depends on legitimate factors only
    logit = (0.9 * np.log(income) - 0.00004 * loan + 0.015 * history
             - 0.35 * missed - 6.0)
    repaid = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame({
        "gender": gender, "location": location, "age": age,
        "age_band": pd.cut(age, [0, 39, 61, 120], labels=["under_40", "40_61", "62_plus"]).astype(str),
        "race_ethnicity_proxy": race, "state": state, "employment_type": employment,
        "monthly_income": income.round(0), "loan_amount": loan,
        "history_months": history.round(0), "missed_utility_bills": missed,
        "repaid": repaid,
    })
    df["loan_to_income"] = (df["loan_amount"] / df["monthly_income"]).round(2)
    # gig workers often leave income blank (Chapter 4 lab)
    blank = (df["employment_type"] == "gig") & (rng.random(n) < 0.35)
    df.loc[blank, "monthly_income"] = np.nan
    df.loc[blank, "loan_to_income"] = np.nan
    return df


def decision_log(days=60, per_day=300):
    rows = []
    for d in range(days):
        date = pd.Timestamp("2026-06-01") + pd.Timedelta(days=d)
        shift = d >= 40  # new channel brings older pension-income applicants
        for _ in range(per_day):
            age_band = rng.choice(["under_40", "40_61", "62_plus"],
                                  p=[0.35, 0.35, 0.30] if shift else [0.45, 0.45, 0.10])
            p = 0.55 if not (shift and age_band == "62_plus") else 0.30
            approved = int(rng.random() < p)
            appealed = int(not approved and rng.random() < 0.15)
            rows.append({
                "date": date, "age_band": age_band,
                "sex": rng.choice(["male", "female"]),
                "state": rng.choice(["IL", "TX", "CA"]),
                "channel": "newsletter" if shift and age_band == "62_plus" else "web",
                "approved": approved, "unsure": int(rng.random() < 0.1),
                "appealed": appealed,
                "appeal_reversed": int(appealed and rng.random() < (0.4 if age_band == "62_plus" and shift else 0.1)),
            })
    return pd.DataFrame(rows)


def candidates(n=5000):
    sex = rng.choice(["male", "female"], n)
    race = rng.choice(["white", "black", "hispanic", "asian"], n, p=[0.6, 0.13, 0.19, 0.08])
    age40 = rng.random(n) < 0.35
    grad_year = np.where(age40, rng.integers(1975, 2005, n), rng.integers(2005, 2025, n))
    gap = rng.exponential(np.where(age40, 8, 4))
    score = 0.6 - 0.01 * gap - 0.004 * (2025 - grad_year) + rng.normal(0, 0.15, n)
    screen = (score > 0.45).astype(int)
    interview = screen * (rng.random(n) < 0.5)
    offer = interview * (rng.random(n) < 0.3)
    return pd.DataFrame({"sex": sex, "race_ethnicity": race, "age_40_plus": age40.astype(int),
                         "grad_year": grad_year, "employment_gap_months": gap.round(1),
                         "score": score.round(3), "stage_screen": screen,
                         "stage_interview": interview, "stage_offer": offer})


if __name__ == "__main__":
    applications().to_csv(OUT / "fairlend_applications.csv", index=False)
    decision_log().to_parquet(OUT / "decision_log.parquet", index=False)
    candidates().to_csv(OUT / "candidates.csv", index=False)
    print("Wrote data/fairlend_applications.csv, data/decision_log.parquet, data/candidates.csv")
