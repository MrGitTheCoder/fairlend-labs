# FairLend labs — companion code for *Responsible AI in Practice*

All data is synthetic, with biases planted on purpose so the labs have something to find.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install pandas numpy scikit-learn fairlearn shap dice-ml pyarrow matplotlib pyyaml pytest
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install opacus   # Chapter 8 only
python make_data.py
```

## Run order

| Chapter | Command | Expected result |
| --- | --- | --- |
| 1 | `python ch01_audit.py` | Needs internet (downloads UCI Adult) |
| 4 | `python ch04_representation.py` | ~36% of gig workers have blank income |
| 5 | `python ch05_fairness.py` | Rural TPR gap ~0.12 |
| 2 | `python ch02_save_artifacts.py && pytest -q tests/test_ethics.py` | 2 passed |
| 3 | `python ethics/risk_report.py` | Exits 1: launch blocked by R1 (by design) |
| 6 | `python ch06_mitigation.py` | Threshold optimizer cuts the gap to ~0.015 |
| 7 | `python ch07_explain.py` | 3 counterfactuals + EN/ES reasons |
| 8 | `python ch08_privacy.py` | DP models degenerate at these settings (see book note) |
| 9 | `python ch09_drift.py` | Rural approval 70% -> 46%; overall PSI stays low |
| 11-12 | `python ch11_12_guardrails_agents.py` | All checks pass; agent halts at 10 closures |
| 13 | `python compliance/gate.py` | Exits 1: open risk R1 + missing datasheet section (by design) |
| 14-15 | `python ch14_15_monitor_hiring.py` | Weekly fairness alert from 2026-07-06; 62+ appeal alert; age impact ratio ~0.48 |

## Not covered by these scripts

- LLM calls in Chapters 10-11 (`ask()`, the eval suite, red-team runs) — need a model provider.
- The Streamlit dashboard (Ch. 14), CI workflow (Ch. 13) and approval screen (Ch. 12) — run them in your own environment.
