# ethics/risk_report.py  (Chapter 3, as printed)
import sys
import yaml

BLOCK, PLAN = 15, 8

def main(path="ethics/impact_assessment.yaml"):
    risks = yaml.safe_load(open(path))["risks"]
    blocking = []
    print(f"{'ID':<4} {'Score':>5}  {'Level':<8} {'Status':<12} Harm")
    for r in sorted(risks, key=lambda r: -r["likelihood"] * r["severity"]):
        score = r["likelihood"] * r["severity"]
        level = "BLOCK" if score >= BLOCK else "PLAN" if score >= PLAN else "MONITOR"
        print(f"{r['id']:<4} {score:>5}  {level:<8} {r['status']:<12} {r['harm']}")
        if level == "BLOCK" and r["status"] != "done":
            blocking.append(r["id"])
    if blocking:
        print(f"\nLaunch blocked by open high risks: {', '.join(blocking)}")
        sys.exit(1)
    print("\nNo open blocking risks.")

if __name__ == "__main__":
    main(*sys.argv[1:])
