# compliance/check_docs.py  (Chapter 13, as printed)
import sys, pathlib

REQUIRED = {
    "MODEL_CARD.md": ["Intended use", "Out-of-scope uses", "Metrics",
                      "Fairness evaluation", "Limitations"],
    "data/DATASHEET.md": ["Motivation", "Composition", "Collection",
                          "Uses", "Maintenance"],
}

missing = []
for path, sections in REQUIRED.items():
    p = pathlib.Path(path)
    text = p.read_text() if p.exists() else ""
    missing += [f"{path}: {s}" for s in sections if s not in text]

if missing:
    print("Missing documentation:\n" + "\n".join(missing))
    sys.exit(1)
print("Documentation complete.")
