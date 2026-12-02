# compliance/gate.py  (Chapter 13, as printed)
import hashlib, json, subprocess, sys, time, yaml, pathlib

controls = yaml.safe_load(open("compliance/controls.yaml"))["controls"]
results, failed = [], False
for c in controls:
    proc = subprocess.run(c["check"], shell=True, capture_output=True, text=True)
    ok = proc.returncode == 0
    failed |= not ok
    ev = c["evidence"] if isinstance(c["evidence"], list) else [c["evidence"]]
    hashes = {e: hashlib.sha256(pathlib.Path(e).read_bytes()).hexdigest()
              for e in ev if pathlib.Path(e).exists()}
    results.append({"id": c["id"], "source": c["source"], "passed": ok,
                    "evidence_sha256": hashes, "output": proc.stdout[-2000:]})

bundle = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "controls": results}
pathlib.Path("compliance/evidence").mkdir(parents=True, exist_ok=True)
json.dump(bundle, open("compliance/evidence/bundle.json", "w"), indent=2)
sys.exit(1 if failed else 0)
