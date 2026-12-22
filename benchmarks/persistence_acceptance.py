"""Record the roadmap 1.5 acceptance: the save and load round trip over the registry.

Usage: python benchmarks/persistence_acceptance.py

Each estimator of ``all_estimators()`` that is not in
``tests/conformance_xfail.json`` is fitted, saved, loaded, and its methods are
compared. The run is checked against ``tests/persistence_xfail.json``: every
failure must be listed there with the same step and error and an issue, and
every listed class must fail in the run. The record goes to
``benchmarks/results/persistence_roundtrip.json``.
"""
import json
import platform
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import numpy  # noqa: E402
import scipy  # noqa: E402

from persistence_cases import round_trip  # noqa: E402
from nupyml.registry import all_estimators  # noqa: E402

CONFORMANCE = ROOT / "tests" / "conformance_xfail.json"
XFAIL = ROOT / "tests" / "persistence_xfail.json"
RESULTS = ROOT / "benchmarks" / "results" / "persistence_roundtrip.json"
TIME_LIMIT = 60


class Timeout(BaseException):
    pass


def _alarm(signum, frame):
    raise Timeout


def run(name, cls):
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(TIME_LIMIT)
    try:
        return round_trip(name, cls)
    except Timeout:
        return {"step": "timeout", "error": f"over {TIME_LIMIT} seconds"}
    finally:
        signal.alarm(0)


def main():
    conformance = json.loads(CONFORMANCE.read_text())
    xfail = json.loads(XFAIL.read_text())
    estimators = [(n, c) for n, c in all_estimators() if n not in conformance]
    failures = {}
    passed = 0
    start = time.time()
    for name, cls in estimators:
        failure = run(name, cls)
        if failure is None:
            passed += 1
        else:
            failures[name] = failure
        print(f"{name:55s} {'pass' if failure is None else failure['step']}", flush=True)

    known = {n for n, _ in estimators}
    mismatches = []
    for name, failure in failures.items():
        entry = xfail.get(name)
        if entry is None:
            mismatches.append(f"{name}: fails but is not listed in {XFAIL.name}")
        elif entry.get("step") != failure["step"] or entry.get("error") != failure["error"]:
            mismatches.append(f"{name}: the listed step or error differs from the run")
        elif "issue" not in entry:
            mismatches.append(f"{name}: listed without an issue")
    for name in xfail:
        if name in known and name not in failures:
            mismatches.append(f"{name}: listed in {XFAIL.name} but round-trips")

    record = {
        "acceptance": "roadmap 1.5: the round-trip test over the registry passes or "
                      "lists each failing class as xfail with an issue",
        "acceptance_passed": not mismatches,
        "versions": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
        },
        "registry_estimators_fitted": len(estimators),
        "round_trip_passed": passed,
        "xfail": len(failures),
        "xfail_all_have_issue": all("issue" in xfail[n] for n in failures),
        "mismatches": mismatches,
        "xfail_entries": [
            {
                "class": n,
                "issue": xfail[n].get("issue"),
                "step": failures[n]["step"],
                "error": failures[n]["error"],
            }
            for n in sorted(failures)
        ],
        "seconds": round(time.time() - start, 1),
        "command": "python benchmarks/persistence_acceptance.py",
    }
    RESULTS.write_text(json.dumps(record, indent=1) + "\n")
    print("=== SUMMARY ===")
    print(json.dumps({k: v for k, v in record.items() if k != "xfail_entries"}, indent=1))
    print("wrote", RESULTS)


if __name__ == "__main__":
    main()
