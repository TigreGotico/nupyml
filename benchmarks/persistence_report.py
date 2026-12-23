"""Save and load every registered estimator that the check data can fit.

Usage: python benchmarks/persistence_report.py [--only SUBPACKAGE]

Each estimator of ``all_estimators()`` that is not in
``tests/conformance_xfail.json`` is fitted, saved, loaded, and its methods are
compared to 1e-12 of the largest value. The result merges into ``tests/persistence_xfail.json``:
the classes that this run covers are replaced, the entries of the classes in
``tests/conformance_xfail.json`` go away, and the entries of other registered
classes stay.
"""
import argparse
import json
import signal
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from persistence_cases import round_trip  # noqa: E402
from nupyml.registry import all_estimators  # noqa: E402

CONFORMANCE = ROOT / "tests" / "conformance_xfail.json"
XFAIL = ROOT / "tests" / "persistence_xfail.json"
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run one subpackage, for example ensemble")
    args = parser.parse_args()

    estimators = all_estimators()
    unfittable = json.loads(CONFORMANCE.read_text())
    entries = [(n, c) for n, c in estimators
               if n not in unfittable and (args.only is None or n.split(".")[0] == args.only)]
    results = {}
    passed = 0
    for name, cls in entries:
        start = time.time()
        failure = run(name, cls)
        if failure is None:
            passed += 1
        else:
            results[name] = failure
        print(f"{name:55s} {'pass' if failure is None else failure['step'] + ': ' + failure['error'][:60]:70s}"
              f" {time.time() - start:6.1f}s", flush=True)

    kinds = Counter(f"{f['step']} {f['error'][:80]}" for f in results.values())
    print(f"in {len(entries)}  passed {passed}  listed {len(results)}")
    for kind, count in kinds.most_common():
        print(f"{count:4d}  {kind}")

    existing = json.loads(XFAIL.read_text()) if XFAIL.exists() else {}
    merged = dict(existing)
    covered = {n for n, _ in entries}
    known = {n for n, _ in estimators}
    merged = {n: v for n, v in merged.items()
              if n in known and n not in covered and n not in unfittable}
    for name, failure in results.items():
        previous = existing.get(name, {})
        if previous.get("step") == failure["step"] \
                and previous.get("error") == failure["error"] \
                and "issue" in previous:
            failure["issue"] = previous["issue"]
    merged.update(results)
    XFAIL.write_text(json.dumps(dict(sorted(merged.items())), indent=2) + "\n")


if __name__ == "__main__":
    main()
