"""Run ``check_estimator`` over every registered estimator and record the failures.

Usage: python benchmarks/conformance_report.py [--only SUBPACKAGE]

The result merges into ``tests/conformance_xfail.json``: the classes that this
run covers are replaced, the entries of other registered classes stay, and the
entries of a class that is not in the registry go away.
"""
import argparse
import json
import signal
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from registry_cases import ARGUMENTS  # noqa: E402
from nupyml.registry import all_estimators  # noqa: E402
from nupyml.utils.estimator_checks import check_estimator  # noqa: E402

XFAIL = ROOT / "tests" / "conformance_xfail.json"
TIME_LIMIT = 60


class Timeout(BaseException):
    pass


def _alarm(signum, frame):
    raise Timeout


def run_checks(name, cls):
    """Return None when all checks pass, else ``{"check": ..., "error": ...}``."""
    estimator = cls(**ARGUMENTS.get(name, {}))
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(TIME_LIMIT)
    try:
        for _, check in check_estimator(estimator, generate_only=True):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    check(cls.__name__, estimator)
                except Timeout:
                    return {"check": "timeout",
                            "error": f"over {TIME_LIMIT} seconds"}
                except Exception as exc:
                    text = str(exc).strip() or type(exc).__name__
                    line = f"{type(exc).__name__}: {text.splitlines()[0]}"
                    return {"check": check.__name__, "error": line[:160]}
    finally:
        signal.alarm(0)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run one subpackage, for example ensemble")
    args = parser.parse_args()

    estimators = all_estimators()
    entries = [(n, c) for n, c in estimators
               if args.only is None or n.split(".")[0] == args.only]
    results = {}
    passed = 0
    for name, cls in entries:
        start = time.time()
        failure = run_checks(name, cls)
        seconds = time.time() - start
        if failure is None:
            passed += 1
        else:
            results[name] = failure
        print(f"{name:55s} {'pass' if failure is None else failure['check']:35s} {seconds:6.1f}s",
              flush=True)

    timed_out = sum(f["check"] == "timeout" for f in results.values())
    failed = len(results) - timed_out
    print(f"in {len(entries)}  passed {passed}  failed {failed}  timed out {timed_out}")

    merged = json.loads(XFAIL.read_text()) if XFAIL.exists() else {}
    covered = {n for n, _ in entries}
    known = {n for n, _ in estimators}
    merged = {n: v for n, v in merged.items() if n in known and n not in covered}
    merged.update(results)
    XFAIL.write_text(json.dumps(dict(sorted(merged.items())), indent=2) + "\n")


if __name__ == "__main__":
    main()
