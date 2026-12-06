"""Differential sweep: every nupyml class that has a same-named scikit-learn class.

Runs both with default parameters on small seeded numpy data and records an
independent metric, fit time and status per pair.

    python benchmarks/sklearn_differential.py [--only SUBPACKAGE] [--out FILE]
"""
import argparse
import importlib
import inspect
import json
import pkgutil
import signal
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn import base as skb
from sklearn.metrics import adjusted_rand_score
from sklearn.utils import all_estimators

import nupyml

SKIP = ("nupyml.nn", "nupyml.autograd", "nupyml.onnx")
LIMIT = 60
DEFAULT_OUT = Path(__file__).parent / "results" / "sklearn_differential.json"


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def make_data(task, variant):
    rng = np.random.RandomState(0)
    if task == "clusterer":
        centres = np.array([[0, 0, 0, 0], [10, 10, 0, 0], [0, 10, 10, 0]], float)
        y = np.repeat([0, 1, 2], 100)
        X = centres[y] + rng.randn(300, 4)
    elif task == "outlier":
        X = np.vstack([rng.randn(285, 4), rng.uniform(-8, 8, (15, 4))])
        y = np.r_[np.ones(285, int), -np.ones(15, int)]
    elif task == "regressor":
        X = rng.randn(300, 8)
        y = X @ rng.randn(8) + 0.5 * rng.randn(300)
    elif task == "classifier":
        y = rng.randint(0, 2 if variant == "binary" else 3, 300)
        X = rng.randn(300, 8) + 2.0 * np.eye(3, 8)[y]
    else:
        X = rng.randn(300, 8)
        y = X[:, 0] + 0.1 * rng.randn(300)
    if variant == "nonneg":
        X = np.abs(X)
    if task == "regressor" and variant == "nonneg":
        y = np.abs(y)
    return X, y


def variants(task):
    return ("gauss", "binary", "nonneg") if task == "classifier" else ("gauss", "nonneg")


def task_of(skcls):
    for name, mixin in (("classifier", skb.ClassifierMixin), ("regressor", skb.RegressorMixin),
                        ("clusterer", skb.ClusterMixin), ("outlier", skb.OutlierMixin),
                        ("transformer", skb.TransformerMixin)):
        if issubclass(skcls, mixin):
            return name
    return None


def instantiate(cls):
    if "random_state" in inspect.signature(cls.__init__).parameters:
        return cls(random_state=0)
    return cls()


def run(cls, task, X, y):
    """Fit one estimator; return (metric, fit_seconds, extra)."""
    split = 210
    Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]
    times, extra, metric = [], {}, None
    for _ in range(3):
        est = instantiate(cls)
        t0 = time.perf_counter()
        if task in ("classifier", "regressor"):
            est.fit(Xtr, ytr)
        elif task == "clusterer":
            labels = est.fit_predict(X) if hasattr(est, "fit_predict") else est.fit(X).labels_
        elif task == "outlier":
            labels = est.fit_predict(X) if hasattr(est, "fit_predict") else est.fit(X).predict(X)
        else:
            out = est.fit_transform(X, y)
        times.append(time.perf_counter() - t0)
    if task == "classifier":
        metric = float(np.mean(np.asarray(est.predict(Xte)) == yte))
    elif task == "regressor":
        pred = np.asarray(est.predict(Xte), float).reshape(-1)
        metric = float(1 - np.sum((yte - pred) ** 2) / np.sum((yte - yte.mean()) ** 2))
    elif task == "clusterer":
        metric = float(adjusted_rand_score(y, np.asarray(labels)))
    elif task == "outlier":
        extra["labels"] = np.asarray(labels)
    else:
        extra["out"] = np.asarray(out, float)
    return metric, float(np.median(times)), extra


def attempt(cls, task, X, y):
    signal.alarm(LIMIT)
    try:
        return run(cls, task, X, y)
    finally:
        signal.alarm(0)


def compare_transform(a, b):
    rec = {"shape_nupyml": list(a.shape), "shape_sklearn": list(b.shape)}
    if a.shape != b.shape or a.size == 0:
        return rec, None
    sign = np.sign(np.sum(a * b, axis=0)) if a.ndim == 2 else 1
    sign = np.where(sign == 0, 1, sign)
    rec["max_abs_diff_aligned"] = float(np.nanmax(np.abs(a * sign - b)))
    rec["max_abs_diff_of_abs"] = float(np.nanmax(np.abs(np.abs(a) - np.abs(b))))
    return rec, rec["max_abs_diff_of_abs"]


def err(e):
    return f"{type(e).__name__}: {e}"[:200]


def evaluate(nu, sk, task):
    rec = {"class": sk.__name__, "module": nu.__module__, "task": task, "status": "ok", "error": None}
    for variant in variants(task):
        X, y = make_data(task, variant)
        try:
            m_sk, t_sk, e_sk = attempt(sk, task, X, y)
        except Timeout:
            rec.update(status="timeout", error="sklearn")
            return rec
        except Exception as e:
            rec.update(status="sklearn_error", error=err(e))
            continue
        rec.update(variant=variant, status="ok", error=None, sklearn_time=t_sk)
        break
    else:
        return rec
    try:
        m_nu, t_nu, e_nu = attempt(nu, task, X, y)
    except Timeout:
        rec.update(status="timeout", error="nupyml")
        return rec
    except Exception as e:
        rec.update(status="nupyml_error", error=err(e))
        return rec
    if task == "outlier":
        m_nu, m_sk = 1.0, float(np.mean(e_nu["labels"] == e_sk["labels"]))
        rec["agreement"] = m_sk
    elif task == "transformer":
        try:
            extra, d = compare_transform(e_nu["out"], e_sk["out"])
        except Exception as e:
            rec.update(status="nupyml_error", error="compare: " + err(e))
            return rec
        rec.update(extra)
        m_nu, m_sk = (0.0, d) if d is not None else (None, None)
    rec.update(nupyml_metric=m_nu, sklearn_metric=m_sk, nupyml_time=t_nu,
               time_ratio=t_nu / max(t_sk, 1e-9),
               diff=None if m_nu is None else abs(m_nu - m_sk))
    if task == "transformer" and m_nu is None:
        rec["diff"] = None
    return rec


def discover(only):
    sk = {n: c for n, c in all_estimators()}
    pairs, failures = [], []
    for info in pkgutil.walk_packages(nupyml.__path__, "nupyml."):
        if info.name.startswith(SKIP) or (only and not info.name.startswith(f"nupyml.{only}")):
            continue
        try:
            mod = importlib.import_module(info.name)
        except Exception as e:
            failures.append({"module": info.name, "error": err(e)})
            continue
        for name, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ == mod.__name__ and not name.startswith("_") and name in sk \
                    and hasattr(cls, "fit") and task_of(sk[name]):
                pairs.append((cls, sk[name]))
    return pairs, failures


def table(rows, cols):
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c]) for c in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    signal.signal(signal.SIGALRM, _alarm)
    pairs, failures = discover(args.only)
    records = [evaluate(nu, sk, task_of(sk)) for nu, sk in pairs]
    Path(args.out).write_text(json.dumps({"import_failures": failures, "records": records}, indent=1))
    n = len(records)
    count = lambda s: sum(r["status"] == s for r in records)
    ok, ne, se, to = count("ok"), count("nupyml_error"), count("sklearn_error"), count("timeout")
    print(f"pairs found={len(pairs)} run={n} ok={ok} nupyml_error={ne} sklearn_error={se} "
          f"timeout={to} import_failures={len(failures)} sum_check={ok + ne + se + to == n}")
    scored = [r for r in records if r["status"] == "ok" and r.get("diff") is not None]
    print("\n40 worst by |metric difference|")
    table(sorted(scored, key=lambda r: -r["diff"])[:40], ["class", "task", "nupyml_metric", "sklearn_metric", "diff"])
    print("\n20 slowest by time ratio")
    table(sorted(scored, key=lambda r: -r["time_ratio"])[:20], ["class", "nupyml_time", "sklearn_time", "time_ratio"])


if __name__ == "__main__":
    main()
