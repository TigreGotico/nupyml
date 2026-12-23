"""Fit time of the SVM solvers against scikit-learn.

Each time is the CPU time of one fit on one BLAS thread, so the load of the
machine matters less than it does for wall time. The two libraries take turns
on the same data, and the result is the median of 5 fits. ``LinearSVC`` is compared
with the hinge loss, which is the loss that nupyml minimises. Writes
``benchmarks/results/svm_speed.json``.

    python benchmarks/svm_speed.py
"""
import json
import os
import platform
import statistics
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"      # before numpy loads its BLAS

import numpy as np
import scipy
import sklearn
import sklearn.svm

import nupyml
import nupyml.outlier
import nupyml.svm

SIZES = (100, 300, 1000)
REPEATS = 5
RESULT = Path(__file__).parent / "results" / "svm_speed.json"

# name -> (module of the nupyml class, target, parameters of the sklearn class)
MODELS = {
    "SVC": (nupyml.svm, "three classes", {}),
    "NuSVC": (nupyml.svm, "two classes", {}),
    "LinearSVC": (nupyml.svm, "three classes", {"loss": "hinge", "max_iter": 100_000}),
    "NuSVR": (nupyml.svm, "regression", {}),
    "OneClassSVM": (nupyml.outlier, None, {}),
}


def make_data(n):
    rng = np.random.RandomState(0)
    X = rng.normal(size=(n, 8))
    three = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 1).astype(int)
    return X, {"three classes": three, "two classes": (three > 0).astype(int),
               "regression": X[:, 0] + 0.1 * rng.normal(size=n), None: None}


def cpu_seconds(model, X, y):
    start = time.process_time()
    model.fit(X) if y is None else model.fit(X, y)
    return time.process_time() - start


def main():
    print("nupyml from", nupyml.__file__)
    rows = []
    for n in SIZES:
        X, targets = make_data(n)
        for name, (module, target, params) in MODELS.items():
            y = targets[target]
            times = [(cpu_seconds(getattr(module, name)(), X, y),
                      cpu_seconds(getattr(sklearn.svm, name)(**params), X, y))
                     for _ in range(REPEATS)]
            ours, ref = (statistics.median(column) for column in zip(*times))
            rows.append({"model": name, "rows": n, "nupyml_seconds": ours,
                         "sklearn_seconds": ref, "ratio": round(ours / ref, 1)})
            print(rows[-1], flush=True)
    RESULT.write_text(json.dumps({
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "nupyml": nupyml.__version__, "machine": platform.machine(),
        "method": "median CPU time (time.process_time) of one fit, one BLAS "
                  "thread, nupyml and sklearn runs alternate",
        "features": 8, "repeats": REPEATS,
        "load_average": round(os.getloadavg()[0], 1), "results": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
