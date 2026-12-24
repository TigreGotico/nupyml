"""The linear classifiers on made-up text, against scikit-learn.

Usage: python benchmarks/linear_text.py [name ...]

The matrix has the shape of an intent data set: 10,000 sentences of about 10
words, 5,000 words and 77 classes, as TF-IDF in CSR form. Each model runs in its
own process, because the peak memory of a process never falls. A row gives the
accuracy on 3,000 other sentences, the CPU seconds of the fit, the memory that
the fit adds to the peak, and the milliseconds of ``predict`` and
``predict_proba`` for one sentence. The first three are means over 3 seeds. The
script prints the rows and writes no file.
"""
import importlib
import json
import resource
import subprocess
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp

SGD = {"SGD hinge": ("hinge", "hinge"), "SGD log": ("log", "log_loss"),
       "SGD modified_huber": ("modified_huber", "modified_huber")}
MODELS = [*SGD, "SGD hinge l1", "SGD hinge elasticnet", "SGD hinge no penalty", "Perceptron",
          "RidgeClassifier", "LogisticRegression l2", "LogisticRegression l1",
          "LogisticRegression elasticnet"]


def make_text(n=13_000, d=5_000, n_classes=77, words=10, seed=0):
    """Rows of words from a Zipf background, 40 % from 40 words of the class."""
    rng = np.random.default_rng(seed)
    background = 1 / np.arange(1, d + 1)
    topics = np.array([rng.choice(d, 40, replace=False) for _ in range(n_classes)])
    favour = 1 / np.arange(1, 41) ** 0.7
    y = rng.choice(n_classes, n, p=rng.dirichlet(np.full(n_classes, 8.0)))
    rows = np.repeat(np.arange(n), 1 + rng.poisson(words - 1, n))
    columns = rng.choice(d, len(rows), p=background / background.sum())
    own = rng.random(len(rows)) < 0.4
    columns[own] = topics[y[rows[own]], rng.choice(40, own.sum(), p=favour / favour.sum())]
    wrong = rng.random(n) < 0.03
    y[wrong] = rng.integers(0, n_classes, wrong.sum())
    cells = rows.astype(np.int32), columns.astype(np.int32)     # scikit-learn needs 32 bits
    X = sp.csr_array((np.ones(len(rows)), cells), shape=(n, d))
    X.data *= (np.log((1 + n) / (1 + np.bincount(X.indices, minlength=d))) + 1)[X.indices]
    X.data /= np.repeat(np.sqrt(X.multiply(X).sum(axis=1)), np.diff(X.indptr))
    return X, y


def make_model(library, name, seed):
    lm = importlib.import_module(f"{library}.linear_model")
    theirs = library == "sklearn"
    if name in SGD:
        return lm.SGDClassifier(loss=SGD[name][theirs], random_state=seed)
    if name.startswith("SGD hinge"):
        penalty = {"l1": "l1", "elasticnet": "elasticnet", "penalty": None}[name.split()[-1]]
        return lm.SGDClassifier(penalty=penalty, alpha=1e-5 if penalty else 1e-4,
                                random_state=seed)
    if name == "Perceptron":
        return lm.Perceptron(random_state=seed)
    if name == "RidgeClassifier":
        return lm.RidgeClassifier()
    if name.endswith("l2"):
        return lm.LogisticRegression(max_iter=1000)
    ratio = {"l1_ratio": 1.0 if name.endswith("l1") else 0.5, "max_iter": 1000}
    if theirs:
        ratio["solver"] = "saga"
        if lm.LogisticRegression().get_params().get("penalty") == "l2":     # before scikit-learn 1.8
            ratio["penalty"] = "elasticnet"
    return lm.LogisticRegression(**ratio)


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def one_row_ms(method, rows):
    start = time.perf_counter()
    for row in rows:
        method(row)
    return 1000 * (time.perf_counter() - start) / len(rows)


def measure(library, name):
    warnings.simplefilter("ignore")
    X, y = make_text()
    X_train, X_test = X[:10_000], X[10_000:]
    accuracy, seconds, memory = [], [], None
    for seed in range(3):
        model = make_model(library, name, seed)
        before, start = peak_mb(), time.process_time()
        model.fit(X_train, y[:10_000])
        seconds.append(time.process_time() - start)
        memory = peak_mb() - before if memory is None else memory
        accuracy.append(np.mean(model.predict(X_test) == y[10_000:]))
    rows = [X_test[i:i + 1] for i in range(300)]
    out = {"model": name, "library": library, "accuracy": round(float(np.mean(accuracy)), 4),
           "fit_cpu_s": round(float(np.mean(seconds)), 2), "fit_extra_mb": round(memory),
           "predict_one_ms": round(one_row_ms(model.predict, rows), 3)}
    if hasattr(model, "predict_proba"):
        out["proba_one_ms"] = round(one_row_ms(model.predict_proba, rows), 3)
    out["share_not_zero"] = round(float(np.mean(model.coef_ != 0)), 4)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        measure(*sys.argv[2:])
    else:
        for name in sys.argv[1:] or MODELS:
            for library in ("sklearn", "nupyml"):
                subprocess.run([sys.executable, __file__, "--one", library, name], check=False)
