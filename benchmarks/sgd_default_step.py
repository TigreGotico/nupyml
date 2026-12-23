"""The default step of SGDClassifier, against ``learning_rate=0.01``.

Usage: PYTHONPATH=. python benchmarks/sgd_default_step.py [fit] [stream]

Each number is the change of the accuracy against ``learning_rate=0.01`` (a
constant step on the mean gradient), with the standard error of the paired
difference. A pair has the same rows. Each of the 8 seeds makes the data again
(iris, wine, breast_cancer and digits are fixed) and draws a random half of the
rows for the fit. "Scaled" uses the mean and the deviation of that half. ``fit``
is a complete fit. ``stream`` is one pass of ``partial_fit``. The script prints
two Markdown tables and writes no file.

A fit of raw wine or breast_cancer with the log loss and the step 0.01 depends on
the last bit of ``X``, so those two rows change between machines.
"""
import sys
import warnings

import numpy as np
from sklearn import datasets
from sklearn.linear_model import SGDClassifier as SklearnSGD
from sklearn.preprocessing import StandardScaler

from linear_text import make_text
from nupyml.linear_model import SGDClassifier

SEEDS = 8


def made(n, d, informative, **options):
    return lambda seed: datasets.make_classification(
        n, d, n_informative=informative, random_state=seed, **options)


def fixed(load):
    return lambda seed: load(return_X_y=True)


def text(seed):
    return make_text(n=4000, d=2000, n_classes=30, seed=seed)


SIX = {"iris": fixed(datasets.load_iris), "wine": fixed(datasets.load_wine),
       "breast_cancer": fixed(datasets.load_breast_cancer), "digits": fixed(datasets.load_digits),
       "1000 x 20": made(1000, 20, 5), "1000 x 200, 20 informative": made(1000, 200, 20)}
NOISY = {f"noisy labels, {d} columns, {k} informative": made(1000, d, k, flip_y=0.2)
         for d, k in ((20, 5), (20, 10), (50, 5))}
MANY = {f"{k} classes, 1000 x 30": made(1000, 30, 20, n_classes=k, n_clusters_per_class=1)
        for k in (20, 50)}
FIRST_NOISY = next(iter(NOISY))
# name -> (data, scaled)
FITS = {**{f"{name}, scaled": (data, True) for name, data in SIX.items()},
        **{f"{name}, not scaled": (data, False) for name, data in SIX.items()},
        **{name: (data, True) for name, data in {**NOISY, **MANY}.items()},
        "text, 4000 x 2000, 30 classes": (text, False)}
MEANS = {"mean of the six sets, scaled": [f"{name}, scaled" for name in SIX],
         "the same without iris": [f"{name}, scaled" for name in SIX if name != "iris"],
         "mean of the six sets, not scaled": [f"{name}, not scaled" for name in SIX],
         "the same without iris, not scaled": [f"{n}, not scaled" for n in SIX if n != "iris"],
         "mean of the three noisy sets": list(NOISY)}
STREAMS = {**{name: (data, True) for name, data in NOISY.items()},
           "20 classes, 1000 x 30": (MANY["20 classes, 1000 x 30"], True),
           "breast_cancer, scaled": (SIX["breast_cancer"], True),
           "digits, scaled": (SIX["digits"], True),
           "text, 4000 x 2000, 30 classes": (text, False)}


def halves(data, scaled, seed):
    X, y = data(seed)
    order = np.random.default_rng(1000 + seed).permutation(len(y))
    fit, test = order[:len(y) // 2], order[len(y) // 2:]
    A, B = X[fit], X[test]
    if scaled:
        scaler = StandardScaler().fit(A)
        A, B = scaler.transform(A), scaler.transform(B)
    return A, y[fit], B, y[test]


def models(loss, seed):
    theirs = {"hinge": "hinge", "log": "log_loss"}[loss]
    return [SGDClassifier(loss=loss, learning_rate=0.01, random_state=seed),
            SGDClassifier(loss=loss, random_state=seed),
            SklearnSGD(loss=theirs, random_state=seed)]


def accuracies(data, scaled, loss, chunk=None, by_class=False):
    """One row for each seed: learning_rate=0.01, the default, scikit-learn."""
    out = []
    for seed in range(SEEDS):
        X, y, X_test, y_test = halves(data, scaled, seed)
        if by_class:
            order = np.argsort(y, kind="stable")
            X, y = X[order], y[order]
        out.append([])
        for model in models(loss, seed):
            if chunk is None:
                model.fit(X, y)
            else:
                for i in range(0, len(y), chunk):
                    model.partial_fit(X[i:i + chunk], y[i:i + chunk], classes=np.unique(y))
            out[-1].append(np.mean(model.predict(X_test) == y_test))
    return np.array(out)


def cells(result):
    change = result[:, 1:] - result[:, :1]
    error = change.std(axis=0, ddof=1) / np.sqrt(len(change))
    return [f"{result[:, 0].mean():.3f}",
            *(f"{m:+.3f} ± {e:.3f}" for m, e in zip(change.mean(axis=0), error))]


def table(rows):
    print("| Data | hinge, 0.01 | default | scikit-learn | log, 0.01 | default | scikit-learn |")
    print("| :--- |" + " ---: |" * 6)
    for name, results in rows:
        print("|", " | ".join([name, *cells(results["hinge"]), *cells(results["log"])]), "|",
              flush=True)
    print()


def fit_rows():
    done = {}
    for name, (data, scaled) in FITS.items():
        done[name] = {loss: accuracies(data, scaled, loss) for loss in ("hinge", "log")}
        yield name, done[name]
    for name, parts in MEANS.items():
        yield name, {loss: np.mean([done[part][loss] for part in parts], axis=0)
                     for loss in ("hinge", "log")}


def stream_rows():
    for name, (data, scaled) in STREAMS.items():
        for chunk in (1, 10, 100):
            yield f"{name}, chunks of {chunk}", {
                loss: accuracies(data, scaled, loss, chunk) for loss in ("hinge", "log")}
    data, scaled = STREAMS[FIRST_NOISY]
    for chunk in (1, 10, 100):
        yield f"{FIRST_NOISY}, sorted by class, chunks of {chunk}", {
            loss: accuracies(data, scaled, loss, chunk, by_class=True) for loss in ("hinge", "log")}


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    parts = sys.argv[1:] or ["fit", "stream"]
    if "fit" in parts:
        table(fit_rows())
    if "stream" in parts:
        table(stream_rows())
