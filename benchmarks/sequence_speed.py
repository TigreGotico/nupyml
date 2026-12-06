"""Speed of the sequence taggers on a synthetic corpus of hashed feature ids.

Each model runs in its own process, so the peak memory is its own. The corpus
comes from a random linear model with sticky labels. Writes
``benchmarks/results/sequence_speed.json``.

    python benchmarks/sequence_speed.py [--sentences 50000]
"""
import argparse
import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from nupyml.sequence import (HashedLinearTagger, HMMTagger, LinearChainCRF, MEMM,
                             StructuredPerceptron)

LABELS, SLOTS, LENGTH, FEATURES = 17, 20, 20, 2 ** 18
REPEATS = 3
PREDICT_TOKENS = 200_000
RESULT = Path(__file__).parent / "results" / "sequence_speed.json"

# name -> (factory, unit, iterations of the long run)
MODELS = {
    "LinearChainCRF lbfgs": (lambda n: LinearChainCRF(max_iter=n, tol=0), "iteration", 4),
    "LinearChainCRF adagrad": (lambda n: LinearChainCRF(solver="adagrad", max_iter=n,
                                                        tol=0, random_state=0), "epoch", 3),
    "StructuredPerceptron": (lambda n: StructuredPerceptron(max_iter=n, random_state=0),
                             "epoch", 3),
    "MEMM": (lambda n: MEMM(max_iter=n, tol=0), "iteration", 4),
    "HashedLinearTagger logistic": (lambda n: HashedLinearTagger(max_iter=n, tol=0),
                                    "iteration", 4),
    "HashedLinearTagger perceptron": (lambda n: HashedLinearTagger(
        loss="perceptron", max_iter=n, random_state=0), "epoch", 3),
    "HashedLinearTagger passive_aggressive": (lambda n: HashedLinearTagger(
        loss="passive_aggressive", max_iter=n, random_state=0), "epoch", 3),
    "HMMTagger": (lambda n: HMMTagger(n_features=FEATURES, n_labels=LABELS), "fit", 1),
}


def make_corpus(n_sentences):
    rng = np.random.RandomState(0)
    ids = rng.randint(0, FEATURES, size=(n_sentences, LENGTH, SLOTS))
    weights = rng.normal(0.0, 0.5, size=(FEATURES, LABELS))
    emission = np.zeros((n_sentences, LENGTH, LABELS))
    for slot in range(SLOTS):
        emission += weights[ids[:, :, slot]]
    labels = np.empty((n_sentences, LENGTH), dtype=np.int64)
    rows = np.arange(n_sentences)
    for t in range(LENGTH):
        score = emission[:, t] + rng.gumbel(size=(n_sentences, LABELS))
        if t:
            score[rows, labels[:, t - 1]] += 2.0
        labels[:, t] = score.argmax(axis=1)
    return list(ids), list(labels)


def seconds(function):
    start = time.perf_counter()
    function()
    return time.perf_counter() - start


def measure(name, n_sentences):
    factory, unit, long_run = MODELS[name]
    X, y = make_corpus(n_sentences)
    n_tokens = n_sentences * LENGTH
    after_generation = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if unit == "fit":
        per_unit = statistics.median(
            seconds(lambda: factory(1).fit(X, y)) for _ in range(REPEATS))
    else:
        per_unit = statistics.median(
            (seconds(lambda: factory(long_run).fit(X, y))
             - seconds(lambda: factory(1).fit(X, y))) / (long_run - 1)
            for _ in range(REPEATS))
    model = factory(1).fit(X, y)
    n_predict = min(PREDICT_TOKENS // LENGTH, n_sentences)
    predict = statistics.median(
        seconds(lambda: model.predict(X[:n_predict])) for _ in range(REPEATS))
    return {
        "unit": unit,
        "seconds_per_unit": per_unit,
        "predict_tokens": n_predict * LENGTH,
        "predict_tokens_per_second": n_predict * LENGTH / predict,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "rss_after_corpus_mb": after_generation,
        "n_tokens": n_tokens,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentences", type=int, default=50_000)
    parser.add_argument("--model")
    args = parser.parse_args()
    if args.model:
        print(json.dumps(measure(args.model, args.sentences)))
        return
    results = {}
    for name in MODELS:
        run = subprocess.run([sys.executable, __file__, "--model", name,
                              "--sentences", str(args.sentences)],
                             capture_output=True, text=True, check=True)
        results[name] = json.loads(run.stdout.splitlines()[-1])
        print(name, results[name], flush=True)
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps({
        "n_sentences": args.sentences, "n_tokens": args.sentences * LENGTH,
        "n_labels": LABELS, "n_slots": SLOTS, "n_features": FEATURES,
        "repeats": REPEATS, "models": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
