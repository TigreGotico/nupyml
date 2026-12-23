"""BrillTagger against NLTK's Brill trainer, HMMTagger and LinearChainCRF.

One Universal Dependencies treebank in CoNLL-U form, UPOS labels. The data is
not part of the repository. Each model is one run of this script, in its own
process; the times are CPU times of one thread. NLTK is needed only for the
``nltk_*`` models. Writes ``benchmarks/results/brill_tagger.json``.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python benchmarks/brill_tagger.py --data DIR --only nupyml_brill24
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from nupyml.sequence import (BrillTagger, HMMTagger, LinearChainCRF,
                             default_templates)

RESULT = Path(__file__).parent / "results" / "brill_tagger.json"
RULES, MIN_GAIN = 300, 3


def read(path):
    """Sentences of ``(word, UPOS)`` of a CoNLL-U file."""
    sentences, sentence = [], []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                if sentence:
                    sentences.append(sentence)
                sentence = []
            elif not line.startswith("#"):
                cells = line.split("\t")
                if cells[0].isdigit():
                    sentence.append((cells[1], cells[3]))
    return sentences


def shape(word):
    kinds = ["X" if c.isupper() else "x" if c.islower() else "0" if c.isdigit() else c
             for c in word]
    return "".join(k for i, k in enumerate(kinds) if i == 0 or k != kinds[i - 1])


FEATURES = {
    "word": lambda s, i: s[i],
    "suffix3": lambda s, i: s[i][-3:].lower(),
    "suffix2": lambda s, i: s[i][-2:].lower(),
    "shape": lambda s, i: shape(s[i]),
    "previous": lambda s, i: s[i - 1] if i else "",
    "next": lambda s, i: s[i + 1] if i + 1 < len(s) else "",
}


class Encoder:
    """Id rows of the named features; each feature has its own range of ids."""

    def __init__(self, sentences, names):
        self.names, self.ids, n = names, {}, 0
        for name in names:
            values = sorted({FEATURES[name]([w for w, _ in s], i)
                             for s in sentences for i in range(len(s))})
            self.ids[name] = {v: n + i for i, v in enumerate(values)}
            n += len(values)
        self.size = n

    def __call__(self, sentences):
        out = []
        for s in sentences:
            words = [w for w, _ in s]
            out.append(np.array([[self.ids[n].get(FEATURES[n](words, i), -1)
                                  for n in self.names] for i in range(len(words))],
                                dtype=np.int64))
        return out


SUFFIX_TEMPLATES = default_templates() + (
    ((1, 0),), ((2, 0),), ((3, 0),), ((1, 0), ("tag", -1)), ((1, 0), ("tag", 1)),
    ((3, 0), ("tag", -1)))


def brill(**params):
    params = {"max_rules": RULES, "min_gain": MIN_GAIN, **params}
    return BrillTagger(**params)


# name -> (features, model factory)
MODELS = {
    "lexicon": (["word"], lambda n: brill(max_rules=0)),
    "nupyml_brill24": (["word"], lambda n: brill()),
    "nupyml_brill24_cv5": (["word"], lambda n: brill(cv=5)),
    "nupyml_suffix_cv5": (["word", "suffix3", "suffix2", "shape"],
                          lambda n: brill(cv=5, templates=SUFFIX_TEMPLATES)),
    "nupyml_brill_on_hmm_cv5": (["word", "suffix3", "suffix2", "shape"],
                                lambda n: brill(base=HMMTagger(alpha=0.01, n_features=n),
                                                cv=5, templates=SUFFIX_TEMPLATES)),
    "hmm": (["word", "suffix3", "suffix2", "shape"],
            lambda n: HMMTagger(alpha=0.01, n_features=n)),
    "crf": (list(FEATURES), lambda n: LinearChainCRF(n_features=n)),
}


def accuracy(predicted, gold, known):
    right = np.concatenate([np.array(p) == np.array(g) for p, g in zip(predicted, gold)])
    return {"all": round(float(right.mean()), 4),
            "known_words": round(float(right[known].mean()), 4),
            "unknown_words": round(float(right[~known].mean()), 4)}


def run_nupyml(name, train, test, gold, known):
    names, make = MODELS[name]
    encode = Encoder(train, names)
    labels = sorted({t for s in train for _, t in s})
    label = {t: i for i, t in enumerate(labels)}
    X, X_test = encode(train), encode(test)
    y = [np.array([label[t] for _, t in s]) for s in train]
    model = make(encode.size)
    start = time.process_time()
    model.fit(X, y)
    fit_seconds = time.process_time() - start
    start = time.process_time()
    predicted = model.predict(X_test)
    batch_seconds = time.process_time() - start
    start = time.process_time()
    for sentence in X_test[:500]:
        model.predict([sentence])
    one_seconds = time.process_time() - start
    out = {"test": accuracy([[labels[i] for i in p] for p in predicted], gold, known),
           "fit_cpu_seconds": round(fit_seconds, 1),
           "predict_tokens_per_second": round(len(known) / batch_seconds),
           "predict_tokens_per_second_one_sentence_a_call":
               round(sum(map(len, X_test[:500])) / one_seconds)}
    if hasattr(model, "rules_"):
        out["rules"] = len(model.rules_)
        words = {0: {i: w for w, i in encode.ids["word"].items()}}
        out["first_rules"] = model.format_rules(labels, words).splitlines()[:10]
    return out


def run_nltk(name, train, test, gold, known):
    import nltk
    from nltk.tag.brill import brill24

    labels = sorted({t for s in train for _, t in s})
    # The base of nupyml: the most frequent tag of each word, then of all words.
    counts = {}
    for s in train:
        for _, t in s:
            counts[t] = counts.get(t, 0) + 1
    default = nltk.DefaultTagger(min(labels, key=lambda t: -counts[t]))
    base = nltk.UnigramTagger(train, backoff=default)
    trainer = nltk.BrillTaggerTrainer(base, brill24(), deterministic=name == "nltk_brill24_deterministic")
    start = time.process_time()
    tagger = trainer.train(train, max_rules=RULES, min_score=MIN_GAIN)
    fit_seconds = time.process_time() - start
    words = [[w for w, _ in s] for s in test]
    start = time.process_time()
    predicted = [[t for _, t in s] for s in tagger.tag_sents(words)]
    batch_seconds = time.process_time() - start
    return {"test": accuracy(predicted, gold, known), "nltk_version": nltk.__version__,
            "fit_cpu_seconds": round(fit_seconds, 1),
            "predict_tokens_per_second": round(len(known) / batch_seconds),
            "rules": len(tagger.rules()),
            "first_rules": [str(r) for r in tagger.rules()[:10]],
            "rule_scores": tagger.train_stats()["rulescores"][:10]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True,
                        help="directory with *-train.conllu and *-test.conllu")
    parser.add_argument("--only", required=True,
                        choices=[*MODELS, "nltk_brill24", "nltk_brill24_deterministic"])
    args = parser.parse_args()
    train = read(next(args.data.glob("*-train.conllu")))
    test = read(next(args.data.glob("*-test.conllu")))
    seen = {w for s in train for w, _ in s}
    known = np.array([w in seen for s in test for w, _ in s])
    gold = [[t for _, t in s] for s in test]
    run = run_nltk if args.only.startswith("nltk") else run_nupyml
    row = run(args.only, train, test, gold, known)

    results = json.loads(RESULT.read_text()) if RESULT.exists() else {"models": {}}
    results.update(treebank=next(args.data.glob("*-train.conllu")).name.split("-")[0],
                   train_tokens=sum(map(len, train)), test_tokens=len(known),
                   unknown_test_tokens=int((~known).sum()),
                   labels=len({t for s in train for _, t in s}),
                   max_rules=RULES, min_gain=MIN_GAIN)
    results["models"][args.only] = row
    RESULT.write_text(json.dumps(results, indent=1) + "\n")
    print(args.only, json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
