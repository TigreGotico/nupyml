"""Do a converted Brill tagger and NLTK give the same tags? It needs NLTK.

Three directions, each on held-out Universal Dependencies sentences:

* ``published``: a directory of pickled NLTK models (``brill_postaggers``) to
  nupyml. Loading a pickle runs code: give only files that you trust.
* ``trained``: NLTK taggers trained on a treebank, to nupyml.
* ``nupyml``: ``BrillTagger`` fitted on a treebank, to NLTK.

    python benchmarks/brill_nltk_parity.py --heldout DIR --models DIR --train FILE

``--heldout`` has ``<treebank>-ud-dev.conllu`` and ``-test.conllu`` files. A
model ``<treebank>-ud-brill.pkl`` is compared on the files of its treebank.
Writes ``benchmarks/results/brill_nltk_parity.json``.
"""
import argparse
import json
import pickle
from pathlib import Path

import nltk
import numpy as np
from nltk.jsontags import JSONTaggedDecoder, JSONTaggedEncoder
from nltk.tag.brill import brill24, fntbl37

from brill_tagger import read
from nupyml.export import NltkVocabulary, from_nltk, to_nltk
from nupyml.sequence import BrillTagger

RESULT = Path(__file__).parent / "results" / "brill_nltk_parity.json"


def different(nltk_tagger, converted, vocabulary, labels, sentences):
    """Counts of tokens and of tokens with a different tag."""
    expected = [[t for _, t in s] for s in nltk_tagger.tag_sents(sentences)]
    predicted = converted.predict(vocabulary.encode(sentences))
    got = [[labels[i] for i in p] for p in predicted]
    tokens = sum(map(len, sentences))
    assert len(got) == len(expected) and sum(map(len, got)) == tokens
    return {"sentences": len(sentences), "tokens": tokens,
            "different": sum(a != b for g, e in zip(got, expected)
                             for a, b in zip(g, e))}


def heldout(directory, treebank):
    return [[w for w, _ in s] for split in ("dev", "test")
            for s in read(directory / f"{treebank}-ud-{split}.conllu")]


def published(models, directory):
    rows = {}
    for path in sorted(models.glob("*.pkl")):
        with open(path, "rb") as handle:
            tagger = pickle.load(handle)
        sentences = heldout(directory, path.name.split("-")[0])
        converted = from_nltk(json.dumps(tagger, cls=JSONTaggedEncoder))
        row = different(tagger, *converted, sentences)
        row["rules"] = len(tagger.rules())
        back = json.loads(to_nltk(*converted), cls=JSONTaggedDecoder)
        row["different_after_the_way_back"] = different(back, *converted,
                                                        sentences)["different"]
        rows[path.name] = row
        print(path.name, row, flush=True)
    return rows


def trained(train, sentences):
    rows = {}
    default = nltk.DefaultTagger("NOUN")
    chain = default
    for cls in (nltk.AffixTagger, nltk.UnigramTagger, nltk.BigramTagger,
                nltk.TrigramTagger):
        chain = cls(train[:len(train) // 4], backoff=chain)
    cases = {
        "unigram_brill24": (nltk.UnigramTagger(train[:len(train) // 4], backoff=default),
                            brill24()),
        "full_chain_fntbl37": (chain, fntbl37()),
    }
    for name, (base, templates) in cases.items():
        tagger = nltk.BrillTaggerTrainer(base, templates).train(
            train[len(train) // 4:len(train) // 2], max_rules=100)
        row = different(tagger, *from_nltk(tagger), sentences)
        row["rules"] = len(tagger.rules())
        rows[name] = row
        print(name, row, flush=True)
    return rows


def from_nupyml(train, sentences):
    labels = sorted({t for s in train for _, t in s})
    words = {w: i for i, w in enumerate(sorted({w for s in train for w, _ in s}))}
    X = [np.array([[words[w]] for w, _ in s]) for s in train]
    y = [np.array([labels.index(t) for _, t in s]) for s in train]
    rows = {}
    for name, params in {"brill24": {}, "brill24_cv5": {"cv": 5}}.items():
        tagger = BrillTagger(max_rules=200, min_gain=3, **params).fit(X, y)
        exported = json.loads(to_nltk(tagger, words, labels), cls=JSONTaggedDecoder)
        converted = (tagger, NltkVocabulary(words), labels)
        row = different(exported, *converted, sentences)
        row["rules"] = len(tagger.rules_)
        rows[name] = row
        print(name, row, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True,
                        help="CoNLL-U training file for the two other directions")
    parser.add_argument("--only", choices=["published", "trained", "nupyml"])
    args = parser.parse_args()
    train = read(args.train)
    sentences = heldout(args.heldout, args.train.name.split("-")[0])
    runs = {"published": lambda: published(args.models, args.heldout),
            "trained": lambda: trained(train, sentences),
            "nupyml": lambda: from_nupyml(train, sentences)}
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results["nltk_version"] = nltk.__version__
    for name, run in runs.items():
        if args.only in (None, name):
            results[name] = run()
    RESULT.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
