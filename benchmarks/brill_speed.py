"""Prediction speed of BrillTagger and of NLTK with the same rules. It needs NLTK.

One ``BrillTagger`` is fitted on a treebank and converted with ``to_nltk``, so
both libraries apply the same lexicon and the same rules to the same sentences.
The runs alternate, and the figures are medians of CPU time of one thread.
NLTK reads words, and nupyml reads ids: the time to encode is given apart.
Writes ``benchmarks/results/brill_speed.json``.

    OMP_NUM_THREADS=1 python benchmarks/brill_speed.py --data DIR
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from nltk.jsontags import JSONTaggedDecoder

from brill_tagger import MIN_GAIN, RULES, read
from nupyml.export import NltkVocabulary, to_nltk
from nupyml.sequence import BrillTagger

RESULT = Path(__file__).parent / "results" / "brill_speed.json"
REPEATS = 5


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    train = read(next(args.data.glob("*-train.conllu")))
    sentences = [[w for w, _ in s]
                 for s in read(next(args.data.glob("*-test.conllu")))]
    labels = sorted({t for s in train for _, t in s})
    words = {w: i for i, w in enumerate(sorted({w for s in train for w, _ in s}))}
    vocabulary = NltkVocabulary(words)
    model = BrillTagger(max_rules=RULES, min_gain=MIN_GAIN).fit(
        vocabulary.encode([[w for w, _ in s] for s in train]),
        [np.array([labels.index(t) for _, t in s]) for s in train])
    nltk_tagger = json.loads(to_nltk(model, words, labels), cls=JSONTaggedDecoder)
    X = vocabulary.encode(sentences)

    runs = {
        "nupyml_one_sentence_a_call": lambda: [model.predict([s])[0] for s in X],
        "nltk_one_sentence_a_call": lambda: [nltk_tagger.tag(s) for s in sentences],
        "nupyml_one_batch": lambda: model.predict(X),
        "nupyml_encode_words": lambda: [vocabulary.encode([s]) for s in sentences],
    }
    seconds = {name: [] for name in runs}
    for _ in range(REPEATS):
        for name, run in runs.items():
            start = time.process_time()
            out = run()
            seconds[name].append(time.process_time() - start)
            if name == "nupyml_one_sentence_a_call":
                ours = [[labels[i] for i in s] for s in out]
            elif name == "nltk_one_sentence_a_call":
                assert ours == [[t for _, t in s] for s in out]

    tokens = sum(map(len, sentences))
    results = {
        "sentences": len(sentences), "tokens": tokens, "rules": len(model.rules_),
        "repeats": REPEATS,
        "tokens_per_second": {name: round(tokens / statistics.median(s))
                              for name, s in seconds.items()},
    }
    RESULT.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
