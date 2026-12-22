"""Turn a pickled NLTK BrillTagger into the JSON that ``nupyml.sequence.from_nltk`` reads.

    python tools/brill_pickle_to_json.py model.pkl model.json

A pickle runs code when it is loaded: use this only on a file that you trust.
It needs NLTK.
"""
import json
import pickle
import sys

from nltk.jsontags import JSONTaggedEncoder


def main(source, target):
    with open(source, "rb") as handle:
        tagger = pickle.load(handle)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(tagger, handle, cls=JSONTaggedEncoder)


if __name__ == "__main__":
    main(*sys.argv[1:])
