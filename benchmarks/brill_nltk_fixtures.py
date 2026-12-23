"""Write the NLTK files of ``tests/test_brill_nltk.py``. It needs NLTK.

    python benchmarks/brill_nltk_fixtures.py

The sentences come from a random grammar of invented words. Each file holds
an NLTK BrillTagger, test sentences and the tags that NLTK gives them.
"""
import json
import random
from pathlib import Path

import nltk
from nltk.jsontags import JSONTaggedEncoder
from nltk.tag.brill import brill24, fntbl37

OUT = Path(__file__).resolve().parent.parent / "tests" / "nltk_brill"
WORDS = {
    "DET": ["ta", "tolo", "una"],
    "ADJ": ["mirful", "dostive", "pelous", "blorving"],
    "NOUN": ["florp", "zanket", "quibling", "morvation", "snarf", "plimness"],
    "VERB": ["florp", "snarf", "gimbled", "wuzzing", "tralled"],
    "ADV": ["sprungly", "vexly", "fast"],
    "ADP": ["ov", "undo"],
}
PATTERNS = [
    "DET NOUN VERB", "DET ADJ NOUN VERB ADV", "DET NOUN VERB DET NOUN",
    "DET NOUN ADP DET ADJ NOUN VERB", "NOUN VERB ADP NOUN", "ADV DET NOUN VERB",
    "VERB DET ADJ ADJ NOUN",
]
UNSEEN = ["blicket", "crumbling", "snorfed", "ak", "Vexly", "mirfully", "zanket's"]


def sentences(n, rng, unseen=0.0):
    out = []
    for _ in range(n):
        sentence = []
        for tag in rng.choice(PATTERNS).split():
            word = rng.choice(UNSEEN if rng.random() < unseen else WORDS[tag])
            # Noise gives the initial tagger errors for the rules to correct.
            if rng.random() < 0.08:
                tag = rng.choice(list(WORDS))
            sentence.append((word, tag))
        out.append(sentence)
    return out


def chain(train, names):
    tagger = nltk.DefaultTagger("NOUN")
    for name in names:
        if name == "affix":
            tagger = nltk.AffixTagger(train, backoff=tagger)
        else:
            tagger = getattr(nltk, name)(train, backoff=tagger)
    return tagger


def main():
    OUT.mkdir(exist_ok=True)
    cases = {
        # name: initial chain, templates, share of the data for the chain
        "unigram": (["UnigramTagger"], brill24(), 0.1),
        "default": ([], fntbl37(), 0.5),
        "full_chain": (["affix", "UnigramTagger", "BigramTagger", "TrigramTagger"],
                       fntbl37(), 0.08),
    }
    for seed, (name, (names, templates, share)) in enumerate(cases.items()):
        rng = random.Random(seed)
        train = sentences(600, rng, unseen=0.1)
        base = chain(train[:int(share * len(train))], names)
        trainer = nltk.BrillTaggerTrainer(base, templates, deterministic=True)
        tagger = trainer.train(train[int(share * len(train)):], max_rules=40)
        test = [[w for w, _ in s] for s in sentences(30, rng, unseen=0.25)]
        test += [[], ["florp"], ["blicket", "blicket", "blicket"]]
        tags = [[t for _, t in tagger.tag(s)] for s in test]
        case = {"tagger": json.loads(json.dumps(tagger, cls=JSONTaggedEncoder)),
                "sentences": test, "tags": tags}
        with open(OUT / f"{name}.json", "w", encoding="utf-8") as handle:
            json.dump(case, handle, separators=(",", ":"))
        print(name, "rules", len(tagger.rules()), "tokens", sum(map(len, test)))


if __name__ == "__main__":
    main()
