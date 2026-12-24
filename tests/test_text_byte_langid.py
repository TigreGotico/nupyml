"""LangID against a brute-force information gain and scikit-learn."""
import importlib
import tracemalloc
from collections import Counter

import numpy as np
import pytest
from sklearn.metrics import mutual_info_score
from sklearn.naive_bayes import MultinomialNB

import nupyml
from nupyml.text import LangID

PT = ["o gato dorme no telhado", "amanhã não vou à praia", "a canção é muito bonita",
      "os meninos estão na escola", "ontem choveu em Lisboa", "eu gosto de pão"]
ES = ["el gato duerme en el tejado", "mañana no voy a la playa",
      "la canción es muy bonita", "los niños están en la escuela",
      "ayer llovió en Madrid", "me gusta el pan"]
EN = ["the cat sleeps on the roof", "tomorrow I will not go", "the song is pretty",
      "the children are at school", "it rained in London", "I like bread"]
TEXTS = PT + ES + EN
Y = ["pt"] * 6 + ["es"] * 6 + ["en"] * 6
DOMAINS = ["home", "plans", "art", "home", "plans", "art"] * 3


def brute_features(max_order, n_features, domains):
    grams = sorted({t.encode()[i:i + n] for t in TEXTS
                    for n in range(1, max_order + 1)
                    for i in range(len(t.encode()) - n + 1)})
    chosen = set()
    for language in ("en", "es", "pt"):
        score = []
        for g in grams:
            held = [g in t.encode() for t in TEXTS]
            gain = mutual_info_score(held, [label == language for label in Y])
            if domains is not None:
                gain -= mutual_info_score(held, domains)
            score.append(gain)
        best = np.argsort(-np.round(score, 12), kind="stable")[:n_features]
        chosen.update(grams[j] for j in best)
    return sorted(chosen)


@pytest.mark.parametrize("domains", [None, DOMAINS])
def test_the_features_are_those_of_highest_information_gain(domains):
    model = LangID(max_order=2, n_features=15).fit(TEXTS, Y, domains=domains)
    assert model.features_ == brute_features(2, 15, domains)


def test_probabilities_match_scikit_learn_on_the_same_counts():
    model = LangID(max_order=3, n_features=40, alpha=0.5).fit(TEXTS, Y)
    def count(texts):
        data = [t.encode() for t in texts]
        return np.array([[sum(d.startswith(g, i) for i in range(len(d)))
                          for g in model.features_] for d in data])

    new = ["o menino não dorme", "the school", "la niña", ""]
    reference = MultinomialNB(alpha=0.5).fit(count(TEXTS), Y)
    assert list(model.classes_) == list(reference.classes_)
    assert np.allclose(model.predict_proba(new), reference.predict_proba(count(new)))


def test_predict_save_and_bad_input(tmp_path):
    model = LangID(n_features=50).fit(TEXTS, Y, domains=DOMAINS)
    new = ["os gatos não estão", "the cats are", "los niños duermen"]
    assert list(model.predict(new)) == ["pt", "en", "es"]
    assert model.predict(new[0]) == "pt"
    assert model.predict(new[1].encode()) == "en"
    assert model.score(TEXTS, Y) == 1.0
    nupyml.save(model, tmp_path / "m.npz")
    loaded = nupyml.load(tmp_path / "m.npz")
    assert np.allclose(loaded.predict_proba(new), model.predict_proba(new))
    with pytest.raises(ValueError):
        model.fit(TEXTS, Y[:-1])


@pytest.mark.parametrize("domains", [None, DOMAINS])
def test_features_do_not_depend_on_rounding_noise(monkeypatch, domains):
    module = importlib.import_module("nupyml.text.byte_ngram_langid")
    exact = module._information_gain
    expected = LangID(max_order=2, n_features=15).fit(TEXTS, Y, domains).features_
    rng = np.random.default_rng(0)

    def noisy(present, totals):
        gain = exact(present, totals)
        return gain + rng.integers(-2, 3, gain.shape) * 1e-16

    monkeypatch.setattr(module, "_information_gain", noisy)
    for _ in range(5):
        model = LangID(max_order=2, n_features=15).fit(TEXTS, Y, domains)
        assert model.features_ == expected


def test_candidates_are_the_n_grams_in_most_texts():
    frequency = Counter()
    for text in TEXTS:
        data = text.encode()
        frequency.update({data[i:i + 1] for i in range(len(data))})
    top = sorted(frequency, key=lambda g: (-frequency[g], g))[:5]
    model = LangID(max_order=1, max_candidates=5).fit(TEXTS, Y)
    assert model.features_ == sorted(top)


def test_counting_does_not_keep_each_occurrence():
    texts = ["o gato dorme no telhado " * 2000, "the cat sleeps on the roof " * 2000]
    model = LangID(n_features=20).fit(["o gato", "the cat"], ["pt", "en"])
    tracemalloc.start()
    model.predict(texts)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1e6                       # 100 kB of text took 9 MB as a list


@pytest.mark.parametrize("texts, labels", [([], []), (["", ""], ["a", "b"])])
def test_fit_without_text_is_an_error(texts, labels):
    with pytest.raises(ValueError, match="not empty"):
        LangID().fit(texts, labels)
