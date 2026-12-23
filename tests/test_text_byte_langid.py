"""LangID against a brute-force information gain and scikit-learn."""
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
