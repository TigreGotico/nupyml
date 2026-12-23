"""Term statistics and the suffix array against scipy, closed forms and naive search."""
import time

import numpy as np
import pytest
from scipy.stats import chi2_contingency

from nupyml.text import (c_value, find_ngram, log_likelihood_ratio,
                         log_odds_dirichlet, suffix_array)

A = "o gato dorme o gato come o rato foge do gato".split()
B = "o cão corre o cão ladra o gato foge".split()


def test_log_likelihood_matches_scipy():
    scores = dict(log_likelihood_ratio(A, B))
    assert set(scores) == set(A) | set(B)
    for word, score in scores.items():
        a, b = A.count(word), B.count(word)
        table = [[a, b], [len(A) - a, len(B) - b]]
        g2 = chi2_contingency(table, correction=False, lambda_="log-likelihood")[0]
        assert np.isclose(score, np.sign(a / len(A) - b / len(B)) * g2)
    ranked = log_likelihood_ratio(A, B)
    assert ranked[0][1] > 0 > ranked[-1][1]
    assert ranked[-1][0] == "cão"


def test_log_likelihood_of_equal_and_empty_corpora():
    assert all(score == 0 for _, score in log_likelihood_ratio(A, A))
    assert all(score == 0 for _, score in log_likelihood_ratio(A, []))
    assert log_likelihood_ratio([], []) == []
    assert log_likelihood_ratio(["x"], ["x"]) == [("x", 0.0)]


@pytest.mark.parametrize("prior", [0.01, 2.0, {"gato": 5.0, "o": 9.0, "ave": 3.0}])
def test_log_odds_matches_the_formula(prior):
    scores = dict(log_odds_dirichlet(A, B, prior=prior))
    vocabulary = set(A) | set(B)
    if isinstance(prior, dict):
        alpha = {w: prior.get(w, 0.01) for w in vocabulary | set(prior)}
    else:
        alpha = dict.fromkeys(vocabulary, prior)
    alpha_0 = sum(alpha.values())
    for word in vocabulary:
        a, b, p = A.count(word), B.count(word), alpha[word]
        delta = (np.log((a + p) / (len(A) + alpha_0 - a - p))
                 - np.log((b + p) / (len(B) + alpha_0 - b - p)))
        assert np.isclose(scores[word], delta / np.sqrt(1 / (a + p) + 1 / (b + p)))


def test_c_value_matches_another_implementation():
    # the example of the paper as run by ncnc (github.com/jun-harashima/ncnc, README)
    stored = {"basal cell carcinoma": (984, 1551.361296),
              "ulcerated basal cell carcinoma": (7, 14.0),
              "cystic basal cell carcinoma": (11, 12.0),
              "adenoid cystic basal cell carcinoma": (5, 11.609640),
              "recurrent basal cell carcinoma": (5, 10.0),
              "circumscribed basal cell carcinoma": (3, 6.0)}
    scores = c_value({term: f for term, (f, _) in stored.items()})
    assert all(np.isclose(scores[term], value) for term, (_, value) in stored.items())


def test_c_value_counts_each_occurrence_once():
    frequencies = {"adenoid cystic basal cell carcinoma": 5,
                   "cystic basal cell carcinoma": 11,
                   "basal cell carcinoma": 984,
                   "cell carcinoma": 1000,
                   "carcinoma": 1200}
    scores = c_value(frequencies)
    # by hand: the 11 occurrences of the 4-word term hold the 5 of the 5-word one
    assert np.isclose(scores["adenoid cystic basal cell carcinoma"], np.log2(5) * 5)
    assert np.isclose(scores["cystic basal cell carcinoma"], 2 * (11 - 5))
    # nested in two candidates, 5 + (11 - 5) = 11 occurrences
    assert np.isclose(scores["basal cell carcinoma"], np.log2(3) * (984 - 11 / 2))
    # nested in three, 11 + (984 - 11) = 984 occurrences
    assert np.isclose(scores["cell carcinoma"], 1000 - 984 / 3)
    assert scores["carcinoma"] == 0
    assert list(scores)[0] == "basal cell carcinoma"
    tuples = c_value({tuple(k.split()): v for k, v in frequencies.items()})
    assert list(tuples.values()) == list(scores.values())
    assert c_value({}) == {}


@pytest.mark.parametrize("text", [
    "banana", "mississippi", "aaaaaaaa", "a", "abababab",
    "".join(np.random.default_rng(0).choice(list("abc"), 500))])
def test_suffix_array_matches_a_sort_of_the_suffixes(text):
    expected = sorted(range(len(text)), key=lambda i: text[i:])
    array = suffix_array(text)
    assert list(array) == expected
    for pattern in ["a", "ana", "ss", "abab", "cab", "z", text, text + "a", ""]:
        naive = [i for i in range(len(text)) if text.startswith(pattern, i)]
        assert list(find_ngram(text, array, pattern)) == naive


def test_suffix_array_of_tokens_and_of_nothing():
    array = suffix_array(A)
    assert list(array) == sorted(range(len(A)), key=lambda i: A[i:])
    assert list(find_ngram(A, array, ["o", "gato"])) == [0, 3]
    assert len(suffix_array("")) == 0
    assert len(find_ngram("", suffix_array(""), "a")) == 0


def test_log_odds_with_a_large_prior_takes_linear_time():
    words = [f"w{i}" for i in range(20_000)]
    prior = {f"p{i}": 1.0 for i in range(50_000)}
    start = time.process_time()
    log_odds_dirichlet(words, words, prior=prior)
    assert time.process_time() - start < 3         # 15 s when it was quadratic
