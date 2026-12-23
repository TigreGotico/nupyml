"""Which words mark a corpus, and which strings of words are terms."""
from collections import Counter

import numpy as np
from scipy.special import xlogy


def _two_counts(corpus_a, corpus_b):
    """The joint vocabulary, in order of first appearance, and the counts of each."""
    a, b = Counter(corpus_a), Counter(corpus_b)
    words = list(dict.fromkeys([*a, *b]))
    return (words, np.array([a[w] for w in words], dtype=float),
            np.array([b[w] for w in words], dtype=float))


def _ranked(words, scores):
    order = np.argsort(-scores, kind="stable")
    return [(words[i], float(scores[i])) for i in order]


def log_likelihood_ratio(corpus_a, corpus_b):
    """Words whose frequency differs between two corpora (Dunning, 1993).

    "Accurate methods for the statistics of surprise and coincidence". For each
    word, the likelihood ratio statistic G² compares one rate for both corpora
    with a rate for each. Unlike the chi-squared test it stays right for rare
    words. Use it to find the words that are typical of one text against another.

    Each corpus is a sequence of words. The result is ``[(word, score)]``, the
    largest first. The score is G² with a sign: positive when the word is
    relatively more frequent in ``corpus_a``, negative when in ``corpus_b``. Above
    10.83 in size, the difference has p < 0.001 for one word tested alone.
    """
    words, a, b = _two_counts(corpus_a, corpus_b)
    if not a.sum() or not b.sum():
        return _ranked(words, np.zeros(len(words)))
    n_a, n_b = a.sum(), b.sum()
    observed = np.array([a, n_a - a, b, n_b - b])
    rate = (a + b) / (n_a + n_b)
    expected = np.array([n_a * rate, n_a * (1 - rate), n_b * rate, n_b * (1 - rate)])
    ratio = np.divide(observed, expected, out=np.ones_like(observed),
                      where=expected > 0)
    g2 = np.maximum(2 * xlogy(observed, ratio).sum(axis=0), 0.0)
    return _ranked(words, np.sign(a / n_a - b / n_b) * g2)


def log_odds_dirichlet(corpus_a, corpus_b, prior=0.01):
    """Log-odds of each word between two corpora, with a prior (Monroe et al., 2008).

    "Fightin' words: lexical feature selection and evaluation for identifying the
    content of political conflict". The difference of the two log-odds of a word,
    with pseudo-counts from a Dirichlet prior, over its standard error. Rare words
    cannot get large scores by chance, and frequent words need a real difference.
    Use it to list the words that separate two groups of texts.

    ``prior`` is the pseudo-count of each word, or ``{word: pseudo-count}``, for
    example the counts of a large background text times a scale. A word that the
    mapping does not name has pseudo-count 0.01. Returns ``[(word, z)]``, the
    largest first: positive z marks ``corpus_a``. The variance is the
    approximation of the paper, ``1 / (y_a + alpha) + 1 / (y_b + alpha)``.
    """
    words, a, b = _two_counts(corpus_a, corpus_b)
    if len(words) < 2:
        return _ranked(words, np.zeros(len(words)))
    if isinstance(prior, dict):
        alpha = np.array([prior.get(w, 0.0) or 0.01 for w in words])
        present = set(words)
        total = alpha.sum() + sum(v for w, v in prior.items() if w not in present)
    else:
        alpha = np.full(len(words), float(prior))
        total = alpha.sum()

    def log_odds(y):
        return np.log(y + alpha) - np.log(y.sum() + total - y - alpha)

    variance = 1 / (a + alpha) + 1 / (b + alpha)
    return _ranked(words, (log_odds(a) - log_odds(b)) / np.sqrt(variance))


def c_value(frequencies):
    """Score multi-word term candidates by C-value (Frantzi et al., 2000).

    "Automatic recognition of multi-word terms: the C-value/NC-value method". A
    candidate scores by its frequency and length, less the mean frequency of the
    longer candidates that contain it, so that a part of a term does not count as
    a term unless it also occurs on its own. Use it to draw the terms of a domain
    from its texts.

    ``frequencies`` is ``{candidate: count}``, a candidate being a tuple of words
    or a string with spaces; the count includes the occurrences inside longer
    candidates. The choice of candidates, such as noun phrases above a minimum
    count, is the caller's. Returns ``{candidate: C-value}``, the largest first. A
    single word scores 0, since the length factor is ``log2`` of the word count.
    """
    words = {c: tuple(c.split()) if isinstance(c, str) else tuple(c)
             for c in frequencies}
    known = {w: c for c, w in words.items()}
    nested = Counter()                      # occurrences inside longer candidates
    containers = Counter()
    scores = {}
    for candidate in sorted(frequencies, key=lambda c: -len(words[c])):
        term = words[candidate]
        frequency = frequencies[candidate]
        inside = (nested[candidate] / containers[candidate]
                  if containers[candidate] else 0.0)
        scores[candidate] = float(np.log2(len(term)) * (frequency - inside))
        parts = {term[i:j] for i in range(len(term))
                 for j in range(i + 1, len(term) + 1) if j - i < len(term)}
        for part in parts & known.keys():
            containers[known[part]] += 1
            nested[known[part]] += frequency - nested[candidate]
    return dict(sorted(scores.items(), key=lambda pair: -pair[1]))


__all__ = ["log_likelihood_ratio", "log_odds_dirichlet", "c_value"]
