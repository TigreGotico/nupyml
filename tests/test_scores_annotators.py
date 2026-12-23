"""Scores for detection, chunks, separation, annotators and segmentation.

Stored values: seqeval 1.2.2, statsmodels 0.15.0, krippendorff 0.9.0 and
sacrebleu 2.6.0.
"""
import tracemalloc

import numpy as np
import pytest
from scipy.optimize import brentq
from sklearn.metrics import det_curve as sk_det, roc_curve as sk_roc

from nupyml import metrics as nm
from nupyml.text import translation_edit_rate


def test_det_curve_counts_at_each_threshold():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 50)
    s = np.round(y + rng.normal(0, 1, 50), 1)
    fpr, fnr, thr = nm.det_curve(y, s)
    assert np.all(np.diff(thr) > 0) and thr[-1] == np.inf
    assert fpr == pytest.approx([(s[y == 0] >= t).mean() for t in thr])
    assert fnr == pytest.approx([(s[y == 1] < t).mean() for t in thr])
    ref_fpr, ref_fnr, ref_thr = sk_det(y, s)
    index = np.searchsorted(thr, ref_thr)
    assert fpr[index] == pytest.approx(ref_fpr)
    assert fnr[index] == pytest.approx(ref_fnr)


def test_equal_error_rate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    s = y + rng.normal(0, 1, 200)
    fpr, tpr, _ = sk_roc(y, s, drop_intermediate=False)
    eer = nm.equal_error_rate(y, s)
    assert eer == pytest.approx(
        brentq(lambda x: 1 - x - np.interp(x, fpr, tpr), 0, 1), abs=0.01)
    assert nm.equal_error_rate([0, 0, 1, 1], [1, 2, 3, 4]) == 0.0
    assert nm.equal_error_rate([1, 1, 0, 0], [1, 2, 3, 4]) == 1.0
    assert nm.equal_error_rate([0, 1, 0, 1], [5, 5, 5, 5]) == 0.5


def test_chunk_f1_matches_seqeval():
    gold = [
        "I-LOC B-LOC S-PER I-PER I-PER O O O B-PER I-LOC B-LOC E-LOC".split(),
        "S-PER S-PER E-LOC B-LOC B-LOC S-PER S-PER E-LOC I-PER I-LOC B-LOC O".split(),
        "E-PER I-LOC S-PER O I-LOC B-LOC I-LOC B-PER O I-LOC O S-PER".split(),
        "O I-PER E-PER E-PER E-PER O O O O B-LOC S-PER B-LOC".split(),
        "I-PER S-PER I-LOC E-PER E-PER E-LOC I-LOC E-LOC E-PER B-LOC E-LOC B-LOC".split(),
        "I-LOC B-LOC B-LOC E-PER E-LOC B-PER S-PER B-LOC I-LOC S-PER E-PER I-PER".split()]
    pred = [
        "I-LOC O S-PER I-PER I-PER O O O E-LOC I-LOC B-LOC E-LOC".split(),
        "E-PER S-PER I-LOC B-LOC B-LOC S-PER S-PER B-LOC I-PER I-LOC B-LOC O".split(),
        "E-PER I-LOC S-PER O B-PER B-LOC I-LOC B-PER E-PER E-PER O S-PER".split(),
        "O S-PER E-PER E-LOC E-PER O O E-PER E-LOC B-LOC E-LOC B-LOC".split(),
        "I-PER E-LOC I-LOC E-PER E-LOC E-PER I-LOC E-LOC I-LOC E-LOC E-LOC B-LOC".split(),
        "I-PER B-LOC B-PER E-PER S-PER B-PER B-PER S-PER I-LOC S-PER E-PER I-PER".split()]
    assert nm.chunk_f1(gold, pred) == pytest.approx(
        (0.6296296296296297, 0.6415094339622641, 0.6355140186915889))


@pytest.mark.parametrize("tags", [
    "I-PER I-PER O B-PER",      # IOB1: B only between two chunks
    "B-PER I-PER O B-PER",      # IOB2
    "B-PER E-PER O S-PER",      # IOBES
])
def test_chunk_f1_reads_each_scheme(tags):
    gold = "B-PER I-PER O B-PER".split()
    assert nm.chunk_f1(gold, tags.split()) == (1.0, 1.0, 1.0)


def test_chunk_f1_edges():
    assert nm.chunk_f1(["B-A", "B-A"], ["B-A", "I-A"]) == (0.0, 0.0, 0.0)
    assert nm.chunk_f1([], []) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        nm.chunk_f1(["O"], ["O", "O"])
    with pytest.raises(ValueError):
        nm.chunk_f1(["X-A"], ["O"])


def test_si_sdr_is_a_projection():
    rng = np.random.default_rng(0)
    ref, noise = rng.normal(size=(2, 500))
    est = 0.7 * ref + 0.2 * noise + 3.0
    a, b = ref - ref.mean(), est - est.mean()
    coef = np.linalg.lstsq(a[:, None], b, rcond=None)[0]
    target = a * coef
    expected = 10 * np.log10((target @ target) / ((b - target) @ (b - target)))
    assert nm.si_sdr(ref, est) == pytest.approx(expected)
    assert nm.si_sdr(ref, 10 * est) == pytest.approx(expected)
    assert nm.si_sdr(ref, est, zero_mean=False) < expected - 10
    assert nm.si_sdr(np.stack([ref, ref]), np.stack([est, est])) == \
        pytest.approx([expected, expected])
    assert nm.si_sdr(ref, ref) > 250
    with pytest.raises(ValueError):
        nm.si_sdr(np.ones(5), np.arange(5.0))


def test_fleiss_kappa_worked_example():
    # the table of Fleiss (1971) as reprinted in the usual worked example
    table = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6],
             [0, 3, 9, 2, 0], [2, 2, 8, 1, 1], [7, 7, 0, 0, 0],
             [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0],
             [0, 2, 2, 3, 7]]
    assert nm.fleiss_kappa(table) == pytest.approx(0.20993070442195522)
    assert nm.fleiss_kappa([[3, 0], [3, 0]]) == 1.0
    with pytest.raises(ValueError):
        nm.fleiss_kappa([[3, 0], [2, 0]])


@pytest.mark.parametrize("level, expected", [
    ("nominal", 0.743421052631579), ("ordinal", 0.8153875037548814),
    ("interval", 0.8491071428571428), ("ratio", 0.7974027747116121)])
def test_krippendorff_alpha(level, expected):
    n = np.nan
    ratings = [[1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n],
               [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3],
               [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n],
               [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n]]
    assert nm.krippendorff_alpha(ratings, level) == pytest.approx(expected)
    assert np.isnan(nm.krippendorff_alpha([[1, 1], [1, 1]], level))


@pytest.mark.parametrize("k", [None, 1, 3, 7])
def test_pk_and_window_diff_by_counting(k):
    rng = np.random.default_rng(3)
    ref, hyp = (np.cumsum(rng.random(40) < p) for p in (0.2, 0.3))
    size = k or max(1, int(40 / (2 * len(set(ref))) + 0.5))
    cuts = [[s[i] != s[i + 1] for i in range(39)] for s in (ref, hyp)]
    windows = [(sum(cuts[0][i:i + size]), sum(cuts[1][i:i + size]))
               for i in range(40 - size)]
    assert nm.window_diff(ref, hyp, k) == pytest.approx(
        np.mean([a != b for a, b in windows]))
    assert nm.pk(ref, hyp, k) == pytest.approx(
        np.mean([(a == 0) != (b == 0) for a, b in windows]))


def test_segmentation_edges():
    assert nm.window_diff([0, 0, 1, 1], [5, 5, 9, 9]) == 0.0
    with pytest.raises(ValueError):
        nm.pk([0, 1], [0, 1], k=2)


@pytest.mark.parametrize("reference, hypothesis, percent", [
    # the example of Snover et al. (2006): one shift and three edits, 13 words
    ("SAUDI ARABIA denied THIS WEEK information published in the AMERICAN "
     "new york times",
     "THIS WEEK THE SAUDIS denied information published in the new york times",
     400 / 13),
    ("a b c d e f g", "d e f a b c g", 14.285714285714285),
    ("the cat sat on the mat", "on the mat the cat sat", 16.666666666666664),
    ("one two three four", "one three two four five", 50.0),
])
def test_translation_edit_rate(reference, hypothesis, percent):
    assert 100 * translation_edit_rate(reference, hypothesis) == \
        pytest.approx(percent)


def test_translation_edit_rate_edges():
    assert translation_edit_rate("a b", "") == 1.0
    assert translation_edit_rate("", "") == 0.0
    assert translation_edit_rate("", "a") == 1.0
    assert translation_edit_rate(["a", "b"], ["a", "b"]) == 0.0


def _alpha_by_pairs(ratings, distance):
    """Krippendorff's alpha from every ordered pair of ratings."""
    units = [u[~np.isnan(u)] for u in np.array(ratings, float).T]
    units = [u for u in units if len(u) >= 2]
    pooled = np.concatenate(units)
    observed = sum(distance(u[:, None], u).sum() / (len(u) - 1) for u in units)
    expected = distance(pooled[:, None], pooled).sum()
    return 1 - (len(pooled) - 1) * observed / expected


@pytest.mark.parametrize("level, distance", [
    ("nominal", lambda a, b: (a != b).astype(float)),
    ("interval", lambda a, b: (a - b) ** 2),
    ("ratio", lambda a, b: ((a - b) / (a + b)) ** 2)])
def test_krippendorff_is_the_pairwise_definition(level, distance):
    rng = np.random.default_rng(0)
    ratings = rng.integers(1, 9, (5, 700)) + rng.integers(0, 2, (5, 700)) / 2
    ratings[rng.random(ratings.shape) < 0.3] = np.nan
    assert nm.krippendorff_alpha(ratings, level) == \
        pytest.approx(_alpha_by_pairs(ratings, distance))


@pytest.mark.parametrize("level", ["interval", "ratio"])
def test_krippendorff_needs_no_table_of_all_value_pairs(level):
    # 4000 different values: one table of all their pairs is 128 MB
    ratings = np.arange(1.0, 4001.0).reshape(2, -1)
    tracemalloc.start()
    nm.krippendorff_alpha(ratings, level)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 40e6


def test_translation_edit_rate_shift_rules():
    # one move of "a b c"; single words need three moves
    assert translation_edit_rate("d e f a b c g", "a b c d e f g",
                                 max_shift_words=1) == pytest.approx(3 / 7)
    with pytest.raises(ValueError, match="max_words"):
        translation_edit_rate("a " * 101, "a")
    assert translation_edit_rate("a " * 101, "a " * 101, max_words=200) == 0.0


@pytest.mark.parametrize("call", [
    lambda: nm.equal_error_rate([0, 1], [np.nan, 1.0]),
    lambda: nm.fleiss_kappa([[4, -1], [1, 2]]),
])
def test_scores_refuse_bad_values(call):
    with pytest.raises(ValueError):
        call()


def test_translation_edit_rate_moves_only_blocks_of_the_reference():
    # moving a block that is not in the reference would give 3 / 5
    assert translation_edit_rate("b c a b a", "a b x x c") == pytest.approx(4 / 5)
