"""Control charts and change points against brute force and closed forms."""
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from nupyml.changepoint import (bic_speaker_change, binary_segmentation, e_divisive,
                                ewma_chart, shewhart_chart, wild_binary_segmentation)


def test_shewhart_chart():
    x = [10, 11, 9, 10, 25, 10, -6, 10]
    alarms, lower, upper = shewhart_chart(x, mean=10, std=1)
    assert (lower, upper) == (7, 13) and alarms.tolist() == [4, 6]
    # default std: moving ranges 2, 2, 2 give 2 / 1.128
    _, lower, upper = shewhart_chart([1, 3, 1, 3])
    assert upper == pytest.approx(2 + 3 * 2 / 1.128) and lower == pytest.approx(2 - 6 / 1.128)
    # a value on the limit is in control
    assert not len(shewhart_chart([13, 7], mean=10, std=1)[0])
    assert not len(shewhart_chart(np.full(9, 2.0))[0]) and not len(shewhart_chart([])[0])


def test_ewma_chart_matches_the_closed_form():
    x = np.random.RandomState(0).normal(size=60)
    x[30:] += 1.0
    lam = 0.25
    alarms, z, lower, upper = ewma_chart(x, mean=0, std=1, lam=lam)
    for t in range(1, 61):
        weights = lam * (1 - lam) ** np.arange(t)[::-1]
        assert z[t - 1] == pytest.approx(weights @ x[:t])
        # the band is 3 standard deviations of that weighted sum of unit noise
        assert upper[t - 1] == pytest.approx(3 * np.sqrt(np.sum(weights ** 2)))
    np.testing.assert_allclose(lower, -upper)
    assert alarms.tolist() == np.flatnonzero(np.abs(z) > upper).tolist()
    assert (alarms >= 30).any()
    # lam = 1 is the Shewhart chart
    assert ewma_chart(x, 0, 1, lam=1)[0].tolist() == shewhart_chart(x, 0, 1)[0].tolist()
    with pytest.raises(ValueError):
        ewma_chart(x, lam=0)


def brute_force_wbs(x, threshold):
    """Every sub-interval, every split; the contrast is the drop of the squared error."""
    def sse(v):
        return np.sum((v - v.mean()) ** 2)

    def recurse(start, end):
        best, split = 0.0, None
        for s in range(start, end):
            for e in range(s + 2, end + 1):
                for k in range(s + 1, e):
                    drop = sse(x[s:e]) - sse(x[s:k]) - sse(x[k:e])
                    if drop > best + 1e-9:
                        best, split = drop, k
        if split is None or np.sqrt(best) <= threshold:
            return []
        return recurse(start, split) + [split] + recurse(split, end)

    return recurse(0, len(x))


@pytest.mark.parametrize("seed", range(4))
def test_wild_binary_segmentation_matches_brute_force(seed):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=24) + np.repeat([0.0, 4.0, -1.0], [9, 7, 8])
    found = wild_binary_segmentation(x, threshold=3.0, n_intervals=8000, random_state=0)
    assert found == brute_force_wbs(x, 3.0)


def test_wild_binary_segmentation_finds_a_short_bump():
    x = np.random.RandomState(0).normal(scale=0.5, size=600)
    x[290:310] += 1.7
    assert binary_segmentation(x, penalty=30) == []
    found = wild_binary_segmentation(x, random_state=0)
    assert len(found) == 2 and abs(found[0] - 290) <= 2 and abs(found[1] - 310) <= 2
    assert wild_binary_segmentation(np.full(50, 3.3), random_state=0) == []
    assert wild_binary_segmentation([1.0]) == []
    with pytest.raises(ValueError):
        wild_binary_segmentation([1.0, np.nan])


def energy_q(X, Y, alpha):
    def mean_distance(A, B, pairs):
        total = [np.linalg.norm(A[i] - B[j]) ** alpha for i, j in pairs]
        return np.mean(total)

    n, m = len(X), len(Y)
    between = mean_distance(X, Y, [(i, j) for i in range(n) for j in range(m)])
    within_x = mean_distance(X, X, [(i, j) for i in range(n) for j in range(i + 1, n)])
    within_y = mean_distance(Y, Y, [(i, j) for i in range(m) for j in range(i + 1, m)])
    return n * m / (n + m) * (2 * between - within_x - within_y)


@pytest.mark.parametrize("alpha", [1.0, 1.5])
def test_e_divisive_split_matches_exhaustive_search(alpha):
    from nupyml.changepoint.multiple import _energy_split
    X = np.random.RandomState(3).normal(size=(18, 2))
    X[7:12] *= 4
    D = np.linalg.norm(X[:, None] - X[None], axis=-1) ** alpha
    Q, tau = _energy_split(D, 3)
    scores = {(t, k): energy_q(X[:t], X[t:k], alpha)
              for t in range(3, 16) for k in range(t + 3, 19)}
    best = max(scores, key=scores.get)
    assert tau == best[0] and Q == pytest.approx(scores[best])


def test_e_divisive_finds_changes_of_variance_and_mean():
    rng = np.random.RandomState(0)
    x = np.concatenate([rng.normal(0, 1, 80), rng.normal(0, 5, 80), rng.normal(8, 5, 80)])
    found = e_divisive(x, random_state=0, n_permutations=99)
    assert len(found) == 2 and abs(found[0] - 80) <= 5 and abs(found[1] - 160) <= 5
    assert e_divisive(x, max_changes=1, random_state=0, n_permutations=99)[0] in found
    assert e_divisive(rng.normal(size=120), random_state=0, n_permutations=99) == []
    assert e_divisive(np.ones(100), random_state=0, n_permutations=19) == []
    assert e_divisive(x[:40], min_size=30) == []


def test_delta_bic_is_the_likelihood_gain_minus_the_penalty():
    from nupyml.changepoint.multiple import _delta_bic
    X = np.random.RandomState(1).normal(size=(40, 3))
    X[25:] += 2

    def loglik(part):
        cov = np.cov(part.T, bias=True)
        return multivariate_normal(part.mean(0), cov).logpdf(part).sum()

    k, delta = _delta_bic(X, 1.5, 6, 0.0)
    assert k.tolist() == list(range(6, 35))
    penalty = 1.5 * (3 + 6) / 2 * np.log(40)
    expected = [loglik(X[:i]) + loglik(X[i:]) - loglik(X) - penalty for i in k]
    np.testing.assert_allclose(delta, expected)


def test_bic_speaker_change_finds_turns():
    rng = np.random.RandomState(0)
    voices = [(0.0, 1.0), (2.0, 1.0), (2.0, 3.0)]
    X = np.vstack([rng.normal(mean, scale, size=(n, 4))
                   for (mean, scale), n in zip(voices, [260, 180, 220])])
    found = bic_speaker_change(X)
    assert len(found) == 2 and abs(found[0] - 260) <= 4 and abs(found[1] - 440) <= 6
    assert bic_speaker_change(rng.normal(size=(600, 4))) == []
    assert bic_speaker_change(np.ones((300, 2))) == []
    assert bic_speaker_change(X[:5]) == []
    with pytest.raises(ValueError):
        bic_speaker_change(X, min_size=4)


def test_wild_binary_segmentation_needs_the_random_intervals():
    """Changes that cancel over the whole signal: no single split of it stands out."""
    x = np.tile(np.repeat([0.0, 2.0], 20), 15)
    x += np.random.RandomState(0).normal(scale=0.5, size=len(x))
    found = wild_binary_segmentation(x, random_state=0)
    assert len(found) == 29
    np.testing.assert_allclose(found, 20 * np.arange(1, 30), atol=2)


@pytest.mark.parametrize("value", [0.1, -3.7, 1e9 / 3])
def test_a_constant_signal_raises_no_alarm(value):
    """The rounded mean differs from the value, and the band has width 0."""
    for n in (3, 50, 199):
        assert len(shewhart_chart(np.full(n, value))[0]) == 0
        assert len(ewma_chart(np.full(n, value))[0]) == 0


def test_wild_binary_segmentation_with_mostly_equal_neighbours():
    for seed in range(5):
        rng = np.random.RandomState(seed)
        for x in (rng.poisson(0.3, 300), np.round(0.4 * rng.normal(size=300))):
            assert np.median(np.abs(np.diff(x))) == 0
            assert len(wild_binary_segmentation(x, n_intervals=1500, random_state=0)) < 10


@pytest.mark.parametrize("factor,n_changes", [(1.15, 0), (1.45, 1)])
def test_wild_binary_segmentation_default_threshold(factor, n_changes):
    """Alternating +-1 plus a step: sigma = 2 / (0.6745 sqrt 2), and the contrast
    of the step is ``height * sqrt(n) / 2``. The threshold is 1.3 times
    ``sigma sqrt(2 log n)``, between the two factors."""
    n = 100
    unit = 2 / (0.6745 * np.sqrt(2)) * np.sqrt(2 * np.log(n))
    x = (-1.0) ** np.arange(n)
    x[n // 2:] += 2 * factor * unit / np.sqrt(n)
    assert len(wild_binary_segmentation(x, random_state=0)) == n_changes


def test_e_divisive_counts_the_observed_order(monkeypatch):
    """1 of 30 permutations above: p = 2 / 31 is over 0.05, and 1 / 31 is not."""
    from nupyml.changepoint import multiple
    values = iter([1.0, 2.0] + [0.0] * 29)
    monkeypatch.setattr(multiple, "_energy_split", lambda D, size: (next(values), 30))
    assert e_divisive(np.zeros(60), n_permutations=30, random_state=0) == []


def test_e_divisive_warns_when_no_p_value_can_pass():
    x = np.r_[np.zeros(40), np.ones(40) * 9]
    with pytest.warns(UserWarning, match="n_permutations") as caught:
        assert e_divisive(x, n_permutations=10, random_state=0) == []
    assert caught[0].filename == __file__
    assert e_divisive(x, n_permutations=19, random_state=0) == [40]


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_bic_speaker_change_at_any_scale(scale):
    rng = np.random.RandomState(0)
    X = np.r_[rng.normal(size=(200, 4)), rng.normal(size=(200, 4)) * 3] * scale
    found = bic_speaker_change(X)
    assert len(found) == 1 and abs(found[0] - 200) <= 3


def test_bic_speaker_change_with_a_constant_feature():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(200, 2))
    X[100:] += 6
    assert bic_speaker_change(np.c_[X, np.ones(200)]) == [100]


def test_bic_speaker_change_window_and_shortest_side(monkeypatch):
    from nupyml.changepoint import multiple
    X = np.random.RandomState(0).normal(size=(200, 4))
    X[10:] += 8
    assert bic_speaker_change(X) == [10]                 # sides of 2 * 4 frames or more
    seen = []

    def no_change(window, *args):
        seen.append(len(window))
        return np.array([8]), np.array([-1.0])

    monkeypatch.setattr(multiple, "_delta_bic", no_change)
    bic_speaker_change(X[:60], window=20, step=10)
    assert seen == [20, 30, 40, 50, 60]
