"""Ratings and item response. Stored values: choix 0.5.0, trueskill 0.4.5."""
import math

import numpy as np
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from nupyml import ranking as nr


def _logistic(design, outcome, weight=None):
    model = LogisticRegression(C=np.inf, fit_intercept=False, tol=1e-10,
                               max_iter=10_000)
    return model.fit(design, outcome, sample_weight=weight).coef_[0]


def test_bradley_terry_is_logistic_regression_on_pair_differences():
    wins = np.array([[0, 7, 3, 9], [2, 0, 5, 4], [6, 1, 0, 2], [1, 3, 8, 0]])
    rows, outcome, weight = [], [], []
    for i in range(4):
        for j in range(4):
            if i != j:
                for y, sign in ((1, 1), (0, -1)):
                    rows.append(sign * (np.eye(4)[i] - np.eye(4)[j]))
                    outcome.append(y)
                    weight.append(wins[i, j])
    log_p = _logistic(np.array(rows), outcome, weight)
    expected = np.exp(log_p) / np.exp(log_p).sum()
    assert nr.bradley_terry(wins) == pytest.approx(expected, abs=1e-6)
    assert nr.bradley_terry([[0, 3], [1, 0]]) == pytest.approx([.75, .25])
    with pytest.raises(ValueError):
        nr.bradley_terry([[0, 3], [0, 0]])


def test_plackett_luce_matches_choix():
    rankings = [[0, 1, 2, 3], [1, 0, 3], [2, 3, 0, 1], [0, 2], [3, 1, 0],
                [1, 2, 3, 0]]
    assert nr.plackett_luce(rankings) == pytest.approx(
        [0.20010169, 0.32255319, 0.30624274, 0.17110240], abs=1e-6)
    assert nr.plackett_luce([[0, 1], [0, 1], [1, 0]]) == \
        pytest.approx([2 / 3, 1 / 3])
    with pytest.raises(ValueError):
        nr.plackett_luce([[0, 1], [0, 1]])
    with pytest.raises(ValueError):
        nr.plackett_luce([[0, 0]])


def test_no_items_raise():
    with pytest.raises(ValueError):
        nr.plackett_luce([])
    with pytest.raises(ValueError):
        nr.bradley_terry(np.zeros((0, 0)))


def test_elo():
    a, b = nr.elo_update(1613, 1609, 1.0, k=32)
    expected = 1 / (1 + 10 ** (-4 / 400))
    assert a == pytest.approx(1613 + 32 * (1 - expected))
    assert a + b == pytest.approx(1613 + 1609)
    assert nr.elo_update(1500, 1500, 0.5) == (1500, 1500)


def test_glicko_worked_example():
    # Glickman, "The Glicko system": 1500/200 against three players
    r, rd = nr.glicko_update(1500, 200, [1400, 1550, 1700], [30, 100, 300],
                             [1, 0, 0])
    assert r == pytest.approx(1464.1065, abs=1e-3)
    assert rd == pytest.approx(151.3989, abs=1e-3)
    assert nr.glicko_update(1500, 200, [], [], [], c=63.2) == \
        pytest.approx((1500, math.hypot(200, 63.2)))
    assert nr.glicko_update(1500, 340, [], [], [], c=200)[1] == 350


A = [(29.0, 4.0), (22.0, 6.0)]
B = [(31.0, 3.0), (25.0, 8.0), (18.0, 2.0)]


@pytest.mark.parametrize("score, new_a, new_b", [
    (1, [(31.247749, 3.870882), (27.056216, 5.552424)],
     [(29.735215, 2.946689), (16.011931, 6.902619), (17.437331, 1.985655)]),
    (0, [(28.845245, 3.966417), (21.651886, 5.883712)],
     [(31.087079, 2.986643), (25.618818, 7.721279), (18.038739, 1.997435)]),
    (0.5, [(30.702100, 3.849981), (25.828802, 5.478399)],
     [(30.042246, 2.938006), (18.193814, 6.713111), (17.573922, 1.983107)]),
])
def test_trueskill_matches_the_factor_graph(score, new_a, new_b):
    got_a, got_b = nr.trueskill_update(A, B, score)
    assert np.array(got_a) == pytest.approx(np.array(new_a), abs=1e-4)
    assert np.array(got_b) == pytest.approx(np.array(new_b), abs=1e-4)


def test_trueskill_new_players_draw():
    a, b = nr.trueskill_update([(25, 25 / 3)], [(25, 25 / 3)], 0.5)
    assert a[0] == pytest.approx((25, 6.457519662))
    assert a == b
    with pytest.raises(ValueError):
        nr.trueskill_update([(25, 8)], [(25, 8)], 2)


def test_rasch_is_logistic_regression_on_dummies():
    rng = np.random.default_rng(0)
    ability, difficulty = rng.normal(size=30), rng.normal(size=8)
    x = (rng.random((30, 8)) <
         expit(ability[:, None] - difficulty[None, :])).astype(float)
    x[rng.random(x.shape) < 0.1] = np.nan
    x[0], x[1] = 1, 0
    a, b = nr.rasch(x)
    assert a[0] == np.inf and a[1] == -np.inf
    keep = np.flatnonzero(np.isfinite(a))
    assert np.isfinite(b).all() and b.mean() == pytest.approx(0, abs=1e-9)
    rows, cols = np.nonzero(~np.isnan(x[keep]))
    # one dummy for each person and each item but the last (fixes the origin)
    design = np.hstack([np.eye(len(keep))[rows],
                        -np.eye(8)[cols][:, :7]])
    coef = _logistic(design, x[keep][rows, cols])
    ref_b = np.r_[coef[len(keep):], 0]
    assert b == pytest.approx(ref_b - ref_b.mean(), abs=1e-5)
    assert a[keep] == pytest.approx(coef[:len(keep)] - ref_b.mean(), abs=1e-5)


def test_rasch_edges():
    a, b = nr.rasch([[1, 1], [1, 1]])
    assert (a == np.inf).all() and (b == -np.inf).all()
    with pytest.raises(ValueError):
        nr.rasch([[2, 0]])


@pytest.mark.parametrize("fit", [
    lambda **kw: nr.bradley_terry(
        2 * np.eye(100, k=1) + np.eye(100, k=-1), **kw),
    lambda **kw: nr.plackett_luce(
        [r for i in range(99)
         for r in ([i, i + 1], [i, i + 1], [i + 1, i])], **kw),
], ids=["bradley_terry", "plackett_luce"])
def test_strengths_of_a_long_chain(fit):
    # each player beats the next one two games of three: p[i] = 2 p[i + 1]
    expected = 0.5 ** np.arange(100)
    assert fit() == pytest.approx(expected / expected.sum(), rel=1e-6, abs=0)
    with pytest.warns(RuntimeWarning, match="converge"):
        fit(max_iter=1)


def test_bradley_terry_ignores_the_diagonal():
    wins = np.array([[0, 7, 3], [2, 0, 5], [6, 1, 0]])
    assert nr.bradley_terry(wins + 9 * np.eye(3)) == \
        pytest.approx(nr.bradley_terry(wins))
    with pytest.raises(ValueError):
        nr.bradley_terry([[0, np.inf], [1, 0]])


@pytest.mark.parametrize("responses", [
    # persons 0 and 1 never fail items 0 and 1, which the others miss
    [[1, 0, 1, 1], [0, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
    # two groups with no common item
    [[1, 0, np.nan, np.nan], [0, 1, np.nan, np.nan],
     [np.nan, np.nan, 1, 0], [np.nan, np.nan, 0, 1]],
])
def test_rasch_without_a_finite_estimate_raises(responses):
    with pytest.raises(ValueError, match="no finite estimate"):
        nr.rasch(responses)


def test_trueskill_draw_between_far_players():
    a, b = nr.trueskill_update([(1000, 25 / 3)], [(0, 25 / 3)], 0.5)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert a[0][0] < 1000 and b[0][0] > 0


def test_bradley_terry_where_a_full_newton_step_overshoots():
    wins = np.array([[0, 41.3, 71337293.7, 0, 608.6], [0, 0, 1708, 0, 2447934.3],
                     [2737523.5, 31.8, 0, 7831261.6, 90.9],
                     [2452.8, 0, 0, 121423.5, 7332817], [7772, 0, 2.3, 0, 53863]])
    np.fill_diagonal(wins, 0)
    p = nr.bradley_terry(wins)
    # at the maximum each item wins as often as the model expects
    expected = (wins + wins.T) * (p[:, None] / (p[:, None] + p[None, :]))
    assert expected.sum(axis=1) == pytest.approx(wins.sum(axis=1), rel=1e-6)
