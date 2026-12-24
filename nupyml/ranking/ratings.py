"""Ratings from comparisons, and the Rasch model of test answers.

Players, teams and models are numbered from 0. A game score is 1 for a win of
the first side, 0.5 for a draw and 0 for a loss.
"""
import math
import warnings

import numpy as np
from scipy import sparse, special
from scipy.sparse.csgraph import connected_components


def _require_connected(wins, message="some group of items never loses to the rest"):
    """Ford's condition: finite strengths exist only if nobody is unbeatable."""
    if len(wins) == 0:
        raise ValueError("no items to rate")
    n, _ = connected_components(sparse.csr_array(wins > 0), directed=True,
                                connection="strong")
    if n > 1:
        raise ValueError(f"no finite estimate: {message}")


def _newton(n, likelihood, max_iter, tol):
    """Strengths that maximise ``likelihood(log_p) -> (value, gradient, information)``.

    Newton steps with step halving. The likelihood does not change when all
    log strengths shift together, so the mean is held at 0.
    """
    theta = np.zeros(n)
    value, gradient, information = likelihood(theta)
    for _ in range(max_iter):
        step = np.linalg.solve(information + 1 / n, gradient)
        size = np.abs(step).max()
        scale = 1.0
        while True:
            trial = theta + scale * step
            new = likelihood(trial)
            if new[0] >= value - 1e-12 * abs(value) or scale < 1e-8:
                break
            scale /= 2
        theta, (value, gradient, information) = trial, new
        if size < tol:
            break
    else:
        warnings.warn(f"no convergence in {max_iter} Newton steps",
                      RuntimeWarning, stacklevel=3)
    return np.exp(theta - special.logsumexp(theta))


def bradley_terry(wins, max_iter=100, tol=1e-9):
    """Strengths of the Bradley-Terry model from a table of wins.

    Bradley and Terry, 1952, "Rank analysis of incomplete block designs"; the
    likelihood is that of Hunter, 2004, "MM algorithms for generalized
    Bradley-Terry models", maximised by Newton steps (his MM steps need
    millions of rounds when the strengths differ much). The model says P(i beats j) = p_i / (p_i + p_j).
    ``wins[i, j]`` is the number of times i beat j (half a win each for a draw).
    Returns the maximum likelihood strengths, which sum to 1.

    Every group of items must have lost at least once to the rest, or the
    estimate does not exist and the function raises. It warns if ``max_iter``
    Newton steps do not bring the largest change of a log strength below
    ``tol``. Memory grows with the square of the number of items.
    """
    wins = np.array(wins, dtype=float)
    if (wins.ndim != 2 or wins.shape[0] != wins.shape[1]
            or not np.isfinite(wins).all() or (wins < 0).any()):
        raise ValueError("wins must be a square table of non-negative counts")
    np.fill_diagonal(wins, 0)
    _require_connected(wins)
    games = wins + wins.T
    total = wins.sum(axis=1)

    def likelihood(theta):
        gap = theta[:, None] - theta[None, :]
        beats = special.expit(gap)
        weight = games * beats * beats.T
        value = (wins * special.log_expit(gap)).sum()
        gradient = total - (games * beats).sum(axis=1)
        return value, gradient, np.diag(weight.sum(axis=1)) - weight

    return _newton(len(wins), likelihood, max_iter, tol)


def plackett_luce(rankings, n_items=None, max_iter=100, tol=1e-9):
    """Strengths of the Plackett-Luce model from rankings.

    Plackett, 1975, "The analysis of permutations", and Luce, 1959, "Individual
    choice behavior"; the likelihood of Hunter, 2004, "MM algorithms for
    generalized Bradley-Terry models", maximised by Newton steps. A ranking is built by
    taking the best remaining item again and again, each with a probability in
    proportion to its strength. ``rankings`` is a list of lists of item numbers,
    best first; a list may hold only some of the items. Returns the maximum
    likelihood strengths, which sum to 1. It raises if they do not exist, and
    warns if ``max_iter`` Newton steps do not bring the largest change of a log
    strength below ``tol``. Memory grows with the square of the number of items.
    """
    rankings = [list(r) for r in rankings]
    if n_items is None:
        n_items = 1 + max((i for r in rankings for i in r), default=-1)
    wins = np.zeros((n_items, n_items))
    for r in rankings:
        if len(set(r)) != len(r) or any(not 0 <= i < n_items for i in r):
            raise ValueError(f"not a ranking of distinct items: {r}")
        for place, item in enumerate(r):
            wins[item, r[place + 1:]] = 1
    _require_connected(wins)
    def likelihood(theta):
        value, gradient = 0.0, np.zeros(n_items)
        information = np.zeros((n_items, n_items))
        for r in rankings:
            if len(r) < 2:
                continue
            x = theta[r]
            pool = np.logaddexp.accumulate(x[::-1])[::-1][:-1]
            # choice[t, k]: probability that the choice at place t takes item k
            choice = np.triu(np.exp(np.minimum(x[None, :] - pool[:, None], 0.0)))
            expected = choice.sum(axis=0)
            value += (x[:-1] - pool).sum()
            gradient[r[:-1]] += 1
            gradient[r] -= expected
            information[np.ix_(r, r)] += np.diag(expected) - choice.T @ choice
        return value, gradient, information

    return _newton(n_items, likelihood, max_iter, tol)


def elo_update(rating_a, rating_b, score_a, k=32.0):
    """Elo's rating update after one game.

    Elo, 1978, "The rating of chessplayers, past and present". The expected
    score of A is 1 / (1 + 10 ** ((rating_b - rating_a) / 400)); A gains
    ``k`` times the difference between its score and the expected one, and B
    loses the same. Returns ``(new_rating_a, new_rating_b)``.
    """
    expected = 1 / (1 + 10 ** ((rating_b - rating_a) / 400))
    change = k * (score_a - expected)
    return rating_a + change, rating_b - change


def glicko_update(rating, deviation, opponent_ratings, opponent_deviations,
                  scores, c=0.0):
    """Glickman's Glicko update of one player after one rating period.

    Glickman, 1999, "Parameter estimation in large dynamic paired comparison
    experiments". It is Elo with an uncertainty: a rating deviation that sets
    how far a result moves the rating. All games of the period use the ratings
    from before the period. ``c`` widens the deviation for the time since the
    last period (at most 350). With no games only that widening happens.
    Returns ``(rating, deviation)``.
    """
    others = np.asarray(opponent_ratings, dtype=float)
    spreads = np.asarray(opponent_deviations, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if not others.shape == spreads.shape == scores.shape:
        raise ValueError("opponents and scores need the same length")
    deviation = min(math.hypot(deviation, c), 350.0)
    if scores.size == 0:
        return float(rating), deviation
    q = math.log(10) / 400
    g = 1 / np.sqrt(1 + 3 * (q * spreads / math.pi) ** 2)
    expected = 1 / (1 + 10 ** (-g * (rating - others) / 400))
    information = q ** 2 * np.sum(g ** 2 * expected * (1 - expected))
    precision = 1 / deviation ** 2 + information
    new_rating = rating + q / precision * np.sum(g * (scores - expected))
    return float(new_rating), float(math.sqrt(1 / precision))


def _truncation(t, margin, draw):
    """Mean and variance corrections v, w of a truncated unit normal."""
    if not draw:
        x = t - margin
        v = math.exp(-x * x / 2 - math.log(math.sqrt(2 * math.pi))
                     - special.log_ndtr(x))
        return v, v * (v + x)
    size = abs(t)
    low, high = -margin - size, margin - size
    # in logarithms: the mass between low and high underflows for far players
    log_mass = special.log_ndtr(high) + math.log1p(
        -math.exp(special.log_ndtr(low) - special.log_ndtr(high)))
    ratio_low, ratio_high = (
        math.exp(-z * z / 2 - math.log(math.sqrt(2 * math.pi)) - log_mass)
        for z in (low, high))
    v = ratio_low - ratio_high
    w = v * v + high * ratio_high - low * ratio_low
    return v if t >= 0 else -v, w


def trueskill_update(team_a, team_b, score_a, beta=25 / 6, tau=25 / 300,
                     draw_probability=0.1):
    """TrueSkill update for one game between two players or two teams.

    Herbrich, Minka and Graepel, 2007, "TrueSkill: a Bayesian skill rating
    system". Each player is a list entry ``(mean, deviation)`` (a new player:
    (25, 25/3)); the team performance is the sum over its players. ``beta`` is
    the noise of one performance, ``tau`` the drift of skill between games and
    ``draw_probability`` sets the draw margin. For two teams the moment matching
    of the paper has a closed form, used here. It does not cover free-for-all
    games or partial play. Returns ``(new_team_a, new_team_b)``.
    """
    if score_a not in (0, 0.5, 1):
        raise ValueError("score_a must be 1, 0.5 or 0")
    for name, value in (("beta", beta), ("tau", tau)):
        if not (np.isfinite(value).all() and np.all(np.asarray(value) >= 0)):
            raise ValueError(f"{name} must be a finite number of 0 or more, got {value!r}")
    a, b = np.array(team_a, dtype=float), np.array(team_b, dtype=float)
    size = len(a) + len(b)
    draw = score_a == 0.5
    if not 0 <= draw_probability < 1:
        raise ValueError(f"draw_probability must be at least 0 and below 1, got {draw_probability!r}")
    if draw and draw_probability == 0:
        raise ValueError("a draw needs draw_probability > 0")
    var_a, var_b = a[:, 1] ** 2 + tau ** 2, b[:, 1] ** 2 + tau ** 2
    total = var_a.sum() + var_b.sum() + size * beta ** 2
    c = math.sqrt(total)
    margin = (special.ndtri((draw_probability + 1) / 2)
              * math.sqrt(size) * beta / c)
    sign = -1 if score_a == 0 else 1
    v, w = _truncation(sign * (a[:, 0].sum() - b[:, 0].sum()) / c, margin, draw)
    new = []
    for players, variance, side in ((a, var_a, sign), (b, var_b, -sign)):
        mean = players[:, 0] + side * variance / c * v
        deviation = np.sqrt(variance * (1 - variance / total * w))
        new.append(list(zip(mean.tolist(), deviation.tolist())))
    return new[0], new[1]


def rasch(responses, max_iter=1000, tol=1e-8):
    """Rasch model: the ability of each person and the difficulty of each item.

    Rasch, 1960, "Probabilistic models for some intelligence and attainment
    tests". P(person p solves item i) = 1 / (1 + exp(b_i - a_p)). Use it to put
    test items (or benchmark examples) and test takers (models) on one scale.
    ``responses`` has shape (persons, items) with 1, 0 or NaN (not asked).
    Returns ``(abilities, difficulties)``; the difficulties of the items with a
    finite estimate have mean 0.

    This is joint maximum likelihood (both sets at once, by alternating Newton
    steps), which spreads the estimates too far when there are few items (by
    about k / (k - 1) for k items). A person or item with all answers right or
    all wrong has no finite estimate: it gets +inf or -inf and is left out of
    the fit. A person or item with no answers gets NaN.

    In the rest, each answer is a game of a person against an item, and Ford's
    condition must hold as in ``bradley_terry``: it fails when the persons and
    items split into two groups with no answer in common, or one group of
    persons never fails the items that the others solve. Then no finite
    estimate exists and the function raises. It warns if ``max_iter`` rounds do
    not reach ``tol``.
    """
    x = np.array(responses, dtype=float)
    if x.ndim != 2 or not (np.isnan(x) | (x == 0) | (x == 1)).all():
        raise ValueError("responses must be a table of 0, 1 and NaN")
    abilities, difficulties = np.full(len(x), np.nan), np.full(x.shape[1], np.nan)
    persons, items = np.arange(len(x)), np.arange(x.shape[1])
    while True:
        table = x[np.ix_(persons, items)]
        asked = ~np.isnan(table)
        right = np.nansum(table, axis=1), np.nansum(table, axis=0)
        count = asked.sum(axis=1), asked.sum(axis=0)
        extreme = [(r == 0) | (r == n) for r, n in zip(right, count)]
        if not (extreme[0].any() or extreme[1].any()):
            break
        for out, keys, mask, r, n, sign in (
                (abilities, persons, extreme[0], right[0], count[0], 1),
                (difficulties, items, extreme[1], right[1], count[1], -1)):
            found = mask & (n > 0)
            out[keys[found]] = sign * np.where(r[found] > 0, np.inf, -np.inf)
        persons, items = persons[~extreme[0]], items[~extreme[1]]
    if len(persons) == 0 or len(items) == 0:
        return abilities, difficulties
    y = np.where(asked, table, 0.0)
    split = len(persons)
    wins = np.zeros((split + len(items),) * 2)
    wins[:split, split:] = y
    wins[split:, :split] = (asked & (table == 0)).T
    _require_connected(wins, "persons and items split into groups in which one "
                             "never fails against the other, or never meet")
    a, b = np.zeros(len(persons)), np.zeros(len(items))
    for _ in range(max_iter):
        p = special.expit(a[:, None] - b[None, :]) * asked
        step_a = np.clip((y - p).sum(axis=1) / (p * (1 - p)).sum(axis=1), -1, 1)
        a = a + step_a
        p = special.expit(a[:, None] - b[None, :]) * asked
        step_b = np.clip((p - y).sum(axis=0) / (p * (1 - p)).sum(axis=0), -1, 1)
        b = b + step_b
        shift = b.mean()
        a, b = a - shift, b - shift
        if max(np.abs(step_a).max(), np.abs(step_b - shift).max()) < tol:
            break
    else:
        warnings.warn(f"no convergence in {max_iter} rounds", RuntimeWarning,
                      stacklevel=2)
    abilities[persons], difficulties[items] = a, b
    return abilities, difficulties
