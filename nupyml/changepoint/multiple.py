"""Control charts and change-point methods for several or unknown changes.

A change index is the first sample of the new regime, as in ``detectors``.
"""
import warnings

import numpy as np

from ..utils import check_random_state


def _signal(signal):
    x = np.asarray(signal, float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("signal must be a 1-D array of finite values")
    return x


def _in_control(x, mean, std):
    """Defaults of an individuals chart: the mean, and the mean moving range / 1.128."""
    if mean is None:
        mean = x.mean()
    if std is None:
        std = np.abs(np.diff(x)).mean() / 1.128 if len(x) > 1 else 0.0
    return float(mean), float(std)


def _outside(x, mean, half):
    """Indices beyond the limits, with a tolerance for the rounding of ``mean``."""
    return np.flatnonzero(np.abs(x - mean) > half + 1e-12 * np.abs(x).max())


def shewhart_chart(signal, mean=None, std=None, limit=3.0):
    """Shewhart individuals chart: flag samples outside ``mean +- limit * std``.

    Use it to find large, sudden departures; small shifts need
    :func:`ewma_chart` or ``cusum``. Give ``mean`` and ``std`` from data that is
    known to be in control. Without them, the mean is that of the signal and
    ``std`` is the mean moving range divided by 1.128.

    Shewhart, W. A. (1931), "Economic control of quality of manufactured
    product".

    Returns ``(alarms, lower, upper)``: the alarm indices and the two limits.
    """
    x = _signal(signal)
    if not len(x):
        return np.array([], int), np.nan, np.nan
    mean, std = _in_control(x, mean, std)
    lower, upper = mean - limit * std, mean + limit * std
    return _outside(x, mean, limit * std), lower, upper


def ewma_chart(signal, mean=None, std=None, lam=0.2, limit=3.0):
    """EWMA control chart: flag when a weighted average of the past leaves its band.

    ``z[t] = lam * x[t] + (1 - lam) * z[t-1]`` starts at ``mean``. The band has
    the exact time-dependent width
    ``limit * std * sqrt(lam / (2 - lam) * (1 - (1 - lam)**(2 t)))``. Use it to
    find small, lasting shifts of the mean. ``mean`` and ``std`` default as in
    :func:`shewhart_chart`.

    Roberts, S. W. (1959), "Control chart tests based on geometric moving
    averages".

    Returns ``(alarms, z, lower, upper)``, each limit one value per sample.
    """
    x = _signal(signal)
    if not 0 < lam <= 1:
        raise ValueError("lam must be in (0, 1]")
    if not len(x):
        return np.array([], int), x, x, x
    mean, std = _in_control(x, mean, std)
    z = np.empty_like(x)
    previous = mean
    for t, value in enumerate(x):
        z[t] = previous = lam * value + (1 - lam) * previous
    t = np.arange(1, len(x) + 1)
    half = limit * std * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
    return _outside(z, mean, half), z, mean - half, mean + half


def _best_split(cumsum, start, end):
    """Largest absolute CUSUM contrast of ``x[start:end]`` and its split index."""
    k = np.arange(start + 1, end)
    left, right, n = k - start, end - k, end - start
    contrast = np.abs(np.sqrt(right / (n * left)) * (cumsum[k] - cumsum[start])
                      - np.sqrt(left / (n * right)) * (cumsum[end] - cumsum[k]))
    i = int(np.argmax(contrast))
    return contrast[i], int(k[i])


def wild_binary_segmentation(signal, threshold=None, n_intervals=5000, random_state=None):
    """Binary segmentation that searches many random sub-intervals.

    Plain binary segmentation can miss two changes that cancel over a long
    segment. This method also scores random intervals, some of which hold one
    change only, takes the largest CUSUM contrast among those inside the current
    segment (and the segment itself), and recurses while it is above
    ``threshold``. The model is a piecewise constant mean with equal noise. The
    default threshold is ``1.3 * sigma * sqrt(2 log n)``, with ``sigma`` from the
    median absolute difference of neighbours. The paper recommends the constant
    1 and also reports 1.3; the larger one is the default here, because 1 finds
    more false changes in noise. The paper also gives a stop rule by an
    information criterion, which this function does not have. When more than
    half of the neighbours are equal, ``sigma`` comes from their mean square.
    The default is for continuous noise: give a ``threshold`` for counts, whose
    noise grows with their level.

    Fryzlewicz, P. (2014), "Wild binary segmentation for multiple change-point
    detection".

    Returns the sorted change-point indices.
    """
    x = _signal(signal)
    n = len(x)
    if n < 2:
        return []
    if threshold is None:
        steps = np.diff(x)
        # the median is 0 when most neighbours are equal, as for small counts
        sigma = (np.median(np.abs(steps)) / (0.6745 * np.sqrt(2))
                 or np.sqrt(np.mean(steps ** 2) / 2))
        threshold = 1.3 * sigma * np.sqrt(2 * np.log(n))
    rng = check_random_state(random_state)
    ends = rng.randint(0, n + 1, size=(n_intervals, 2))
    ends.sort(axis=1)
    ends = np.unique(ends[ends[:, 1] - ends[:, 0] >= 2], axis=0)
    cumsum = np.concatenate([[0], np.cumsum(x)])
    scored = [_best_split(cumsum, s, e) for s, e in ends]
    contrasts = np.array([c for c, _ in scored])
    splits = np.array([k for _, k in scored], int)
    changes, stack = [], [(0, n)]
    while stack:
        start, end = stack.pop()
        if end - start < 2:
            continue
        best, split = _best_split(cumsum, start, end)
        inside = np.flatnonzero((ends[:, 0] >= start) & (ends[:, 1] <= end))
        if len(inside):
            i = inside[np.argmax(contrasts[inside])]
            if contrasts[i] > best:
                best, split = contrasts[i], int(splits[i])
        # a tolerance, so that rounding noise of a constant signal is no change
        if best > max(threshold, 1e-10 * np.abs(x).max()):
            changes.append(split)
            stack += [(start, split), (split, end)]
    return sorted(changes)


def _energy_split(D, min_size):
    """Largest energy statistic ``Q`` of a segment and its split ``tau``.

    ``D`` holds the pairwise distances of the segment. ``X = [0, tau)`` and
    ``Y = [tau, kappa)`` for every ``kappa`` up to the segment end.
    """
    n = len(D)
    if n < 2 * min_size:
        return -np.inf, None
    P = np.zeros((n + 1, n + 1))
    P[1:, 1:] = D.cumsum(0).cumsum(1)
    tau, kappa = np.triu_indices(n + 1, k=min_size)
    keep = tau >= min_size
    tau, kappa = tau[keep], kappa[keep]
    size_x, size_y = tau, kappa - tau
    within_x = P[tau, tau] / 2
    between = P[tau, kappa] - P[tau, tau]
    within_y = (P[kappa, kappa] - 2 * P[tau, kappa] + P[tau, tau]) / 2
    energy = (2 * between / (size_x * size_y)
              - within_x / (size_x * (size_x - 1) / 2)
              - within_y / (size_y * (size_y - 1) / 2))
    Q = size_x * size_y / (size_x + size_y) * energy
    i = int(np.argmax(Q))
    return Q[i], int(tau[i])


def e_divisive(signal, alpha=1.0, min_size=30, sig_level=0.05, n_permutations=199,
               max_changes=None, random_state=None):
    """E-divisive: find changes in distribution by energy distance.

    It detects any change of the distribution of independent samples, in one or
    more dimensions, not only of the mean. Each step takes the split of one
    segment with the largest energy statistic of the distances
    ``|x - y|**alpha``, and keeps it if a permutation test inside the segments
    gives ``p <= sig_level``. Time and memory grow with the square of the length.
    The p-value counts the observed order too, ``(above + 1) / (R + 1)``, where
    the paper has ``above / (R + 1)``. The defaults ``n_permutations=199`` and
    ``min_size=30`` are those of the R package ``ecp``; the paper uses 499
    permutations.

    Matteson, D. S. and James, N. A. (2014), "A nonparametric approach for
    multiple change point analysis of multivariate data".

    Returns the sorted change-point indices.
    """
    X = np.asarray(signal, float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("signal must hold finite values, one row per sample")
    if not 0 < alpha < 2:
        raise ValueError("alpha must be between 0 and 2")
    if min_size < 2:
        raise ValueError("min_size must be at least 2")
    if not sig_level >= 0:
        raise ValueError(f"sig_level must be 0 or more, got {sig_level!r}")
    if 1 / (n_permutations + 1) > sig_level:
        warnings.warn(f"n_permutations={n_permutations} cannot give a p-value of "
                      f"{sig_level} or less, so no change is reported", stacklevel=2)
        return []
    rng = check_random_state(random_state)
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)) ** alpha

    def best(order, bounds):
        found = (-np.inf, None)
        for start, end in zip(bounds[:-1], bounds[1:]):
            segment = order[start:end]
            Q, tau = _energy_split(D[np.ix_(segment, segment)], min_size)
            if Q > found[0]:
                found = (Q, start + tau)
        return found

    bounds = [0, len(X)]
    while max_changes is None or len(bounds) - 2 < max_changes:
        observed, split = best(np.arange(len(X)), bounds)
        if split is None:
            break
        above = 0
        for _ in range(n_permutations):
            order = np.concatenate([s + rng.permutation(e - s)
                                    for s, e in zip(bounds[:-1], bounds[1:])])
            above += best(order, bounds)[0] >= observed
        if (above + 1) / (n_permutations + 1) > sig_level:
            break
        bounds = sorted(bounds + [split])
    return bounds[1:-1]


def _delta_bic(X, penalty_weight, min_size, reg):
    """``Delta BIC`` of each split of the window ``X``; positive favours two Gaussians."""
    n, d = X.shape
    X = X - X.mean(axis=0)
    variance = X.var(axis=0)
    ridge = reg * np.diag(np.where(variance > 0, variance, 1.0))
    first = np.cumsum(X, axis=0)
    second = np.cumsum(X[:, :, None] * X[:, None, :], axis=0)

    def logdet(sums, squares, count):
        mean = sums / count[:, None]
        cov = squares / count[:, None, None] - mean[:, :, None] * mean[:, None, :]
        return np.linalg.slogdet(cov + ridge)[1]

    k = np.arange(min_size, n - min_size + 1)
    left = first[k - 1], second[k - 1]
    whole = logdet(first[-1:], second[-1:], np.array([n]))[0]
    gain = (n * whole - k * logdet(*left, k)
            - (n - k) * logdet(first[-1] - left[0], second[-1] - left[1], n - k)) / 2
    penalty = penalty_weight * (d + d * (d + 1) / 2) / 2 * np.log(n)
    return k, gain - penalty


def bic_speaker_change(features, penalty_weight=1.0, window=100, step=50,
                       min_size=None, reg=1e-6):
    """Find speaker turns in a sequence of frames by the BIC criterion.

    One full-covariance Gaussian for a window is compared with one Gaussian on
    each side of a split; a positive ``Delta BIC`` marks a change at its best
    split. A window of ``window`` frames grows by ``step`` until it holds a
    change, then a new window starts at the change. ``features`` has one row per
    frame, for example cepstra. ``min_size`` (default ``2 * n_features``) is the
    shortest side of a split. ``reg`` times the variance of a feature in the
    window (``reg`` for a constant feature) is added to that variance.
    ``penalty_weight = 1`` is the criterion itself; larger values give fewer
    changes. With one feature, 1 often reports changes in pure noise; use 2.

    Chen, S. S. and Gopalakrishnan, P. S. (1998), "Speaker, environment and
    channel change detection and clustering via the Bayesian information
    criterion".

    Returns the sorted change-point indices.
    """
    X = np.asarray(features, float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("features must hold finite values, one row per frame")
    if min_size is None:
        min_size = max(2, 2 * X.shape[1])
    if not (min_size > X.shape[1] and step >= 1):
        raise ValueError("min_size must be above n_features and step at least 1")
    if np.isnan(penalty_weight):
        raise ValueError("penalty_weight must be a number, got NaN")
    if not (np.isfinite(reg).all() and np.all(reg >= 0)):
        raise ValueError(f"reg must be a finite number of 0 or more, got {reg!r}")
    changes, start, end = [], 0, max(window, 2 * min_size)
    while start + 2 * min_size <= len(X):
        stop = min(end, len(X))
        k, delta = _delta_bic(X[start:stop], penalty_weight, min_size, reg)
        i = int(np.argmax(delta))
        if delta[i] > 0:
            start += int(k[i])
            changes.append(start)
            end = start + max(window, 2 * min_size)
        elif stop == len(X):
            break
        else:
            end += step
    return changes


__all__ = ["shewhart_chart", "ewma_chart", "wild_binary_segmentation", "e_divisive",
           "bic_speaker_change"]
