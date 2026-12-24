"""Goodness-of-fit tests for a normal law with unknown mean and variance."""
import numpy as np
from scipy import special

from ..utils import check_random_state
from ._samples import sample


def _standardise(x):
    """Sort and standardise each row."""
    x = np.sort(x, axis=-1)
    return (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, ddof=1,
                                                        keepdims=True)


def anderson_darling(x):
    """Anderson-Darling test that the data come from a normal law.

    Anderson and Darling, 1954, "A test of goodness of fit", with the mean and
    variance estimated from the data. It gives more weight to the tails than
    the Kolmogorov-Smirnov distance. With z the sorted values standardised by
    the sample mean and the standard deviation (n - 1), and F the normal
    distribution function,
    A2 = -n - sum((2i - 1) (ln F(z_i) + ln(1 - F(z_{n+1-i})))) / n.
    Returns ``(A2, p_value)``. The p-value is
    an approximation with the small-sample factor 1 + 0.75/n + 2.25/n^2; it is
    not exact. Its coefficients are those of ``normal_ad`` in statsmodels
    0.15.0 (``ad.test`` of the R package nortest has them too), attributed to D'Agostino and Stephens, 1986, "Goodness-of-fit
    techniques" (the book was not checked). A constant sample gives (nan, nan).
    """
    x = sample(x, minimum=8)
    n = len(x)
    if x.min() == x.max():
        return float("nan"), float("nan")
    z = _standardise(x)
    weights = 2 * np.arange(1, n + 1) - 1
    a2 = float(-n - np.sum(weights * (special.log_ndtr(z)
                                      + special.log_ndtr(-z[::-1]))) / n)
    a = a2 * (1 + 0.75 / n + 2.25 / n ** 2)
    if a >= 0.6:
        log_p = 1.2937 - 5.709 * a + 0.0186 * a ** 2
        p = np.exp(log_p) if a < 153.467 else 0.0
    elif a >= 0.34:
        p = np.exp(0.9177 - 4.279 * a - 1.38 * a ** 2)
    elif a >= 0.2:
        p = 1 - np.exp(-8.318 + 42.796 * a - 59.938 * a ** 2)
    else:
        p = 1 - np.exp(-13.436 + 101.14 * a - 223.73 * a ** 2)
    return a2, float(p)


def _ks_distance(z):
    n = z.shape[-1]
    cdf = special.ndtr(z)
    above = (np.arange(1, n + 1) / n - cdf).max(axis=-1)
    below = (cdf - np.arange(n) / n).max(axis=-1)
    return np.maximum(above, below)


def lilliefors(x, n_resamples=9999, random_state=None):
    """Lilliefors test that the data come from a normal law.

    Lilliefors, 1967, "On the Kolmogorov-Smirnov test for normality with mean
    and variance unknown". The statistic is the Kolmogorov-Smirnov distance to
    the normal law with the sample mean and variance. The usual
    Kolmogorov-Smirnov p-value is wrong then, so the null law is simulated (no
    table of critical values is used): the distance does not depend on the true
    mean and variance.
    The p-value is (1 + hits) / (1 + n_resamples), with Monte Carlo error.
    A constant sample gives (nan, nan).
    """
    x = sample(x, minimum=4)
    if x.min() == x.max():
        return float("nan"), float("nan")
    observed = float(_ks_distance(_standardise(x)))
    rng = check_random_state(random_state)
    hits, left = 0, n_resamples
    while left:
        batch = min(left, max(1, 1_000_000 // len(x)))
        null = _ks_distance(_standardise(rng.standard_normal((batch, len(x)))))
        hits += int((null >= observed).sum())
        left -= batch
    return observed, (1 + hits) / (1 + n_resamples)
