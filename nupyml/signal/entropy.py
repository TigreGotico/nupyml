"""Entropy measures of how irregular a signal is."""
import math
from numbers import Integral

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..utils import check_array


def permutation_entropy(x, order=3, delay=1, normalize=False):
    """Permutation entropy of a series, in bits (Bandt and Pompe, 2002).

    C. Bandt and B. Pompe, "Permutation entropy: a natural complexity measure
    for time series", Physical Review Letters 88, 174102, 2002,
    doi:10.1103/PhysRevLett.88.174102.

    Each window of ``order`` values is replaced by its order pattern: the
    positions of the values, from the smallest to the largest. The result is
    the Shannon entropy of the pattern frequencies. Use it as a cheap feature
    of how irregular a sound or sensor series is. It only compares values, so a
    strictly increasing change of scale does not change it.

    Differences from the paper:

    * Of two equal values, the earlier one counts as the smaller. The paper
      neglects ties, or breaks them with small random noise. A series with many
      equal values therefore looks more regular than it is: a constant series
      gives 0.
    * ``delay`` takes the values of a window ``delay`` samples apart. The
      paper uses neighbours, ``delay=1``.

    Parameters
    ----------
    x : array-like of shape (n_samples,)
        Finite values, at least ``(order - 1) * delay + 1`` of them.
    order : int, default 3
        Number of values in a pattern, 2 or more. The paper recommends 3 to 7.
        Estimates are poor unless the series is much longer than ``order!``.
    delay : int, default 1
        Distance in samples between two values of a pattern.
    normalize : bool, default False
        Divide by ``log2(order!)``, which gives a value from 0 to 1. The
        entropy per symbol of the paper is instead the plain result divided by
        ``order - 1``.

    Returns
    -------
    float
        From 0 (one pattern only) to ``log2(order!)`` (all patterns equally
        frequent).
    """
    if not isinstance(order, Integral) or order < 2:
        raise ValueError(f"order must be an integer of 2 or more, got {order!r}")
    if not isinstance(delay, Integral) or delay < 1:
        raise ValueError(f"delay must be a positive integer, got {delay!r}")
    integers = np.asarray(x)
    # float64 cannot order integers above 2**53
    x = integers if integers.dtype.kind in "iu" else check_array(x, ensure_2d=False)
    if x.ndim != 1:
        raise ValueError(f"x must be 1-D, got {x.ndim}-D")
    span = (order - 1) * delay + 1
    if len(x) < span:
        raise ValueError(f"x needs at least {span} samples for order={order} "
                         f"and delay={delay}, got {len(x)}")

    windows = sliding_window_view(x, span)[:, ::delay]
    # a stable sort puts the earlier of two equal values first
    patterns = np.argsort(windows, axis=1, kind="stable")
    counts = np.unique(patterns, axis=0, return_counts=True)[1]
    p = counts / counts.sum()
    entropy = float(-np.sum(p * np.log2(p))) + 0.0      # no negative zero
    if normalize:
        # rounding can put the quotient one step above 1
        entropy = min(entropy / (math.lgamma(order + 1) / math.log(2)), 1.0)
    return entropy
