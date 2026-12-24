"""Choose a threshold so that a risk stays at or below a limit, with high probability.

The risk is the expected value of a loss in [0, 1], such as the share of missed
wake words. ``losses[i, j]`` is the loss of calibration item i at parameter j.
The calibration items must be independent draws from the distribution of the
later data, and the parameter grid must not depend on their losses.

Bates, Angelopoulos, Lei, Malik and Jordan, 2021, "Distribution-free,
risk-controlling prediction sets", gives the upper confidence bounds and the
choice for a loss that falls as the parameter grows. Angelopoulos, Bates,
Candès, Jordan and Lei, 2021, "Learn then test: calibrating predictive
algorithms to achieve risk control", tests each parameter and needs no such
order.
"""
import numpy as np
from scipy import stats
from scipy.special import betaincinv, rel_entr


def _check_losses(losses):
    losses = np.asarray(losses, dtype=float)
    if losses.ndim not in (1, 2) or losses.size == 0:
        raise ValueError("losses must be a non-empty 1-D or 2-D array")
    if not ((losses >= 0) & (losses <= 1)).all():
        raise ValueError("losses must lie in [0, 1] and not be NaN")
    return losses


def _check_level(name, value):
    if not 0 < value < 1:
        raise ValueError(f"{name} must lie strictly between 0 and 1")


def _check_binary(losses):
    if ((losses != 0) & (losses != 1)).any():
        raise ValueError("method='binomial' needs losses that are 0 or 1")


def _hoeffding_bentkus(total, n, risk):
    """P-value of the hypothesis that the true risk is at least ``risk``."""
    low = np.minimum(total / n, risk)
    hoeffding = np.exp(-n * (rel_entr(low, risk) + rel_entr(1 - low, 1 - risk)))
    # the offset removes the round-off of a sum of fractions before the ceiling
    bentkus = np.e * stats.binom.cdf(np.ceil(total - 1e-9), n, risk)
    return np.minimum(1.0, np.minimum(hoeffding, bentkus))


def _largest_risk(plausible, size):
    """Bisect for the largest risk in [0, 1] that the data do not reject.

    ``plausible`` maps an array of risks to booleans that are True up to one
    point and False after it.
    """
    low, high = np.zeros(size), np.ones(size)
    for _ in range(50):
        middle = (low + high) / 2
        keep = plausible(middle)
        low = np.where(keep, middle, low)
        high = np.where(keep, high, middle)
    return high


def risk_upper_bound(losses, delta=0.1, method="wsr"):
    """An upper bound on the risk that holds with probability 1 - delta.

    Bates et al., 2021. ``method`` is one of:

    * ``"wsr"``: the Waudby-Smith and Ramdas betting bound (Proposition 5). It
      is tight when the losses vary little. It reads the items in their order,
      so do not sort them by loss.
    * ``"hb"``: the Hoeffding-Bentkus bound (Theorem 3).
    * ``"hoeffding"``: the simple Hoeffding bound (Theorem 2), the loosest.
    * ``"binomial"``: the exact binomial (Clopper-Pearson) bound, for losses
      that are 0 or 1.

    A 1-D ``losses`` gives a float. A 2-D one gives one bound for each column.
    Each bound holds for its own column, not for all columns at once.
    """
    losses = _check_losses(losses)
    _check_level("delta", delta)
    table = losses[:, None] if losses.ndim == 1 else losses
    n, size = table.shape
    total = table.sum(axis=0)
    if method == "hoeffding":
        bound = np.minimum(1.0, total / n + np.sqrt(np.log(1 / delta) / (2 * n)))
    elif method == "binomial":
        _check_binary(table)
        # the maximum keeps the unused branch defined when every loss is 1
        bound = np.where(total < n, betaincinv(
            total + 1, np.maximum(n - total, 1), 1 - delta), 1.0)
    elif method == "hb":
        bound = _largest_risk(
            lambda risk: _hoeffding_bentkus(total, n, risk) >= delta, size)
    elif method == "wsr":
        count = np.arange(1, n + 1)[:, None]
        mean = (0.5 + np.cumsum(table, axis=0)) / (1 + count)
        variance = (0.25 + np.cumsum((table - mean) ** 2, axis=0)) / (1 + count)
        # the bet on item i uses the variance of the items before it
        previous = np.vstack([np.full(size, 0.25), variance[:-1]])
        bet = np.minimum(1.0, np.sqrt(2 * np.log(1 / delta) / (n * previous)))

        def plausible(risk):
            # a factor of 0 gives a log of -inf, which is the right capital
            with np.errstate(divide="ignore"):
                capital = np.cumsum(np.log1p(-bet * (table - risk)), axis=0)
            return capital.max(axis=0) <= np.log(1 / delta)

        bound = _largest_risk(plausible, size)
    else:
        raise ValueError(f"unknown method: {method!r}")
    return bound[0].item() if losses.ndim == 1 else bound


def risk_p_value(losses, alpha, method="hb"):
    """A p-value for the hypothesis that the risk is above ``alpha``.

    Angelopoulos et al., 2021. A small value is evidence that the risk is at
    most ``alpha``. ``method`` is ``"hb"`` (Hoeffding-Bentkus, Proposition 1),
    ``"hoeffding"``, or ``"binomial"`` (the exact binomial test, for losses
    that are 0 or 1). A 1-D ``losses`` gives a float. A 2-D one gives one
    p-value for each column.
    """
    losses = _check_losses(losses)
    _check_level("alpha", alpha)
    n = len(losses)
    total = losses.sum(axis=0)
    if method == "hb":
        p = _hoeffding_bentkus(total, n, alpha)
    elif method == "hoeffding":
        p = np.exp(-2 * n * np.maximum(alpha - total / n, 0) ** 2)
    elif method == "binomial":
        _check_binary(losses)
        p = stats.binom.cdf(total, n, alpha)
    else:
        raise ValueError(f"unknown method: {method!r}")
    return p.item() if losses.ndim == 1 else p


def rcps_threshold(losses, lambdas, alpha, delta=0.1, method="wsr"):
    """The smallest parameter whose risk is at most alpha, with probability 1 - delta.

    Risk-controlling prediction sets, Bates et al., 2021. Use it when a larger
    parameter never raises the loss of an item, such as a lower detection
    threshold and the loss "missed". ``lambdas`` rise and each row of ``losses``
    must not rise. The result is the first parameter from which every upper
    bound is below ``alpha``; see :func:`risk_upper_bound` for ``method``.
    ``conformal_risk_control`` limits the risk only on average over the
    calibration sets.

    The paper assumes that the largest parameter has a risk of 0. It gives no
    rule for a largest parameter whose bound is not below ``alpha``. This
    function raises in that case.
    """
    losses = _check_losses(losses)
    lambdas = np.asarray(lambdas)
    _check_level("alpha", alpha)
    if losses.ndim != 2 or lambdas.ndim != 1 or losses.shape[1] != len(lambdas):
        raise ValueError("losses must have shape (items, len(lambdas))")
    if not (np.diff(lambdas) > 0).all():
        raise ValueError("lambdas must rise")
    if (np.diff(losses, axis=1) > 1e-12).any():
        raise ValueError("each row of losses must not rise with lambda; "
                         "use learn_then_test for such a loss")
    bound = risk_upper_bound(losses, delta, method)
    passing = np.logical_and.accumulate((bound < alpha)[::-1])[::-1]
    if not passing.any():
        raise ValueError(f"no lambda controls the risk at alpha={alpha}; "
                         f"the bound at the largest lambda is {bound[-1]:.4g}")
    return lambdas[passing.argmax()].item()


def learn_then_test(losses, alpha, delta=0.1, method="hb",
                    correction="bonferroni", starts=None):
    """The columns of ``losses`` whose risk is at most alpha.

    Learn then test, Angelopoulos et al., 2021. With probability 1 - delta, all
    of the returned parameters have a risk of at most ``alpha``, so you can
    choose any of them, also by a second score on the same data. The loss needs
    no order in the parameter.

    ``correction`` controls the family-wise error rate:

    * ``"bonferroni"``: each p-value is compared with delta / number of columns.
    * ``"fixed_sequence"``: from each index in ``starts``, test the columns in
      order and stop at the first one that fails (Algorithm 1). Each start has
      delta / number of starts. The default is one start at column 0. Put the
      columns that are the most likely to pass first, and choose the order and
      the starts without the calibration losses.

    ``method`` is that of :func:`risk_p_value`. The graphical test of the paper
    (Algorithm 2) is not included. Returns a sorted integer array, which is
    empty when no column passes.
    """
    losses = _check_losses(losses)
    _check_level("delta", delta)
    if losses.ndim != 2:
        raise ValueError("losses must have shape (items, parameters)")
    p = risk_p_value(losses, alpha, method)
    if correction == "bonferroni":
        if starts is not None:
            raise ValueError("starts applies only to correction='fixed_sequence'")
        return np.flatnonzero(p <= delta / len(p))
    if correction != "fixed_sequence":
        raise ValueError(f"unknown correction: {correction!r}")
    starts = np.unique([0] if starts is None else starts)
    if (len(starts) == 0 or not np.issubdtype(starts.dtype, np.integer)
            or starts[0] < 0 or starts[-1] >= len(p)):
        raise ValueError("starts must be column indices of losses")
    passes = p <= delta / len(starts)
    rejected = np.zeros(len(p), dtype=bool)
    for start in starts:
        stops = np.flatnonzero(~passes[start:])
        rejected[start:start + stops[0] if len(stops) else len(p)] = True
    return np.flatnonzero(rejected)
