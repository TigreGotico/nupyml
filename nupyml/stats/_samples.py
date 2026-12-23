"""Input checks shared by the hypothesis tests."""
import numpy as np


def sample(x, name="x", minimum=1):
    """A 1-D float array with at least ``minimum`` values and no NaN."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < minimum:
        raise ValueError(f"{name} must be 1-D with at least {minimum} values")
    if np.isnan(x).any():
        raise ValueError(f"{name} contains NaN")
    return x


def check_alternative(alternative):
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError(f"unknown alternative: {alternative!r}")


def two_sided(lower, upper, alternative):
    """p-value from the two tail probabilities P(T <= t) and P(T >= t)."""
    if alternative == "less":
        return float(min(1.0, lower))
    if alternative == "greater":
        return float(min(1.0, upper))
    check_alternative(alternative)
    return float(min(1.0, 2 * min(lower, upper)))
