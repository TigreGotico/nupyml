"""Conformal risk control: choose a threshold with a bound on the expected loss."""
import numpy as np


def conformal_risk_control(losses, lambdas, alpha, max_loss=1.0):
    """The smallest parameter whose expected loss on a new item is at most alpha.

    Angelopoulos, Bates, Fisch, Lei and Schuster, 2022, "Conformal risk
    control". It extends conformal prediction from the miscoverage rate to any
    bounded loss that does not rise when the parameter grows, such as the share
    of missed labels at a threshold.

    ``losses[i, j]`` is the loss of calibration item i at ``lambdas[j]``;
    ``lambdas`` rise and each row of ``losses`` must not rise. Returns the first
    lambda with n / (n + 1) * mean loss + max_loss / (n + 1) <= alpha. The
    guarantee is on the expectation, for exchangeable calibration and test
    items. If no lambda passes, the paper takes the largest one; this function
    raises instead, because the bound would then not be shown.
    """
    losses = np.asarray(losses, dtype=float)
    lambdas = np.asarray(lambdas)
    if losses.ndim != 2 or len(losses) == 0 or losses.shape[1] != len(lambdas):
        raise ValueError("losses must have shape (items, len(lambdas))")
    if np.isnan(lambdas).any() or not (lambdas[1:] > lambdas[:-1]).all():
        raise ValueError("lambdas must rise")
    if np.isnan(losses).any() or (losses > max_loss).any():
        raise ValueError("losses must be at most max_loss and not NaN")
    if (np.diff(losses, axis=1) > 1e-12).any():
        raise ValueError("each row of losses must not rise with lambda")
    n = len(losses)
    bound = (losses.sum(axis=0) + max_loss) / (n + 1)
    passing = np.flatnonzero(bound <= alpha + 1e-12)
    if len(passing) == 0:
        raise ValueError(f"no lambda controls the risk at alpha={alpha}; "
                         f"the lowest bound is {bound.min():.4g}")
    return lambdas[passing[0]].item()
