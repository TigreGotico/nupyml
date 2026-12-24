"""Cumulative/dynamic AUC at ``t``: can the risk score tell who fails by ``t``"""
import numpy as np
from .aalen_additive_hazards import AalenAdditiveHazards
from .aalen_johansen import AalenJohansen
from .weibull_aft import WeibullAFT
from .brier_score import brier_score
from .integrated_brier_score import integrated_brier_score


def time_dependent_auc(durations, events, risk_scores, t):
    """Cumulative/dynamic AUC at ``t``: can the risk score tell who fails by ``t``
    from who survives past it?

    Cases are subjects who experience the event at or before ``t``; controls are
    those known to survive beyond ``t``. The AUC is the probability a random case
    is ranked riskier than a random control -- a time-resolved discrimination
    measure.

    A row censored before ``t`` is neither. To make up for such rows, each case
    has the weight ``1 / G(T-)``, where ``G`` is the Kaplan-Meier curve of the
    censoring times and ``T`` the time of the case (inverse probability of
    censoring weights, as in ``cumulative_dynamic_auc`` of scikit-survival). An
    event comes before a censoring at the same time. This takes censoring to be
    independent of the risk score.
    """
    t_arr = np.asarray(durations, float)
    e = np.asarray(events, int)
    r = np.asarray(risk_scores, float)
    cases = (t_arr <= t) & (e == 1)
    controls = t_arr > t
    if cases.sum() == 0 or controls.sum() == 0:
        return np.nan
    # G(T-) of each case: a censoring at u leaves the rows still observed after u
    # and those censored at u, not the events at u
    censored = np.unique(t_arr[e == 0])
    stay = [1 - np.sum((t_arr == u) & (e == 0))
            / np.sum((t_arr > u) | ((t_arr == u) & (e == 0))) for u in censored]
    G = np.concatenate([[1.0], np.cumprod(stay)])
    weight = 1 / G[np.searchsorted(censored, t_arr[cases])]
    rc, ro = r[cases], r[controls]
    # P(case risk > control risk), ties count half
    wins = ((rc[:, None] > ro).sum(axis=1) + 0.5 * (rc[:, None] == ro).sum(axis=1))
    return float(weight @ wins / (weight.sum() * len(ro)))


__all__ = ["time_dependent_auc"]
