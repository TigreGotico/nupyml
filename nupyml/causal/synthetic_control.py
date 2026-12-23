"""Build a weighted combination of controls that mimics the treated unit"""
import numpy as np
from ..base import BaseEstimator, clone
from ..utils import check_array


def _project_simplex(v):
    """The closest point to ``v`` with no negative entry and a sum of one."""
    u = np.sort(v)[::-1]
    excess = (np.cumsum(u) - 1) / np.arange(1, len(v) + 1)
    return np.maximum(v - excess[u > excess][-1], 0)


class SyntheticControl(BaseEstimator):
    """Build a weighted combination of controls that mimics the treated unit
    (Abadie & Gardeazabal, 2003).

    When there is ONE treated unit (a country, a state) and several controls, no
    single control is a good counterfactual. Synthetic control finds convex
    weights over the controls so their weighted PRE-treatment outcomes track the
    treated unit's; that "synthetic" unit's POST-treatment path is the
    counterfactual, and the gap from the real treated path is the effect. The
    weights are non-negative and sum to one, so the synthetic unit stays an
    interpolation of real units (no extrapolation). ``fit`` on pre-period matrices,
    ``effect`` on the post period.

    The weights are the least-squares optimum on the simplex, found by projected
    gradient with momentum (Beck & Teboulle, 2009), restarted when the loss goes
    up. The step is one over the Lipschitz constant of the gradient, so it
    follows the scale of the data. ``lr``, when given, is an upper limit on the
    step of the mean squared error. The projection is the sort algorithm in Wang
    & Carreira-Perpinan (2013), arXiv:1309.1541.
    """

    def __init__(self, max_iter=5000, lr=None):
        self.max_iter = max_iter
        self.lr = lr

    def fit(self, treated_pre, controls_pre):
        # controls_pre: (T_pre, n_controls); treated_pre: (T_pre,)
        Y = check_array(controls_pre)
        t = np.asarray(treated_pre, float)
        n = Y.shape[1]
        # the weights sum to one, so a shift of each period leaves the errors as
        # they are; without it the level of the series makes the steps tiny
        centre = Y.mean(axis=1)
        Y, t = Y - centre[:, None], t - centre
        step = 1.0 / (np.linalg.norm(Y, 2) ** 2 or 1.0)
        if self.lr is not None:
            step = min(step, self.lr / len(t))
        w = z = np.full(n, 1.0 / n)
        momentum = 1.0
        for _ in range(self.max_iter):                # projected gradient on the simplex
            new = _project_simplex(z - step * (Y.T @ (Y @ z - t)))
            if np.max(np.abs(new - z)) < 1e-12:
                w = new
                break
            if (z - new) @ (new - w) > 0:             # the momentum overshoots
                momentum = 1.0
            following = (1 + np.sqrt(1 + 4 * momentum ** 2)) / 2
            z = new + (momentum - 1) / following * (new - w)
            w, momentum = new, following
        self.weights_ = w
        return self

    def effect(self, treated_post, controls_post):
        synthetic = check_array(controls_post) @ self.weights_
        return np.asarray(treated_post, float) - synthetic


__all__ = ["SyntheticControl"]
