"""Build a weighted combination of controls that mimics the treated unit"""
import numpy as np
from scipy.optimize import nnls
from ..base import BaseEstimator, clone
from ..utils import check_array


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

    The weights are the least-squares optimum on the simplex, whatever the scale
    of each unit. ``max_iter`` limits the steps of the solver; ``lr`` has no
    effect and stays for older code.
    """

    def __init__(self, max_iter=5000, lr=None):
        self.max_iter = max_iter
        self.lr = lr

    def fit(self, treated_pre, controls_pre):
        # controls_pre: (T_pre, n_controls); treated_pre: (T_pre,)
        Y = check_array(controls_pre)
        t = np.asarray(treated_pre, float)
        # With w = s * v, v on the simplex and q the squared error of v, the
        # least-squares problem below is s^2 q + (s - 1)^2. Its minimum over s is
        # q / (1 + q), which grows with q, so v is the optimum on the simplex.
        gap = Y - t[:, None]
        gap = gap / (np.abs(gap).max() or 1.0)
        w, _ = nnls(np.vstack([gap, np.ones(Y.shape[1])]),
                    np.r_[np.zeros(len(t)), 1.0], maxiter=self.max_iter)
        w /= w.sum()
        self.weights_ = w
        return self

    def effect(self, treated_post, controls_post):
        synthetic = check_array(controls_post) @ self.weights_
        return np.asarray(treated_post, float) - synthetic


__all__ = ["SyntheticControl"]
