"""Regularized APS -- penalise LARGE sets to keep them small (Angelopoulos, 2021)."""
import numpy as np
from .aps import APS


class RAPS(APS):
    """Regularized APS -- penalise LARGE sets to keep them small (Angelopoulos, 2021).

    APS can produce large sets when the tail probabilities are diffuse. RAPS adds
    ``lam * max(0, rank - k_reg)`` to the score of the label of each rank (1 for the
    most likely one), so the set stops growing into the uninformative tail. Same
    coverage guarantee, markedly smaller (more useful) sets on many-class problems.
    ``k_reg`` is the free-inclusion count, ``lam`` the penalty. ``randomized`` has the
    meaning that it has in ``APS``.
    """

    # a model that was saved without this adds up the penalties of all ranks before
    _penalty_per_rank = False

    def __init__(self, estimator, alpha=0.1, k_reg=1, lam=0.1,
                 calibration_fraction=0.3, random_state=None, randomized=True):
        super().__init__(estimator, alpha, calibration_fraction, random_state, randomized)
        self.k_reg = k_reg
        self.lam = lam

    def _penalty(self, n_classes):
        penalty = self.lam * np.maximum(0, np.arange(1, n_classes + 1) - self.k_reg)
        return penalty if self._penalty_per_rank else np.cumsum(penalty)

    def fit(self, X, y):
        self._penalty_per_rank = True
        return super().fit(X, y)


__all__ = ["RAPS"]
