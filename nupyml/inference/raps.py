"""Regularized APS -- penalise LARGE sets to keep them small (Angelopoulos, 2021)."""
import numpy as np
from ..utils import _check_count
from .aps import APS


class RAPS(APS):
    """Regularized APS -- penalise LARGE sets to keep them small (Angelopoulos, 2021).

    APS can produce large sets when the tail probabilities are diffuse. RAPS adds
    ``lam * max(0, rank - k_reg)`` to the score of the label of each rank (1 for the
    most likely one), so the set stops growing into the uninformative tail. Same
    coverage guarantee, markedly smaller (more useful) sets on many-class problems.
    ``k_reg`` is the free-inclusion count, ``lam`` the penalty.

    ``randomized`` and ``allow_empty`` are those of ``APS``: by default the most likely
    label is in every set, so the coverage can be above the target without an upper
    bound. ``allow_empty=True`` is the form with the bound, and some of its sets are
    empty. A second call can give another set for the same row.
    """

    def __init__(self, estimator, alpha=0.1, k_reg=1, lam=0.1,
                 calibration_fraction=0.3, random_state=None, randomized=True,
                 allow_empty=False):
        super().__init__(estimator, alpha, calibration_fraction, random_state, randomized,
                         allow_empty)
        self.k_reg = k_reg
        self.lam = lam

    def fit(self, X, y):
        _check_count(self.k_reg, "k_reg", minimum=0)
        return super().fit(X, y)

    def _penalty(self, n_classes):
        return self.lam * np.maximum(0, np.arange(1, n_classes + 1) - self.k_reg)

    def _sums(self, p):
        if self._first_version:          # it added up the penalties of all ranks before
            return np.cumsum(p + self._penalty(p.shape[1]), axis=1)
        return super()._sums(p)


__all__ = ["RAPS"]
