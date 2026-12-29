"""Bayesian binning into quantiles (BBQ)."""
import math

import numpy as np
from scipy import special

from ..base import BaseEstimator, check_is_fitted
from ..utils import column_or_1d


def _check_scores(scores):
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("scores must be in [0, 1]")


class BBQCalibration(BaseEstimator):
    """Average many histogram binnings, weighted by their Bayesian score.

    Naeini, Cooper and Hauskrecht, 2015, "Obtaining well calibrated
    probabilities using Bayesian binning". One histogram depends strongly on
    the number of bins; BBQ fits equal-frequency histograms with B from
    N^(1/3) / C to C N^(1/3) bins and averages their outputs, each weighted by
    the BDeu marginal likelihood of the labels (equivalent sample size 2, prior
    of a bin centred on its midpoint). For binary problems; fit it on held-out
    scores in [0, 1].

    Attributes: ``n_bins_`` (the B values), ``weights_`` (they sum to 1),
    ``edges_`` and ``bin_probs_`` (one array for each model).
    """

    _estimator_tags = {"input": "scores"}

    def __init__(self, C=10.0):
        self.C = C

    def fit(self, scores, y):
        scores = column_or_1d(scores).astype(float)
        y = column_or_1d(y)
        n = len(scores)
        if n == 0 or len(y) != n:
            raise ValueError("scores and y need the same length > 0")
        _check_scores(scores)
        if not np.isin(y, (0, 1)).all():
            raise ValueError("y must be 0 or 1")
        root = np.cbrt(n)
        # np.cbrt(27) is 3 or the next float, by processor: 1e-9 absorbs that
        low = max(1, int(root / self.C + 1e-9))
        high = min(n, max(low, math.ceil(self.C * root - 1e-9)))
        self.n_bins_, self.edges_, self.bin_probs_, log_score = [], [], [], []
        for bins in range(low, high + 1):
            cuts = np.unique(np.quantile(scores, np.arange(1, bins) / bins))
            cuts = cuts[(cuts > 0) & (cuts < 1)]
            edges = np.r_[0.0, cuts, 1.0]
            count = len(edges) - 1
            which = np.searchsorted(cuts, scores, side="right")
            total = np.bincount(which, minlength=count).astype(float)
            hits = np.bincount(which, weights=y.astype(float), minlength=count)
            size = 2.0 / count
            alpha = size * (edges[:-1] + edges[1:]) / 2
            beta = size - alpha
            log_score.append(np.sum(
                special.gammaln(size) - special.gammaln(total + size)
                + special.gammaln(hits + alpha) - special.gammaln(alpha)
                + special.gammaln(total - hits + beta) - special.gammaln(beta)))
            self.n_bins_.append(count)
            self.edges_.append(edges)
            self.bin_probs_.append((hits + alpha) / (total + size))
        self.weights_ = special.softmax(log_score)
        return self

    def transform(self, scores):
        check_is_fitted(self, "weights_")
        scores = column_or_1d(scores).astype(float)
        _check_scores(scores)
        out = np.zeros(len(scores))
        for weight, edges, probs in zip(self.weights_, self.edges_,
                                        self.bin_probs_):
            out += weight * probs[np.searchsorted(edges[1:-1], scores,
                                                  side="right")]
        return out


__all__ = ["BBQCalibration"]
