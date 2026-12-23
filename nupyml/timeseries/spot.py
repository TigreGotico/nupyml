"""SPOT: extreme-value anomaly detection by fitting the tail (peaks-over-threshold)."""
import numpy as np

from ..base import BaseEstimator


class SPOT(BaseEstimator):
    """Flag anomalies by fitting the TAIL, not the whole distribution (Siffer, 2017).

    Setting an anomaly threshold by hand fails when the scale of the data is
    unknown. SPOT (Streaming Peaks-Over-Threshold) uses EXTREME VALUE THEORY: it
    fits a Generalised Pareto Distribution to the PEAKS above an initial high
    quantile, then sets the alarm threshold at the value whose probability of
    exceedance is the chosen risk ``q``. After ``fit`` alone, the false-alarm rate
    is near ``q`` only when the tail fits that distribution and the data do not
    drift.

    ``fit`` calibrates on a first batch. ``update`` takes the stream that follows:
    a value above the threshold is an anomaly and teaches nothing, a new peak
    refits the tail and moves the threshold (Algorithm 2 of Siffer et al., KDD
    2017). The stream teaches only its values below the threshold, so the
    threshold falls and ``update`` flags more than ``q``: about three times ``q``
    on an exponential stream of 100,000 values. ``predict`` only compares with
    the threshold. The tail is fitted by the method of moments, not by the
    maximum likelihood of the paper.
    """

    _estimator_tags = {"input": "series"}

    def __init__(self, q=1e-3, init_quantile=0.95):
        self.q = q
        self.init_quantile = init_quantile

    def fit(self, y):
        y = np.asarray(y, float).ravel()
        self.t_ = np.quantile(y, self.init_quantile)      # peak-selection threshold
        self.peaks_ = y[y > self.t_] - self.t_
        self.n_seen_ = len(y)
        self._set_threshold()
        return self

    def _set_threshold(self):
        gamma, sigma = self._fit_gpd(self.peaks_)
        n, Nt = self.n_seen_, len(self.peaks_)
        # threshold z_q whose exceedance probability equals q (GPD quantile)
        if abs(gamma) > 1e-6:
            self.threshold_ = self.t_ + (sigma / gamma) * ((self.q * n / Nt) ** (-gamma) - 1)
        else:
            self.threshold_ = self.t_ - sigma * np.log(self.q * n / Nt)
        self.gamma_, self.sigma_ = gamma, sigma

    def update(self, y):
        """Flag each new value of the stream, then learn from it."""
        if not hasattr(self, "peaks_"):
            raise ValueError("this model holds no peaks; fit again to use update")
        y = np.asarray(y, float).ravel()
        flags = np.zeros(len(y), int)
        for i, value in enumerate(y):
            if value > self.threshold_:
                flags[i] = 1
                continue
            self.n_seen_ += 1
            if value > self.t_:
                self.peaks_ = np.append(self.peaks_, value - self.t_)
                self._set_threshold()
        return flags

    @staticmethod
    def _fit_gpd(peaks):
        # method-of-moments estimate of the GPD shape and scale
        m, v = peaks.mean(), peaks.var() + 1e-9
        gamma = 0.5 * (1 - m ** 2 / v)
        sigma = 0.5 * m * (m ** 2 / v + 1)
        return gamma, max(sigma, 1e-6)

    def predict(self, y):
        return (np.asarray(y, float) > self.threshold_).astype(int)


__all__ = ["SPOT"]
