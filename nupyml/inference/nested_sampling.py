"""Nested sampling: compute the Bayesian evidence by shrinking the prior."""
import numpy as np

from ..base import BaseEstimator
from ..utils import check_random_state


class NestedSampling(BaseEstimator):
    """Compute the Bayesian EVIDENCE by shrinking the prior (Skilling, 2004).

    The evidence ``Z = ∫ L(θ) π(θ) dθ`` -- the normalising constant that model
    comparison needs -- is a nightmare integral in high dimensions. Nested sampling
    reparametrises it as a ONE-dimensional integral over the prior mass enclosed above
    each likelihood level. It keeps ``n_live`` points sampled from the prior, repeatedly
    removes the LOWEST-likelihood one (banking its shrinking slice of prior mass as
    evidence) and replaces it with a fresh point of higher likelihood. The accumulated
    slices give ``Z``, and the discarded points, weighted, give posterior samples.
    ``log_likelihood(theta)`` and a box prior.

    The replacement comes from rejection sampling of the prior. After 200 refused
    draws it comes from a random walk that starts at another live point and
    accepts only higher likelihoods, so it is correlated with that point. Live
    points of equal likelihood (a constraint, a step) leave together. The run
    ends with the live points, which share the volume that is left (Ashton et
    al., 2022, arXiv:2205.15570). ``log_evidence_`` is a random estimate: its
    standard deviation is about ``sqrt(H / n_live)`` or more, where ``H`` is the
    information gain from the prior to the posterior in nats.
    """

    def __init__(self, log_likelihood, bounds, n_live=100, max_iter=2000,
                 random_state=None):
        self.log_likelihood = log_likelihood
        self.bounds = bounds
        self.n_live = n_live
        self.max_iter = max_iter
        self.random_state = random_state

    def _walk(self, rng, lo, hi, live, live_ll, threshold):
        """A random walk above ``threshold`` from a live point that is above it."""
        start = rng.choice(np.flatnonzero(live_ll > threshold))
        x, x_ll = live[start], live_ll[start]
        step = live.std(axis=0)
        for _ in range(25):
            cand = x + step * rng.standard_normal(x.shape)
            cand_ll = (self.log_likelihood(cand)
                       if np.all((cand >= lo) & (cand <= hi)) else -np.inf)
            if cand_ll > threshold:
                x, x_ll = cand, cand_ll
                step = step * 1.2
            else:
                step = step * 0.85
        return x, x_ll

    def run(self):
        rng = check_random_state(self.random_state)
        lo, hi = np.asarray(self.bounds[0], float), np.asarray(self.bounds[1], float)
        d = len(np.atleast_1d(lo))
        live = rng.uniform(lo, hi, (self.n_live, d))
        live_ll = np.array([self.log_likelihood(x) for x in live])
        logZ = -np.inf
        samples, weights = [], []
        log_volume = 0.0
        while len(samples) < self.max_iter:
            Lworst = live_ll.min()
            tied = np.flatnonzero(live_ll == Lworst)
            # equal points leave together: each one takes its share of the volume
            # among the points that are still there
            shrink = np.sum(1.0 / (self.n_live - np.arange(len(tied))))
            logwt = (log_volume + np.log(-np.expm1(-shrink)) + Lworst
                     - np.log(len(tied)))
            for worst in tied:
                # replace a worst point with a higher-likelihood draw from the prior
                for _ in range(200):
                    cand = rng.uniform(lo, hi, d)
                    cand_ll = self.log_likelihood(cand)
                    if cand_ll > Lworst:
                        break
                else:
                    if Lworst == live_ll.max():   # a flat top: no point is higher
                        break
                    cand, cand_ll = self._walk(rng, lo, hi, live, live_ll, Lworst)
                logZ = np.logaddexp(logZ, logwt)
                samples.append(live[worst].copy()); weights.append(logwt)
                live[worst], live_ll[worst] = cand, cand_ll
            if live_ll.max() == Lworst:
                break
            log_volume -= shrink
            # stop when the volume that is left cannot add to the evidence
            if live_ll.max() + log_volume < logZ - 8:
                break
        # the live points share the remaining volume
        rest = live_ll + log_volume - np.log(self.n_live)
        logZ = np.logaddexp(logZ, np.logaddexp.reduce(rest))
        samples.extend(live.copy()); weights.extend(rest)
        self.log_evidence_ = logZ
        self.samples_ = np.array(samples)
        w = np.exp(np.array(weights) - logZ)
        self.posterior_weights_ = w / w.sum()
        self.posterior_mean_ = (self.posterior_weights_[:, None]
                                * self.samples_).sum(axis=0)
        return self


__all__ = ["NestedSampling"]
