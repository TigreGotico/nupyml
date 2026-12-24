"""Multi-objective by DECOMPOSITION into scalar subproblems (Zhang & Li, 2007)."""
from itertools import combinations
from math import comb

import numpy as np
from ..base import BaseEstimator
from ..utils import _check_count, check_random_state


class MOEAD(BaseEstimator):
    """Multi-objective by DECOMPOSITION into scalar subproblems (Zhang & Li, 2007).

    NSGA-II ranks the whole population by dominance. MOEA/D takes a different route:
    spread ``n`` weight vectors over the objective space, turning the problem into
    ``n`` SCALAR subproblems (here via the Tchebycheff aggregation), and evolve them
    together -- each subproblem improved using solutions from its NEIGHBOURS in
    weight space. Because neighbouring weights have similar optima, information
    shares cheaply, and the population sweeps out the Pareto front. ``objectives``
    returns a vector to be minimised. The mutation step is a tenth of the range in
    ``bounds``.

    TWO GOALS OR MORE
    -----------------
    Two goals get ``pop_size`` evenly spaced weights. For ``m >= 3`` goals the weights
    are the points of a regular grid on the simplex: all vectors of ``m`` multiples of
    ``1/H`` with sum 1. There are ``C(H + m - 1, m - 1)`` of them, so the population is
    the largest such grid with at most ``pop_size`` points: 45 of 50 for three goals.
    ``pop_size`` must be at least ``m``.
    """

    def __init__(self, objectives, n_var, bounds, pop_size=50, generations=100,
                 n_neighbors=10, F=0.5, random_state=None):
        self.objectives = objectives
        self.n_var = n_var
        self.bounds = bounds
        self.pop_size = pop_size
        self.generations = generations
        self.n_neighbors = n_neighbors
        self.F = F
        self.random_state = random_state

    def fit(self):
        if self.n_neighbors is not None:
            _check_count(self.n_neighbors, "n_neighbors")
        rng = check_random_state(self.random_state)
        lo, hi = self.bounds
        step = 0.1 * np.broadcast_to(np.subtract(hi, lo), self.n_var)   # mutation
        pop = rng.uniform(lo, hi, (self.pop_size, self.n_var))
        F = np.array([self.objectives(x) for x in pop])
        if F.ndim == 2 and F.shape[1] > 2:
            W = _simplex_grid(F.shape[1], self.pop_size)
            pop, F = pop[:len(W)], F[:len(W)]
            distance = np.linalg.norm(W[:, None] - W[None], axis=2)
        else:
            w = np.linspace(0, 1, self.pop_size)
            W = np.column_stack([w, 1 - w])
            distance = np.abs(w[:, None] - w[None, :])
        W = W + 1e-6
        B = np.argsort(distance, axis=1)[:, :self.n_neighbors]
        z = F.min(axis=0)                                # ideal point
        for _ in range(self.generations):
            for i in range(len(pop)):
                a, b, c = pop[rng.choice(B[i], 3, replace=True)]
                trial = a + self.F * (b - c)                 # DE-style offspring
                mut = rng.rand(self.n_var) < 1.0 / self.n_var
                trial[mut] += step[mut] * rng.randn(mut.sum())  # exploration mutation
                trial = np.clip(trial, lo, hi)
                ft = self.objectives(trial)
                z = np.minimum(z, ft)
                for j in B[i]:                            # update neighbours it improves
                    g_new = np.max(W[j] * np.abs(ft - z))       # Tchebycheff
                    g_old = np.max(W[j] * np.abs(F[j] - z))
                    if g_new <= g_old:
                        pop[j] = trial; F[j] = ft
        self.solutions_ = pop
        self.objectives_ = F
        return self


def _simplex_grid(m, limit):
    """The largest grid of weight vectors for ``m`` goals with at most ``limit`` points."""
    if limit < m:
        raise ValueError(f"pop_size={limit} is too small for {m} goals: use at least {m}")
    H = 1
    while comb(H + m, m - 1) <= limit:
        H += 1
    # m - 1 bars among H + m - 1 places cut H units into m parts
    bars = np.array(list(combinations(range(H + m - 1), m - 1)))
    edges = np.column_stack([np.full(len(bars), -1), bars, np.full(len(bars), H + m - 1)])
    return (np.diff(edges, axis=1) - 1) / H


__all__ = ["MOEAD"]
