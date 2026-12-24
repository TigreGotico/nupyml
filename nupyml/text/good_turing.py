"""Simple Good-Turing smoothing (Gale and Sampson, 1995)."""
from collections import Counter

import numpy as np


def good_turing_smoothing(counts):
    """Simple Good-Turing estimate of the unseen mass and of each seen item.

    ``counts`` maps each item to how often it occurred. Returns ``(p0, p)``: the
    probability ``p0`` of all unseen items together, ``n1 / N`` with ``n1`` items
    seen once among ``N`` observations, and a dict of the probability of each seen
    item. ``p0`` and the values of ``p`` sum to 1.

    A count ``r`` becomes ``r* = (r + 1) E[n_(r+1)] / E[n_r]`` (Good, 1953), where
    ``n_r`` items occurred ``r`` times. Small ``r`` take the observed ``n_r`` as the
    expectation. From the first ``r`` where this does not differ significantly from
    a least-squares line through ``log n_r`` against ``log r``, the line replaces it.
    The method expects that line to fall steeper than slope -1, as in word counts. When
    it does not, each count stays as it is, and the seen items share by count.

    When every item occurred once, ``n1 / N`` is 1 and would leave the seen items
    nothing. Then ``n1 = N - 1``, the convention of the Chao-Shen estimator in the R
    package ``entropy``. When all items have one and the same count there is no line,
    and they share the seen mass equally.

    Gale and Sampson, "Good-Turing frequency estimation without tears", Journal of
    Quantitative Linguistics 2, 1995.
    """
    counts = {k: int(v) for k, v in dict(counts).items() if int(v) > 0}
    if not counts:
        return 0.0, {}
    n = Counter(counts.values())
    total = sum(counts.values())
    p0 = min(n[1], total - 1) / total

    r = np.array(sorted(n))
    adjusted = {int(c): float(c) for c in r}
    if len(r) > 1:
        # a gap between counts spreads n_r over the gap: z_r = 2 n_r / (next - previous)
        previous = np.concatenate([[0], r[:-1]])
        following = np.concatenate([r[1:], [2 * r[-1] - previous[-1]]])
        z = 2 * np.array([n[c] for c in adjusted]) / (following - previous)
        slope = np.polyfit(np.log(r), np.log(z), 1)[0]
        # above -1 the line and the observed ratio would raise counts and turn their order
        # round. At -1 the line gives the count itself, so take it from the first count on.
        use_line = slope > -1
        slope = min(slope, -1.0)
        for c in adjusted:
            line = (c + 1) * (1 + 1 / c) ** slope
            if not use_line and n[c + 1]:
                observed = (c + 1) * n[c + 1] / n[c]
                spread = (c + 1) * np.sqrt(n[c + 1] / n[c] ** 2 * (1 + n[c + 1] / n[c]))
                if abs(observed - line) > 1.96 * spread:
                    adjusted[c] = float(observed)
                    continue
            use_line = True
            adjusted[c] = float(line)

    seen = sum(n[c] * adjusted[c] for c in adjusted)
    return p0, {k: (1 - p0) * adjusted[c] / seen for k, c in counts.items()}


__all__ = ["good_turing_smoothing"]
