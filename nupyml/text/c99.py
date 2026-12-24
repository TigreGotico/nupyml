"""C99: split a document into topics by the local ranks of sentence similarities."""
from collections import Counter

import numpy as np

from ._words import tokenize


def _rank_matrix(similarity, window):
    """Each value as the share of its neighbours in the window that are lower."""
    n = len(similarity)
    half = window // 2
    padded = np.pad(similarity, half, constant_values=np.nan)
    lower = np.zeros_like(similarity)
    examined = np.zeros_like(similarity)
    for di in range(-half, half + 1):
        for dj in range(-half, half + 1):
            if di or dj:
                neighbour = padded[half + di:half + di + n, half + dj:half + dj + n]
                lower += neighbour < similarity          # False outside the matrix
                examined += ~np.isnan(neighbour)
    return np.divide(lower, examined, out=np.zeros_like(lower), where=examined > 0)


def _split(ranks, n_cuts):
    """Divisive clustering: the boundaries in the order made, and each density."""
    n = len(ranks)
    total = np.zeros((n + 1, n + 1))
    total[1:, 1:] = ranks.cumsum(axis=0).cumsum(axis=1)

    def inside(i, j):
        return total[j, j] - total[i, j] - total[j, i] + total[i, i]

    segments = [(0, n)]
    s, area = inside(0, n), n * n
    boundaries, densities = [], [s / area]
    for _ in range(min(n_cuts, n - 1)):
        best = None
        for start, end in sorted(segments):
            cuts = np.arange(start + 1, end)
            if not len(cuts):
                continue
            new_s = s - inside(start, end) + inside(start, cuts) + inside(cuts, end)
            new_area = (area - (end - start) ** 2
                        + (cuts - start) ** 2 + (end - cuts) ** 2)
            gains = new_s / new_area
            k = np.flatnonzero(gains >= gains.max() - 1e-12)[0]   # first of equals
            density = gains[k]
            if best is None or density > best[0] + 1e-12:
                best = density, int(cuts[k]), start, end, new_s[k], int(new_area[k])
        density, cut, start, end, s, area = best
        segments.remove((start, end))
        segments += [(start, cut), (cut, end)]
        boundaries.append(cut)
        densities.append(density)
    return boundaries, np.array(densities)


def _n_boundaries(densities, c):
    """The last split whose smoothed density gain is above the mean plus c deviations."""
    gain = np.diff(densities)
    if len(gain) < 2:
        return 0
    mask = np.array([1, 2, 4, 8, 4, 2, 1]) / 22
    smooth = np.convolve(np.pad(gain, 3, mode="edge"), mask, mode="valid")
    threshold = gain.mean() + c * gain.std()
    above = np.flatnonzero(smooth > smooth.mean() + c * smooth.std())
    if not len(above):
        return 0
    m = int(above[-1]) + 1
    while m and gain[m - 1] <= threshold:       # the smoothing reached past the last
        m -= 1
    return m


def c99(sentences, n_segments=None, window=11, c=1.2, stop_words=(), stemmer=None):
    """The sentences at which a new topic starts (Choi, 2000).

    "Advances in domain independent linear text segmentation". The cosine
    similarity of each pair of sentences is replaced by its rank among the values
    round it, so that only the contrast between neighbours matters. The document is
    then cut, one boundary at a time, where the mean rank inside the segments grows
    most. Use it when topics hold several sentences each; ``text_tiling`` works on
    words and needs no sentences.

    ``sentences`` are texts, or lists of words. Choi removed stop words and
    stemmed: give ``stop_words`` and ``stemmer`` (a function of a word) for the
    language. With ``n_segments=None``, the number of segments is where the gain
    in density, smoothed, is last above its mean plus ``c`` standard deviations;
    the paper does not say how to smooth at the ends, and the end values are
    repeated here. The smoothing spreads a large gain to the next splits, so, as
    an addition to the paper, the count then steps back while the gain of the last
    split, not smoothed, is not above the mean plus ``c`` standard deviations of
    those gains. ``window`` is the odd side of the rank mask. Of equal cuts, the
    first is made.

    The threshold is relative to the gains of the document, so it cannot say that
    there is one topic only: such a document usually gets cuts. From four sentences
    on, when no two sentences share a word, each sentence is a segment of its own.
    Give ``n_segments`` when you know the number.

    Returns the ascending indices of the first sentence of each segment after the
    first.
    """
    stop_words = {w.lower() for w in stop_words}
    bags = []
    for sentence in sentences:
        words = tokenize(sentence) if isinstance(sentence, str) else sentence
        bags.append(Counter(stemmer(w) if stemmer else w
                            for w in words if w not in stop_words))
    n = len(bags)
    if n < 2:
        return []
    vocabulary = {w: j for j, w in enumerate(dict.fromkeys(w for b in bags for w in b))}
    counts = np.zeros((n, len(vocabulary)))
    for i, bag in enumerate(bags):
        for word, count in bag.items():
            counts[i, vocabulary[word]] = count
    norm = np.linalg.norm(counts, axis=1, keepdims=True)
    unit = np.divide(counts, norm, out=np.zeros_like(counts), where=norm > 0)
    boundaries, densities = _split(
        _rank_matrix(unit @ unit.T, window), n if n_segments is None else n_segments - 1)
    m = _n_boundaries(densities, c) if n_segments is None else n_segments - 1
    return sorted(boundaries[:max(m, 0)])


__all__ = ["c99"]
