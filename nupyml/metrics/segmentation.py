"""Errors of a segmentation of a sequence into consecutive parts.

A segmentation is given as one segment label for each unit (sentence, frame):
a boundary is where two neighbours have different labels.
"""
import numpy as np


def _boundary_counts(reference, hypothesis, k):
    """Boundaries between units i and i + k, for both segmentations."""
    reference, hypothesis = np.asarray(reference), np.asarray(hypothesis)
    if reference.ndim != 1 or reference.shape != hypothesis.shape:
        raise ValueError("need two label sequences of the same length")
    boundaries = [np.r_[0, np.cumsum(s[1:] != s[:-1])]
                  for s in (reference, hypothesis)]
    n = len(reference)
    if k is None:
        k = max(1, int(n / (2 * (boundaries[0][-1] + 1)) + 0.5)) if n else 1
    if not 1 <= k < n:
        raise ValueError("the window k must be at least 1 and below the length")
    return [b[k:] - b[:-k] for b in boundaries]


def pk(reference, hypothesis, k=None):
    """Beeferman's P_k segmentation error, from 0 (equal) to 1.

    Beeferman, Berger and Lafferty, 1999, "Statistical models for text
    segmentation". It is the share of unit pairs, k apart, on which the two
    segmentations disagree about "same segment or not". The default k is half
    the mean reference segment length. It can miss near and extra boundaries;
    ``window_diff`` was made to repair this.
    """
    ref, hyp = _boundary_counts(reference, hypothesis, k)
    return float(np.mean((ref == 0) != (hyp == 0)))


def window_diff(reference, hypothesis, k=None):
    """WindowDiff segmentation error, from 0 (equal) to 1.

    Pevzner and Hearst, 2002, "A critique and improvement of an evaluation
    metric for text segmentation". A window of k units slides over the text; an
    error is a window in which the two segmentations have different numbers of
    boundaries. The default k is half the mean reference segment length.
    """
    ref, hyp = _boundary_counts(reference, hypothesis, k)
    return float(np.mean(ref != hyp))
