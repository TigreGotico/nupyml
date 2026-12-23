"""Detection error trade-off curve and equal error rate."""
import numpy as np


def det_curve(y_true, y_score):
    """Miss rate against false-alarm rate, at every threshold.

    Martin, Doddington, Kamm, Ordowski and Przybocki, 1997, "The DET curve in
    assessment of detection task performance". It shows the two error types of a
    detector, for example in speaker verification. The larger of the two labels
    is the positive class, and a score at or above the threshold is a detection.
    Returns ``(fpr, fnr, thresholds)`` with rising thresholds; the last one is
    infinite (nothing detected). Plot on normal-deviate axes,
    ``scipy.stats.norm.ppf`` of both rates, to get the DET plot of the paper.
    """
    from . import roc_curve
    if np.isnan(np.asarray(y_score, dtype=float)).any():
        raise ValueError("y_score contains NaN")
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    return fpr[::-1], 1 - tpr[::-1], thresholds[::-1]


def equal_error_rate(y_true, y_score):
    """The error rate at which false alarms and misses are equally frequent.

    Used to summarise a DET curve in one number; see Martin et al., 1997, "The
    DET curve in assessment of detection task performance". The rates move in
    steps, so the value is found by linear interpolation between the two
    operating points around the crossing (not on the ROC convex hull).
    """
    fpr, fnr, _ = det_curve(y_true, y_score)
    gap = (fpr - fnr)[::-1]  # rises from -1 to 1
    rate = fpr[::-1]
    i = int(np.argmax(gap >= 0))
    share = -gap[i - 1] / (gap[i] - gap[i - 1])
    return float(rate[i - 1] + share * (rate[i] - rate[i - 1]))
