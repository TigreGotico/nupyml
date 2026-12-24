"""Group-fairness metrics: is the model treating the groups differently?

Every metric here compares the model's behaviour ACROSS the values of a sensitive
attribute (sex, race, age band, ...). They answer different fairness questions,
and they GENUINELY CONFLICT -- you cannot in general satisfy all of them at once
(the impossibility results), so which one matters is a modelling and policy
decision, not a default. Each returns a difference (0 = parity) or a ratio
(1 = parity).

Each metric takes ``pos_label``, the value of the positive label. Each other value
is negative. Without ``pos_label``, the labels must be 0 and 1, or -1 and 1, and
1 is positive. Other values raise ``ValueError``. A ``pos_label`` that is not one
of two or more labels raises ``ValueError``. Data that holds one label only is
accepted: a model can select no row. Each NaN is the same label. A NaN
``pos_label`` raises ``ValueError``.
"""
from decimal import Decimal

import numpy as np


def _groups(sensitive):
    sensitive = np.asarray(sensitive)
    return np.unique(sensitive), sensitive


def _rate(mask):
    return mask.mean() if mask.size else 0.0


def _kind(value):
    # NumPy compares a string with a number, or with bytes, as "not equal"
    return str if isinstance(value, str) else bytes if isinstance(value, bytes) else None


def _positive(pos_label, *labels):
    """One boolean "is positive" array for each array of labels."""
    if isinstance(pos_label, np.ndarray) or np.ndim(pos_label):
        raise ValueError(f"pos_label is one value, not {pos_label!r}")
    if pos_label != pos_label:
        raise ValueError("pos_label must not be NaN")
    arrays = [np.asarray(a) for a in labels]
    # NaN is not equal to NaN, so a set keeps each one: put one object for all
    found = [{np.nan if isinstance(v, (float, np.floating, Decimal)) and v != v else v
              for v in a.ravel().tolist()} for a in arrays]
    values = set().union(*found)
    names = ", ".join(sorted(set(map(repr, values)))[:10])
    if pos_label is None:
        if not (values <= {0, 1} or values <= {-1, 1}):
            raise ValueError(f"the labels are {names}, not 0 and 1 or -1 and 1: "
                             "pass pos_label, the value of the positive label")
        pos_label = 1
    elif any(v and _kind(pos_label) not in map(_kind, v) for v in found):
        raise ValueError(f"pos_label={pos_label!r} is not of the type of "
                         f"the labels {names}")
    elif len(values) > 1 and pos_label not in values:
        raise ValueError(f"pos_label={pos_label!r} is not one of the labels {names}")
    return [a == pos_label for a in arrays]


def selection_rate(y_pred, sensitive, *, pos_label=None):
    """Positive-prediction rate within each group (the raw material of parity)."""
    positive, = _positive(pos_label, y_pred)
    groups, s = _groups(sensitive)
    return {g: _rate(positive[s == g]) for g in groups}


def demographic_parity_difference(y_pred, sensitive, *, pos_label=None):
    """max - min positive-prediction rate across groups.

    DEMOGRAPHIC PARITY asks that the model select each group at the same rate,
    REGARDLESS of the true label. Appropriate when the label itself may be biased
    (e.g. historical arrests) -- but it ignores genuine base-rate differences, so
    it can force equal outcomes where the ground truth differs.
    """
    rates = list(selection_rate(y_pred, sensitive, pos_label=pos_label).values())
    return max(rates) - min(rates)


def disparate_impact_ratio(y_pred, sensitive, *, pos_label=None):
    """min/max selection-rate ratio -- the "80% rule" statistic.

    The legal four-fifths guideline: a ratio below 0.8 is treated as evidence of
    adverse impact. Same idea as demographic parity, expressed as a ratio.
    """
    rates = list(selection_rate(y_pred, sensitive, pos_label=pos_label).values())
    hi = max(rates)
    return (min(rates) / hi) if hi > 0 else 1.0


def _tpr_fpr(true, pred, mask):
    yt, yp = true[mask], pred[mask]
    return _rate(yp[yt]), _rate(yp[~yt])


def equal_opportunity_difference(y_true, y_pred, sensitive, *, pos_label=None):
    """max - min TRUE-POSITIVE rate across groups.

    EQUAL OPPORTUNITY asks that qualified individuals (positive true label) be accepted
    at the same rate in every group -- equal recall. It conditions on the truth,
    so unlike demographic parity it permits base-rate differences.
    """
    true, pred = _positive(pos_label, y_true, y_pred)
    groups, s = _groups(sensitive)
    tprs = [_tpr_fpr(true, pred, s == g)[0] for g in groups]
    return max(tprs) - min(tprs)


def equalized_odds_difference(y_true, y_pred, sensitive, *, pos_label=None):
    """The larger of the TPR gap and the FPR gap across groups.

    EQUALIZED ODDS is the stricter cousin: equal true-positive AND equal
    false-positive rates. It demands the errors themselves be distributed evenly,
    which is why it is the hardest of the three to satisfy alongside calibration.
    """
    true, pred = _positive(pos_label, y_true, y_pred)
    groups, s = _groups(sensitive)
    tprs, fprs = [], []
    for g in groups:
        tpr, fpr = _tpr_fpr(true, pred, s == g)
        tprs.append(tpr)
        fprs.append(fpr)
    return max(max(tprs) - min(tprs), max(fprs) - min(fprs))


def predictive_parity_difference(y_true, y_pred, sensitive, *, pos_label=None):
    """max - min PRECISION across groups.

    PREDICTIVE PARITY asks that a positive prediction mean the same thing in every
    group -- equal precision (positive predictive value). This is the criterion at
    the centre of the COMPAS debate, and it provably clashes with equalized odds
    whenever base rates differ.
    """
    true, pred = _positive(pos_label, y_true, y_pred)
    groups, s = _groups(sensitive)
    precs = [_rate(true[s == g][pred[s == g]]) for g in groups]
    return max(precs) - min(precs)


__all__ = ["selection_rate", "demographic_parity_difference",
           "disparate_impact_ratio", "equal_opportunity_difference",
           "equalized_odds_difference", "predictive_parity_difference"]
