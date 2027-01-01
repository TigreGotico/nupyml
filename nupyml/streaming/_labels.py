"""Class labels for learners that see one example at a time."""
import numpy as np

from ..utils import check_labels


def stream_classes(labels, n_classes=None):
    """The sorted classes in ``labels``, or 0 to ``n_classes - 1`` when these hold them.

    With ``n_classes=None`` the learner is binary. A fraction is refused: it is a
    probability or a measurement, not the name of a class.
    """
    default = np.arange(n_classes or 2)
    found = np.unique(check_labels(labels))
    if found.dtype.kind == "f" and (found != np.floor(found)).any():
        raise ValueError(f"the labels must be classes, got fractions such as "
                         f"{found[found != np.floor(found)][0]}")
    if set(found.tolist()) <= set(default.tolist()):
        return default
    if n_classes is None and len(found) != 2:
        raise ValueError(f"expected two classes, got {found.tolist()}")
    return found


def class_index(classes, label):
    """Position of ``label`` in ``classes``."""
    index = np.flatnonzero(classes == label)
    if len(index) == 0:
        raise ValueError(f"the label {label!r} is not one of the classes "
                         f"{classes.tolist()}; give all classes to the first "
                         "partial_fit call")
    return int(index[0])


def check_same_classes(classes, given):
    """Refuse classes that differ from those of the first call."""
    if not np.array_equal(classes, given):
        raise ValueError(f"classes={given.tolist()} differs from the "
                         f"classes {classes.tolist()} of the first call")
