"""Transforms of a feature matrix of frames: deltas and utterance normalisation.

Each function takes ``(n_frames, n_features)``, or one column as ``(n_frames,)``.
"""
import numpy as np


def _frames(X):
    X = np.asarray(X, float)
    if len(X) == 0:
        raise ValueError("at least one frame is necessary")
    return X


def delta(X, width=2, order=1):
    """Slope of each feature over time (Furui, 1986, "Speaker-independent isolated
    word recognition using dynamic features of speech spectrum").

    The slope at frame t is the least-squares line through frames
    ``t - width .. t + width``:
    ``sum_n n (x[t+n] - x[t-n]) / (2 sum_n n^2)``. Use it to give a small
    classifier the movement of the spectrum, not only its shape.

    ``order=2`` applies the operator two times (delta-delta); this is the usual
    recogniser form, not a quadratic fit. The first and last frames are
    repeated past the ends, which Furui does not specify.
    """
    X = _frames(X)
    if width < 1 or order < 1:
        raise ValueError("width and order must be at least 1")
    pad = [(width, width)] + [(0, 0)] * (X.ndim - 1)
    n = np.arange(1, width + 1)
    norm = 2.0 * (n ** 2).sum()
    T = len(X)
    for _ in range(order):
        P = np.pad(X, pad, mode="edge")
        X = sum(k * (P[width + k:width + k + T] - P[width - k:width - k + T])
                for k in n) / norm
    return X


def shifted_delta_cepstra(X, d=1, shift=3, blocks=7):
    """Stack ``blocks`` differences taken ahead of each frame (Torres-Carrasquillo
    et al., 2002, "Approaches to language identification using Gaussian mixture
    models and shifted delta cepstral features").

    Block i at frame t is ``x[t + i*shift + d] - x[t + i*shift - d]``. It gives
    each frame a long stretch of context, which helps to tell spoken languages
    apart. The number N of cepstra is the number of columns of ``X``, so the
    paper's 7-1-3-7 setting is seven columns with the defaults.

    Returns ``(n_frames, blocks * n_features)``. The first and last frames are
    repeated past the ends.
    """
    X = _frames(X)
    if X.ndim == 1:
        X = X[:, None]
    if d < 1 or shift < 1 or blocks < 1:
        raise ValueError("d, shift and blocks must be at least 1")
    centre = np.arange(len(X))[:, None] + shift * np.arange(blocks)
    last = len(X) - 1
    out = X[np.clip(centre + d, 0, last)] - X[np.clip(centre - d, 0, last)]
    return out.reshape(len(X), -1)


def cmvn(X, variance=True):
    """Cepstral mean (and variance) normalisation over one utterance.

    Atal (1974, "Effectiveness of linear prediction characteristics of the speech
    wave for automatic speaker identification and verification") subtracts the
    mean of each cepstrum, which removes a fixed channel: a filter adds a
    constant to the cepstrum. ``variance=True`` also divides by the standard
    deviation (Viikki and Laurila, 1998, "Cepstral domain segmental feature
    vector normalization for noise robust speech recognition"), over the whole
    utterance and not over a sliding segment. A constant column becomes zero.
    """
    X = _frames(X)
    out = X - X.mean(axis=0)
    if variance:
        std = X.std(axis=0)
        constant = np.ptp(X, axis=0) == 0
        out = np.where(constant, 0.0, out / np.where(constant, 1.0, std))
    return out


__all__ = ["delta", "shifted_delta_cepstra", "cmvn"]
