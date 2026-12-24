"""Scale-invariant signal-to-distortion ratio."""
import numpy as np


def si_sdr(reference, estimate, zero_mean=True):
    """Scale-invariant signal-to-distortion ratio in decibels.

    Le Roux, Wisdom, Erdogan and Hershey, 2019, "SDR - half-baked or well
    done?". It scores a separated or enhanced signal against the clean one, and
    a change of volume of the estimate does not change the score. The estimate
    is split into its projection on the reference and the rest; the result is
    10 log10 of the energy ratio. The paper assumes signals with zero mean;
    ``zero_mean=True`` removes the means first.

    Arrays of shape (..., samples) give one value for each signal. A perfect
    estimate gives inf. A silent reference has no score and raises; a silent
    estimate (0 / 0) gives nan.
    """
    reference = np.asarray(reference, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    if reference.shape != estimate.shape or reference.ndim == 0 \
            or reference.shape[-1] == 0:
        raise ValueError("reference and estimate need the same non-empty shape")
    if zero_mean:
        reference = reference - reference.mean(axis=-1, keepdims=True)
        estimate = estimate - estimate.mean(axis=-1, keepdims=True)
    energy = (reference ** 2).sum(axis=-1, keepdims=True)
    if (energy == 0).any():
        raise ValueError("the reference is silent")
    target = (estimate * reference).sum(axis=-1, keepdims=True) / energy * reference
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = 10 * np.log10((target ** 2).sum(axis=-1)
                              / ((estimate - target) ** 2).sum(axis=-1))
    return float(ratio) if ratio.ndim == 0 else ratio
