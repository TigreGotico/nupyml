"""Weight initialization: why the starting point decides whether training works.

Initialise every weight to zero and every unit in a layer computes the same
thing, receives the same gradient, and stays identical forever -- the layer has
one effective unit no matter how wide it is. Symmetry must be broken randomly.

But the SCALE of that randomness decides everything. Each layer multiplies the
signal's variance by roughly ``fan_in * var(w)``. If that factor is below 1, the
signal shrinks geometrically with depth until it vanishes; above 1, it explodes.
Gradients suffer the same fate on the way back. This is why deep networks were
considered untrainable before the schemes below.

The fix is to choose ``var(w)`` so the factor is ~1:

* ``xavier_*`` (Glorot) targets ``2 / (fan_in + fan_out)`` -- a compromise
  keeping variance stable in both directions. Derived for symmetric activations
  like tanh.
* ``kaiming_*`` (He) targets ``2 / fan_in``. The extra factor of 2 accounts for
  ReLU zeroing half its inputs and therefore halving the variance. Use this with
  ReLU.

``fan_in`` is the number of inputs feeding a unit; ``fan_out`` the number it
feeds. For a conv layer both include the receptive field, since each output
draws from ``in_channels * kh * kw`` values.
"""
import numpy as np

from ..autograd import Tensor, no_grad
from ..utils import check_random_state


def _fans(shape):
    if len(shape) == 2:
        return shape[0], shape[1]
    receptive = int(np.prod(shape[2:])) if len(shape) > 2 else 1
    return shape[1] * receptive, shape[0] * receptive


def xavier_uniform(shape, rng=None, gain=1.0):
    rng = check_random_state(rng)
    fan_in, fan_out = _fans(shape)
    bound = gain * np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-bound, bound, size=shape)


def xavier_normal(shape, rng=None, gain=1.0):
    rng = check_random_state(rng)
    fan_in, fan_out = _fans(shape)
    std = gain * np.sqrt(2.0 / (fan_in + fan_out))
    return rng.normal(0.0, std, size=shape)


def kaiming_uniform(shape, rng=None):
    rng = check_random_state(rng)
    fan_in, _ = _fans(shape)
    bound = np.sqrt(6.0 / fan_in)
    return rng.uniform(-bound, bound, size=shape)


def kaiming_normal(shape, rng=None):
    rng = check_random_state(rng)
    fan_in, _ = _fans(shape)
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=shape)


def orthogonal(shape, gain=1.0, rng=None):
    """An orthogonal weight matrix: rows (or columns) mutually perpendicular.

    WHY ORTHOGONAL
    --------------
    An orthogonal matrix preserves vector norms -- it rotates and reflects but
    never stretches. So a signal (or a gradient) passing through it keeps its
    magnitude exactly, which is the ideal condition for training deep and
    recurrent networks: neither vanishing nor exploding as it propagates. For an
    RNN unrolled over a long sequence, an orthogonal recurrent matrix is close to
    the only initialisation that keeps gradients alive across many steps.

    Built by taking the QR decomposition of a random matrix -- Q is orthogonal by
    construction. The sign fix-up makes the result deterministic given the seed.

    Saxe, McClelland & Ganguli (2013).
    """
    rng = check_random_state(rng)
    rows, cols = shape[0], int(np.prod(shape[1:]))
    a = rng.normal(size=(rows, cols))
    # QR gives orthonormal columns, so a wide matrix goes in transposed
    q, r = np.linalg.qr(a if rows >= cols else a.T)
    # QR is sign-ambiguous; pin the signs via the diagonal of R so it is stable
    q *= np.sign(np.diag(r))
    if rows < cols:
        q = q.T
    return (gain * q).reshape(shape)


def truncated_normal(shape, std=0.02, rng=None):
    """Normal draws with the tails beyond two sigma resampled away.

    A plain gaussian init occasionally produces a huge outlier weight, which can
    destabilise the first few steps. Truncating at +-2 std removes those tails
    while keeping the bulk gaussian. The ``std=0.02`` default is the transformer
    convention -- small weights, no outliers, which is part of why large models
    train stably from scratch.
    """
    rng = check_random_state(rng)
    out = rng.normal(0.0, std, size=shape)
    # resample anything past two standard deviations until none remain
    while True:
        bad = np.abs(out) > 2 * std
        if not bad.any():
            break
        out[bad] = rng.normal(0.0, std, size=int(bad.sum()))
    return out


def lsuv(layers_weights, forward_fn, X, tol=0.1, max_iter=10, rng=None):
    """Layer-Sequential Unit-Variance init: rescale each layer to unit output.

    THE IDEA
    --------
    Good initialisation aims for activations with unit variance at every layer,
    but the analytic formulas (Xavier, He) assume a specific activation and input
    distribution. LSUV skips the theory and MEASURES: initialise orthogonally,
    then pass a real batch through and, layer by layer, divide each layer's
    weights by the actual standard deviation of its output until that output has
    unit variance. It calibrates to the network and data you actually have rather
    than to an idealised model of them.

    ``layers_weights`` is the list of weight Parameters in forward order.
    ``forward_fn(X)`` runs the network on the batch ``X`` and returns a list with
    the output of each of these layers, before the activation, in the same order::

        def forward_fn(X):
            outputs, h = [], Tensor(X)
            for layer in linear_layers:
                outputs.append(layer(h))
                h = outputs[-1].relu()
            return outputs

    A layer is done when its output variance is within ``tol`` of 1, or after
    ``max_iter`` forward passes. The first weights are drawn again from ``rng``,
    so the old values are lost. The weights change in place. Biases do not change.

    Mishkin & Matas (2015), Algorithm 1.
    """
    rng = check_random_state(rng)
    for w in layers_weights:
        w.data[...] = orthogonal(w.data.shape, rng=rng)
    with no_grad():
        for i, w in enumerate(layers_weights):
            for _ in range(max_iter):
                outputs = forward_fn(X)
                if not isinstance(outputs, (list, tuple)):
                    raise ValueError("forward_fn must return a list with the output of each "
                                     f"layer, not {type(outputs).__name__}")
                if len(outputs) != len(layers_weights):
                    raise ValueError(f"forward_fn returned {len(outputs)} outputs for "
                                     f"{len(layers_weights)} weights")
                output = Tensor._wrap(outputs[i]).data
                variance = np.var(output)
                if not np.isfinite(variance):
                    raise ValueError(f"the output of layer {i} is not finite on this batch")
                if abs(variance - 1.0) < tol:
                    break
                # the variance of a constant output can be a rounding residue
                if variance == 0 or np.ptp(output) == 0:
                    raise ValueError(f"the output of layer {i} is constant on this batch, "
                                     "so no scale gives it unit variance")
                w.data /= np.sqrt(variance)
    return layers_weights


__all__ = ["xavier_uniform", "xavier_normal", "kaiming_uniform", "kaiming_normal",
           "orthogonal", "truncated_normal", "lsuv"]
