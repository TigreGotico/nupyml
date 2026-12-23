"""Differentiable functions built on the Tensor primitives.

These could all be written in terms of ``+``, ``*`` and friends and let the
tape figure out the gradient. They are hand-written instead for two reasons
that recur throughout numerical computing:

*Numerical stability.* ``softmax`` written naively overflows on inputs a
human would call unremarkable. Composing stable pieces does not automatically
give a stable whole.

*Efficiency.* A convolution expressed as a Python loop over pixels would
record thousands of tiny graph nodes. Reshaping it into one matmul records
one, and hands the arithmetic to BLAS.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.sparse import csr_array

from ..utils import check_random_state
from .tensor import Tensor


def softmax(x, axis=-1):
    """Turn arbitrary scores into a probability distribution.

    WHY THE SHIFT
    -------------
    The definition is ``exp(x_i) / sum_j exp(x_j)``. Computed literally, a score
    of 1000 overflows to ``inf`` and the result is ``nan`` -- and 1000 is not an
    exotic logit.

    Subtracting the row maximum first fixes it exactly, with no approximation.
    Multiply numerator and denominator by ``exp(-max)``::

        exp(x_i - max) / sum_j exp(x_j - max)

    Identical value, but now the largest exponent is ``exp(0) == 1``, so nothing
    can overflow, and underflow to zero only happens for terms that were
    negligible anyway. This shift-invariance is a property of softmax itself:
    adding a constant to every score changes nothing.

    THE GRADIENT
    ------------
    The true Jacobian is dense -- every output depends on every input, since
    they share a denominator::

        ds_i/dx_j = s_i * (delta_ij - s_j)

    Materialising that per row would cost O(k^2). But the VJP collapses to::

        dL/dx = s * (g - sum(g * s))

    which is O(k). The subtracted term is the "competition" between classes:
    pushing one probability up necessarily pushes the others down.
    """
    x = Tensor._wrap(x)
    shifted = x.data - x.data.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    out_data = e / e.sum(axis=axis, keepdims=True)
    def backward(g):
        if x.requires_grad:
            # dL/dx = s * (g - sum(g*s))
            dot = (g * out_data).sum(axis=axis, keepdims=True)
            x._accumulate(out_data * (g - dot))
    return Tensor._make(out_data, (x,), backward, "softmax", {"axis": axis})


def log_softmax(x, axis=-1):
    """``log(softmax(x))``, computed as one stable operation.

    Never as ``softmax(x).log()``. Softmax outputs underflow to exactly 0.0 for
    confidently-wrong classes, and ``log(0)`` is ``-inf``, which poisons the
    loss and every gradient downstream. Keeping it in log space avoids ever
    forming the small number: the log of a sum of exponentials is evaluated
    directly, so a tiny probability becomes a large negative number -- which is
    perfectly representable -- instead of zero.

    The gradient is also strikingly simpler than softmax's::

        dL/dx = g - softmax(x) * sum(g)

    This is why cross-entropy is implemented as log_softmax followed by a
    lookup: the notorious ``p - y`` gradient of the pair falls out of that
    expression, and neither stage ever handles a raw probability.
    """
    x = Tensor._wrap(x)
    shifted = x.data - x.data.max(axis=axis, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
    out_data = shifted - logsumexp
    s = np.exp(out_data)
    def backward(g):
        if x.requires_grad:
            x._accumulate(g - s * g.sum(axis=axis, keepdims=True))
    return Tensor._make(out_data, (x,), backward, "log_softmax", {"axis": axis})


def _root(square):
    """The root of a sum of squares, but 1 where the sum is 0.

    A length is a divisor. The slope of the root at 0 is infinite, and the zero in the
    numerator turns it into NaN in the backward pass. The 1 changes no result: a vector
    of zeros divided by any length is 0.
    """
    square = Tensor._wrap(square)
    return Tensor.where(square > 0, square, 1.0) ** 0.5


def _power(x, exponent):
    """``x ** exponent`` for x >= 0, with a slope of 0 where x is 0 and the exponent below 1.

    The true slope there is infinite, and becomes NaN in the backward pass. A focusing
    factor ``(1 - p) ** gamma`` reaches 0 when p rounds to 1. A subnormal x counts as 0,
    because its slope can be larger than the largest float.
    """
    if not 0 < exponent < 1:
        return x ** exponent
    positive = x >= np.finfo(x.dtype).tiny
    return Tensor.where(positive, x, 1.0) ** exponent * positive


def normalize(x, axis=-1, eps=1e-12):
    """``x / (length + eps)``: each vector along ``axis`` gets the length 1.

    A vector of zeros has no direction. It stays 0, and its gradient is the incoming
    gradient divided by ``1 + eps``, as if its length were 1. The slope of the formula at
    0 is ``1 / eps``: finite, but one step along it would throw the parameters away.
    """
    x = Tensor._wrap(x)
    return x / (_root((x * x).sum(axis=axis, keepdims=True)) + eps)


def pairwise_cosine(a, b, eps=1e-8):
    """The cosine of each row of ``a`` (..., n, d) with each row of ``b`` (..., m, d).

    A row of zeros has the cosine 0 with every row, and the gradient of ``normalize``.
    """
    b = normalize(b, eps=eps)
    return normalize(a, eps=eps) @ b.transpose(*range(b.ndim - 2), b.ndim - 1, b.ndim - 2)


def leaky_relu(x, negative_slope=0.01):
    x = Tensor._wrap(x)
    mask = x.data > 0
    scale = np.where(mask, 1.0, negative_slope).astype(x.dtype)
    def backward(g):
        if x.requires_grad:
            x._accumulate(g * scale)
    return Tensor._make(x.data * scale, (x,), backward, "leaky_relu", {"slope": negative_slope})


def _softplus(t):
    """log(1 + exp(t)), without overflow and with the slope sigmoid(t) also at 0.

    With ``m = max(t, 0)`` and ``low = min(t, 0)`` it is ``m + log(exp(-m) + exp(low))``:
    no exponent is positive. The form ``m + log(1 + exp(-|t|))`` has the same value, but its two
    kinks at 0 give the slope 0 there, not 1/2.
    """
    m = t.relu()
    low = Tensor.where(t > 0, 0.0, t)       # not t - m, which is NaN at infinity
    return m + ((-m).exp() + low.exp()).log()


def gelu(x):
    """Gaussian Error Linear Unit, the transformer's activation.

    Where ReLU makes a hard decision -- keep it or kill it -- GELU weights the
    input by the probability that a standard normal falls below it:
    ``x * Phi(x)``. Small inputs are damped rather than deleted, giving a
    smooth curve with a gradient everywhere and no dead region.

    ``Phi`` has no elementary closed form, so the standard tanh approximation
    is used; it is accurate to a few decimals and much cheaper than ``erf``.
    """
    x = Tensor._wrap(x)
    c = float(np.sqrt(2.0 / np.pi))       # a numpy scalar would make a float32 input float64
    y = np.clip(x.data, -100, 100)          # beyond, t is exactly 1 or -1
    t = np.tanh(c * (y + 0.044715 * y ** 3))
    out_data = np.where(x.data > 100, x.data, 0.5 * y * (1 + t))
    def backward(g):
        if x.requires_grad:
            dinner = c * (1 + 3 * 0.044715 * y ** 2)
            dt = (1 - t ** 2) * dinner
            x._accumulate(g * (0.5 * (1 + t) + 0.5 * y * dt))
    return Tensor._make(out_data, (x,), backward, "gelu")


# ---------------------------------------------------------------------------
# convolution and pooling over sliding windows
# ---------------------------------------------------------------------------

def _windows(x, kh, kw, stride):
    """Every ``kh x kw`` window of the images, as a view (n, c, out_h, out_w, kh, kw).

    The view re-describes the buffer of ``x`` with other strides and copies nothing.
    One pixel is an element of many windows, so numpy makes the view read-only.
    """
    return sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::stride, ::stride]


def conv2d(x, weight, bias=None, stride=1, padding=0):
    """2D convolution, as a single matrix multiply.

    THE IDEA: CONVOLUTION IS ALREADY A MATMUL IN DISGUISE
    -----------------------------------------------------
    At each output position, a conv computes a dot product between a filter and
    the patch of input under it. Doing this with four nested loops (positions x
    filters) is correct and unbearably slow in Python.

    ``im2col`` makes the matmul explicit. Copy every patch out into a column of
    a big matrix::

        cols:  (C*KH*KW, N*L)       L = number of output positions
        w_row: (F, C*KH*KW)         each filter flattened to a row

    Then the entire convolution -- every filter against every position -- is one
    product, dispatched to BLAS. ``np.tensordot`` does both steps from a view of
    the windows.

    THE COST
    --------
    ``cols`` duplicates data: with a 3x3 kernel, each input pixel is copied into
    up to 9 patches. This is a deliberate trade of memory for speed. The copy
    lives only during the product: the tape keeps the view, and the backward pass
    makes the copy again. Without padding it is a view of ``x`` itself, so do not
    change ``x`` in place before the backward pass.

    THE GRADIENT
    ------------
    Because the forward pass is a matmul, the gradients are the matmul VJPs::

        dL/dw    = dL/dout @ cols'
        dL/dcols = w' @ dL/dout

    The only new piece is ``col2im``: scattering ``dL/dcols`` back to pixels.
    Each input pixel appeared in several patches, so it accumulates a
    contribution from each -- the same "reuse means sum" rule as broadcasting.
    Element (i, j) of all patches together covers each pixel at most once, so one
    sliced ``+=`` for each element of the kernel adds them without a lost write.

    Parameters
    ----------
    x : Tensor (N, C, H, W)
    weight : Tensor (F, C, KH, KW)
    bias : Tensor (F,), optional
    """
    x, weight = Tensor._wrap(x), Tensor._wrap(weight)
    n, c, h, w = x.data.shape
    f, _, kh, kw = weight.data.shape
    p = padding
    padded = np.pad(x.data, ((0, 0), (0, 0), (p, p), (p, p))) if p > 0 else x.data
    windows = _windows(padded, kh, kw, stride)
    out_h, out_w = windows.shape[2:4]
    # The speed depends on the order of the axes: tensordot copies its operands to
    # contiguous matrices for BLAS, and the copy is fast when the image rows (the
    # contiguous axis of the views) stay innermost. So n and the positions come last
    # in each product, and swapaxes puts n first again.
    out_data = np.tensordot(weight.data, windows, ((1, 2, 3), (1, 4, 5))).swapaxes(0, 1)
    parents = [x, weight]
    if bias is not None:
        bias = Tensor._wrap(bias)
        out_data = out_data + bias.data.reshape(1, f, 1, 1)
        parents.append(bias)

    def backward(g):
        if weight.requires_grad:
            gw = np.tensordot(windows, g, ((0, 2, 3), (0, 2, 3)))      # (c, kh, kw, f)
            weight._accumulate(np.moveaxis(gw, 3, 0))
        if bias is not None and bias.requires_grad:
            bias._accumulate(g.sum(axis=(0, 2, 3)))
        if x.requires_grad:
            patches = np.tensordot(weight.data, g, (0, 1))   # (c, kh, kw, n, out_h, out_w)
            gx = np.zeros(padded.shape, patches.dtype)
            for i in range(kh):
                for j in range(kw):
                    gx[:, :, i:i + out_h * stride:stride, j:j + out_w * stride:stride] += (
                        patches[:, i, j].swapaxes(0, 1))
            x._accumulate(gx[:, :, p:p + h, p:p + w])

    return Tensor._make(out_data, parents, backward, "conv2d", {"stride": stride, "padding": padding})


def max_pool2d(x, kernel_size=2, stride=None):
    """Downsample by keeping the strongest activation in each window.

    The forward pass uses a strided view, which re-describes the existing buffer
    with new shape and strides: the sliding windows appear with zero copying.

    Backward is a scatter. Pooling selects, so the gradient goes entirely to
    the argmax of each window and zero everywhere else -- which is why the
    argmax is saved on the forward pass rather than recomputed. When the windows
    overlap, one pixel can be the maximum of several, and the contributions add.
    """
    x = Tensor._wrap(x)
    k = kernel_size
    s = stride or k
    windows = _windows(x.data, k, k, s)
    flat = windows.reshape(*windows.shape[:4], k * k)
    argmax = flat.argmax(axis=-1)
    out_data = np.take_along_axis(flat, argmax[..., None], axis=-1)[..., 0]

    def backward(g):
        if not x.requires_grad:
            return
        gx = np.zeros_like(x.data)
        # scatter grads back to argmax positions
        ii, jj = np.unravel_index(argmax, (k, k))
        ni, ci, oi, oj = np.ogrid[tuple(map(slice, argmax.shape))]
        index = (ni, ci, oi * s + ii, oj * s + jj)
        if s >= k:                                   # no pixel is in two windows
            gx[index] = g
        else:
            np.add.at(gx, index, g)
        x._accumulate(gx)

    return Tensor._make(out_data, (x,), backward, "max_pool2d", {"kernel": k, "stride": s})


def avg_pool2d(x, kernel_size=2, stride=None):
    x = Tensor._wrap(x)
    k = kernel_size
    s = stride or k
    windows = _windows(x.data, k, k, s)
    out_h, out_w = windows.shape[2:4]
    out_data = windows.mean(axis=(-1, -2))

    def backward(g):
        if not x.requires_grad:
            return
        gx = np.zeros_like(x.data)
        gshare = g / (k * k)
        for di in range(k):
            for dj in range(k):
                gx_view = gx[:, :, di:di + out_h * s:s, dj:dj + out_w * s:s]
                gx_view += gshare
        x._accumulate(gx)

    return Tensor._make(out_data, (x,), backward, "avg_pool2d", {"kernel": k, "stride": s})


def embedding(indices, weight):
    """Look up rows of a table by integer index.

    An embedding layer is exactly a one-hot vector times a weight matrix -- but
    that product is almost entirely multiplication by zero, so it is done as a
    row lookup instead.

    Backward is where the equivalence shows: the gradient is scattered back to
    the rows that were used, and a token appearing multiple times in a batch must
    accumulate a contribution per occurrence. That is the product with the
    transposed one-hot matrix, which ``scipy.sparse`` holds as one entry for each
    token. Rows never looked up receive nothing and stay unchanged -- which is why
    embedding gradients are naturally sparse.
    """
    weight = Tensor._wrap(weight)
    idx = np.asarray(indices, dtype=np.int64)    # the export finds its input by this array
    out_data = weight.data[idx]
    rows = len(weight.data)
    tokens = idx.ravel() % rows       # -1 is the last row; a copy, so the caller may reuse idx
    def backward(g):
        if weight.requires_grad:
            one_hot = csr_array((np.ones(tokens.size, g.dtype), tokens,
                                 np.arange(tokens.size + 1)), (tokens.size, rows))
            weight._accumulate(one_hot.T @ g.reshape(-1, weight.data.shape[1]))
    return Tensor._make(out_data, (weight,), backward, "embedding", {"indices": idx})


def dropout(x, p=0.5, training=True, rng=None):
    """Randomly zero activations during training.

    Dropout stops units from co-adapting: a unit cannot rely on a specific
    partner being present, so the network is pushed toward redundant,
    independently-useful features. It is loosely an ensemble over the
    exponentially many sub-networks obtainable by deleting units.

    THE 1/(1-p) SCALING
    -------------------
    Kept activations are divided by ``1 - p`` ("inverted dropout"). Without it,
    a layer's expected input magnitude would drop by a factor of ``1 - p``
    during training but not at test time, and the shift would compound through
    depth. Scaling up during training keeps the expectation matched, so test
    time needs no adjustment at all -- ``eval()`` simply returns the input
    untouched.

    The mask is a plain constant as far as the tape is concerned, so backward
    applies the same mask: gradients flow only through units that participated.
    """
    x = Tensor._wrap(x)
    if not training or p == 0.0:
        return x
    rng = check_random_state(rng)
    mask = ((rng.uniform(size=x.data.shape) >= p) / (1.0 - p)).astype(x.dtype)
    def backward(g):
        if x.requires_grad:
            x._accumulate(g * mask)
    return Tensor._make(x.data * mask, (x,), backward, "dropout", {"p": p})


__all__ = ["softmax", "log_softmax", "normalize", "pairwise_cosine", "leaky_relu", "gelu",
           "conv2d", "max_pool2d", "avg_pool2d", "embedding", "dropout"]
