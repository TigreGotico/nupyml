"""PCANet: convolution filters from PCA, binary codes and block histograms."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..base import BaseEstimator, TransformerMixin, check_is_fitted
from ..utils import check_array

_BATCH = 32  # images whose patches are in memory at one time


def _pair(value, name):
    pair = (value, value) if np.isscalar(value) else tuple(value)
    if len(pair) != 2 or any(v != int(v) or v < 1 for v in pair):
        raise ValueError(f"{name} must be a positive int or a pair of them, got {value!r}")
    return int(pair[0]), int(pair[1])


def _patches(maps, size):
    """The patch around each pixel of ``(n, h, w)`` maps, with its mean removed.

    The maps are padded with zeros. The result is ``(n, h * w, k1 * k2)``.
    """
    k1, k2 = size
    padded = np.pad(maps, ((0, 0), ((k1 - 1) // 2, k1 // 2), ((k2 - 1) // 2, k2 // 2)))
    patches = sliding_window_view(padded, size, axis=(1, 2)).reshape(
        len(maps), -1, k1 * k2)
    centred = patches - patches.mean(axis=2, keepdims=True)
    # The mean of equal values can differ from them by rounding, and the sign
    # of that noise would set a bit.
    centred[patches.max(axis=2) == patches.min(axis=2)] = 0.0
    return centred


def _responses(maps, filters):
    """Each ``(n, h, w)`` map through each filter: ``(n * L, h, w)``, grouped by map."""
    n, h, w = maps.shape
    out = _patches(maps, filters.shape[1:]) @ filters.reshape(len(filters), -1).T
    return out.transpose(0, 2, 1).reshape(n * len(filters), h, w)


class PCANet(BaseEstimator, TransformerMixin):
    """Image features from stacked PCA filters, binary hashing and histograms.

    Chan, Jia, Gao, Lu, Zeng and Ma (2015), "PCANet: A Simple Deep Learning
    Baseline for Image Classification?" (arXiv:1404.3606, 2014). Each stage takes the patch around each
    pixel, removes the mean of the patch, and uses the leading eigenvectors of
    the patch scatter matrix as filters. The next stage does the same on the
    filtered images. The signs of the responses of the last stage give the bits
    of one integer code per pixel (the first filter gives the lowest bit), and
    the output counts the codes in image blocks. ``fit`` uses no labels and no
    gradient. Give the output to a linear classifier. It suits small sets of
    grey images of one size that are roughly aligned, such as digits or faces.

    The output is dense, with ``prod(n_filters[:-1]) * n_blocks *
    2 ** n_filters[-1]`` counts for each image.

    Differences from the paper:

    * The paper writes a 2-D convolution. This class takes the inner product of
      each mean-removed patch with the filter, which does not flip the filter.
    * The sign of an eigenvector is arbitrary. Here the entry of each filter
      with the largest absolute value is positive.
    * A stage takes at most ``k1 * k2 - 1`` filters, not ``k1 * k2``: the last
      eigenvector is the constant patch, and each response to it is zero.
    * A patch of equal pixels gives a response of exactly zero, so the
      rounding of its mean cannot set a bit.
    * A part block at the right or bottom border is not counted.
    * Spatial pyramid pooling and the RandNet and LDANet variants are not here.

    Parameters
    ----------
    n_filters : sequence of int
        The number of filters of each stage. Its length is the number of stages.
    patch_size : int or (int, int)
        Height and width of the filters, the same in all stages.
    block_size : int or (int, int)
        Height and width of a histogram block. It must fit in the image.
    block_overlap : float
        The fraction of a block that the next block shares with it, in [0, 1).
        The step between blocks is ``(1 - block_overlap) * block_size``, rounded
        to the nearest integer (a half rounds up) and at least 1.
    image_shape : (int, int) or None
        Height and width of the images when ``X`` has one flattened image in
        each row. None takes square images. Images of shape ``(n, h, w)`` need
        no value.

    Attributes
    ----------
    filters_ : list of arrays of shape (n_filters[i], k1, k2)
    image_shape_ : (int, int)
    """

    def __init__(self, n_filters=(8, 8), patch_size=7, block_size=7,
                 block_overlap=0.5, image_shape=None):
        self.n_filters = n_filters
        self.patch_size = patch_size
        self.block_size = block_size
        self.block_overlap = block_overlap
        self.image_shape = image_shape

    def _images(self, X):
        """``X`` as ``(n, h, w)``."""
        X = check_array(X, ensure_2d=False, allow_nd=True)
        if X.ndim not in (2, 3):
            raise ValueError("Expected images of shape (n, h, w) or one flattened "
                             f"image in each row, got a {X.ndim}D array")
        if not X.size:
            raise ValueError(f"Found no pixels in X of shape {X.shape}")
        if X.ndim == 3:
            shape = X.shape[1:]
            if self.image_shape is not None and shape != _pair(self.image_shape, "image_shape"):
                raise ValueError(f"Images of shape {shape} do not have "
                                 f"image_shape={self.image_shape}")
            return X
        if self.image_shape is None:
            side = int(round(X.shape[1] ** 0.5))
            shape = (side, side)
        else:
            shape = _pair(self.image_shape, "image_shape")
        if shape[0] * shape[1] != X.shape[1]:
            raise ValueError(f"Rows of {X.shape[1]} values are not images of shape "
                             f"{shape}; set image_shape")
        return X.reshape(len(X), *shape)

    def fit(self, X, y=None):
        images = self._images(X)
        shape = images.shape[1:]
        patch = _pair(self.patch_size, "patch_size")
        block = _pair(self.block_size, "block_size")
        if block[0] > shape[0] or block[1] > shape[1]:
            raise ValueError(f"block_size={block} does not fit in images of shape {shape}")
        if not 0 <= self.block_overlap < 1:
            raise ValueError(f"block_overlap must be in [0, 1), got {self.block_overlap}")
        n_filters = np.asarray(self.n_filters)
        limit = patch[0] * patch[1] - 1
        if (n_filters.ndim != 1 or not n_filters.size or n_filters.dtype.kind not in "iu"
                or n_filters.min() < 1 or n_filters.max() > limit):
            raise ValueError(f"n_filters must be a sequence of ints from 1 to {limit} "
                             f"(k1 * k2 - 1), got {self.n_filters!r}")

        filters = []
        for n_stage in n_filters:
            scatter = 0.0
            for start in range(0, len(images), _BATCH):
                maps = images[start:start + _BATCH]
                for bank in filters:
                    maps = _responses(maps, bank)
                patches = _patches(maps, patch).reshape(-1, patch[0] * patch[1])
                scatter = scatter + patches.T @ patches
            # eigh sorts the eigenvalues from small to large
            bank = np.linalg.eigh(scatter)[1][:, ::-1][:, :n_stage].T
            largest = bank[np.arange(n_stage), np.abs(bank).argmax(axis=1)]
            bank = bank * np.where(largest < 0, -1.0, 1.0)[:, None]
            filters.append(bank.reshape(n_stage, *patch))

        self.filters_ = filters
        self.image_shape_ = (int(shape[0]), int(shape[1]))
        self.n_features_in_ = self.image_shape_[0] * self.image_shape_[1]
        self._block = block
        self._stride = tuple(max(1, int((1 - self.block_overlap) * b + 0.5)) for b in block)
        n_blocks = np.prod([(s - b) // t + 1
                            for s, b, t in zip(shape, block, self._stride)])
        self.n_features_out_ = int(np.prod(n_filters[:-1]) * n_blocks
                                   * 2 ** int(n_filters[-1]))
        return self

    def transform(self, X):
        """The block histograms, shape ``(n, n_features_out_)``.

        The counts are ordered by the filters of the earlier stages, then by
        block (row by row), then by code.
        """
        check_is_fitted(self, "filters_")
        images = self._images(X)
        if images.shape[1:] != self.image_shape_:
            raise ValueError(f"X has images of shape {images.shape[1:]}, but PCANet "
                             f"was fitted on {self.image_shape_}")
        n_bits = len(self.filters_[-1])
        out = np.empty((len(images), self.n_features_out_))
        for start in range(0, len(images), _BATCH):
            maps = images[start:start + _BATCH]
            n = len(maps)
            for bank in self.filters_[:-1]:
                maps = _responses(maps, bank)
            bits = _patches(maps, self.filters_[-1].shape[1:]) @ \
                self.filters_[-1].reshape(n_bits, -1).T > 0
            codes = (bits @ (1 << np.arange(n_bits))).reshape(maps.shape)
            blocks = sliding_window_view(codes, self._block, axis=(1, 2))
            blocks = blocks[:, ::self._stride[0], ::self._stride[1]]
            blocks = blocks.reshape(-1, self._block[0] * self._block[1])
            # one bincount for all blocks: block i owns the bins from i * 2**L
            offsets = np.arange(len(blocks))[:, None] << n_bits
            counts = np.bincount((blocks + offsets).ravel(),
                                 minlength=len(blocks) << n_bits)
            out[start:start + n] = counts.reshape(n, -1)
        return out


__all__ = ["PCANet"]
