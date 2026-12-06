"""A plain transformer over image PATCHES (Dosovitskiy et al., 2021)."""
import numpy as np
from ..autograd import Tensor
from ..utils import check_random_state
from .module import Module, Parameter
from .layers import Linear
from .attention import TransformerEncoderLayer


class VisionTransformer(Module):
    """A plain transformer over image PATCHES (Dosovitskiy et al., 2021).

    Convolutions bake in locality and translation equivariance. The Vision
    Transformer throws that away: cut the image into a grid of patches, linearly
    embed each patch as a "token", prepend a learnable CLASS token, add positional
    embeddings, and run an ordinary transformer encoder -- then classify from the
    class token's output. With enough data it matches or beats CNNs, showing the
    convolutional prior is helpful but not necessary. Input images are
    ``(batch, H, W)`` (single channel); ``patch_size`` must divide ``H`` and ``W``.
    """

    def __init__(self, img_size, patch_size, n_classes, embed_dim=32, depth=2,
                 n_heads=4, rng=None):
        super().__init__()
        r = check_random_state(rng)
        self.p = patch_size
        self.grid = img_size // patch_size
        self.n_patches = self.grid * self.grid
        self.patch_embed = Linear(patch_size * patch_size, embed_dim, rng=r)
        self.cls_token = Parameter(r.randn(1, embed_dim) * 0.02)
        self.pos_embed = Parameter(r.randn(self.n_patches + 1, embed_dim) * 0.02)
        self.layers = [TransformerEncoderLayer(embed_dim, n_heads, rng=r)
                       for _ in range(depth)]
        self.head = Linear(embed_dim, n_classes, rng=r)

    def _patchify(self, images):
        """(B, H, W) -> (B, n_patches, p * p), row-major over the patch grid."""
        B, g, p = images.shape[0], self.grid, self.p
        grid = images.reshape(B, g, p, g, p).transpose(0, 1, 3, 2, 4)
        return grid.reshape(B, g * g, p * p)

    def forward(self, images):
        images = Tensor._wrap(images)
        tokens = self.patch_embed(self._patchify(images))             # (B, n, d)
        cls = tokens[:, :1, :] * 0.0 + self.cls_token.reshape(1, 1, -1)
        x = Tensor.concatenate([cls, tokens], axis=1) + self.pos_embed
        for layer in self.layers:
            x = layer(x)
        return self.head(x[:, 0, :])                                 # class token


__all__ = ["VisionTransformer"]
