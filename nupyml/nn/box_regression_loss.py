"""IoU-family losses for bounding boxes: the metric IS the objective"""
import numpy as np
from ..autograd import Tensor
from .module import Module

EPS = 1e-9


def _minimum(a, b):
    return Tensor.where(a.data < b.data, a, b)


def _maximum(a, b):
    return Tensor.where(a.data > b.data, a, b)


def _arctan(x):
    def backward(g):
        x._accumulate(g / (1 + x.data ** 2))
    return Tensor._make(np.arctan(x.data), (x,), backward, "arctan")


class BoxRegressionLoss(Module):
    """IoU-family losses for bounding boxes: the metric IS the objective
    (Rezatofighi 2019; Zheng 2020; Zhang 2021; Gevorgyan 2022).

    Regressing box corners with squared error optimises the wrong thing -- two
    boxes can have equal corner error yet wildly different overlap. The overlap
    alone is not enough either: boxes that do not touch give no gradient. The IoU
    family fixes both:

    * ``iou``  -- 1 - overlap. Zero gradient when boxes are disjoint.
    * ``giou`` -- adds the area of the smallest ENCLOSING box, so disjoint boxes
      still get pulled together.
    * ``diou`` -- penalises the distance between box CENTRES: faster, and it
      converges even when one box contains the other.
    * ``ciou`` -- diou plus an ASPECT-RATIO term ``alpha * v``. The gradient passes
      through the weight ``alpha`` too, so it is the exact gradient of the loss. Zheng
      et al. hold ``alpha`` constant, which gives the same loss and other gradients.
    * ``eiou`` -- diou plus the errors of WIDTH and HEIGHT, each on its own. The
      aspect-ratio term of ciou couples them and can push one the wrong way.
    * ``siou`` -- a centre distance that first pulls the boxes onto a common axis
      (the ANGLE cost), plus a SHAPE cost on width and height.

    A predicted box with ``x2 <= x1`` or ``y2 <= y1`` has area 0. ``eiou`` and
    ``siou`` still give its size a gradient, and so it can open again.

    Boxes are ``(x1, y1, x2, y2)``. Returns the mean loss.
    """

    def __init__(self, mode="ciou"):
        super().__init__()
        assert mode in ("iou", "giou", "diou", "ciou", "eiou", "siou")
        self.mode = mode

    def forward(self, pred, target):
        pred, target = Tensor._wrap(pred), Tensor._wrap(target)
        px1, py1, px2, py2 = (pred[:, k] for k in range(4))
        tx1, ty1, tx2, ty2 = (target[:, k] for k in range(4))
        pw, ph = (px2 - px1).relu(), (py2 - py1).relu()
        tw, th = (tx2 - tx1).relu(), (ty2 - ty1).relu()
        inter = ((_minimum(px2, tx2) - _maximum(px1, tx1)).relu()
                 * (_minimum(py2, ty2) - _maximum(py1, ty1)).relu())
        union = pw * ph + tw * th - inter + EPS
        iou = inter / union
        if self.mode == "iou":
            return (1.0 - iou).mean()
        # signed errors: relu would hide the size of a box that is inverted
        dw, dh = px2 - px1 - tw, py2 - py1 - th
        # width and height of the smallest enclosing box
        cw = _maximum(px2, tx2) - _minimum(px1, tx1)
        ch = _maximum(py2, ty2) - _minimum(py1, ty1)
        if self.mode == "giou":
            enclosing = cw * ch + EPS
            return (1.0 - iou + (enclosing - union) / enclosing).mean()
        # offset of the centres
        dx = (px1 + px2 - tx1 - tx2) / 2
        dy = (py1 + py2 - ty1 - ty2) / 2
        if self.mode == "siou":
            # sin(2 * angle of the offset): 0 on an axis, 1 on the diagonal
            angle = 2 * dx.abs() * dy.abs() / (dx ** 2 + dy ** 2 + EPS)
            gamma = 2.0 - angle
            distance = (2.0 - (-gamma * (dx / (cw + EPS)) ** 2).exp()
                        - (-gamma * (dy / (ch + EPS)) ** 2).exp())
            wdiff = dw.abs() / (_maximum(pw, tw) + EPS)
            hdiff = dh.abs() / (_maximum(ph, th) + EPS)
            shape = (1.0 - (-wdiff).exp()) ** 4 + (1.0 - (-hdiff).exp()) ** 4
            return (1.0 - iou + (distance + shape) / 2).mean()
        loss = 1.0 - iou + (dx ** 2 + dy ** 2) / (cw ** 2 + ch ** 2 + EPS)
        if self.mode == "ciou":
            v = (4 / np.pi ** 2) * (_arctan(tw / (th + EPS)) - _arctan(pw / (ph + EPS))) ** 2
            loss = loss + v * v / (1.0 - iou + v + EPS)
        elif self.mode == "eiou":
            loss = (loss + dw ** 2 / (cw ** 2 + EPS)
                    + dh ** 2 / (ch ** 2 + EPS))
        return loss.mean()


__all__ = ["BoxRegressionLoss"]
