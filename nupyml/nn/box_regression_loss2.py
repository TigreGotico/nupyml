"""``BoxRegressionLoss`` with EIoU as the default mode."""
from .box_regression_loss import BoxRegressionLoss


class BoxRegressionLoss2(BoxRegressionLoss):
    """``BoxRegressionLoss`` with EIoU as the default mode (Zhang 2021).

    Both classes have the same modes, SIoU (Gevorgyan 2022) included.
    """

    def __init__(self, mode="eiou"):
        super().__init__(mode)


__all__ = ["BoxRegressionLoss2"]
