import pytest

from nupyml import nn
from nupyml.autograd import Tensor, no_grad
from nupyml.calibration import CalibratedClassifierCV


def test_parameter_made_in_no_grad_keeps_requires_grad():
    with no_grad():
        lin = nn.Linear(2, 1)
    assert [p.requires_grad for p in lin.parameters()] == [True, True]


def test_no_grad_result_from_parameter_is_not_recorded():
    p = Tensor([1.0, 2.0], requires_grad=True)
    with no_grad():
        out = p * 2.0
    assert out.requires_grad is False
    assert out._prev == ()


def test_calibrated_classifier_requires_estimator():
    with pytest.raises(TypeError, match="estimator"):
        CalibratedClassifierCV()