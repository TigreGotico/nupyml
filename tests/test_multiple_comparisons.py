"""Adjusted p-values. Stored values come from statsmodels 0.15.0 multipletests."""
import numpy as np
import pytest
from scipy import stats

from nupyml import stats as ns

P = [0.01, 0.04, 0.03, 0.005, 0.8, 0.04, 0.2]


@pytest.mark.parametrize("function, expected", [
    (ns.bonferroni, [0.07, 0.28, 0.21, 0.035, 1.0, 0.28, 1.0]),
    (ns.holm, [0.06, 0.16, 0.15, 0.035, 0.8, 0.16, 0.4]),
    (ns.hochberg, [0.06, 0.12, 0.12, 0.035, 0.8, 0.12, 0.4]),
    (ns.benjamini_hochberg,
     [0.035, 0.056, 0.056, 0.035, 0.8, 0.056, 0.23333333333333336]),
    (ns.benjamini_yekutieli,
     [0.09075, 0.1452, 0.1452, 0.09075, 1.0, 0.1452, 0.605]),
])
def test_adjusted_values(function, expected):
    assert function(P) == pytest.approx(expected)
    assert function([]).shape == (0,)
    assert function([0.3]) == pytest.approx([0.3])
    with pytest.raises(ValueError):
        function([0.5, np.nan])
    with pytest.raises(ValueError):
        function([1.5])


@pytest.mark.parametrize("function, method", [
    (ns.benjamini_hochberg, "bh"), (ns.benjamini_yekutieli, "by")])
def test_false_discovery_rate_matches_scipy(function, method):
    p = np.random.default_rng(0).uniform(size=200) ** 3
    assert function(p) == pytest.approx(
        stats.false_discovery_control(p, method=method))
