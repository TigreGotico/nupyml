"""A NaN parameter fails each range check, because each comparison with NaN is false."""
import numpy as np
import pytest

from nupyml.changepoint import bic_speaker_change, bocpd, e_divisive
from nupyml.ensemble import RegularizedGreedyForest
from nupyml.image import clahe, gamma_correction, niblack_threshold, sauvola_threshold
from nupyml.isotonic import IsotonicRegression
from nupyml.kernel_approximation import SkewedChi2Sampler
from nupyml.linear_model import PoissonRegressor, Ridge, TweedieRegressor
from nupyml.model_selection import learning_curve
from nupyml.naive_bayes import AODE
from nupyml.nn import LDAMLoss
from nupyml.optimize import quadratic_program
from nupyml.ranking import trueskill_update
from nupyml.search import MisraGries, MorrisCounter
from nupyml.sequence import dtw_distance
from nupyml.timeseries import convergent_cross_mapping

X = np.random.default_rng(0).normal(size=(40, 3))
IMAGE = np.arange(64, dtype=np.uint8).reshape(8, 8)
POSITIVE = np.abs(X[:, 0])
ONE_NAN = np.r_[np.nan, POSITIVE[1:]]
PLAYER = [(25.0, 8.0)]


@pytest.mark.parametrize("call, match", [
    (lambda: learning_curve(Ridge(), X, X[:, 0], train_sizes=[np.nan, 0.5]), "train_sizes"),
    (lambda: clahe(IMAGE, clip_limit=np.nan), "clip_limit"),
    (lambda: clahe(IMAGE, clip_limit=np.inf), "clip_limit"),
    (lambda: gamma_correction(IMAGE, np.nan), "gamma"),
    (lambda: LDAMLoss([5, np.nan, 3]), "class count"),
    (lambda: MorrisCounter(base=np.nan), "base"),
    (lambda: AODE(alpha=np.nan).fit(X, X[:, 0] > 0), "alpha"),
    (lambda: bocpd(X[:, 0], prune=np.nan), "prune"),
    (lambda: bocpd(X[:, 0], hazard=np.nan), "hazard"),
    (lambda: e_divisive(X, n_permutations=19, min_size=5, sig_level=np.nan), "sig_level"),
    (lambda: bic_speaker_change(X, min_size=np.nan), "min_size"),
    (lambda: RegularizedGreedyForest(max_leaves=20, opt_interval=np.nan).fit(X, POSITIVE),
     "opt_interval"),
    (lambda: niblack_threshold(IMAGE, window=np.nan), "window"),
    (lambda: sauvola_threshold(IMAGE, window=np.nan), "window"),
    (lambda: trueskill_update(PLAYER, PLAYER, 0.5, draw_probability=np.nan), "draw_probability"),
    (lambda: trueskill_update(PLAYER, PLAYER, 1, draw_probability=np.nan), "draw_probability"),
    (lambda: IsotonicRegression(out_of_bounds="raise").fit(POSITIVE, POSITIVE)
     .predict([np.nan]), "NaN"),
    (lambda: IsotonicRegression().fit(POSITIVE, POSITIVE).predict([np.nan]), "NaN"),
    (lambda: SkewedChi2Sampler(skewedness=np.nan).fit(X).transform(np.abs(X)), "skewedness"),
    (lambda: PoissonRegressor().fit(X, ONE_NAN), "NaN"),
    (lambda: TweedieRegressor(power=0).fit(X, ONE_NAN), "NaN"),
    (lambda: TweedieRegressor(power=np.nan).fit(X, POSITIVE), "power"),
    (lambda: dtw_distance([1, 2, 3], [1, 2, 3, 4], window=np.nan), "window"),
    (lambda: convergent_cross_mapping(POSITIVE, POSITIVE, lib_sizes=[20], theiler=np.nan),
     "theiler"),
    (lambda: MisraGries(k=np.nan), "k must"),
    (lambda: quadratic_program(np.eye(2), [-1.0, -1.0], [[1.0, 0.0]], [np.nan]), "infeasible"),
])
def test_a_nan_parameter_is_refused(call, match):
    with pytest.raises(ValueError, match=match):
        call()
