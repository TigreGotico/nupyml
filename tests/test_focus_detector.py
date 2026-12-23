"""FOCuS against brute force over all change times."""
import numpy as np
import pytest
from scipy.stats import norm

import nupyml
from nupyml.base import clone
from nupyml.drift import FOCuS
from nupyml.utils.estimator_checks import check_estimator


def brute(x, mean, std):
    """Largest log-likelihood ratio over all change times, and that time."""
    x = np.asarray(x, float)
    n = len(x)

    def loglik(part, mu):
        return norm.logpdf(part, mu, std).sum()

    best, best_t = 0.0, None
    for t in range(0 if mean is not None else 1, n):
        if mean is not None:
            ratio = loglik(x[t:], x[t:].mean()) - loglik(x[t:], mean)
        else:
            ratio = (loglik(x[:t], x[:t].mean()) + loglik(x[t:], x[t:].mean())
                     - loglik(x, x.mean()))
        if ratio > best + 1e-9:
            best, best_t = ratio, t
    return best, best_t


def stream(seed, n=80):
    rng = np.random.default_rng(seed)
    x = rng.normal(3.0, 2.0, n)
    x[rng.integers(n):] += rng.normal(0, 3.0)
    x[rng.integers(n):] += rng.normal(0, 3.0)
    # rounding gives ties and points on one line of the hull
    return np.round(x) if seed % 2 else x


@pytest.mark.parametrize("mean", [None, 3.0])
@pytest.mark.parametrize("seed", range(20))
def test_statistic_equals_brute_force_at_each_step(mean, seed):
    x = stream(seed)
    det = FOCuS(threshold=1e12, mean=mean, std=2.0)
    for n in range(1, len(x) + 1):
        det.update(x[n - 1])
        expected, t = brute(x[:n], mean, 2.0)
        assert det.statistic_ == pytest.approx(expected, abs=1e-7)
        if t is None:
            assert det.statistic_ < 1e-9
        else:
            # several times can tie, so check the value at the reported time
            c = det.changepoint_
            tail = x[c:n]
            if mean is None:
                head = x[:c]
                at_c = c * (n - c) / n * (head.mean() - tail.mean()) ** 2
            else:
                at_c = (n - c) * (tail.mean() - mean) ** 2
            assert at_c / (2 * 2.0 ** 2) == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("mean", [None, 0.0])
@pytest.mark.parametrize("x", [[0, 0, 0, 0, 0], [1, 2, 3, 4, 5, 6],
                               [6, 5, 4, 3, 2, 1], [0, 1, 0, -1, 0, 1, 0, -1]])
def test_constant_trend_and_periodic_input(mean, x):
    det = FOCuS(threshold=1e12, mean=mean)
    for n in range(1, len(x) + 1):
        det.update(x[n - 1])
        assert det.statistic_ == pytest.approx(brute(x[:n], mean, 1.0)[0], abs=1e-9)


def test_worked_values():
    # known mean 0: two values of 2 give (2 + 2) ** 2 / (2 * 2) = 4
    known = FOCuS(mean=0.0)
    # unknown mean: 2 * 2 / (2 * 4) * (0 - 2) ** 2 = 2
    unknown = FOCuS()
    for v in [0, 0, 2, 2]:
        known.update(v)
        unknown.update(v)
    assert (known.statistic_, known.changepoint_) == (4.0, 2)
    assert (unknown.statistic_, unknown.changepoint_) == (2.0, 2)


def test_not_below_page_cusum_for_any_size_and_equal_at_the_best_size():
    x = stream(4)
    det = FOCuS(threshold=1e12, mean=3.0, std=2.0)
    for v in x:
        det.update(v)
    z = (x - 3.0) / 2.0

    def page(mu):
        q = 0.0
        for v in z:
            q = max(0.0, q + mu * (v - mu / 2))
        return q

    assert all(page(mu) <= det.statistic_ + 1e-9
               for mu in np.linspace(-5, 5, 101))
    best = z[det.changepoint_:].mean()
    assert page(best) == pytest.approx(det.statistic_)


@pytest.mark.parametrize("sign", [1, -1])
def test_alarm_time_and_restart_match_brute_force(sign):
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    x[100:200] += sign * 1.5
    expected, start = [], 0
    for n in range(1, len(x) + 1):
        stat, t = brute(x[start:n], None, 1.0)
        if stat >= 12.0:
            expected.append((n - 1, start + t))
            start = n
    det = FOCuS(threshold=12.0)
    found = []
    for i, v in enumerate(x):
        if det.update(v).drift_detected_:
            found.append((i, det.changepoint_))
    assert found == expected
    fitted = FOCuS(threshold=12.0).fit(x)
    assert list(zip(fitted.alarms_, fitted.changepoints_)) == expected
    assert fitted.fit(x).alarms_ == [i for i, _ in expected]
    assert len(found) >= 2
    assert abs(found[0][1] - 100) <= 5 and abs(found[1][1] - 200) <= 5
    assert det.n_seen_ == 300


def test_alarm_at_exactly_the_threshold():
    det = FOCuS(threshold=4.0, mean=0.0).update(0)
    assert not det.update(0).drift_detected_
    assert not det.update(2).drift_detected_
    assert det.update(2).drift_detected_


def test_large_offset_keeps_precision():
    # multiples of 1/8 stay exact after the offset 2 ** 49, so the two streams
    # have the same differences and must give the same statistic
    x = np.round(stream(2) * 8) / 8
    a, b = FOCuS(threshold=1e12), FOCuS(threshold=1e12)
    for v in x:
        a.update(v)
        b.update(v + 2.0 ** 49)
        assert b.statistic_ == pytest.approx(a.statistic_, rel=1e-12)
        assert b.changepoint_ == a.changepoint_


@pytest.mark.parametrize("mean", [None, 0.0])
def test_a_value_too_large_to_square_is_an_alarm(mean):
    det = FOCuS(mean=mean).update(0.0).update(1e200)
    assert det.drift_detected_ and det.statistic_ == np.inf
    assert det.alarms_ == [1] and det.n_seen_ == 2
    assert det.update(1.0).statistic_ == (0.0 if mean is None else 0.5)


def test_few_candidates_are_kept():
    rng = np.random.default_rng(1)
    det = FOCuS(threshold=1e12)
    for v in rng.normal(size=20000):
        det.update(v)
    # a random walk has about log(n) vertices on each side of each hull
    assert len(det._lower) + len(det._upper) < 6 * np.log(20000)


def test_known_mean_drops_times_that_cannot_be_a_rise():
    # a stream that only falls below the mean holds no candidate for a rise,
    # although each of its sums is a vertex of the lower hull
    det = FOCuS(threshold=1e12, mean=0.0)
    for v in [-5, -4, -3, -2, -1]:
        det.update(v)
    assert det._lower == [(5, -15.0)]


def test_reset_and_clone():
    det = FOCuS(threshold=5.0, mean=1.0, std=2.0)
    for v in [4, 5, 3]:
        det.update(v)
    assert clone(det).get_params() == det.get_params()
    assert not hasattr(clone(det), "n_seen_")
    det.reset()
    assert (det.n_seen_, det.statistic_, det.changepoint_) == (0, 0.0, None)
    assert det.update(3).statistic_ == pytest.approx((3 - 1) ** 2 / (2 * 4))


@pytest.mark.parametrize("mean", [None, 0.0])
def test_save_and_load_continues_the_stream(tmp_path, mean):
    x = stream(6)
    det = FOCuS(threshold=1e12, mean=mean)
    for v in x[:40]:
        det.update(v)
    path = tmp_path / "focus.npz"
    nupyml.save(det, path)
    other = nupyml.load(path)
    for v in x[40:]:
        det.update(v)
        other.update(v)
        assert other.statistic_ == det.statistic_
        assert other.changepoint_ == det.changepoint_


@pytest.mark.parametrize("value", [np.nan, np.inf, [1.0], [1.0, 2.0]])
def test_bad_value(value):
    det = FOCuS().update(1.0)
    with pytest.raises(ValueError, match="value"):
        det.update(value)
    assert det.n_seen_ == 1


@pytest.mark.parametrize("params", [{"threshold": 0}, {"threshold": np.nan},
                                    {"std": 0}, {"std": -1}, {"std": np.inf},
                                    {"mean": np.nan}])
def test_bad_parameter(params):
    with pytest.raises(ValueError, match=next(iter(params))):
        FOCuS(**params).update(1.0)


def test_passes_the_estimator_checks():
    assert "check_refit_overwrites" in check_estimator(FOCuS())


@pytest.mark.parametrize("X", [[], [[1.0], [2.0]], [1.0, np.nan], 3.0])
def test_fit_refuses_bad_series(X):
    with pytest.raises(ValueError, match="1-D series"):
        FOCuS().fit(X)
