"""Hyperbolic location against simulated positions, maximum likelihood by
scipy, the Cramer-Rao bound, and the equations of Chan and Ho written out."""
import numpy as np
import pytest
from scipy.optimize import least_squares

from nupyml.optimize import levenberg_marquardt
from nupyml.signal import hyperbolic_location

# Ten sensors in the plane; sensor 0 is not at the origin.
SENSORS = np.array([[0, 0], [-5, 8], [4, 6], [-2, 4], [7, 3], [-7, 5],
                    [2, 5], [-4, 2], [3, 3], [1, 8]], float) + [2.0, -1.0]


def range_differences(sensors, source):
    ranges = np.linalg.norm(sensors - source, axis=1)
    return ranges[1:] - ranges[0]


def noisy(sensors, source, sigma, rng):
    """Range differences from independent arrival errors at each sensor."""
    error = rng.normal(0, sigma, len(sensors))
    return range_differences(sensors, source) + error[1:] - error[0]


def maximum_likelihood(sensors, differences, start):
    root = np.linalg.cholesky(np.eye(len(differences)) + 1)
    return least_squares(
        lambda u: np.linalg.solve(
            root, range_differences(sensors, u) - differences),
        start, xtol=1e-12, ftol=1e-12).x


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("extra", [2, 5])
def test_exact_delays_give_the_exact_source(d, extra):
    rng = np.random.default_rng(d * 10 + extra)
    for _ in range(50):
        sensors = rng.uniform(-10, 10, (d + extra, d))
        source = rng.uniform(-30, 30, d)
        delays = range_differences(sensors, source) / 343.0
        np.testing.assert_allclose(hyperbolic_location(sensors, delays),
                                   source, atol=1e-5)


@pytest.mark.parametrize("source", [
    [2.0, 9.0],      # x equals that of sensor 0
    [8.0, -1.0],     # y equals that of sensor 0
    [4.0, 5.0],      # on a sensor
    [2.0, -1.0],     # on the reference sensor
])
def test_special_source_positions(source):
    found = hyperbolic_location(
        SENSORS, range_differences(SENSORS, source), speed=1.0)
    np.testing.assert_allclose(found, source, atol=1e-6)


def test_speed_sets_the_unit_of_the_delays():
    differences = range_differences(SENSORS, [7.0, 12.0])
    np.testing.assert_allclose(
        hyperbolic_location(SENSORS, differences / 1500.0, speed=1500.0),
        [7.0, 12.0])


def published_equations(sensors, differences, Q):
    """Chan and Ho (1994) with explicit inverses, in the coordinates of the
    paper: eq. 3.53, 3.63 and 3.67 of the restatement in G. A. Mizusawa,
    "Performance of hyperbolic position location techniques for code division
    multiple access", MS thesis, Virginia Tech, 1996, chapter 3."""
    X = sensors
    K = np.sum(X ** 2, axis=1)
    G = -np.column_stack([X[1:] - X[0], differences])
    h = 0.5 * (differences ** 2 - K[1:] + K[0])

    def gls(A, b, cov):
        W = np.linalg.inv(cov)
        information = A.T @ W @ A
        return (np.linalg.solve(information, A.T @ W @ b),
                np.linalg.inv(information))

    first, _ = gls(G, h, Q)
    B = np.diag(np.linalg.norm(X[1:] - first[:2], axis=1))
    z, cov = gls(G, h, B @ Q @ B)
    delta = np.array([z[0] - X[0, 0], z[1] - X[0, 1], z[2]])
    Bp = np.diag(delta)
    Gp = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    squares, _ = gls(Gp, delta ** 2, 4 * Bp @ cov @ Bp)
    return X[0] + np.sign(delta[:2]) * np.sqrt(np.maximum(squares, 0.0))


@pytest.mark.parametrize("own_covariance", [False, True])
def test_noisy_delays_match_the_published_equations(own_covariance):
    rng = np.random.default_rng(1)
    if own_covariance:
        M = rng.normal(size=(9, 9))
        Q = M @ M.T + 9 * np.eye(9)
    else:
        Q = np.eye(9) + 1
    for _ in range(20):
        source = rng.uniform(5, 20, 2)
        differences = noisy(SENSORS, source, 0.05, rng)
        found = hyperbolic_location(SENSORS, differences, speed=1.0,
                                    covariance=Q if own_covariance else None)
        np.testing.assert_allclose(
            found, published_equations(SENSORS, differences, Q), rtol=1e-7)


def test_small_errors_give_the_maximum_likelihood_position():
    rng = np.random.default_rng(2)
    source = np.array([10.0, 21.0])
    for _ in range(20):
        differences = noisy(SENSORS, source, 1e-3, rng)
        found = hyperbolic_location(SENSORS, differences, speed=1.0)
        best = maximum_likelihood(SENSORS, differences, source)
        # The error is about 4e-3; the distance to the optimum is far less.
        assert np.linalg.norm(found - best) < 2e-4


@pytest.mark.parametrize("source", [[10.0, 21.0], [4.0, 2.0], [2.0, 8.0]])
def test_mean_square_error_reaches_the_cramer_rao_bound(source):
    sigma = 0.01
    source = np.array(source)
    units = source - SENSORS
    units /= np.linalg.norm(units, axis=1)[:, None]
    J = units[1:] - units[0]
    information = J.T @ np.linalg.solve(np.eye(9) + 1, J) / sigma ** 2
    bound = np.trace(np.linalg.inv(information))

    rng = np.random.default_rng(3)
    errors = [hyperbolic_location(
        SENSORS, noisy(SENSORS, source, sigma, rng), speed=1.0) - source
        for _ in range(3000)]
    ratio = np.mean(np.sum(np.square(errors), axis=1)) / bound
    assert 0.9 < ratio < 1.1


def test_the_scale_of_the_covariance_has_no_effect():
    differences = noisy(SENSORS, [9.0, 9.0], 0.1, np.random.default_rng(4))
    np.testing.assert_allclose(
        hyperbolic_location(SENSORS, differences,
                            covariance=7.5 * (np.eye(9) + 1), speed=1.0),
        hyperbolic_location(SENSORS, differences, speed=1.0), rtol=1e-10)


def test_order_of_the_other_sensors_and_origin_have_no_effect():
    differences = noisy(SENSORS, [9.0, 9.0], 0.1, np.random.default_rng(5))
    found = hyperbolic_location(SENSORS, differences, speed=1.0)
    order = np.random.default_rng(6).permutation(9)
    shuffled = np.vstack([SENSORS[:1], SENSORS[1:][order]])
    np.testing.assert_allclose(
        hyperbolic_location(shuffled, differences[order], speed=1.0), found)
    np.testing.assert_allclose(
        hyperbolic_location(SENSORS + 1000.0, differences, speed=1.0),
        found + 1000.0)


def test_same_input_same_output_and_input_unchanged():
    sensors = SENSORS.copy()
    delays = range_differences(SENSORS, [6.0, 7.0]) / 343.0
    kept = delays.copy()
    first = hyperbolic_location(sensors, delays)
    np.testing.assert_array_equal(hyperbolic_location(sensors, delays), first)
    np.testing.assert_array_equal(sensors, SENSORS)
    np.testing.assert_array_equal(delays, kept)


ROOM = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], float)


@pytest.mark.parametrize("source", [
    [2.0, 0.5], [2.0, 10.0], [1.0, 1.5], [-6.0, 1.5], [2.0, 1.5]])
def test_centre_lines_of_a_rectangle_have_no_answer(source):
    for first in range(4):
        sensors = np.roll(ROOM, -first, axis=0)
        with pytest.raises(ValueError, match="do not fix"):
            hyperbolic_location(
                sensors, range_differences(sensors, source), speed=1.0)


@pytest.mark.parametrize("unit", [1e-13, 1e-3, 1e3, 1e6])
def test_the_unit_of_length_has_no_effect_on_the_rank_test(unit):
    turn = np.array([[0.8, -0.6], [0.6, 0.8]])
    sensors = unit * ROOM @ turn.T
    for source in [[1.0, 2.0], [3.0, 0.5]]:
        source = unit * turn @ source
        np.testing.assert_allclose(
            hyperbolic_location(
                sensors, range_differences(sensors, source), speed=1.0),
            source, atol=1e-9 * unit)
    for source in [[2.0, 0.7], [0.9, 1.5]]:
        with pytest.raises(ValueError, match="do not fix"):
            hyperbolic_location(sensors, range_differences(
                sensors, unit * turn @ source), speed=1.0)


@pytest.mark.parametrize("source", [[2.0, 0.75], [1.0, 1.5]])
def test_refinement_repairs_the_result_on_a_centre_line(source):
    rng = np.random.default_rng(10)
    root = np.linalg.cholesky(np.eye(3) + 1)
    raw, refined = [], []
    for _ in range(100):
        differences = noisy(ROOM, source, 1e-3, rng)
        start = hyperbolic_location(ROOM, differences, speed=1.0)

        def residuals(u):
            return np.linalg.solve(
                root, range_differences(ROOM, u) - differences)

        def jacobian(u):
            units = u - ROOM
            units /= np.linalg.norm(units, axis=1)[:, None]
            return np.linalg.solve(root, units[1:] - units[0])

        raw.append(np.linalg.norm(start - source))
        refined.append(np.linalg.norm(
            levenberg_marquardt(residuals, jacobian, start) - source))
    assert np.max(raw) > 1.0
    assert np.max(refined) < 0.01


def test_a_fifth_sensor_gives_the_centre_lines_an_answer():
    sensors = np.vstack([ROOM, [2.0, 0.0]])
    for source in [[2.0, 0.5], [1.0, 1.5], [2.0, 1.5]]:
        np.testing.assert_allclose(
            hyperbolic_location(
                sensors, range_differences(sensors, source), speed=1.0),
            source, atol=1e-9)


def test_a_source_outside_a_line_of_sensors_has_no_answer():
    rng = np.random.default_rng(9)
    for _ in range(2000):
        sensors = rng.uniform(-10, 10, (3, 1))
        source = sensors.max() + rng.uniform(0.1, 30, 1)
        with pytest.raises(ValueError, match="do not fix"):
            hyperbolic_location(
                sensors, range_differences(sensors, source), speed=1.0)


def test_a_negative_square_gives_the_coordinate_of_sensor_0():
    rng = np.random.default_rng(8)
    source = np.array([2.0, 21.0])      # x equals that of sensor 0
    found = np.array([hyperbolic_location(
        SENSORS, noisy(SENSORS, source, 0.1, rng), speed=1.0)
        for _ in range(300)])
    assert np.isfinite(found).all()
    assert 5 < np.sum(found[:, 0] == SENSORS[0, 0]) < 100


SQUARE = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], float)


@pytest.mark.parametrize("sensors, delays, options, message", [
    (SQUARE.ravel(), np.zeros(3), {}, "shape"),
    (np.empty((0, 2)), np.empty(0), {}, "at least 4"),
    (SQUARE[:1], np.empty(0), {}, "at least 4"),
    (SQUARE[:3], np.zeros(2), {}, "at least 4"),
    (SQUARE, np.zeros(4), {}, "delays must have shape"),
    (SQUARE, np.zeros((3, 1)), {}, "delays must have shape"),
    (SQUARE, [0.0, np.nan, 0.0], {}, "finite"),
    (SQUARE * np.inf, np.zeros(3), {}, "finite"),
    (SQUARE, np.zeros(3), {"speed": 0.0}, "speed"),
    (SQUARE, np.zeros(3), {"speed": np.nan}, "speed"),
    (SQUARE, np.zeros(3), {"covariance": np.eye(2)}, "covariance must have"),
    (SQUARE, np.zeros(3), {"covariance": np.triu(np.ones((3, 3)))},
     "symmetric"),
    (SQUARE, np.zeros(3), {"covariance": np.ones((3, 3))},
     "positive definite"),
    # sensors on one line, then all at one point
    (np.outer(np.arange(4.0), [1.0, 2.0]), np.zeros(3), {}, "line"),
    (np.ones((4, 2)), np.zeros(3), {}, "line"),
    # a source at the centre: all delays are zero
    (SQUARE, np.zeros(3), {}, "do not fix"),
])
def test_bad_input_raises(sensors, delays, options, message):
    with pytest.raises(ValueError, match=message):
        hyperbolic_location(sensors, delays, **options)
