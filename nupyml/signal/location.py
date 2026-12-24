"""Source location from time differences of arrival (Chan and Ho 1994)."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular


def hyperbolic_location(sensors, delays, speed=343.0, covariance=None):
    """Position of a source from its delays between sensors.

    Y. T. Chan and K. C. Ho, "A simple and efficient estimator for hyperbolic
    location", IEEE Transactions on Signal Processing 42(8), 1905-1915, 1994,
    doi:10.1109/78.301830.

    Each delay puts the source on one branch of a hyperbola (a hyperboloid in
    3-D). The method finds the point that agrees with all of them by weighted
    least squares, with no start value and no iteration. Use it to place a
    voice from the delays between microphones. For small delay errors it is
    close to the maximum-likelihood position, except near the source positions
    where stage 1 has no answer (see below): there, even a very small delay
    error can give a large position error. Near them, and for large errors,
    refine the result with ``nupyml.optimize.levenberg_marquardt``. The
    refinement can also stop at a wrong position.

    Stage 1 solves linear equations in the position and in the range to sensor
    0 as if they were not related. Stage 2 applies their relation,
    ``range = |position - sensor 0|``.

    Differences from the paper: the estimated ranges are always used for the
    weights, also for a distant source; the sign of each coordinate relative to
    sensor 0 comes from stage 1. The closed form of the paper for exactly
    ``d + 1`` sensors, which can give two positions, is not included. As in
    the paper, a negative square in stage 2 gives 0: that coordinate is then
    the coordinate of sensor 0.

    With delay errors, the result depends a little on which sensor is the
    reference and on the direction of the axes, because stage 2 works on each
    coordinate. A far source with large errors has a large error in range.

    Stage 1 has no answer when the range differences are a linear function of
    the sensor positions. With ``d + 2`` sensors, the source positions where
    this occurs make a curve (a surface in 3-D). For four sensors at the
    corners of a rectangle, they are the two centre lines of the rectangle.
    On such a position, exact delays raise ``ValueError``. Near it, a small
    delay error gives a large position error and no exception: in a room of
    4 m by 3 m with a sensor in each corner and range errors of 1 cm, the
    error is some metres on a centre line and still some times the
    Cramer-Rao bound at 0.25 m from it. Each added sensor makes these
    positions fewer, so use more than ``d + 2`` sensors when you can.

    Parameters
    ----------
    sensors : array of shape (n_sensors, d)
        Sensor positions. ``n_sensors`` is at least ``d + 2``, and the sensors
        do not all lie on one line (2-D) or in one plane (3-D). Sensor 0 is
        the reference.
    delays : array of shape (n_sensors - 1,)
        Arrival time at sensor ``i`` minus arrival time at sensor 0, for
        ``i = 1, 2, ...``. A positive delay means that sensor ``i`` is farther
        from the source.
    speed : float, default=343.0
        Speed of the wave in position units per delay unit. The default is
        sound in air at 20 degrees Celsius, in metres per second. Use 1 when
        ``delays`` holds range differences.
    covariance : array of shape (n_sensors - 1, n_sensors - 1), optional
        Covariance of the delay errors, up to a positive factor. The default is
        for independent arrival-time errors of equal variance at each sensor:
        the shared reference gives ``I + 1``.

    Returns
    -------
    position : array of shape (d,)

    Raises
    ------
    ValueError
        For wrong shapes, non-finite values, too few sensors, or a geometry
        that does not fix the answer of stage 1. A source at the same distance
        from all sensors, or on a centre line of a rectangle of four sensors,
        with exact delays, is such a case.
    """
    sensors = np.asarray(sensors, float)
    delays = np.asarray(delays, float)
    if sensors.ndim != 2 or sensors.shape[1] < 1:
        raise ValueError("sensors must have shape (n_sensors, d)")
    n, d = sensors.shape
    if n < d + 2:
        raise ValueError(f"{d}-D location needs at least {d + 2} sensors, "
                         f"got {n}")
    if delays.shape != (n - 1,):
        raise ValueError(f"delays must have shape ({n - 1},), "
                         f"got {delays.shape}")
    if not (np.isfinite(sensors).all() and np.isfinite(delays).all()):
        raise ValueError("sensors and delays must be finite")
    if not (np.isfinite(speed) and speed > 0):
        raise ValueError("speed must be a positive number")
    if covariance is None:
        covariance = np.eye(n - 1) + 1.0
    else:
        covariance = np.asarray(covariance, float)
        if covariance.shape != (n - 1, n - 1):
            raise ValueError(f"covariance must have shape ({n - 1}, {n - 1})")
        if not (np.isfinite(covariance).all()
                and np.allclose(covariance, covariance.T, atol=0)):
            raise ValueError("covariance must be finite and symmetric")
    try:
        root = cholesky(covariance, lower=True)
    except np.linalg.LinAlgError:
        raise ValueError("covariance must be positive definite") from None

    # Sensor 0 is the origin from here on.
    others = sensors[1:] - sensors[0]
    if np.linalg.matrix_rank(others) < d:
        raise ValueError("the sensors lie on a line or in a plane of fewer "
                         "than d dimensions")
    ranges = speed * delays

    # Stage 1: G z = h with z = (position, range to sensor 0).
    G = -np.column_stack([others, ranges])
    h = 0.5 * (ranges ** 2 - np.sum(others ** 2, axis=1))
    singular = np.linalg.svd(G, compute_uv=False)
    if singular[-1] <= 1e-12 * singular[0]:
        raise ValueError("these sensors and delays do not fix the position "
                         "and the range to sensor 0")

    def solve(distance):
        # The error of row i is distance[i] times the error of delay i.
        Gw = solve_triangular(root, G / distance[:, None], lower=True)
        hw = solve_triangular(root, h / distance, lower=True)
        return np.linalg.lstsq(Gw, hw, rcond=None)[0], Gw

    scale = np.abs(others).max()
    z, _ = solve(np.ones(n - 1))
    distance = np.linalg.norm(z[:d] - others, axis=1)
    z, Gw = solve(np.maximum(distance, 1e-9 * scale))

    # Stage 2: the squares of z are linear in the squared coordinates.
    # The error of z_k**2 is 2 z_k times the error of z_k, and Gw'Gw is the
    # inverse covariance of z.
    divisor = 2.0 * np.copysign(np.maximum(np.abs(z), 1e-9 * scale), z)
    W = np.linalg.qr(Gw, mode="r") / divisor
    A = np.vstack([np.eye(d), np.ones(d)])
    squares = np.linalg.lstsq(W @ A, W @ z ** 2, rcond=None)[0]
    offset = np.copysign(np.sqrt(np.maximum(squares, 0.0)), z[:d])
    return sensors[0] + offset


__all__ = ["hyperbolic_location"]
