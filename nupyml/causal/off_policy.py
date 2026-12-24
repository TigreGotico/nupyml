"""Off-policy evaluation: the value of a new policy from the logs of an old one.

A log holds, for each round, a context, the action that the logging policy
chose and the reward of that action only. A policy gives each action a
probability in each context. The value of a policy is its expected reward.
The importance weight of an action is the target probability divided by the
logging probability.
"""
import numpy as np

from ..utils import check_array


def self_normalized_ips(rewards, logged_propensity, target_propensity):
    """Value of a target policy, as a weighted mean of the logged rewards.

    With weight ``w_i = target_propensity_i / logged_propensity_i`` the value is
    ``sum(w_i r_i) / sum(w_i)``. Inverse propensity scoring divides by ``n``
    instead. The division by the sum of the weights keeps the result between the
    smallest and the largest reward, and a constant added to each reward adds
    the same constant to the result. The price is a bias that goes to zero as
    ``n`` grows. Use it when a few large weights make the plain estimator
    unstable. The logging policy must be able to choose each action that the
    target policy can choose.

    Parameters
    ----------
    rewards : array of shape (n,)
        The reward (or loss) of the logged action.
    logged_propensity : array of shape (n,)
        Probability that the logging policy gave to the logged action, in (0, 1].
    target_propensity : array of shape (n,)
        Probability that the target policy gives to the same action, in [0, 1].

    Raises
    ------
    ValueError
        For bad input, and when all weights are zero: the log then says nothing
        about the target policy.

    Swaminathan, A. and Joachims, T. (2015). The self-normalized estimator for
    counterfactual learning. Only the estimator of that work is here, not its
    learning method (Norm-POEM). It names Trotter, H. F. and Tukey, J. W.
    (1956), Conditional Monte Carlo for normal samples, as the source of the
    estimator, and Hesterberg, T. (1995), Weighted average importance sampling
    and defensive mixture distributions, for its accuracy.
    """
    rewards, logged, target = (
        check_array(v, ensure_2d=False)
        for v in (rewards, logged_propensity, target_propensity))
    if not (rewards.ndim == 1 and rewards.shape == logged.shape == target.shape):
        raise ValueError("rewards and propensities must be 1-D of one length")
    if len(rewards) == 0:
        raise ValueError("the log is empty")
    if np.any((logged <= 0) | (logged > 1)):
        raise ValueError("logged_propensity must be in (0, 1]")
    if np.any((target < 0) | (target > 1)):
        raise ValueError("target_propensity must be in [0, 1]")
    weights = target / logged
    total = weights.sum()
    if total == 0:
        raise ValueError("all importance weights are zero")
    return float(weights @ rewards / total)


def switch_estimator(rewards, actions, logging_policy, target_policy,
                     reward_predictions=None, tau=None, max_reward=None,
                     doubly_robust=False):
    """SWITCH: importance weights where they are small, a reward model elsewhere.

    For each round, the actions with weight ``<= tau`` count through the logged
    reward times the weight. The actions with weight ``> tau`` count through the
    reward model, whatever action the log holds::

        v = mean_i [ r_i w_i (w_i <= tau)
                     + sum_a target(a|x_i) model(x_i, a) (w(x_i, a) > tau) ]

    ``tau = 0`` gives the direct method (the model only) and a large ``tau``
    gives inverse propensity scoring. Use it when some weights are large and you
    have a reward model that is useful but not exact. With no model the large
    weights are dropped (trimmed IPS).

    With ``doubly_robust=True`` (SWITCH-DR) the model counts for all actions,
    and the importance weighted error of the model is added when ``w_i <= tau``.

    Parameters
    ----------
    rewards : array of shape (n,)
        The reward of the logged action.
    actions : int array of shape (n,)
        Index of the logged action, from 0 to ``n_actions - 1``.
    logging_policy, target_policy : array of shape (n, n_actions)
        Probability of each action in each logged context; rows sum to 1. The
        logging probability must be positive where the target one is.
    reward_predictions : array of shape (n, n_actions), optional
        The reward model for each context and action. None means zero. Fit the
        model on other data than this log, or cross-fit it.
    tau : float, optional
        The threshold. None picks the one that minimises the estimated variance
        plus the square of an upper bound on the bias.
    max_reward : float or array of shape (n, n_actions), optional
        Upper bound of the reward, for each context and action when it is an
        array. Needed when ``tau`` is None; each reward and each prediction must
        then lie between 0 and the bound of its own action.
    doubly_robust : bool
        Use SWITCH-DR.

    Returns
    -------
    value : float
        The estimate.
    tau : float
        The threshold that was used.

    Wang, Y.-X., Agarwal, A. and Dudik, M. (2017). Optimal and adaptive
    off-policy evaluation in contextual bandits (arXiv:1612.01205). The paper
    tries 21 thresholds on an exponential grid; this function searches all
    thresholds that give different estimates, and takes the largest of equal
    ones.
    """
    logging = check_array(logging_policy)
    target = check_array(target_policy)
    rewards = check_array(rewards, ensure_2d=False)
    actions = np.asarray(actions)
    if logging.shape != target.shape or target.size == 0:
        raise ValueError("the policies must have one non-empty (n, n_actions) shape")
    n, n_actions = target.shape
    if rewards.shape != (n,) or actions.shape != (n,):
        raise ValueError("rewards and actions must have one value per row")
    if (actions.dtype.kind not in "iu"
            or np.any((actions < 0) | (actions >= n_actions))):
        raise ValueError("actions must be integers from 0 to n_actions - 1")
    for policy in (logging, target):
        if np.any(policy < 0) or not np.allclose(policy.sum(axis=1), 1, atol=1e-6):
            raise ValueError("each policy row must be a probability distribution")
    rows = np.arange(n)
    if np.any((target > 0) & (logging == 0)) or np.any(logging[rows, actions] == 0):
        raise ValueError("the logging policy gives probability 0 to an action "
                         "that was logged or that the target policy can choose")
    if reward_predictions is None:
        model = np.zeros_like(target)
    else:
        model = check_array(reward_predictions)
        if model.shape != target.shape:
            raise ValueError("reward_predictions must have shape (n, n_actions)")

    weights = np.divide(target, logging, out=np.zeros_like(target),
                        where=logging > 0)
    logged = np.zeros(target.shape, dtype=bool)
    logged[rows, actions] = True
    expected = target * model          # the direct-method share of each action
    # the contribution of one round, as a function of tau
    if doubly_robust:
        base = expected.sum(axis=1)
        step = logged * weights * (rewards[:, None] - model)
    else:
        base = None
        step = logged * weights * rewards[:, None]

    def per_round(threshold):
        kept = weights <= threshold
        if doubly_robust:
            return base + (step * kept).sum(axis=1)
        return (step * kept + expected * ~kept).sum(axis=1)

    if tau is None:
        if max_reward is None:
            raise ValueError("give max_reward so that tau can be selected")
        bound = np.broadcast_to(check_array(max_reward, ensure_2d=False),
                                target.shape)
        for values, limit in ((rewards, bound[rows, actions]), (model, bound)):
            if np.any(values < 0) or np.any(values > limit):
                raise ValueError("to select tau, rewards and predictions must "
                                 "lie in [0, max_reward]")
        # what a round gains when one more action goes to the weighted side
        change = step if doubly_robust else step - expected
        tau = _select_tau(weights, per_round(-1.0), change, target * bound)
    elif not tau >= 0:
        raise ValueError("tau must be 0 or more")
    return float(per_round(tau).mean()), float(tau)


def _select_tau(weights, start, change, bias):
    """The tau with the least estimated variance plus squared bias bound.

    Only the weights themselves change the estimate, so one sweep over them in
    increasing order visits each distinct estimator, with running sums.

    ``start`` is the contribution of each round when no action is weighted,
    ``change`` and ``bias`` are (n, n_actions): what an action adds to its
    round when it becomes weighted, and what it adds to the bias bound while it
    is not.
    """
    n = len(start)
    # the variance does not change with a shift; a small mean loses less
    start = start - start.mean()
    by_row = np.argsort(weights, axis=1, kind="stable")
    weights, change, bias = (np.take_along_axis(m, by_row, axis=1)
                             for m in (weights, change, bias))
    after = start[:, None] + np.cumsum(change, axis=1)
    order = np.argsort(weights, axis=None, kind="stable")
    sorted_weights = weights.ravel()[order]

    total = start.sum() + np.r_[0.0, np.cumsum(change.ravel()[order])]
    squares = start @ start + np.r_[
        0.0, np.cumsum((after ** 2 - (after - change) ** 2).ravel()[order])]
    variance = np.maximum(squares - total ** 2 / n, 0.0) / n ** 2
    # summed from the large weights down, so it is exactly 0 at the end
    tail = np.r_[np.cumsum(bias.ravel()[order][::-1])[::-1], 0.0]
    objective = variance + (tail / n) ** 2

    # state k has the k smallest weights on the weighted side; a tau cannot
    # split equal weights
    valid = np.r_[True, sorted_weights[1:] != sorted_weights[:-1], True]
    objective[~valid] = np.inf
    best = len(objective) - 1 - np.argmin(objective[::-1])
    return 0.0 if best == 0 else sorted_weights[best - 1]


__all__ = ["self_normalized_ips", "switch_estimator"]
