import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from arms.geometry import arm_center_of_mass, com_jacobian, endpoint_jacobian, endpoints
from arms.model import load_model

_model = load_model()

JOINT_LOW = _model.jnt_range[:, 0].copy()
JOINT_HIGH = _model.jnt_range[:, 1].copy()
HOME = _model.key_qpos[0].copy()
HOME_COM = arm_center_of_mass(HOME)

# Mean squared bone-end displacement of a uniform in-box target from the home pose,
# summed over all four ends, over 1e6 samples at seed 20260802. Normalising by it makes
# a freeze cost exactly (1 - alpha).
P_REF2 = 0.617455177
# Mean squared CoM displacement of a uniform in-box target from HOME_COM, over 1e6
# samples at seed 20260802. Normalising by it makes a full reach cost exactly alpha.
D_REF2 = 0.017931694
K = P_REF2 / D_REF2

ALPHA_MAX = 0.95

# Root mean squared displacement of one bone end.
POINT_SCALE = float(np.sqrt(P_REF2 / 4.0))
ENDPOINT_TOLERANCE = 0.02


def weight(alpha: ArrayLike) -> np.ndarray:
    alpha = np.asarray(alpha, dtype=float)
    return K * alpha / (1.0 - alpha)


def resolve_target(target: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Split a partial target into a pose with NaN joints filled from home, and the
    mask of joints the task scores."""
    target = np.asarray(target, dtype=float)
    mask = np.isfinite(target).astype(float)
    return np.where(mask > 0, target, HOME), mask


def _arm_mask(mask):
    # One bit per arm: the position term scores an arm's two bone ends together.
    return mask[..., ::3]


def _position_normaliser(mask):
    # Scales with the number of scored arms so that a freeze costs exactly
    # (1 - alpha) whether one arm or both are targeted. A mask that scores neither arm
    # has a zero numerator, and the floor holds the divisor at the one-arm value.
    xp = np if isinstance(mask, np.ndarray) else jnp
    return P_REF2 * xp.maximum(_arm_mask(mask).sum(-1), 1.0) / 2.0


def task_cost_from_points(points, target_points, alpha, com, mask=None):
    """Shared by both engines: pure arithmetic, valid for numpy and jax arrays alike."""
    per_arm = ((points - target_points) ** 2).sum(-1).sum(-1)
    if mask is None:
        position = per_arm.sum(-1) / P_REF2
    else:
        position = (_arm_mask(mask) * per_arm).sum(-1) / _position_normaliser(mask)
    offset = ((com - HOME_COM) ** 2).sum(-1) / D_REF2
    return (1.0 - alpha) * position + alpha * offset


def task_cost(
    q: np.ndarray, target: np.ndarray, alpha: ArrayLike, mask: np.ndarray | None = None
) -> np.ndarray:
    return task_cost_from_points(
        endpoints(q),
        endpoints(target),
        np.asarray(alpha, dtype=float),
        arm_center_of_mass(q),
        mask,
    )


def _gradient(q: np.ndarray, target: np.ndarray, alpha: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = alpha[..., None]
    offset = arm_center_of_mass(q) - HOME_COM
    com_term = np.einsum("...ij,...i->...j", com_jacobian(q), offset)
    residual = _arm_mask(mask)[..., None, None] * (endpoints(q) - endpoints(target))
    per_arm = np.einsum("...pi,...pij->...j", residual, endpoint_jacobian(q))
    position_term = per_arm.reshape(*per_arm.shape[:-2], 6) / _position_normaliser(mask)[..., None]
    return 2.0 * (1.0 - a) * position_term + 2.0 * a * com_term / D_REF2


def _starts(target: np.ndarray, restarts: int, rng: np.random.Generator) -> np.ndarray:
    clipped = np.clip(target, JOINT_LOW, JOINT_HIGH)
    home = np.broadcast_to(HOME, target.shape)
    span = JOINT_HIGH - JOINT_LOW
    random = JOINT_LOW + span * rng.random((max(restarts - 2, 0), *target.shape))
    return np.concatenate([clipped[None], home[None], random], axis=0)


def solve(
    target: ArrayLike,
    alpha: ArrayLike,
    restarts: int = 6,
    steps: int = 600,
    seed: int = 0,
) -> np.ndarray:
    target, mask = resolve_target(np.atleast_2d(np.asarray(target, dtype=float)))
    alpha = np.broadcast_to(np.asarray(alpha, dtype=float), target.shape[:-1])

    q = _starts(target, restarts, np.random.default_rng(seed))
    t = np.broadcast_to(target, q.shape)
    a = np.broadcast_to(alpha, q.shape[:-1])
    m = np.broadcast_to(mask, q.shape)

    moment = np.zeros_like(q)
    velocity = np.zeros_like(q)
    for step in range(steps):
        grad = _gradient(q, t, a, m)
        moment = 0.9 * moment + 0.1 * grad
        velocity = 0.999 * velocity + 0.001 * grad**2
        bias_m = moment / (1.0 - 0.9 ** (step + 1))
        bias_v = velocity / (1.0 - 0.999 ** (step + 1))
        rate = 0.05 * (1.0 - step / steps) ** 2
        q = np.clip(q - rate * bias_m / (np.sqrt(bias_v) + 1e-12), JOINT_LOW, JOINT_HIGH)

    best = np.argmin(task_cost(q, t, a, m), axis=0)
    return np.take_along_axis(q, best[None, ..., None], axis=0)[0]
