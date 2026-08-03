import numpy as np
from numpy.typing import ArrayLike

TORSO_CENTER = np.array([0.0, 0.0, 1.0])
TORSO_HALF = np.array([0.09, 0.09, 0.25])
SHOULDER = TORSO_CENTER + np.array([[-0.13, 0.15, 0.0], [-0.13, -0.15, 0.0]])
ABDUCTION_SIGN = np.array([1.0, -1.0])

UPPER_LENGTH = 0.3
FOREARM_LENGTH = 0.26
UPPER_RADIUS = 0.035
FOREARM_RADIUS = 0.03
UPPER_COM = 0.15
FOREARM_COM = 0.13
UPPER_MASS = 1.3341297
FOREARM_MASS = 0.8482300
ARM_MASS = 2.0 * (UPPER_MASS + FOREARM_MASS)

_TERNARY_ITERATIONS = 60


def _rot_x(angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([o, z, z, z, c, -s, z, s, c], axis=-1).reshape(*c.shape, 3, 3)


def _rot_y(angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([c, z, s, z, o, z, -s, z, c], axis=-1).reshape(*c.shape, 3, 3)


def frames(q: ArrayLike) -> dict[str, np.ndarray]:
    q = np.asarray(q, dtype=float)
    abduction = q[..., 0::3] * ABDUCTION_SIGN
    flexion = q[..., 1::3]
    elbow = q[..., 2::3]

    upper = _rot_x(abduction) @ _rot_y(-flexion)
    forearm = upper @ _rot_y(-elbow)

    shoulder = np.broadcast_to(SHOULDER, upper.shape[:-1])
    elbow_pos = shoulder - UPPER_LENGTH * upper[..., 2]
    wrist = elbow_pos - FOREARM_LENGTH * forearm[..., 2]
    return {
        "shoulder": shoulder,
        "elbow": elbow_pos,
        "wrist": wrist,
        "upper_com": shoulder - UPPER_COM * upper[..., 2],
        "forearm_com": elbow_pos - FOREARM_COM * forearm[..., 2],
        "abduction_rot": _rot_x(abduction),
        "upper_rot": upper,
    }


def arm_center_of_mass(q: ArrayLike) -> np.ndarray:
    f = frames(q)
    weighted = UPPER_MASS * f["upper_com"] + FOREARM_MASS * f["forearm_com"]
    return weighted.sum(axis=-2) / ARM_MASS


def endpoints(q: ArrayLike) -> np.ndarray:
    """The moving ends of the two bones per arm, shaped (..., arm, point, xyz).

    The shoulder is the third bone end, but the torso is welded to the world so it
    never moves and would contribute nothing to a position error.
    """
    f = frames(q)
    return np.stack([f["elbow"], f["wrist"]], axis=-2)


def _link_jacobian(f: dict[str, np.ndarray], point: np.ndarray, on_forearm: bool) -> np.ndarray:
    """Jacobian of a point rigidly attached to one arm, against that arm's three joints."""
    axis_abduction = np.broadcast_to(
        ABDUCTION_SIGN[:, None] * np.array([1.0, 0.0, 0.0]), point.shape
    )
    from_shoulder = point - f["shoulder"]
    elbow_column = (
        np.cross(-f["upper_rot"][..., 1], point - f["elbow"])
        if on_forearm
        else np.zeros_like(point)
    )
    columns = [
        np.cross(axis_abduction, from_shoulder),
        np.cross(-f["abduction_rot"][..., 1], from_shoulder),
        elbow_column,
    ]
    return np.stack(columns, axis=-1)


def endpoint_jacobian(q: ArrayLike) -> np.ndarray:
    """Shaped (..., arm, point, xyz, joint), against that arm's own three joints."""
    f = frames(q)
    return np.stack(
        [_link_jacobian(f, f["elbow"], False), _link_jacobian(f, f["wrist"], True)], axis=-3
    )


def com_jacobian(q: ArrayLike) -> np.ndarray:
    f = frames(q)
    upper = UPPER_MASS * _link_jacobian(f, f["upper_com"], False)
    forearm = FOREARM_MASS * _link_jacobian(f, f["forearm_com"], True)
    per_arm = (upper + forearm) / ARM_MASS
    return np.concatenate([per_arm[..., 0, :, :], per_arm[..., 1, :, :]], axis=-1)


def _box_distance(point: np.ndarray) -> np.ndarray:
    offset = np.abs(point - TORSO_CENTER) - TORSO_HALF
    outside = np.linalg.norm(np.maximum(offset, 0.0), axis=-1)
    return outside + np.minimum(offset.max(axis=-1), 0.0)


def _segment_box_distance(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    # The torso is convex, so its signed distance is convex along the segment and
    # ternary search converges to the true minimum rather than a local one.
    lo = np.zeros(start.shape[:-1])
    hi = np.ones(start.shape[:-1])
    direction = end - start
    for _ in range(_TERNARY_ITERATIONS):
        third = (hi - lo) / 3.0
        a, b = lo + third, hi - third
        fa = _box_distance(start + a[..., None] * direction)
        fb = _box_distance(start + b[..., None] * direction)
        lower = fa < fb
        lo = np.where(lower, lo, a)
        hi = np.where(lower, b, hi)
    mid = 0.5 * (lo + hi)
    return _box_distance(start + mid[..., None] * direction)


def _segment_segment_distance(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> np.ndarray:
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    b = (d1 * d2).sum(-1)
    c = (d1 * r).sum(-1)
    f = (d2 * r).sum(-1)
    denom = a * e - b * b
    s = np.where(
        denom > 1e-12, np.clip((b * f - c * e) / np.where(denom > 1e-12, denom, 1.0), 0.0, 1.0), 0.0
    )
    t = np.clip((b * s + f) / e, 0.0, 1.0)
    s = np.clip((b * t - c) / a, 0.0, 1.0)
    closest = (p1 + s[..., None] * d1) - (p2 + t[..., None] * d2)
    return np.linalg.norm(closest, axis=-1)


def clearance(q: ArrayLike) -> np.ndarray:
    f = frames(q)
    shoulder, elbow, wrist = f["shoulder"], f["elbow"], f["wrist"]

    torso_gaps = np.stack(
        [
            _segment_box_distance(shoulder[..., 0, :], elbow[..., 0, :]) - UPPER_RADIUS,
            _segment_box_distance(shoulder[..., 1, :], elbow[..., 1, :]) - UPPER_RADIUS,
            _segment_box_distance(elbow[..., 0, :], wrist[..., 0, :]) - FOREARM_RADIUS,
            _segment_box_distance(elbow[..., 1, :], wrist[..., 1, :]) - FOREARM_RADIUS,
        ],
        axis=-1,
    )

    left = [
        (shoulder[..., 0, :], elbow[..., 0, :], UPPER_RADIUS),
        (elbow[..., 0, :], wrist[..., 0, :], FOREARM_RADIUS),
    ]
    right = [
        (shoulder[..., 1, :], elbow[..., 1, :], UPPER_RADIUS),
        (elbow[..., 1, :], wrist[..., 1, :], FOREARM_RADIUS),
    ]
    cross_gaps = np.stack(
        [
            _segment_segment_distance(ls, le, rs, re) - (lr + rr)
            for ls, le, lr in left
            for rs, re, rr in right
        ],
        axis=-1,
    )

    return np.minimum(torso_gaps.min(axis=-1), cross_gaps.min(axis=-1))
