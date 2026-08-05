from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from arms.frontier import ENDPOINT_TOLERANCE, POINT_SCALE, _arm_mask, _position_normaliser
from arms.geometry import endpoints
from arms.model import load_model

_model = load_model("ballbot")
MJX_MODEL = mjx.put_model(_model)

CONTROL_STEPS = 200
DECIMATION = 10
CONTROL_PERIOD = float(_model.opt.timestep) * DECIMATION

OBSERVATION_SIZE = 68
ACTION_SIZE = 9


def _address(joint: str) -> tuple[int, int]:
    index = mujoco.mj_name2id(_model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    return int(_model.jnt_qposadr[index]), int(_model.jnt_dofadr[index])


_BALL_QPOS, _BALL_DOF = _address("ball")
_CHASSIS_QPOS, _CHASSIS_DOF = _address("chassis")
ARM_QPOS, _ARM_DOF = _address("arm_left_shoulder_abduction")
_DRIVE_DOF = np.array([_address(f"w{i}_drive")[1] for i in range(3)])


def _body(name: str) -> int:
    return mujoco.mj_name2id(_model, mujoco.mjtObj.mjOBJ_BODY, name)


def _geom_radius(name: str) -> float:
    return float(_model.geom_size[mujoco.mj_name2id(_model, mujoco.mjtObj.mjOBJ_GEOM, name)][0])


HUB_LOCAL = np.stack([_model.body_pos[_body(f"w{i}_hub")] for i in range(3)])
SEATED = (
    _geom_radius("ball")
    + float(np.linalg.norm(_model.body_pos[_body("w0_roller0")]))
    + _geom_radius("w0_roller0")
)

HOME = np.array(_model.key_qpos[0])
HOME_CTRL = np.array(_model.key_ctrl[0])
ARM_LOW = _model.jnt_range[-6:, 0].copy()
ARM_HIGH = _model.jnt_range[-6:, 1].copy()
ARM_HOME = HOME[ARM_QPOS:]
ARM_SPAN = ARM_HIGH - ARM_LOW
HOME_POINTS = endpoints(ARM_HOME).reshape(12)
WHEEL_TORQUE = float(_model.actuator_ctrlrange[0, 1])

UPRIGHT_LIMIT = float(np.cos(np.radians(30.0)))
# All three wheels stay within a millimetre of the ball through any recoverable lean,
# and the farthest one runs to hundreds of millimetres once the ball is away.
SEAT_LIMIT = 0.010
FALL_PENALTY = 5.0
OFFSET_SCALE = 0.05

LAMBDA_DRIFT = 0.1
LAMBDA_STATION = 0.1
STATION_SCALE = 1.0
LAMBDA_EFFORT = 0.02
# A target left completely unreached costs about this much per step.
LAMBDA_REACH = 0.5

PUSH_SPEED = 0.4
PUSH_SPIN = 0.5
ARM_JITTER = 0.1

_step_all = jax.vmap(lambda data: mjx.step(MJX_MODEL, data))
_forward_all = jax.vmap(lambda data: mjx.forward(MJX_MODEL, data))


class State(NamedTuple):
    data: mjx.Data
    action: jnp.ndarray
    target: jnp.ndarray
    mask: jnp.ndarray
    origin: jnp.ndarray
    fallen: jnp.ndarray
    step: jnp.ndarray
    observation: jnp.ndarray
    reward: jnp.ndarray


def _rotation(quaternion, xp=jnp):
    """Rotation matrix of wxyz quaternions, shaped (..., 3, 3)."""
    w, x, y, z = (quaternion[..., i] for i in range(4))
    return xp.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    ).reshape(*quaternion.shape[:-1], 3, 3)


def _chassis_frame(qpos, xp=jnp):
    """Chassis rotation and its offset from the ball centre."""
    rotation = _rotation(qpos[..., _CHASSIS_QPOS + 3 : _CHASSIS_QPOS + 7], xp)
    offset = qpos[..., _CHASSIS_QPOS : _CHASSIS_QPOS + 3] - qpos[..., _BALL_QPOS : _BALL_QPOS + 3]
    return rotation, offset


def build_observation(qpos, qvel, action, target, mask, origin, xp=jnp):
    """Shared by both engines: pure arithmetic, valid for numpy and jax arrays alike."""
    rotation, offset = _chassis_frame(qpos, xp)
    into_chassis = xp.einsum("...ji,...j->...i", rotation, offset)
    gravity = -rotation[..., 2, :]
    ball_spin = xp.einsum("...ji,...j->...i", rotation, qvel[..., _BALL_DOF + 3 : _BALL_DOF + 6])
    linear = xp.einsum("...ji,...j->...i", rotation, qvel[..., _CHASSIS_DOF : _CHASSIS_DOF + 3])
    arm = qpos[..., ARM_QPOS : ARM_QPOS + 6]
    lead = mask.shape[:-1]
    points = endpoints(arm, xp).reshape(*lead, 12)
    target_points = endpoints(target, xp).reshape(*lead, 12)
    arm_bits = xp.repeat(_arm_mask(mask), 6, -1)
    wander = xp.einsum("...ji,...j->...i", rotation, station(qpos, origin, xp))
    return xp.concatenate(
        [
            gravity,
            qvel[..., _CHASSIS_DOF + 3 : _CHASSIS_DOF + 6] / 10.0,
            linear / 2.0,
            ball_spin / 20.0,
            into_chassis / OFFSET_SCALE,
            qvel[..., _DRIVE_DOF] / 50.0,
            2.0 * (arm - ARM_LOW) / ARM_SPAN - 1.0,
            qvel[..., _ARM_DOF : _ARM_DOF + 6] / 10.0,
            action,
            arm_bits * (target_points - HOME_POINTS) / POINT_SCALE,
            arm_bits * xp.clip((points - target_points) / ENDPOINT_TOLERANCE, -1.0, 1.0),
            xp.stack([mask[..., 0], mask[..., 3]], axis=-1),
            wander / STATION_SCALE,
        ],
        axis=-1,
    )


def station(qpos, origin, xp=jnp):
    """Ball displacement from where the episode started, as a horizontal world vector."""
    moved = qpos[..., _BALL_QPOS : _BALL_QPOS + 2] - origin
    return xp.concatenate([moved, xp.zeros_like(moved[..., :1])], axis=-1)


def mask_from_draw(draw, xp=jnp):
    """Uniform draw to a per-joint scoring mask, a quarter each to neither arm, the left,
    the right, and both."""
    left = xp.where((draw >= 0.25) & (draw < 0.5) | (draw >= 0.75), 1.0, 0.0)[..., None]
    right = xp.where(draw >= 0.5, 1.0, 0.0)[..., None]
    return xp.concatenate([xp.repeat(left, 3, -1), xp.repeat(right, 3, -1)], axis=-1)


def reach_cost(arm, target, mask, xp=jnp):
    """Squared bone-end distance to the target, normalised so a frozen arm costs about one."""
    per_arm = ((endpoints(arm, xp) - endpoints(target, xp)) ** 2).sum(-1).sum(-1)
    return (_arm_mask(mask) * per_arm).sum(-1) / _position_normaliser(mask)


def reach_error_mm(arm, target, mask, xp=jnp):
    """Mean distance from each scored bone end to where the target puts it, in mm."""
    distance = xp.linalg.norm(endpoints(arm, xp) - endpoints(target, xp), axis=-1)
    arms = _arm_mask(mask)
    return 1000.0 * (arms * distance.sum(-1)).sum(-1) / xp.maximum(2.0 * arms.sum(-1), 1.0)


def seat_gap(qpos, xp=jnp):
    """Distance from the farthest wheel to the ball surface, negative while seated."""
    rotation, _ = _chassis_frame(qpos, xp)
    hubs = qpos[..., _CHASSIS_QPOS : _CHASSIS_QPOS + 3][..., None, :] + xp.einsum(
        "...ij,kj->...ki", rotation, HUB_LOCAL
    )
    ball = qpos[..., _BALL_QPOS : _BALL_QPOS + 3][..., None, :]
    return xp.linalg.norm(hubs - ball, axis=-1).max(-1) - SEATED


def has_fallen(qpos, xp=jnp):
    rotation, _ = _chassis_frame(qpos, xp)
    return (rotation[..., 2, 2] < UPRIGHT_LIMIT) | (seat_gap(qpos, xp) > SEAT_LIMIT)


def observe(state: State) -> jnp.ndarray:
    return build_observation(
        state.data.qpos, state.data.qvel, state.action, state.target, state.mask, state.origin
    )


def control(action, xp=jnp):
    """Shared by both engines: wheel torques, then arm servo targets off the home pose."""
    wheels = action[..., :3] * WHEEL_TORQUE
    arms = xp.clip(ARM_HOME + action[..., 3:] * ARM_SPAN, ARM_LOW, ARM_HIGH)
    return xp.concatenate([wheels, arms], axis=-1)


def build(push, spin, arm_draw, target_draw, mode_draw) -> State:
    """A batch of episodes from the home pose, with disturbances and arm targets set by the
    given draws."""
    count = push.shape[0]
    mask = mask_from_draw(mode_draw, xp=jnp)
    target = jnp.where(mask > 0, ARM_LOW + target_draw * ARM_SPAN, jnp.asarray(ARM_HOME))
    data = jax.vmap(lambda _: mjx.make_data(MJX_MODEL))(jnp.arange(count))
    qpos = jnp.tile(jnp.asarray(HOME), (count, 1))
    qpos = qpos.at[:, ARM_QPOS : ARM_QPOS + 6].add(arm_draw)
    qvel = jnp.zeros((count, _model.nv))
    qvel = qvel.at[:, _BALL_DOF : _BALL_DOF + 2].set(push)
    qvel = qvel.at[:, _CHASSIS_DOF + 3 : _CHASSIS_DOF + 5].set(spin)
    data = data.replace(qpos=qpos, qvel=qvel, ctrl=jnp.tile(jnp.asarray(HOME_CTRL), (count, 1)))
    data = _forward_all(data)

    state = State(
        data=data,
        action=jnp.zeros((count, ACTION_SIZE)),
        target=target,
        mask=mask,
        origin=qpos[:, _BALL_QPOS : _BALL_QPOS + 2],
        fallen=jnp.zeros(count),
        step=jnp.zeros(count),
        observation=jnp.zeros((count, OBSERVATION_SIZE)),
        reward=jnp.zeros(count),
    )
    return state._replace(observation=observe(state))


def reset(keys: jax.Array) -> State:
    count = keys.shape[0]
    subkeys = jax.random.split(keys[0], 5)
    return build(
        jax.random.uniform(subkeys[0], (count, 2), minval=-PUSH_SPEED, maxval=PUSH_SPEED),
        jax.random.uniform(subkeys[1], (count, 2), minval=-PUSH_SPIN, maxval=PUSH_SPIN),
        jax.random.uniform(subkeys[2], (count, 6), minval=-ARM_JITTER, maxval=ARM_JITTER),
        jax.random.uniform(subkeys[3], (count, 6)),
        jax.random.uniform(subkeys[4], (count,)),
    )


def step(state: State, action: jnp.ndarray) -> State:
    command = control(jnp.clip(action, -1.0, 1.0))

    def substep(data: mjx.Data, _):
        return _step_all(data.replace(ctrl=command)), None

    data = jax.lax.scan(substep, state.data, None, length=DECIMATION)[0]

    upright = _chassis_frame(data.qpos)[0][..., 2, 2]
    fallen = jnp.maximum(state.fallen, has_fallen(data.qpos).astype(jnp.float32))

    drift = jnp.square(data.qvel[..., _BALL_DOF : _BALL_DOF + 2]).sum(-1)
    wander = jnp.square(station(data.qpos, state.origin)).sum(-1)
    effort = jnp.square(action[..., :3]).mean(-1)
    reach = reach_cost(data.qpos[..., ARM_QPOS : ARM_QPOS + 6], state.target, state.mask)
    standing = (
        upright
        - LAMBDA_DRIFT * drift
        - LAMBDA_STATION * wander
        - LAMBDA_EFFORT * effort
        - LAMBDA_REACH * reach
    )
    reward = jnp.where(fallen > 0, -FALL_PENALTY, standing)

    state = state._replace(
        data=data, action=jnp.clip(action, -1.0, 1.0), fallen=fallen, step=state.step + 1.0
    )
    return state._replace(reward=reward, observation=observe(state))


reset_batch = jax.jit(reset)
step_batch = jax.jit(step)
