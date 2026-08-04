from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from arms.model import load_model

_model = load_model("ballbot")
MJX_MODEL = mjx.put_model(_model)

CONTROL_STEPS = 200
DECIMATION = 10
CONTROL_PERIOD = float(_model.opt.timestep) * DECIMATION

OBSERVATION_SIZE = 39
ACTION_SIZE = 9


def _address(joint: str) -> tuple[int, int]:
    index = mujoco.mj_name2id(_model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    return int(_model.jnt_qposadr[index]), int(_model.jnt_dofadr[index])


_BALL_QPOS, _BALL_DOF = _address("ball")
_CHASSIS_QPOS, _CHASSIS_DOF = _address("chassis")
_ARM_QPOS, _ARM_DOF = _address("arm_left_shoulder_abduction")
_DRIVE_DOF = jnp.array([_address(f"w{i}_drive")[1] for i in range(3)])

HOME = jnp.array(_model.key_qpos[0])
HOME_CTRL = jnp.array(_model.key_ctrl[0])
ARM_LOW = jnp.array(_model.jnt_range[-6:, 0])
ARM_HIGH = jnp.array(_model.jnt_range[-6:, 1])
ARM_HOME = HOME[_ARM_QPOS:]
ARM_SPAN = ARM_HIGH - ARM_LOW
WHEEL_TORQUE = float(_model.actuator_ctrlrange[0, 1])

UPRIGHT_LIMIT = float(np.cos(np.radians(30.0)))
FALL_PENALTY = 5.0
# The chassis pivots on wheel contacts about 0.16 m out, so leaning swings its origin
# off the ball centre by far more than the base ever slides.
OFFSET_SCALE = 0.05

LAMBDA_DRIFT = 0.1
LAMBDA_EFFORT = 0.02

PUSH_SPEED = 0.4
PUSH_SPIN = 0.5
ARM_JITTER = 0.1

_step_all = jax.vmap(lambda data: mjx.step(MJX_MODEL, data))
_forward_all = jax.vmap(lambda data: mjx.forward(MJX_MODEL, data))


class State(NamedTuple):
    data: mjx.Data
    action: jnp.ndarray
    fallen: jnp.ndarray
    step: jnp.ndarray
    observation: jnp.ndarray
    reward: jnp.ndarray


def _rotation(quaternion: jnp.ndarray) -> jnp.ndarray:
    """Rotation matrix of a batch of wxyz quaternions, shaped (..., 3, 3)."""
    w, x, y, z = (quaternion[..., i] for i in range(4))
    return jnp.stack(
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


def _chassis_frame(qpos: jnp.ndarray):
    """Chassis rotation and its offset from the ball centre."""
    rotation = _rotation(qpos[..., _CHASSIS_QPOS + 3 : _CHASSIS_QPOS + 7])
    offset = qpos[..., _CHASSIS_QPOS : _CHASSIS_QPOS + 3] - qpos[..., _BALL_QPOS : _BALL_QPOS + 3]
    return rotation, offset


def observe(state: State) -> jnp.ndarray:
    qpos, qvel = state.data.qpos, state.data.qvel
    rotation, offset = _chassis_frame(qpos)
    into_chassis = jnp.einsum("...ji,...j->...i", rotation, offset)
    gravity = -rotation[..., 2, :]
    ball_spin = jnp.einsum("...ji,...j->...i", rotation, qvel[..., _BALL_DOF + 3 : _BALL_DOF + 6])
    linear = jnp.einsum("...ji,...j->...i", rotation, qvel[..., _CHASSIS_DOF : _CHASSIS_DOF + 3])
    arm = qpos[..., _ARM_QPOS : _ARM_QPOS + 6]
    return jnp.concatenate(
        [
            gravity,
            qvel[..., _CHASSIS_DOF + 3 : _CHASSIS_DOF + 6] / 10.0,
            linear / 2.0,
            ball_spin / 20.0,
            into_chassis / OFFSET_SCALE,
            qvel[..., _DRIVE_DOF] / 50.0,
            2.0 * (arm - ARM_LOW) / ARM_SPAN - 1.0,
            qvel[..., _ARM_DOF : _ARM_DOF + 6] / 10.0,
            state.action,
        ],
        axis=-1,
    )


def _control(action: jnp.ndarray) -> jnp.ndarray:
    wheels = action[..., :3] * WHEEL_TORQUE
    arms = jnp.clip(ARM_HOME + action[..., 3:] * ARM_SPAN, ARM_LOW, ARM_HIGH)
    return jnp.concatenate([wheels, arms], axis=-1)


def build(push: jnp.ndarray, spin: jnp.ndarray, arm_draw: jnp.ndarray) -> State:
    """A batch of episodes from the home pose, disturbed by the given draws."""
    count = push.shape[0]
    data = jax.vmap(lambda _: mjx.make_data(MJX_MODEL))(jnp.arange(count))
    qpos = jnp.tile(HOME, (count, 1))
    qpos = qpos.at[:, _ARM_QPOS : _ARM_QPOS + 6].add(arm_draw)
    qvel = jnp.zeros((count, _model.nv))
    qvel = qvel.at[:, _BALL_DOF : _BALL_DOF + 2].set(push)
    qvel = qvel.at[:, _CHASSIS_DOF + 3 : _CHASSIS_DOF + 5].set(spin)
    data = data.replace(qpos=qpos, qvel=qvel, ctrl=jnp.tile(HOME_CTRL, (count, 1)))
    data = _forward_all(data)

    state = State(
        data=data,
        action=jnp.zeros((count, ACTION_SIZE)),
        fallen=jnp.zeros(count),
        step=jnp.zeros(count),
        observation=jnp.zeros((count, OBSERVATION_SIZE)),
        reward=jnp.zeros(count),
    )
    return state._replace(observation=observe(state))


def reset(keys: jax.Array) -> State:
    count = keys.shape[0]
    subkeys = jax.random.split(keys[0], 3)
    return build(
        jax.random.uniform(subkeys[0], (count, 2), minval=-PUSH_SPEED, maxval=PUSH_SPEED),
        jax.random.uniform(subkeys[1], (count, 2), minval=-PUSH_SPIN, maxval=PUSH_SPIN),
        jax.random.uniform(subkeys[2], (count, 6), minval=-ARM_JITTER, maxval=ARM_JITTER),
    )


def step(state: State, action: jnp.ndarray) -> State:
    control = _control(jnp.clip(action, -1.0, 1.0))

    def substep(data: mjx.Data, _):
        return _step_all(data.replace(ctrl=control)), None

    data = jax.lax.scan(substep, state.data, None, length=DECIMATION)[0]

    rotation, _ = _chassis_frame(data.qpos)
    upright = rotation[..., 2, 2]
    fallen = jnp.maximum(state.fallen, (upright < UPRIGHT_LIMIT).astype(jnp.float32))

    drift = jnp.square(data.qvel[..., _BALL_DOF : _BALL_DOF + 2]).sum(-1)
    effort = jnp.square(action[..., :3]).mean(-1)
    standing = upright - LAMBDA_DRIFT * drift - LAMBDA_EFFORT * effort
    reward = jnp.where(fallen > 0, -FALL_PENALTY, standing)

    state = state._replace(
        data=data, action=jnp.clip(action, -1.0, 1.0), fallen=fallen, step=state.step + 1.0
    )
    return state._replace(reward=reward, observation=observe(state))


reset_batch = jax.jit(reset)
step_batch = jax.jit(step)
