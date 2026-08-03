from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from arms.env import CONTROL_STEPS, DECIMATION, JOINT_SPAN, build_observation, mask_from_draw
from arms.frontier import ALPHA_MAX, HOME, JOINT_HIGH, JOINT_LOW, task_cost_from_points
from arms.model import load_model

_model = load_model()
MJX_MODEL = mjx.put_model(_model)

_ARM_BODIES = np.array(
    [
        mujoco.mj_name2id(_model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in ("left_upper_arm", "left_forearm", "right_upper_arm", "right_forearm")
    ]
)
_FOREARM_BODIES = np.array(
    [
        mujoco.mj_name2id(_model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in ("left_forearm", "right_forearm")
    ]
)
FOREARM_BODIES = jnp.array(_FOREARM_BODIES)
FOREARM_LENGTH = float(-2.0 * _model.geom_pos[_model.body_geomadr[_FOREARM_BODIES[0]]][2])
ARM_MASSES = jnp.array(_model.body_mass[_ARM_BODIES])
ARM_BODIES = jnp.array(_ARM_BODIES)
TOTAL_ARM_MASS = float(ARM_MASSES.sum())
KP = jnp.array(_model.actuator_gainprm[:, 0])

_LOW = jnp.array(JOINT_LOW)
_HIGH = jnp.array(JOINT_HIGH)
_HOME = jnp.array(HOME)
_SPAN = jnp.array(JOINT_SPAN)

# The decimation loop scans over a vmapped step. vmap around a per-environment scan
# would compile to a batched while-loop whose runtime is independent of batch size.
_step_all = jax.vmap(lambda data: mjx.step(MJX_MODEL, data))
_forward_all = jax.vmap(lambda data: mjx.forward(MJX_MODEL, data))
_kinematics_all = jax.vmap(lambda data: mjx.kinematics(MJX_MODEL, data))


class State(NamedTuple):
    data: mjx.Data
    target: jnp.ndarray
    mask: jnp.ndarray
    alpha: jnp.ndarray
    target_com: jnp.ndarray
    target_points: jnp.ndarray
    command: jnp.ndarray
    step: jnp.ndarray
    observation: jnp.ndarray
    reward: jnp.ndarray


def bone_ends(data: mjx.Data) -> jnp.ndarray:
    """Elbow and wrist per arm, read from the simulator, shaped (..., arm, point, xyz)."""
    elbow = data.xpos[..., FOREARM_BODIES, :]
    rotation = data.xmat[..., FOREARM_BODIES, :, :]
    wrist = elbow - FOREARM_LENGTH * rotation[..., 2]
    return jnp.stack([elbow, wrist], axis=-2)


def center_of_mass(data: mjx.Data) -> jnp.ndarray:
    return jnp.einsum("b,...bi->...i", ARM_MASSES, data.xipos[..., ARM_BODIES, :]) / TOTAL_ARM_MASS


def target_state(target: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    count = target.shape[0]
    data = jax.vmap(lambda _: mjx.make_data(MJX_MODEL))(jnp.arange(count))
    data = data.replace(qpos=target, qvel=jnp.zeros((count, 6)))
    data = _kinematics_all(data)
    return center_of_mass(data), bone_ends(data)


def observe(state: State) -> jnp.ndarray:
    return jnp.asarray(
        build_observation(
            state.data.qpos,
            state.data.qvel,
            state.target,
            state.command,
            center_of_mass(state.data),
            state.target_com,
            state.alpha,
            1.0 - state.step / CONTROL_STEPS,
            state.mask,
            (bone_ends(state.data) - state.target_points).reshape(*state.mask.shape[:-1], 12),
            xp=jnp,
        )
    )


def reset(keys: jax.Array) -> State:
    count = keys.shape[0]
    target_key, alpha_key, mode_key = jax.random.split(keys[0], 3)
    target = jax.random.uniform(target_key, (count, 6), minval=_LOW, maxval=_HIGH)
    alpha = jax.random.uniform(alpha_key, (count,), minval=0.0, maxval=ALPHA_MAX)

    mask = jnp.asarray(mask_from_draw(jax.random.uniform(mode_key, (count,)), xp=jnp))
    # Unscored joints keep the home pose as the residual base for the action map.
    target = jnp.where(mask > 0, target, _HOME)
    target_com, target_points = target_state(target)

    data = jax.vmap(lambda _: mjx.make_data(MJX_MODEL))(jnp.arange(count))
    data = data.replace(qpos=jnp.tile(_HOME, (count, 1)), qvel=jnp.zeros((count, 6)))
    data = _forward_all(data)
    data = data.replace(ctrl=jnp.clip(_HOME + data.qfrc_bias / KP, _LOW, _HIGH))

    state = State(
        data=data,
        target=target,
        mask=mask,
        alpha=alpha,
        target_com=target_com,
        target_points=target_points,
        command=target,
        step=jnp.zeros(count),
        observation=jnp.zeros((count, 46)),
        reward=jnp.zeros(count),
    )
    return state._replace(observation=observe(state))


def step(state: State, action: jnp.ndarray) -> State:
    command = jnp.clip(state.target + jnp.clip(action, -1.0, 1.0) * _SPAN, _LOW, _HIGH)

    def substep(data: mjx.Data, _):
        data = data.replace(ctrl=jnp.clip(command + data.qfrc_bias / KP, _LOW, _HIGH))
        return _step_all(data), None

    data = jax.lax.scan(substep, state.data, None, length=DECIMATION)[0]
    # mjx.step integrates after computing kinematics, so xipos still describes the
    # pre-integration pose. Refresh it or the CoM lags qpos by one physics step.
    data = _kinematics_all(data)

    state = state._replace(data=data, command=command, step=state.step + 1.0)
    reward = -task_cost_from_points(
        bone_ends(data), state.target_points, state.alpha, center_of_mass(data), state.mask
    )
    return state._replace(reward=reward, observation=observe(state))


reset_batch = jax.jit(reset)
step_batch = jax.jit(step)
