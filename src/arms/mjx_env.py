from typing import NamedTuple

import jax
import jax.numpy as jnp
from mujoco import mjx

from arms.env import (
    CONTROL_STEPS,
    DECIMATION,
    FINAL_CANDIDATES,
    JOINT_SPAN,
    TRAJECTORY_HARMONICS,
    build_observation,
    far_final,
    mask_from_draw,
    reference_at,
    trajectory_from_draws,
)
from arms.frontier import ALPHA_MAX, HOME, JOINT_HIGH, JOINT_LOW, task_cost_from_points
from arms.geometry import arm_center_of_mass, endpoint_velocity, endpoints
from arms.model import load_model

_model = load_model()
MJX_MODEL = mjx.put_model(_model)
KP = jnp.array(_model.actuator_gainprm[:, 0])

_LOW = jnp.array(JOINT_LOW)
_HIGH = jnp.array(JOINT_HIGH)
_HOME = jnp.array(HOME)
_SPAN = jnp.array(JOINT_SPAN)

# The decimation loop scans over a vmapped step. vmap around a per-environment scan
# would compile to a batched while-loop whose runtime is independent of batch size.
_step_all = jax.vmap(lambda data: mjx.step(MJX_MODEL, data))
_forward_all = jax.vmap(lambda data: mjx.forward(MJX_MODEL, data))


class State(NamedTuple):
    data: mjx.Data
    final: jnp.ndarray
    travel: jnp.ndarray
    amplitude: jnp.ndarray
    omega: jnp.ndarray
    phase: jnp.ndarray
    mask: jnp.ndarray
    alpha: jnp.ndarray
    target: jnp.ndarray
    target_velocity: jnp.ndarray
    command: jnp.ndarray
    step: jnp.ndarray
    observation: jnp.ndarray
    reward: jnp.ndarray


def _trajectory(state: State) -> tuple:
    return (state.final, state.travel, state.amplitude, state.omega, state.phase)


def observe(state: State) -> jnp.ndarray:
    lead = state.mask.shape[:-1]
    target_points = endpoints(state.target, xp=jnp)
    offset = endpoints(state.data.qpos, xp=jnp) - target_points
    point_velocity = endpoint_velocity(state.target, state.target_velocity, xp=jnp)
    return jnp.asarray(
        build_observation(
            state.data.qpos,
            state.data.qvel,
            target_points.reshape(*lead, 12),
            point_velocity.reshape(*lead, 12),
            state.command,
            arm_center_of_mass(state.data.qpos, xp=jnp),
            arm_center_of_mass(state.target, xp=jnp),
            state.alpha,
            1.0 - state.step / CONTROL_STEPS,
            state.mask,
            offset.reshape(*state.mask.shape[:-1], 12),
            xp=jnp,
        )
    )


def build(final, mask, alpha, travel_draw, level_draw, amp_draw, freq_draw, phase_draw) -> State:
    """Assemble a batch of episodes from explicit task and trajectory draws."""
    count = final.shape[0]
    final, travel, amplitude, omega, phase = trajectory_from_draws(
        final, mask, travel_draw, level_draw, amp_draw, freq_draw, phase_draw, xp=jnp
    )

    data = jax.vmap(lambda _: mjx.make_data(MJX_MODEL))(jnp.arange(count))
    data = data.replace(qpos=jnp.tile(_HOME, (count, 1)), qvel=jnp.zeros((count, 6)))
    data = _forward_all(data)
    data = data.replace(ctrl=jnp.clip(_HOME + data.qfrc_bias / KP, _LOW, _HIGH))

    target, target_velocity = reference_at((final, travel, amplitude, omega, phase), 0.0, xp=jnp)
    state = State(
        data=data,
        final=final,
        travel=travel,
        amplitude=amplitude,
        omega=omega,
        phase=phase,
        mask=mask,
        alpha=alpha,
        target=target,
        target_velocity=target_velocity,
        command=target,
        step=jnp.zeros(count),
        observation=jnp.zeros((count, 64)),
        reward=jnp.zeros(count),
    )
    return state._replace(observation=observe(state))


def reset(keys: jax.Array) -> State:
    count = keys.shape[0]
    subkeys = jax.random.split(keys[0], 8)
    alpha = jax.random.uniform(subkeys[1], (count,), minval=0.0, maxval=ALPHA_MAX)
    mask = jnp.asarray(mask_from_draw(jax.random.uniform(subkeys[2], (count,)), xp=jnp))
    candidates = jax.random.uniform(
        subkeys[0], (count, FINAL_CANDIDATES, 6), minval=_LOW, maxval=_HIGH
    )
    final = jnp.asarray(far_final(candidates, mask, xp=jnp))
    shape = (count, 6, TRAJECTORY_HARMONICS)
    return build(
        final,
        mask,
        alpha,
        jax.random.uniform(subkeys[3], (count,)),
        jax.random.uniform(subkeys[4], (count,)),
        jax.random.uniform(subkeys[5], shape),
        jax.random.uniform(subkeys[6], shape),
        jax.random.uniform(subkeys[7], shape),
    )


def step(state: State, action: jnp.ndarray) -> State:
    command = jnp.clip(state.target + jnp.clip(action, -1.0, 1.0) * _SPAN, _LOW, _HIGH)

    def substep(data: mjx.Data, _):
        data = data.replace(ctrl=jnp.clip(command + data.qfrc_bias / KP, _LOW, _HIGH))
        return _step_all(data), None

    data = jax.lax.scan(substep, state.data, None, length=DECIMATION)[0]

    count = state.step + 1.0
    target, target_velocity = reference_at(_trajectory(state), count, xp=jnp)
    state = state._replace(
        data=data,
        command=command,
        step=count,
        target=target,
        target_velocity=target_velocity,
    )
    reward = -task_cost_from_points(
        endpoints(data.qpos, xp=jnp),
        endpoints(target, xp=jnp),
        state.alpha,
        arm_center_of_mass(data.qpos, xp=jnp),
        state.mask,
    )
    return state._replace(reward=reward, observation=observe(state))


reset_batch = jax.jit(reset)
step_batch = jax.jit(step)
