from typing import Any

import gymnasium
import mujoco
import numpy as np

from arms.frontier import (
    ALPHA_MAX,
    D_REF2,
    HOME,
    HOME_COM,
    JOINT_HIGH,
    JOINT_LOW,
    P_REF2,
    resolve_target,
    task_cost,
)
from arms.geometry import arm_center_of_mass, endpoint_velocity, endpoints
from arms.model import load_model

HOME_KEYFRAME = "home"
REST_KEYFRAME = "rest"

CONTROL_STEPS = 200
DECIMATION = 10
CONTROL_PERIOD = 0.02
VELOCITY_SCALE = 2.0
ENDPOINT_TOLERANCE = 0.02

TRAJECTORY_HARMONICS = 2
SPEED_RANGE = (0.5, 4.0)
TRAVEL_CLIP = (0.4, 2.0)
FINAL_CANDIDATES = 3
NOISE_FREQUENCY = (0.25, 1.0)
NOISE_LIMIT = 0.3
REFERENCE_SPEED_SCALE = 3.0

JOINT_SPAN = JOINT_HIGH - JOINT_LOW
JOINT_MID = 0.5 * (JOINT_HIGH + JOINT_LOW)
D_REF = float(np.sqrt(D_REF2))
HOME_POINTS = endpoints(HOME)
POINT_SCALE = float(np.sqrt(P_REF2 / 4.0))
POINT_SPEED_SCALE = 2.0

OBSERVATION_SIZE = 64


def mask_from_draw(draw, xp=np):
    """Turn a uniform draw into a per-joint scoring mask.

    Half the episodes score both arms, a quarter each score one arm alone with the
    other left free to counterweight.
    """
    left = xp.where((draw < 0.25) | (draw >= 0.5), 1.0, 0.0)[..., None]
    right = xp.where(draw >= 0.25, 1.0, 0.0)[..., None]
    return xp.concatenate([xp.repeat(left, 3, -1), xp.repeat(right, 3, -1)], axis=-1)


def far_final(candidates, mask, xp=np):
    """Pick, per episode, the candidate final target that binds the sweep hardest:
    the one whose largest scored-joint distance from home is greatest."""
    distance = (xp.abs(candidates - HOME) * mask[..., None, :]).max(-1)
    pick = xp.argmax(distance, axis=-1)
    return xp.take_along_axis(candidates, pick[..., None, None], axis=-2).squeeze(-2)


def trajectory_from_draws(
    final, mask, speed_draw, level_draw, amp_draw, freq_draw, phase_draw, xp=np
):
    """Build reference-trajectory parameters from uniform [0, 1) draws.

    The reference sweeps from home to the final target and then holds it, with
    harmonic noise on the way. Travel time comes from a drawn peak sweep speed, so a
    farther target means a faster reference rather than a longer trip. Amplitudes are
    budgeted against each joint's distance from the box edge along the sweep, so the
    reference never leaves the certified joint range. Unscored joints hold home.
    """
    final = xp.where(mask > 0, final, HOME)
    level_draw = xp.asarray(level_draw)
    speed = SPEED_RANGE[0] + speed_draw * (SPEED_RANGE[1] - SPEED_RANGE[0])
    distance = (mask * xp.abs(final - HOME)).max(-1)
    # A smoothstep peaks at 1.5x its average rate, so this puts the fastest joint's
    # peak rate at the drawn speed.
    travel = xp.clip(1.5 * distance / speed, TRAVEL_CLIP[0], TRAVEL_CLIP[1])
    omega = (
        2.0 * np.pi * (NOISE_FREQUENCY[0] + freq_draw * (NOISE_FREQUENCY[1] - NOISE_FREQUENCY[0]))
    )
    phase = 2.0 * np.pi * phase_draw

    low = xp.minimum(HOME, final)
    high = xp.maximum(HOME, final)
    budget = xp.minimum(xp.minimum(low - JOINT_LOW, JOINT_HIGH - high), NOISE_LIMIT)
    weight = amp_draw / (amp_draw.sum(-1, keepdims=True) + 1e-9)
    amplitude = mask[..., None] * weight * (level_draw[..., None, None] * budget[..., None])
    return final, travel, amplitude, omega, phase


def reference_at(params, step, xp=np):
    """The reference pose and velocity at a control step, from trajectory parameters.

    The sweep is a smoothstep, so reference velocity is zero at departure and at
    arrival, and the noise window sin(pi s) vanishes at both ends: intermediate
    targets are noisy, the final target is exact.
    """
    final, travel, amplitude, omega, phase = params
    time = xp.asarray(step) * CONTROL_PERIOD
    progress = xp.clip(time / travel, 0.0, 1.0)
    blend = progress * progress * (3.0 - 2.0 * progress)
    blend_rate = 6.0 * progress * (1.0 - progress) / travel

    window = xp.sin(np.pi * progress)
    window_rate = np.pi * xp.cos(np.pi * progress) / travel * (progress < 1.0)

    angle = omega * time[..., None, None] + phase
    harmonic = (amplitude * xp.sin(angle)).sum(-1)
    harmonic_rate = (amplitude * omega * xp.cos(angle)).sum(-1)

    sweep = HOME + (final - HOME) * blend[..., None]
    pose = sweep + window[..., None] * harmonic
    velocity = (
        (final - HOME) * blend_rate[..., None]
        + window_rate[..., None] * harmonic
        + window[..., None] * harmonic_rate
    )
    return pose, velocity


def build_observation(
    q,
    qvel,
    target_points,
    target_point_velocity,
    command,
    com,
    target_com,
    alpha,
    remaining,
    mask,
    offset,
    xp=np,
):
    """Shared by both engines: pure arithmetic, valid for numpy and jax arrays alike.

    The target enters as bone-end positions and velocities, the same quantities the
    task scores, flattened per arm like `offset`, the bone-end error. Unscored arms
    have their target and error channels zeroed, and the two trailing bits say which
    arms are scored, so a zeroed channel is never mistaken for a real mid-range
    target.
    """
    arm_mask = xp.repeat(mask[..., ::3], 6, -1)
    home_points = HOME_POINTS.reshape(12)
    return xp.concatenate(
        [
            2.0 * (q - JOINT_MID) / JOINT_SPAN,
            qvel / VELOCITY_SCALE,
            arm_mask * (target_points - home_points) / POINT_SCALE,
            arm_mask * target_point_velocity / POINT_SPEED_SCALE,
            arm_mask * xp.clip(offset / ENDPOINT_TOLERANCE, -1.0, 1.0),
            (com - HOME_COM) / D_REF,
            (target_com - HOME_COM) / D_REF,
            2.0 * (command - JOINT_MID) / JOINT_SPAN,
            xp.stack([alpha, remaining, mask[..., 0], mask[..., 3]], axis=-1),
        ],
        axis=-1,
    )


class ArmsEnv(gymnasium.Env):
    def __init__(self, keyframe: str = HOME_KEYFRAME) -> None:
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        self._keyframe = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
        self._kp = self.model.actuator_gainprm[:, 0].copy()

        self.observation_space = gymnasium.spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBSERVATION_SIZE,), dtype=np.float32
        )
        self.action_space = gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)

        self.final = HOME.copy()
        self.mask = np.ones(6)
        self.alpha = 0.0
        self._params = trajectory_from_draws(
            HOME,
            self.mask,
            np.float64(0.0),
            np.float64(0.0),
            np.ones(TRAJECTORY_HARMONICS),
            np.zeros(TRAJECTORY_HARMONICS),
            np.zeros(TRAJECTORY_HARMONICS),
        )
        self.target = HOME.copy()
        self.target_velocity = np.zeros(6)
        self.command = HOME.copy()
        self._step = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        mujoco.mj_resetDataKeyframe(self.model, self.data, self._keyframe)
        mujoco.mj_forward(self.model, self.data)
        # Commanding the gravity bias holds qpos exactly at the keyframe, so the latched
        # start CoM is the keyframe pose's own.
        self.data.ctrl[:] = self._feedforward(self.data.qpos)

        target = options.get("target")
        if target is None:
            mask = mask_from_draw(np.float64(self.np_random.random()))
            candidates = self.np_random.uniform(JOINT_LOW, JOINT_HIGH, (FINAL_CANDIDATES, 6))
            target = far_final(candidates, mask)
            target[mask == 0] = np.nan
        # NaN entries in the final target mark joints the task does not score; that arm
        # is free to move however it likes, typically as a counterweight.
        self.final, self.mask = resolve_target(np.asarray(target, dtype=float))
        alpha = options.get("alpha")
        self.alpha = float(alpha) if alpha is not None else self.np_random.uniform(0.0, ALPHA_MAX)

        noise = options.get("noise")
        shape = (6, TRAJECTORY_HARMONICS)
        self._params = trajectory_from_draws(
            self.final,
            self.mask,
            np.float64(self.np_random.random()),
            np.float64(self.np_random.random() if noise is None else noise),
            self.np_random.random(shape),
            self.np_random.random(shape),
            self.np_random.random(shape),
        )
        self._step = 0
        self._retarget()
        self.command = self.target.copy()
        return self._observe(), self._info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.command = np.clip(self.target + action * JOINT_SPAN, JOINT_LOW, JOINT_HIGH)

        for _ in range(DECIMATION):
            self.data.ctrl[:] = self._feedforward(self.command)
            mujoco.mj_step(self.model, self.data)

        self._step += 1
        self._retarget()
        reward = -float(task_cost(self.data.qpos, self.target, self.alpha, self.mask))
        terminated = not np.all(np.isfinite(self.data.qpos))
        truncated = self._step >= CONTROL_STEPS
        return self._observe(), reward, terminated, truncated, self._info()

    def render(self) -> None:
        raise NotImplementedError

    def arm_center_of_mass(self) -> np.ndarray:
        return arm_center_of_mass(self.data.qpos)

    def _retarget(self) -> None:
        self.target, self.target_velocity = reference_at(self._params, np.float64(self._step))
        self._target_com = arm_center_of_mass(self.target)
        self._target_points = endpoints(self.target)

    def _feedforward(self, command: np.ndarray) -> np.ndarray:
        return np.clip(command + self.data.qfrc_bias / self._kp, JOINT_LOW, JOINT_HIGH)

    def _observe(self) -> np.ndarray:
        offset = endpoints(self.data.qpos) - self._target_points
        point_velocity = endpoint_velocity(self.target, self.target_velocity)
        return build_observation(
            self.data.qpos,
            self.data.qvel,
            self._target_points.reshape(12),
            point_velocity.reshape(12),
            self.command,
            arm_center_of_mass(self.data.qpos),
            self._target_com,
            np.float64(self.alpha),
            np.float64(1.0 - self._step / CONTROL_STEPS),
            self.mask,
            offset.reshape(12),
        ).astype(np.float32)

    def _info(self) -> dict[str, Any]:
        offset = arm_center_of_mass(self.data.qpos) - HOME_COM
        error = np.linalg.norm(endpoints(self.data.qpos) - self._target_points, axis=-1)
        final_error = np.linalg.norm(endpoints(self.data.qpos) - endpoints(self.final), axis=-1)
        arms = self.mask[::3]
        scored = 2 * arms.sum()
        return {
            "alpha": self.alpha,
            "position_error_mm": float(1000 * (arms[:, None] * error).sum() / scored),
            "final_error_mm": float(1000 * (arms[:, None] * final_error).sum() / scored),
            "com_offset": float(np.linalg.norm(offset)),
            "task_cost": float(task_cost(self.data.qpos, self.target, self.alpha, self.mask)),
        }
