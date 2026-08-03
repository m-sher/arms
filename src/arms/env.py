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
    resolve_target,
    task_cost,
)
from arms.geometry import arm_center_of_mass, endpoints
from arms.model import load_model

HOME_KEYFRAME = "home"
REST_KEYFRAME = "rest"

CONTROL_STEPS = 200
DECIMATION = 10
VELOCITY_SCALE = 2.0
ENDPOINT_TOLERANCE = 0.02

JOINT_SPAN = JOINT_HIGH - JOINT_LOW
JOINT_MID = 0.5 * (JOINT_HIGH + JOINT_LOW)
D_REF = float(np.sqrt(D_REF2))

OBSERVATION_SIZE = 46


def mask_from_draw(draw, xp=np):
    """Turn a uniform draw into a per-joint scoring mask.

    Half the episodes score both arms, a quarter each score one arm alone with the
    other left free to counterweight.
    """
    left = xp.where((draw < 0.25) | (draw >= 0.5), 1.0, 0.0)[..., None]
    right = xp.where(draw >= 0.25, 1.0, 0.0)[..., None]
    return xp.concatenate([xp.repeat(left, 3, -1), xp.repeat(right, 3, -1)], axis=-1)


def build_observation(
    q, qvel, target, command, com, target_com, alpha, remaining, mask, offset, xp=np
):
    """Shared by both engines: pure arithmetic, valid for numpy and jax arrays alike.

    `offset` is the bone-end position error the task scores, flattened per arm.
    Unscored arms have their target and error channels zeroed, and the two trailing
    bits say which arms are scored, so a zeroed channel is never mistaken for a real
    mid-range target.
    """
    arm_mask = xp.repeat(mask[..., ::3], 6, -1)
    return xp.concatenate(
        [
            2.0 * (q - JOINT_MID) / JOINT_SPAN,
            qvel / VELOCITY_SCALE,
            mask * 2.0 * (target - JOINT_MID) / JOINT_SPAN,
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

        self.target = HOME.copy()
        self.mask = np.ones(6)
        self.alpha = 0.0
        self._target_com = HOME_COM.copy()
        self._target_points = endpoints(HOME)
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
        # NaN entries in the target mark joints the task does not score; that arm is
        # free to move however it likes, typically as a counterweight.
        self.target, self.mask = resolve_target(
            np.asarray(target, dtype=float)
            if target is not None
            else self.np_random.uniform(JOINT_LOW, JOINT_HIGH)
        )
        alpha = options.get("alpha")
        self.alpha = float(alpha) if alpha is not None else self.np_random.uniform(0.0, ALPHA_MAX)

        self._target_com = arm_center_of_mass(self.target)
        self._target_points = endpoints(self.target)
        self.command = self.target.copy()
        self._step = 0
        return self._observe(), self._info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.command = np.clip(self.target + action * JOINT_SPAN, JOINT_LOW, JOINT_HIGH)

        for _ in range(DECIMATION):
            self.data.ctrl[:] = self._feedforward(self.command)
            mujoco.mj_step(self.model, self.data)

        self._step += 1
        reward = -float(task_cost(self.data.qpos, self.target, self.alpha, self.mask))
        terminated = not np.all(np.isfinite(self.data.qpos))
        truncated = self._step >= CONTROL_STEPS
        return self._observe(), reward, terminated, truncated, self._info()

    def render(self) -> None:
        raise NotImplementedError

    def arm_center_of_mass(self) -> np.ndarray:
        return arm_center_of_mass(self.data.qpos)

    def _feedforward(self, command: np.ndarray) -> np.ndarray:
        return np.clip(command + self.data.qfrc_bias / self._kp, JOINT_LOW, JOINT_HIGH)

    def _observe(self) -> np.ndarray:
        offset = endpoints(self.data.qpos) - self._target_points
        return build_observation(
            self.data.qpos,
            self.data.qvel,
            self.target,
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
        arms = self.mask[::3]
        return {
            "alpha": self.alpha,
            "position_error_mm": float(1000 * (arms[:, None] * error).sum() / (2 * arms.sum())),
            "com_offset": float(np.linalg.norm(offset)),
            "task_cost": float(task_cost(self.data.qpos, self.target, self.alpha, self.mask)),
        }
