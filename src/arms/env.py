from typing import Any

import gymnasium
import mujoco
import numpy as np

from arms.model import load_model

HOME_KEYFRAME = "home"
ARM_BODIES = ("left_upper_arm", "left_forearm", "right_upper_arm", "right_forearm")


class ArmsEnv(gymnasium.Env):
    def __init__(self) -> None:
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        self._home = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, HOME_KEYFRAME)
        self._arm_bodies = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in ARM_BODIES
        ]
        self._arm_mass = self.model.body_mass[self._arm_bodies]
        self.observation_space = gymnasium.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.model.nq + self.model.nv,),
            dtype=np.float64,
        )
        self.action_space = gymnasium.spaces.Box(
            low=self.model.actuator_ctrlrange[:, 0],
            high=self.model.actuator_ctrlrange[:, 1],
            dtype=np.float64,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home)
        mujoco.mj_forward(self.model, self.data)
        return self._observe(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        raise NotImplementedError

    def render(self) -> None:
        raise NotImplementedError

    def arm_center_of_mass(self) -> np.ndarray:
        return self._arm_mass @ self.data.xipos[self._arm_bodies] / self._arm_mass.sum()

    def _observe(self) -> np.ndarray:
        return np.concatenate([self.data.qpos, self.data.qvel])
