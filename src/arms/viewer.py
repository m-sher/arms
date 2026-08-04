import time

import mujoco
import mujoco.viewer
import numpy as np

from arms.geometry import FOREARM_RADIUS, UPPER_RADIUS, frames

TARGET_RGBA = (0.30, 0.80, 0.45, 0.25)
COMMAND_RGBA = (0.95, 0.80, 0.20, 0.30)
COM_RGBA = (0.95, 0.85, 0.20, 1.0)
START_COM_RGBA = (0.55, 0.55, 0.60, 0.55)
COM_RADIUS = 0.028

_IDENTITY = np.eye(3).flatten()


def configure(handle: mujoco.viewer.Handle, model: mujoco.MjModel, frames_on: bool = True) -> None:
    with handle.lock():
        mujoco.mjv_defaultFreeCamera(model, handle.cam)
        if frames_on:
            handle.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
            handle.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True


class Pacer:
    def __init__(self, period: float) -> None:
        self.period = period
        self._deadline = time.perf_counter()

    def wait(self) -> None:
        # Absolute deadline. Sleeping for a per-step remainder accumulates the
        # overshoot of every sleep, which runs the simulation slow.
        self._deadline += self.period
        ahead = self._deadline - time.perf_counter()
        if ahead > 0:
            time.sleep(ahead)


def draw_sphere(scene: mujoco.MjvScene, index: int, position, radius: float, rgba) -> int:
    mujoco.mjv_initGeom(
        scene.geoms[index],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.full(3, radius),
        np.asarray(position, dtype=np.float64),
        _IDENTITY,
        np.asarray(rgba, dtype=np.float32),
    )
    return index + 1


def draw_pose(scene: mujoco.MjvScene, index: int, q, rgba, arms: tuple[int, ...] = (0, 1)) -> int:
    pose = frames(q)
    limbs = tuple(
        segment
        for arm in arms
        for segment in (
            (pose["shoulder"][arm], pose["elbow"][arm], UPPER_RADIUS),
            (pose["elbow"][arm], pose["wrist"][arm], FOREARM_RADIUS),
        )
    )
    for start, end, radius in limbs:
        geom = scene.geoms[index]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            _IDENTITY,
            np.asarray(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            radius,
            np.asarray(start, dtype=np.float64),
            np.asarray(end, dtype=np.float64),
        )
        index += 1
    return index
