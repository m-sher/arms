import time

import mujoco
import mujoco.viewer
import numpy as np

from arms.geometry import FOREARM_RADIUS, UPPER_RADIUS, frames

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


def draw_pose(scene: mujoco.MjvScene, index: int, q, rgba) -> int:
    pose = frames(q)
    limbs = (
        (pose["shoulder"][0], pose["elbow"][0], UPPER_RADIUS),
        (pose["elbow"][0], pose["wrist"][0], FOREARM_RADIUS),
        (pose["shoulder"][1], pose["elbow"][1], UPPER_RADIUS),
        (pose["elbow"][1], pose["wrist"][1], FOREARM_RADIUS),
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
