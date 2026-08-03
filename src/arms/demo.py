import time

import mujoco
import mujoco.viewer
import numpy as np

from arms.env import ArmsEnv

COM_RADIUS = 0.03
COM_RGBA = (0.95, 0.85, 0.2, 1.0)


def main() -> None:
    env = ArmsEnv()
    env.reset()

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        with viewer.lock():
            mujoco.mjv_defaultFreeCamera(env.model, viewer.cam)
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True

        marker = viewer.user_scn.geoms[0]
        mujoco.mjv_initGeom(
            marker,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, COM_RADIUS),
            env.arm_center_of_mass(),
            np.eye(3).flatten(),
            np.array(COM_RGBA, dtype=np.float32),
        )
        viewer.user_scn.ngeom = 1

        next_step = time.perf_counter()
        while viewer.is_running():
            mujoco.mj_step(env.model, env.data)
            marker.pos = env.arm_center_of_mass()
            viewer.sync()
            # Absolute deadline. Sleeping for a per-step remainder accumulates the
            # overshoot of every sleep, which runs the simulation slow.
            next_step += env.model.opt.timestep
            ahead = next_step - time.perf_counter()
            if ahead > 0:
                time.sleep(ahead)
