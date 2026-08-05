import mujoco
import mujoco.viewer
import numpy as np

from arms import viewer
from arms.env import CONTROL_STEPS, DECIMATION, ArmsEnv


def main() -> None:
    env = ArmsEnv()
    naive = np.zeros(6)

    with mujoco.viewer.launch_passive(env.model, env.data) as handle:
        viewer.configure(handle, env.model)
        pacer = viewer.Pacer(env.model.opt.timestep * DECIMATION)
        while handle.is_running():
            _, info = env.reset()
            scored_arms = tuple(arm for arm in (0, 1) if env.mask[3 * arm] > 0)
            start_com = env.arm_center_of_mass().copy()
            for _ in range(CONTROL_STEPS):
                if not handle.is_running():
                    return
                _, _, _, _, info = env.step(naive)

                scene = handle.user_scn
                count = viewer.draw_pose(scene, 0, env.target, viewer.TARGET_RGBA, scored_arms)
                count = viewer.draw_sphere(
                    scene, count, start_com, viewer.COM_RADIUS, viewer.START_COM_RGBA
                )
                count = viewer.draw_sphere(
                    scene, count, env.arm_center_of_mass(), viewer.COM_RADIUS, viewer.COM_RGBA
                )
                scene.ngeom = count
                if not handle.is_running():
                    return
                handle.sync()
                pacer.wait()
            side = "both" if len(scored_arms) == 2 else ("left", "right")[scored_arms[0]]
            print(
                f"  {side:5} arrived {info['final_error_mm']:6.1f} mm"
                f"  CoM moved {info['com_offset'] * 1000:5.0f} mm",
                flush=True,
            )
