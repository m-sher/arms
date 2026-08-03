import mujoco
import mujoco.viewer

from arms import viewer
from arms.env import REST_KEYFRAME, ArmsEnv

COM_RADIUS = 0.03
COM_RGBA = (0.95, 0.85, 0.2, 1.0)


def main() -> None:
    env = ArmsEnv(keyframe=REST_KEYFRAME)
    env.reset()

    with mujoco.viewer.launch_passive(env.model, env.data) as handle:
        viewer.configure(handle, env.model)
        pacer = viewer.Pacer(env.model.opt.timestep)
        while handle.is_running():
            mujoco.mj_step(env.model, env.data)
            handle.user_scn.ngeom = viewer.draw_sphere(
                handle.user_scn, 0, env.arm_center_of_mass(), COM_RADIUS, COM_RGBA
            )
            handle.sync()
            pacer.wait()
