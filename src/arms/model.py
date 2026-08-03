from pathlib import Path

import mujoco

MJCF_PATH = Path(__file__).parent / "arms.xml"


def load_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(MJCF_PATH))
