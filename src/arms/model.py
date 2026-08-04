from pathlib import Path

import mujoco

MODEL_DIR = Path(__file__).parent


def load_model(name: str = "arms") -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(MODEL_DIR / f"{name}.xml"))
