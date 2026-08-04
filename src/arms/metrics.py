from pathlib import Path

import numpy as np
from tensorboardX import SummaryWriter

# TensorBoard groups scalars by the text before the first slash, so the prefixes below
# are the panel names in the UI.
TASK = "task"
LEARNING = "learning"
POLICY = "policy"
HELDOUT = "heldout"
STRATA = "strata"
SPEED = "speed"


class Recorder:
    """Writes one TensorBoard event stream per run, grouped into panels."""

    def __init__(self, directory: Path) -> None:
        # The default buffer is 120 seconds, which is longer than a run is worth
        # watching blind.
        self.writer = SummaryWriter(logdir=str(directory), flush_secs=10)

    def scalars(self, group: str, values: dict, step: int) -> None:
        for name, value in values.items():
            self.writer.add_scalar(f"{group}/{name}", float(value), step)

    def histogram(self, group: str, name: str, values, step: int) -> None:
        self.writer.add_histogram(f"{group}/{name}", np.asarray(values).ravel(), step)

    def text(self, name: str, body: str) -> None:
        self.writer.add_text(name, body, 0)

    def flush(self) -> None:
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()


def stratum_labels(alpha_buckets: int) -> list[str]:
    return [
        f"{mode}_a{index / alpha_buckets:.1f}"
        for mode in ("both", "left", "right")
        for index in range(alpha_buckets)
    ]
