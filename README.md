# arms

MuJoCo simulation of a pair of arms, wrapped as a Gymnasium environment. Physics steps on the GPU via MJX.

## Setup

```
uv sync
```

Requires Python 3.14 or newer and a CUDA GPU. CUDA libraries install as dependencies.

## Demo

```
uv run demo
```

Opens a viewer on the armature in its home pose and runs the physics at real time. Body frames and joint axes are drawn, and a yellow sphere marks the combined centre of mass of the four arm bodies. Drag to orbit, scroll to zoom.

The arms hold the home pose, hanging straight down, until commanded. To drive them, open the viewer's Control panel and move a slider; each one is a joint's target angle, in radians.

## Development

```
uv sync
uv run pre-commit install
```

`ruff` formats and lints, `pyrefly` type checks, both as pre-commit hooks.

## Status

The model, position-servo actuators, and a viewer entrypoint. `ArmsEnv` implements `reset` only; `step` raises `NotImplementedError`.

Each joint is driven by a `<position>` servo taking a target angle, so a joint holds its commanded pose against gravity and moves only when commanded. Control ranges follow the joint limits, and torque is capped at 60 N m per shoulder and 30 N m per elbow.
