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

Opens a viewer on the armature in its rest pose and runs the physics at real time. Body frames and joint axes are drawn, and a yellow sphere marks the combined centre of mass of the four arm bodies. Drag to orbit, scroll to zoom.

The arms hold the rest pose, hanging down at their sides, until commanded. To drive them, open the viewer's Control panel and move a slider; each one is a joint's target angle, in radians.

## Development

```
uv sync
uv run pre-commit install
```

`ruff` formats and lints, `pyrefly` type checks, both as pre-commit hooks.

## Training

```
uv run train --updates 300 --name ppo
uv run evaluate runs/ppo/final.npz
```

`train` runs PPO on GPU through MJX, checkpointing to `runs/<name>/`, and resumes with
`--resume runs/<name>/latest.npz`. `evaluate` scores a checkpoint against the offline solver at
eleven weights and prints the ratio of achieved cost to the best achievable cost.

```
uv run evaluate runs/ppo/final.npz --gui
```

`--gui` watches the policy instead of scoring it. The commanded target is drawn as a translucent
green arm, what the policy actually commands as a translucent yellow one, and two spheres mark the
arm centre of mass where the episode started and where it is now. Each target is replayed at
weights 0, 0.3, 0.6 and 0.9 so the trade-off is visible on the same reach; `--alpha` pins one.

## Status

The model, position-servo actuators, analytic kinematics, an offline solver, a trained policy, and a viewer entrypoint.

Each joint is driven by a `<position>` servo taking a target angle, so a joint holds its commanded pose against gravity and moves only when commanded. Control ranges follow the joint limits, and torque is capped at 120 N m per shoulder and 60 N m per elbow.

The joint limits are certified collision-free, so contacts are disabled. `geometry.py` provides forward kinematics, the arm centre of mass and its Jacobian, and an exact self-collision predicate, all matching MuJoCo to machine precision. `frontier.py` solves the trade-off between reaching a target pose and holding the arm centre of mass near where it started; a single weight selects an operating point.

One policy spans the whole trade-off, taking the weight as an input. Measured against the offline
solver on held-out targets, it reaches within 12 percent of the best achievable cost on average, and
within 10 percent for weights from 0.1 to 0.8.
