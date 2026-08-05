import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from arms import balance_env, ppo
from arms.geometry import endpoints

# One draw inside each quarter of the mode split, so each name selects a fixed scoring mask.
MODES = {"none": 0.10, "left": 0.35, "right": 0.60, "both": 0.85}
PUSH_GRID = (0.0, 0.4, 0.8)
EVALUATION_EPISODES = 128


def load_policy(path: Path) -> ppo.Params:
    return ppo.load_params(
        path,
        ppo.init_params(
            jax.random.PRNGKey(0), balance_env.OBSERVATION_SIZE, balance_env.ACTION_SIZE
        ),
    )


def draws(push: float, mode: float, count: int, seed: int):
    """One batch, every ball push at the same speed but a different heading."""
    rng = np.random.default_rng(seed)
    heading = rng.uniform(0.0, 2.0 * np.pi, count)
    return (
        jnp.array(push * np.stack([np.cos(heading), np.sin(heading)], axis=-1)),
        jnp.array(rng.uniform(-balance_env.PUSH_SPIN, balance_env.PUSH_SPIN, (count, 2))),
        jnp.array(rng.uniform(-balance_env.ARM_JITTER, balance_env.ARM_JITTER, (count, 6))),
        jnp.array(rng.random((count, 6))),
        jnp.full(count, mode),
    )


def reach_error_mm(arm, target, mask):
    """Mean distance from each scored bone end to where the target puts it."""
    distance = jnp.linalg.norm(endpoints(arm, jnp) - endpoints(target, jnp), axis=-1)
    arms = mask[..., ::3]
    return 1000.0 * (arms * distance.sum(-1)).sum(-1) / jnp.maximum(2.0 * arms.sum(-1), 1.0)


@jax.jit
def run(policy: ppo.Params | None, batch):
    state = balance_env.build(*batch)

    def act(state, _):
        if policy is None:
            action = jnp.zeros((state.fallen.shape[0], balance_env.ACTION_SIZE))
        else:
            action = jnp.clip(ppo.policy_mean(policy, state.observation), -1.0, 1.0)
        state = balance_env.step_batch(state, action)
        arm = state.data.qpos[..., balance_env.ARM_QPOS : balance_env.ARM_QPOS + 6]
        return state, (state.fallen, state.reward, reach_error_mm(arm, state.target, state.mask))

    _, (fallen, reward, error) = jax.lax.scan(act, state, None, length=balance_env.CONTROL_STEPS)
    standing = 1.0 - fallen
    return {
        "upright_steps": standing.sum(0).mean(),
        "fall_rate": fallen[-1].mean(),
        "return": reward.sum(0).mean(),
        "reach_mm": (error[-1] * standing[-1]).sum() / jnp.maximum(standing[-1].sum(), 1.0),
    }


def show(params: ppo.Params, seed: int) -> None:
    """Play the policy in the viewer on the C engine, one episode per target mode."""
    import mujoco
    import mujoco.viewer

    from arms import viewer
    from arms.model import load_model

    model = load_model("ballbot")
    data = mujoco.MjData(model)
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_torso")
    rng = np.random.default_rng(seed)
    low, high = np.asarray(balance_env.ARM_LOW), np.asarray(balance_env.ARM_HIGH)
    home = np.asarray(balance_env.ARM_HOME)
    with mujoco.viewer.launch_passive(model, data) as handle:
        viewer.configure(handle, model, frames_on=False)
        pacer = viewer.Pacer(balance_env.CONTROL_PERIOD)
        for name, draw in MODES.items():
            if not handle.is_running():
                return
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            mask = np.asarray(balance_env.mask_from_draw(np.array(draw), xp=np))
            target = np.where(mask > 0, low + rng.random(6) * (high - low), home)
            scored = tuple(arm for arm in (0, 1) if mask[3 * arm] > 0)
            action = np.zeros(balance_env.ACTION_SIZE)
            steps = 0
            for _ in range(balance_env.CONTROL_STEPS):
                if not handle.is_running():
                    return
                observation = balance_env.build_observation(
                    data.qpos, data.qvel, action, target, mask, xp=np
                )
                action = np.clip(
                    np.asarray(ppo.policy_mean(params, jnp.asarray(observation))), -1, 1
                )
                data.ctrl[:] = balance_env.control(action, xp=np)
                for _ in range(balance_env.DECIMATION):
                    mujoco.mj_step(model, data)
                if balance_env.has_fallen(data.qpos, xp=np):
                    break
                steps += 1
                scene = handle.user_scn
                scene.ngeom = viewer.draw_pose(
                    scene,
                    0,
                    target,
                    viewer.TARGET_RGBA,
                    scored,
                    torso=(data.xpos[torso], data.xmat[torso].reshape(3, 3)),
                )
                if not handle.is_running():
                    return
                handle.sync()
                pacer.wait()
            arm = data.qpos[balance_env.ARM_QPOS : balance_env.ARM_QPOS + 6]
            error = float(reach_error_mm(jnp.asarray(arm), jnp.asarray(target), jnp.asarray(mask)))
            print(
                f"  {name:5s} upright {steps:3d}/{balance_env.CONTROL_STEPS} steps"
                f"  reach error {error:6.1f} mm",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=EVALUATION_EPISODES)
    parser.add_argument("--gui", action="store_true", help="watch the policy in the viewer")
    args = parser.parse_args()

    params = load_policy(args.checkpoint)
    if args.gui:
        print("playing one episode per target mode; close the window to stop")
        show(params, seed=20260804)
        return

    rows = []
    print(f"\npolicy {args.checkpoint}, {args.episodes} episodes per cell")
    print("  push | mode  | upright steps (passive) | fall rate | reach mm | return")
    for push in PUSH_GRID:
        for name, draw in MODES.items():
            batch = draws(push, draw, args.episodes, seed=int(1000 * push) + 7919)
            scored: dict[str, float] = {k: float(v) for k, v in run(params, batch).items()}
            passive: dict[str, float] = {k: float(v) for k, v in run(None, batch).items()}
            rows.append({"push": push, "mode": name, "policy": scored, "passive": passive})
            print(
                f"  {push:4.1f} | {name:5s} | {scored['upright_steps']:9.1f}"
                f" ({passive['upright_steps']:6.1f})   | {scored['fall_rate']:9.3f}"
                f" | {scored['reach_mm']:8.1f} | {scored['return']:8.1f}"
            )

    Path(args.checkpoint).with_suffix(".balance.json").write_text(json.dumps(rows, indent=2))
