import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from arms import frontier, mjx_env, ppo
from arms.env import (
    CONTROL_STEPS,
    FINAL_CANDIDATES,
    OBSERVATION_SIZE,
    TRAJECTORY_HARMONICS,
    far_final,
    mask_from_draw,
)
from arms.geometry import arm_center_of_mass, endpoints

ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
EVALUATION_TARGETS = 192
TERMINAL_STEPS = 25


def position_error(q: np.ndarray, target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean distance from each scored bone end to where the target puts it, in mm."""
    distance = np.linalg.norm(endpoints(q) - endpoints(target), axis=-1)
    arms = mask[..., ::3]
    return 1000 * (arms * distance.sum(-1)).sum(-1) / (2 * arms.sum(-1))


def load_policy(path: Path) -> ppo.Params:
    params = ppo.init_params(jax.random.PRNGKey(0), OBSERVATION_SIZE, 6)
    opt_state = ppo.optimiser(3e-4, 1, ppo.Hyper()).init(params)
    params, _, _ = ppo.load_checkpoint(path, params, opt_state)
    return params


def run(policy: ppo.Params | None, finals: np.ndarray, mask: np.ndarray, alpha: float, seed: int):
    """Roll one batch of tracking episodes; policy None means the naive tracker."""
    count = len(finals)
    rng = np.random.default_rng(seed)
    shape = (count, 6, TRAJECTORY_HARMONICS)
    state = mjx_env.build(
        jnp.array(finals),
        jnp.array(mask),
        jnp.full(count, alpha),
        jnp.array(rng.random(count)),
        jnp.array(rng.random(count)),
        jnp.array(rng.random(shape)),
        jnp.array(rng.random(shape)),
        jnp.array(rng.random(shape)),
    )
    arm_bits = jnp.array(mask[:, ::3])
    scored = 2.0 * arm_bits.sum(-1)
    final_points = jnp.array(endpoints(np.where(mask > 0, finals, frontier.HOME)))

    def act(carry, _):
        state = carry
        if policy is None:
            action = jnp.zeros((count, 6))
        else:
            action = jnp.clip(ppo.policy_mean(policy, state.observation), -1.0, 1.0)
        state = mjx_env.step_batch(state, action)
        points = endpoints(state.data.qpos, xp=jnp)
        track = jnp.linalg.norm(points - endpoints(state.target, xp=jnp), axis=-1)
        settle = jnp.linalg.norm(points - final_points, axis=-1)
        com = jnp.linalg.norm(
            arm_center_of_mass(state.data.qpos, xp=jnp) - frontier.HOME_COM, axis=-1
        )
        metrics = (
            1000.0 * (arm_bits * track.sum(-1)).sum(-1) / scored,
            1000.0 * (arm_bits * settle.sum(-1)).sum(-1) / scored,
            com,
            -state.reward,
        )
        return state, metrics

    _, (track, settle, com, cost) = jax.lax.scan(act, state, None, length=CONTROL_STEPS)
    return {
        "tracking_mm": float(track.mean()),
        "final_mm": float(settle[-TERMINAL_STEPS:].mean()),
        "com_mm": float(1000.0 * com.mean()),
        "cost": float(cost.mean()),
    }


def show(params: ppo.Params, targets: np.ndarray, alphas) -> None:
    """Play the policy in the viewer: ghost reference, ghost command, and the CoM it protects."""
    import mujoco
    import mujoco.viewer

    from arms import viewer
    from arms.env import DECIMATION, ArmsEnv

    env = ArmsEnv()
    with mujoco.viewer.launch_passive(env.model, env.data) as handle:
        viewer.configure(handle, env.model, frames_on=False)
        for target in targets:
            for alpha in alphas:
                if not handle.is_running():
                    return
                observation, info = env.reset(options={"target": target, "alpha": alpha})
                scored_arms = tuple(arm for arm in (0, 1) if env.mask[3 * arm] > 0)
                start_com = env.arm_center_of_mass().copy()
                pacer = viewer.Pacer(env.model.opt.timestep * DECIMATION)
                for _ in range(CONTROL_STEPS):
                    if not handle.is_running():
                        return
                    action = np.asarray(ppo.policy_mean(params, jnp.asarray(observation)))
                    observation, _, _, _, info = env.step(action)

                    scene = handle.user_scn
                    count = viewer.draw_pose(scene, 0, env.target, viewer.TARGET_RGBA, scored_arms)
                    count = viewer.draw_pose(scene, count, env.command, viewer.COMMAND_RGBA)
                    count = viewer.draw_sphere(
                        scene, count, start_com, viewer.COM_RADIUS, viewer.START_COM_RGBA
                    )
                    count = viewer.draw_sphere(
                        scene, count, env.arm_center_of_mass(), viewer.COM_RADIUS, viewer.COM_RGBA
                    )
                    scene.ngeom = count
                    handle.sync()
                    pacer.wait()
                # Running numbers go to stdout; the viewer's text overlay is not
                # usable on every display backend.
                scored = "both" if len(scored_arms) == 2 else ("left", "right")[scored_arms[0]]
                print(
                    f"  {scored:5} weight {alpha:.2f}  arrived {info['final_error_mm']:6.1f} mm"
                    f"  CoM moved {info['com_offset'] * 1000:5.0f} mm",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--targets", type=int, default=EVALUATION_TARGETS)
    parser.add_argument("--gui", action="store_true", help="watch the policy in the viewer")
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="pin the trade-off weight; the GUI otherwise cycles it per target",
    )
    parser.add_argument(
        "--side",
        choices=("all", "both", "left", "right"),
        default="all",
        help="which arms carry a target; the unscored arm is free to counterweight",
    )
    args = parser.parse_args()

    params = load_policy(args.checkpoint)
    rng = np.random.default_rng(20260802)
    candidates = rng.uniform(
        frontier.JOINT_LOW, frontier.JOINT_HIGH, (args.targets, FINAL_CANDIDATES, 6)
    )
    sides = ("both", "left", "right") if args.side == "all" else (args.side,)

    def sided(side: str) -> np.ndarray:
        joints = {"left": np.r_[np.ones(3), np.zeros(3)], "right": np.r_[np.zeros(3), np.ones(3)]}
        mask = joints.get(side, np.ones(6)) * np.ones((args.targets, 6))
        if side == "mix":
            mask = mask_from_draw(rng.random(args.targets))
        targets = far_final(candidates, mask)
        targets[mask == 0] = np.nan
        return targets

    if args.gui:
        alphas = [args.alpha] if args.alpha is not None else [0.0, 0.3, 0.6, 0.9]
        side = "mix" if args.side == "all" else args.side
        print(f"playing {side} episodes at weights {alphas}; close the window to stop")
        show(params, sided(side), alphas)
        return

    rows = []
    for side in sides:
        filled, mask = frontier.resolve_target(sided(side))
        print(f"\npolicy {args.checkpoint}, {args.targets} tracking episodes, side: {side}")
        print("  alpha | track mm (naive) | arrive mm (naive) |  CoM mm (naive) | cost vs naive")
        for alpha in ALPHA_GRID:
            seed = int(1000 * alpha) + 7919
            scored = run(params, filled, mask, alpha, seed)
            naive = run(None, filled, mask, alpha, seed)
            ratio = scored["cost"] / naive["cost"] if naive["cost"] > 1e-9 else float("nan")
            rows.append({"side": side, "alpha": alpha, "policy": scored, "naive": naive})
            print(
                f"  {alpha:5.2f} | {scored['tracking_mm']:7.1f} ({naive['tracking_mm']:6.1f})"
                f" | {scored['final_mm']:8.1f} ({naive['final_mm']:6.1f})"
                f" | {scored['com_mm']:6.1f} ({naive['com_mm']:6.1f}) | {ratio:9.3f}"
            )

    Path(args.checkpoint).with_suffix(".eval.json").write_text(json.dumps(rows, indent=2))
