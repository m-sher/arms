import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from arms import frontier, mjx_env, ppo
from arms.env import CONTROL_STEPS, OBSERVATION_SIZE, mask_from_draw
from arms.geometry import arm_center_of_mass, endpoints

ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
EVALUATION_TARGETS = 256
SETTLE_STEPS = 50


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


def run(params: ppo.Params, targets: np.ndarray, alpha: float):
    filled, mask = frontier.resolve_target(targets)
    count = len(filled)
    state = mjx_env.reset_batch(jax.random.split(jax.random.PRNGKey(0), count))
    target_com, target_points = mjx_env.target_state(jnp.array(filled))
    state = state._replace(
        target=jnp.array(filled),
        mask=jnp.array(mask),
        alpha=jnp.full(count, alpha),
        target_com=target_com,
        target_points=target_points,
    )
    state = state._replace(observation=mjx_env.observe(state))

    def act(carry, _):
        state = carry
        action = ppo.policy_mean(params, state.observation)
        state = mjx_env.step_batch(state, jnp.clip(action, -1.0, 1.0))
        return state, mjx_env.center_of_mass(state.data)

    state, path = jax.lax.scan(act, state, None, length=CONTROL_STEPS)
    # Settle-then-score: hold the last command so a pose swept through at speed is
    # scored where it actually parks, at zero cost to any pose that was already still.
    held = state.command

    def hold(carry, _):
        state = carry
        return mjx_env.step_batch(state._replace(target=held), jnp.zeros((count, 6))), None

    settled = jax.lax.scan(hold, state, None, length=SETTLE_STEPS)[0]
    return settled, path


TARGET_RGBA = (0.30, 0.80, 0.45, 0.25)
COMMAND_RGBA = (0.95, 0.80, 0.20, 0.30)
COM_RGBA = (0.95, 0.85, 0.20, 1.0)
START_COM_RGBA = (0.55, 0.55, 0.60, 0.55)
COM_RADIUS = 0.028


def show(params: ppo.Params, targets: np.ndarray, alphas) -> None:
    """Play the policy in the viewer: ghost target, ghost command, and the CoM it protects."""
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
                    count = viewer.draw_pose(scene, 0, env.target, TARGET_RGBA, scored_arms)
                    count = viewer.draw_pose(scene, count, env.command, COMMAND_RGBA)
                    count = viewer.draw_sphere(scene, count, start_com, COM_RADIUS, START_COM_RGBA)
                    count = viewer.draw_sphere(
                        scene, count, env.arm_center_of_mass(), COM_RADIUS, COM_RGBA
                    )
                    scene.ngeom = count
                    handle.sync()
                    pacer.wait()
                # The viewer's on-screen text overlay fails under WSLg, so the
                # running numbers go to stdout.
                scored = "both" if len(scored_arms) == 2 else ("left", "right")[scored_arms[0]]
                print(
                    f"  {scored:5} weight {alpha:.2f}  position error {info['position_error_mm']:6.1f} mm"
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
    full = rng.uniform(frontier.JOINT_LOW, frontier.JOINT_HIGH, (args.targets, 6))
    sides = ("both", "left", "right") if args.side == "all" else (args.side,)

    def sided(side: str) -> np.ndarray:
        targets = full.copy()
        if side == "left":
            targets[:, 3:] = np.nan
        elif side == "right":
            targets[:, :3] = np.nan
        elif side == "mix":
            targets[mask_from_draw(rng.random(len(targets))) == 0] = np.nan
        return targets

    if args.gui:
        alphas = [args.alpha] if args.alpha is not None else [0.0, 0.3, 0.6, 0.9]
        side = "mix" if args.side == "all" else args.side
        print(f"playing {side} episodes at weights {alphas}; close the window to stop")
        show(params, sided(side), alphas)
        return

    rows = []
    for side in sides:
        targets = sided(side)
        filled, mask = frontier.resolve_target(targets)
        print(f"\npolicy {args.checkpoint}, {args.targets} held-out targets, side: {side}")
        print("  alpha |  policy err  frontier err |  policy dCoM  frontier dCoM |  cost ratio")
        for alpha in ALPHA_GRID:
            alphas_now = np.full(len(targets), alpha)
            optimum = frontier.solve(targets, alphas_now)
            reference_mae = position_error(optimum, filled, mask).mean()
            reference_com = np.linalg.norm(
                arm_center_of_mass(optimum) - frontier.HOME_COM, axis=-1
            ).mean()
            reference_cost = frontier.task_cost(optimum, filled, alphas_now, mask).mean()

            settled, _ = run(params, targets, alpha)
            pose = np.asarray(settled.data.qpos)
            moved = float(np.degrees(np.abs(pose - frontier.HOME).mean()))
            mae = position_error(pose, filled, mask).mean()
            com = np.linalg.norm(arm_center_of_mass(pose) - frontier.HOME_COM, axis=-1).mean()
            cost = frontier.task_cost(pose, filled, alphas_now, mask).mean()
            ratio = float(cost / reference_cost) if reference_cost > 1e-9 else float("nan")
            rows.append(
                {
                    "side": side,
                    "alpha": alpha,
                    "position_error_mm": float(mae),
                    "frontier_position_error_mm": float(reference_mae),
                    "com": float(com),
                    "frontier_com": float(reference_com),
                    "cost": float(cost),
                    "frontier_cost": float(reference_cost),
                    "cost_ratio": ratio,
                    "moved_from_home_deg": moved,
                }
            )
            print(
                f"  {alpha:5.2f} | {mae:9.2f} {reference_mae:12.2f} | {com:12.4f}"
                f" {reference_com:13.4f} | {ratio:11.3f}"
            )
        side_rows = [r for r in rows if r["side"] == side]
        ratios = np.asarray([float(r["cost_ratio"]) for r in side_rows])
        displacement = min(float(r["moved_from_home_deg"]) for r in side_rows)
        print(f"  mean cost ratio: {np.nanmean(ratios):.3f}")
        print(
            f"  freeze detector, min |q - home| over alpha: {displacement:.2f} deg (fail below 5)"
        )

    Path(args.checkpoint).with_suffix(".eval.json").write_text(json.dumps(rows, indent=2))
