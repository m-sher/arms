import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from arms import balance_env, metrics, ppo

NUM_ENVS = 512
UPDATES = 300
LEARNING_RATE = 3e-4
CHECKPOINT_EVERY = 10
# Weight on command jitter, against an upright reward of about one per step.
LAMBDA_JITTER = 0.1
EVALUATE_EVERY = 25
EVALUATION_ENVS = 256

RUN_DIR = Path("runs")


@jax.jit
def rollout(params: ppo.Params, key: jax.Array):
    reset_key, scan_key = jax.random.split(key)
    state = balance_env.reset_batch(jax.random.split(reset_key, NUM_ENVS))

    def take_step(carry, step_key):
        state, previous_mean = carry
        observation = state.observation
        action, log_probability = ppo.sample(params, observation, step_key)
        mean = ppo.policy_mean(params, observation)
        state = balance_env.step_batch(state, jnp.clip(action, -1.0, 1.0))
        jitter = LAMBDA_JITTER * jnp.square(mean - previous_mean).sum(-1)
        arm = state.data.qpos[..., balance_env.ARM_QPOS : balance_env.ARM_QPOS + 6]
        return (state, mean), (
            observation,
            action,
            log_probability,
            state.reward - jitter,
            state.fallen,
            balance_env.reach_error_mm(arm, state.target, state.mask),
        )

    initial_mean = ppo.policy_mean(params, state.observation)
    (final, _), out = jax.lax.scan(
        take_step, (state, initial_mean), jax.random.split(scan_key, balance_env.CONTROL_STEPS)
    )
    observations, actions, log_probabilities, rewards, fallen, error = out
    values = jax.vmap(lambda o: ppo.value(params, o))(observations)
    bootstrap = ppo.value(params, final.observation)
    return (
        observations,
        actions,
        log_probabilities,
        rewards,
        values,
        bootstrap,
        final,
        fallen,
        error,
    )


def weighted_mean(values, weights) -> float:
    total = weights.sum()
    return float((values * weights).sum() / total) if total else float("nan")


def modes(mask: jnp.ndarray) -> jnp.ndarray:
    """Index a batch of masks as none, left, right, or both."""
    return (mask[..., 0] > 0).astype(jnp.int32) + 2 * (mask[..., 3] > 0).astype(jnp.int32)


def update_step(params, opt_state, batch, standing, mask, hyper, optimiser, key):
    observations, actions, log_probabilities, rewards, values, bootstrap = batch
    advantage = ppo.advantages(rewards, values, bootstrap, hyper.gamma, hyper.gae_lambda)
    targets = advantage + values
    return ppo.optimise(
        params,
        opt_state,
        (
            observations,
            actions,
            log_probabilities,
            ppo.standardise_strata(advantage, modes(mask), 4, standing),
            targets,
            standing,
        ),
        hyper,
        optimiser,
        key,
    )


@jax.jit
def evaluate_batch(params: ppo.Params, key: jax.Array):
    """Fallen flag, upright step count, return, and reach error for the deterministic policy."""
    state = balance_env.reset_batch(jax.random.split(key, EVALUATION_ENVS))

    def act(state, _):
        action = jnp.clip(ppo.policy_mean(params, state.observation), -1.0, 1.0)
        state = balance_env.step_batch(state, action)
        arm = state.data.qpos[..., balance_env.ARM_QPOS : balance_env.ARM_QPOS + 6]
        return state, (
            state.fallen,
            state.reward,
            balance_env.reach_error_mm(arm, state.target, state.mask),
        )

    final, (fallen, reward, error) = jax.lax.scan(
        act, state, None, length=balance_env.CONTROL_STEPS
    )
    weight = (1.0 - fallen) * (modes(final.mask) > 0)
    reach = (error * weight).sum() / jnp.maximum(weight.sum(), 1.0)
    return final.fallen, (1.0 - fallen).sum(0), reward.sum(0), reach


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default="balance")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--transfer", type=Path, default=None, help="start from a narrower checkpoint's weights"
    )
    args = parser.parse_args()

    run = RUN_DIR / args.name
    run.mkdir(parents=True, exist_ok=True)
    log_path = run / "log.jsonl"

    key = jax.random.PRNGKey(args.seed)
    key, init_key = jax.random.split(key)
    evaluation_key = jax.random.PRNGKey(args.seed + 977)
    params = ppo.init_params(init_key, balance_env.OBSERVATION_SIZE, balance_env.ACTION_SIZE)
    hyper = ppo.Hyper()
    opt = ppo.optimiser(LEARNING_RATE, args.updates, hyper)
    schedule = ppo.learning_schedule(LEARNING_RATE, args.updates, hyper)
    opt_state = opt.init(params)
    start = 0

    recorder = metrics.Recorder(run)
    recorder.text(
        "run",
        f"envs {NUM_ENVS}, horizon {balance_env.CONTROL_STEPS}, updates {args.updates}, "
        f"seed {args.seed}, lr {LEARNING_RATE}, jitter {LAMBDA_JITTER}, "
        f"fall penalty {balance_env.FALL_PENALTY}, hyper {hyper}",
    )

    if args.transfer is not None:
        params = ppo.widen_params(args.transfer, params)
        print(f"transferred weights from {args.transfer}", flush=True)
    if args.resume is not None:
        params, opt_state, start = ppo.load_checkpoint(args.resume, params, opt_state)
        print(f"resumed from {args.resume} at update {start}", flush=True)
    if start >= args.updates:
        raise SystemExit(
            f"{args.resume} is already at update {start}, so --updates {args.updates} would "
            f"train nothing and overwrite {run / 'final.npz'}"
        )

    horizon = balance_env.CONTROL_STEPS
    print(f"training {args.updates} updates x {NUM_ENVS} envs x {horizon} steps", flush=True)
    for update in range(start, args.updates):
        key, rollout_key, update_key = jax.random.split(key, 3)
        began = time.perf_counter()
        (
            observations,
            actions,
            log_probabilities,
            rewards,
            values,
            bootstrap,
            final,
            fallen,
            error,
        ) = rollout(params, rollout_key)
        # Shifted by one, so the step that falls is scored and the rest of the episode
        # is not.
        standing = jnp.concatenate([jnp.ones_like(fallen[:1]), 1.0 - fallen[:-1]])
        params, opt_state, aux = update_step(
            params,
            opt_state,
            (observations, actions, log_probabilities, rewards, values, bootstrap),
            standing,
            final.mask,
            hyper,
            opt,
            update_key,
        )
        elapsed = time.perf_counter() - began
        steps = (update + 1) * NUM_ENVS * horizon

        upright_steps = np.asarray(1.0 - fallen).sum(0)
        episode_return = np.asarray(rewards).sum(0)

        learning: dict[str, float] = {k: float(np.asarray(v).mean()) for k, v in aux.items()}
        learning["learning_rate"] = float(schedule(update * hyper.epochs * hyper.minibatches))
        recorder.scalars(metrics.LEARNING, learning, steps)
        recorder.scalars(
            metrics.TASK,
            {
                "return": float(episode_return.mean()),
                "fall_rate": float(np.asarray(final.fallen).mean()),
                "upright_steps": float(upright_steps.mean()),
                "scored_fraction": float(np.asarray(standing).mean()),
                "reach_mm": weighted_mean(
                    np.asarray(error), np.asarray(standing) * (np.asarray(modes(final.mask)) > 0)
                ),
            },
            steps,
        )
        mode = np.asarray(modes(final.mask))
        # Reach only means something on a scored arm while the robot is still up.
        weight = np.asarray(standing) * (mode > 0)
        error = np.asarray(error)
        for index, name in enumerate(("none", "left", "right", "both")):
            pick = mode == index
            if pick.any():
                stratum = {f"upright_steps_{name}": float(upright_steps[pick].mean())}
                if index > 0:
                    stratum[f"reach_mm_{name}"] = weighted_mean(error[:, pick], weight[:, pick])
                recorder.scalars(metrics.STRATA, stratum, steps)
        taken = np.asarray(actions, dtype=np.float64)
        recorder.scalars(
            metrics.POLICY,
            {
                "log_std": float(np.asarray(params.log_std).mean()),
                "wheel_magnitude": float(np.abs(taken[..., :3]).mean()),
                "arm_magnitude": float(np.abs(taken[..., 3:]).mean()),
                "action_saturation": float((np.abs(taken) >= 1.0).mean()),
                "command_jitter": float(np.abs(taken[1:] - taken[:-1]).mean()),
            },
            steps,
        )
        recorder.scalars(metrics.SPEED, {"seconds_per_update": elapsed}, steps)
        if update % 10 == 0:
            recorder.histogram(metrics.TASK, "upright_steps", upright_steps, steps)
            recorder.histogram(metrics.POLICY, "action", taken, steps)

        record: dict[str, float] = {"update": update, "seconds": elapsed, "env_steps": steps}
        record.update(learning)
        record["return"] = float(episode_return.mean())
        record["upright_steps"] = float(upright_steps.mean())

        if update % EVALUATE_EVERY == 0 or update + 1 == args.updates:
            held_fallen, held_steps, held_return, held_reach = evaluate_batch(
                params, evaluation_key
            )
            held_fallen, held_steps = np.asarray(held_fallen), np.asarray(held_steps)
            recorder.scalars(
                metrics.HELDOUT,
                {
                    "fall_rate": float(held_fallen.mean()),
                    "upright_steps": float(held_steps.mean()),
                    "return": float(np.asarray(held_return).mean()),
                    "reach_mm": float(held_reach),
                },
                steps,
            )
            record["heldout_upright_steps"] = float(held_steps.mean())
            record["heldout_fall_rate"] = float(held_fallen.mean())
            record["heldout_reach_mm"] = float(held_reach)
            print(
                f"  heldout: upright {held_steps.mean():6.1f}/{horizon} steps"
                f"  fall rate {held_fallen.mean():.3f}  reach {float(held_reach):6.1f} mm",
                flush=True,
            )

        recorder.flush()
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"update {update:4d}  return {record['return']:9.2f}"
            f"  upright {record['upright_steps']:6.1f}/{horizon}"
            f"  vloss {learning['value_loss']:8.4f}  ev {learning['explained_variance']:5.2f}"
            f"  kl {learning['approx_kl']:.4f}  {elapsed:5.1f}s",
            flush=True,
        )

        if (update + 1) % CHECKPOINT_EVERY == 0 or update + 1 == args.updates:
            ppo.save_checkpoint(run / "latest.npz", params, opt_state, update + 1)

    ppo.save_checkpoint(run / "final.npz", params, opt_state, args.updates)
    recorder.close()
    print(f"done. checkpoints and tensorboard events in {run}", flush=True)
