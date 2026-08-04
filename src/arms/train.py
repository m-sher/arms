import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from arms import frontier, metrics, mjx_env, ppo
from arms.env import (
    CONTROL_STEPS,
    FINAL_CANDIDATES,
    OBSERVATION_SIZE,
    TRAJECTORY_HARMONICS,
    far_final,
)
from arms.geometry import arm_center_of_mass, endpoints

NUM_ENVS = 2048
UPDATES = 300
LEARNING_RATE = 3e-4
CHECKPOINT_EVERY = 10
# Weight on the per-step change in the policy's mean action, which prices command
# smoothness that the quadratic task cost is too flat near its optimum to price itself.
# Charged on the mean, so it measures the command and not the exploration noise, and
# applied in training only, so the environment reward stays pure task cost and any
# constant command scores zero.
LAMBDA_JITTER = 10.0
EVALUATE_EVERY = 25
EVALUATION_TARGETS = 96
EVALUATION_ALPHAS = (0.1, 0.3, 0.5, 0.7, 0.9)

RUN_DIR = Path("runs")


def evaluation_episodes(seed: int):
    """One batch holding every scored mode crossed with the alpha grid, so a whole
    held-out sweep costs a single rollout."""
    rng = np.random.default_rng(seed)
    modes = np.concatenate(
        [
            np.ones((EVALUATION_TARGETS, 6)),
            *[
                np.repeat(bits, 3)[None].repeat(EVALUATION_TARGETS, 0)
                for bits in ([1.0, 0.0], [0.0, 1.0])
            ],
        ]
    )
    candidates = rng.uniform(
        frontier.JOINT_LOW, frontier.JOINT_HIGH, (len(modes), FINAL_CANDIDATES, 6)
    )
    finals = far_final(candidates, modes)
    alphas = np.asarray(EVALUATION_ALPHAS)
    tile = len(alphas)
    draws = [rng.random(len(modes) * tile) for _ in range(2)]
    shape = (len(modes) * tile, 6, TRAJECTORY_HARMONICS)
    return (
        jnp.array(np.tile(finals, (tile, 1))),
        jnp.array(np.tile(modes, (tile, 1))),
        jnp.array(np.repeat(alphas, len(modes))),
        [jnp.array(d) for d in draws] + [jnp.array(rng.random(shape)) for _ in range(3)],
    )


@partial(jax.jit, static_argnames=("count",))
def evaluate_batch(params, episodes, count: int):
    finals, mask, alpha, draws = episodes
    state = mjx_env.build(finals, mask, alpha, *draws)
    arms = mask[:, ::3]
    scored = 2.0 * arms.sum(-1)
    final_points = endpoints(jnp.where(mask > 0, finals, jnp.array(frontier.HOME)), xp=jnp)

    def act(carry, _):
        state, naive = carry
        action = jnp.clip(ppo.policy_mean(params, state.observation), -1.0, 1.0)
        state = mjx_env.step_batch(state, action)
        naive = mjx_env.step_batch(naive, jnp.zeros_like(action))
        points = endpoints(state.data.qpos, xp=jnp)
        track = jnp.linalg.norm(points - endpoints(state.target, xp=jnp), axis=-1)
        arrive = jnp.linalg.norm(points - final_points, axis=-1)
        com = jnp.linalg.norm(
            arm_center_of_mass(state.data.qpos, xp=jnp) - frontier.HOME_COM, axis=-1
        )
        return (state, naive), (
            1000.0 * (arms * track.sum(-1)).sum(-1) / scored,
            1000.0 * (arms * arrive.sum(-1)).sum(-1) / scored,
            1000.0 * com,
            -state.reward,
            -naive.reward,
        )

    start = mjx_env.build(finals, mask, alpha, *draws)
    _, out = jax.lax.scan(act, (state, start), None, length=count)
    return [x.mean(0) for x in out]


@jax.jit
def rollout(params: ppo.Params, key: jax.Array):
    reset_key, scan_key = jax.random.split(key)
    state = mjx_env.reset_batch(jax.random.split(reset_key, NUM_ENVS))

    def take_step(carry, step_key):
        state, previous_mean = carry
        observation = state.observation
        action, log_probability = ppo.sample(params, observation, step_key)
        mean = ppo.policy_mean(params, observation)
        state = mjx_env.step_batch(state, jnp.clip(action, -1.0, 1.0))
        reward = state.reward - LAMBDA_JITTER * jnp.square(mean - previous_mean).sum(-1)
        return (state, mean), (observation, action, log_probability, reward)

    initial_mean = ppo.policy_mean(params, state.observation)
    (final, _), (observations, actions, log_probabilities, rewards) = jax.lax.scan(
        take_step, (state, initial_mean), jax.random.split(scan_key, CONTROL_STEPS)
    )
    values = jax.vmap(lambda o: ppo.value(params, o))(observations)
    bootstrap = ppo.value(params, final.observation)
    return observations, actions, log_probabilities, rewards, values, bootstrap, final


@partial(jax.jit, static_argnames=("hyper", "optimiser"))
def update_step(params, opt_state, batch, alpha, mask, hyper, optimiser, key):
    observations, actions, log_probabilities, rewards, values, bootstrap = batch
    advantage = ppo.advantages(rewards, values, bootstrap, hyper.gamma, hyper.gae_lambda)
    targets = advantage + values
    advantage = ppo.normalise_advantage(advantage, alpha, mask, frontier.ALPHA_MAX)

    flat = jax.tree.map(
        lambda x: x.reshape(-1, *x.shape[2:]),
        (observations, actions, log_probabilities, advantage, targets),
    )
    total = flat[0].shape[0]
    per_minibatch = total // hyper.minibatches

    def epoch(carry, epoch_key):
        params, opt_state = carry
        order = jax.random.permutation(epoch_key, total)

        def minibatch(carry, index):
            params, opt_state = carry
            picks = jax.lax.dynamic_slice_in_dim(order, index * per_minibatch, per_minibatch)
            batch = jax.tree.map(lambda x: x[picks], flat)
            grads, aux = jax.grad(ppo.loss, has_aux=True)(params, batch, hyper)
            aux = {**aux, "gradient_norm": optax.global_norm(grads)}
            updates, opt_state = optimiser.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), aux

        return jax.lax.scan(minibatch, (params, opt_state), jnp.arange(hyper.minibatches))

    (params, opt_state), aux = jax.lax.scan(
        epoch, (params, opt_state), jax.random.split(key, hyper.epochs)
    )
    return params, opt_state, aux


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default="ppo")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    run = RUN_DIR / args.name
    run.mkdir(parents=True, exist_ok=True)
    log_path = run / "log.jsonl"

    def log(message: str) -> None:
        print(message, flush=True)

    key = jax.random.PRNGKey(args.seed)
    key, init_key = jax.random.split(key)
    params = ppo.init_params(init_key, OBSERVATION_SIZE, 6)
    hyper = ppo.Hyper()
    opt = ppo.optimiser(LEARNING_RATE, args.updates, hyper)
    schedule = ppo.learning_schedule(LEARNING_RATE, args.updates, hyper)
    opt_state = opt.init(params)
    start = 0

    recorder = metrics.Recorder(run)
    recorder.text(
        "run",
        f"envs {NUM_ENVS}, horizon {CONTROL_STEPS}, updates {args.updates}, seed {args.seed}, "
        f"lr {LEARNING_RATE}, jitter {LAMBDA_JITTER}, hyper {hyper}",
    )
    episodes = evaluation_episodes(args.seed + 977)
    evaluation_modes = np.where(
        np.asarray(episodes[1])[:, ::3].all(-1),
        0,
        np.where(np.asarray(episodes[1])[:, 0] > 0, 1, 2),
    )
    evaluation_alphas = np.asarray(episodes[2])

    if args.resume is not None:
        params, opt_state, start = ppo.load_checkpoint(args.resume, params, opt_state)
        log(f"resumed from {args.resume} at update {start}")

    log(f"training {args.updates} updates x {NUM_ENVS} envs x {CONTROL_STEPS} steps")
    for update in range(start, args.updates):
        key, rollout_key, update_key = jax.random.split(key, 3)
        began = time.perf_counter()
        observations, actions, log_probabilities, rewards, values, bootstrap, final = rollout(
            params, rollout_key
        )
        params, opt_state, aux = update_step(
            params,
            opt_state,
            (observations, actions, log_probabilities, rewards, values, bootstrap),
            final.alpha,
            final.mask,
            hyper,
            opt,
            update_key,
        )
        elapsed = time.perf_counter() - began
        steps = (update + 1) * NUM_ENVS * CONTROL_STEPS

        alpha = np.asarray(final.alpha)
        mask = np.asarray(final.mask)
        points = endpoints(np.asarray(final.data.qpos))
        error = 1000.0 * np.linalg.norm(points - endpoints(np.asarray(final.target)), axis=-1)
        arms = mask[:, ::3]
        error = (arms * error.sum(-1)).sum(-1) / (2.0 * arms.sum(-1))
        episode_return = np.asarray(rewards).sum(0)

        learning: dict[str, float] = {k: float(np.asarray(v).mean()) for k, v in aux.items()}
        learning["learning_rate"] = float(schedule(update * hyper.epochs * hyper.minibatches))
        recorder.scalars(metrics.LEARNING, learning, steps)
        recorder.scalars(
            metrics.TASK,
            {
                "return": float(episode_return.mean()),
                "tracking_error_mm": float(error.mean()),
                "reward_per_step": float(np.asarray(rewards).mean()),
            },
            steps,
        )
        taken = np.asarray(actions, dtype=np.float64)
        recorder.scalars(
            metrics.POLICY,
            {
                "log_std": float(np.asarray(params.log_std).mean()),
                "action_magnitude": float(np.abs(taken).mean()),
                "action_saturation": float((np.abs(taken) >= 1.0).mean()),
                "command_jitter": float(np.abs(taken[1:] - taken[:-1]).mean()),
            },
            steps,
        )
        recorder.scalars(metrics.SPEED, {"seconds_per_update": elapsed}, steps)
        if update % 10 == 0:
            recorder.histogram(metrics.POLICY, "action", taken, steps)
            recorder.histogram(metrics.TASK, "episode_return", episode_return, steps)

        modes = np.where(arms.all(-1), 0, np.where(arms[:, 0] > 0, 1, 2))
        for index, name in enumerate(("both", "left", "right")):
            pick = modes == index
            if pick.any():
                recorder.scalars(
                    metrics.STRATA, {f"train_error_mm_{name}": float(error[pick].mean())}, steps
                )
        for lo, hi in ((0.0, 0.3), (0.3, 0.7), (0.7, frontier.ALPHA_MAX + 1e-6)):
            pick = (alpha >= lo) & (alpha < hi)
            if pick.any():
                label = f"train_error_mm_alpha_{lo:.1f}"
                recorder.scalars(metrics.STRATA, {label: float(error[pick].mean())}, steps)

        record: dict[str, float] = {"update": update, "seconds": elapsed, "env_steps": steps}
        record.update(learning)
        record["return"] = float(episode_return.mean())
        record["tracking_error_mm"] = float(error.mean())

        if update % EVALUATE_EVERY == 0 or update + 1 == args.updates:
            track, arrive, com, cost, naive_cost = evaluate_batch(params, episodes, CONTROL_STEPS)
            track, arrive, com = (np.asarray(x) for x in (track, arrive, com))
            cost, naive_cost = np.asarray(cost), np.asarray(naive_cost)
            recorder.scalars(
                metrics.HELDOUT,
                {
                    "tracking_mm": float(track.mean()),
                    "arrival_mm": float(arrive.mean()),
                    "com_mm": float(com.mean()),
                    "cost_vs_naive": float(cost.mean() / max(naive_cost.mean(), 1e-9)),
                },
                steps,
            )
            for index, name in enumerate(("both", "left", "right")):
                pick = evaluation_modes == index
                recorder.scalars(
                    metrics.STRATA,
                    {
                        f"heldout_cost_ratio_{name}": float(
                            cost[pick].mean() / max(naive_cost[pick].mean(), 1e-9)
                        ),
                        f"heldout_arrival_mm_{name}": float(arrive[pick].mean()),
                    },
                    steps,
                )
            for value in np.unique(evaluation_alphas):
                pick = evaluation_alphas == value
                recorder.scalars(
                    metrics.HELDOUT,
                    {
                        f"cost_ratio_alpha_{value:.1f}": float(
                            cost[pick].mean() / max(naive_cost[pick].mean(), 1e-9)
                        )
                    },
                    steps,
                )
            record["heldout_cost_vs_naive"] = float(cost.mean() / max(naive_cost.mean(), 1e-9))
            record["heldout_arrival_mm"] = float(arrive.mean())
            log(
                f"  heldout: track {track.mean():6.1f} mm  arrive {arrive.mean():6.1f} mm"
                f"  CoM {com.mean():6.1f} mm  cost vs naive {record['heldout_cost_vs_naive']:.3f}"
            )

        recorder.flush()
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        log(
            f"update {update:4d}  return {record['return']:9.2f}"
            f"  err {record['tracking_error_mm']:6.1f} mm"
            f"  vloss {learning['value_loss']:8.4f}  ev {learning['explained_variance']:5.2f}"
            f"  kl {learning['approx_kl']:.4f}  {elapsed:5.2f}s"
        )

        if (update + 1) % CHECKPOINT_EVERY == 0 or update + 1 == args.updates:
            ppo.save_checkpoint(run / "latest.npz", params, opt_state, update + 1)

    ppo.save_checkpoint(run / "final.npz", params, opt_state, args.updates)
    recorder.close()
    log(f"done. checkpoints and tensorboard events in {run}")
