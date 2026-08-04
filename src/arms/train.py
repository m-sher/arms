import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from arms import evaluate, frontier, mjx_env, ppo
from arms.env import CONTROL_STEPS, OBSERVATION_SIZE

NUM_ENVS = 2048
UPDATES = 300
LEARNING_RATE = 3e-4
CHECKPOINT_EVERY = 10
# The quadratic task cost is nearly flat at its optimum, so sustained command chatter
# is close to free under it, and smoothness is priced separately here. Charged on the
# policy mean rather than the sampled action, or the term bills exploration variance
# for existing and collapses sigma. Training-only: the environment reward stays pure
# task cost, and every frontier point is a constant command where this term is zero.
LAMBDA_JITTER = 10.0

RUN_DIR = Path("runs")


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
    opt_state = opt.init(params)
    start = 0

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
        policy_loss, value_loss, entropy = (float(x.mean()) for x in aux)
        elapsed = time.perf_counter() - began

        alpha = np.asarray(final.alpha)
        terminal = np.asarray(final.data.qpos)
        target = np.asarray(final.target)
        mask = np.asarray(final.mask)
        mae = evaluate.position_error(terminal, target, mask)
        record = {
            "update": update,
            "return": float(np.asarray(rewards).sum(0).mean()),
            "position_error_mm": float(mae.mean()),
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "log_std": float(np.asarray(params.log_std).mean()),
            "seconds": elapsed,
            "env_steps": (update + 1) * NUM_ENVS * CONTROL_STEPS,
        }
        for lo, hi in ((0.0, 0.3), (0.3, 0.7), (0.7, frontier.ALPHA_MAX + 1e-6)):
            pick = (alpha >= lo) & (alpha < hi)
            if pick.any():
                record[f"error_{lo:.1f}_{hi:.1f}"] = float(mae[pick].mean())
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        log(
            f"update {update:4d}  return {record['return']:9.2f}  err {record['position_error_mm']:6.1f} mm"
            f"  vloss {value_loss:8.4f}  ent {entropy:6.2f}  {elapsed:5.2f}s"
        )

        if (update + 1) % CHECKPOINT_EVERY == 0 or update + 1 == args.updates:
            ppo.save_checkpoint(run / "latest.npz", params, opt_state, update + 1)

    ppo.save_checkpoint(run / "final.npz", params, opt_state, args.updates)
    log(f"done. checkpoints in {run}")
