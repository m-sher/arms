from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

HIDDEN = (256, 256)
ALPHA_BUCKETS = 10
# exp(-3) puts the initial exploration noise at 0.05, on actions clipped to [-1, 1].
INITIAL_LOG_STD = -3.0


class Params(NamedTuple):
    policy: list
    value: list
    log_std: jnp.ndarray


class Hyper(NamedTuple):
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coefficient: float = 1e-4
    value_coefficient: float = 0.5
    epochs: int = 4
    minibatches: int = 32


def _layers(key: jax.Array, sizes: tuple[int, ...], final_scale: float) -> list:
    params = []
    for index, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=False)):
        key, subkey = jax.random.split(key)
        scale = final_scale if index == len(sizes) - 2 else np.sqrt(2.0)
        weight = jax.nn.initializers.orthogonal(scale)(subkey, (fan_in, fan_out))
        params.append((weight, jnp.zeros(fan_out)))
    return params


def init_params(key: jax.Array, observation_size: int, action_size: int) -> Params:
    policy_key, value_key = jax.random.split(key)
    return Params(
        policy=_layers(policy_key, (observation_size, *HIDDEN, action_size), 0.01),
        value=_layers(value_key, (observation_size, *HIDDEN, 1), 1.0),
        log_std=jnp.full(action_size, INITIAL_LOG_STD),
    )


def _forward(layers: list, x: jnp.ndarray) -> jnp.ndarray:
    for weight, bias in layers[:-1]:
        x = jnp.tanh(x @ weight + bias)
    weight, bias = layers[-1]
    return x @ weight + bias


def policy_mean(params: Params, observation: jnp.ndarray) -> jnp.ndarray:
    return _forward(params.policy, observation)


def value(params: Params, observation: jnp.ndarray) -> jnp.ndarray:
    return _forward(params.value, observation)[..., 0]


def log_probability(action: jnp.ndarray, mean: jnp.ndarray, log_std: jnp.ndarray) -> jnp.ndarray:
    normalised = (action - mean) / jnp.exp(log_std)
    return (-0.5 * normalised**2 - log_std - 0.5 * jnp.log(2.0 * jnp.pi)).sum(-1)


def sample(params: Params, observation: jnp.ndarray, key: jax.Array):
    mean = policy_mean(params, observation)
    noise = jax.random.normal(key, mean.shape)
    action = mean + jnp.exp(params.log_std) * noise
    return action, log_probability(action, mean, params.log_std)


def advantages(rewards, values, bootstrap, gamma: float, gae_lambda: float):
    def backward(carry, step):
        running, next_value = carry
        reward, current = step
        delta = reward + gamma * next_value - current
        running = delta + gamma * gae_lambda * running
        return (running, current), running

    _, out = jax.lax.scan(
        backward, (jnp.zeros_like(bootstrap), bootstrap), (rewards, values), reverse=True
    )
    return out


def normalise_advantage(
    advantage: jnp.ndarray, alpha: jnp.ndarray, mask: jnp.ndarray, alpha_max: float
):
    """Standardise advantages within strata of scoring mode and alpha jointly."""
    left = mask[..., 0] > 0
    right = mask[..., 3] > 0
    mode = jnp.where(left & right, 0, jnp.where(left, 1, 2))
    decile = jnp.clip((alpha / alpha_max * ALPHA_BUCKETS).astype(jnp.int32), 0, ALPHA_BUCKETS - 1)
    bucket = mode * ALPHA_BUCKETS + decile
    segments = 3 * ALPHA_BUCKETS
    horizon = advantage.shape[0]
    counts = jax.ops.segment_sum(jnp.ones_like(alpha), bucket, segments) * horizon
    totals = jax.ops.segment_sum(advantage.sum(0), bucket, segments)
    squares = jax.ops.segment_sum((advantage**2).sum(0), bucket, segments)
    mean = totals / jnp.maximum(counts, 1.0)
    variance = jnp.maximum(squares / jnp.maximum(counts, 1.0) - mean**2, 0.0)
    return (advantage - mean[bucket]) / (jnp.sqrt(variance[bucket]) + 1e-8)


def standardise(advantage: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """Standardise over the masked-in entries, leaving the rest at zero."""
    total = jnp.maximum(mask.sum(), 1.0)
    mean = (advantage * mask).sum() / total
    variance = (jnp.square(advantage - mean) * mask).sum() / total
    return jnp.where(mask > 0, (advantage - mean) / (jnp.sqrt(variance) + 1e-8), 0.0)


def standardise_strata(advantage: jnp.ndarray, bucket: jnp.ndarray, segments: int, mask):
    """Standardise within each bucket, over masked-in entries only."""
    counts = jax.ops.segment_sum(mask.sum(0), bucket, segments)
    totals = jax.ops.segment_sum((advantage * mask).sum(0), bucket, segments)
    squares = jax.ops.segment_sum((jnp.square(advantage) * mask).sum(0), bucket, segments)
    mean = totals / jnp.maximum(counts, 1.0)
    variance = jnp.maximum(squares / jnp.maximum(counts, 1.0) - mean**2, 0.0)
    scaled = (advantage - mean[bucket]) / (jnp.sqrt(variance[bucket]) + 1e-8)
    return jnp.where(mask > 0, scaled, 0.0)


def explained_variance(prediction, target, mask):
    """Fraction of the return's variance the critic accounts for, over masked-in entries."""
    total = jnp.maximum(mask.sum(), 1.0)
    error = target - prediction
    residual = (jnp.square(error - (error * mask).sum() / total) * mask).sum() / total
    centred = target - (target * mask).sum() / total
    return 1.0 - residual / jnp.maximum((jnp.square(centred) * mask).sum() / total, 1e-8)


def loss(params: Params, batch, hyper: Hyper):
    observation, action, old_log_probability, advantage, target_value, mask = batch
    counted = jnp.maximum(mask.sum(), 1.0)
    mean = policy_mean(params, observation)
    log_probability_now = log_probability(action, mean, params.log_std)
    ratio = jnp.exp(log_probability_now - old_log_probability)
    unclipped = ratio * advantage
    clipped = jnp.clip(ratio, 1.0 - hyper.clip, 1.0 + hyper.clip) * advantage
    policy_loss = -(jnp.minimum(unclipped, clipped) * mask).sum() / counted
    prediction = value(params, observation)
    value_loss = jnp.square(prediction - target_value).mean()
    entropy = (params.log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e)).sum()
    total = policy_loss + hyper.value_coefficient * value_loss - hyper.entropy_coefficient * entropy

    log_ratio = log_probability_now - old_log_probability
    diagnostics = {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        # Schulman's k3 estimator, non-negative by construction.
        "approx_kl": ((jnp.exp(log_ratio) - 1.0 - log_ratio) * mask).sum() / counted,
        "clip_fraction": ((jnp.abs(ratio - 1.0) > hyper.clip) * mask).sum() / counted,
        "explained_variance": explained_variance(prediction, target_value, mask),
    }
    return total, diagnostics


@partial(jax.jit, static_argnames=("hyper", "optimiser"))
def optimise(params: Params, opt_state, batch, hyper: Hyper, optimiser, key: jax.Array):
    """Run the clipped-objective epochs over a rollout, flattening time into batch."""
    flat = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), batch)
    total = flat[0].shape[0]
    per_minibatch = total // hyper.minibatches

    def epoch(carry, epoch_key):
        params, opt_state = carry
        order = jax.random.permutation(epoch_key, total)

        def minibatch(carry, index):
            params, opt_state = carry
            picks = jax.lax.dynamic_slice_in_dim(order, index * per_minibatch, per_minibatch)
            grads, aux = jax.grad(loss, has_aux=True)(
                params, jax.tree.map(lambda x: x[picks], flat), hyper
            )
            aux = {
                **aux,
                "gradient_norm": optax.global_norm(grads),
                "policy_gradient_norm": optax.global_norm((grads.policy, grads.log_std)),
                "value_gradient_norm": optax.global_norm(grads.value),
            }
            updates, opt_state = optimiser.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), aux

        return jax.lax.scan(minibatch, (params, opt_state), jnp.arange(hyper.minibatches))

    (params, opt_state), aux = jax.lax.scan(
        epoch, (params, opt_state), jax.random.split(key, hyper.epochs)
    )
    return params, opt_state, aux


def save_checkpoint(path: Path, params: Params, opt_state, update: int) -> None:
    leaves = jax.tree.leaves(params)
    state_leaves = jax.tree.leaves(opt_state)
    arrays = {f"p{i}": np.asarray(x) for i, x in enumerate(leaves)}
    arrays.update({f"o{i}": np.asarray(x) for i, x in enumerate(state_leaves)})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    arrays["update"] = np.asarray(update)
    savez: Any = np.savez
    savez(str(path), **arrays)


def _restore(stored, prefix: str, tree):
    leaves, treedef = jax.tree.flatten(tree)
    arrays = []
    for index, leaf in enumerate(leaves):
        array = stored[f"{prefix}{index}"]
        if array.shape != jnp.shape(leaf):
            raise ValueError(
                f"checkpoint entry {prefix}{index} has shape {array.shape}, "
                f"but this model wants {jnp.shape(leaf)}"
            )
        arrays.append(jnp.asarray(array))
    return jax.tree.unflatten(treedef, arrays)


def widen_params(path: Path, params: Params) -> Params:
    """Load saved parameters into the shape of params, zero filling leaves that have grown."""
    stored = np.load(path)
    leaves, treedef = jax.tree.flatten(params)
    arrays = []
    for index, leaf in enumerate(leaves):
        array = jnp.asarray(stored[f"p{index}"])
        if array.shape == jnp.shape(leaf):
            arrays.append(array)
        elif array.shape[1:] == jnp.shape(leaf)[1:] and array.shape[0] <= jnp.shape(leaf)[0]:
            arrays.append(jnp.zeros(jnp.shape(leaf)).at[: array.shape[0]].set(array))
        else:
            raise ValueError(
                f"checkpoint entry p{index} has shape {array.shape}, which cannot widen "
                f"into {jnp.shape(leaf)}"
            )
    return jax.tree.unflatten(treedef, arrays)


def load_params(path: Path, params: Params) -> Params:
    return _restore(np.load(path), "p", params)


def load_checkpoint(path: Path, params: Params, opt_state):
    stored = np.load(path)
    return _restore(stored, "p", params), _restore(stored, "o", opt_state), int(stored["update"])


def learning_schedule(learning_rate: float, updates: int, hyper: Hyper):
    # linear_schedule counts optimiser steps, and each update runs
    # epochs * minibatches of them.
    steps = max(updates * hyper.epochs * hyper.minibatches, 1)
    return optax.linear_schedule(learning_rate, 0.0, steps)


def _labels(params: Params):
    return jax.tree_util.tree_map_with_path(
        lambda path, _: "critic" if path[0].name == "value" else "actor", params
    )


def optimiser(learning_rate: float, updates: int, hyper: Hyper, max_grad_norm: float = 0.5):
    schedule = learning_schedule(learning_rate, updates, hyper)

    def branch():
        return optax.chain(optax.clip_by_global_norm(max_grad_norm), optax.adam(schedule))

    return optax.multi_transform({"actor": branch(), "critic": branch()}, _labels)
