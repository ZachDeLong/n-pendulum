"""TQC (truncated quantile critics, Kuznetsov et al. 2020) for `TrackEnv`: the off-policy baseline.

SAC with a tanh-Gaussian actor and an automatically tuned temperature, whose critics each predict
`n_quantiles` quantiles of the return; the target pools the quantiles of all target critics for
the next action, sorts them and drops the `drop * n_critics` largest.  Transitions go to a replay
buffer on the device and are reused: each iteration steps `n_envs` environments once and does
`updates` gradient steps on batches from the buffer, once `warmup` transitions are in it.  As in
`ppo`, a truncated episode's last transition bootstraps from the state it was cut at (the buffer
keeps `terminated` only), observations are normalized by running statistics and
`TrainState.steps` counts policy steps.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from npend.rl.ppo import Adam, Norm, _adam, init_norm, normalize, update_norm
from npend.rl.track_env import TrackEnv

LOG_STD_MIN, LOG_STD_MAX = -5.0, 1.0


class Config(NamedTuple):
    n_envs: int = 64
    updates: int = 16             # gradient steps per iteration: updates / n_envs per transition
    batch: int = 256
    buffer: int = 1_000_000       # transitions
    warmup: int = 10_000          # transitions in the buffer before the first gradient step
    gamma: float = 0.995
    tau: float = 0.005            # target critics follow the critics at this rate
    lr: float = 3e-4
    reward_scale: float = 0.05
    n_critics: int = 2
    n_quantiles: int = 25
    drop: int = 2                 # largest target quantiles dropped per critic
    init_log_std: float = -2.0
    target_entropy: float = -1.0
    hidden: tuple = (256, 256)


class Params(NamedTuple):
    actor: tuple        # ((W, b), ...) -> (mean, log std) before the squashing
    critics: tuple      # n_critics of ((W, b), ...) -> n_quantiles
    log_alpha: Array    # ()


class Buffer(NamedTuple):
    obs: Array          # (size, obs_dim) float32
    act: Array          # (size,) float32, the squashed action
    reward: Array       # (size,) float32, scaled
    next_obs: Array     # (size, obs_dim) the state the step led to, before any restart
    terminated: Array   # (size,) float32
    ptr: Array          # () int32: where the next transition goes
    filled: Array       # () int32


class TrainState(NamedTuple):
    params: Params
    target: tuple       # target critics
    norm: Norm
    opt: Adam
    buffer: Buffer
    env: tuple          # batched EnvState
    obs: Array          # (n_envs, obs_dim)
    key: Array
    steps: Array        # () int64: policy steps collected so far


def _mlp_init(key, sizes):
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        key, k = jax.random.split(key)
        layers.append((jnp.sqrt(2.0 / a) * jax.random.normal(k, (a, b), jnp.float32), jnp.zeros(b, jnp.float32)))
    return tuple(layers)


def _mlp(layers, x):
    for W, b in layers[:-1]:
        x = jax.nn.relu(x @ W + b)
    W, b = layers[-1]
    return x @ W + b


def init_params(key, obs_dim: int, cfg: Config) -> Params:
    ka, *kc = jax.random.split(key, 1 + cfg.n_critics)
    actor = _mlp_init(ka, (obs_dim, *cfg.hidden, 2))
    W, b = actor[-1]
    actor = actor[:-1] + ((0.01 * W, b),)                    # near-zero mean, the initial spread
    critics = tuple(_mlp_init(k, (obs_dim + 1, *cfg.hidden, cfg.n_quantiles)) for k in kc)
    return Params(actor, critics, jnp.zeros((), jnp.float32))


def _dist(actor, cfg_log_std: float, x):
    out = _mlp(actor, x)
    return out[..., 0], jnp.clip(out[..., 1] + cfg_log_std, LOG_STD_MIN, LOG_STD_MAX)


def act_mean(actor_and_shift, norm: Norm, obs):
    """The policy's action without exploration noise, for one observation or a batch.
    `actor_and_shift` is (actor layers, init_log_std), what `save_policy` stores."""
    actor, shift = actor_and_shift
    return jnp.tanh(_dist(actor, shift, normalize(norm, obs))[0])


def _sample(actor, shift, x, key):
    """(squashed action, its log probability) for normalized observations x."""
    mean, log_std = _dist(actor, shift, x)
    u = mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape, jnp.float32)
    a = jnp.tanh(u)
    logp = -0.5 * ((u - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi) - jnp.log(1 - a ** 2 + 1e-6)
    return a, logp


def _quantiles(critics, x, a):
    """(n_critics, batch, n_quantiles)"""
    xa = jnp.concatenate([x, a[..., None]], axis=-1)
    return jnp.stack([_mlp(c, xa) for c in critics])


def quantile_huber(pred, target):
    """Mean quantile Huber loss (kappa 1) of predicted quantiles (batch, M) against target atoms (batch, K)."""
    M = pred.shape[-1]
    tau = (jnp.arange(M, dtype=jnp.float32) + 0.5) / M
    diff = target[:, None, :] - pred[:, :, None]
    huber = jnp.where(jnp.abs(diff) <= 1.0, 0.5 * diff ** 2, jnp.abs(diff) - 0.5)
    return (jnp.abs(tau[None, :, None] - (diff < 0)) * huber).mean()


def save_policy(path: str, params: Params, norm: Norm, cfg: Config) -> None:
    leaves = jax.tree.leaves((params.actor, norm))
    np.savez(path, init_log_std=np.float32(cfg.init_log_std), **{f"leaf{i}": np.asarray(v) for i, v in enumerate(leaves)})


def load_policy(path: str, obs_dim: int, cfg: Config = Config()):
    """((actor layers, init_log_std), norm) as `act_mean` takes them, from a file `save_policy` wrote."""
    like = (init_params(jax.random.key(0), obs_dim, cfg).actor, init_norm(obs_dim))
    leaves, tree = jax.tree.flatten(like)
    with np.load(path) as z:
        if len(z.files) != len(leaves) + 1:
            raise ValueError(f"{path} holds {len(z.files) - 1} arrays; a policy with hidden layers {cfg.hidden} has {len(leaves)}")
        new = [jnp.asarray(z[f"leaf{i}"]) for i in range(len(leaves))]
        shift = float(z["init_log_std"])
    for a, b in zip(new, leaves):
        if a.shape != b.shape:
            raise ValueError(f"{path} is not a policy for {obs_dim} observations and hidden layers {cfg.hidden}")
    actor, norm = jax.tree.unflatten(tree, new)
    return (actor, shift), norm


def make_trainer(env: TrackEnv, cfg: Config = Config(), chunk: int = 256):
    """init(key) and a jitted iterate(state) -> (state, metrics) that runs `chunk` iterations."""
    N, D = cfg.n_envs, env.obs_dim
    keep = cfg.n_critics * (cfg.n_quantiles - cfg.drop)
    if cfg.warmup < cfg.batch or cfg.buffer < cfg.warmup:
        raise ValueError("need batch <= warmup <= buffer")
    v_reset, v_step = jax.vmap(env.reset), jax.vmap(env.step)
    shift = cfg.init_log_std

    def init(key) -> TrainState:
        k_par, k_env, key = jax.random.split(key, 3)
        params = init_params(k_par, D, cfg)
        es, obs = v_reset(jax.random.split(k_env, N))
        zeros = jax.tree.map(jnp.zeros_like, params)
        f = jnp.float32
        buf = Buffer(jnp.zeros((cfg.buffer, D), f), jnp.zeros(cfg.buffer, f), jnp.zeros(cfg.buffer, f),
                     jnp.zeros((cfg.buffer, D), f), jnp.zeros(cfg.buffer, f), jnp.zeros((), jnp.int32),
                     jnp.zeros((), jnp.int32))
        return TrainState(params, params.critics, init_norm(D), Adam(zeros, zeros, jnp.zeros((), f)), buf, es, obs,
                          key, jnp.zeros((), jnp.int64))

    def losses(params: Params, target, norm, batch, key):
        obs, act, reward, next_obs, terminated = batch
        x, x2 = normalize(norm, obs), normalize(norm, next_obs)
        k1, k2 = jax.random.split(key)
        alpha = jnp.exp(params.log_alpha)
        a2, logp2 = _sample(params.actor, shift, x2, k1)
        z2 = _quantiles(target, x2, a2)                                         # (C, B, M)
        z2 = jnp.sort(jnp.moveaxis(z2, 0, 1).reshape(z2.shape[1], -1), axis=1)[:, :keep]
        y = reward[:, None] + cfg.gamma * (1.0 - terminated[:, None]) * (z2 - alpha * logp2[:, None])
        y = jax.lax.stop_gradient(y)
        z = _quantiles(params.critics, x, act)
        critic = sum(quantile_huber(z[i], y) for i in range(cfg.n_critics))
        a_new, logp = _sample(params.actor, shift, x, k2)
        q_new = _quantiles(jax.lax.stop_gradient(params.critics), x, a_new).mean(axis=(0, 2))
        actor = (jax.lax.stop_gradient(alpha) * logp - q_new).mean()
        temperature = -(params.log_alpha * jax.lax.stop_gradient(logp + cfg.target_entropy)).mean()
        return critic + actor + temperature, (critic, z.mean(), -logp.mean())

    def update(norm, buf, carry, key):
        params, target, opt = carry
        k_idx, k_loss = jax.random.split(key)
        idx = jax.random.randint(k_idx, (cfg.batch,), 0, jnp.maximum(buf.filled, 1))
        batch = (buf.obs[idx], buf.act[idx], buf.reward[idx], buf.next_obs[idx], buf.terminated[idx])
        (_, aux), grads = jax.value_and_grad(losses, has_aux=True)(params, target, norm, batch, k_loss)
        params, opt = _adam(params, grads, opt, cfg.lr)
        target = jax.tree.map(lambda t, c: t + cfg.tau * (c - t), target, params.critics)
        return (params, target, opt), aux

    def one(s: TrainState, _):
        key, k_act, k_reset, k_up = jax.random.split(s.key, 4)
        a, _ = _sample(s.params.actor, shift, normalize(s.norm, s.obs), k_act)
        es2, st = v_step(s.env, a)
        done = st.terminated | st.truncated
        es_new, obs_new = v_reset(jax.random.split(k_reset, N))
        es3 = jax.tree.map(lambda new, old: jnp.where(done.reshape((N,) + (1,) * (old.ndim - 1)), new, old), es_new, es2)
        obs3 = jnp.where(done[:, None], obs_new, st.obs)
        b = s.buffer
        idx = (b.ptr + jnp.arange(N, dtype=jnp.int32)) % cfg.buffer
        buf = Buffer(b.obs.at[idx].set(s.obs), b.act.at[idx].set(a), b.reward.at[idx].set(st.reward * cfg.reward_scale),
                     b.next_obs.at[idx].set(st.obs), b.terminated.at[idx].set(st.terminated.astype(jnp.float32)),
                     (b.ptr + N) % cfg.buffer, jnp.minimum(b.filled + N, cfg.buffer))
        norm = update_norm(s.norm, s.obs)
        carry = (s.params, s.target, s.opt)

        def learn(carry):                 # the buffer is only read here, so the branch does not copy it
            return jax.lax.scan(lambda c, k: update(norm, buf, c, k), carry, jax.random.split(k_up, cfg.updates))

        def wait(carry):
            z = jnp.zeros(cfg.updates, jnp.float32)
            return carry, (z, z, z)

        (params, target, opt), (critic, q, entropy) = jax.lax.cond(buf.filled >= cfg.warmup, learn, wait, carry)
        out = (st.reward.mean(), done.sum(), st.terminated.sum(), critic.mean(), q.mean(), entropy.mean())
        return TrainState(params, target, norm, opt, buf, es3, obs3, key, s.steps + N), out

    def iterate(s: TrainState):
        s, (reward, ends, fails, critic, q, entropy) = jax.lax.scan(one, s, None, length=chunk)
        n_ends = ends.sum()
        metrics = dict(reward=reward.mean(), terminated=fails.sum() / jnp.maximum(n_ends, 1),
                       episode_steps=chunk * N / jnp.maximum(n_ends, 1), alpha=jnp.exp(s.params.log_alpha),
                       critic_loss=critic[-1], q=q[-1], entropy=entropy[-1])
        return s, metrics

    return init, jax.jit(iterate)
