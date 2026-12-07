"""Plain PPO (clipped surrogate, GAE, Gaussian policy with a state-independent spread) for `TrackEnv`.

Nothing here is specific to pendulums beyond the environment's interface.  The networks are small
float32 MLPs; observations are normalized by running statistics that are updated after each
iteration's gradient steps.  `make_trainer` returns `init(key)` and a jitted `iterate(state)` that
collects `n_envs * n_steps` policy steps (environments that end are restarted at once) and does
`epochs` passes of `minibatches` gradient steps.  A truncated episode's last step is bootstrapped
with the critic's value of the state it was cut at; a terminated one is not.

`TrainState.steps` counts policy steps; times the environment's `step_s` it is the plant time the
policy has learned from, the sample count the project compares methods by.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from npend.rl.track_env import TrackEnv


class Config(NamedTuple):
    n_envs: int = 4096
    n_steps: int = 32
    gamma: float = 0.995
    lam: float = 0.95
    epochs: int = 5
    minibatches: int = 4
    lr: float = 3e-4
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 1.0
    reward_scale: float = 0.05
    init_std: float = 0.1
    hidden: tuple = (256, 256, 128)


class Params(NamedTuple):
    actor: tuple        # ((W, b), ...)
    log_std: Array      # ()
    critic: tuple


class Norm(NamedTuple):
    mean: Array         # (obs_dim,) float64
    var: Array
    count: Array        # ()


class Adam(NamedTuple):
    m: Params
    v: Params
    t: Array


class TrainState(NamedTuple):
    params: Params
    norm: Norm
    opt: Adam
    env: tuple          # batched EnvState
    obs: Array          # (n_envs, obs_dim)
    key: Array
    steps: Array        # () int64: policy steps collected so far


def _mlp_init(key, sizes, last_scale):
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        key, k = jax.random.split(key)
        scale = (last_scale if i == len(sizes) - 2 else 1.0) * jnp.sqrt(2.0 / a)
        layers.append((scale * jax.random.normal(k, (a, b), jnp.float32), jnp.zeros(b, jnp.float32)))
    return tuple(layers)


def _mlp(layers, x):
    for W, b in layers[:-1]:
        x = jax.nn.elu(x @ W + b)
    W, b = layers[-1]
    return x @ W + b


def init_params(key, obs_dim: int, cfg: Config) -> Params:
    ka, kc = jax.random.split(key)
    return Params(actor=_mlp_init(ka, (obs_dim, *cfg.hidden, 1), 0.01),
                  log_std=jnp.log(jnp.asarray(cfg.init_std, jnp.float32)),
                  critic=_mlp_init(kc, (obs_dim, *cfg.hidden, 1), 1.0))


def init_norm(obs_dim: int) -> Norm:
    return Norm(jnp.zeros(obs_dim), jnp.ones(obs_dim), jnp.asarray(1e-4))


def normalize(norm: Norm, obs):
    return jnp.clip((obs - norm.mean) / jnp.sqrt(norm.var + 1e-8), -10.0, 10.0).astype(jnp.float32)


def update_norm(norm: Norm, obs) -> Norm:
    """Running mean and variance after also seeing the rows of `obs`."""
    obs = obs.astype(jnp.float64)
    b_mean, b_var, b_n = obs.mean(0), obs.var(0), obs.shape[0]
    n = norm.count + b_n
    delta = b_mean - norm.mean
    mean = norm.mean + delta * b_n / n
    var = (norm.var * norm.count + b_var * b_n + delta ** 2 * norm.count * b_n / n) / n
    return Norm(mean, var, n)


def save_policy(path: str, params: Params, norm: Norm) -> None:
    """Write the policy (networks and observation statistics) to an .npz file."""
    np.savez(path, **{f"leaf{i}": np.asarray(v) for i, v in enumerate(jax.tree.leaves((params, norm)))})


def load_policy(path: str, obs_dim: int, cfg: Config = Config()) -> tuple[Params, Norm]:
    """Read a policy `save_policy` wrote for networks of `cfg.hidden` and observations of `obs_dim`."""
    like = (init_params(jax.random.key(0), obs_dim, cfg), init_norm(obs_dim))
    leaves, tree = jax.tree.flatten(like)
    with np.load(path) as z:
        if len(z.files) != len(leaves):
            raise ValueError(f"{path} holds {len(z.files)} arrays; a policy with hidden layers {cfg.hidden} has {len(leaves)}")
        new = [jnp.asarray(z[f"leaf{i}"]) for i in range(len(leaves))]
    for a, b in zip(new, leaves):
        if a.shape != b.shape:
            raise ValueError(f"{path} is not a policy for {obs_dim} observations and hidden layers {cfg.hidden}")
    return jax.tree.unflatten(tree, new)


def act_mean(params: Params, norm: Norm, obs):
    """The policy's mean action (not clipped) for one observation or a batch."""
    return _mlp(params.actor, normalize(norm, obs))[..., 0]


def value(params: Params, norm: Norm, obs):
    return _mlp(params.critic, normalize(norm, obs))[..., 0]


def _logp(mean, log_std, a):
    return -0.5 * ((a - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi)


def gae(reward, v, v_next, terminated, done, gamma: float, lam: float):
    """Advantages and returns over a leading time axis.  `v_next[t]` is the value of the state step
    t led to (before any restart); `terminated[t]` drops it; `done[t]` (terminated or truncated)
    stops the advantage of later steps flowing back."""
    delta = reward + gamma * v_next * (1.0 - terminated) - v

    def back(carry, x):
        d, stop = x
        adv = d + gamma * lam * (1.0 - stop) * carry
        return adv, adv

    _, adv = jax.lax.scan(back, jnp.zeros_like(delta[0]), (delta, done), reverse=True)
    return adv, adv + v


def _adam(params: Params, grads: Params, opt: Adam, lr: float, b1=0.9, b2=0.999, eps=1e-8):
    t = opt.t + 1
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, opt.m, grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, opt.v, grads)
    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
    params = jax.tree.map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + eps), params, m, v)
    return params, Adam(m, v, t)


def make_trainer(env: TrackEnv, cfg: Config = Config()):
    N, T = cfg.n_envs, cfg.n_steps
    batch = N * T
    if batch % cfg.minibatches:
        raise ValueError(f"n_envs * n_steps = {batch} is not a multiple of minibatches = {cfg.minibatches}")
    v_reset, v_step = jax.vmap(env.reset), jax.vmap(env.step)

    def init(key) -> TrainState:
        k_par, k_env, key = jax.random.split(key, 3)
        params = init_params(k_par, env.obs_dim, cfg)
        es, obs = v_reset(jax.random.split(k_env, N))
        zeros = jax.tree.map(jnp.zeros_like, params)
        return TrainState(params, init_norm(env.obs_dim), Adam(zeros, zeros, jnp.zeros((), jnp.float32)), es, obs,
                          key, jnp.zeros((), jnp.int64))

    def collect(params, norm, es, obs, key):
        def one(carry, _):
            es, obs, key = carry
            key, k_act, k_reset = jax.random.split(key, 3)
            mean = act_mean(params, norm, obs)
            a = mean + jnp.exp(params.log_std) * jax.random.normal(k_act, mean.shape, jnp.float32)
            es2, st = v_step(es, a)
            done = st.terminated | st.truncated
            es_new, obs_new = v_reset(jax.random.split(k_reset, N))
            es3 = jax.tree.map(lambda new, old: jnp.where(done.reshape((N,) + (1,) * (old.ndim - 1)), new, old),
                               es_new, es2)
            obs3 = jnp.where(done[:, None], obs_new, st.obs)
            out = (obs, a, _logp(mean, params.log_std, a), value(params, norm, obs), st.reward * cfg.reward_scale,
                   st.terminated, done, value(params, norm, st.obs))
            return (es3, obs3, key), out

        (es, obs, key), traj = jax.lax.scan(one, (es, obs, key), None, length=T)
        return es, obs, key, traj

    def loss_fn(params, norm, mb):
        obs, a, logp_old, adv, ret = mb
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        logp = _logp(act_mean(params, norm, obs), params.log_std, a)
        ratio = jnp.exp(logp - logp_old)
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        vf = 0.5 * ((value(params, norm, obs) - ret) ** 2).mean()
        entropy = params.log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e)
        clipped = (jnp.abs(ratio - 1) > cfg.clip).mean()
        return pg + cfg.vf_coef * vf - cfg.ent_coef * entropy, (pg, vf, clipped)

    def iterate(s: TrainState):
        es, obs, key, traj = collect(s.params, s.norm, s.env, s.obs, s.key)
        t_obs, t_a, t_logp, t_v, t_r, t_term, t_done, t_vnext = traj
        f = jnp.float32
        adv, ret = gae(t_r, t_v, t_vnext, t_term.astype(f), t_done.astype(f), cfg.gamma, cfg.lam)
        data = tuple(x.reshape((batch,) + x.shape[2:]) for x in (t_obs, t_a, t_logp, adv, ret))

        def epoch(carry, k):
            params, opt = carry
            perm = jax.random.permutation(k, batch).reshape(cfg.minibatches, -1)

            def minibatch(carry, idx):
                params, opt = carry
                (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, s.norm, tuple(x[idx] for x in data))
                norm_g = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree.leaves(grads)))
                grads = jax.tree.map(lambda g: g * jnp.minimum(1.0, cfg.max_grad_norm / (norm_g + 1e-8)), grads)
                params, opt = _adam(params, grads, opt, cfg.lr)
                return (params, opt), aux

            return jax.lax.scan(minibatch, (params, opt), perm)

        key, k_up = jax.random.split(key)
        (params, opt), (pg, vf, clipped) = jax.lax.scan(epoch, (s.params, s.opt), jax.random.split(k_up, cfg.epochs))
        ends = t_done.sum()
        metrics = dict(reward=t_r.mean() / cfg.reward_scale,                       # per policy step, unscaled
                       terminated=t_term.sum() / jnp.maximum(ends, 1),              # share of ended episodes that failed
                       episode_steps=batch / jnp.maximum(ends, 1),                  # policy steps per ended episode
                       std=jnp.exp(params.log_std), pg_loss=pg[-1].mean(), vf_loss=vf[-1].mean(),
                       clipped=clipped[-1].mean(), value=t_v.mean())
        return TrainState(params, update_norm(s.norm, data[0]), opt, es, obs, key, s.steps + batch), metrics

    return init, jax.jit(iterate)
