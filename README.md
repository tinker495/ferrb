[English](README.md) | [한국어](docs/ko/README.md)

# ferrb

[![CI](https://github.com/tinker495/ferrb/actions/workflows/ci.yml/badge.svg)](https://github.com/tinker495/ferrb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`ferrb` is a replay buffer engine for reinforcement learning, written in Rust with a NumPy interface for Python.

- **Uniform and prioritized replay (PER)**, with importance weights and `f64` priority trees that do not drift.
- **n-step returns** that stop at episode ends and keep `terminated` and `truncated` apart.
- **Frame stack compression**: one stored frame per step, rebuilt bit for bit when sampled.
- **Sequence replay** of `K + 1` observations for SPR- and BBF-style learners, from the same buffer as transitions.
- **Concurrent PER**: actor threads write while learner threads sample, for Sebulba- and APE-X-style training.
- **Fast hand-over to JAX and PyTorch**: 64-byte aligned or CUDA-pinned batches, and a background thread that draws and transfers them ahead.

## Installation

`ferrb` needs Python 3.11 or later and NumPy 1.26 or later. It is not on PyPI yet.

From source, which needs a [Rust toolchain](https://rustup.rs) of version 1.93 or later:

```bash
pip install "git+https://github.com/tinker495/ferrb"
# or, in a uv project
uv add "git+https://github.com/tinker495/ferrb"
```

From `v0.1.0` on, [GitHub Releases](https://github.com/tinker495/ferrb/releases) carry prebuilt wheels for Linux (`x86_64`, `aarch64`) only, for now. They need no Rust toolchain, and the wheel of a platform serves CPython 3.11 and later. On macOS, install from source with Rust 1.93 or later, as above.

## Quickstart

This example also needs `gymnasium` 1.0 or later.

```python
import gymnasium as gym
import numpy as np

import ferrb

WORKERS, N_STEP, GAMMA = 8, 3, 0.99

envs = gym.make_vec("CartPole-v1", num_envs=WORKERS)
buffer = ferrb.ReplayBuffer(
    100_000,  # slots over all workers
    {"unified_obs": (4,)},
    (1,),
    worker_size=WORKERS,
    n_step=N_STEP,
    gamma=GAMMA,
    alpha=0.6,  # prioritized; leave it out to sample uniformly
)

obs, _ = envs.reset(seed=0)
resetting = np.zeros(WORKERS, bool)
for _ in range(1_000):
    action = envs.action_space.sample()
    next_obs, reward, terminated, truncated, _ = envs.step(action)
    buffer.add(
        {"unified_obs": obs},
        action,
        reward,
        {"unified_obs": next_obs},
        terminated,  # no bootstrapping past this step
        truncated,  # the window is cut here, but its value is still bootstrapped
        store_mask=~resetting,  # skip the dummy step on which an environment resets
    )
    resetting = terminated | truncated
    obs = next_obs

batch = buffer.sample(256, beta=0.4)
next_values = np.zeros((256, 1), np.float32)  # your target network on batch["nxtobses"]
not_terminated = 1.0 - batch["terminateds"]
targets = batch["rewards"] + GAMMA**N_STEP * not_terminated * next_values
td_errors = targets[:, 0]  # minus your network's prediction
buffer.update_priorities(batch["indexes"], td_errors)
```

At an episode end, `nxtobs_t` must be the final observation, not the one after the reset. Gymnasium's default autoreset mode returns it that way, followed by the dummy step that `store_mask` skips.

## One buffer for every use

`ReplayBuffer` stores steps, and each call decides what to draw from them:

| Method | Does |
| --- | --- |
| `add(...)` | Records one step of all workers |
| `add_worker(worker_id, ...)` | Records one step of one worker, from actor threads that run side by side |
| `sample(batch_size)` | Draws transitions, for DQN, SAC, TD3 or Rainbow |
| `sample_sequences(batch_size, length)` | Draws sequences of `length` (`K`) steps, for SPR or BBF |
| `series_spec(*, sequence_length=None)` | Reports the window and successor position for each observation key |
| `sample_series(batch_size, beta=0.4, *, sequence_length=None, uniform=False)` | Draws transitions or sequences with one time axis per observation |
| `prefetch_series(batch_size, ...)` | Prefetches series with the same options as `prefetch` |
| `update_priorities(indexes, priorities)` | Sets new priorities |
| `prefetch(batch_size, ...)` | Draws batches of either kind ahead, in a background thread |

Three constructor arguments decide how it samples:

- **`alpha`** turns on priorities. With `None`, the default, sampling is uniform, and everything that has to do with priorities raises `ValueError`. A prioritized buffer still draws a uniform batch on request, with `uniform=True`.
- **`n_step`** applies to transitions only. Sequences carry the reward of each step.
- **`horizon`** is the number of steps that must follow a slot before it is sampled, `n_step` by default. Sequences that reach past the newest step are cut there, and `filled` marks the missing part. Set `horizon` to your sequence length to avoid such sequences.

The [type stubs](python/ferrb/__init__.pyi) document every argument. Batches are dicts of NumPy arrays:

| Key | `sample` | `sample_sequences` |
| --- | --- | --- |
| `obses` | dict of `(B, *obs)` | dict of `(B, K + 1, *obs)` |
| `nxtobses` | dict of `(B, *obs)` | – |
| `actions` | `(B, *action)` | `(B, K, *action)` |
| `rewards` | `float32 (B, 1)` | `float32 (B, K)` |
| `terminateds` | `float32 (B, 1)` | `bool (B, K)` |
| `filled` | – | `bool (B, K)` |
| `weights`, `indexes` (drawn by priority) | `float32 (B,)`, `uint64 (B,)` | `float32 (B,)`, `uint64 (B,)` |

With `reuse_pool=True`, the default, later batches are written over the arrays of earlier ones, but only once nothing refers to them any more.

### Observation series

Use `sample_series` to receive `obs_series` in place of `obses` and `nxtobses`. All other fields match `sample` or, with `sequence_length=K` for K ≥ 1, `sample_sequences`. The same seed and single-threaded call history give the same draws. You can query `series_spec` before the first draw.

| Column and call | `(window, next_offset)` | Shape in `obs_series` |
| --- | --- | --- |
| Whole observation, transition | `(1, 1)` | `(B, 2, *shape)` |
| Compressed image, linked one-step transition | `(F, 1)` | `(B, F + 1, H, W, C)` |
| Compressed image, `n_step >= 2` or `explicit_next` | `(F, F)` | `(B, 2 * F, H, W, C)` |
| Whole observation, sequence | `(1, None)` | `(B, K + 1, *shape)` |
| Compressed image, sequence | `(F, None)` | `(B, K + F, H, W, C)` |

Vectors, uncompressed images and `n_frames=1` use whole observations. For compressed images, `F = n_frames` and each entry holds one frame, oldest first. The successor position is fixed for every transition in a column, even if an episode ended early.

```python
spec = buffer.series_spec()
batch = buffer.sample_series(32)
for key, entries in batch["obs_series"].items():
    window, start = spec[key]
    current = entries[:, :window]
    successor = entries[:, start : start + window]
```

Both `current` and `successor` keep the window axis. For vectors their shape is `(B, 1, *shape)`. Use `current[:, 0]` to get `(B, *shape)`.

For sequences, pass the same `sequence_length=K` to both calls. Frame windows advance one entry per step. After the last successor, the final frame repeats. To reproduce padded stacks for row `b` at step `t`, start at `min(t, int(batch["filled"][b].sum()))`. To restore the channel-stacked image, move the frame axis just before the channel axis and merge the two.

`prefetch_series` accepts `sequence_length`, `beta`, `uniform`, `depth` and `transform` as keyword arguments. Use it in a `with` block just like `prefetch`.

### Upgrading from v0.1

`ReplayBuffer` replaces the four other classes:

| v0.1 | v0.2 |
| --- | --- |
| `PrioritizedReplayBuffer(...)` | `ReplayBuffer(..., alpha=0.6)` |
| `ConcurrentPrioritizedReplayBuffer(...)` | `ReplayBuffer(..., alpha=0.6)` |
| `SequenceReplayBuffer(..., sequence_length=K)`, `sample(B)` | `ReplayBuffer(..., horizon=K)`, `sample_sequences(B, K)` |
| `PrioritizedSequenceReplayBuffer(..., sequence_length=K)`, `sample(B)` | `ReplayBuffer(..., horizon=K, alpha=0.6)`, `sample_sequences(B, K)` |

`update_priorities` now only accepts `uint64` indexes, because JAX silently narrows them to `uint32` on its devices.

## Feeding a GPU

`prefetch` draws the next batches and moves them to the device while the learner computes on the current one:

```python
import jax


def to_device(batch):
    indexes = batch.pop("indexes")  # stays on the host, for update_priorities
    return jax.device_put(batch), indexes


with buffer.prefetch(256, depth=2, transform=to_device) as batches:
    for _, (batch, indexes) in zip(range(1_000), batches):
        td_errors = train_step(batch)  # yours
        buffer.update_priorities(indexes, td_errors)
```

Up to `depth` batches are drawn before the priorities of the current one are updated. Because the thread runs beside your own, two runs with the same seed can differ.

`pool_memory="pinned"` puts batches into page-locked memory, which CUDA copies faster. It finds `libcudart` at run time and raises `RuntimeError` if there is none. `allocator=` takes a function that allocates the arrays in some other way.

- **With JAX, start with the default `"aligned"`.** JAX copies every batch through a buffer of its own, so pinned memory gains nothing. This setting, made before JAX first uses the GPU, turns the extra copy off, but measure your whole training step before you keep it: `jax.config.update("jax_pjrt_client_create_options", {"should_stage_host_to_device_transfers": False})`.
- **PyTorch:** keep a reference to the batch until a `non_blocking=True` copy is complete. PyTorch does not keep one, and `ferrb` may otherwise write the next batch into the same memory.
## What the buffer guarantees

1. **Termination is not truncation.** Only `terminated` stops the bootstrap. Both end the n-step window and keep the true final observation.
2. **Masked rows leave no trace.** A worker whose `store_mask` is `False` is not touched.
3. **Workers never mix.** Each owns a contiguous ring, and no window reaches into another one.
4. **Only complete windows are sampled.** Transitions appear once their n-step return is final, and disappear as soon as a frame or step they need is overwritten.
5. **Compressed frame stacks are exact.** They match the uncompressed input bit for bit, including reset padding and life-loss episodes.
6. **Priorities stay precise.** Tree sums are recomputed instead of adjusted, and an empty slot is never drawn.

[docs/architecture.md](docs/architecture.md) explains each of them and the design behind it.

## Benchmarks

The suite compares `ferrb` with a [`cpprb` fork](https://github.com/tinker495/cpprb) at commit `2b14f4b4` on the same data:

```bash
uv run --group bench python -m benchmarks
```

It takes about 90 seconds on an idle machine, needs about 11 GB of free RAM, and exits with an error if `ferrb` misses a limit.

Measured on a Ryzen 7 7800X3D under WSL2 with Python 3.11.18 and NumPy 2.4.6. Times are **mean / median** of one run, with Humanoid-v4-sized transitions (376 observations, 17 actions), a capacity of one million and 50,000 rows already stored.

| Operation | `ferrb` | `cpprb` | Limit |
| --- | --- | --- | --- |
| `add`, 1 worker, uniform | 0.601 / 0.451 µs | 11.875 / 11.199 µs | 2 µs |
| `add`, 1 worker, PER, 3-step | 0.664 / 0.527 µs | 129.550 / 114.536 µs | 2 µs |
| `add`, 8 workers, uniform | 0.338 / 0.215 µs per worker | 1.643 / 1.532 µs per worker | 0.5 µs |
| `add`, 8 workers, PER, 3-step | 0.428 / 0.298 µs per worker | 128.973 / 124.830 µs per worker | 0.5 µs |
| `add`, 64 workers, uniform | 0.408 / 0.283 µs per worker | 0.353 / 0.333 µs per worker | 0.5 µs |
| `add`, 64 workers, PER, 3-step | 0.402 / 0.285 µs per worker | 114.954 / 112.818 µs per worker | 0.5 µs |
| `add`, 256 workers, uniform | 0.401 / 0.309 µs per worker | **0.230 / 0.223 µs per worker** | 0.5 µs |
| `add`, 256 workers, PER, 3-step | 0.443 / 0.348 µs per worker | 126.333 / 125.929 µs per worker | 0.5 µs |
| `sample(512)` + `update_priorities` | 0.149 / 0.143 ms | 0.369 / 0.363 ms | 0.3 ms |
| `sample(16384)` + `update_priorities` | 3.324 / 3.298 ms | 12.478 / 12.449 ms | 7 ms |
| Memory, one million Atari steps | 6.690 GiB (7.184 GB) | 32.980 GiB (35.412 GB), extrapolated | 7 GiB |

Read these numbers with the following in mind:

- **`cpprb` is faster at uniform `add` with many workers.** It wins at 256 workers, and its mean is slightly lower at 64.
- **A full buffer samples more slowly.** Once all one million slots are in use, `sample(512)` with its update takes 0.316 / 0.309 ms, which is over the 0.3 ms limit. The limits apply to 50,000 stored rows.
- **The means of prioritized `add` lie close to their limit.** Over 20 processes they ranged from 0.395 to 0.471 µs for 8 workers and from 0.440 to 0.486 µs for 256. A short disturbance can push one past it: in one of three full runs, 8 workers took 0.520 µs.
- **`cpprb` has no multi-worker n-step mode**, so the suite completes the transitions of each worker in a small `cpprb` buffer of its own before copying them to the shared one.
- **Memory** is the resident size of a fresh process that stored one million `84x84x4 uint8` stacks with PER and 3-step returns. The raw frames alone take 6.571 GiB. The `cpprb` value covers the buffer alone and is ten times the 3.541 GB measured for 100,000 steps, with current observations compressed and next observations stored whole.

## Architecture

| Crate | Role |
| --- | --- |
| [`crates/ferrb-core`](crates/ferrb-core) | The engine in pure Rust: rings, n-step returns, trees, shards and window rebuilding. It has no Python dependency and is `#![forbid(unsafe_code)]`. |
| [`crates/ferrb-py`](crates/ferrb-py) | The PyO3 bindings: argument checks, NumPy conversion, GIL handling, `BatchPool`, which reuses output arrays, and `Prefetcher`, which draws batches ahead. |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the setup and [AGENTS.md](AGENTS.md) for the engineering rules, which hold for people and coding agents alike.

## License

[MIT](LICENSE)
