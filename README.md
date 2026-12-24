[English](README.md) | [한국어](docs/ko/README.md)

# ferrb

[![CI](https://github.com/tinker495/ferrb/actions/workflows/ci.yml/badge.svg)](https://github.com/tinker495/ferrb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`ferrb` is a replay buffer engine for reinforcement learning, written in Rust with a NumPy interface for Python.

- **Uniform and prioritized replay (PER)**, with importance weights and `f64` priority trees that do not drift.
- **n-step returns** that stop at episode ends and keep `terminated` and `truncated` apart.
- **Frame stack compression**: one stored frame per step, rebuilt bit for bit when sampled.
- **Sequence replay** of `K + 1` observations for SPR- and BBF-style learners.
- **Concurrent PER**: actor threads write while learner threads sample, for Sebulba- and APE-X-style training.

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
buffer = ferrb.PrioritizedReplayBuffer(
    100_000,  # slots over all workers
    {"unified_obs": (4,)},
    (1,),
    worker_size=WORKERS,
    n_step=N_STEP,
    gamma=GAMMA,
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

## Buffers

| Class | Samples | Use it for |
| --- | --- | --- |
| `ReplayBuffer` | Transitions, uniformly | DQN, SAC, TD3 |
| `PrioritizedReplayBuffer` | Transitions, by priority | PER, Rainbow-style agents |
| `SequenceReplayBuffer` | Sequences of `K` steps, uniformly | SPR-style learners without priorities |
| `PrioritizedSequenceReplayBuffer` | Sequences of `K` steps, by the priority of the first | SPR, BBF |
| `ConcurrentPrioritizedReplayBuffer` | Transitions, by priority | Actor threads that call `add_worker(worker_id, ...)` |

All classes take the same constructor arguments, and the sequence classes also require `sequence_length`. The [type stubs](python/ferrb/__init__.pyi) document every argument, and `sample` returns a dict of NumPy arrays:

| Key | Transitions | Sequences |
| --- | --- | --- |
| `obses` | dict of `(B, *obs)` | dict of `(B, K + 1, *obs)` |
| `nxtobses` | dict of `(B, *obs)` | – |
| `actions` | `(B, *action)` | `(B, K, *action)` |
| `rewards` | `float32 (B, 1)` | `float32 (B, K)` |
| `terminateds` | `float32 (B, 1)` | `bool (B, K)` |
| `filled` | – | `bool (B, K)` |
| `weights`, `indexes` (prioritized) | `float32 (B,)`, `uint64 (B,)` | `float32 (B,)`, `uint64 (B,)` |

With `reuse_pool=True`, the default, a later `sample` writes over the arrays of earlier batches, but only once nothing refers to them any more.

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
| `add`, 1 worker, uniform | 0.751 / 0.434 µs | 11.507 / 10.856 µs | 2 µs |
| `add`, 1 worker, PER, 3-step | 0.635 / 0.493 µs | 115.259 / 105.094 µs | 2 µs |
| `add`, 8 workers, uniform | 0.334 / 0.214 µs per worker | 1.545 / 1.457 µs per worker | 0.5 µs |
| `add`, 8 workers, PER, 3-step | 0.423 / 0.296 µs per worker | 121.942 / 118.844 µs per worker | 0.5 µs |
| `add`, 64 workers, uniform | 0.396 / 0.269 µs per worker | 0.372 / 0.350 µs per worker | 0.5 µs |
| `add`, 64 workers, PER, 3-step | 0.431 / 0.301 µs per worker | 119.290 / 117.593 µs per worker | 0.5 µs |
| `add`, 256 workers, uniform | 0.410 / 0.307 µs per worker | **0.243 / 0.240 µs per worker** | 0.5 µs |
| `add`, 256 workers, PER, 3-step | 0.474 / 0.363 µs per worker | 122.592 / 119.339 µs per worker | 0.5 µs |
| `sample(512)` + `update_priorities` | 0.160 / 0.153 ms | 0.340 / 0.332 ms | 0.3 ms |
| `sample(16384)` + `update_priorities` | 3.385 / 3.330 ms | 11.818 / 11.690 ms | 7 ms |
| Memory, one million Atari steps | 6.689 GiB (7.182 GB) | 32.980 GiB (35.412 GB), extrapolated | 7 GiB |

Read these numbers with the following in mind:

- **`cpprb` is faster at uniform `add` with many workers.** It wins at 256 workers, and its mean is slightly lower at 64.
- **A full buffer samples more slowly.** Once all one million slots are in use, `sample(512)` with its update takes 0.352 / 0.345 ms, which is over the 0.3 ms limit. The limits apply to 50,000 stored rows.
- **The margin for 256 prioritized workers is about 5%.** A slower or busier machine can miss that limit.
- **`cpprb` has no multi-worker n-step mode**, so the suite completes the transitions of each worker in a small `cpprb` buffer of its own before copying them to the shared one.
- **Memory** is the resident size of a fresh process that stored one million `84x84x4 uint8` stacks with PER and 3-step returns. The raw frames alone take 6.571 GiB. The `cpprb` value covers the buffer alone and is ten times the 3.541 GB measured for 100,000 steps, with current observations compressed and next observations stored whole.

## Architecture

| Crate | Role |
| --- | --- |
| [`crates/ferrb-core`](crates/ferrb-core) | The engine in pure Rust: rings, n-step returns, trees, shards and window rebuilding. It has no Python dependency and is `#![forbid(unsafe_code)]`. |
| [`crates/ferrb-py`](crates/ferrb-py) | The PyO3 bindings: argument checks, NumPy conversion, GIL handling and `BatchPool`, which reuses output arrays. |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the setup and [AGENTS.md](AGENTS.md) for the engineering rules, which hold for people and coding agents alike.

## License

[MIT](LICENSE)
