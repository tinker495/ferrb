# Architecture

This document describes how `ferrb` stores, samples and hands out data, and which properties every change must preserve. For installation and usage, see the [README](../README.md); for engineering rules, see [AGENTS.md](../AGENTS.md).

The original specification survives in Korean as [docs/ko/SPEC.md](ko/SPEC.md), with the changes of v0.2 in its section 8. Comments in tests and benchmarks that cite a "SPEC" section use its numbering: section 4 is the [Python contract](#python-boundary), and section 6.2 holds the [performance gates](#performance-gates). Where the two documents differ, this one applies.

## Layers

| Layer | Owns | Must not know |
| --- | --- | --- |
| `python/ferrb` | Exports and type stubs | – |
| `crates/ferrb-py` | Argument checks, NumPy arrays, the GIL, batch memory, `BatchPool`, `Prefetcher` | How data is stored |
| `crates/ferrb-core` | Rings, n-step returns, trees, shards, sampling | Python, PyO3, NumPy, CUDA |

The core reads and writes plain byte slices and is `#![forbid(unsafe_code)]`. Its tests and benchmarks run without Python.

| Core module | Contents |
| --- | --- |
| `schema` | `DType`, `ColumnSpec`, `WindowSpec`, `StorageMode`, `PadPolicy` |
| `storage` | `ColumnStore` and its in-memory implementation, `MemoryColumn` |
| `ring` | `SlotMeta`, per-worker rings, deferred n-step returns, episode boundaries |
| `frames`, `window` | Frame stack layout; rebuilding transitions, stacks and sequences |
| `tree` | `PriorityTree`, `SumTree8`, `MinTree8` |
| `shard`, `router` | Locked shards, their summaries, and splitting a batch over them |
| `replay` | The buffer itself: configuration, `add`, `sample`, `update_priorities` |
| `rng` | Seeded `Xoshiro256++` streams |

| Binding module | Contents |
| --- | --- |
| `arguments` | Checks and conversion of arguments |
| `bindings` | `ReplayBuffer`, and when to release the GIL |
| `memory` | Aligned, CUDA-pinned and custom allocations as NumPy arrays |
| `pool` | `BatchPool`: reuse of batch arrays |
| `prefetch` | `Prefetcher`: drawing batches in a background thread |

## Core data model

### Columns

Each observation key and the action form a column of fixed-size rows behind the `ColumnStore` trait. `MemoryColumn` starts on a 64-byte boundary and leaves its pages untouched until they are written, so an unfilled buffer costs no resident memory.

- `linked_ring`, the default, stores each observation once. The next observation is the following slot, the worker's newest observation (the *worker tip*), or a separate boundary row kept for an episode end.
- `explicit_next` also stores the next observation of every slot, for data whose steps do not follow each other. It cannot be combined with frame stack compression.

The reward of every single step has a column of its own. It takes 4 MB per million steps and lets sequences return raw rewards from a buffer whose transitions span several steps.

### Slots

Every slot has 32 bytes of metadata, checked at compile time:

| `SlotMeta` field | Meaning |
| --- | --- |
| `abs_step: u64` | Position in the worker's stream of steps |
| `episode_id: u64` | Increments after every terminated or truncated step |
| `birth_step: u32` | Global insertion counter, unused so far |
| `target_slot: u32` | Slot of the n-step successor, `TARGET_WORKER_TIP` or `TARGET_BOUNDARY` |
| `nstep_reward: f32` | Discounted reward sum of the window |
| `nstep_done: u8` | 1 only if the window ended by termination |
| `stack_depth: u8` | Consecutive frames available to the frame stack |
| `flags: u8` | Ready, terminated, truncated |

n-step results are computed once, when the window completes, so sampling only reads them.

### One buffer, two kinds of batches

Storage does not depend on what is sampled, so a single `ReplayBuffer` serves every use. Each call decides what it draws:

- `sample` returns transitions with the cached n-step results.
- `sample_sequences` returns `length` consecutive steps with the reward of each. The length may differ from call to call.

Both draw from the same ready slots, in proportion to the priorities if the buffer has any. `uniform=True` ignores them for one batch and thus returns neither weights nor indexes. `beta=0.0` is something else: it draws by priority and sets every weight to 1.

`alpha=None`, the default, builds no trees. Arguments that only make sense with priorities are then rejected.

### Compact observations

With `compress_observations=True`, both calls and their prefetch variants accept `stack_frames=False`. The [batch layouts](../README.md#sampling-individual-frames) keep the column dtypes. A single frame writer starts with the original stack of `F = n_frames` frames, copies the required later frames in worker order, then reads the final successor from a linked slot, boundary row or worker tip. Any unused positions repeat that last frame.

- A sequence reserves `K + F` frames. All windows up to and including the successor at `filled.sum()` for that row reconstruct exactly. Clamp later window starts to this position to repeat the entire final stack. Plain columns retain all `K + 1` observations.
- A transition reserves `F + min(n_step, F)` frames. The completed return spans `k` steps, obtained from the boundary owner's absolute step when the cached target is a boundary. Otherwise `k = n_step`. Only the last `min(k, F)` new frames are needed. For `k > F` this skips the gap between stacks. The pooled `uint8` array `frame_offsets` records the successor start `min(k, F)` for each row. A fixed start would yield a shifted stack on early termination or truncation. Plain columns store the two endpoints together in `obses`.
- With `F = 1` the stored layout stays unchanged. Each transition has two observations and its offset is always 1.

### Priority trees

`SumTree8` and `MinTree8` are 8-ary `f64` trees whose nodes fill exactly one 64-byte cache line. An update recomputes each ancestor from its eight children. It never propagates differences, because those would accumulate rounding error. Inactive slots hold `0.0` in the sum tree and infinity in the min tree.

Importance weights are `(min_priority / priority) ** beta`. The minimum covers all shards (`global_min`); `batch_max` divides by the largest weight of the batch instead.

### Shards and routers

Workers are divided over shards, `min(worker_size, 16)` by default. Each `Shard` holds the rings and trees of its workers behind one `parking_lot::RwLock` and publishes a `ShardSummary` (total priority, minimum priority, ready count) that is readable without the lock.

`sample` works in three steps:

1. A `ShardRouter` turns the summaries into one count per shard, by ready slots (`UniformRouter`) or by priority mass (`PrioritizedRouter`).
2. The batch is cut into chunks. Each has its own random stream, derived from the seed and its index. Chunk boundaries use the equivalent stacked row size so switching layouts preserves the draws.
3. Chunks draw slots and gather rows under shard read locks, on one thread or several.

Batches from one calling thread therefore depend only on the seed and the history of calls, however many threads gather them.

An entry of `indexes` encodes generation, shard and slot. The generation tells apart the transitions that shared a slot over time, so `update_priorities` skips those that were overwritten in the meantime.

## Invariants

Each invariant has tests in `crates/ferrb-core` and `tests/`. [AGENTS.md](../AGENTS.md#test-protection) defines how those tests are protected.

### 1. Termination is not truncation

Both end the n-step window and store the final observation given as `nxtobs_t`. Only `terminated` sets `terminateds` to 1. A truncated transition is still bootstrapped, from the observation before the reset.

### 2. Masked rows leave no trace

Where `store_mask` is `False`, the worker's ring, counters and pending n-step returns stay as they were. This excludes the dummy step that vector environments return while they reset.

### 3. Workers own separate rings

Worker `w` owns `capacity // worker_size` consecutive slots. No n-step window, frame stack or sequence crosses into those of another worker.

### 4. Only complete windows can be sampled

- A slot becomes ready once `horizon` steps from it are known, or its episode ends earlier. An episode end completes all waiting windows. `horizon` is at least `n_step`, its default, so every n-step return is final.
- A sequence longer than `horizon` can run past the newest step of its worker. `filled` is `False` from there on, just as after an episode end, and the remaining entries repeat the last step. With `horizon` set to the sequence length, only episode ends cut sequences.
- A step whose observation differs from the worker tip reveals a reset that was never announced. The running episode is then treated as truncated at the worker tip.
- Overwriting a slot retires it, along with every later slot whose frame stack reaches back to it. The work is bounded by the stack length, not by the capacity.

### 5. Compressed frame stacks are exact

- Observations of shape `(H, W, C * n_frames)` are stored as their newest frame `(H, W, C)`.
- Stacks at the start of an episode repeat the first frame, as Gymnasium's `FrameStackObservation` does.
- When an episode ends without interrupting the frames, as with a life loss in Atari, `episode_id` advances while the stack continues.
- Input that could not be rebuilt exactly is rejected with a `ValueError`.

### 6. Priorities stay precise

- After a million updates, the root differs from the sum of the leaves by less than `1e-9`.
- A slot with priority zero is never drawn, even when rounding pushes a query past the end of a node.
- Given priorities enter as `(abs(p) + eps) ** alpha`. Without one, a transition enters at the largest priority seen so far, initially `1.0`.

## Python boundary

Arguments are checked and converted once, in `ferrb-py`. Violations raise `ValueError`, `TypeError` or `IndexError`, and memory that the system does not grant raises `MemoryError`. Arrays that already have the right dtype and layout are read in place. The [type stubs](../python/ferrb/__init__.pyi) are the reference for signatures, shapes and dtypes.

### GIL

- `add` and `update_priorities` release the GIL from 64 rows on. For less, handing it over costs more than the work.
- `sample` and `sample_sequences` release it from 64 rows on, and for any batch that rebuilds frame stacks.
- `Prefetcher` uses the same threshold for drawing batches and always releases the GIL while waiting, in both threads.
- No call acquires or releases the GIL while it holds a shard lock, so the two cannot deadlock.

### Parallel gathering

Sampling uses `rayon` when both conditions hold:

- the batch has at least 512 rows, or it rebuilds frame stacks;
- its actual output observations fill at least two tasks of 1 MiB each. Copying less takes no longer than waking a thread.

### `BatchPool`

Filling the pages of a fresh batch costs more than computing it, so `BatchPool` keeps up to four arrays per output and writes over one whose `Py_REFCNT` is 1. Any view, buffer or zero-copy consumer such as JAX holds a reference and thereby protects its array. `reuse_pool=False` allocates every batch anew.

A buffer caches the eight most recent combinations of transition or sequence length, frame layout and presence of weights. Each array must also match the requested row count, shape, dtype and writable C layout before reuse.

### Batch memory

Every array starts on a 64-byte boundary, unless a custom allocator decides otherwise. JAX uses such arrays on the CPU without a copy.

| Option | Memory | Without CUDA |
| --- | --- | --- |
| `pool_memory="aligned"`, the default | Ordinary heap | Works |
| `pool_memory="pinned"` | `cudaHostAlloc`, which CUDA devices read directly | `RuntimeError` from the constructor |
| `allocator=...` | Whatever the function returns, checked for shape, dtype, layout, writability and overlap | Up to the function |

- **CUDA is found at run time.** `memory` opens `libcudart` with `dlopen`, first a copy the process has loaded, then the one of the system or of the `nvidia` wheels. The extension module does not link it, so one wheel serves machines with and without a GPU.
- **There is no fallback.** If the library is missing or refuses to pin memory, the call raises.
- **A capsule owns every block** and frees it with the last array that refers to it. It is the `base` of the pool's array. A NumPy array in its place would be skipped by views of the batch, which would then no longer show up in the reference count.

The reference count only protects a batch from consumers that hold a reference. JAX does until its transfer is complete. PyTorch does not for `non_blocking=True` copies from memory it did not pin itself, so the caller must keep the batch until the copy is done.

### `Prefetcher`

`prefetch` starts a thread that draws batches, passes them through `transform` and queues the results. Moving batches to a device there overlaps sampling and transfer with the learner's computation.

- **Bound:** at most `depth` batches are drawn ahead, the one in progress included. The thread waits for room *before* it draws, so batches and priorities are no staler than that.
- **Memory:** the thread has a pool of its own with `depth + 2` arrays per output. They cover the batches drawn ahead, the one in use, and the one before it, which most loops still refer to when they ask for the next.
- **Errors** from drawing or from `transform` are raised in the consumer, after the batches drawn before them. The iterator then ends.
- **Shutdown:** `close`, leaving the `with` block and interpreter exit stop the thread and wait for it. Garbage collection only signals it.
- **Determinism:** the thread draws in between the calls of others. A run with the same seed therefore repeats exactly only if nothing else uses the buffer meanwhile.

## Performance gates

`uv run --group bench python -m benchmarks` measures these limits after 50,000 stored rows and compares them with `cpprb`. For timings, mean and median must both be below the limit.

| Operation | Limit |
| --- | --- |
| `add`, 1 worker | 2 µs |
| `add`, 8, 64 and 256 workers | 0.5 µs per worker |
| `sample(512)` + `update_priorities` | 0.3 ms |
| `sample(16384)` + `update_priorities` | 7 ms |
| Resident memory of one million `84x84x4 uint8` Atari steps, PER, 3-step | 7 GiB |

The `add` limits hold for uniform buffers and for PER with 3-step returns. The [README](../README.md#benchmarks) lists measured results and their conditions.

## Non-goals

The following are possible later work. None of it is implemented, and pull requests should not add it ahead of an agreed design. The existing interfaces only leave room for it:

| Interface | Possible later use |
| --- | --- |
| `ColumnStore` | Memory-mapped, Arrow or Lance storage |
| `WindowSpec` | Observation and action horizons for action chunking |
| `SlotMeta.birth_step` | Staleness-aware sampling and eviction |
| `ShardRouter` | Mixed offline and online data, stratified or fresh-anchored sampling |

DLPack output, hindsight relabeling, lazy video decoding and rate limiting are out of scope as well.
