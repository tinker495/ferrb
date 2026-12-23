"""Call durations on Humanoid-v4 transitions: 376 observations, 17 actions, a million slots.

Every call is timed on its own, and the calls of all rounds count, page faults on fresh memory and
episode ends included. Only the first `WARM_UP_CALLS` of ``sample`` in each round are left out.
"""

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import cycle, islice

import numpy as np

import ferrb
from benchmarks.buffers import OBSERVATION, Buffer, CpprbBuffer, Layout, Library, Step, make_buffer

CAPACITY = 1_000_000
GATE_ROWS = 50_000
CPPRB_ADD_ROWS = 10_000
"""How full cpprb is when its ``add`` is timed. The cost was the same after 1k, 10k and 50k rows."""
ROUNDS: dict[Library, int] = {"ferrb": 3, "cpprb": 1}
"""Fresh buffers per measurement. cpprb is only the baseline and takes far longer to fill."""
ADD_ROWS: dict[Library, int] = {"ferrb": 200_000, "cpprb": 10_000}
"""Rows added per round while the clock runs."""
WARM_UP_CALLS = 20
EPISODE_STEPS = 1000
OBSERVATION_POOL = 8


@dataclass(frozen=True)
class Timing:
    mean: float
    median: float


def humanoid(workers: int, prioritized: bool) -> Layout:
    return Layout(CAPACITY, (376,), (17,), prioritized, workers)


def humanoid_steps(workers: int) -> Iterator[Step]:
    """Endless steps whose observations follow each other, with one time limit per 1000 steps.

    The workers reach their time limits at different steps. A single worker passes scalars and
    arrays without a worker axis.
    """
    rng = np.random.default_rng(0)
    lead = () if workers == 1 else (workers,)
    observations = [
        {OBSERVATION: rng.normal(size=(*lead, 376)).astype(np.float32)}
        for _ in range(OBSERVATION_POOL)
    ]
    action = rng.normal(size=(*lead, 17)).astype(np.float32)
    reward = 1.0 if workers == 1 else np.ones(workers, np.float32)
    terminated = False if workers == 1 else np.zeros(workers, bool)
    offsets = np.arange(workers) * EPISODE_STEPS // workers
    steps = []
    for t in range(EPISODE_STEPS):
        ends = (t + offsets) % EPISODE_STEPS == EPISODE_STEPS - 1
        steps.append(
            Step(
                observations[t % OBSERVATION_POOL],
                action,
                reward,
                observations[(t + 1) % OBSERVATION_POOL],
                terminated,
                bool(ends[0]) if workers == 1 else ends,
            )
        )
    return cycle(steps)


def filled(library: Library, layout: Layout, rows: int) -> tuple[Buffer, Iterator[Step]]:
    """A buffer that took `rows` rows, and the steps that come next."""
    buffer, steps = make_buffer(library, layout), humanoid_steps(layout.workers)
    for step in islice(steps, -(-rows // layout.workers)):
        buffer.add(*step)
    return buffer, steps


def summary(seconds: list[float]) -> Timing:
    return Timing(float(np.mean(seconds)), float(np.median(seconds)))


def time_add(library: Library, workers: int, prioritized: bool, rows: int) -> Timing:
    """Seconds per worker of an ``add`` that follows the first `rows` rows."""
    if library == "cpprb":
        rows = CPPRB_ADD_ROWS
    seconds = []
    for _ in range(ROUNDS[library]):
        buffer, steps = filled(library, humanoid(workers, prioritized), rows)
        for step in islice(steps, ADD_ROWS[library] // workers):
            start = time.perf_counter()
            buffer.add(*step)
            seconds.append((time.perf_counter() - start) / workers)
    return summary(seconds)


def time_sample_and_update(library: Library, batch_size: int, rows: int) -> Timing:
    """Seconds of a prioritized ``sample`` and the ``update_priorities`` for its batch."""
    priorities = np.random.default_rng(0).random(batch_size).astype(np.float32)
    calls = 2000 if batch_size < 4096 else 200
    seconds = []
    for _ in range(ROUNDS[library]):
        buffer, _ = filled(library, humanoid(1, prioritized=True), rows)
        assert isinstance(buffer, ferrb.PrioritizedReplayBuffer | CpprbBuffer)
        for call in range(WARM_UP_CALLS + calls):
            start = time.perf_counter()
            batch = buffer.sample(batch_size)
            buffer.update_priorities(batch["indexes"], priorities)
            if call >= WARM_UP_CALLS:
                seconds.append(time.perf_counter() - start)
    return summary(seconds)


@dataclass(frozen=True)
class Gate:
    """A limit from SPEC 6.2, in `unit` of `scale` seconds, for the mean and the median alike."""

    name: str
    limit: float
    unit: str
    scale: float
    measure: Callable[[Library, int], Timing]


def add_gate(workers: int, prioritized: bool) -> Gate:
    kind = "PER, 3-step" if prioritized else "uniform"
    return Gate(
        f"add, {workers} worker{'s' * (workers > 1)}, {kind}",
        2.0 if workers == 1 else 0.5,
        "us" if workers == 1 else "us/worker",
        1e-6,
        lambda library, rows: time_add(library, workers, prioritized, rows),
    )


def sample_gate(batch_size: int, limit: float) -> Gate:
    return Gate(
        f"sample({batch_size}) + update, PER",
        limit,
        "ms",
        1e-3,
        lambda library, rows: time_sample_and_update(library, batch_size, rows),
    )


GATES = [
    *(
        add_gate(workers, prioritized)
        for workers in (1, 8, 64, 256)
        for prioritized in (False, True)
    ),
    sample_gate(512, 0.3),
    # The SPEC asks for "5 to 7 ms".
    sample_gate(16_384, 7.0),
]
