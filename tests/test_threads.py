"""Actor threads and learners on one buffer, as in a single-process APE-X."""

import itertools
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial

import numpy as np
import pytest

import ferrb

WORKERS = 8
WIDTH = 2048
EPISODE = 11


@contextmanager
def frequent_switches() -> Iterator[None]:
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        yield
    finally:
        sys.setswitchinterval(interval)


def run(targets: list[Callable[[], None]]) -> None:
    """Run every target in a thread; a failure or a deadlock fails the test."""
    failures: list[BaseException] = []

    def guarded(target: Callable[[], None]) -> None:
        try:
            target()
        except BaseException as failure:
            failures.append(failure)

    threads = [threading.Thread(target=guarded, args=(t,), daemon=True) for t in targets]
    deadline = time.monotonic() + 60
    with frequent_switches():
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
    assert not any(thread.is_alive() for thread in threads), "deadlock"
    if failures:
        raise failures[0]


def observation(worker: int, step: int) -> np.ndarray:
    return np.full(WIDTH, worker * 100_000 + step, np.float32)


def check(batch: dict[str, np.ndarray], n_step: int) -> None:
    """Every row must be one consistent transition of one worker."""
    worker, step = batch["actions"].astype(int).T
    first = (worker * 100_000 + step)[:, None]
    length = np.minimum(n_step, EPISODE - step % EPISODE)
    assert (batch["obses"]["unified_obs"] == first).all()
    assert (batch["nxtobses"]["unified_obs"] == first + length[:, None]).all()
    np.testing.assert_array_equal(batch["rewards"][:, 0], length)
    np.testing.assert_array_equal(batch["terminateds"][:, 0], (step + length) % EPISODE == 0)
    assert ((batch["weights"] > 0) & (batch["weights"] <= 1)).all()


@pytest.mark.parametrize("batch_size", [32, 256])
def test_actors_and_learners_share_a_buffer(batch_size: int) -> None:
    buffer = ferrb.ConcurrentPrioritizedReplayBuffer(
        WORKERS * 32,
        {"unified_obs": (WIDTH,)},
        (2,),
        worker_size=WORKERS,
        num_shards=3,
        n_step=3,
        gamma=1.0,
    )
    finished = itertools.count(1)
    actors_done = threading.Event()

    def actor(worker: int) -> None:
        for step in range(1500):
            buffer.add_worker(
                worker,
                {"unified_obs": observation(worker, step)},
                np.array([worker, step]),
                1.0,
                {"unified_obs": observation(worker, step + 1)},
                step % EPISODE == EPISODE - 1,
            )
        if next(finished) == WORKERS:
            actors_done.set()

    def learner() -> None:
        rng = np.random.default_rng()
        batches = 0
        while not len(buffer):
            time.sleep(0)
        while batches < 20 or not actors_done.is_set():
            batch = buffer.sample(batch_size)
            check(batch, 3)
            buffer.update_priorities(batch["indexes"], rng.random(batch_size))
            check(batch, 3)  # The other learner must not have been given these arrays.
            batches += 1

    run([partial(actor, worker) for worker in range(WORKERS)] + [learner] * 2)


def test_large_batches_release_the_gil() -> None:
    """While one thread copies a large batch, another one keeps running Python code."""
    workers, width = 64, 200_000
    buffer = ferrb.ReplayBuffer(workers * 2, {"unified_obs": (width,)}, (1,), worker_size=workers)
    rows, zeros = {"unified_obs": np.zeros((workers, width), np.float32)}, np.zeros(workers)

    def longest_pause(call: Callable[[], object]) -> float:
        """Longest standstill of the other thread, as a share of the call's duration."""
        ticking, done = threading.Event(), threading.Event()
        duration = pause = 0.0

        def copy() -> None:
            nonlocal duration
            ticking.wait()
            start = time.perf_counter()
            call()
            duration = time.perf_counter() - start
            done.set()

        def tick() -> None:
            nonlocal pause
            last = time.perf_counter()
            ticking.set()
            while not done.is_set():
                now = time.perf_counter()
                pause, last = max(pause, now - last), now
            pause = max(pause, time.perf_counter() - last)

        run([tick, copy])
        return pause / duration

    assert longest_pause(lambda: buffer.add(rows, zeros, zeros, rows, zeros.astype(bool))) < 0.5
    assert longest_pause(lambda: buffer.sample(workers)) < 0.5
