"""Batches drawn ahead by a background thread: contents, bounds, errors and shutdown.

Author of every test here: Claude (coding agent), for v0.2, which added `ReplayBuffer.prefetch`. The
thread shares the buffer and the GIL with the rest of the program, so these tests are mostly about
what must not happen: batches that change, threads that stay, and calls that never return.
"""

import gc
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import jax
import numpy as np
import pytest

import ferrb


class Buffer(ferrb.ReplayBuffer):
    """Unlike its base, it supports weak references."""


def filled(steps: int = 300, **options: Any) -> Buffer:
    options.setdefault("alpha", 0.6)
    buffer = Buffer(1000, {"unified_obs": (3,)}, (1,), **options)
    walk(buffer, 0, steps)
    return buffer


def walk(buffer: ferrb.ReplayBuffer, start: int, steps: int) -> None:
    for t in range(start, start + steps):
        state, successor = {"unified_obs": np.full(3, t)}, {"unified_obs": np.full(3, t + 1)}
        buffer.add(state, t, t, successor, t % 50 == 49)


def check(batch: dict[str, Any]) -> None:
    """Every row must still be one transition of `walk`."""
    step = batch["actions"]
    np.testing.assert_array_equal(batch["rewards"], step)
    np.testing.assert_array_equal(batch["obses"]["unified_obs"], np.repeat(step, 3, 1))
    np.testing.assert_array_equal(batch["nxtobses"]["unified_obs"], np.repeat(step + 1, 3, 1))
    np.testing.assert_array_equal(batch["terminateds"], step % 50 == 49)


def addresses(batch: Any) -> frozenset[int]:
    return frozenset(array.ctypes.data for array in jax.tree.leaves(batch))


def eventually(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "it never happened"
        time.sleep(0.001)


@contextmanager
def promptly() -> Iterator[None]:
    """Fails if the block takes long. A block that never ends is up to the timeout of CI."""
    start = time.monotonic()
    yield
    assert time.monotonic() - start < 2


@pytest.mark.parametrize(
    "options", [{}, {"uniform": True}, {"sequence_length": 4}, {"beta": 1.0}, {"depth": 1}]
)
@pytest.mark.parametrize("batch_size", [8, 512])
def test_batches_are_those_of_direct_calls(options: dict[str, Any], batch_size: int) -> None:
    """On a buffer that does not change, only the timing differs from `sample`."""
    direct = filled(seed=3)
    arguments = {key: options[key] for key in ("uniform", "beta") if key in options}
    with filled(seed=3).prefetch(batch_size, **options) as batches:
        for _ in range(10):
            expected = (
                direct.sample_sequences(batch_size, options["sequence_length"], **arguments)
                if "sequence_length" in options
                else direct.sample(batch_size, **arguments)
            )
            np.testing.assert_equal(next(batches), expected)


@pytest.mark.parametrize("depth", [1, 2, 5])
def test_no_more_than_depth_batches_are_drawn_ahead(depth: int) -> None:
    """Batches drawn ahead have old priorities and hold memory, so `depth` must bound them."""
    drawn: list[dict[str, Any]] = []
    with filled().prefetch(8, depth=depth, transform=drawn.append) as batches:
        for taken in range(4):
            eventually(lambda taken=taken: len(drawn) == depth + taken)  # type: ignore[misc]
            time.sleep(0.02)
            assert len(drawn) == depth + taken
            next(batches)


def test_batches_in_use_never_change() -> None:
    """The thread writes to its arrays while the loop reads others, new steps arrive, and the same
    buffer is sampled directly. Every combination of owners must keep its arrays."""
    buffer = filled()
    held: list[tuple[dict[str, Any], dict[str, Any]]] = []
    with buffer.prefetch(64, depth=3) as batches:
        for t, batch in zip(range(300, 900), batches, strict=False):
            direct = buffer.sample(64)
            assert not addresses(batch) & addresses(direct)
            check(batch)
            check(direct)
            walk(buffer, t, 1)
            buffer.update_priorities(batch["indexes"], np.arange(64.0))
            if t % 20 == 0:
                held.append((batch, jax.tree.map(np.copy, batch)))
            check(batch)
    del batch, direct
    for batch, contents in held:
        np.testing.assert_equal(batch, contents)


def test_a_steady_loop_reuses_its_arrays() -> None:
    """Pinning memory takes far longer than filling it, so a loop must not allocate."""
    allocated = []

    def allocator(shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray:
        allocated.append(shape)
        return np.empty(shape, dtype)

    depth, outputs = 2, 7
    with filled(allocator=allocator).prefetch(32, depth=depth) as batches:
        for _, _batch in zip(range(200), batches, strict=False):
            pass
    assert len(allocated) <= (depth + 2) * outputs


def test_batches_handed_to_jax_stay_intact() -> None:
    """The advertised pipeline: the thread also starts the transfer. JAX may still read the arrays
    after `device_put` has returned, and on the CPU it keeps using them."""

    def upload(batch: dict[str, Any]) -> tuple[Any, np.ndarray]:
        indexes = batch.pop("indexes")
        return jax.device_put(batch), indexes

    buffer = filled()
    held = []
    with buffer.prefetch(32, transform=upload) as batches:
        for _, (batch, indexes) in zip(range(100), batches, strict=False):
            held.append(batch)
            buffer.update_priorities(indexes, np.ones(32))
    for batch in held:
        check(jax.device_get(batch))


def test_errors_arrive_after_the_batches_before_them() -> None:
    """An error in the thread belongs to the loop, with its traceback, and must not get lost."""
    count = 0

    def transform(batch: dict[str, Any]) -> int:
        nonlocal count
        count += 1
        if count == 3:
            raise KeyError("third")
        return count

    batches = filled().prefetch(8, transform=transform, depth=4)
    assert [next(batches), next(batches)] == [1, 2]
    with promptly(), pytest.raises(KeyError, match="third") as caught:
        next(batches)
    assert caught.traceback[-1].name == "transform"
    assert list(batches) == []
    batches.close()


def test_an_empty_buffer_fails_like_a_direct_call() -> None:
    """Waiting for the first step instead would hang a loop that fills the buffer itself."""
    with promptly(), filled(steps=0).prefetch(8) as batches:
        with pytest.raises(ValueError, match="no complete transition"):
            next(batches)
        assert list(batches) == []


@pytest.mark.parametrize("steps", [0, 300])
@pytest.mark.parametrize("pause", [0.0, 0.05])
def test_closing_returns_at_once_and_ends_the_thread(steps: int, pause: float) -> None:
    """With a full queue the thread waits for room; with an empty buffer it has already failed."""
    buffer = filled(steps)
    references = sys.getrefcount(buffer)
    batches = buffer.prefetch(8)
    time.sleep(pause)
    with promptly():
        batches.close()
    assert sys.getrefcount(buffer) == references, "the thread still holds the buffer"
    assert list(batches) == []
    with promptly():
        batches.close()


def test_leaving_the_block_on_an_error_ends_the_thread() -> None:
    buffer = filled()
    references = sys.getrefcount(buffer)
    with promptly(), pytest.raises(KeyError), buffer.prefetch(8) as batches:
        next(batches)
        raise KeyError
    assert sys.getrefcount(buffer) == references


def test_closing_wakes_a_loop_that_waits_for_a_batch() -> None:
    """One thread shuts down while another one is inside `next`, the usual end of an actor-learner
    program. Only `close` waits for the transform, whose arrays it would otherwise pull away."""
    entered, release = threading.Event(), threading.Event()

    def transform(batch: dict[str, Any]) -> None:
        entered.set()
        release.wait()

    batches = filled().prefetch(8, transform=transform)
    results: list[object] = []
    consumer = threading.Thread(target=lambda: results.extend(batches), daemon=True)
    closer = threading.Thread(target=batches.close, daemon=True)
    consumer.start()
    assert entered.wait(10)
    closer.start()
    consumer.join(10)
    assert not consumer.is_alive() and results == []
    assert closer.is_alive()
    release.set()
    closer.join(10)
    assert not closer.is_alive()


def test_a_transform_may_close_its_own_prefetcher() -> None:
    """Waiting for the thread from within the thread would never end."""

    def transform(batch: dict[str, Any]) -> None:
        ready.wait()
        batches.close()

    ready = threading.Event()
    batches = filled().prefetch(8, transform=transform)
    ready.set()
    with promptly():
        assert list(batches) == []


def test_an_abandoned_prefetcher_lets_go_of_the_buffer() -> None:
    """A loop left with `break` and no `with` must not keep gigabytes alive."""
    buffer = filled()
    reference = weakref.ref(buffer)
    batches = buffer.prefetch(8)
    next(batches)
    del buffer, batches
    gc.collect()
    eventually(lambda: reference() is None)


def test_several_loops_share_one_prefetcher() -> None:
    """Every batch goes to exactly one of them."""
    counts = iter(range(10**9))
    with filled().prefetch(8, transform=lambda batch: next(counts)) as batches:
        taken: list[list[int]] = [[], [], []]

        def consume(into: list[int]) -> None:
            into.extend(number for _, number in zip(range(200), batches, strict=False))

        threads = [threading.Thread(target=consume, args=(into,), daemon=True) for into in taken]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
            assert not thread.is_alive()
    assert sorted(number for numbers in taken for number in numbers) == list(range(600))
    assert all(numbers == sorted(numbers) for numbers in taken)


@pytest.mark.parametrize("transform", ["None", "lambda batch: time.sleep(0.01)"])
def test_the_interpreter_exits_with_a_prefetcher_running(transform: str) -> None:
    """Python ends or blocks foreign threads that ask for the GIL while it shuts down, which used to
    be fatal for threads with native frames."""
    code = f"""
import time
import ferrb
buffer = ferrb.ReplayBuffer(100, {{"unified_obs": (1,)}}, (1,))
row = {{"unified_obs": [0.0]}}
buffer.add(row, 0, 0.0, row, False)
running = [buffer.prefetch(4096, transform={transform}) for _ in range(4)]
next(running[0])
"""
    for _ in range(3):
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
        )
        assert (result.returncode, result.stderr) == (0, "")


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"batch_size": 0}, ValueError, "batch_size must be at least 1"),
        ({"sequence_length": 0}, ValueError, "length must be at least 1"),
        ({"beta": -1.0}, ValueError, "beta"),
        ({"depth": 0}, ValueError, "depth must be at least 1"),
        ({"depth": -1}, ValueError, "depth must not be negative"),
        ({"transform": 3}, TypeError, "transform must be callable, got int"),
    ],
)
def test_invalid_requests_fail_in_the_call(
    options: dict[str, Any], error: type[Exception], message: str
) -> None:
    """Not only once the first batch is asked for, far away from the mistake."""
    with pytest.raises(error, match=message):
        filled().prefetch(options.pop("batch_size", 8), **options)
