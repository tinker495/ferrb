"""Where batches live: alignment, zero-copy hand-over, pools per kind, allocators and CUDA.

Author of every test here: Claude (coding agent), for v0.2, which made the memory of batches part of
the contract. An error here shows up as silently changing training data, or as a crash.
"""

import ctypes
import gc
import os
import subprocess
import sys
import weakref
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import pytest

import ferrb

SPACE: dict[str, tuple[int, ...]] = {"unified_obs": (3,), "pixels": (5, 7, 4), "scale": ()}


def filled(**options: Any) -> ferrb.ReplayBuffer:
    buffer = ferrb.ReplayBuffer(500, SPACE, (1,), alpha=0.6, **options)
    rng = np.random.default_rng(0)
    rows = [
        {key: rng.integers(256, size=shape).astype("u1") for key, shape in SPACE.items()}
        for _ in range(301)
    ]
    for t in range(300):
        buffer.add(rows[t], t, t, rows[t + 1], t % 50 == 49, priorities=1 + t % 7)
    return buffer


def arrays(batch: Any) -> list[np.ndarray]:
    return jax.tree.leaves(batch)


def pinned_memory_works() -> bool:
    for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11"):
        try:
            runtime, devices = ctypes.CDLL(name), ctypes.c_int(0)
        except OSError:
            continue
        return runtime.cudaGetDeviceCount(ctypes.byref(devices)) == 0 and devices.value > 0
    return False


needs_cuda = pytest.mark.skipif(not pinned_memory_works(), reason="needs CUDA and a device")
MEMORIES = ["aligned", pytest.param("pinned", marks=needs_cuda)]


@pytest.mark.parametrize("pool_memory", MEMORIES)
@pytest.mark.parametrize("reuse_pool", [True, False])
def test_every_array_starts_on_64_bytes(pool_memory: str, reuse_pool: bool) -> None:
    """NumPy only aligns to 16 bytes, so whether JAX could alias an array was a matter of luck."""
    buffer = filled(pool_memory=pool_memory, reuse_pool=reuse_pool)
    held = []
    for batch_size in (1, 3, 17, 512):
        for batch in (buffer.sample(batch_size), buffer.sample_sequences(batch_size, 3)):
            assert len(arrays(batch)) in (11, 9)
            for array in arrays(batch):
                assert array.ctypes.data % 64 == 0
                assert type(array) is np.ndarray
                assert array.flags.c_contiguous and array.flags.writeable and array.flags.aligned
            held.append((batch, jax.tree.map(np.copy, batch)))
    for batch, contents in held:
        np.testing.assert_equal(batch, contents)


@pytest.mark.parametrize("pool_memory", MEMORIES)
def test_contents_do_not_depend_on_the_memory(pool_memory: str) -> None:
    """The same seed gives the same batches wherever they are written."""
    buffer = filled(pool_memory=pool_memory, action_dtype="int64")
    reference = filled(allocator=np.zeros, action_dtype="int64")
    for batch_size in (4, 300, 4):
        np.testing.assert_equal(buffer.sample(batch_size), reference.sample(batch_size))
        np.testing.assert_equal(
            buffer.sample_sequences(batch_size, 3), reference.sample_sequences(batch_size, 3)
        )


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="other devices copy")
@pytest.mark.parametrize("length", [None, 3])
def test_jax_uses_the_memory_of_a_batch_until_it_is_done(length: int | None) -> None:
    """On the CPU, `device_put` returns the very memory of the batch, for every array. The pool must
    leave it alone while JAX holds it, and take it back afterwards."""
    buffer = filled()

    def draw() -> dict[str, Any]:
        return buffer.sample(32) if length is None else buffer.sample_sequences(32, length)

    held, seen = [], set[int]()
    for _ in range(12):
        batch = draw()
        del batch["indexes"]  # uint64 becomes uint32 on the way, which takes a copy.
        addresses = [array.ctypes.data for array in arrays(batch)]
        contents = jax.tree.map(np.copy, batch)
        with jax.transfer_guard("disallow"):
            on_device = jax.device_put(batch)
        assert [leaf.unsafe_buffer_pointer() for leaf in jax.tree.leaves(on_device)] == addresses
        assert not seen & set(addresses)
        seen |= set(addresses)
        held.append((on_device, contents))
        del batch
    for on_device, contents in held:
        np.testing.assert_equal(jax.device_get(on_device), contents)
    del on_device, held
    gc.collect()
    assert {array.ctypes.data for array in arrays(draw())} & seen


def test_kinds_of_batches_keep_their_own_arrays() -> None:
    """Learners that alternate between transitions and sequences must not lose the reuse."""
    buffer = filled()
    draws: list[Callable[[], dict[str, Any]]] = [
        lambda: buffer.sample(16),
        lambda: buffer.sample(16, uniform=True),
        lambda: buffer.sample_sequences(16, 3),
        lambda: buffer.sample_sequences(16, 5),
    ]
    rounds = [
        [tuple(array.ctypes.data for array in arrays(draw())) for draw in draws] for _ in range(5)
    ]
    assert rounds == rounds[:1] * 5
    everything = [address for addresses in rounds[0] for address in addresses]
    assert len(set(everything)) == len(everything)


def test_the_arrays_of_old_lengths_are_freed() -> None:
    """The length is up to every call, so without a bound curricula would pile up pinned memory."""
    buffer = filled()
    references = [
        weakref.ref(buffer.sample_sequences(16, length)["rewards"]) for length in range(1, 13)
    ]
    assert [reference() is not None for reference in references] == [False] * 4 + [True] * 8
    buffer.sample_sequences(16, 5)  # Now the last one used, so length 6 goes first.
    buffer.sample(16)
    assert references[4]() is not None and references[5]() is None


def test_an_allocator_provides_every_array() -> None:
    """For shared memory, huge pages or another library's pinned memory."""
    requests: list[tuple[tuple[int, ...], np.dtype[Any]]] = []
    provided: list[int] = []

    def allocator(shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray:
        requests.append((shape, dtype))
        array = np.empty(shape, dtype)
        provided.append(array.ctypes.data)
        return array

    buffer, reference = filled(allocator=allocator), filled()
    batch = buffer.sample(16)
    np.testing.assert_equal(batch, reference.sample(16))
    assert sorted(array.ctypes.data for array in arrays(batch)) == sorted(provided)
    assert sorted(map(str, requests)) == sorted(str((a.shape, a.dtype)) for a in arrays(batch))
    del batch
    buffer.sample(16)
    assert len(requests) == 11, "arrays of an allocator are reused as well"


def test_views_protect_arrays_whose_allocator_returned_a_view() -> None:
    """NumPy lets a view of a view refer to the array that owns the memory. An allocator that cuts
    aligned arrays out of larger ones would otherwise hide every slice of a batch from the pool."""
    freed: list[int] = []

    def allocator(shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray:
        size = int(np.prod(shape)) * dtype.itemsize
        raw = np.empty(size + 64, np.uint8)
        weakref.finalize(raw, freed.append, raw.ctypes.data)
        start = -raw.ctypes.data % 64
        return raw[start : start + size].view(dtype).reshape(shape)

    buffer = filled(allocator=allocator)
    held = []
    for _ in range(10):
        view = buffer.sample(16)["actions"][1:]
        held.append((view, view.copy()))
    for view, contents in held:
        np.testing.assert_array_equal(view, contents)
    del buffer
    gc.collect()
    assert freed, "arrays nobody refers to go back to the allocator"
    for view, contents in held:
        np.testing.assert_array_equal(view, contents)


@pytest.mark.parametrize(
    ("allocator", "error", "message"),
    [
        (lambda shape, dtype: [0.0], TypeError, "must return a NumPy array, got list"),
        (lambda shape, dtype: np.empty((*shape, 1), dtype), ValueError, "instead of"),
        (lambda shape, dtype: np.empty(shape, "S3"), ValueError, r"returned \|S3"),
        (lambda shape, dtype: np.empty(shape, dtype.newbyteorder()), ValueError, "instead of"),
        (lambda shape, dtype: np.empty((*shape, 2), dtype)[..., 0], ValueError, "C-contiguous"),
        (lambda shape, dtype: np.broadcast_to(dtype.type(0), shape), ValueError, "writable"),
        (
            lambda shape, dtype: np.ndarray(shape, dtype, bytearray(1 << 16), offset=1),
            ValueError,
            "aligned",
        ),
        (lambda shape, dtype: 1 / 0, ZeroDivisionError, "division"),
    ],
)
def test_unusable_arrays_of_an_allocator_are_rejected(
    allocator: Any, error: type[Exception], message: str
) -> None:
    """Batches are written without further checks, so one bad array would corrupt memory."""
    buffer = ferrb.ReplayBuffer(100, {"unified_obs": (3,)}, (1,), allocator=allocator)
    row = {"unified_obs": np.zeros(3)}
    buffer.add(row, 0, 0.0, row, False)
    with pytest.raises(error, match=message):
        buffer.sample(4)


def test_an_allocator_that_returns_the_same_memory_twice_is_caught() -> None:
    """A cache by shape and dtype gives rewards and terminal flags the same array."""
    cache: dict[Any, np.ndarray] = {}

    def allocator(shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray:
        return cache.setdefault((shape, dtype), np.empty(shape, dtype))

    buffer = filled(allocator=allocator)
    with pytest.raises(ValueError, match="memory that another array of the same batch uses"):
        buffer.sample(8)


def test_options_for_the_memory_are_checked() -> None:
    for options, error, message in (
        ({"pool_memory": "shared"}, ValueError, "aligned, pinned"),
        ({"allocator": 3}, TypeError, "allocator must be callable, got int"),
        ({"allocator": np.empty, "pool_memory": "pinned"}, ValueError, "exclude each other"),
    ):
        with pytest.raises(error, match=message):
            filled(**options)


def test_an_owner_whose_method_allocates_is_collected() -> None:
    """The owner of a buffer often provides its allocator. That is a cycle, through which the
    garbage collector must see, or every such buffer would leak all its memory."""

    class Learner:
        def __init__(self) -> None:
            self.buffer = filled(allocator=self.allocate)

        def allocate(self, shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray:
            return np.empty(shape, dtype)

    learner = Learner()
    learner.buffer.sample(4)
    reference = weakref.ref(learner)
    del learner
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("pool_memory", MEMORIES)
def test_batches_beyond_the_memory_raise(pool_memory: str) -> None:
    """Rust aborts the process by default when an allocation fails."""
    buffer = filled(pool_memory=pool_memory)
    for batch_size in (2**46, 2**62):
        with pytest.raises((MemoryError, RuntimeError), match=r"not enough memory|could not pin"):
            buffer.sample(batch_size)
    assert buffer.sample(4)["weights"].shape == (4,)


def test_pinned_memory_without_a_device_fails_at_once() -> None:
    """Falling back to other memory would hide why transfers are slow. The new process sees no
    device, so this holds on machines with and without CUDA."""
    code = (
        "import ferrb\n"
        "try:\n"
        "    ferrb.ReplayBuffer(100, {'unified_obs': (1,)}, (1,), pool_memory='pinned')\n"
        "except RuntimeError as error:\n"
        "    print(error)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "needs the CUDA runtime" in result.stdout or "cudaHostAlloc" in result.stdout
