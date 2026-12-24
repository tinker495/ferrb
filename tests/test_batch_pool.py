"""Batches are written over once dropped, and never before."""

from typing import Any

import jax
import numpy as np
import pytest

import ferrb

KINDS = ["transitions", "sequences"]
LENGTH = 3


def filled(**options: Any) -> ferrb.ReplayBuffer:
    buffer = ferrb.ReplayBuffer(
        1000, {"unified_obs": (3,)}, (1,), alpha=0.6, horizon=LENGTH, **options
    )
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(501, 3)).astype(np.float32)
    for t in range(500):
        state, successor = {"unified_obs": rows[t]}, {"unified_obs": rows[t + 1]}
        buffer.add(state, t, t, successor, t % 50 == 49, priorities=1 + t % 7)
    return buffer


def draw(buffer: ferrb.ReplayBuffer, kind: str, batch_size: int) -> dict[str, Any]:
    if kind == "sequences":
        return buffer.sample_sequences(batch_size, LENGTH)
    return buffer.sample(batch_size)


def arrays(batch: dict[str, Any]) -> dict[str, np.ndarray]:
    leaves = jax.tree_util.tree_leaves_with_path(batch)
    return {jax.tree_util.keystr(path): leaf for path, leaf in leaves}


def addresses(batch: dict[str, Any]) -> set[int]:
    return {array.ctypes.data for array in arrays(batch).values()}


def copied(batch: dict[str, Any]) -> dict[str, np.ndarray]:
    return {key: array.copy() for key, array in arrays(batch).items()}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("batch_size", [8, 512])
def test_a_training_loop_settles_on_two_batches(kind: str, batch_size: int) -> None:
    buffer = filled()
    seen = []
    for _ in range(10):
        batch = draw(buffer, kind, batch_size)  # The previous batch lives until this assignment.
        seen.append(addresses(batch))
    assert not seen[0] & seen[1]
    assert seen[2:] == seen[:2] * 4


def test_batch_sizes_do_not_mix() -> None:
    buffer = filled()
    small, large = addresses(buffer.sample(8)), addresses(buffer.sample(16))
    assert buffer.sample(8)["weights"].shape == (8,)
    assert addresses(buffer.sample(8)) == small and addresses(buffer.sample(16)) == large


@pytest.mark.parametrize("kind", KINDS)
def test_contents_do_not_depend_on_reuse(kind: str) -> None:
    pooled, fresh = filled(), filled(reuse_pool=False)
    for batch_size in [32, 700, 32, 32, 700, 700] * 5:
        batch = draw(pooled, kind, batch_size)
        np.testing.assert_equal(batch, draw(fresh, kind, batch_size))
        for array in arrays(batch).values():
            array.fill(1)  # A holder may do as it likes with its batch.


@pytest.mark.parametrize(
    "hold",
    [
        lambda array: array,
        lambda array: array[1:],
        lambda array: array.T,
        lambda array: array.view(np.uint8),
        lambda array: np.broadcast_to(array, (2, *array.shape)),
        memoryview,
        lambda array: np.frombuffer(array, array.dtype),
        lambda array: np.from_dlpack(array),
    ],
)
def test_nothing_that_is_still_referenced_changes(hold: Any) -> None:
    buffer = filled()
    held = []
    for _ in range(12):
        batch = arrays(buffer.sample(64))
        held.append([(hold(array), np.array(hold(array))) for array in batch.values()])
        del batch
        for _ in range(3):
            buffer.sample(64)
    for views in held:
        for view, contents in views:
            np.testing.assert_array_equal(np.asarray(view), contents)


def test_arrays_changed_in_place_do_not_come_back() -> None:
    buffer = filled()
    changes: list[Any] = [
        lambda array: setattr(array, "shape", (1, *array.shape)),
        lambda array: array.setflags(write=False),
    ]
    for change in changes:
        batch = buffer.sample(32)
        expected = {key: (array.shape, array.dtype) for key, array in arrays(batch).items()}
        for array in arrays(batch).values():
            change(array)
        del array, batch
        for _ in range(3):
            batch = buffer.sample(32)
            for key, array in arrays(batch).items():
                assert (array.shape, array.dtype) == expected[key]
                assert array.flags.writeable and array.flags.c_contiguous


def test_invalid_flags_left_behind_are_overwritten() -> None:
    buffer = filled()
    for _ in range(4):
        batch = buffer.sample_sequences(32, LENGTH)
        for key in ("filled", "terminateds"):
            raw = batch[key].view(np.uint8)
            assert raw.max() <= 1
            raw.fill(255)
        del raw, batch


@pytest.mark.parametrize("kind", KINDS)
def test_batches_handed_to_jax_stay_intact(kind: str) -> None:
    """`device_put` may alias NumPy memory on CPU and copies late elsewhere."""
    buffer = filled()
    held, aliased = [], 0
    with jax.transfer_guard("disallow"):
        for batch_size in list(range(1, 65)) * 3:
            batch = draw(buffer, kind, batch_size)
            indexes = batch.pop("indexes")
            contents = copied(batch)
            on_device = jax.device_put(batch)
            leaves = zip(jax.tree.leaves(on_device), jax.tree.leaves(batch), strict=True)
            aliased += sum(leaf.unsafe_buffer_pointer() == a.ctypes.data for leaf, a in leaves)
            held.append((on_device, contents))
            buffer.update_priorities(indexes, np.arange(1.0, batch_size + 1))
            del batch
        for on_device, contents in held:
            np.testing.assert_equal(arrays(jax.device_get(on_device)), contents)
    if jax.default_backend() == "cpu":
        assert aliased, "no array was aliased, so this test shows nothing"
