"""Author: ksjung (tinker495). Series must preserve the seeded draw and every observable window."""

from typing import Any, Literal

import numpy as np
import pytest
from numpy.typing import NDArray

import ferrb

Storage = Literal["linked_ring", "explicit_next"]
Batch = dict[str, Any]


def populated(
    frames: int = 4,
    steps: int = 3,
    storage: Storage = "linked_ring",
    *,
    compress: bool = True,
    size: int = 2,
    history: list[NDArray[np.uint8]] | None = None,
) -> ferrb.ReplayBuffer:
    """Two workers, RGB stacks, a vector and distinct priorities, with several ring wraps."""
    capacity = max(23, frames + steps + 4)
    buffer = ferrb.ReplayBuffer(
        2 * capacity,
        {"pixels": (size, 2, 3 * frames), "state": (2,)},
        (2,),
        worker_size=2,
        n_step=steps,
        compress_observations=compress,
        n_frames=frames,
        storage_mode=storage,
        alpha=0.6,
        is_weight_mode="batch_max",
        seed=981,
    )
    rng = np.random.default_rng(147)
    shape = (2, size, 2, 3)
    pixels = np.tile(rng.integers(256, size=shape, dtype=np.uint8), (1, 1, 1, frames))
    for t in range(capacity + 34):
        # Long uninterrupted histories reach the u8 depth limit before the final boundary.
        end = t % 13 == 11 if frames < 255 else t == capacity + 30
        successor = np.concatenate(
            (pixels[..., 3:], rng.integers(256, size=shape, dtype=np.uint8)), axis=-1
        )
        if history is not None:
            history.append(np.stack((pixels, successor)))
        buffer.add(
            {"pixels": pixels, "state": [[0, t], [1, t]]},
            [[0, t], [1, t]],
            [t, -t],
            {"pixels": successor, "state": [[0, t + 1], [1, t + 1]]},
            [end, False],
            [False, end],
            priorities=[t % 7 + 1, t % 11 + 1],
        )
        pixels = successor
        if end:
            pixels = np.tile(rng.integers(256, size=shape, dtype=np.uint8), (1, 1, 1, frames))
    return buffer


def check_draw(
    plain: ferrb.ReplayBuffer,
    series: ferrb.ReplayBuffer,
    window: int,
    start: int,
    length: int | None,
    uniform: bool,
    rows: int = 67,
) -> None:
    expected = (
        plain.sample(rows, 0.7, uniform=uniform)
        if length is None
        else plain.sample_sequences(rows, length, 0.7, uniform=uniform)
    )
    assert series.series_spec(sequence_length=length) == {
        "pixels": (window, start if length is None else None),
        "state": (1, 1 if length is None else None),
    }
    batch = series.sample_series(rows, 0.7, sequence_length=length, uniform=uniform)
    fields = {"actions", "rewards", "terminateds"}
    if not uniform:
        fields.update(("indexes", "weights"))
    if length is not None:
        fields.add("filled")
    assert batch.keys() == fields | {"obs_series"}
    for key in fields:
        np.testing.assert_array_equal(batch[key], expected[key], strict=True)

    observations = batch["obs_series"]
    assert observations.keys() == {"pixels", "state"}
    state = (
        np.stack([expected["obses"]["state"], expected["nxtobses"]["state"]], axis=1)
        if length is None
        else expected["obses"]["state"]
    )
    np.testing.assert_array_equal(observations["state"], state, strict=True)
    pixels = observations["pixels"]
    height, width, channels = expected["obses"]["pixels"].shape[-3:]
    entries = window + (start if length is None else length)
    assert pixels.shape == (rows, entries, height, width, channels // window)
    assert pixels.flags.c_contiguous
    for step in range(2 if length is None else length + 1):
        if length is None:
            reference = expected["obses" if step == 0 else "nxtobses"]["pixels"]
            starts = np.full(rows, step * start)
        else:
            reference = expected["obses"]["pixels"][:, step]
            starts = np.minimum(step, expected["filled"].sum(axis=1))
        indices = starts[:, None] + np.arange(window)
        frames = pixels[np.arange(rows)[:, None], indices]
        rebuilt = frames.transpose(0, 2, 3, 1, 4).reshape(reference.shape)
        np.testing.assert_array_equal(rebuilt, reference, strict=True)


@pytest.mark.parametrize("storage", ["linked_ring", "explicit_next"])
@pytest.mark.parametrize("steps", [1, 2, 3, 4, 10])
@pytest.mark.parametrize("frames", [1, 3, 4, 255])
def test_series_parity(storage: Storage, steps: int, frames: int) -> None:
    """Author: ksjung (tinker495). Compare endpoints and labels for PER and uniform draws."""
    plain, series = (populated(frames, steps, storage) for _ in range(2))
    start = 1 if storage == "linked_ring" and steps == 1 else frames
    for uniform in (False, True):
        for length in (None, 1, 7):
            check_draw(plain, series, frames, start, length, uniform)


def test_rng_chunk_partition() -> None:
    """Author: ksjung (tinker495). Changing layout must preserve the seeded chunk partition."""
    plain, series = (populated(steps=1, size=1024) for _ in range(2))
    for length in (None, 5):
        check_draw(plain, series, 4, 1, length, False)


@pytest.mark.parametrize("uniform", [False, True])
def test_parallel_series_parity(uniform: bool) -> None:
    """Author: ksjung (tinker495). Check seeded parity above the two-task Rayon threshold."""
    # Even a transition copies 1024 * 5 * 96 * 2 * 3 bytes of pixels.
    plain, series = (populated(steps=1, size=96) for _ in range(2))
    for length in (None, 5):
        check_draw(plain, series, 4, 1, length, uniform, rows=1024)


def test_plain_images_and_vectors() -> None:
    """Author: ksjung (tinker495). Uncompressed images and vectors each occupy one entry."""
    plain, series = (populated(compress=False) for _ in range(2))
    for length in (None, 5):
        check_draw(plain, series, 1, 1, length, False)
    buffer = ferrb.ReplayBuffer(8, {"x": (2,)}, (1,), n_step=3)
    buffer.add({"x": [1, 2]}, 0, 1, {"x": [3, 4]}, True)
    assert buffer.series_spec() == {"x": (1, 1)}
    batch = buffer.sample_series(1)
    assert batch.keys() == {"obs_series", "actions", "rewards", "terminateds"}
    np.testing.assert_array_equal(batch["obs_series"]["x"], [[[1, 2], [3, 4]]])


@pytest.mark.parametrize("storage", ["linked_ring", "explicit_next"])
def test_early_truncation_has_two_static_stacks(storage: Storage) -> None:
    """Author: ksjung (tinker495). Truncated returns keep the complete successor stack."""
    buffer = ferrb.ReplayBuffer(
        12,
        {"pixels": (1, 1, 4)},
        (1,),
        n_step=3,
        compress_observations=True,
        storage_mode=storage,
    )
    assert buffer.series_spec() == {"pixels": (4, 4)}
    first = np.array([7, 7, 7, 7], dtype=np.uint8)
    last = np.array([7, 7, 7, 9], dtype=np.uint8)
    buffer.add_worker(0, {"pixels": first}, 2, 3, {"pixels": last}, False, True)
    batch = buffer.sample_series(1)
    assert batch.keys() == {"obs_series", "actions", "rewards", "terminateds"}
    np.testing.assert_array_equal(batch["obs_series"]["pixels"].ravel(), [*first, *last])
    assert batch["terminateds"].item() == 0
    assert batch["rewards"].item() == 3


def check_pooled_pixels(
    batch: Batch,
    history: NDArray[np.uint8],
    rows: int,
    length: int | None,
    uniform: bool,
    *,
    series: bool,
) -> None:
    """Use worker and time from each action so prefetch timing cannot affect the oracle."""
    assert ("obs_series" in batch) == series
    assert ("obses" in batch) != series
    assert ("indexes" in batch) == ("weights" in batch) == (not uniform)
    assert batch["actions"].shape == ((rows, 2) if length is None else (rows, length, 2))
    worker, time = np.moveaxis(batch["actions"].astype(int), -1, 0)
    if length is None:
        current = history[time, 0, worker]
        # Three-step returns stop at the first episode end, at step 11 modulo 13.
        last = time + np.minimum(2, (11 - time) % 13)
        final = history[last, 1, worker]
        state = np.stack((worker, time), axis=1).astype(np.float32)
        successor = np.stack((worker, last + 1), axis=1).astype(np.float32)
        if series:
            np.testing.assert_array_equal(
                batch["obs_series"]["state"], np.stack((state, successor), axis=1), strict=True
            )
            pair = np.stack((current, final), axis=1)
            expected = pair.reshape(rows, 2, 2, 2, 4, 3).transpose(0, 1, 4, 2, 3, 5)
            np.testing.assert_array_equal(
                batch["obs_series"]["pixels"], expected.reshape(rows, 8, 2, 2, 3), strict=True
            )
        else:
            np.testing.assert_array_equal(batch["obses"]["state"], state, strict=True)
            np.testing.assert_array_equal(batch["nxtobses"]["state"], successor, strict=True)
            np.testing.assert_array_equal(batch["obses"]["pixels"], current, strict=True)
            np.testing.assert_array_equal(batch["nxtobses"]["pixels"], final, strict=True)
    else:
        first = history[time[:, 0], 0, worker[:, 0]]
        successors = history[time, 1, worker]
        states = np.concatenate((time[:, :1], time + 1), axis=1)
        workers = np.broadcast_to(worker[:, :1], states.shape)
        key = "obs_series" if series else "obses"
        np.testing.assert_array_equal(
            batch[key]["state"],
            np.stack((workers, states), axis=-1).astype(np.float32),
            strict=True,
        )
        if series:
            initial = first.reshape(rows, 2, 2, 4, 3).transpose(0, 3, 1, 2, 4)
            frames = np.concatenate((initial, successors[..., -3:]), axis=1)
            np.testing.assert_array_equal(batch["obs_series"]["pixels"], frames, strict=True)
        else:
            stacks = np.concatenate((first[:, None], successors), axis=1)
            np.testing.assert_array_equal(batch["obses"]["pixels"], stacks, strict=True)


def test_pool_separates_layouts_and_protects_views() -> None:
    """Author: ksjung (tinker495). Mix direct and queued layouts while retaining a live view."""
    recorded: list[NDArray[np.uint8]] = []
    buffer = populated(history=recorded)
    history = np.stack(recorded)
    view = buffer.sample_series(8)["obs_series"]["pixels"][:, 1:]
    saved = view.copy()
    with buffer.prefetch_series(8, sequence_length=3, depth=2) as batches:
        for length in (1, 3, 1, 7, 5, 3):
            for uniform in (False, True):
                for rows in (8, 13, 8):
                    check_pooled_pixels(
                        buffer.sample(rows, uniform=uniform),
                        history,
                        rows,
                        None,
                        uniform,
                        series=False,
                    )
                    check_pooled_pixels(
                        buffer.sample_series(rows, uniform=uniform),
                        history,
                        rows,
                        None,
                        uniform,
                        series=True,
                    )
                    stacked = buffer.sample_sequences(rows, length, uniform=uniform)
                    assert stacked["obses"]["pixels"].shape == (rows, length + 1, 2, 2, 12)
                    check_pooled_pixels(stacked, history, rows, length, uniform, series=False)
                    compact = buffer.sample_series(rows, sequence_length=length, uniform=uniform)
                    assert compact["obs_series"]["pixels"].shape == (rows, length + 4, 2, 2, 3)
                    check_pooled_pixels(compact, history, rows, length, uniform, series=True)
                    check_pooled_pixels(next(batches), history, 8, 3, False, series=True)
    np.testing.assert_array_equal(view, saved)


@pytest.mark.parametrize("length", [None, 1, 5])
@pytest.mark.parametrize("uniform", [False, True])
def test_prefetch_series(length: int | None, uniform: bool) -> None:
    """Author: ksjung (tinker495). Transformed draws arrive in the original queue order."""
    direct, background = populated(), populated()

    def transform(batch: Batch) -> tuple[str, Batch]:
        return "transformed", batch

    with background.prefetch_series(
        9, sequence_length=length, beta=0.8, uniform=uniform, depth=3, transform=transform
    ) as batches:
        for _ in range(5):
            expected = direct.sample_series(9, 0.8, sequence_length=length, uniform=uniform)
            label, result = next(batches)
            assert label == "transformed"
            np.testing.assert_equal(result, expected)


def test_series_validation_and_errors() -> None:
    """Author: ksjung (tinker495). Validate before starting and surface errors on next."""
    buffer = ferrb.ReplayBuffer(8, {"x": (1,)}, (1,))
    for length in (0, -1):
        with pytest.raises(ValueError, match="sequence_length"):
            buffer.series_spec(sequence_length=length)
        with pytest.raises(ValueError, match="sequence_length"):
            buffer.sample_series(1, sequence_length=length)
        with pytest.raises(ValueError, match="sequence_length"):
            buffer.prefetch_series(1, sequence_length=length)
    with pytest.raises(ValueError, match="depth"):
        buffer.prefetch_series(1, depth=0)
    with pytest.raises(ValueError, match="batch_size"):
        buffer.sample_series(0)
    with pytest.raises(ValueError, match="beta"):
        buffer.prefetch_series(1, beta=float("nan"))
    with buffer.prefetch_series(1) as empty:
        with pytest.raises(ValueError, match="no complete transition"):
            next(empty)
    buffer.add({"x": [1]}, 0, 1, {"x": [2]}, True)

    def fail(batch: Batch) -> int:
        raise RuntimeError("transform failed")

    with buffer.prefetch_series(1, transform=fail) as failed:
        with pytest.raises(RuntimeError, match="transform failed"):
            next(failed)
        with pytest.raises(StopIteration):
            next(failed)
