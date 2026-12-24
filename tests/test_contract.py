"""The API contract of SPEC section 4: formats, conversions, semantics and errors."""

import math
from typing import Any, TypeVar

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

import ferrb

TRANSITIONS = [
    ferrb.ReplayBuffer,
    ferrb.PrioritizedReplayBuffer,
    ferrb.ConcurrentPrioritizedReplayBuffer,
]
SEQUENCES = [ferrb.SequenceReplayBuffer, ferrb.PrioritizedSequenceReplayBuffer]
K = 4
Buffer = TypeVar("Buffer", bound=ferrb.ReplayBuffer)


def make(cls: type[Buffer], capacity: int = 100, **options: Any) -> Buffer:
    """A buffer of scalar observations and actions, unless `options` say otherwise."""
    if cls in SEQUENCES:
        options.setdefault("sequence_length", K)
    options.setdefault("observation_space", {"unified_obs": (1,)})
    options.setdefault("action_shape", (1,))
    return cls(capacity, **options)


def fill(buffer: ferrb.ReplayBuffer, steps: int, *, start: int = 0, **flags: Any) -> None:
    """Steps along a line: step `t` goes from `t` to `t + 1` for a reward of `t`."""
    for t in range(start, start + steps):
        buffer.add({"unified_obs": [t]}, [t], t, {"unified_obs": [t + 1]}, False, **flags)


@pytest.mark.parametrize("cls", TRANSITIONS + SEQUENCES)
def test_batch_format(cls: type[ferrb.ReplayBuffer]) -> None:
    space = {"unified_obs": (5,), "unified_pixels": (8, 8, 4), "critic_scale": ()}
    dtypes = {"unified_obs": np.float32, "unified_pixels": np.uint8, "critic_scale": np.float32}
    buffer = make(cls, observation_space=space, action_shape=(2, 3), worker_size=2)
    row = {key: np.zeros((2, *shape), dtypes[key]) for key, shape in space.items()}
    for _ in range(20):
        buffer.add(row, np.zeros((2, 2, 3)), np.zeros(2), row, np.zeros(2, bool))
    batch = buffer.sample(7)

    sequence = cls in SEQUENCES
    steps = (7, K) if sequence else (7,)
    expected = {
        "actions": (np.float32, (*steps, 2, 3)),
        "rewards": (np.float32, steps if sequence else (7, 1)),
        "terminateds": (np.bool_, steps) if sequence else (np.float32, (7, 1)),
    }
    if sequence:
        expected["filled"] = (np.bool_, steps)
    if issubclass(cls, ferrb.PrioritizedReplayBuffer):
        expected |= {"weights": (np.float32, (7,)), "indexes": (np.uint64, (7,))}
    observations = {"obses": (7, K + 1)} if sequence else {"obses": (7,), "nxtobses": (7,)}

    assert batch.keys() == expected.keys() | observations.keys()
    for key, (dtype, shape) in expected.items():
        assert (batch[key].dtype, batch[key].shape) == (dtype, shape), key
    for key, leading in observations.items():
        assert list(batch[key]) == list(space)
        for name, shape in space.items():
            array = batch[key][name]
            assert (array.dtype, array.shape) == (dtypes[name], (*leading, *shape)), (key, name)


@pytest.mark.parametrize(
    "dtype", ["uint8", "int32", "int64", "float16", "bfloat16", "float32", "float64"]
)
def test_dtypes_round_trip(dtype: str) -> None:
    numpy_dtype = np.dtype(ml_dtypes.bfloat16 if dtype == "bfloat16" else dtype)
    buffer = make(ferrb.ReplayBuffer, observation_dtypes={"unified_obs": dtype}, action_dtype=dtype)
    value = np.array([113], numpy_dtype)
    buffer.add({"unified_obs": value}, value, 0.0, {"unified_obs": value + value}, False)
    batch = buffer.sample(2)
    for array, expected in (
        (batch["obses"]["unified_obs"], value),
        (batch["actions"], value),
        (batch["nxtobses"]["unified_obs"], value + value),
    ):
        assert array.dtype == numpy_dtype
        np.testing.assert_array_equal(array, np.stack([expected, expected]))


@pytest.mark.parametrize(
    "scalar",
    [
        lambda x: x,
        np.float64,
        np.float32,
        lambda x: [x],
        lambda x: np.array(x),
        lambda x: np.array([x], np.float32),
        lambda x: np.array([[x]], ">f8"),
        lambda x: jnp.array([x]),
    ],
)
@pytest.mark.parametrize(
    "flag",
    [bool, np.bool_, lambda x: [x], lambda x: np.array(x), lambda x: np.array([[x]]), jnp.array],
)
def test_single_rows_come_in_many_shapes(scalar: Any, flag: Any) -> None:
    buffer = make(ferrb.PrioritizedReplayBuffer, alpha=1.0, eps=1e-12)
    state = {"unified_obs": scalar(1.0)}
    for reward, terminated in ((2.0, True), (3.0, False)):
        buffer.add(
            state,
            scalar(4.0),
            scalar(reward),
            {"unified_obs": scalar(5.0)},
            flag(terminated),
            flag(not terminated),
            flag(True),
            scalar(reward),
        )
    batch = buffer.sample(64, beta=1.0)
    first = batch["rewards"] == 2.0
    assert first.any() and not first.all()
    np.testing.assert_array_equal(batch["terminateds"], first)
    np.testing.assert_array_equal(batch["obses"]["unified_obs"], np.full((64, 1), 1.0))
    np.testing.assert_array_equal(batch["nxtobses"]["unified_obs"], np.full((64, 1), 5.0))
    np.testing.assert_array_equal(batch["actions"], np.full((64, 1), 4.0))
    np.testing.assert_allclose(batch["weights"], np.where(first[:, 0], 1.0, 2.0 / 3.0), rtol=1e-6)


def test_unusual_memory_layouts_are_read_correctly() -> None:
    space = {"unified_obs": (3, 4)}
    buffer = make(ferrb.ReplayBuffer, observation_space=space, worker_size=2)
    rows = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    strided = np.repeat(rows, 2, axis=2)[:, :, ::2]
    unaligned = np.zeros(rows.nbytes + 1, np.uint8)[1:].view(np.float32).reshape(rows.shape)
    unaligned[:] = rows
    layouts = [np.asfortranarray(rows), strided, unaligned, rows.astype(">f4"), rows.tolist()]
    for layout in layouts:
        buffer.add({"unified_obs": layout}, [0, 1], [0, 0], {"unified_obs": layout}, [False] * 2)
    batch = buffer.sample(200)
    expected = rows[batch["actions"][:, 0].astype(int)]
    np.testing.assert_array_equal(batch["obses"]["unified_obs"], expected)
    np.testing.assert_array_equal(batch["nxtobses"]["unified_obs"], expected)


@pytest.mark.parametrize("storage_mode", ["linked_ring", "explicit_next"])
@pytest.mark.parametrize(("terminated", "done"), [(True, 1.0), (False, 0.0)])
def test_n_step_returns_stop_at_episode_ends(
    storage_mode: str, terminated: bool, done: float
) -> None:
    buffer = make(ferrb.ReplayBuffer, n_step=3, gamma=0.5, storage_mode=storage_mode)
    fill(buffer, 4)
    assert len(buffer) == 2  # Steps 2 and 3 still wait for the rest of their window.
    buffer.add({"unified_obs": [4]}, [4], 4, {"unified_obs": [99]}, terminated, not terminated)
    assert len(buffer) == 5
    fill(buffer, 1, start=50)

    batch = buffer.sample(200)
    # reward, next observation, done of the window from each step on
    expected = {
        0: (0 + 0.5 * 1 + 0.25 * 2, 3, 0),
        1: (1 + 0.5 * 2 + 0.25 * 3, 4, 0),
        2: (2 + 0.5 * 3 + 0.25 * 4, 99, done),
        3: (3 + 0.5 * 4, 99, done),
        4: (4, 99, done),
    }
    columns = (batch["rewards"], batch["nxtobses"]["unified_obs"], batch["terminateds"])
    rows = np.concatenate(columns, axis=1)
    steps = batch["actions"][:, 0].astype(int)
    assert set(steps) == set(expected)
    np.testing.assert_array_equal(rows, [expected[step] for step in steps])


def test_a_scalar_flag_holds_for_every_worker() -> None:
    buffer = make(ferrb.ReplayBuffer, worker_size=3)
    rows = {"unified_obs": np.arange(3.0)}
    buffer.add(rows, [0, 1, 2], np.zeros(3), rows, True)
    assert buffer.sample(64)["terminateds"].all()
    buffer.add(rows, [0, 1, 2], np.zeros(3), rows, True, store_mask=False)
    assert len(buffer) == 3


def test_sequences_are_masked_beyond_their_episode() -> None:
    buffer = make(ferrb.SequenceReplayBuffer)
    fill(buffer, 5)
    buffer.add({"unified_obs": [5]}, [5], 5, {"unified_obs": [6]}, True)
    fill(buffer, 5, start=20)
    batch = buffer.sample(300)
    first = batch["actions"][:, 0, 0]
    # Episode one ends after step 5; of the second, only two sequences are complete.
    assert set(first) == {0, 1, 2, 3, 4, 5, 20, 21}
    length = np.where(first < 20, np.minimum(6 - first, K), K)
    offsets = np.arange(K + 1)
    observations = first[:, None] + np.minimum(offsets, length[:, None])
    np.testing.assert_array_equal(batch["obses"]["unified_obs"][..., 0], observations)
    np.testing.assert_array_equal(batch["filled"], offsets[:-1] < length[:, None])
    steps = first[:, None] + np.minimum(offsets[:-1], length[:, None] - 1)
    np.testing.assert_array_equal(batch["actions"][..., 0], steps)
    np.testing.assert_array_equal(batch["rewards"], steps)
    np.testing.assert_array_equal(batch["terminateds"], steps == 5)


def test_masked_rows_leave_no_trace() -> None:
    options: dict[str, Any] = {"worker_size": 2, "n_step": 2, "seed": 3}
    masked = make(ferrb.PrioritizedReplayBuffer, **options)
    split = make(ferrb.ConcurrentPrioritizedReplayBuffer, **options)
    rng = np.random.default_rng(0)
    for t in range(200):
        mask = rng.random(2) < 0.7
        row = np.array([[t], [1000 + t]], np.float32)
        ended = rng.random(2) < 0.2
        masked.add({"unified_obs": row}, row, row, {"unified_obs": row + 1}, ended, store_mask=mask)
        for worker in np.flatnonzero(mask).tolist():
            state, successor = {"unified_obs": row[worker]}, {"unified_obs": row[worker] + 1}
            reward = float(row[worker, 0])
            split.add_worker(worker, state, row[worker], reward, successor, ended[worker])
        assert len(masked) == len(split)
        if len(masked):
            np.testing.assert_equal(masked.sample(8), split.sample(8))


@pytest.mark.parametrize("mode", ["global_min", "batch_max"])
def test_priorities_steer_sampling_and_weights(mode: str) -> None:
    alpha, eps, beta = 0.7, 0.1, 0.5
    buffer = make(ferrb.PrioritizedReplayBuffer, alpha=alpha, eps=eps, is_weight_mode=mode)
    error = np.array([0.5, 1.0, 2.0, 8.0])
    for step in range(4):
        fill(buffer, 1, start=step, priorities=-error[step])
    # Replaces the initial errors by others, through the indexes of a batch.
    batch = buffer.sample(64)
    error = np.array([0.02, 1.0, 3.0, 8.0])
    buffer.update_priorities(batch["indexes"], error[batch["actions"][:, 0].astype(int)])

    batch = buffer.sample(40_000, beta=beta)
    steps = batch["actions"][:, 0].astype(int)
    scaled = (error + eps) ** alpha
    np.testing.assert_allclose(
        np.bincount(steps) / len(steps), scaled / scaled.sum(), rtol=0.01, atol=1e-4
    )
    np.testing.assert_allclose(batch["weights"], (scaled.min() / scaled[steps]) ** beta, rtol=1e-6)


def test_without_eps_a_zero_priority_is_rejected() -> None:
    buffer = make(ferrb.PrioritizedReplayBuffer, alpha=1.0, eps=0.0)
    fill(buffer, 1, priorities=3.0)
    fill(buffer, 1, start=1, priorities=1.0)
    batch = buffer.sample(4000, 1.0)
    first = batch["actions"][:, 0] == 0
    assert np.mean(first) == pytest.approx(0.75, abs=0.03)
    np.testing.assert_allclose(batch["weights"], np.where(first, 1 / 3, 1.0))
    with pytest.raises(ValueError, match="not zero when eps is, got 0"):
        fill(buffer, 1, start=2, priorities=0.0)
    with pytest.raises(ValueError, match="not zero when eps is, got 0"):
        buffer.update_priorities(batch["indexes"][:2], [1.0, 0.0])


def test_one_seed_gives_one_history() -> None:
    def run(seed: int) -> list[Any]:
        buffer = make(ferrb.PrioritizedReplayBuffer, seed=seed)
        history = []
        for start in range(0, 200, 20):
            fill(buffer, 20, start=start)
            history.append(buffer.sample(600))
            buffer.update_priorities(history[-1]["indexes"], np.arange(600.0))
        return history

    np.testing.assert_equal(run(0), run(0))
    with pytest.raises(AssertionError):
        np.testing.assert_equal(run(0), run(1))


STEP: dict[str, Any] = {
    "obs_t": {"unified_obs": [0.0]},
    "action": [0.0],
    "reward": 0.0,
    "nxtobs_t": {"unified_obs": [0.0]},
    "terminated": False,
}


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"obs_t": [0.0]}, TypeError, "obs_t must be a dict"),
        ({"obs_t": {}}, ValueError, "unified_obs"),
        ({"obs_t": {"obs": [0.0]}}, ValueError, "unified_obs"),
        ({"obs_t": {"unified_obs": [0.0], "more": [0.0]}}, ValueError, "exactly the keys"),
        ({"nxtobs_t": {"unified_obs": [0.0, 1.0]}}, ValueError, r"nxtobs_t.*\[2\], expected"),
        ({"obs_t": {"unified_obs": ["a"]}}, TypeError, "dtype"),
        ({"action": [1j]}, TypeError, "action has dtype complex128"),
        ({"reward": [0.0, 1.0]}, ValueError, "reward has shape"),
        ({"reward": None}, TypeError, "reward has dtype object"),
        ({"terminated": 1.0}, TypeError, "terminated has dtype float64"),
        ({"truncated": [False, True]}, ValueError, "truncated has shape"),
        ({"store_mask": [1]}, TypeError, "store_mask has dtype int64"),
        ({"priorities": math.nan}, ValueError, "finite, .* got NaN"),
        ({"priorities": [math.inf]}, ValueError, "finite, .* got inf"),
    ],
)
def test_invalid_steps_are_rejected(
    change: dict[str, Any], error: type[Exception], message: str
) -> None:
    buffer = make(ferrb.PrioritizedReplayBuffer)
    with pytest.raises(error, match=message):
        buffer.add(**(STEP | change))
    assert len(buffer) == 0


def test_observations_that_would_lose_precision_are_rejected() -> None:
    buffer = make(ferrb.ReplayBuffer, observation_dtypes={"unified_obs": "uint8"})
    with pytest.raises(TypeError, match="float64, which does not convert to uint8"):
        buffer.add(**STEP)


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"capacity": -1}, ValueError, "capacity must not be negative"),
        ({"capacity": 0}, ValueError, "capacity 0 leaves 0 slots"),
        ({"capacity": 10**9, "action_shape": (10**6,)}, MemoryError, "not enough memory"),
        ({"capacity": 10**9, "action_shape": (2**40, 2**40)}, MemoryError, "not enough memory"),
        ({"observation_space": {}}, ValueError, "observation_space is empty"),
        ({"observation_space": {"unified_obs": (3, 0)}}, ValueError, "empty shape"),
        ({"observation_dtypes": {"typo": "uint8"}}, ValueError, "typo"),
        ({"observation_dtypes": {"unified_obs": "uint16"}}, ValueError, "bfloat16, float32"),
        ({"action_dtype": "complex64"}, ValueError, "complex64"),
        ({"worker_size": 0}, ValueError, "worker_size"),
        ({"worker_size": 2, "num_shards": 3}, ValueError, "num_shards"),
        ({"n_step": 0}, ValueError, "n_step"),
        ({"gamma": math.nan}, ValueError, "gamma"),
        ({"alpha": -1.0}, ValueError, "alpha"),
        ({"eps": -1e-6}, ValueError, "eps"),
        ({"n_frames": 256}, ValueError, "n_frames"),
        ({"is_weight_mode": "max"}, ValueError, "global_min, batch_max"),
        ({"storage_mode": "arrow"}, ValueError, "linked_ring, explicit_next"),
        ({"seed": -1}, ValueError, "seed"),
        ({"compress_observations": True}, ValueError, "needs an image"),
        (
            {"compress_observations": True, "observation_space": {"pixels": (8, 8, 6)}},
            ValueError,
            "pixels has 6 channels, which is not a stack of 4",
        ),
        ({"unknown": 1}, TypeError, "unknown"),
    ],
)
def test_invalid_options_are_rejected(
    options: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        make(ferrb.PrioritizedReplayBuffer, **options)


def test_sequences_check_their_options() -> None:
    for options, message in (
        ({"sequence_length": 0}, "sequence_length"),
        ({"n_step": 2}, "n_step must be 1"),
        ({"capacity": K}, "needs 5"),
    ):
        with pytest.raises(ValueError, match=message):
            make(ferrb.SequenceReplayBuffer, **options)
    with pytest.raises(TypeError, match="sequence_length"):
        ferrb.SequenceReplayBuffer(100, {"unified_obs": (1,)}, (1,))  # type: ignore[call-arg]


def test_invalid_requests_are_rejected() -> None:
    buffer = ferrb.ConcurrentPrioritizedReplayBuffer(
        100, {"unified_obs": (1,)}, (1,), worker_size=2
    )
    with pytest.raises(ValueError, match="no complete transition"):
        buffer.sample(1)
    for worker in (-1, 2):
        with pytest.raises(IndexError, match="out of range for 2 workers"):
            buffer.add_worker(worker, **STEP)
    buffer.add_worker(1, **STEP)
    for batch_size, beta, message in (
        (0, 0.4, "batch_size"),
        (-1, 0.4, "batch_size"),
        (1, -1, "beta"),
    ):
        with pytest.raises(ValueError, match=message):
            buffer.sample(batch_size, beta)
    indexes = buffer.sample(2)["indexes"]
    with pytest.raises(ValueError, match="priorities has shape"):
        buffer.update_priorities(indexes, [1.0])
    with pytest.raises(ValueError, match="finite"):
        buffer.update_priorities(indexes, [1.0, math.nan])
    with pytest.raises(TypeError, match="indexes has dtype int64"):
        buffer.update_priorities(indexes.astype(np.int64), [1.0, 1.0])
    with pytest.raises(IndexError, match="does not come from this buffer"):
        buffer.update_priorities(indexes + np.uint64(50), [1.0, 1.0])
