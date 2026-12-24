"""One `ReplayBuffer` for everything: priorities by option, transitions and sequences by call.

Author of every test here: Claude (coding agent), for v0.2, which replaced five classes by one. The
combinations below could not be expressed before, or were rejected.
"""

from typing import Any

import jax
import numpy as np
import pytest

import ferrb

K = 5
GAMMA = 0.5


def make(**options: Any) -> ferrb.ReplayBuffer:
    return ferrb.ReplayBuffer(200, {"unified_obs": (1,)}, (1,), gamma=GAMMA, **options)


def walk(
    buffer: ferrb.ReplayBuffer, steps: int, *, episode: int = 10**9, start: int = 0, **extra: Any
) -> None:
    """Step `t` goes from `t` to `t + 1` for a reward of `t`; every `episode` steps one ends."""
    for t in range(start, start + steps):
        ended = t % episode == episode - 1
        buffer.add({"unified_obs": [t]}, [t], t, {"unified_obs": [t + 1]}, ended, **extra)


def check_sequences(batch: dict[str, Any], length: int, episode: int, newest: int) -> Any:
    """Every sequence follows the walk of `walk`; returns how many steps of each are filled."""
    first = batch["actions"][:, 0, 0].astype(int)
    known = np.minimum(episode - first % episode, newest + 1 - first)
    filled = np.minimum(known, length)
    offsets = np.arange(length + 1)
    steps = first[:, None] + np.minimum(offsets[:-1], filled[:, None] - 1)
    np.testing.assert_array_equal(batch["filled"], offsets[:-1] < filled[:, None])
    np.testing.assert_array_equal(batch["actions"][..., 0], steps)
    np.testing.assert_array_equal(batch["rewards"], steps)
    np.testing.assert_array_equal(batch["terminateds"], steps % episode == episode - 1)
    observations = first[:, None] + np.minimum(offsets, filled[:, None])
    np.testing.assert_array_equal(batch["obses"]["unified_obs"][..., 0], observations)
    return filled


def test_without_alpha_everything_about_priorities_is_rejected() -> None:
    """A forgotten `alpha` must not turn a prioritized learner into a uniform one in silence."""
    for option in ({"eps": 1e-6}, {"is_weight_mode": "global_min"}):
        with pytest.raises(ValueError, match="needs alpha"):
            make(**option)
    buffer = make()
    assert not buffer.prioritized
    step = ({"unified_obs": [0.0]}, 0, 0.0, {"unified_obs": [1.0]}, False)
    with pytest.raises(ValueError, match="without alpha"):
        buffer.add(*step, priorities=1.0)
    with pytest.raises(ValueError, match="without alpha"):
        buffer.add_worker(0, *step, priorities=1.0)
    assert len(buffer) == 0
    buffer.add(*step)
    with pytest.raises(ValueError, match="without alpha"):
        buffer.update_priorities(np.zeros(1, np.uint64), [1.0])


def test_an_alpha_of_zero_still_keeps_priorities() -> None:
    """Annealing `alpha` down to 0 is PER without preference, unlike `None`."""
    buffer = make(alpha=0.0)
    assert buffer.prioritized
    walk(buffer, 50, priorities=3.0)
    batch = buffer.sample(32)
    np.testing.assert_array_equal(batch["weights"], 1.0)
    buffer.update_priorities(batch["indexes"], np.arange(32.0))


def test_one_buffer_serves_every_kind_of_batch() -> None:
    """The case of SPR and BBF: 3-step PER transitions and sequences from the same memory."""
    steps, episode = 57, 20
    buffer = make(alpha=0.6, n_step=3, worker_size=1)
    for t in range(steps):
        state, successor = {"unified_obs": [t]}, {"unified_obs": [t + 1]}
        buffer.add_worker(0, state, [t], t, successor, t % episode == episode - 1)

    for uniform in (False, True):
        batch = buffer.sample(400, uniform=uniform)
        first = batch["actions"][:, 0].astype(int)
        length = np.minimum(3, episode - first % episode)
        returns = sum(np.where(k < length, GAMMA**k * (first + k), 0.0) for k in range(3))
        np.testing.assert_allclose(batch["rewards"][:, 0], returns)
        np.testing.assert_array_equal(batch["nxtobses"]["unified_obs"][:, 0], first + length)
        np.testing.assert_array_equal(batch["terminateds"][:, 0], (first + length) % episode == 0)
        assert ("indexes" in batch) == ("weights" in batch) == (not uniform)

        sequences = buffer.sample_sequences(400, K, uniform=uniform)
        filled = check_sequences(sequences, K, episode, newest=steps - 1)
        assert set(filled) == {1, 2, 3, 4, 5}
        assert ("indexes" in sequences) == ("weights" in sequences) == (not uniform)

    # Indexes of sequences address their first step, for either kind of batch.
    sequences = buffer.sample_sequences(4000, K)
    favored = sequences["actions"][:, 0, 0] == 7
    assert favored.any()
    buffer.update_priorities(sequences["indexes"], np.where(favored, 1e6, 1e-3))
    assert np.mean(buffer.sample(400)["actions"] == 7) > 0.9
    assert np.mean(buffer.sample(400, uniform=True)["actions"] == 7) < 0.1


@pytest.mark.parametrize("storage_mode", ["linked_ring", "explicit_next"])
def test_n_step_returns_do_not_change_sequences(storage_mode: str) -> None:
    """Sequences read single rewards and successors, not the n-step results cached per slot."""
    plain, n_step = (
        make(alpha=0.6, n_step=n, horizon=K, storage_mode=storage_mode, seed=1) for n in (1, 4)
    )
    for start in range(0, 300, 7):
        for buffer in (plain, n_step):
            walk(buffer, 7, episode=13, start=start)
        for length in (1, K, 9):
            batch = plain.sample_sequences(64, length)
            np.testing.assert_equal(batch, n_step.sample_sequences(64, length))


@pytest.mark.parametrize("n_step", [1, 3])
def test_the_horizon_decides_whether_the_newest_step_cuts_sequences(n_step: int) -> None:
    """`horizon=K` keeps v0.1's promise that only episode ends cut a sequence. Without it, newer
    steps can be sampled, and what is not recorded yet is masked like the steps after an end."""
    steps = 48
    complete, recent = make(n_step=n_step, horizon=K), make(n_step=n_step)
    for buffer in (complete, recent):
        walk(buffer, steps)
    assert len(complete) == steps - (K - 1)
    assert len(recent) == steps - (n_step - 1)

    assert complete.sample_sequences(500, K)["filled"].all()
    filled = check_sequences(recent.sample_sequences(2000, K), K, 10**9, newest=steps - 1)
    assert set(filled) == set(range(n_step, K + 1))
    # The same sequences are complete as soon as the steps have arrived.
    walk(recent, K, start=steps)
    filled = check_sequences(recent.sample_sequences(2000, K), K, 10**9, newest=steps + K - 1)
    assert np.mean(filled == K) > 0.85


def test_an_episode_end_completes_the_steps_before_it() -> None:
    """The end must release the steps that the horizon holds back, without an unrecorded tail."""
    buffer = make(n_step=2, horizon=K)
    walk(buffer, 3, episode=3)
    assert len(buffer) == 3
    filled = check_sequences(buffer.sample_sequences(100, K), K, 3, newest=2)
    assert set(filled) == {1, 2, 3}


def test_uniform_draws_ignore_priorities_but_beta_zero_does_not() -> None:
    """`uniform=True` changes what is drawn, while `beta=0` only drops the weights' effect."""
    buffer = make(alpha=1.0, eps=0.0)
    for t in range(4):
        walk(buffer, 1, start=t, priorities=[1.0, 1.0, 1.0, 97.0][t])
    share = np.bincount(buffer.sample(40_000, uniform=True)["actions"][:, 0].astype(int)) / 40_000
    np.testing.assert_allclose(share, 0.25, atol=0.02)
    batch = buffer.sample(40_000, beta=0.0)
    assert np.mean(batch["actions"] == 3) == pytest.approx(0.97, abs=0.01)
    np.testing.assert_array_equal(batch["weights"], 1.0)


def test_indexes_narrowed_by_a_device_are_rejected() -> None:
    """`jax.device_put` turns uint64 into uint32 by default. That drops shard and generation, so
    the priorities would land on other transitions."""
    buffer = make(alpha=0.6)
    walk(buffer, 20)
    indexes = buffer.sample(8)["indexes"]
    with pytest.raises(TypeError, match="indexes has dtype uint32, expected the uint64"):
        buffer.update_priorities(jax.device_put(indexes), np.ones(8))
    buffer.update_priorities(indexes, np.ones(8))
