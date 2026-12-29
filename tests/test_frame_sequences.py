"""Tests for unstacked rolling frame sequences (`stack_frames=False`).

Author: Antigravity (coding agent).
Context: Verifies the `stack_frames=False` contract on `ReplayBuffer.sample_sequences` and
`ReplayBuffer.prefetch` so self-prediction learners (SPR/BBF) can transfer and normalize
`K + n_frames` unique frames instead of `K + 1` overlapping stacks without changing data semantics.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

import ferrb

WORKERS = 3
SPACE: dict[str, tuple[int, ...]] = {"unified_pixels": (84, 84, 4), "unified_ram": (2,)}


class _Frames(gym.Env[np.ndarray, np.int64]):
    """An endless stream of random 84x84 frames."""

    action_space = gym.spaces.Discrete(1)

    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(0, 255, (84, 84, 1), np.uint8)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action: np.int64) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return self.observation_space.sample(), 0.0, False, False, {}


@dataclass
class _Transition:
    observation: np.ndarray
    reward: float
    next_observation: np.ndarray
    terminated: bool = False
    truncated: bool = False


class _Worker:
    """Steps `_Frames` through Gymnasium's frame stack with resets and skipped frames."""

    ENDS = ("no end", "terminated", "truncated", "life lost", "life lost, one frame skipped")

    def __init__(self, seed: int) -> None:
        env = _Frames()
        env.observation_space.seed(seed)
        self.env = gym.wrappers.FrameStackObservation(env, 4)
        self.rng = np.random.default_rng(seed)
        self.observation = self.reset()
        self.history: list[_Transition] = []

    @staticmethod
    def stack(frames: np.ndarray) -> np.ndarray:
        return np.concatenate(list(frames), axis=-1)

    def reset(self) -> np.ndarray:
        return self.stack(self.env.reset()[0])

    def advance(self) -> np.ndarray:
        return self.stack(self.env.step(np.int64(0))[0])

    def step(self) -> _Transition:
        step = _Transition(self.observation, float(self.rng.integers(100)), self.advance())
        end = self.rng.choice(self.ENDS, p=[0.8, 0.05, 0.05, 0.05, 0.05])
        step.truncated = end == "truncated"
        step.terminated = end not in ("no end", "truncated")
        match end:
            case "terminated" | "truncated":
                self.observation = self.reset()
            case "life lost" | "no end":
                self.observation = step.next_observation
            case _:
                self.observation = self.advance()
        self.history.append(step)
        return step


def _rollout(buffer: ferrb.ReplayBuffer, workers: list[_Worker], steps: int) -> Iterator[int]:
    rng = np.random.default_rng(0)
    garbage = rng.integers(256, size=(84, 84, 4), dtype=np.uint8)
    noise = _Transition(garbage, 1e9, garbage[::-1], terminated=True)
    for t in range(steps):
        mask = rng.random(WORKERS) < 0.9
        rows = [
            worker.step() if live else noise for worker, live in zip(workers, mask, strict=True)
        ]
        identity = np.array([[w, len(worker.history) - 1] for w, worker in enumerate(workers)])
        buffer.add(
            {
                "unified_pixels": np.stack([row.observation for row in rows]),
                "unified_ram": identity,
            },
            identity,
            [row.reward for row in rows],
            {
                "unified_pixels": np.stack([row.next_observation for row in rows]),
                "unified_ram": identity + np.array([0, 1]),
            },
            [row.terminated for row in rows],
            [row.truncated for row in rows],
            store_mask=mask,
        )
        yield t


def _reconstruct_stack(frames: np.ndarray, offset: int, n_frames: int) -> np.ndarray:
    """Rebuild `(H, W, C * n_frames)` from `(T, H, W, C)` starting at `offset`."""
    window = frames[offset : offset + n_frames]
    height, width, channels = window.shape[1:]
    return np.transpose(window, (1, 2, 0, 3)).reshape(height, width, n_frames * channels)


def test_unstacked_sequences_match_worker_history_bit_for_bit() -> None:
    """Every valid sliding window of `stack_frames=False` matches the recorded rollout."""
    length = 5
    n_frames = 4
    options: dict[str, Any] = {
        "horizon": length,
        "action_dtype": "int64",
        "worker_size": WORKERS,
        "alpha": 0.6,
        "compress_observations": True,
        "n_frames": n_frames,
        "seed": 7,
    }
    buffer_a = ferrb.ReplayBuffer(WORKERS * 40, SPACE, (2,), **options)
    buffer_b = ferrb.ReplayBuffer(WORKERS * 40, SPACE, (2,), **options)

    workers_a = [_Worker(seed) for seed in range(WORKERS)]
    workers_b = [_Worker(seed) for seed in range(WORKERS)]
    for _, _ in zip(
        _rollout(buffer_a, workers_a, 150),
        _rollout(buffer_b, workers_b, 150),
        strict=True,
    ):
        if not len(buffer_a):
            continue
        batch_a = buffer_a.sample_sequences(8, length, beta=0.4, stack_frames=False)
        batch_b = buffer_b.sample_sequences(8, length, beta=0.4, stack_frames=False)

        assert batch_a["obses"]["unified_pixels"].shape == (8, length + n_frames, 84, 84, 1)
        assert batch_a["obses"]["unified_ram"].shape == (8, length + 1, 2)
        np.testing.assert_array_equal(
            batch_a["obses"]["unified_pixels"], batch_b["obses"]["unified_pixels"]
        )
        np.testing.assert_array_equal(
            batch_a["obses"]["unified_ram"], batch_b["obses"]["unified_ram"]
        )
        for key in ("actions", "rewards", "terminateds", "filled", "weights", "indexes"):
            np.testing.assert_array_equal(batch_a[key], batch_b[key])

        frames = batch_a["obses"]["unified_pixels"]
        ram = batch_a["obses"]["unified_ram"]
        for row in range(8):
            w, first = batch_a["actions"][row, 0]
            steps = workers_a[w].history[first : first + length]
            ends = [k + 1 for k, step in enumerate(steps) if step.terminated or step.truncated]
            real = min([*ends, length])
            assert int(batch_a["filled"][row].sum()) == real
            for step in range(real):
                rebuilt = _reconstruct_stack(frames[row], step, n_frames)
                np.testing.assert_array_equal(rebuilt, steps[step].observation)
                np.testing.assert_array_equal(ram[row, step], [w, first + step])
            rebuilt_end = _reconstruct_stack(frames[row], real, n_frames)
            np.testing.assert_array_equal(rebuilt_end, steps[real - 1].next_observation)
            final_frame = frames[row, real + n_frames - 1]
            for padding in range(real + n_frames, length + n_frames):
                np.testing.assert_array_equal(frames[row, padding], final_frame)
            for padding in range(real, length + 1):
                np.testing.assert_array_equal(ram[row, padding], [w, first + real])


def test_unstacked_sequences_multi_image_rgb_and_pool_isolation() -> None:
    """Multi-channel RGB and grayscale columns unstack cleanly and do not collide in BatchPool."""
    n_frames = 4
    length = 6
    space: dict[str, tuple[int, ...]] = {
        "actor_pixels": (6, 5, 4),
        "critic_pixels": (8, 8, 12),
        "state": (3,),
    }
    rng = np.random.default_rng(123)
    actor_frames = rng.integers(256, size=(40, 6, 5, 1), dtype=np.uint8)
    critic_frames = rng.integers(256, size=(40, 8, 8, 3), dtype=np.uint8)
    states = rng.standard_normal((40, 3), dtype=np.float32)

    def obs_at(t: int) -> dict[str, np.ndarray]:
        idx = [max(t - k, 0) for k in (3, 2, 1, 0)]
        return {
            "actor_pixels": np.concatenate([actor_frames[i] for i in idx], axis=-1),
            "critic_pixels": np.concatenate([critic_frames[i] for i in idx], axis=-1),
            "state": states[t],
        }

    buffer = ferrb.ReplayBuffer(
        64,
        space,
        (1,),
        horizon=length,
        compress_observations=True,
        n_frames=n_frames,
        seed=0,
    )
    for t in range(39):
        buffer.add(obs_at(t), [t], float(t), obs_at(t + 1), t == 17)

    # Alternating stacked and unstacked draws of the same (batch, length) must keep separate pools.
    for _ in range(5):
        stacked = buffer.sample_sequences(10, length, stack_frames=True)
        unstacked = buffer.sample_sequences(10, length, stack_frames=False)
        assert stacked["obses"]["actor_pixels"].shape == (10, length + 1, 6, 5, 4)
        assert stacked["obses"]["critic_pixels"].shape == (10, length + 1, 8, 8, 12)
        assert unstacked["obses"]["actor_pixels"].shape == (10, length + n_frames, 6, 5, 1)
        assert unstacked["obses"]["critic_pixels"].shape == (10, length + n_frames, 8, 8, 3)
        assert unstacked["obses"]["state"].shape == (10, length + 1, 3)

        for row in range(10):
            start = int(unstacked["actions"][row, 0, 0])
            real = int(unstacked["filled"][row].sum())
            for step in range(real + 1):
                for key in ("actor_pixels", "critic_pixels"):
                    rebuilt = _reconstruct_stack(unstacked["obses"][key][row], step, n_frames)
                    np.testing.assert_array_equal(rebuilt, obs_at(start + step)[key])


def test_prefetch_unstacked_sequences() -> None:
    """Prefetching with `stack_frames=False` matches direct `sample_sequences`."""
    length = 4
    n_frames = 4
    options: dict[str, Any] = {
        "horizon": length,
        "compress_observations": True,
        "n_frames": n_frames,
        "seed": 42,
    }
    direct = ferrb.ReplayBuffer(64, {"pixels": (8, 8, 4)}, (1,), **options)
    prefetched = ferrb.ReplayBuffer(64, {"pixels": (8, 8, 4)}, (1,), **options)
    rng = np.random.default_rng(0)
    frames = rng.integers(256, size=(30, 8, 8, 1), dtype=np.uint8)
    for t in range(29):
        cur = np.concatenate([frames[max(t - k, 0)] for k in (3, 2, 1, 0)], axis=-1)
        nxt = np.concatenate([frames[max(t + 1 - k, 0)] for k in (3, 2, 1, 0)], axis=-1)
        direct.add({"pixels": cur}, [t], 1.0, {"pixels": nxt}, False)
        prefetched.add({"pixels": cur}, [t], 1.0, {"pixels": nxt}, False)

    with prefetched.prefetch(6, sequence_length=length, stack_frames=False, depth=2) as stream:
        for _ in range(4):
            got = next(stream)
            expected = direct.sample_sequences(6, length, stack_frames=False)
            assert got["obses"]["pixels"].shape == (6, length + n_frames, 8, 8, 1)
            np.testing.assert_array_equal(got["obses"]["pixels"], expected["obses"]["pixels"])
            np.testing.assert_array_equal(got["actions"], expected["actions"])
            np.testing.assert_array_equal(got["filled"], expected["filled"])


def test_unstacked_sequences_validation() -> None:
    """Codex and Antigravity. Reject invalid compact requests before starting prefetch."""
    uncompressed = ferrb.ReplayBuffer(
        32, {"pixels": (8, 8, 4)}, (1,), horizon=3, compress_observations=False
    )
    with pytest.raises(ValueError, match="compress_observations=True"):
        uncompressed.sample_sequences(2, 3, stack_frames=False)
    with pytest.raises(ValueError, match="compress_observations=True"):
        uncompressed.prefetch(2, sequence_length=3, stack_frames=False)

    with pytest.raises(ValueError, match="compress_observations=True"):
        uncompressed.sample(2, stack_frames=False)
    with pytest.raises(ValueError, match="compress_observations=True"):
        uncompressed.prefetch(2, stack_frames=False)

    compressed = ferrb.ReplayBuffer(
        32, {"pixels": (8, 8, 4)}, (1,), horizon=3, compress_observations=True
    )
    with pytest.raises(ValueError, match="sequence_length"):
        compressed.prefetch(2, stack_frames=False, sequence_length=0)


def _compact_buffer(n_frames: int, n_step: int) -> ferrb.ReplayBuffer:
    space: dict[str, tuple[int, ...]] = {"rgb": (2, 3, 3 * n_frames), "state": (1,)}
    replay = ferrb.ReplayBuffer(
        32,
        space,
        (1,),
        compress_observations=True,
        observation_dtypes={"rgb": "float32"},
        n_frames=n_frames,
        n_step=n_step,
        alpha=0.5,
        seed=42,
    )
    frames = np.random.default_rng(5).standard_normal((41, 2, 3, 3), dtype=np.float32)

    def obs(t: int) -> dict[str, np.ndarray]:
        indexes = np.maximum(0, np.arange(t - n_frames + 1, t + 1))
        return {"rgb": np.concatenate(list(frames[indexes]), axis=-1), "state": np.array([t])}

    for t in range(40):
        replay.add(obs(t), [t], t, obs(t + 1), t % 16 == 7, truncated=t % 16 == 15)
    return replay


@pytest.mark.parametrize(("frames", "steps"), [(1, 3), (4, 1), (4, 3), (4, 4), (4, 7)])
def test_compact_transition_endpoints(frames: int, steps: int) -> None:
    """Codex. A shortened return needs its exact successor even when truncation bootstraps."""
    compact = _compact_buffer(frames, steps)
    reference = _compact_buffer(frames, steps)
    for uniform in (False, True):
        got = compact.sample(64, uniform=uniform, stack_frames=False)
        expected = reference.sample(64, uniform=uniform)
        assert got.keys() == (expected.keys() - {"nxtobses"}) | {"frame_offsets"}
        for key in expected.keys() - {"obses", "nxtobses"}:
            np.testing.assert_array_equal(got[key], expected[key])
        offsets = got["frame_offsets"]
        assert offsets.shape == (64,) and offsets.dtype == np.uint8
        starts = got["actions"][:, 0].astype(int)
        np.testing.assert_array_equal(offsets, np.minimum(min(frames, steps), 8 - starts % 8))
        pixels = got["obses"]["rgb"]
        assert pixels.shape == (64, frames + min(frames, steps), 2, 3, 3)
        assert pixels.dtype == np.float32
        assert got["obses"]["state"].shape == (64, 2, 1)
        for endpoint, name in enumerate(("obses", "nxtobses")):
            np.testing.assert_array_equal(
                got["obses"]["state"][:, endpoint], expected[name]["state"]
            )
            for row in range(64):
                offset = int(offsets[row]) if endpoint else 0
                rebuilt = _reconstruct_stack(pixels[row], offset, frames)
                np.testing.assert_array_equal(rebuilt, expected[name]["rgb"][row])


def test_prefetch_compact_transitions_keeps_views_alive() -> None:
    """Codex. Views of both pooled frame and offset arrays must survive reuse and eviction."""
    source = _compact_buffer(4, 3)
    direct = _compact_buffer(4, 3)
    with source.prefetch(8, stack_frames=False, depth=2) as stream:
        first = next(stream)
        pixels = first["obses"]["rgb"][:, :2]
        offsets = first["frame_offsets"][:]
        del first
        original = direct.sample(8, stack_frames=False)
        for _ in range(8):
            np.testing.assert_equal(next(stream), direct.sample(8, stack_frames=False))
        np.testing.assert_array_equal(pixels, original["obses"]["rgb"][:, :2])
        np.testing.assert_array_equal(offsets, original["frame_offsets"])


def test_layout_does_not_change_seeded_draws() -> None:
    """Codex. Vary the layout across chunk and parallel thresholds without changing PER rows."""

    def make() -> ferrb.ReplayBuffer:
        replay = ferrb.ReplayBuffer(
            32, {"pixels": (64, 64, 4)}, (1,), compress_observations=True, alpha=0.5, seed=4
        )
        obs = np.zeros((64, 64, 4), np.uint8)
        for t in range(25):
            replay.add({"pixels": obs}, [t], t, {"pixels": obs}, False, priorities=t + 1)
        return replay

    compact, stacked = make(), make()
    draws: list[tuple[int | None, int]] = [(None, 512), (1, 32), (None, 32), (5, 32), (1, 32)]
    for length, rows in draws:
        if length is None:
            got = compact.sample(rows, stack_frames=False)
            expected = stacked.sample(rows)
            assert got["obses"]["pixels"].shape == (rows, 5, 64, 64, 1)
            assert "frame_offsets" in got and "filled" not in got
        else:
            got = compact.sample_sequences(rows, length, stack_frames=False)
            expected = stacked.sample_sequences(rows, length)
            assert got["obses"]["pixels"].shape == (rows, 4 + length, 64, 64, 1)
            assert "filled" in got and "frame_offsets" not in got
        for key in ("actions", "rewards", "terminateds", "indexes", "weights"):
            np.testing.assert_array_equal(got[key], expected[key])


def test_maximum_stack_depth_does_not_wrap() -> None:
    """Codex. A 255-frame history must saturate before the next increment overflows uint8."""
    replay = ferrb.ReplayBuffer(
        256, {"pixels": (1, 1, 255)}, (1,), compress_observations=True, n_frames=255
    )

    def obs(t: int) -> dict[str, np.ndarray]:
        values = np.maximum(0, np.arange(t - 254, t + 1)).astype(np.uint8)
        return {"pixels": values.reshape(1, 1, 255)}

    for t in range(257):
        replay.add(obs(t), [t], t, obs(t + 1), False)
    batch = replay.sample(8, stack_frames=False)
    for row, t in enumerate(batch["actions"][:, 0].astype(int)):
        pixels = batch["obses"]["pixels"][row]
        for offset in (0, 1):
            np.testing.assert_array_equal(
                _reconstruct_stack(pixels, offset, 255), obs(t + offset)["pixels"]
            )


def test_single_frame_sequences_match_stacked_observations() -> None:
    """Codex. Compression with one frame has no overlap and must preserve even padded rows."""
    reference, compact = _compact_buffer(1, 1), _compact_buffer(1, 1)
    for length in (1, 5):
        expected = reference.sample_sequences(12, length)
        got = compact.sample_sequences(12, length, stack_frames=False)
        np.testing.assert_equal(got, expected)
