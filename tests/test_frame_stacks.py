"""Compressed Atari stacks against the raw observations that went in."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

import ferrb

WORKERS = 3
N_STEP = 3
GAMMA = 0.99
SPACE: dict[str, tuple[int, ...]] = {"unified_pixels": (84, 84, 4), "unified_ram": (2,)}


class Frames(gym.Env[np.ndarray, np.int64]):
    """An endless stream of random 84x84 frames."""

    observation_space = gym.spaces.Box(0, 255, (84, 84, 1), np.uint8)
    action_space = gym.spaces.Discrete(1)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action: np.int64) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return self.observation_space.sample(), 0.0, False, False, {}


@dataclass
class Transition:
    """What one worker went through, with whole observations."""

    observation: np.ndarray
    reward: float
    next_observation: np.ndarray
    terminated: bool = False
    truncated: bool = False


class Worker:
    """Steps `Frames` through Gymnasium's own frame stack and every kind of episode end."""

    ENDS = ("no end", "terminated", "truncated", "life lost", "life lost, one frame skipped")

    def __init__(self, seed: int) -> None:
        env = Frames()
        env.observation_space.seed(seed)
        self.env = gym.wrappers.FrameStackObservation(env, 4)
        self.rng = np.random.default_rng(seed)
        self.observation = self.reset()
        self.history: list[Transition] = []

    @staticmethod
    def stack(frames: np.ndarray) -> np.ndarray:
        return np.concatenate(list(frames), axis=-1)

    def reset(self) -> np.ndarray:
        return self.stack(self.env.reset()[0])

    def advance(self) -> np.ndarray:
        return self.stack(self.env.step(np.int64(0))[0])

    def step(self) -> Transition:
        step = Transition(self.observation, float(self.rng.integers(100)), self.advance())
        end = self.rng.choice(self.ENDS, p=[0.8, 0.05, 0.05, 0.05, 0.05])
        step.truncated = end == "truncated"
        step.terminated = end not in ("no end", "truncated")
        match end:
            case "terminated" | "truncated":
                self.observation = self.reset()
            # EnvPool ends the episode with a life, but the game and its frames go on.
            case "life lost" | "no end":
                self.observation = step.next_observation
            # Atari wrappers for Gymnasium take a no-op step instead of a reset, unseen.
            case _:
                self.observation = self.advance()
        self.history.append(step)
        return step

    def n_step(self, start: int) -> tuple[float, np.ndarray, bool]:
        """Return, next observation and terminal flag of the transition from `start` on."""
        reward = 0.0
        for k, step in enumerate(self.history[start : start + N_STEP]):
            reward += GAMMA**k * step.reward
            if step.terminated or step.truncated:
                break
        return reward, step.next_observation, step.terminated


def rollout(buffer: ferrb.ReplayBuffer, workers: list[Worker], steps: int) -> Iterator[int]:
    """Record steps, some of them masked dummy rows full of noise."""
    rng = np.random.default_rng(0)
    garbage = rng.integers(256, size=(84, 84, 4), dtype=np.uint8)
    noise = Transition(garbage, 1e9, garbage[::-1], terminated=True)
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


@pytest.mark.parametrize("compress", [True, False])
def test_atari_stacks_are_bit_identical(compress: bool) -> None:
    capacity = 40  # per worker, wrapping around several times
    buffer = ferrb.ReplayBuffer(
        WORKERS * capacity,
        SPACE,
        (2,),
        action_dtype="int64",
        worker_size=WORKERS,
        n_step=N_STEP,
        gamma=GAMMA,
        alpha=0.6,
        compress_observations=compress,
    )
    workers = [Worker(seed) for seed in range(WORKERS)]
    padded = seen = 0
    for t in rollout(buffer, workers, 250):
        if not len(buffer):
            continue
        batch = buffer.sample(32)
        for row, (w, step) in enumerate(batch["actions"]):
            worker = workers[w]
            assert step >= len(worker.history) - capacity, "sampled an overwritten step"
            observation = worker.history[step].observation
            reward, next_observation, terminated = worker.n_step(step)
            np.testing.assert_array_equal(batch["obses"]["unified_pixels"][row], observation)
            np.testing.assert_array_equal(
                batch["nxtobses"]["unified_pixels"][row], next_observation
            )
            np.testing.assert_array_equal(batch["obses"]["unified_ram"][row], [w, step])
            np.testing.assert_allclose(batch["rewards"][row], reward, rtol=1e-6)
            assert batch["terminateds"][row] == terminated
            padded += np.array_equal(observation[..., 0], observation[..., 1])
            seen += 1
        assert t < 100 or len(buffer) > 0.7 * WORKERS * capacity
    assert seen > 5000 and padded > 500


def test_compressed_sequences_are_bit_identical() -> None:
    length = 5
    buffer = ferrb.ReplayBuffer(
        WORKERS * 40,
        SPACE,
        (2,),
        horizon=length,
        action_dtype="int64",
        worker_size=WORKERS,
        compress_observations=True,
    )
    workers = [Worker(seed) for seed in range(WORKERS)]
    for _ in rollout(buffer, workers, 150):
        if not len(buffer):
            continue
        batch = buffer.sample_sequences(4, length)
        for row in range(4):
            w, first = batch["actions"][row, 0]
            steps = workers[w].history[first : first + length]
            ends = [k + 1 for k, step in enumerate(steps) if step.terminated or step.truncated]
            real = min([*ends, length])
            assert batch["filled"][row].sum() == real
            expected = [step.observation for step in steps[:real]]
            expected += [steps[real - 1].next_observation] * (length + 1 - real)
            np.testing.assert_array_equal(batch["obses"]["unified_pixels"][row], expected)


def test_images_share_one_stack_depth() -> None:
    """Several images, each with its own channels, are compressed alike."""
    space: dict[str, tuple[int, ...]] = {"actor_pixels": (6, 5, 4), "critic_pixels": (8, 8, 12)}
    rng = np.random.default_rng(0)
    frames = {
        key: rng.integers(256, size=(60, *shape[:2], shape[2] // 4), dtype=np.uint8)
        for key, shape in space.items()
    }

    def stacks(t: int, start: int = 0) -> dict[str, np.ndarray]:
        first = [max(t - k, start) for k in (3, 2, 1, 0)]
        return {key: np.concatenate([f[i] for i in first], axis=-1) for key, f in frames.items()}

    buffer = ferrb.ReplayBuffer(100, space, (1,), compress_observations=True)
    for t in range(59):
        buffer.add(stacks(t), t, 0.0, stacks(t + 1), False)
    batch = buffer.sample(300)
    for row, t in enumerate(batch["actions"][:, 0].astype(int)):
        for key in space:
            np.testing.assert_array_equal(batch["obses"][key][row], stacks(t)[key])
            np.testing.assert_array_equal(batch["nxtobses"][key][row], stacks(t + 1)[key])


def test_stacks_that_cannot_be_rebuilt_are_rejected() -> None:
    buffer = ferrb.ReplayBuffer(100, {"pixels": (8, 8, 4)}, (1,), compress_observations=True)
    newest_first = np.zeros((8, 8, 4), np.uint8)
    newest_first[..., 0] = 1
    reset = {"pixels": np.zeros((8, 8, 4), np.uint8)}
    with pytest.raises(ValueError, match="oldest first"):
        buffer.add(reset, 0, 0.0, {"pixels": newest_first}, False)
    with pytest.raises(ValueError, match="neither continues the previous step nor repeats"):
        buffer.add({"pixels": newest_first}, 0, 0.0, reset, False)
    assert len(buffer) == 0
