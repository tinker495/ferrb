"""One construction and call surface for ferrb and its predecessor, cpprb."""

from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, Protocol

import cpprb
import numpy as np

import ferrb

OBSERVATION = "unified_obs"
N_STEP = 3

Library = Literal["ferrb", "cpprb"]


class Step(NamedTuple):
    """The positional arguments of ``ferrb.ReplayBuffer.add``."""

    observation: dict[str, np.ndarray]
    action: np.ndarray
    reward: Any
    next_observation: dict[str, np.ndarray]
    terminated: Any
    truncated: Any


@dataclass(frozen=True)
class Layout:
    """What a buffer stores. Prioritized buffers use 3-step returns, uniform ones single steps."""

    capacity: int
    observation_shape: tuple[int, ...]
    action_shape: tuple[int, ...]
    prioritized: bool
    workers: int = 1
    compress: bool = False


class Buffer(Protocol):
    def add(
        self,
        obs_t: dict[str, Any],
        action: Any,
        reward: Any,
        nxtobs_t: dict[str, Any],
        terminated: Any,
        truncated: Any,
        /,
    ) -> None: ...

    def sample(self, batch_size: int, /) -> dict[str, Any]: ...


class CpprbBuffer:
    """cpprb, driven as jaxbl drove it before ferrb.

    Its n-step returns assume a single stream of steps, so with several workers each one completes
    its transitions in a small buffer of its own, from where they are copied to the shared one.
    """

    def __init__(self, layout: Layout) -> None:
        image = len(layout.observation_shape) >= 3
        observation = {
            "shape": layout.observation_shape,
            "dtype": np.uint8 if image else np.float32,
        }
        fields: dict[str, Any] = {
            "obs": observation,
            "action": {"shape": layout.action_shape},
            "reward": {},
            "next_obs": observation,
            "done": {},
        }
        self.workers = layout.workers
        self.n_step = N_STEP if layout.prioritized else 1
        returns = {"size": self.n_step, "rew": "reward", "gamma": 0.99, "next": "next_obs"}
        options: dict[str, Any] = {}
        if self.n_step > 1 and self.workers == 1:
            options["Nstep"] = returns
        if layout.compress:
            # Next observations stay whole, since cpprb cannot compress them with n-step returns.
            options["stack_compress"] = "obs"
        kind = cpprb.PrioritizedReplayBuffer if layout.prioritized else cpprb.ReplayBuffer
        self.buffer = kind(layout.capacity, fields, **options)
        self.pending = (
            [
                cpprb.ReplayBuffer(self.n_step + 1, fields, Nstep=returns)
                for _ in range(self.workers)
            ]
            if self.n_step > 1 and self.workers > 1
            else []
        )

    def add(
        self,
        obs_t: dict[str, Any],
        action: Any,
        reward: Any,
        nxtobs_t: dict[str, Any],
        terminated: Any,
        truncated: Any,
        /,
    ) -> None:
        obs, next_obs = obs_t[OBSERVATION], nxtobs_t[OBSERVATION]
        if not self.pending:
            self.buffer.add(
                obs=obs, action=action, reward=reward, next_obs=next_obs, done=terminated
            )
            if self.workers == 1 and (terminated or truncated):
                self.buffer.on_episode_end()
            return
        for worker, pending in enumerate(self.pending):
            start = pending.get_next_index()
            pending.add(
                obs=obs[worker],
                action=action[worker],
                reward=reward[worker],
                next_obs=next_obs[worker],
                done=terminated[worker],
            )
            boundary = terminated[worker] or truncated[worker]
            if boundary:
                pending.on_episode_end()
            completed = (pending.get_next_index() - start) % (self.n_step + 1)
            if completed:
                rows = (start + np.arange(completed)) % (self.n_step + 1)
                transitions = pending.get_all_transitions()
                self.buffer.add(**{key: value[rows] for key, value in transitions.items()})
            if boundary:
                pending.clear()

    def sample(self, batch_size: int, /) -> dict[str, Any]:
        batch = self.buffer.sample(batch_size)
        return {
            "obses": {OBSERVATION: batch["obs"]},
            "actions": batch["action"],
            "rewards": batch["reward"],
            "nxtobses": {OBSERVATION: batch["next_obs"]},
            "terminateds": batch["done"],
            **{key: batch[key] for key in ("weights", "indexes") if key in batch},
        }

    def update_priorities(self, indexes: Any, priorities: Any, /) -> None:
        self.buffer.update_priorities(indexes, priorities)


def make_buffer(library: Library, layout: Layout) -> Buffer:
    if library == "cpprb":
        return CpprbBuffer(layout)
    return (ferrb.PrioritizedReplayBuffer if layout.prioritized else ferrb.ReplayBuffer)(
        layout.capacity,
        {OBSERVATION: layout.observation_shape},
        layout.action_shape,
        worker_size=layout.workers,
        n_step=N_STEP if layout.prioritized else 1,
        compress_observations=layout.compress,
    )
