"""Rust replay buffers for reinforcement learning.

Observations are flat dicts of arrays, e.g. ``{"unified_obs": (376,)}`` or ``{"actor_obs": ...,
"critic_obs": ...}``. Every ``add`` records one step of ``worker_size`` parallel environments, each
of which owns ``capacity // worker_size`` consecutive slots.

All classes are safe to use from several threads. Within one worker, steps must arrive in order.
"""

from typing import Any, Literal, Self

from numpy.typing import ArrayLike
from typing_extensions import disjoint_base

__all__ = [
    "ConcurrentPrioritizedReplayBuffer",
    "PrioritizedReplayBuffer",
    "PrioritizedSequenceReplayBuffer",
    "ReplayBuffer",
    "SequenceReplayBuffer",
    "__version__",
]

__version__: str

@disjoint_base
class ReplayBuffer:
    """Transitions with uniform sampling."""

    def __new__(
        cls,
        capacity: int,
        observation_space: dict[str, tuple[int, ...]],
        action_shape: tuple[int, ...],
        *,
        observation_dtypes: dict[str, str] | None = None,
        action_dtype: str = "float32",
        worker_size: int = 1,
        num_shards: int | None = None,
        n_step: int = 1,
        gamma: float = 0.99,
        alpha: float = 0.6,
        eps: float = 1e-6,
        compress_observations: bool = False,
        n_frames: int = 4,
        is_weight_mode: Literal["global_min", "batch_max"] = "global_min",
        storage_mode: Literal["linked_ring", "explicit_next"] = "linked_ring",
        reuse_pool: bool = True,
        seed: int = 0,
    ) -> Self:
        """Allocate a buffer. Memory is only used as it fills up.

        Args:
            capacity: Slots over all workers.
            observation_space: Shape of each observation, without a worker axis.
            action_shape: Shape of an action, without a worker axis.
            observation_dtypes: Overrides the defaults, which are ``"uint8"`` for three or more
                axes and ``"float32"`` for fewer. Supported are uint8, int32, int64, float16,
                bfloat16, float32 and float64.
            worker_size: Environments recorded by one ``add``.
            num_shards: Independently locked parts of the buffer; ``min(worker_size, 16)`` by
                default.
            n_step: Transitions span up to this many steps. The reward is the discounted sum, and
                ``nxtobses`` is where the last of them led.
            gamma: Discount inside an n-step reward. Learners bootstrap with ``gamma**n_step``.
            alpha: Priorities enter as ``(abs(priority) + eps) ** alpha``. Unused, like ``eps`` and
                ``is_weight_mode``, by classes without priorities.
            eps: Keeps transitions with a priority of zero in play. Without it, zero is rejected.
            compress_observations: Store one frame per step of every image observation
                ``(H, W, C * n_frames)`` and rebuild the stacks in ``sample``. The stacks must hold
                the oldest frame first and start by repeating the reset frame, as Gymnasium's do.
            is_weight_mode: Normalize importance weights by the smallest priority in the buffer, or
                by the largest weight of the batch.
            storage_mode: ``"linked_ring"`` stores each observation once. ``"explicit_next"`` stores
                ``nxtobs_t`` as well, for data whose steps do not follow each other.
            reuse_pool: Write new batches over the arrays of earlier ones that nobody refers to any
                more.
            seed: The same seed and the same calls from one thread give the same batches.
        """

    def __len__(self) -> int:
        """Transitions that can be sampled."""

    def add(
        self,
        obs_t: dict[str, Any],
        action: ArrayLike,
        reward: ArrayLike,
        nxtobs_t: dict[str, Any],
        terminated: ArrayLike,
        truncated: ArrayLike = False,
        store_mask: ArrayLike | None = None,
        priorities: ArrayLike | None = None,
    ) -> None:
        """Record one step of every worker. Arrays carry a leading worker axis.

        Args:
            nxtobs_t: What the step led to. At an episode end this is the final observation, not
                the one after the reset.
            terminated: The episode ended in a terminal state, so its value is not bootstrapped.
            truncated: The episode was cut off, and its value is.
            store_mask: ``False`` skips a worker entirely, as is needed for the dummy step that
                vector environments return while they reset.
            priorities: Initial priorities; the largest one seen so far by default.
        """

    def sample(self, batch_size: int, beta: float = 0.4) -> dict[str, Any]:
        """Draw ``batch_size`` transitions, with replacement.

        Returns ``obses`` and ``nxtobses`` (dicts of ``(B, *shape)``), ``actions`` ``(B, *shape)``,
        and ``rewards`` and ``terminateds`` (float32 ``(B, 1)``). Prioritized buffers add
        ``weights`` (float32 ``(B,)``, importance weights to the power of ``beta``) and ``indexes``
        (uint64 ``(B,)``). Sequence buffers return other shapes, see there.
        """

class PrioritizedReplayBuffer(ReplayBuffer):
    """Transitions sampled in proportion to their priority."""

    def update_priorities(self, indexes: ArrayLike, priorities: ArrayLike) -> None:
        """Set the priorities of sampled transitions.

        Transitions that were overwritten since they were sampled are skipped.
        """

class SequenceReplayBuffer(ReplayBuffer):
    """Sequences of ``sequence_length`` (K) consecutive transitions with uniform sampling.

    ``sample`` returns ``obses`` as ``(B, K + 1, *shape)`` without ``nxtobses``, ``actions`` as
    ``(B, K, *shape)``, ``rewards`` as float32 ``(B, K)``, and ``terminateds`` and ``filled`` as
    bool ``(B, K)``. Sequences end with their episode: ``filled`` is ``False`` from there on, and
    the remaining observations repeat the final one.
    """

    def __new__(
        cls,
        capacity: int,
        observation_space: dict[str, tuple[int, ...]],
        action_shape: tuple[int, ...],
        *,
        sequence_length: int,
        observation_dtypes: dict[str, str] | None = None,
        action_dtype: str = "float32",
        worker_size: int = 1,
        num_shards: int | None = None,
        n_step: int = 1,
        gamma: float = 0.99,
        alpha: float = 0.6,
        eps: float = 1e-6,
        compress_observations: bool = False,
        n_frames: int = 4,
        is_weight_mode: Literal["global_min", "batch_max"] = "global_min",
        storage_mode: Literal["linked_ring", "explicit_next"] = "linked_ring",
        reuse_pool: bool = True,
        seed: int = 0,
    ) -> Self:
        """See `ReplayBuffer`. ``n_step`` must be 1, since every step keeps its own reward."""

class PrioritizedSequenceReplayBuffer(PrioritizedReplayBuffer):
    """`SequenceReplayBuffer` sampled in proportion to the priority of the first transition."""

    def __new__(
        cls,
        capacity: int,
        observation_space: dict[str, tuple[int, ...]],
        action_shape: tuple[int, ...],
        *,
        sequence_length: int,
        observation_dtypes: dict[str, str] | None = None,
        action_dtype: str = "float32",
        worker_size: int = 1,
        num_shards: int | None = None,
        n_step: int = 1,
        gamma: float = 0.99,
        alpha: float = 0.6,
        eps: float = 1e-6,
        compress_observations: bool = False,
        n_frames: int = 4,
        is_weight_mode: Literal["global_min", "batch_max"] = "global_min",
        storage_mode: Literal["linked_ring", "explicit_next"] = "linked_ring",
        reuse_pool: bool = True,
        seed: int = 0,
    ) -> Self:
        """See `SequenceReplayBuffer`."""

class ConcurrentPrioritizedReplayBuffer(PrioritizedReplayBuffer):
    """A prioritized buffer that actor threads fill while a learner thread samples."""

    def add_worker(
        self,
        worker_id: int,
        obs_t: dict[str, Any],
        action: ArrayLike,
        reward: ArrayLike,
        nxtobs_t: dict[str, Any],
        terminated: ArrayLike,
        truncated: ArrayLike = False,
        store_mask: ArrayLike | None = None,
        priorities: ArrayLike | None = None,
    ) -> None:
        """Record one step of a single worker; see `add`. A leading worker axis is optional."""
