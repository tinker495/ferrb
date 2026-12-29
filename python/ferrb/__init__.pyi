"""Rust replay buffers for reinforcement learning.

Observations are flat dicts of arrays, e.g. ``{"unified_obs": (376,)}`` or ``{"actor_obs": ...,
"critic_obs": ...}``. Every ``add`` records one step of ``worker_size`` parallel environments, each
of which owns ``capacity // worker_size`` consecutive slots.

Everything here is safe to use from several threads. Within one worker, steps must arrive in order.
"""

from collections.abc import Callable
from types import GenericAlias, TracebackType
from typing import Any, Generic, Literal, Self, TypeVar, final, overload

import numpy as np
from numpy.typing import ArrayLike
from typing_extensions import disjoint_base

__all__ = ["Prefetcher", "ReplayBuffer", "__version__"]

__version__: str

_T = TypeVar("_T")
_T_co = TypeVar("_T_co", covariant=True)

@disjoint_base
class ReplayBuffer:
    """Transitions and sequences, drawn uniformly or in proportion to their priority."""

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
        horizon: int | None = None,
        gamma: float = 0.99,
        alpha: float | None = None,
        eps: float | None = None,
        is_weight_mode: Literal["global_min", "batch_max"] | None = None,
        compress_observations: bool = False,
        n_frames: int = 4,
        storage_mode: Literal["linked_ring", "explicit_next"] = "linked_ring",
        reuse_pool: bool = True,
        pool_memory: Literal["aligned", "pinned"] = "aligned",
        allocator: Callable[[tuple[int, ...], np.dtype[Any]], np.ndarray[Any, Any]] | None = None,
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
                ``nxtobses`` is where the last of them led. Sequences keep the reward of each step.
            horizon: Steps that must be known from a slot on, itself included, before it is
                sampled, unless its episode ends earlier. ``n_step`` by default, and at least that.
                Set it to the length of your sequences to have only episode ends cut them.
            gamma: Discount inside an n-step reward. Learners bootstrap with ``gamma**n_step``.
            alpha: Turns on priorities, which enter as ``(abs(priority) + eps) ** alpha``. ``None``
                samples uniformly and rejects everything that has to do with priorities.
            eps: Keeps transitions with a priority of zero in play; ``1e-6`` by default. With 0.0,
                a priority of zero is rejected.
            is_weight_mode: Normalize importance weights by the smallest priority in the buffer
                (``"global_min"``, the default) or by the largest weight of the batch.
            compress_observations: Store one frame per step of every image observation
                ``(H, W, C * n_frames)`` and rebuild the stacks in ``sample``. The stacks must hold
                the oldest frame first and start by repeating the reset frame, as Gymnasium's do.
            storage_mode: ``"linked_ring"`` stores each observation once. ``"explicit_next"`` stores
                ``nxtobs_t`` as well, for data whose steps do not follow each other. In both modes,
                compressed stacks must follow the same continuity and reset rules. Each
                ``nxtobs_t`` must shift the current stack by one frame.
            reuse_pool: Write new batches over the arrays of earlier ones that nobody refers to any
                more.
            pool_memory: Where batches live. Both kinds start on a 64-byte boundary, which lets JAX
                use them on the CPU without a copy. ``"pinned"`` memory comes from CUDA, whose
                devices read it directly; without CUDA, it raises `RuntimeError`.
            allocator: Allocates the arrays of batches instead, called with their shape and dtype.
                It must return C-contiguous, writable arrays of memory that nothing else uses.
            seed: The same seed and the same calls from one thread give the same batches.
        """

    @property
    def prioritized(self) -> bool:
        """Whether the buffer has priorities, which is up to ``alpha``."""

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
        """Record one step of a single worker; see `add`. A leading worker axis is optional.

        Actor threads can each fill their own workers while learner threads sample.
        """

    def sample(
        self, batch_size: int, beta: float = 0.4, *, uniform: bool = False
    ) -> dict[str, Any]:
        """Draw ``batch_size`` transitions, with replacement.

        Returns ``obses`` and ``nxtobses`` (dicts of ``(B, *shape)``), ``actions`` ``(B, *shape)``,
        and ``rewards`` and ``terminateds`` (float32 ``(B, 1)``). Batches drawn by priority add
        ``weights`` (float32 ``(B,)``, importance weights to the power of ``beta``) and ``indexes``
        (uint64 ``(B,)``). ``uniform=True`` ignores the priorities and returns neither.
        """

    def sample_sequences(
        self, batch_size: int, length: int, beta: float = 0.4, *, uniform: bool = False
    ) -> dict[str, Any]:
        """Draw sequences of ``length`` (K) consecutive steps, by the priority of the first.

        Returns ``obses`` as ``(B, K + 1, *shape)`` without ``nxtobses``, ``actions`` as
        ``(B, K, *shape)``, ``rewards`` as float32 ``(B, K)`` with the reward of each step alone,
        and ``terminateds`` and ``filled`` as bool ``(B, K)``. ``weights`` and ``indexes`` are those
        of `sample`.

        Sequences end with their episode, and with the newest step of the worker if ``length``
        exceeds the ``horizon`` of the buffer. ``filled`` is ``False`` from there on, and the
        remaining entries repeat the last step and the observation it led to.
        """

    def series_spec(
        self, *, sequence_length: int | None = None
    ) -> dict[str, tuple[int, int | None]]:
        """Return (window, next_offset) per key without drawing a batch.

        The window is one whole observation or F individual frames. The successor starts at
        entry 1 for linked one-step transitions and at window otherwise. For sequences the
        second value is None and each step advances the window by one.
        """

    def sample_series(
        self,
        batch_size: int,
        beta: float = 0.4,
        *,
        sequence_length: int | None = None,
        uniform: bool = False,
    ) -> dict[str, Any]:
        """Draw the same transitions or sequences with observations in ``obs_series``.

        Each array has shape (B, window + next_offset, *entry) for transitions, or
        (B, window + K, *entry) for K steps. Compressed images store single (H, W, C)
        frames. Clamp sequence window starts to the number of filled steps per row to
        repeat the final observation. Other fields match `sample` or `sample_sequences`.
        """

    def update_priorities(self, indexes: ArrayLike, priorities: ArrayLike) -> None:
        """Set the priorities of sampled transitions.

        Transitions that were overwritten since they were sampled are skipped. ``indexes`` must
        still be uint64, which ``jax.device_put`` narrows by default.
        """

    @overload
    def prefetch(
        self,
        batch_size: int,
        *,
        sequence_length: int | None = None,
        beta: float = 0.4,
        uniform: bool = False,
        depth: int = 2,
        transform: None = None,
    ) -> Prefetcher[dict[str, Any]]: ...
    @overload
    def prefetch(
        self,
        batch_size: int,
        *,
        sequence_length: int | None = None,
        beta: float = 0.4,
        uniform: bool = False,
        depth: int = 2,
        transform: Callable[[dict[str, Any]], _T],
    ) -> Prefetcher[_T]:
        """Draw batches in a background thread, up to ``depth`` ahead of their use.

        Batches are those of `sample`, or of `sample_sequences` if ``sequence_length`` is given.
        They show the buffer, its priorities included, as of when they were drawn. As the thread
        draws in between the calls of others, runs with the same seed may differ.

        Args:
            depth: Batches drawn ahead at most, the one in progress included.
            transform: Called in the thread with every batch, and its result is what the iterator
                returns, e.g. ``jax.device_put``. Leave out ``indexes`` when the batch moves to a
                device, as `update_priorities` needs them.
        """

    @overload
    def prefetch_series(
        self,
        batch_size: int,
        *,
        sequence_length: int | None = None,
        beta: float = 0.4,
        uniform: bool = False,
        depth: int = 2,
        transform: None = None,
    ) -> Prefetcher[dict[str, Any]]: ...
    @overload
    def prefetch_series(
        self,
        batch_size: int,
        *,
        sequence_length: int | None = None,
        beta: float = 0.4,
        uniform: bool = False,
        depth: int = 2,
        transform: Callable[[dict[str, Any]], _T],
    ) -> Prefetcher[_T]:
        """Prefetch `sample_series` batches with the queue and transform behavior of `prefetch`."""

@final
class Prefetcher(Generic[_T_co]):
    """An endless iterator created by `ReplayBuffer.prefetch` or `ReplayBuffer.prefetch_series`.

    Use it in a ``with`` statement or `close` it, which ends its thread. If drawing a batch or its
    ``transform`` fails, the exception is raised after the batches before it, and the iterator ends.
    """

    def __class_getitem__(cls, key: Any) -> GenericAlias: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> _T_co: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None: ...
    def close(self) -> None:
        """End the thread, drop the batches drawn ahead, and wait for a running ``transform``."""
