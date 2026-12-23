"""Resident memory of an Atari buffer that has been filled to its last slot.

``python -m benchmarks.memory <library> <capacity>`` fills one buffer and prints a `Footprint` as
JSON. `measure` runs that in a fresh process, whose memory holds nothing else.
"""

import json
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import psutil

from benchmarks.buffers import N_STEP, OBSERVATION, Buffer, Layout, Library, Step, make_buffer

CAPACITY = 1_000_000
CPPRB_CAPACITY = 100_000
"""cpprb needs 35 GB for a million steps, so it is measured on a tenth of them."""
LIMIT_GIB = 7.0
GIB = 2**30
RAW_FRAMES = CAPACITY * 84 * 84
"""Bytes in one 84x84 frame per step."""


@dataclass(frozen=True)
class Footprint:
    process: int
    """Bytes of the whole process in RAM or swap: interpreter, NumPy, both libraries, buffer."""
    buffer: int
    """Its growth since before the buffer was made."""
    steps: int
    episodes: int


def footprint() -> int:
    memory = psutil.Process().memory_full_info()
    return int(memory.rss + memory.swap)


def atari_steps() -> Iterator[Step]:
    """Random 84x84 frames in stacks of 4, in episodes of 500 to 2000 steps.

    The frames are numbered: each starts with its number, which is also the action that follows it.
    The four stacked bytes of a pixel are handled as one integer, whose highest byte is the newest
    frame. That is what makes a million steps quick to produce.
    """
    rng = np.random.default_rng(0)
    number = 0

    def next_frame() -> np.ndarray:
        nonlocal number
        frame = np.frombuffer(rng.bytes(84 * 84), np.uint8).reshape(84, 84).astype("<u4")
        frame[0, :4] = np.frombuffer(number.to_bytes(4, "little"), np.uint8)
        number += 1
        return frame

    def observation(pixels: np.ndarray) -> dict[str, np.ndarray]:
        return {OBSERVATION: pixels.view(np.uint8).reshape(84, 84, 4)}

    while True:
        length = int(rng.integers(500, 2001))
        pixels = next_frame() * np.uint32(0x01010101)
        for t in range(length):
            action = np.array([number - 1], np.float32)
            successor = (pixels >> 8) | (next_frame() << 24)
            yield Step(
                observation(pixels), action, 1.0, observation(successor), t == length - 1, False
            )
            pixels = successor


def frame_numbers(stacks: np.ndarray) -> np.ndarray:
    """Numbers of the frames in `stacks`, as ``(batch, 4)``."""
    header = np.ascontiguousarray(stacks[:, 0, :4].transpose(0, 2, 1))
    return header.view("<u4")[..., 0].astype(np.int64)


def check_batch(buffer: Buffer) -> None:
    """Fail unless the buffer really holds the frames that went in."""
    batch = buffer.sample(256)
    numbers = frame_numbers(batch["obses"][OBSERVATION])
    ahead = frame_numbers(batch["nxtobses"][OBSERVATION])[:, -1] - numbers[:, -1]
    if not np.array_equal(numbers[:, -1], batch["actions"][:, 0]):
        raise RuntimeError("sampled observations do not belong to their actions")
    if not np.isin(np.diff(numbers), (0, 1)).all():
        raise RuntimeError("sampled frame stacks are not consecutive")
    if not ((ahead >= 1) & (ahead <= N_STEP)).all():
        raise RuntimeError("sampled next observations are not up to 3 steps ahead")


def fill(library: Library, capacity: int) -> Footprint:
    before = footprint()
    layout = Layout(capacity, (84, 84, 4), (1,), prioritized=True, compress=True)
    buffer = make_buffer(library, layout)
    episodes = 0
    for step in islice(atari_steps(), capacity):
        buffer.add(*step)
        episodes += step.terminated
    check_batch(buffer)
    after = footprint()
    return Footprint(after, after - before, capacity, episodes)


def measure(library: Library, capacity: int) -> Footprint:
    """`fill` in a fresh process."""
    result = subprocess.run(
        [sys.executable, "-m", "benchmarks.memory", library, str(capacity)],
        cwd=Path(__file__).parents[1],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return Footprint(**json.loads(result.stdout))


if __name__ == "__main__":
    name, steps = sys.argv[1:]
    libraries: dict[str, Library] = {"ferrb": "ferrb", "cpprb": "cpprb"}
    print(json.dumps(asdict(fill(libraries[name], int(steps)))))
