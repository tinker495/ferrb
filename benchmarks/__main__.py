"""Measure every performance gate of SPEC 6.2 and print whether ferrb meets it.

Run on an idle machine: ``uv run --group bench python -m benchmarks``. The exit code is 1 if a gate
is missed.
"""

import os
import platform
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

from benchmarks import memory, speed

ROW = "{:<30} {:<7} {:>8} {:>8} {:>9} {:>9} {:>14}  {}"


def print_speed(gate: speed.Gate, rows: int, compare: bool) -> bool:
    """Measure and print one row; return whether ferrb is under the limit."""
    timing = gate.measure("ferrb", rows)
    values = [timing.mean / gate.scale, timing.median / gate.scale]
    met = max(values) < gate.limit
    if compare:
        baseline = gate.measure("cpprb", rows)
        values += [baseline.mean / gate.scale, baseline.median / gate.scale]
        status = "PASS" if met else "FAIL"
    else:
        status = "under" if met else "over"
    cells = [f"{value:.3f}" for value in values] + ["-"] * (4 - len(values))
    fill = f"{rows // 1000}k" if rows < speed.CAPACITY else "full"
    print(ROW.format(gate.name, fill, *cells, f"< {gate.limit:g} {gate.unit}", status), flush=True)
    return met


def print_header(title: str) -> None:
    print(f"\n{title}")
    print(ROW.format("", "", "ferrb", "ferrb", "cpprb", "cpprb", "", ""))
    print(ROW.format("operation", "rows", "mean", "median", "mean", "median", "limit", "status"))


def print_memory() -> bool:
    """Measure and print the memory gate; return whether it is met with GB read as GiB."""
    with ThreadPoolExecutor() as pool:
        filling = pool.submit(memory.measure, "ferrb", memory.CAPACITY)
        cpprb = memory.measure("cpprb", memory.CPPRB_CAPACITY)
        ferrb = filling.result()
    predicted = cpprb.buffer * memory.CAPACITY // cpprb.steps
    met = ferrb.process <= memory.LIMIT_GIB * memory.GIB

    def size(count: int) -> str:
        return f"{count / memory.GIB:7.3f} GiB = {count / 1e9:7.3f} GB"

    print("\nGate: resident memory, Atari 84x84x4 uint8, PER, 3-step, compressed, fresh process")
    print(f"  ferrb, whole process           {size(ferrb.process)}  {'PASS' if met else 'FAIL'}")
    print(f"  ferrb, buffer alone            {size(ferrb.buffer)}")
    print(f"  one raw frame per step         {size(memory.RAW_FRAMES)}")
    print(f"  cpprb, extrapolated            {size(predicted)}")
    print(
        f"""
  Limit: {memory.LIMIT_GIB:g} GiB. In decimal GB it could not be met: the raw frames take more.
  ferrb took {ferrb.steps:,} steps in {ferrb.episodes} episodes of 500 to 2000 steps.
  cpprb took {cpprb.steps:,} steps and {size(cpprb.buffer).strip()}, scaled to a million here,
  because it would not fit into 30 GB of RAM."""
    )
    return met


def main() -> int:
    print(
        f"ferrb {version('ferrb')}, cpprb {version('cpprb')}, NumPy {version('numpy')}, "
        f"Python {platform.python_version()}, {os.cpu_count()} CPUs, "
        f"load average {os.getloadavg()[0]:.2f}"
    )
    print_header("Gates: Humanoid-v4, capacity 1M, after 50k rows; mean and median must both pass")
    results = [print_speed(gate, speed.GATE_ROWS, compare=True) for gate in speed.GATES]
    print(
        f"cpprb's add is timed after {speed.CPPRB_ADD_ROWS:,} rows; "
        "its cost does not grow with them."
    )
    print_header("For information, not a gate: the same on a full buffer that wraps around")
    for gate in speed.GATES:
        print_speed(gate, speed.CAPACITY, compare=False)
    results.append(print_memory())
    print(f"\n{sum(results)} of {len(results)} gates met")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
