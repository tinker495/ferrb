# Engineering rules

These rules apply to everyone who changes this repository, people and coding agents alike. [docs/architecture.md](docs/architecture.md) explains the design and the invariants behind them.

## Package purity

- `crates/ferrb-core` contains no Python, PyO3 or NumPy dependency and stays `#![forbid(unsafe_code)]`. It exchanges data as byte slices.
- `crates/ferrb-py` alone knows NumPy arrays, dicts, reference counts and the GIL. Every `unsafe` block there carries a `SAFETY` comment.
- `cargo test` and `cargo bench` on the core run without Python.

## Boundaries and invariants

- Validate and normalize input once, at the Python boundary. Report violations as `ValueError`, `TypeError` or `IndexError`, with a message that names the argument.
- The core receives validated, strongly typed input. A broken internal invariant must fail immediately. Do not hide it behind a fallback.
- The six [invariants](docs/architecture.md#invariants) hold for every change.
- Remove dead code and superseded paths in the change that makes them obsolete. Do not keep compatibility shims for other libraries.

## Hot paths

`add`, `sample` and `update_priorities` run at every training step.

- **Allocation:** do not add repeated heap allocations. Preallocate columns, reuse scratch buffers, and take output arrays from `BatchPool`, which reuses one only when its `Py_REFCNT` is 1.
- **GIL:** release it only where the work outweighs the handover, which is from 64 rows on or when frame stacks are rebuilt. Never acquire or release it while holding a shard lock.
- **Threads:** use `rayon` only for batches of at least 512 rows or rebuilt frame stacks, and only when every task has about 1 MiB or more to copy.
- **Trees:** keep nodes aligned to 64 bytes and priorities in `f64`. Recompute parents from their children; never propagate differences.
- **Determinism:** the same seed and calls from one thread give the same batches, however many threads gather them.

## Performance claims

- Support every performance claim with a measurement from before and after the change, under the same conditions.
- Fix the number of workers, the fill level and the pass criterion before measuring.
- Report mean **and** median, along with the hardware, the versions and the command.
- Measure memory as the resident size of a fresh process after filling the buffer.
- Report results that did not improve or got worse, too.

## Tests

### Test protection

Existing tests, their expected values and the benchmark limits define what `ferrb` promises. To make a change pass, do **not**:

- weaken, delete, skip or `xfail` an existing invariant or contract test;
- relax a tolerance, or change an expected value or golden baseline;
- detect tests or hardcode results for their inputs;
- disable a check in CI.

If an existing test contradicts the intended behavior, leave it unchanged and raise the conflict in the pull request. A maintainer decides.

New unit, property and contract tests are welcome together with the feature or fix they cover. Give each a comment or docstring that names its author and explains the context: which behavior it protects, and why it was added. They are subject to review like any other code.

### When a test fails

Look for the defect in the implementation first. Do not add defensive code whose only purpose is to satisfy a test.

## Code review

- Write review comments and findings in English.
- Order findings by severity, and state the concrete cost or failure behind each.
- Prefer deep modules: narrow interfaces over substantial implementations. Judge a change by how much a maintainer must know to work with the result, not by its number of lines.
- When a change reveals a structural problem, propose the structural fix, even if it reaches beyond the diff.
- Reject speculative generality: interfaces without a second use, options nobody sets, wrappers that only delegate.
- Reject unrequested implementations of the [non-goals](docs/architecture.md#non-goals-for-v01). Keep the interfaces listed there intact.
- Leave formatting and lint to CI.

## Documentation

- Code, comments, commit messages and canonical documents are in English.
- `docs/ko/` holds Korean companions. When a canonical document changes, update its companion in the same pull request. If they differ, the English one applies.

## Commands

Run them from the repository root. The minimum supported Rust version is 1.93. `uv run` rebuilds the extension module whenever a Rust source changes.

| Purpose | Command |
| --- | --- |
| Rust tests | `cargo test --workspace --release` |
| Rust lints | `cargo clippy --workspace --all-targets -- -D warnings` |
| Rust format | `cargo fmt --all` |
| Python tests | `uv run pytest` |
| Python lint | `uv run ruff check .` |
| Python format | `uv run ruff format .` |
| Python types | `uv run mypy` |
| Stubs against the module | `uv run python -m mypy.stubtest ferrb` |
| Core microbenchmarks | `cargo bench -p ferrb-core` |
| Performance gates, on an idle machine | `uv run --group bench python -m benchmarks` |
| Release wheel | `uv run maturin build --release` |

To install a working copy into another virtual environment, use `uv pip`:

```bash
uv pip install --python /path/to/.venv -e .
```

`uv run maturin develop` ignores `VIRTUAL_ENV` and installs into this repository's environment. Calling `maturin develop` directly also installs the `dev` dependency group into the target environment.
