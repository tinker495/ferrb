# Contributing

Bug reports, fixes and focused improvements are welcome. [AGENTS.md](AGENTS.md) holds the engineering rules for all contributions; this page covers how to get started.

## Setup

You need [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs) 1.93 or later with `clippy` and `rustfmt`.

```bash
git clone https://github.com/tinker495/ferrb
cd ferrb
uv sync --group dev
uv run pytest
```

To run the light checks before every commit, install the hooks:

```bash
uvx pre-commit install
```

## Before you open a pull request

Run what CI runs:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run python -m mypy.stubtest ferrb
uv run pytest
```

## Tests

Existing invariant and contract tests are protected: do not weaken, delete or skip them, and do not relax their tolerances. Add new tests along with new behavior. The full policy is in [AGENTS.md](AGENTS.md#test-protection).

## Pull requests

- Keep each one to a single purpose, and write it in English.
- Describe what happened before, what happens now, and the command that shows it.
- Back performance claims with numbers from `uv run --group bench python -m benchmarks` or `cargo bench -p ferrb-core`, before and after the change.
- Discuss new features in an issue first, above all those listed as [non-goals](docs/architecture.md#non-goals-for-v01).
- Update the companion under `docs/ko/` when you change a canonical document. If you do not write Korean, say so in the pull request.

By contributing, you agree that your work is licensed under the [MIT License](LICENSE).
