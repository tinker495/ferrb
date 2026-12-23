# ferrb 작업 지침

`ferrb`는 강화학습용 Rust 리플레이 버퍼다. 요구사항과 완료 게이트의 원본은 [SPEC.md](SPEC.md)이며, 이 문서는 작업할 때 어기기 쉬운 규칙과 명령만 다룬다.

## 경계

- `crates/ferrb-core`에는 Python·PyO3·NumPy 의존성을 넣지 않는다. `#![forbid(unsafe_code)]`를 유지한다.
- NumPy 배열, dict, GIL, refcount는 `crates/ferrb-py`만 안다. 코어는 바이트 슬라이스로만 입출력한다.
- SPEC 7장(Phase 2)은 구현하지 않는다. `ColumnStore`, `WindowSpec`, `SlotMeta.birth_step`, `ShardRouter` 인터페이스만 유지한다.

## 명령

모두 저장소 루트에서 실행한다. `uv run`은 Rust 소스가 바뀌면 확장 모듈을 다시 빌드한다. 최소 지원 버전은 Rust 1.93이며, 린트에는 `rustup component add clippy rustfmt`가 필요하다.

| 목적 | 명령 |
| --- | --- |
| 코어 테스트 (Python 불필요) | `cargo test --workspace --release` |
| 코어 마이크로벤치마크 | `cargo bench -p ferrb-core` |
| 성능 게이트 (SPEC 6.2, cpprb와 비교, 유휴 상태에서 약 1분 30초) | `uv run --group bench python -m benchmarks` |
| Python 계약 테스트 | `uv run pytest` |
| Rust 린트 | `cargo clippy --workspace --all-targets -- -D warnings` |
| Rust 포맷 | `cargo fmt --all` |
| Python 린트·타입 | `uv run ruff check . && uv run mypy` |
| 스텁과 실제 모듈 비교 | `uv run python -m mypy.stubtest ferrb` |
| wheel 빌드 | `uv run maturin build --release` |

다른 가상환경에 editable로 설치할 때는 `uv pip`를 쓴다. `uv run maturin develop`은 `VIRTUAL_ENV`를 무시하고 이 저장소의 환경에 설치하며, `maturin develop`을 직접 실행하면 개발 도구(`dev` 그룹)까지 대상 환경에 들어간다.

```bash
uv pip install --python /path/to/.venv -e .
```

## 코드 규칙

- 코드·주석·커밋 메시지는 영어로, 사용자에게 보이는 문서는 한국어로 쓴다.
- 불변식 위반은 경계에서 `ValueError`·`TypeError`·`IndexError`로 드러낸다. 코어 내부는 검증된 입력만 받는다.
