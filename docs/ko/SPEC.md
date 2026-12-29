> 영문 정본: [docs/architecture.md](../architecture.md) — 내용이 다를 경우 영문 문서를 기준으로 합니다.

# `ferrb` 구현 명세서

> 1–7절은 v0.1을 구현할 때의 명세다. v0.2에서 달라진 내용은 [8절](#8-v02-변경-사항)에 있으며, 앞 절과 다르면 8절을 따른다.

## 1. 프로젝트 정의 및 저장소 규칙

* **패키지 / 저장소명:** `ferrb` (Python import: `ferrb`, Rust workspace crates: `ferrb-core`, `ferrb-py`)
* **목표 범위:**
* **Phase 1 (즉시 구현):** `tinker495/cpprb` 및 `jax-baseline`(`jaxbl`) CPU 리플레이 4종(`cpprb_buffers`, `frame_buffers`, `transition_buffers`, `APE-X` 멀티프로세스 버퍼)을 단일 초고속 Rust 엔진으로 완전 대체.
* **Phase 2 (훅만 유지, 비구현):** 로보틱스(Action Chunking, HER, LeRobot v3.0 Arrow/Lance, `VideoClipRef`), 초대규모(DLPack 1.0, CUDA Pinned Prefetch, `mmap`/`io_uring`), 최신 이론(O2O Ensemble, Stratified, Fresh-Anchored, Staleness, RateLimiter).


* **툴체인 및 빌드:**
* Rust Edition 2024 (`rustc 1.93+`), `maturin` (`pyproject.toml` build-backend), `pyo3` (`extension-module`, `abi3-py311`), `numpy` (`rust-numpy`, NumPy 2.x 호환), `rayon`, `parking_lot`, `rand_xoshiro`.


* **절대 경계 규칙 (Package Purity):**
* `crates/ferrb-core`에는 `pyo3`, `numpy`, Python 관련 의존성이 단 한 줄도 들어가면 안 된다.
* 모든 `cargo test`와 `criterion` 벤치마크는 Python/GIL 없이 순수 Rust로 실행 가능해야 한다.



```text
ferrb/
├── Cargo.toml                     # Workspace root (members = ["crates/ferrb-core", "crates/ferrb-py"])
├── pyproject.toml                 # maturin, abi3-py311, python-source = "python"
├── SPEC.md                        # 본 명세서
├── crates/
│   ├── ferrb-core/                # Pure Rust core (ZERO pyo3/numpy deps)
│   │   ├── Cargo.toml
│   │   ├── benches/               # criterion microbenchmarks
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── schema.rs          # DType, ColumnSpec, WindowSpec, PadPolicy, StorageMode
│   │       ├── rng.rs             # Deterministic Xoshiro256++ + per-shard seed split
│   │       ├── storage/
│   │       │   ├── mod.rs         # trait ColumnStore
│   │       │   └── memory.rs      # 64B-aligned SoA Vec storage
│   │       ├── tree/
│   │       │   ├── mod.rs         # trait PriorityTree
│   │       │   └── tree8.rs       # 64B-aligned 8-ary f64 SumTree8 + MinTree8
│   │       ├── ring.rs            # WorkerRing, SlotMeta(32B), Deferred N-step, worker_tip_obs
│   │       ├── window.rs          # 1-step, N-step, FrameStack, SPR/BBF (K+1) gather engine
│   │       ├── shard.rs           # Shard (RwLock), ShardSummary, multi-worker ownership
│   │       └── router.rs          # trait ShardRouter (UniformRouter, PrioritizedRouter)
│   └── ferrb-py/                  # PyO3 binding crate
│       ├── Cargo.toml
│       └── src/
│           ├── lib.rs             # PyModule entrypoint
│           ├── pool.rs            # CPython refcnt == 1 BatchPool
│           └── bindings.rs        # Python classes & GIL release dispatch
├── python/ferrb/
│   ├── __init__.py
│   └── __init__.pyi               # Complete typing stubs
├── tests/                         # Python integration & invariant tests
└── benchmarks/                    # Python AB benchmark vs cpprb / NumPy

```

---

## 2. `ferrb-core` 데이터 모델 및 아키텍처 명세

### 2.1 Schema & Storage Trait (`schema.rs`, `storage/mod.rs`)

코어는 NumPy/DLPack을 모르고 원시 바이트 슬라이스로만 입출력한다.

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType { U8, I32, I64, F16, BF16, F32, F64 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageMode {
    /// Store obs once; non-boundary next_obs references slot + 1 or worker_tip_obs.
    LinkedRing,
    /// Store explicit next_obs column per slot (for non-contiguous offline dumps).
    ExplicitNext,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadPolicy {
    RepeatFirst, // Gymnasium FrameStack exact compatibility
    Zero,
}

#[derive(Clone, Debug)]
pub struct ColumnSpec {
    pub name: String,
    pub shape: Vec<usize>,       // per-step stored shape (e.g., [376] or [84, 84, 1] when compressed)
    pub dtype: DType,
    pub frame_stack: Option<u8>, // Some(4) -> store 1 frame, reconstruct 4 frames on gather
}

#[derive(Clone, Copy, Debug)]
pub struct WindowSpec {
    pub past_obs: usize,         // 1 (default), 4 (FrameStack), H_obs (Phase 2)
    pub future_steps: usize,     // 1 (default), K (SPR/BBF), H_act (Phase 2)
    pub pad_past: PadPolicy,
    pub mask_future: bool,       // true -> emit `filled` bool mask across episode_id boundary
}

pub trait ColumnStore: Send + Sync {
    fn row_bytes(&self) -> usize;
    fn capacity(&self) -> usize;
    fn write_row(&mut self, slot: usize, src: &[u8]);
    fn read_row(&self, slot: usize) -> &[u8];
    fn gather_rows(&self, slots: &[u32], dst: &mut [u8]);
}

```

### 2.2 `SlotMeta` 및 Deferred N-step 캐시 (`ring.rs`)

슬롯당 정확히 32바이트(`assert_eq!(std::mem::size_of::<SlotMeta>(), 32)`). Phase 1 불변식과 Phase 2 메타데이터를 모두 수용한다.

```rust
pub const TARGET_BOUNDARY: u32 = u32::MAX;       // Read next_obs from boundary_next[slot]
pub const TARGET_WORKER_TIP: u32 = u32::MAX - 1; // n_step == 1 newest step: read worker_tip_obs

pub const FLAG_READY: u8 = 1 << 0;
pub const FLAG_TERMINATED: u8 = 1 << 1;
pub const FLAG_TRUNCATED: u8 = 1 << 2;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct SlotMeta {
    pub abs_step: u64,     // Monotonic per-worker step counter
    pub episode_id: u64,   // Increments on terminated | truncated (RL boundary)
    pub birth_step: u32,   // Global insertion counter / policy_version (Phase 2 staleness)
    pub target_slot: u32,  // Cached N-step target slot, TARGET_BOUNDARY, or TARGET_WORKER_TIP
    pub nstep_reward: f32, // Cached discounted sum_{k=0}^{m-1} gamma^k * r_{t+k}
    pub nstep_done: u8,    // 1 iff ended by terminated (truncated -> 0)
    pub stack_depth: u8,   // Valid contiguous visual frames in [1..=n_frames] (decoupled from episode_id)
    pub flags: u8,         // FLAG_READY | FLAG_TERMINATED | FLAG_TRUNCATED
    pub _pad: u8,
}

```

### 2.3 64B Cache-Line Aligned 8-ary `f64` Tree (`tree/tree8.rs`)

* **구조:** `#[repr(align(64))] struct Node8([f64; 8]);` 기반 `SumTree8` + `MinTree8`.
* **업데이트 규칙:** delta 전파 금지. 리프 변경 후 루트까지 각 부모 노드에서 8개 자식을 직접 합산(`sum`)·최소화(`min`)해 재계산한다.
* **비활성 슬롯 값:** `SumTree8`은 `0.0`, `MinTree8`은 `f64::INFINITY`로 기록해 전역 `min_priority` 오염을 차단한다.
* **빈 리프 방지 가드:** `sample_prefix(query)` 하향 탐색 시 각 레벨에서 마지막 양수 자식(`last_nonzero`)을 추적하고, 누적합 비교 시 부동소수점 반올림 오차로 `priority == 0.0` 리프에 착지하지 않도록 가드한다.
* **IS Weight 정규화:** 기본값은 전역 `MinTree8` 기반 `(min_p / p_i).powf(beta)` (샤드 간 최솟값 `min_s(shard.min_priority)` 사용). 옵션으로 `batch_max` 정규화 모드도 제공한다.

### 2.4 `Shard` & `ShardRouter` (`shard.rs`, `router.rs`)

* 전체 `worker_size`를 `num_shards`개 샤드로 분할(단일 워커면 1개, APE-X 다중 워커면 기본 `min(worker_size, 16)` 또는 설정 가능).
* 각 `Shard`는 자체 `parking_lot::RwLock`, 소유 워커들의 `WorkerRing`, 로컬 `SumTree8`/`MinTree8`을 갖는다.
* 샤드 커밋 시 상위 `ShardSummary`(`total_priority: f64`, `min_priority: f64`, `ready_count: usize`)를 갱신한다.
* `ShardRouter::allocate_counts(summaries, batch_size, rng)`가 샤드별 추출 개수 벡터를 분배한 뒤, `rayon`으로 각 샤드의 `read` 락을 병렬 획득해 gather한다.
* **시드 결정론:** 단일 스레드 호출 경로에서는 마스터 `Xoshiro256++`에서 샤드별 서브시드를 결정론적으로 분할해 `par_iter`에 넘겨, 멀티코어 gather에서도 동일 시드 → 비트 단위 동일 배치를 보장한다.

---

## 3. 반드시 구현·검증해야 할 6대 RL 불변식

1. **`terminated` vs `truncated` 엄격 분리**
* `terminated == true`: N-step 누적 즉시 종료, `nstep_done = 1` (부트스트랩 차단), 실제 `next_obs`를 `boundary_next[slot]`에 저장.
* `truncated == true`: N-step 누적은 경계에서 끊지만 `nstep_done = 0` (부트스트랩 허용), 실제 `next_obs`(autoreset 직전 관측)를 `boundary_next[slot]`에 저장.


2. **Vector Autoreset Dummy 행 제외 (`store_mask`)**
* `store_mask[w] == false`인 워커는 해당 스텝에서 버퍼 기록·카운터 증가·N-step 상태 갱신을 전혀 수행하지 않는다.


3. **Per-Worker Contiguous Ring 격리**
* 워커 `w`는 `[w * worker_cap .. (w + 1) * worker_cap]` 슬롯만 점유한다. N-step, FrameStack, Sequence 윈도우는 절대 워커 경계를 넘지 않는다.


4. **Deferred N-step 활성화 & $O(1)$ Wrap-Around 무효화**
* **활성화:** `n_step == 1`이면 기록 즉시 `FLAG_READY` 활성화(`target_slot = TARGET_WORKER_TIP` 또는 `TARGET_BOUNDARY`). `n_step`이 1 초과이면 미확정 큐에 대기하다가 `n_step` 스텝이 채워지거나 `terminated | truncated`로 에피소드가 조기 종료되는 시점에 남은 tail 전체의 `nstep_reward`, `nstep_done`, `target_slot`을 확정하고 `max_priority`(또는 전달된 초기 `priority`)로 일괄 활성화한다.
* **`worker_tip_obs` 정합성:** 비경계 스텝 `t` 이후 다음 스텝 `t+1`이 들어올 때 이전 `worker_tip_obs`와 `obs_{t+1}`이 일치하면 이전 슬롯의 `target_slot`을 `slot_{t+1}`로 연결한다. 불일치하면(명시적 종료 신호 없는 외부 리셋) `worker_tip_obs`를 `boundary_next[prev_slot]`로 승격하고 `target_slot = TARGET_BOUNDARY`로 유지한다.
* **Wrap-Around $O(1)$ 무효화:** `abs_t`가 `old_abs = abs_t - worker_cap` 슬롯을 덮어쓸 때, ① `old_abs` 자신(및 해당 `boundary_next` 엔트리 정리)과 ② `past_len`이 1 초과일 경우 과거 프레임 의존이 깨지는 경계 슬롯 `old_abs + past_len - 1`의 `FLAG_READY`를 해제하고 트리에서 `0.0` / `f64::INFINITY`로 무효화한다. (Sequence 모드에서 `future_steps = K`인 경우 `K` 스텝 미확정 꼬리 규칙도 동일하게 적용.)


5. **Atari FrameStack 압축 & EnvPool Episodic-Life 연속성**
* 3D 이미지 `(H, W, C * n_frames)` 입력 시 최신 1프레임 `(H, W, C)`만 링에 저장하고 `sample()` 시 `n_frames` 스택을 재구성한다.
* `terminated | truncated` 직후 새 관측의 과거 프레임 부분이 이전 경계 `next_obs`와 일치하면(EnvPool episodic-life), `episode_id`는 증가시키되 `stack_depth`는 리셋하지 않고 이어간다.
* 새 에피소드 시작부(`stack_depth`가 `n_frames` 미만)는 첫 프레임을 앞쪽에 반복 패딩(`PadPolicy::RepeatFirst`)해 Gymnasium `FrameStack`과 비트 단위 일치시킨다.


6. **PER `f64` 정밀도 & 초기 우선순위 정책**
* 100만 회 업데이트 후 `root_sum`과 리프 합계의 오차는 `1e-9` 미만이어야 한다.
* `add` 시 `priorities=None`이면 현재 `max_priority`로 삽입하고(초기값 `1.0`), 명시적 `priorities`가 주어지면 `(abs(p) + eps).powf(alpha)`를 적용한다.



---

## 4. Python 바인딩 및 API 계약 (`ferrb-py`)

### 4.1 노출 클래스 및 메서드 계약 (`jaxbl` `ReplayProtocol` 1:1 호환)

다음 5개 클래스를 `ferrb` 최상위 모듈에서 export 한다.

* `ReplayBuffer`
* `PrioritizedReplayBuffer`
* `SequenceReplayBuffer`
* `PrioritizedSequenceReplayBuffer`
* `ConcurrentPrioritizedReplayBuffer` (APE-X 스레드 안전 핸들, `add_worker(worker_id, ...)` 추가 제공)

**공통 생성자 파라미터:**

```python
class PrioritizedReplayBuffer:
    def __init__(
        self,
        capacity: int,
        observation_space: dict[str, tuple[int, ...]],   # {"unified_obs": (376,)} or {"actor_obs": ..., "critic_obs": ...}
        action_shape: tuple[int, ...],
        *,
        observation_dtypes: dict[str, str] | None = None, # default: ndim >= 3 -> "uint8", else "float32"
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
    ) -> None: ...

```

**핵심 메서드:**

* `__len__(self) -> int` (현재 샘플링 가능한 ready 슬롯 총수)
* `add(self, obs_t, action, reward, nxtobs_t, terminated, truncated=False, store_mask=None, priorities=None) -> None`
* `sample(self, batch_size: int, beta: float = 0.4) -> dict[str, Any]`
* `update_priorities(self, indexes: np.ndarray, priorities: np.ndarray) -> None` (PER 계열)
* `ConcurrentPrioritizedReplayBuffer` 추가 메서드: `add_worker(self, worker_id: int, ...)`

### 4.2 반환 배치 포맷 계약

| 모드 | 키 | Dtype | Shape |
| --- | --- | --- | --- |
| **Standard / N-step** | `"obses"` | `dict[str, ndarray]` (스키마 dtype) | `(B, *obs_shape)` |
|  | `"actions"` | `float32` (또는 `action_dtype`) | `(B, *action_shape)` |
|  | `"rewards"` | `float32` | `(B, 1)` |
|  | `"nxtobses"` | `dict[str, ndarray]` (스키마 dtype) | `(B, *obs_shape)` |
|  | `"terminateds"` | `float32` (`0.0` 또는 `1.0`, `truncated` 제외) | `(B, 1)` |
| **Sequence (SPR/BBF, depth `K`)** | `"obses"` | `dict[str, ndarray]` | `(B, K + 1, *obs_shape)` |
|  | `"actions"` | `float32` (또는 `action_dtype`) | `(B, K, *action_shape)` |
|  | `"rewards"` | `float32` | `(B, K)` |
|  | `"terminateds"` | `bool` | `(B, K)` |
|  | `"filled"` | `bool` | `(B, K)` |
| **PER 추가 키 (공통)** | `"weights"` | `float32` | `(B,)` |
|  | `"indexes"` | `uint64` (샤드·슬롯 인코딩) | `(B,)` |

### 4.3 FFI · GIL · 메모리 풀 규칙 (`pool.rs`, `bindings.rs`)

* **조건부 GIL 해제:** 단건 `add()`에서는 `py.allow_threads`를 호출하지 않는다(GIL 해제/재획득 오버헤드 회피). 배치 `add`(64개 이상) 또는 `sample()`에서 `batch_size`가 64 이상이거나 이미지 gather일 때만 `allow_threads` 진입.
* **조건부 `rayon` 병렬화:** `batch_size`가 512 이상이거나 이미지 FrameStack gather일 때만 `rayon` 활성화. 소배치(256 이하)는 싱글 스레드 실행.
* **Key Interning Fast-Path:** 생성자에서 `observation_space` 키를 `Py<PyString>`으로 interning해 `add()`/`sample()` 시 Python dict 조회 비용 최소화.
* **`BatchPool` (`refcnt == 1` 재사용):** `reuse_pool=True`일 때 직전 할당한 출력 `PyArray`의 CPython `Py_REFCNT == 1`이면 재할당 없이 직접 덮어쓰기(49 MB `mmap` page-fault 회피). `refcnt`가 1 초과면 새 배열 할당.

---

## 5. 작업 분해 (실행 순서)

각 Task는 독립 커밋 + 테스트 통과를 완료 조건으로 삼아 순차 진행한다.

| 순서 | Task | 핵심 산출물 | 단위 검증 |
| --- | --- | --- | --- |
| **Task 0** | **Repo & Workspace 부트스트랩** | `Cargo.toml`, `pyproject.toml`, `crates/ferrb-core`, `crates/ferrb-py`, `python/ferrb`, `CLAUDE.md` | `cargo check --workspace`, `maturin develop` 빈 모듈 import 성공 |
| **Task 1** | **Core 기본 프리미티브** | `schema.rs`, `rng.rs`, `storage/memory.rs`, `tree/tree8.rs` | `SumTree8`/`MinTree8` 100만 회 업데이트 드리프트, 빈 리프 0건, 64B align assert, `criterion` 벤치 |
| **Task 2** | **WorkerRing & Deferred N-step** | `ring.rs` (`SlotMeta` 32B, `worker_tip_obs`, `boundary_next`, $O(1)$ wrap-around 무효화, `store_mask`) | `terminated` vs `truncated`, N-step tail 확정, 외부 리셋 승격, wrap-around 후 무효 슬롯 샘플링 0건 `cargo test` |
| **Task 3** | **Window Gather 엔진** | `window.rs` (1-step, N-step, FrameStack 압축 + EnvPool episodic-life, SPR/BBF `(K+1)` 시퀀스 + `filled`) | 비압축 참조 구현과 비트 단위 일치 테스트, episodic-life 연속성 테스트 |
| **Task 4** | **Shard, Router & 동시성** | `shard.rs`, `router.rs`, `ConcurrentPrioritizedReplayBuffer` 코어 | 8 Actor 스레드 + 1 Learner 스레드 스트레스 테스트(데이터 레이스·패닉·데드락 0건), 단일 스레드 시드 결정론 검증 |
| **Task 5** | **PyO3 바인딩 & `BatchPool`** | `pool.rs`, `bindings.rs`, `lib.rs`, `__init__.pyi`, `maturin` `abi3-py311` wheel 빌드 | Python `pytest`로 5개 클래스 API 계약·shape/dtype·`refcnt == 1` 풀 안전성·`reuse_pool=False` 비교 검증 |
| **Task 6** | **벤치마크 & `jaxbl` 통합** | `benchmarks/` AB 스위트, `jax-baseline` 어댑터 교체 + `cpprb` 제거 + Sebulba APE-X 6종 전환 | 아래 Section 6 완료 게이트 전항목 통과 |

---

## 6. 완료 게이트 (Acceptance Criteria)

### 6.1 정확성 게이트

* `cargo test --workspace --release` 전체 통과 (6대 RL 불변식 + 멀티스레드 스트레스 테스트 포함).
* `SumTree8` 100만 회 랜덤 업데이트 후 `abs(root - leaves.sum())`이 `1e-9` 미만, 빈 리프(`priority == 0.0`) 샘플링 0건.
* Atari `84x84x4 uint8` FrameStack 압축 모드와 비압축 모드의 샘플 결과가 시작부 패딩·episodic-life·wrap-around 포함 비트 단위 100% 일치.
* `jax.device_put(batch)` 직후 다음 `sample()` 호출 시 `BatchPool` `refcnt` 동작과 데이터 오염 없음을 `--strict_transfers` 환경에서 검증.

### 6.2 성능 게이트 (동일 로컬 CPU, `Humanoid-v4` `obs=376`, `act=17`, `cap=1M`, 50k 적재 기준)

| 항목 | 기존 `tinker495/cpprb` | `ferrb` 목표치 |
| --- | --- | --- |
| `add()` 1-step (Uniform / PER+Nstep) | 22.1 μs / 172.4 μs | **2 μs 미만** (배치 워커당 **0.5 μs 미만**) |
| `sample(512)` + `update_priorities` (PER) | 0.629 ms | **0.3 ms 미만** |
| `sample(16384)` + `update_priorities` (Bulk PER) | 13.897 ms | **5~7 ms 미만** |
| Atari `84x84x4 uint8` (`cap=1M`, `n_step=3`, PER) RSS | ~35 GB (비압축) | **7 GB 이하** |

### 6.3 `jaxbl` 통합 및 배포 게이트

* `jax-baseline/pyproject.toml`에서 `tinker495/cpprb` Git 의존성 완전 제거 (`IMPALA`도 Sebulba로 전환하고 Ray 의존성도 함께 제거).
* `dpg` (`SAC`, `TD7`, `FlashSAC`), `qnet` (`DQN`, `C51`, `SPR`, `BBF`), Sebulba 재설계 `apex-qnet` (`APE_X_DQN`, `APE_X_C51`, `APE_X_QRDQN`), `apex-dpg` (`APE_X_DDPG`, `APE_X_TD3`) 전부 `--strict_transfers` 스모크 통과 및 `APE_X_DQN`/`APE_X_QRDQN` IS weight 적용 복원.
* `maturin build --release`로 `abi3-py311` wheel 생성 후 격리된 venv에서 `pip install` 및 import 성공.

---

## 7. Phase 2 백로그 (Phase 1에서 구현 금지 · 인터페이스 훅만 보존)

Phase 1 코딩 중 아래 항목을 미리 구현하지 말되, 위에서 정의한 `ColumnStore`, `WindowSpec`, `SlotMeta.birth_step`, `ShardRouter` 인터페이스를 깨뜨리지 않도록 유지한다.

1. **Zero-Copy & GPU 파이프라인:** `DLPack 1.0` 출력 (`PyTorch`/`JAX` 무복사), CUDA Pinned Host Memory `BatchPool`, 백그라운드 스레드 Double-Buffered Prefetcher. (뒤의 두 항목은 v0.2에서 구현했다. DLPack 출력은 여전히 구현하지 않는다.)
2. **로보틱스 데이터 & 인덱싱:** `WindowSpec` 기반 Action Chunking `(H_obs, H_act)` + `action_is_pad` 마스크, HER/Contrastive 기하분포 미래 시점 `t+k` 샘플링, `Arrow/Lance` Read-only `ColumnStore`(LeRobot v3.0 직결), `VideoClipRef` 지연 디코더.
3. **초대규모 스토리지:** `MmapColumn` + Linux `io_uring` 비동기 랜덤 I/O 백엔드.
4. **최신 리플레이 이론:** `O2OEnsembleRouter`(Offline Read-only + Online Ring 혼합), `StratifiedRouter`(분위수 버킷), `FreshAnchoredRouter`, `StalenessEvictor`(Age Decay / Hard Eviction), `RateLimiter`(UTD 백프레셔).

---

## 8. v0.2 변경 사항

### 8.1 단일 `ReplayBuffer` (4.1절 대체)

`ferrb`는 `ReplayBuffer`와 `Prefetcher`만 export 한다. 나머지 네 클래스는 제거했고, 기능은 모두 `ReplayBuffer`의 인자와 메서드로 옮겼다.

* **우선순위:** `alpha: float | None = None`. `None`이면 트리를 만들지 않고, `eps`·`is_weight_mode`·`priorities`·`update_priorities()`는 `ValueError`를 낸다. `0.0` 이상이면 PER로 동작한다.
* **메서드:** `add`, `add_worker`, `sample`, `sample_sequences(batch_size, length, beta=0.4)`, `update_priorities`, `prefetch`.
* **균등 추출:** `uniform=True`는 PER 버퍼에서도 우선순위를 무시하고 뽑으며, 배치에 `weights`와 `indexes`를 넣지 않는다. 우선순위로 뽑고 가중치만 1로 만드는 `beta=0.0`과는 다르다.
* **인덱스:** `update_priorities`는 `uint64` 인덱스만 받고, 다른 dtype에는 `TypeError`를 낸다.

### 8.2 전이와 시퀀스의 공존 (2.1절, 3절 4항 대체)

* 스텝별 보상을 `float32` 컬럼에 따로 저장한다(100만 스텝당 4 MB). 따라서 `n_step > 1`인 버퍼에서도 시퀀스를 뽑을 수 있다. `SlotMeta`는 32바이트를 유지한다.
* 슬롯은 `horizon`개 스텝이 확보되거나 에피소드가 먼저 끝나면 활성화된다. `horizon`의 기본값은 `n_step`이고, 그보다 작을 수 없다.
* 시퀀스 길이는 `sample_sequences`를 호출할 때 정한다. `horizon`보다 긴 시퀀스가 worker의 최신 스텝을 넘어가면 그 뒤는 `filled=False`로 표시하고 마지막 스텝을 반복한다. `horizon=K`로 두면 v0.1의 시퀀스 버퍼와 똑같이 동작한다.
* `WindowSpec`에는 `past_obs`와 `pad_past`만 남는다. `future_steps`와 `mask_future`는 제거했다.

### 8.3 배치 메모리와 `Prefetcher` (4.3절 보충)

* **정렬:** 배치의 모든 배열은 64바이트 경계에서 시작한다. 단, `allocator`를 쓰면 할당기가 정한다.
* **`pool_memory="pinned"`:** `libcudart`를 실행 중에 `dlopen`으로 찾아 `cudaHostAlloc`으로 할당한다. 실패하면 대체 동작 없이 `RuntimeError`를 낸다. 빌드할 때는 링크하지 않는다.
* **`allocator`:** 사용자 함수가 배열을 할당한다. shape, dtype, 연속성, 쓰기 가능 여부, 메모리 겹침을 검사하며, `pool_memory="pinned"`와 함께 쓸 수 없다.
* **`BatchPool`:** 배치 크기, 시퀀스 길이, 가중치 유무의 조합마다 배열을 따로 두고, 최근에 쓴 8가지 조합만 보관한다.
* **`Prefetcher`:** 백그라운드 스레드가 최대 `depth`개의 배치를 미리 뽑아 `transform`까지 적용한다. 전용 풀은 출력마다 배열을 `depth + 2`개 둔다. 소비자가 쓰는 배치와 직전 배치까지 고려한 개수다.

## 9. 관측 시계열 API

* `series_spec(*, sequence_length=None)`은 관측 키마다 `(window, next_offset)`을 반환한다. 버퍼가 비어 있어도 조회할 수 있고 난수 상태를 바꾸지 않는다.
* `sample_series(batch_size, beta=0.4, *, sequence_length=None, uniform=False)`는 `obs_series`, `actions`, `rewards`, `terminateds`를 반환한다. 시퀀스에는 `filled`가 추가되고, 우선순위로 뽑은 배치에만 `weights`와 `indexes`가 추가된다.
* `prefetch_series(batch_size, *, sequence_length=None, beta=0.4, uniform=False, depth=2, transform=None)`은 같은 배치를 별도 스레드에서 뽑는다. 큐와 오류 처리 방식은 8.3절을 따른다.

[관측별 배열 모양](README.md#관측-시계열)은 코어의 `SeriesSpec`이 결정한다. 벡터와 비압축 관측은 창 크기가 1이고 압축 이미지는 `F = n_frames`다. 전이에서는 `linked_ring`의 1스텝 전이만 겹치는 프레임을 공유한다. 그 외에는 에피소드가 일찍 끝나도 두 창을 나란히 배치한다. `explicit_next`도 압축 시 프레임 연속성을 검사하며 다음 관측의 최신 프레임을 따로 저장한다.

`sequence_length=K`(K ≥ 1)인 시퀀스는 초기 창에 프레임 K개를 이어 붙인다. 마지막 관측 뒤에는 마지막 프레임을 반복한다. 행마다 `filled`의 합까지 창을 옮기고 이후에는 마지막 유효 창을 사용한다.

같은 시드와 호출 순서에서 같은 슬롯이 뽑히도록 두 형식 모두 기존 스택 기준으로 난수 청크를 나눈다. `sample_series`는 배치가 64행 이상이거나 관측 열의 실제 출력 크기 합계가 256 KiB 이상이면 GIL을 해제한다. `prefetch`와 `prefetch_series`는 코어에서 배치를 뽑는 동안 항상 GIL을 해제한다.

시계열을 뽑거나 프레임 스택을 복원할 때는 관측 출력이 2 MiB 이상이면 행 수와 관계없이 `rayon`을 사용할 수 있다. 그 외에는 512행 이상이어야 한다. 각 작업에 관측 출력이 최소 1 MiB씩 돌아가도록 작업 수를 정한다. 메모리 풀은 관측 형식, 시퀀스 길이, 가중치 유무를 키로 구분하고 재사용 전에 배치 크기를 확인한다.
