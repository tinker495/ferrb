> 영문 정본: [README.md](../../README.md) — 내용이 다를 경우 영문 문서를 기준으로 합니다.

[English](../../README.md) | [한국어](README.md)

# ferrb

`ferrb`는 강화학습용 리플레이 버퍼 엔진이다. Rust로 작성했고 Python에는 NumPy 인터페이스를 제공한다.

- **균등·우선순위 리플레이(PER)**: importance weight와 오차가 누적되지 않는 `f64` 우선순위 트리를 쓴다.
- **n-step 리턴**: 에피소드 끝에서 끊고 `terminated`와 `truncated`를 구분한다.
- **FrameStack 압축**: 스텝마다 프레임 하나만 저장하고, 샘플링할 때 비트 단위로 똑같이 복원한다.
- **시퀀스 리플레이**: SPR·BBF 방식 학습기에 관측 `K + 1`개를 이어서 제공한다. 전이와 같은 버퍼에서 뽑는다.
- **동시성 PER**: Sebulba·APE-X 방식 학습에서 actor 스레드가 쓰는 동안 learner 스레드가 샘플링한다.
- **JAX·PyTorch로 빠르게 전달**: 배치를 64바이트로 정렬하거나 CUDA pinned 메모리에 두고, 백그라운드 스레드가 미리 뽑아 전송한다.

## 설치

Python 3.11 이상과 NumPy 1.26 이상이 필요하다. PyPI에는 아직 올리지 않았다.

소스에서 설치하려면 1.93 이상의 [Rust 툴체인](https://rustup.rs)이 필요하다.

```bash
pip install "git+https://github.com/tinker495/ferrb"
# uv 프로젝트에서는
uv add "git+https://github.com/tinker495/ferrb"
```

`v0.1.0`부터는 [GitHub Releases](https://github.com/tinker495/ferrb/releases)에서 wheel을 제공하며, 현재는 Linux(`x86_64`, `aarch64`)용만 있다. wheel에는 Rust 툴체인이 필요 없으며, 플랫폼별 wheel 하나로 CPython 3.11 이상을 모두 지원한다. macOS에서는 Rust 1.93 이상을 갖추고 위와 같이 소스에서 설치한다.

## 빠른 시작

이 예제에는 `gymnasium` 1.0 이상도 필요하다.

```python
import gymnasium as gym
import numpy as np

import ferrb

WORKERS, N_STEP, GAMMA = 8, 3, 0.99

envs = gym.make_vec("CartPole-v1", num_envs=WORKERS)
buffer = ferrb.ReplayBuffer(
    100_000,  # 전체 worker의 슬롯 수
    {"unified_obs": (4,)},
    (1,),
    worker_size=WORKERS,
    n_step=N_STEP,
    gamma=GAMMA,
    alpha=0.6,  # 우선순위 샘플링. 빼면 균등하게 뽑는다
)

obs, _ = envs.reset(seed=0)
resetting = np.zeros(WORKERS, bool)
for _ in range(1_000):
    action = envs.action_space.sample()
    next_obs, reward, terminated, truncated, _ = envs.step(action)
    buffer.add(
        {"unified_obs": obs},
        action,
        reward,
        {"unified_obs": next_obs},
        terminated,  # 이 스텝 이후는 부트스트랩하지 않는다
        truncated,  # 윈도우는 여기서 끊지만 가치는 부트스트랩한다
        store_mask=~resetting,  # 환경이 리셋되는 더미 스텝은 건너뛴다
    )
    resetting = terminated | truncated
    obs = next_obs

batch = buffer.sample(256, beta=0.4)
next_values = np.zeros((256, 1), np.float32)  # batch["nxtobses"]에 대한 타깃 네트워크 출력
not_terminated = 1.0 - batch["terminateds"]
targets = batch["rewards"] + GAMMA**N_STEP * not_terminated * next_values
td_errors = targets[:, 0]  # 여기서 네트워크의 예측값을 뺀다
buffer.update_priorities(batch["indexes"], td_errors)
```

에피소드 끝에서 `nxtobs_t`는 리셋 후 관측이 아니라 마지막 관측이어야 한다. Gymnasium의 기본 autoreset 모드는 마지막 관측을 그대로 돌려주고, 이어서 `store_mask`로 건너뛸 더미 스텝을 낸다.

## 버퍼 하나로 모든 용도에

`ReplayBuffer`는 스텝을 저장하고, 무엇을 뽑을지는 호출마다 정한다.

| 메서드 | 하는 일 |
| --- | --- |
| `add(...)` | 모든 worker의 한 스텝을 기록한다 |
| `add_worker(worker_id, ...)` | worker 하나의 한 스텝을 기록한다. 여러 actor 스레드가 동시에 호출할 수 있다 |
| `sample(batch_size)` | 전이를 뽑는다. DQN, SAC, TD3, Rainbow용 |
| `sample_sequences(batch_size, length)` | `length`(`K`)스텝 시퀀스를 뽑는다. SPR, BBF용 |
| `series_spec(*, sequence_length=None)` | 관측 키별 창 크기와 다음 관측의 시작 위치를 알려 준다 |
| `sample_series(batch_size, beta=0.4, *, sequence_length=None, uniform=False)` | 관측마다 시간 축을 두고 전이나 시퀀스를 뽑는다 |
| `prefetch_series(batch_size, ...)` | `prefetch`와 같은 옵션으로 시계열 배치를 미리 뽑는다 |
| `update_priorities(indexes, priorities)` | 우선순위를 갱신한다 |
| `prefetch(batch_size, ...)` | 백그라운드 스레드에서 두 종류의 배치를 미리 뽑는다 |

샘플링 방식은 생성자 인자 세 개가 정한다.

- **`alpha`**를 주면 우선순위를 쓴다. 기본값 `None`에서는 균등하게 뽑고, 우선순위와 관련된 인자와 호출은 모두 `ValueError`를 낸다. 우선순위 버퍼에서도 `uniform=True`로 균등 배치를 뽑을 수 있다.
- **`n_step`**은 전이에만 적용한다. 시퀀스에는 스텝별 보상이 그대로 담긴다.
- **`horizon`**은 슬롯을 샘플링하기 전에 확보해야 하는 스텝 수로, 기본값은 `n_step`이다. 시퀀스가 최신 스텝을 넘어가면 거기서 끊고 빈 부분을 `filled`로 표시한다. 이런 시퀀스를 피하려면 `horizon`을 시퀀스 길이로 둔다.

인자별 설명은 [타입 스텁](../../python/ferrb/__init__.pyi)에 있다. 배치는 NumPy 배열을 담은 dict다.

| 키 | `sample` | `sample_sequences` |
| --- | --- | --- |
| `obses` | `(B, *obs)`의 dict | `(B, K + 1, *obs)`의 dict |
| `nxtobses` | `(B, *obs)`의 dict | – |
| `actions` | `(B, *action)` | `(B, K, *action)` |
| `rewards` | `float32 (B, 1)` | `float32 (B, K)` |
| `terminateds` | `float32 (B, 1)` | `bool (B, K)` |
| `filled` | – | `bool (B, K)` |
| `weights`, `indexes` (우선순위로 뽑을 때) | `float32 (B,)`, `uint64 (B,)` | `float32 (B,)`, `uint64 (B,)` |

기본값인 `reuse_pool=True`에서는 이후의 배치가 이전 배치의 배열을 덮어쓴다. 단, 그 배열을 아무도 참조하지 않을 때만 그렇게 한다.

### 관측 시계열

`sample_series`는 `obses`와 `nxtobses`를 `obs_series` 하나로 묶어 반환한다. 나머지 필드는 전이에서는 `sample`과 같고, `sequence_length=K`(K ≥ 1)를 주면 `sample_sequences`와 같다. 같은 시드로 한 스레드에서 같은 순서로 호출하면 같은 슬롯을 뽑는다. 첫 배치를 뽑기 전에도 `series_spec`을 조회할 수 있다.

| 관측과 호출 방식 | `(window, next_offset)` | `obs_series`의 배열 모양 |
| --- | --- | --- |
| 관측 전체, 전이 | `(1, 1)` | `(B, 2, *shape)` |
| 압축 이미지, `linked_ring`의 1스텝 전이 | `(F, 1)` | `(B, F + 1, H, W, C)` |
| 압축 이미지, `n_step >= 2` 또는 `explicit_next` | `(F, F)` | `(B, 2 * F, H, W, C)` |
| 관측 전체, 시퀀스 | `(1, None)` | `(B, K + 1, *shape)` |
| 압축 이미지, 시퀀스 | `(F, None)` | `(B, K + F, H, W, C)` |

벡터, 비압축 이미지, `n_frames=1`은 관측 전체가 한 항목이다. 압축 이미지는 `F = n_frames`이며 오래된 프레임부터 한 장씩 담는다. 에피소드가 일찍 끝나도 전이에서 다음 관측의 시작 위치는 관측 키마다 고정된다.

```python
spec = buffer.series_spec()
batch = buffer.sample_series(32)
for key, entries in batch["obs_series"].items():
    window, start = spec[key]
    current = entries[:, :window]
    successor = entries[:, start : start + window]
```

`current`와 `successor`는 모두 창 축을 유지한다. 벡터의 모양은 `(B, 1, *shape)`이며 `current[:, 0]`으로 `(B, *shape)`를 얻는다.

시퀀스는 두 호출에 같은 `sequence_length=K`를 준다. 스텝마다 창을 한 칸씩 옮기며 마지막 관측 뒤에는 마지막 프레임을 반복한다. 패딩된 스택까지 복원하려면 행 `b`의 스텝 `t`에서 창을 `min(t, int(batch["filled"][b].sum()))`부터 읽는다. 프레임 축을 채널 축 바로 앞으로 옮긴 뒤 두 축을 합치면 원래 이미지 스택이 된다.

`prefetch_series`는 `sequence_length`, `beta`, `uniform`, `depth`, `transform`을 키워드 인자로 받는다. `prefetch`처럼 `with` 블록에서 사용한다.

### v0.1에서 옮기기

나머지 네 클래스를 `ReplayBuffer`가 대신한다.

| v0.1 | v0.2 |
| --- | --- |
| `PrioritizedReplayBuffer(...)` | `ReplayBuffer(..., alpha=0.6)` |
| `ConcurrentPrioritizedReplayBuffer(...)` | `ReplayBuffer(..., alpha=0.6)` |
| `SequenceReplayBuffer(..., sequence_length=K)`, `sample(B)` | `ReplayBuffer(..., horizon=K)`, `sample_sequences(B, K)` |
| `PrioritizedSequenceReplayBuffer(..., sequence_length=K)`, `sample(B)` | `ReplayBuffer(..., horizon=K, alpha=0.6)`, `sample_sequences(B, K)` |

`update_priorities`는 이제 `uint64` 인덱스만 받는다. JAX가 장치로 옮기면서 인덱스를 경고 없이 `uint32`로 줄이기 때문이다.

## GPU에 배치 공급하기

`prefetch`는 학습기가 현재 배치를 계산하는 동안 다음 배치를 뽑아 장치로 옮긴다.

```python
import jax


def to_device(batch):
    indexes = batch.pop("indexes")  # update_priorities에 쓰도록 호스트에 남긴다
    return jax.device_put(batch), indexes


with buffer.prefetch(256, depth=2, transform=to_device) as batches:
    for _, (batch, indexes) in zip(range(1_000), batches):
        td_errors = train_step(batch)  # 직접 작성한 학습 스텝
        buffer.update_priorities(indexes, td_errors)
```

현재 배치의 우선순위를 갱신하기 전에 최대 `depth`개의 배치를 미리 뽑는다. 별도 스레드가 동시에 뽑으므로 같은 시드라도 실행마다 결과가 다를 수 있다.

`pool_memory="pinned"`는 CUDA가 더 빨리 복사하는 page-locked 메모리에 배치를 둔다. `libcudart`는 실행할 때 찾으며, 없으면 `RuntimeError`를 낸다. 다른 방식으로 배열을 할당하려면 `allocator=`에 함수를 넘긴다.

- **JAX에서는 기본값 `"aligned"`부터 쓴다.** JAX가 모든 배치를 자체 버퍼에 한 번 더 복사하므로 pinned 메모리의 이득이 없다. JAX가 GPU를 처음 쓰기 전에 `jax.config.update("jax_pjrt_client_create_options", {"should_stage_host_to_device_transfers": False})`를 실행하면 이 복사를 끌 수 있지만, 계속 쓸지는 전체 학습 스텝을 측정해 보고 정한다.
- **PyTorch**에서는 `non_blocking=True` 복사가 끝날 때까지 배치의 참조를 유지해야 한다. PyTorch는 참조를 잡지 않으므로, 그러지 않으면 `ferrb`가 같은 메모리에 다음 배치를 쓸 수 있다.
## 버퍼가 보장하는 것

1. **종료와 중단은 다르다.** `terminated`만 부트스트랩을 막는다. 둘 다 n-step 윈도우를 끝내고 실제 마지막 관측을 보존한다.
2. **마스킹한 행은 흔적을 남기지 않는다.** `store_mask`가 `False`인 worker는 전혀 건드리지 않는다.
3. **worker끼리 섞이지 않는다.** worker마다 연속된 링을 가지며, 어떤 윈도우도 다른 worker의 링으로 넘어가지 않는다.
4. **완성된 윈도우만 샘플링한다.** 전이는 n-step 리턴이 확정되면 나타나고, 필요한 프레임이나 스텝이 덮어써지면 바로 사라진다.
5. **압축한 FrameStack은 정확하다.** 리셋 패딩과 목숨을 잃어 끝난 에피소드를 포함해 비압축 입력과 비트 단위로 일치한다.
6. **우선순위는 정밀도를 유지한다.** 트리의 합은 차이를 더하지 않고 다시 계산하며, 빈 슬롯은 뽑지 않는다.

각 항목과 설계 배경은 [docs/architecture.md](../architecture.md)(영문)에서 설명한다. 한국어 원본 명세는 [SPEC.md](SPEC.md)에 있다.

## 벤치마크

같은 데이터로 `ferrb`와 [`cpprb` 포크](https://github.com/tinker495/cpprb)(커밋 `2b14f4b4`)를 비교한다.

```bash
uv run --group bench python -m benchmarks
```

유휴 상태에서 약 90초가 걸리고 여유 RAM이 약 11 GB 필요하다. `ferrb`가 한도를 하나라도 넘으면 오류 코드로 끝난다.

측정 환경은 Ryzen 7 7800X3D, WSL2, Python 3.11.18, NumPy 2.4.6이다. 시간은 1회 실행의 **평균 / 중앙값**이며, Humanoid-v4 크기의 전이(관측 376개, 행동 17개), 용량 100만, 50,000행 적재 상태를 기준으로 한다.

| 작업 | `ferrb` | `cpprb` | 한도 |
| --- | --- | --- | --- |
| `add`, worker 1개, 균등 | 0.601 / 0.451 µs | 11.875 / 11.199 µs | 2 µs |
| `add`, worker 1개, PER, 3-step | 0.664 / 0.527 µs | 129.550 / 114.536 µs | 2 µs |
| `add`, worker 8개, 균등 | worker당 0.338 / 0.215 µs | worker당 1.643 / 1.532 µs | 0.5 µs |
| `add`, worker 8개, PER, 3-step | worker당 0.428 / 0.298 µs | worker당 128.973 / 124.830 µs | 0.5 µs |
| `add`, worker 64개, 균등 | worker당 0.408 / 0.283 µs | worker당 0.353 / 0.333 µs | 0.5 µs |
| `add`, worker 64개, PER, 3-step | worker당 0.402 / 0.285 µs | worker당 114.954 / 112.818 µs | 0.5 µs |
| `add`, worker 256개, 균등 | worker당 0.401 / 0.309 µs | **worker당 0.230 / 0.223 µs** | 0.5 µs |
| `add`, worker 256개, PER, 3-step | worker당 0.443 / 0.348 µs | worker당 126.333 / 125.929 µs | 0.5 µs |
| `sample(512)` + `update_priorities` | 0.149 / 0.143 ms | 0.369 / 0.363 ms | 0.3 ms |
| `sample(16384)` + `update_priorities` | 3.324 / 3.298 ms | 12.478 / 12.449 ms | 7 ms |
| Atari 100만 스텝의 메모리 | 6.690 GiB (7.184 GB) | 32.980 GiB (35.412 GB), 외삽 | 7 GiB |

수치를 읽을 때 다음을 함께 고려해야 한다.

- **worker가 많은 균등 `add`는 `cpprb`가 더 빠르다.** 256개에서는 `cpprb`가 앞서고, 64개에서도 평균은 `cpprb`가 조금 낮다.
- **가득 찬 버퍼에서는 샘플링이 느려진다.** 슬롯 100만 개를 모두 쓰면 `sample(512)`와 갱신에 0.316 / 0.309 ms가 걸려 한도 0.3 ms를 넘는다. 한도는 50,000행 적재 상태에 적용한다.
- **PER `add`의 평균은 한도에 가깝다.** 프로세스 20개로 재면 worker 8개에서 0.395–0.471 µs, 256개에서 0.440–0.486 µs였다. 다른 작업이 잠깐 끼어들면 한도를 넘을 수 있다. 전체 실행 세 번 중 한 번은 worker 8개의 평균이 0.520 µs였다.
- **`cpprb`에는 다중 worker용 n-step 모드가 없다.** 그래서 worker마다 작은 `cpprb` 버퍼에서 전이를 완성한 뒤 공용 버퍼로 복사한다.
- **메모리**는 `84x84x4 uint8` 스택 100만 개를 PER과 3-step 리턴으로 저장한 새 프로세스의 상주 크기다. 원본 프레임만으로도 6.571 GiB다. `cpprb` 값은 버퍼만 센 것으로, 100,000스텝에서 측정한 3.541 GB를 10배 했다. 이때 현재 관측은 압축하고 다음 관측은 통째로 저장했다.

## 구조

| 크레이트 | 역할 |
| --- | --- |
| [`crates/ferrb-core`](../../crates/ferrb-core) | 순수 Rust 엔진: 링, n-step 리턴, 트리, 샤드, 윈도우 복원. Python 의존성이 없고 `#![forbid(unsafe_code)]`를 적용한다. |
| [`crates/ferrb-py`](../../crates/ferrb-py) | PyO3 바인딩: 인자 검사, NumPy 변환, GIL 처리, 출력 배열을 재사용하는 `BatchPool`, 배치를 미리 뽑는 `Prefetcher`. |

## 기여

개발 환경 준비는 [CONTRIBUTING.md](../../CONTRIBUTING.md), 사람과 코딩 에이전트에 똑같이 적용되는 작업 규칙은 [AGENTS.md](../../AGENTS.md)에 있다. 작업 규칙의 한국어 요약은 [agents-guide.md](agents-guide.md)에 있다.

## 라이선스

[MIT](../../LICENSE)
