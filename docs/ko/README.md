> 영문 정본: [README.md](../../README.md) — 내용이 다를 경우 영문 문서를 기준으로 합니다.

[English](../../README.md) | [한국어](README.md)

# ferrb

`ferrb`는 강화학습용 리플레이 버퍼 엔진이다. Rust로 작성했고 Python에는 NumPy 인터페이스를 제공한다.

- **균등·우선순위 리플레이(PER)**: importance weight와 오차가 누적되지 않는 `f64` 우선순위 트리를 쓴다.
- **n-step 리턴**: 에피소드 끝에서 끊고 `terminated`와 `truncated`를 구분한다.
- **FrameStack 압축**: 스텝마다 프레임 하나만 저장하고, 샘플링할 때 비트 단위로 똑같이 복원한다.
- **시퀀스 리플레이**: SPR·BBF 방식 학습기에 관측 `K + 1`개를 이어서 제공한다.
- **동시성 PER**: Sebulba·APE-X 방식 학습에서 actor 스레드가 쓰는 동안 learner 스레드가 샘플링한다.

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
buffer = ferrb.PrioritizedReplayBuffer(
    100_000,  # 전체 worker의 슬롯 수
    {"unified_obs": (4,)},
    (1,),
    worker_size=WORKERS,
    n_step=N_STEP,
    gamma=GAMMA,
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

## 버퍼

| 클래스 | 샘플링 대상 | 용도 |
| --- | --- | --- |
| `ReplayBuffer` | 전이, 균등 | DQN, SAC, TD3 |
| `PrioritizedReplayBuffer` | 전이, 우선순위 | PER, Rainbow 계열 |
| `SequenceReplayBuffer` | `K`스텝 시퀀스, 균등 | 우선순위를 쓰지 않는 SPR 방식 학습기 |
| `PrioritizedSequenceReplayBuffer` | `K`스텝 시퀀스, 첫 전이의 우선순위 | SPR, BBF |
| `ConcurrentPrioritizedReplayBuffer` | 전이, 우선순위 | `add_worker(worker_id, ...)`를 호출하는 actor 스레드 |

모든 클래스의 생성자 인자는 같고, 시퀀스 클래스에는 `sequence_length`도 필요하다. 인자별 설명은 [타입 스텁](../../python/ferrb/__init__.pyi)에 있다. `sample`은 NumPy 배열을 담은 dict를 돌려준다.

| 키 | 전이 | 시퀀스 |
| --- | --- | --- |
| `obses` | `(B, *obs)`의 dict | `(B, K + 1, *obs)`의 dict |
| `nxtobses` | `(B, *obs)`의 dict | – |
| `actions` | `(B, *action)` | `(B, K, *action)` |
| `rewards` | `float32 (B, 1)` | `float32 (B, K)` |
| `terminateds` | `float32 (B, 1)` | `bool (B, K)` |
| `filled` | – | `bool (B, K)` |
| `weights`, `indexes` (우선순위 버퍼) | `float32 (B,)`, `uint64 (B,)` | `float32 (B,)`, `uint64 (B,)` |

기본값인 `reuse_pool=True`에서는 이후의 `sample`이 이전 배치의 배열을 덮어쓴다. 단, 그 배열을 아무도 참조하지 않을 때만 그렇게 한다.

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
| `add`, worker 1개, 균등 | 0.751 / 0.434 µs | 11.507 / 10.856 µs | 2 µs |
| `add`, worker 1개, PER, 3-step | 0.635 / 0.493 µs | 115.259 / 105.094 µs | 2 µs |
| `add`, worker 8개, 균등 | worker당 0.334 / 0.214 µs | worker당 1.545 / 1.457 µs | 0.5 µs |
| `add`, worker 8개, PER, 3-step | worker당 0.423 / 0.296 µs | worker당 121.942 / 118.844 µs | 0.5 µs |
| `add`, worker 64개, 균등 | worker당 0.396 / 0.269 µs | worker당 0.372 / 0.350 µs | 0.5 µs |
| `add`, worker 64개, PER, 3-step | worker당 0.431 / 0.301 µs | worker당 119.290 / 117.593 µs | 0.5 µs |
| `add`, worker 256개, 균등 | worker당 0.410 / 0.307 µs | **worker당 0.243 / 0.240 µs** | 0.5 µs |
| `add`, worker 256개, PER, 3-step | worker당 0.474 / 0.363 µs | worker당 122.592 / 119.339 µs | 0.5 µs |
| `sample(512)` + `update_priorities` | 0.160 / 0.153 ms | 0.340 / 0.332 ms | 0.3 ms |
| `sample(16384)` + `update_priorities` | 3.385 / 3.330 ms | 11.818 / 11.690 ms | 7 ms |
| Atari 100만 스텝의 메모리 | 6.689 GiB (7.182 GB) | 32.980 GiB (35.412 GB), 외삽 | 7 GiB |

수치를 읽을 때 다음을 함께 고려해야 한다.

- **worker가 많은 균등 `add`는 `cpprb`가 더 빠르다.** 256개에서는 `cpprb`가 앞서고, 64개에서도 평균은 `cpprb`가 조금 낮다.
- **가득 찬 버퍼에서는 샘플링이 느려진다.** 슬롯 100만 개를 모두 쓰면 `sample(512)`와 갱신에 0.352 / 0.345 ms가 걸려 한도 0.3 ms를 넘는다. 한도는 50,000행 적재 상태에 적용한다.
- **worker 256개 PER의 여유는 약 5%다.** 더 느리거나 바쁜 머신에서는 한도를 넘을 수 있다.
- **`cpprb`에는 다중 worker용 n-step 모드가 없다.** 그래서 worker마다 작은 `cpprb` 버퍼에서 전이를 완성한 뒤 공용 버퍼로 복사한다.
- **메모리**는 `84x84x4 uint8` 스택 100만 개를 PER과 3-step 리턴으로 저장한 새 프로세스의 상주 크기다. 원본 프레임만으로도 6.571 GiB다. `cpprb` 값은 버퍼만 센 것으로, 100,000스텝에서 측정한 3.541 GB를 10배 했다. 이때 현재 관측은 압축하고 다음 관측은 통째로 저장했다.

## 구조

| 크레이트 | 역할 |
| --- | --- |
| [`crates/ferrb-core`](../../crates/ferrb-core) | 순수 Rust 엔진: 링, n-step 리턴, 트리, 샤드, 윈도우 복원. Python 의존성이 없고 `#![forbid(unsafe_code)]`를 적용한다. |
| [`crates/ferrb-py`](../../crates/ferrb-py) | PyO3 바인딩: 인자 검사, NumPy 변환, GIL 처리, 출력 배열을 재사용하는 `BatchPool`. |

## 기여

개발 환경 준비는 [CONTRIBUTING.md](../../CONTRIBUTING.md), 사람과 코딩 에이전트에 똑같이 적용되는 작업 규칙은 [AGENTS.md](../../AGENTS.md)에 있다. 작업 규칙의 한국어 요약은 [agents-guide.md](agents-guide.md)에 있다.

## 라이선스

[MIT](../../LICENSE)
