use std::hint::black_box;
use std::time::Duration;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use ferrb_core::replay::{
    BatchRows, PriorityConfig, PriorityRows, Replay, ReplayConfig, WeightMode,
};
use ferrb_core::ring::StepBatch;
use ferrb_core::rng::StreamRng;
use ferrb_core::schema::{ColumnSpec, DType, PadPolicy, StorageMode, WindowSpec};
use ferrb_core::storage::{ColumnStore, MemoryColumn};
use ferrb_core::tree::{MinTree8, PriorityTree, SumTree8};
use ferrb_core::window::{Outcome, WindowRows};

const CAPACITY: usize = 1_000_000;

fn trees(c: &mut Criterion) {
    let mut rng = StreamRng::new(0);
    let (mut sum, mut min) = (SumTree8::new(CAPACITY), MinTree8::new(CAPACITY));
    let writes: Vec<_> = (0..CAPACITY as u32)
        .map(|leaf| (leaf, rng.unit() + 1e-3))
        .collect();
    sum.set_many(writes.iter().copied());
    min.set_many(writes);

    c.bench_function("tree/set_sum_and_min", |b| {
        b.iter(|| {
            let (leaf, value) = (rng.below(CAPACITY as u64) as usize, rng.unit());
            sum.set(leaf, value);
            min.set(leaf, value);
        });
    });
    for batch in [512, 16_384] {
        c.bench_function(&format!("tree/sample_{batch}"), |b| {
            b.iter(|| {
                let stratum = sum.root() / f64::from(batch);
                (0..batch)
                    .map(|i| sum.sample_prefix((f64::from(i) + rng.unit()) * stratum))
                    .fold(0, usize::wrapping_add)
            });
        });
        c.bench_function(&format!("tree/set_many_sum_and_min_{batch}"), |b| {
            b.iter_batched_ref(
                || {
                    let mut writes: Vec<_> = (0..batch)
                        .map(|_| (rng.below(CAPACITY as u64) as u32, rng.unit() + 1e-3))
                        .collect();
                    writes.sort_unstable_by_key(|&(leaf, _)| leaf);
                    writes
                },
                |writes| {
                    sum.set_many(writes.iter().copied());
                    min.set_many(writes.iter().copied());
                },
                BatchSize::SmallInput,
            );
        });
    }
}

fn storage(c: &mut Criterion) {
    const ROW: usize = 376 * 4;
    let mut rng = StreamRng::new(1);
    let mut column = MemoryColumn::new(100_000, ROW);
    for slot in 0..column.capacity() {
        column.write_row(slot, &[slot as u8; ROW]);
    }
    let mut dst = vec![0; 512 * ROW];
    c.bench_function("storage/gather_512x1504B", |b| {
        b.iter_batched_ref(
            || {
                (0..512)
                    .map(|_| rng.below(100_000) as u32)
                    .collect::<Vec<_>>()
            },
            |slots| column.gather_rows(black_box(slots), &mut dst),
            BatchSize::SmallInput,
        );
    });
}

/// Environments whose observations chain from step to step, with an episode end every 1000.
struct Workload {
    replay: Replay,
    observation: Vec<u8>,
    next_observation: Vec<u8>,
    actions: Vec<u8>,
    workers: usize,
    step: usize,
}

impl Workload {
    fn new(
        spec: ColumnSpec,
        actions: usize,
        workers: usize,
        capacity: usize,
        n_step: usize,
    ) -> Self {
        let bytes = workers * spec.stacked_bytes();
        let action = ColumnSpec {
            name: "action".into(),
            shape: vec![actions],
            dtype: DType::F32,
            frame_stack: None,
        };
        Self {
            observation: vec![0; bytes],
            next_observation: vec![0; bytes],
            actions: vec![0; workers * action.row_bytes()],
            workers,
            step: 0,
            replay: Replay::new(ReplayConfig {
                capacity,
                workers,
                shards: workers.min(16),
                window: WindowSpec {
                    past_obs: spec.stack_len(),
                    future_steps: 1,
                    pad_past: PadPolicy::RepeatFirst,
                    mask_future: false,
                },
                observations: vec![spec],
                action,
                n_step,
                gamma: 0.99,
                storage_mode: StorageMode::LinkedRing,
                priority: Some(PriorityConfig {
                    alpha: 0.6,
                    eps: 1e-6,
                    weight_mode: WeightMode::GlobalMin,
                }),
                seed: 0,
            })
            .unwrap(),
        }
    }

    fn humanoid(workers: usize, capacity: usize, n_step: usize) -> Self {
        let spec = ColumnSpec {
            name: "unified_obs".into(),
            shape: vec![376],
            dtype: DType::F32,
            frame_stack: None,
        };
        Self::new(spec, 17, workers, capacity, n_step)
    }

    fn atari(capacity: usize) -> Self {
        let spec = ColumnSpec {
            name: "unified_pixels".into(),
            shape: vec![84, 84, 1],
            dtype: DType::U8,
            frame_stack: Some(4),
        };
        Self::new(spec, 1, 1, capacity, 3)
    }

    fn add(&mut self) {
        // Shift every stack by a frame whose pixels all hold the step, or overwrite plain rows.
        std::mem::swap(&mut self.observation, &mut self.next_observation);
        let frame = self.step as u8;
        if self.replay.rebuilds_frames() {
            for (next, now) in self
                .next_observation
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(self.observation.as_chunks::<4>().0)
            {
                *next = [now[1], now[2], now[3], frame];
            }
        } else {
            self.next_observation.fill(frame);
        }
        self.replay
            .add(
                0,
                &StepBatch {
                    observations: &[&self.observation],
                    actions: &self.actions,
                    rewards: &vec![1.0; self.workers],
                    next_observations: &[&self.next_observation],
                    terminated: &vec![self.step % 1000 == 999; self.workers],
                    truncated: &vec![false; self.workers],
                    store_mask: None,
                    priorities: None,
                },
            )
            .unwrap();
        self.step += 1;
    }

    fn filled(mut self, steps: usize) -> Self {
        (0..steps).for_each(|_| self.add());
        self
    }
}

struct Batch {
    observations: Vec<u8>,
    next_observations: Vec<u8>,
    actions: Vec<u8>,
    rewards: Vec<f32>,
    terminateds: Vec<f32>,
    weights: Vec<f32>,
    indexes: Vec<u64>,
}

impl Batch {
    fn new(rows: usize, workload: &Workload) -> Self {
        let bytes = workload.observation.len() / workload.workers;
        Self {
            observations: vec![0; rows * bytes],
            next_observations: vec![0; rows * bytes],
            actions: vec![0; rows * workload.actions.len() / workload.workers],
            rewards: vec![0.0; rows],
            terminateds: vec![0.0; rows],
            weights: vec![0.0; rows],
            indexes: vec![0; rows],
        }
    }

    fn sample(&mut self, replay: &Replay) {
        let rows = BatchRows {
            window: WindowRows {
                rows: self.rewards.len(),
                observations: vec![&mut self.observations],
                actions: &mut self.actions,
                rewards: &mut self.rewards,
                outcome: Outcome::Transition {
                    next_observations: vec![&mut self.next_observations],
                    terminateds: &mut self.terminateds,
                },
            },
            priority: Some(PriorityRows {
                weights: &mut self.weights,
                indexes: &mut self.indexes,
            }),
        };
        replay.sample(0.4, rows).unwrap();
    }
}

fn replay(c: &mut Criterion) {
    // Full rings, so every add also retires a slot.
    let mut single = Workload::humanoid(1, 50_000, 3).filled(60_000);
    c.bench_function("replay/add_humanoid_per_nstep3", |b| {
        b.iter(|| single.add())
    });
    let mut vector = Workload::humanoid(64, 64 * 1000, 3).filled(1200);
    c.bench_function("replay/add_humanoid_per_nstep3_64_workers", |b| {
        b.iter(|| vector.add())
    });

    let humanoid = Workload::humanoid(1, CAPACITY, 1).filled(50_000);
    for rows in [32, 256, 512, 16_384] {
        let mut batch = Batch::new(rows, &humanoid);
        let errors: Vec<_> = (0..rows).map(|row| 0.1 + (row % 13) as f64).collect();
        c.bench_function(&format!("replay/sample_and_update_humanoid_{rows}"), |b| {
            b.iter(|| {
                batch.sample(&humanoid.replay);
                humanoid
                    .replay
                    .update_priorities(&batch.indexes, &errors)
                    .unwrap();
            });
        });
    }

    let mut atari = Workload::atari(50_000).filled(60_000);
    c.bench_function("replay/add_atari", |b| b.iter(|| atari.add()));
    for rows in [32, 512] {
        let mut batch = Batch::new(rows, &atari);
        c.bench_function(&format!("replay/sample_atari_{rows}"), |b| {
            b.iter(|| batch.sample(&atari.replay));
        });
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_secs(1));
    targets = trees, storage, replay
}
criterion_main!(benches);
