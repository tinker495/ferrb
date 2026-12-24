//! Batches drawn through the router: distribution, weights, priorities and determinism.

mod common;

use std::collections::HashMap;

use common::{Buffers, Streams, world};
use ferrb_core::replay::{
    EmptyReplay, PriorityConfig, Replay, ReplayConfig, UnknownIndex, WeightMode,
};
use ferrb_core::schema::{StorageMode, WindowSpec};

fn sample(replay: &Replay, rows: usize, beta: f64) -> Buffers {
    let config = replay.config();
    let mut batch = world::buffers(rows, config);
    replay
        .sample(beta, false, batch.batch_rows(config.priority.is_some()))
        .unwrap();
    batch
}

/// A buffer whose workers have recorded `steps(worker)` steps.
fn filled(config: ReplayConfig, steps: impl Fn(usize) -> usize) -> Replay {
    let workers = config.workers;
    let replay = Replay::new(config).unwrap();
    for worker in 0..workers {
        for step in 0..steps(worker) {
            world::add(&replay, worker, 1, step, None).unwrap();
        }
    }
    replay
}

/// Sampling frequency of every (worker, step), over `rounds` batches.
fn frequencies(replay: &Replay, rows: usize, rounds: usize) -> HashMap<(usize, usize), f64> {
    let mut counts = HashMap::new();
    for _ in 0..rounds {
        let batch = sample(replay, rows, 0.4);
        for row in 0..rows {
            *counts.entry(world::check_row(&batch, row)).or_insert(0.0) += 1.0;
        }
    }
    counts
        .values_mut()
        .for_each(|count| *count /= (rows * rounds) as f64);
    counts
}

#[test]
fn uniform_sampling_reaches_every_ready_step_equally() {
    // Unequal workers, some past their first wrap, spread over unequal shards.
    let replay = filled(world::config(5, 3, 5 * 40, None), |worker| 12 + 25 * worker);
    let ready = replay.len();
    let frequencies = frequencies(&replay, 600, 1000);
    assert_eq!(frequencies.len(), ready);
    for (step, frequency) in frequencies {
        assert!(
            (frequency * ready as f64 - 1.0).abs() < 0.2,
            "{step:?}: {frequency}"
        );
    }
}

#[test]
fn prioritized_sampling_and_weights_follow_the_priorities() {
    const ALPHA: f64 = 0.7;
    const BETA: f64 = 0.5;
    let replay = filled(world::config(6, 4, 6 * 32, Some(ALPHA)), |_| 50);
    // Give every transition its own error; the smallest ones belong to the last shard.
    let error = |(worker, step): (usize, usize)| {
        0.05 + (5 - worker) as f64 / 3.0 + ((worker * 17 + step * 5) % 23) as f64 / 4.0
    };
    let mut known = HashMap::new();
    while known.len() < replay.len() {
        let batch = sample(&replay, 512, BETA);
        let errors: Vec<_> = (0..512)
            .map(|row| error(world::check_row(&batch, row)))
            .collect();
        replay.update_priorities(&batch.indexes, &errors).unwrap();
        known.extend((0..512).map(|row| (world::check_row(&batch, row), ())));
    }
    let scaled = |step| (error(step) + 1e-6).powf(ALPHA);
    let total: f64 = known.keys().map(|&step| scaled(step)).sum();
    let smallest = known
        .keys()
        .map(|&step| scaled(step))
        .fold(f64::INFINITY, f64::min);
    for (step, frequency) in frequencies(&replay, 512, 2000) {
        let expected = scaled(step) / total;
        assert!(
            (frequency / expected - 1.0).abs() < 0.15,
            "{step:?}: {frequency} {expected}"
        );
    }
    let batch = sample(&replay, 512, BETA);
    for row in 0..512 {
        let expected = (smallest / scaled(world::check_row(&batch, row))).powf(BETA);
        assert!((f64::from(batch.weights[row]) - expected).abs() < 1e-6);
    }
}

#[test]
fn batch_max_weights_peak_at_one() {
    let mut config = world::config(2, 1, 200, Some(1.0));
    config.priority = Some(PriorityConfig {
        alpha: 1.0,
        eps: 1e-6,
        weight_mode: WeightMode::BatchMax,
    });
    let replay = Replay::new(config).unwrap();
    for step in 0..100 {
        // One tiny priority dominates the global minimum but is all but never sampled.
        let priority = if step == 50 { 1e-6 } else { 1.0 + step as f64 };
        world::add(&replay, 0, 2, step, Some(&[priority, priority])).unwrap();
    }
    let batch = sample(&replay, 64, 1.0);
    let errors: Vec<_> = (0..64)
        .map(|row| {
            let (_, step) = world::check_row(&batch, row);
            if step == 50 {
                2e-6
            } else {
                1.0 + step as f64 + 1e-6
            }
        })
        .collect();
    let smallest = errors.iter().copied().fold(f64::INFINITY, f64::min);
    for (weight, error) in batch.weights.iter().zip(&errors) {
        assert!((f64::from(*weight) - smallest / error).abs() < 1e-5);
    }
    assert!(batch.weights.contains(&1.0));
}

#[test]
fn new_transitions_enter_at_the_largest_priority_seen() {
    let replay = Replay::new(world::config(1, 1, 100, Some(1.0))).unwrap();
    let priorities = |replay: &Replay| -> HashMap<usize, f64> {
        // With alpha = beta = 1 a weight is the smallest priority over the sampled one.
        let batch = sample(replay, 2048, 1.0);
        let weights = (0..2048).map(|row| (world::check_row(&batch, row).1, batch.weights[row]));
        weights
            .map(|(step, weight)| (step, 1.0 / f64::from(weight)))
            .collect()
    };
    for step in 0..4 {
        world::add(&replay, 0, 1, step, None).unwrap();
    }
    assert!(priorities(&replay).values().all(|&ratio| ratio == 1.0));

    // Step 4 ends the episode with explicit priorities, the largest of which later steps inherit.
    world::add(&replay, 0, 1, 4, Some(&[7.0])).unwrap();
    for step in 5..10 {
        world::add(&replay, 0, 1, step, None).unwrap();
    }
    for (step, ratio) in priorities(&replay) {
        let expected = if step <= 1 { 1.0 } else { 7.0 };
        assert!((ratio - expected).abs() < 1e-4, "step {step}: {ratio}");
    }

    // So does an update: 20 times the smallest priority, which stays at 1.
    let batch = sample(&replay, 64, 1.0);
    let errors: Vec<_> = (0..64)
        .map(|row| {
            if world::check_row(&batch, row).1 <= 1 {
                1.0
            } else {
                20.0
            }
        })
        .collect();
    replay.update_priorities(&batch.indexes, &errors).unwrap();
    for step in 10..15 {
        world::add(&replay, 0, 1, step, None).unwrap();
    }
    let ratios = priorities(&replay);
    assert!((ratios[&12] - 20.0).abs() < 1e-3, "{ratios:?}");
}

#[test]
fn minibatches_are_fair_samples_of_every_shard() {
    const ROUNDS: usize = 400;
    let replay = filled(world::config(8, 8, 8 * 100, Some(0.6)), |_| 90);
    // Rows per worker in the first quarter of a chunk, the part a sorted batch would skew most.
    let mut quarter = [0; 8];
    for _ in 0..ROUNDS {
        let batch = sample(&replay, 1024, 0.4);
        let workers: Vec<_> = (0..1024)
            .map(|row| world::check_row(&batch, row).0)
            .collect();
        for chunk in workers.chunks(64) {
            let count = |worker| chunk.iter().filter(|&&w| w == worker).count();
            assert!(
                (0..8).all(|worker| (7..=9).contains(&count(worker))),
                "{chunk:?}"
            );
            chunk[..16].iter().for_each(|&worker| quarter[worker] += 1);
        }
    }
    for count in quarter {
        let average = f64::from(count) / (ROUNDS * 16) as f64;
        assert!((average - 2.0).abs() < 0.1, "{quarter:?}");
    }
}

#[test]
fn one_seed_gives_one_batch_on_any_number_of_threads() {
    let run = |threads: usize, seed: u64| -> Vec<Buffers> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut config = world::config(6, 4, 6 * 64, Some(0.6));
            config.seed = seed;
            let replay = Replay::new(config).unwrap();
            let mut batches = Vec::new();
            for step in 0..150 {
                world::add(&replay, 0, 6, step, None).unwrap();
                if step % 10 == 9 {
                    for rows in [1, 32, 700, 2048] {
                        let batch = sample(&replay, rows, 0.4);
                        let errors: Vec<_> = (0..rows).map(|row| (row % 9) as f64).collect();
                        replay.update_priorities(&batch.indexes, &errors).unwrap();
                        batches.push(batch);
                    }
                }
            }
            batches
        })
    };
    let reference = run(1, 0);
    for threads in [2, 8, 16] {
        assert!(
            run(threads, 0) == reference,
            "{threads} threads gave another batch"
        );
    }
    assert!(run(1, 1) != reference, "the seed has no effect");
}

#[test]
fn vector_and_single_worker_adds_are_equivalent() {
    let (vector, single) = (
        Replay::new(world::config(5, 3, 5 * 20, None)).unwrap(),
        filled(world::config(5, 3, 5 * 20, None), |_| 50),
    );
    for step in 0..50 {
        world::add(&vector, 0, 5, step, None).unwrap();
    }
    assert_eq!(sample(&vector, 256, 0.4), sample(&single, 256, 0.4));
}

#[test]
fn late_priorities_skip_transitions_that_were_replaced() {
    let replay = filled(world::config(1, 1, 16, Some(1.0)), |_| 16);
    let stale = sample(&replay, 64, 1.0);
    for step in 16..32 {
        world::add(&replay, 0, 1, step, None).unwrap();
    }
    let errors: Vec<_> = (1..=64).map(|row| f64::from(row) * 1e6).collect();
    replay.update_priorities(&stale.indexes, &errors).unwrap();
    let fresh = sample(&replay, 512, 1.0);
    assert!(
        fresh.weights.iter().all(|&weight| weight == 1.0),
        "a stale priority was applied"
    );
    // A dropped update must not raise the priority of later insertions either.
    world::add(&replay, 0, 1, 32, None).unwrap();
    assert!(
        sample(&replay, 512, 1.0)
            .weights
            .iter()
            .all(|&weight| weight == 1.0)
    );
}

#[test]
fn unknown_indexes_are_rejected_before_anything_changes() {
    let replay = filled(world::config(3, 2, 3 * 16, Some(1.0)), |_| 16);
    let batch = sample(&replay, 8, 1.0);
    // Shard 0 holds one worker, shard 1 two, and there is no shard 2.
    for unknown in [16, (1 << 32) | 32, 2 << 32, u64::MAX] {
        let mut indexes = batch.indexes.clone();
        indexes[7] = unknown;
        assert_eq!(
            replay.update_priorities(&indexes, &[9.0; 8]),
            Err(UnknownIndex(unknown))
        );
    }
    assert!(
        sample(&replay, 512, 1.0)
            .weights
            .iter()
            .all(|&weight| weight == 1.0)
    );
}

#[test]
fn an_empty_buffer_cannot_be_sampled() {
    let replay = Replay::new(world::config(2, 1, 100, Some(0.6))).unwrap();
    let mut batch = world::buffers(4, replay.config());
    assert_eq!(
        replay.sample(0.4, false, batch.batch_rows(true)),
        Err(EmptyReplay)
    );
    world::add(&replay, 0, 2, 0, None).unwrap();
    assert!(replay.is_empty(), "a three-step window needs three steps");
    assert_eq!(
        replay.sample(0.4, false, batch.batch_rows(true)),
        Err(EmptyReplay)
    );
}

#[test]
fn invalid_configurations_are_rejected() {
    let base = || world::config(4, 2, 400, Some(0.6));
    let priority = |alpha, eps| {
        Some(PriorityConfig {
            alpha,
            eps,
            weight_mode: WeightMode::GlobalMin,
        })
    };
    let window = base().window;
    let mut no_shape = base();
    no_shape.observations[0].shape = vec![3, 0];
    for (reason, config) in [
        (
            "worker_size",
            ReplayConfig {
                workers: 0,
                ..base()
            },
        ),
        (
            "num_shards",
            ReplayConfig {
                shards: 0,
                ..base()
            },
        ),
        (
            "num_shards",
            ReplayConfig {
                shards: 5,
                ..base()
            },
        ),
        (
            "observation_space",
            ReplayConfig {
                observations: vec![],
                ..base()
            },
        ),
        ("empty shape", no_shape),
        (
            "n_step",
            ReplayConfig {
                n_step: 0,
                ..base()
            },
        ),
        (
            "gamma",
            ReplayConfig {
                gamma: f64::NAN,
                ..base()
            },
        ),
        (
            "gamma",
            ReplayConfig {
                gamma: 1.01,
                ..base()
            },
        ),
        (
            "capacity",
            ReplayConfig {
                capacity: 4 * 3,
                ..base()
            },
        ),
        (
            "horizon",
            ReplayConfig {
                horizon: 0,
                ..base()
            },
        ),
        (
            "horizon must be at least n_step",
            ReplayConfig {
                horizon: 2,
                ..base()
            },
        ),
        (
            "needs 6",
            ReplayConfig {
                capacity: 4 * 5,
                horizon: 5,
                ..base()
            },
        ),
        (
            "linked_ring",
            ReplayConfig {
                window: WindowSpec {
                    past_obs: 4,
                    ..window
                },
                storage_mode: StorageMode::ExplicitNext,
                ..base()
            },
        ),
        (
            "alpha",
            ReplayConfig {
                priority: priority(-0.1, 1e-6),
                ..base()
            },
        ),
        (
            "alpha",
            ReplayConfig {
                priority: priority(f64::INFINITY, 1e-6),
                ..base()
            },
        ),
        (
            "alpha",
            ReplayConfig {
                priority: priority(10.0, 1e-6),
                ..base()
            },
        ),
        (
            "eps",
            ReplayConfig {
                priority: priority(0.6, -1e-6),
                ..base()
            },
        ),
        (
            "alpha",
            ReplayConfig {
                priority: priority(8.0, 0.0),
                ..base()
            },
        ),
        (
            "eps",
            ReplayConfig {
                priority: priority(0.6, f64::NAN),
                ..base()
            },
        ),
    ] {
        let error = Replay::new(config).expect_err(reason).to_string();
        assert!(error.contains(reason), "expected {reason:?} in {error:?}");
    }
    for valid in [
        ReplayConfig {
            capacity: 4 * 4,
            ..base()
        },
        ReplayConfig {
            priority: priority(0.6, 0.0),
            ..base()
        },
    ] {
        assert!(Replay::new(valid).is_ok());
    }
}

#[test]
fn priorities_that_would_hide_transitions_are_not_accepted() {
    let config = |eps| PriorityConfig {
        alpha: 0.6,
        eps,
        weight_mode: WeightMode::GlobalMin,
    };
    for eps in [0.0, 1e-6] {
        for priority in [f64::NAN, f64::INFINITY, 1e39] {
            assert!(!config(eps).accepts(priority));
        }
        for priority in [1e-30, -2.0, f32::MAX.into()] {
            assert!(config(eps).accepts(priority));
        }
    }
    assert!(config(1e-6).accepts(0.0));
    assert!(!config(0.0).accepts(0.0));
    assert!(!config(0.0).accepts(1e-60), "zero as f32");
}

#[test]
fn only_ready_transitions_are_sampled_from_compressed_frames() {
    for priority in [None, world::config(1, 1, 100, Some(0.6)).priority] {
        // Frame stacks leave steps inside a ring that must not be sampled: those that lost a
        // frame to wrap-around, and the fillers behind skipped frames.
        let ring = common::config(4, 24, true, 3, None, StorageMode::LinkedRing);
        let replay = Replay::new(ReplayConfig {
            capacity: ring.workers * ring.worker_capacity,
            workers: ring.workers,
            shards: 2,
            observations: ring.observations.clone(),
            action: ring.action.clone(),
            n_step: ring.n_step,
            horizon: ring.horizon,
            gamma: ring.gamma,
            window: ring.window,
            storage_mode: ring.storage_mode,
            priority,
            seed: 0,
        })
        .unwrap();
        let mut streams = Streams::new(ring.clone(), 0);
        for _ in 0..300 {
            streams.step().feed(|step| replay.add(0, step)).unwrap();
            let reference = &streams.reference;
            let ready: HashMap<i64, _> = (0..ring.workers)
                .flat_map(|worker| reference.held(worker).map(move |step| (worker, step)))
                .filter(|&(worker, step)| reference.is_ready(worker, step))
                .map(|(worker, step)| (reference.workers[worker][step].step.action, (worker, step)))
                .collect();
            assert_eq!(replay.len(), ready.len());
            if ready.is_empty() {
                continue;
            }
            let mut batch = Buffers::new(256, &ring.observations, &ring.action, None);
            replay
                .sample(0.4, false, batch.batch_rows(priority.is_some()))
                .unwrap();
            for row in 0..batch.rows {
                let (worker, step) = ready[&batch.action(row)];
                let window = reference.window(worker, step);
                let steps = &reference.workers[worker];
                let observation = &steps[step].step.observation;
                let next = &steps[window.last].step.next_observation;
                for (column, (observation, next)) in observation.iter().zip(next).enumerate() {
                    let at = row * observation.len()..(row + 1) * observation.len();
                    assert_eq!(&batch.observations[column][at.clone()], observation);
                    assert_eq!(&batch.next_observations[column][at], next);
                }
            }
        }
    }
}

/// Author: Claude (coding agent), for v0.2.
///
/// Learners such as SPR's auxiliary losses want unweighted batches from the prioritized buffer they
/// already have. Such draws must ignore the priorities entirely, across shards and inside them,
/// and must not disturb the prioritized draws that follow.
#[test]
fn uniform_draws_from_a_prioritized_buffer_ignore_the_priorities() {
    let replay = Replay::new(world::config(5, 3, 5 * 40, Some(1.0))).unwrap();
    for worker in 0..5 {
        for step in 0..12 + 25 * worker {
            let priority = if step % 3 == 0 { 1e3 } else { 1e-3 };
            world::add(&replay, worker, 1, step, Some(&[priority])).unwrap();
        }
    }
    let ready = replay.len();
    let mut counts = HashMap::new();
    let mut batch = world::buffers(600, replay.config());
    for _ in 0..1000 {
        replay.sample(0.4, true, batch.batch_rows(false)).unwrap();
        for row in 0..600 {
            *counts.entry(world::check_row(&batch, row)).or_insert(0.0) += 1.0;
        }
    }
    assert_eq!(counts.len(), ready);
    for (step, count) in counts {
        let frequency: f64 = count / 600_000.0;
        assert!(
            (frequency * ready as f64 - 1.0).abs() < 0.2,
            "{step:?}: {frequency}"
        );
    }
    let batch = sample(&replay, 600, 0.4);
    let heavy = (0..600).filter(|&row| world::check_row(&batch, row).1.is_multiple_of(3));
    assert!(heavy.count() > 590, "priorities steer again");
}

/// Author: Claude (coding agent), for v0.2.
///
/// A buffer without priorities draws uniformly whether or not the call asks for it, and asking must
/// not change the batch that a seed gives.
#[test]
fn asking_a_uniform_buffer_for_uniform_draws_changes_nothing() {
    let draw = |uniform| {
        let replay = filled(world::config(5, 3, 5 * 40, None), |_| 50);
        let mut batch = world::buffers(700, replay.config());
        replay
            .sample(0.4, uniform, batch.batch_rows(false))
            .unwrap();
        batch
    };
    assert_eq!(draw(false), draw(true));
}
