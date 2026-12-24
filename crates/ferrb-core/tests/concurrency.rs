//! Eight actors write while a learner samples and updates priorities.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use common::world;
use ferrb_core::replay::Replay;

const ACTORS: usize = 8;
const WORKERS_PER_ACTOR: usize = 2;
const WORKERS: usize = ACTORS * WORKERS_PER_ACTOR;
const STEPS: usize = 20_000;

/// Records every step of the workers of `actor`.
fn act(replay: &Replay, actor: usize) {
    for step in 0..STEPS {
        for worker in actor * WORKERS_PER_ACTOR..(actor + 1) * WORKERS_PER_ACTOR {
            world::add(replay, worker, 1, step, None).unwrap();
        }
    }
}

/// Samples and updates until the actors are done, checking every row, and counts the batches.
fn learn(replay: &Replay, running: &AtomicUsize) -> usize {
    let prioritized = replay.config().priority.is_some();
    // One size is gathered on this thread, the other on the thread pool.
    let mut buffers = [64, 1024].map(|rows| world::buffers(rows, replay.config()));
    let mut batches = 0;
    while running.load(Ordering::Acquire) > 0 || batches < 10 {
        let batch = &mut buffers[batches % 2];
        if replay
            .sample(0.4, false, batch.batch_rows(prioritized))
            .is_err()
        {
            continue;
        }
        for row in 0..batch.rows {
            world::check_row(batch, row);
        }
        if prioritized {
            assert!(
                batch
                    .weights
                    .iter()
                    .all(|weight| *weight > 0.0 && *weight <= 1.0)
            );
            let errors: Vec<_> = (0..batch.rows)
                .map(|row| ((row * 31 + batches) % 97) as f64)
                .collect();
            replay.update_priorities(&batch.indexes, &errors).unwrap();
        }
        batches += 1;
    }
    batches
}

fn stress(shards: usize, alpha: Option<f64>) {
    let (done, finished) = mpsc::channel();
    let scenario = std::thread::spawn(move || {
        // Rings of 64 steps, so that every sampled slot is about to be overwritten.
        let config = world::config(WORKERS, shards, WORKERS * 64, alpha);
        let replay = Replay::new(config.clone()).unwrap();
        let running = AtomicUsize::new(ACTORS);
        let batches = std::thread::scope(|scope| {
            for actor in 0..ACTORS {
                let (replay, running) = (&replay, &running);
                scope.spawn(move || {
                    act(replay, actor);
                    running.fetch_sub(1, Ordering::Release);
                });
            }
            scope.spawn(|| learn(&replay, &running)).join().unwrap()
        });
        println!(
            "{shards} shards: {batches} batches during {} adds",
            WORKERS * STEPS
        );

        let sequential = Replay::new(config).unwrap();
        (0..ACTORS).for_each(|actor| act(&sequential, actor));
        assert_eq!(replay.len(), sequential.len());
        done.send(()).unwrap();
    });
    match finished.recv_timeout(Duration::from_secs(60)) {
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("deadlock"),
        // A disconnected channel means the scenario panicked; joining shows why.
        _ => scenario.join().unwrap(),
    }
}

#[test]
fn one_shard_per_worker() {
    stress(WORKERS, Some(0.6));
}

#[test]
fn actors_contending_for_shards() {
    stress(3, Some(0.6));
}

#[test]
fn everyone_on_one_shard() {
    stress(1, Some(0.6));
}

#[test]
fn uniform_sampling_under_writes() {
    stress(4, None);
}
