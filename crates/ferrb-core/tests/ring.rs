//! Slot metadata against the naive reference: readiness, n-step returns and targets.

mod common;

use std::collections::BTreeMap;
use std::sync::atomic::AtomicU32;

use common::{Harness, config};
use ferrb_core::ring::{
    FLAG_BOUNDARY, FLAG_TERMINATED, FLAG_TRUNCATED, FrameStackError, RingConfig, RingStore,
    SlotEvent, StepBatch, TARGET_BOUNDARY, TARGET_WORKER_TIP,
};
use ferrb_core::schema::{ColumnSpec, DType, PadPolicy, StorageMode, WindowSpec};

fn check(harness: &Harness, sampleable: &BTreeMap<u32, Option<f64>>) {
    let (ring, reference) = (&harness.ring, &harness.streams.reference);
    let mut ready = 0;
    for (worker, abs_step, slot) in harness.held() {
        let meta = ring.meta(slot);
        let recorded = &reference.workers[worker][abs_step];
        let context = format!("worker {worker} step {abs_step}: {meta:?}");
        assert_eq!(meta.abs_step, abs_step as u64, "{context}");
        assert_eq!(usize::from(meta.stack_depth), recorded.depth, "{context}");
        assert_eq!(meta.flags & FLAG_BOUNDARY != 0, recorded.ended, "{context}");
        assert_eq!(
            ring.is_ready(slot),
            reference.is_ready(worker, abs_step),
            "{context}"
        );
        assert_eq!(
            ring.is_ready(slot),
            sampleable.contains_key(&(slot as u32)),
            "{context}"
        );
        if !ring.is_ready(slot) {
            continue;
        }
        ready += 1;
        assert!(
            ring.candidate_steps(worker).contains(&(abs_step as u64)),
            "{context}"
        );
        assert_eq!(sampleable[&(slot as u32)], recorded.priority, "{context}");

        let window = reference.window(worker, abs_step);
        assert!(
            (f64::from(meta.nstep_reward) - window.reward).abs() < 1e-6,
            "{context}"
        );
        assert_eq!(meta.nstep_done == 1, window.done, "{context}");
        let newest = reference.workers[worker].len() - 1;
        let target = match reference.config.storage_mode {
            StorageMode::ExplicitNext => ring.slot(worker, window.last as u64) as u32,
            StorageMode::LinkedRing if reference.workers[worker][window.last].ended => {
                TARGET_BOUNDARY
            }
            StorageMode::LinkedRing if window.last == newest => TARGET_WORKER_TIP,
            StorageMode::LinkedRing => ring.slot(worker, window.last as u64 + 1) as u32,
        };
        assert_eq!(meta.target_slot, target, "{context}");
    }
    assert_eq!(ring.ready_count(), ready);
    assert_eq!(sampleable.len(), ready);
}

fn run(config: &RingConfig, steps: usize, seed: u64) {
    let mut harness = Harness::new(config.clone(), seed);
    let mut sampleable = BTreeMap::new();
    let mut started = vec![false; config.workers];
    for _ in 0..steps {
        harness.step();
        for event in &harness.events {
            match *event {
                SlotEvent::Ready { slot, priority } => {
                    sampleable.insert(slot, priority);
                }
                SlotEvent::Retired { slot } => {
                    assert!(
                        sampleable.remove(&slot).is_some(),
                        "slot {slot} was not sampleable"
                    );
                }
            }
        }
        check(&harness, &sampleable);
        // Samplers count on it: once a ring has something to sample, it never runs dry.
        for (worker, started) in started.iter_mut().enumerate() {
            let slots = worker * config.worker_capacity..(worker + 1) * config.worker_capacity;
            let ready = slots.clone().any(|slot| harness.ring.is_ready(slot));
            assert!(ready || !*started, "worker {worker} ran dry");
            *started = ready;
        }
    }
}

#[test]
fn metadata_matches_the_reference_at_every_step() {
    for compress in [false, true] {
        // v0.2 lets n-step returns and longer horizons share a ring, hence the last two.
        for (n_step, sequence) in [
            (1, None),
            (3, None),
            (5, None),
            (1, Some(1)),
            (1, Some(5)),
            (3, Some(5)),
            (2, Some(3)),
        ] {
            for storage_mode in [StorageMode::LinkedRing, StorageMode::ExplicitNext] {
                if compress && storage_mode == StorageMode::ExplicitNext {
                    continue;
                }
                let base = config(3, 1, compress, n_step, sequence, storage_mode);
                // The tightest ring allowed, and one that holds several episodes.
                for worker_capacity in [base.min_worker_capacity(), 64] {
                    for seed in 0..4 {
                        run(
                            &RingConfig {
                                worker_capacity,
                                ..base.clone()
                            },
                            400,
                            seed,
                        );
                    }
                }
            }
        }
    }
}

/// Scalar observations: step `t` goes from `t` to `t + 1`.
struct Line {
    ring: RingStore,
    births: AtomicU32,
}

impl Line {
    fn new(worker_capacity: usize, n_step: usize) -> Self {
        let scalar = |name: &str| ColumnSpec {
            name: name.into(),
            shape: vec![1],
            dtype: DType::F32,
            frame_stack: None,
        };
        Self {
            ring: RingStore::new(RingConfig {
                workers: 1,
                worker_capacity,
                observations: vec![scalar("unified_obs")],
                action: scalar("action"),
                n_step,
                horizon: n_step,
                gamma: 0.5,
                window: WindowSpec {
                    past_obs: 1,
                    pad_past: PadPolicy::RepeatFirst,
                },
                storage_mode: StorageMode::LinkedRing,
            }),
            births: AtomicU32::new(0),
        }
    }

    fn push(&mut self, from: f32, reward: f64, to: f32, terminated: bool, truncated: bool) {
        self.ring
            .record(
                0,
                0..1,
                &StepBatch {
                    observations: &[&from.to_le_bytes()],
                    actions: &[0; 4],
                    rewards: &[reward],
                    next_observations: &[&to.to_le_bytes()],
                    terminated: &[terminated],
                    truncated: &[truncated],
                    store_mask: None,
                    priorities: None,
                },
                &self.births,
                &mut Vec::new(),
            )
            .unwrap();
    }

    fn windows(&self, slots: std::ops::Range<usize>) -> Vec<(bool, f32, u8)> {
        slots
            .map(|slot| {
                let meta = self.ring.meta(slot);
                (self.ring.is_ready(slot), meta.nstep_reward, meta.nstep_done)
            })
            .collect()
    }
}

#[test]
fn termination_stops_the_bootstrap_and_truncation_does_not() {
    for (terminated, truncated, done) in [(true, false, 1), (false, true, 0), (true, true, 1)] {
        let mut line = Line::new(16, 3);
        line.push(0.0, 1.0, 1.0, false, false);
        line.push(1.0, 2.0, 2.0, false, false);
        assert_eq!(line.ring.ready_count(), 0, "no window is complete yet");
        line.push(2.0, 4.0, 3.0, terminated, truncated);
        // The whole tail is final, each window cut at the episode end.
        let expected = [
            (true, 1.0 + 1.0 + 1.0, done),
            (true, 2.0 + 2.0, done),
            (true, 4.0, done),
        ];
        assert_eq!(line.windows(0..3), expected);
        assert!((0..3).all(|slot| line.ring.meta(slot).target_slot == TARGET_BOUNDARY));
        let flags = line.ring.meta(2).flags & FLAG_BOUNDARY;
        assert_eq!(flags & FLAG_TERMINATED != 0, terminated);
        assert_eq!(flags & FLAG_TRUNCATED != 0, truncated);

        line.push(0.0, 8.0, 1.0, false, false);
        assert_eq!(
            line.ring.meta(3).episode_id,
            line.ring.meta(2).episode_id + 1
        );
        assert_eq!(
            line.windows(0..3),
            expected,
            "the next episode leaves the tail alone"
        );
    }
}

#[test]
fn an_unannounced_reset_truncates_the_running_episode() {
    let mut line = Line::new(16, 2);
    line.push(0.0, 1.0, 1.0, false, false);
    line.push(1.0, 2.0, 2.0, false, false);
    assert_eq!(line.ring.meta(0).target_slot, TARGET_WORKER_TIP);
    assert_eq!(line.windows(0..2), [(true, 2.0, 0), (false, 0.0, 0)]);

    line.push(100.0, 4.0, 101.0, false, false); // 2.0 was expected
    assert_eq!(
        line.windows(0..3),
        [(true, 2.0, 0), (true, 2.0, 0), (false, 0.0, 0)]
    );
    assert_eq!(line.ring.meta(0).target_slot, TARGET_BOUNDARY);
    assert_eq!(line.ring.meta(1).target_slot, TARGET_BOUNDARY);
    assert_eq!(line.ring.meta(1).flags & FLAG_BOUNDARY, FLAG_TRUNCATED);
    assert_eq!(line.ring.meta(2).episode_id, 1);
}

#[test]
fn a_new_step_becomes_the_target_of_the_window_that_waited_for_it() {
    let mut line = Line::new(16, 1);
    line.push(0.0, 1.0, 1.0, false, false);
    assert_eq!(line.ring.meta(0).target_slot, TARGET_WORKER_TIP);
    line.push(1.0, 1.0, 2.0, false, false);
    assert_eq!(line.ring.meta(0).target_slot, 1);
    assert_eq!(line.ring.meta(1).target_slot, TARGET_WORKER_TIP);
}

#[test]
fn masked_rows_leave_no_trace() {
    let mut line = Line::new(16, 1);
    line.push(0.0, 1.0, 1.0, false, false);
    let before = *line.ring.meta(0);
    line.ring
        .record(
            0,
            0..1,
            &StepBatch {
                observations: &[&9f32.to_le_bytes()],
                actions: &[0; 4],
                rewards: &[9.0],
                next_observations: &[&9f32.to_le_bytes()],
                terminated: &[true],
                truncated: &[false],
                store_mask: Some(&[false]),
                priorities: None,
            },
            &line.births,
            &mut Vec::new(),
        )
        .unwrap();
    assert_eq!(line.ring.ready_count(), 1);
    assert_eq!(line.ring.candidate_steps(0), 0..1);
    assert_eq!(format!("{before:?}"), format!("{:?}", line.ring.meta(0)));
    line.push(1.0, 1.0, 2.0, false, false);
    assert_eq!(
        line.ring.meta(1).birth_step,
        1,
        "the masked row consumed no insertion number"
    );
    assert_eq!(
        line.ring.meta(0).target_slot,
        1,
        "the stream continues across the masked row"
    );
}

#[test]
fn inconsistent_frame_stacks_are_rejected() {
    let config = config(1, 16, true, 1, None, StorageMode::LinkedRing);
    let mut ring = RingStore::new(config);
    let births = AtomicU32::new(0);
    let pixels = |frames: [u8; 4]| -> Vec<u8> { frames.repeat(common::PIXELS) };
    let mut push = |from: [u8; 4], to: [u8; 4]| {
        ring.record(
            0,
            0..1,
            &StepBatch {
                observations: &[&pixels(from), &[0; 12]],
                actions: &[0; 8],
                rewards: &[0.0],
                next_observations: &[&pixels(to), &[0; 12]],
                terminated: &[false],
                truncated: &[false],
                store_mask: None,
                priorities: None,
            },
            &births,
            &mut Vec::new(),
        )
    };
    assert_eq!(
        push([1, 2, 3, 4], [2, 3, 4, 5]),
        Err(FrameStackError::Discontinuous)
    );
    assert_eq!(
        push([1, 1, 1, 1], [1, 1, 2, 2]),
        Err(FrameStackError::NotShifted)
    );
    assert_eq!(push([1, 1, 1, 1], [1, 1, 1, 2]), Ok(()));
    assert_eq!(push([1, 1, 1, 2], [1, 1, 2, 3]), Ok(()));
    assert_eq!(
        push([9, 8, 7, 6], [8, 7, 6, 5]),
        Err(FrameStackError::Discontinuous)
    );
    assert_eq!(ring.ready_count(), 2, "rejected rows are not recorded");
}
