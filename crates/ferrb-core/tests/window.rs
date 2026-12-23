//! Gathered windows, bit for bit, against the uncompressed reference.

mod common;

use common::{Harness, Recorded, config};
use ferrb_core::ring::RingConfig;
use ferrb_core::schema::{PadPolicy, StorageMode, WindowSpec};
use ferrb_core::window::{Outcome, WindowRows};

/// Owned output buffers for the harness schema.
struct Buffers {
    observations: [Vec<u8>; 2],
    actions: Vec<u8>,
    rewards: Vec<f32>,
    next_observations: [Vec<u8>; 2],
    terminateds: Vec<f32>,
    sequence_terminateds: Vec<bool>,
    filled: Vec<bool>,
}

const OBSERVATION_BYTES: [usize; 2] = [common::PIXELS * common::FRAMES, 12];

fn columns(buffers: &mut [Vec<u8>; 2]) -> Vec<&mut [u8]> {
    buffers.iter_mut().map(Vec::as_mut_slice).collect()
}

impl Buffers {
    fn new(rows: usize, window: &WindowSpec) -> Self {
        // Garbage, so that a skipped write shows.
        let steps = window.future_steps + usize::from(window.mask_future);
        let filler = |count: usize| OBSERVATION_BYTES.map(|bytes| vec![0xAA; count * bytes]);
        Self {
            observations: filler(rows * steps),
            actions: vec![0xAA; rows * window.future_steps * 8],
            rewards: vec![f32::NAN; rows * window.future_steps],
            next_observations: filler(rows),
            terminateds: vec![f32::NAN; rows],
            sequence_terminateds: vec![true; rows * window.future_steps],
            filled: vec![true; rows * window.future_steps],
        }
    }

    fn rows(&mut self, rows: usize, window: &WindowSpec) -> WindowRows<'_> {
        WindowRows {
            rows,
            observations: columns(&mut self.observations),
            actions: &mut self.actions,
            rewards: &mut self.rewards,
            outcome: if window.mask_future {
                Outcome::Sequence {
                    terminateds: &mut self.sequence_terminateds,
                    filled: &mut self.filled,
                }
            } else {
                Outcome::Transition {
                    next_observations: columns(&mut self.next_observations),
                    terminateds: &mut self.terminateds,
                }
            },
        }
    }

    fn action(&self, at: usize) -> i64 {
        i64::from_le_bytes(self.actions[at * 8..(at + 1) * 8].try_into().unwrap())
    }
}

/// Row `at` of every observation column equals `expected`.
fn assert_observation(buffers: &[Vec<u8>; 2], at: usize, expected: &[Vec<u8>; 2], context: &str) {
    for ((buffer, bytes), expected) in buffers.iter().zip(OBSERVATION_BYTES).zip(expected) {
        assert_eq!(&buffer[at * bytes..(at + 1) * bytes], expected, "{context}");
    }
}

/// Gathers every sampleable step in one batch and compares it with the reference.
fn check(harness: &Harness) {
    let (ring, reference) = (&harness.ring, &harness.reference);
    let window = reference.config.window;
    let picks: Vec<_> = harness
        .held()
        .filter(|&(.., slot)| ring.is_ready(slot))
        .collect();
    if picks.is_empty() {
        return;
    }
    let slots: Vec<u32> = picks.iter().map(|&(.., slot)| slot as u32).collect();
    let mut buffers = Buffers::new(slots.len(), &window);
    {
        // Through every entry point: a split-off chunk, then two runs inside the rest.
        let mut rest = buffers.rows(slots.len(), &window);
        let (chunk, tail) = slots.split_at(slots.len() / 3);
        if !chunk.is_empty() {
            ring.gather(chunk, &mut rest.split_first(chunk.len()), 0);
        }
        let (left, right) = tail.split_at(tail.len() / 2);
        ring.gather(right, &mut rest, left.len());
        ring.gather(left, &mut rest, 0);
    }
    for (row, &(worker, abs_step, _)) in picks.iter().enumerate() {
        let steps = &reference.workers[worker];
        let context = format!("worker {worker} step {abs_step} of {}", steps.len());
        if window.mask_future {
            check_sequence(
                &buffers,
                row,
                &steps[abs_step..],
                window.future_steps,
                &context,
            );
            continue;
        }
        let step = &steps[abs_step].step;
        assert_observation(&buffers.observations, row, &step.observation, &context);
        assert_eq!(buffers.action(row), step.action, "{context}");
        let expected = reference.window(worker, abs_step);
        assert!(
            (f64::from(buffers.rewards[row]) - expected.reward).abs() < 1e-6,
            "{context}"
        );
        assert_eq!(
            buffers.terminateds[row],
            f32::from(u8::from(expected.done)),
            "{context}"
        );
        let successor = &steps[expected.last].step.next_observation;
        assert_observation(&buffers.next_observations, row, successor, &context);
    }
}

fn check_sequence(out: &Buffers, row: usize, steps: &[Recorded], depth: usize, context: &str) {
    let len = steps
        .iter()
        .take(depth)
        .position(|step| step.ended)
        .map_or(depth, |end| end + 1);
    for offset in 0..=depth {
        let expected = match steps.get(offset) {
            Some(recorded) if offset < len => &recorded.step.observation,
            _ => &steps[len - 1].step.next_observation,
        };
        assert_observation(
            &out.observations,
            row * (depth + 1) + offset,
            expected,
            context,
        );
    }
    for offset in 0..depth {
        let at = row * depth + offset;
        let step = &steps[offset.min(len - 1)].step;
        assert_eq!(out.filled[at], offset < len, "{context}");
        assert_eq!(out.action(at), step.action, "{context}");
        assert_eq!(out.rewards[at], step.reward as f32, "{context}");
        assert_eq!(out.sequence_terminateds[at], step.terminated, "{context}");
    }
}

fn run(config: &RingConfig, steps: usize, seed: u64) {
    let mut harness = Harness::new(config.clone(), seed);
    for _ in 0..steps {
        harness.step();
        check(&harness);
    }
}

fn for_each_ring(base: &RingConfig, steps: usize) {
    for worker_capacity in [base.min_worker_capacity(), 48] {
        for seed in 0..4 {
            run(
                &RingConfig {
                    worker_capacity,
                    ..base.clone()
                },
                steps,
                seed,
            );
        }
    }
}

#[test]
fn transitions_match_the_uncompressed_reference() {
    for n_step in [1, 3, 5] {
        for_each_ring(
            &config(3, 1, false, n_step, None, StorageMode::LinkedRing),
            300,
        );
        for_each_ring(
            &config(3, 1, false, n_step, None, StorageMode::ExplicitNext),
            300,
        );
    }
}

#[test]
fn compressed_frame_stacks_match_the_uncompressed_reference() {
    for n_step in [1, 3, 5] {
        for pad_past in [PadPolicy::RepeatFirst, PadPolicy::Zero] {
            let mut config = config(3, 1, true, n_step, None, StorageMode::LinkedRing);
            config.window.pad_past = pad_past;
            for_each_ring(&config, 300);
        }
    }
}

#[test]
fn sequences_match_the_reference() {
    for depth in [1, 2, 5] {
        for_each_ring(
            &config(3, 1, false, 1, Some(depth), StorageMode::LinkedRing),
            300,
        );
        for_each_ring(
            &config(3, 1, false, 1, Some(depth), StorageMode::ExplicitNext),
            300,
        );
        for_each_ring(
            &config(3, 1, true, 1, Some(depth), StorageMode::LinkedRing),
            300,
        );
    }
}
