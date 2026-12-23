//! Gathered windows, bit for bit, against the uncompressed reference.

mod common;

use common::{Buffers, Harness, Recorded, config};
use ferrb_core::ring::RingConfig;
use ferrb_core::schema::{PadPolicy, StorageMode};

/// Row `at` of every observation column equals `expected`.
fn assert_observation(buffers: &[Vec<u8>], at: usize, expected: &[Vec<u8>; 2], context: &str) {
    for (buffer, expected) in buffers.iter().zip(expected) {
        let bytes = expected.len();
        assert_eq!(&buffer[at * bytes..(at + 1) * bytes], expected, "{context}");
    }
}

/// Gathers every sampleable step in one batch and compares it with the reference.
fn check(harness: &Harness) {
    let (ring, reference) = (&harness.ring, &harness.streams.reference);
    let window = reference.config.window;
    let picks: Vec<_> = harness
        .held()
        .filter(|&(.., slot)| ring.is_ready(slot))
        .collect();
    if picks.is_empty() {
        return;
    }
    let slots: Vec<u32> = picks.iter().map(|&(.., slot)| slot as u32).collect();
    let config = &reference.config;
    let mut buffers = Buffers::new(slots.len(), &config.observations, &config.action, &window);
    {
        // Through every entry point: a split-off chunk, then two runs inside the rest.
        let mut rest = buffers.window_rows();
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
