//! Author: Antigravity (coding agent), for compact rolling frame sequences (`Outcome::FrameSequence`).
//!
//! Verifies that gathering compressed image sequences as `length + n_frames` consecutive single
//! frames matches the uncompressed reference stacks bit for bit across episode boundaries,
//! worker tips, ring wraparound, skipped frames, both padding policies, and mixed vector columns.

mod common;

use common::{FRAMES, Harness, PIXELS, Recorded, Streams, config, world};
use ferrb_core::replay::{BatchRows, Replay};
use ferrb_core::ring::RingConfig;
use ferrb_core::schema::{ColumnSpec, PadPolicy, StorageMode};
use ferrb_core::window::{Outcome, WindowRows};

/// Owned buffers for `Outcome::FrameSequence`, pre-filled with sentinel bytes so any missed write
/// is caught immediately.
#[derive(PartialEq)]
struct FrameBuffers {
    rows: usize,
    length: usize,
    action_bytes: usize,
    observations: Vec<Vec<u8>>,
    actions: Vec<u8>,
    rewards: Vec<f32>,
    terminateds: Vec<bool>,
    filled: Vec<bool>,
}

impl FrameBuffers {
    fn new(rows: usize, observations: &[ColumnSpec], action: &ColumnSpec, length: usize) -> Self {
        let steps = rows * length;
        let obs_buffers = observations
            .iter()
            .map(|spec| vec![0xAA; rows * (length + spec.stack_len()) * spec.row_bytes()])
            .collect();
        Self {
            rows,
            length,
            action_bytes: action.row_bytes(),
            observations: obs_buffers,
            actions: vec![0xAA; steps * action.row_bytes()],
            rewards: vec![-7.0; steps],
            terminateds: vec![true; steps],
            filled: vec![true; steps],
        }
    }

    fn window_rows(&mut self) -> WindowRows<'_> {
        WindowRows {
            rows: self.rows,
            observations: self
                .observations
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect(),
            actions: &mut self.actions,
            rewards: &mut self.rewards,
            outcome: Outcome::FrameSequence {
                length: self.length,
                terminateds: &mut self.terminateds,
                filled: &mut self.filled,
            },
        }
    }

    fn action(&self, at: usize) -> i64 {
        let bytes = &self.actions[at * self.action_bytes..(at + 1) * self.action_bytes];
        i64::from_le_bytes(bytes.try_into().unwrap())
    }
}

/// Rebuilds an interleaved `(H, W, F)` stack from `FRAMES` consecutive single-channel frames.
fn stack_window(row_frames: &[u8], offset: usize) -> Vec<u8> {
    let slices: Vec<_> = (0..FRAMES)
        .map(|k| {
            let start = (offset + k) * PIXELS;
            &row_frames[start..start + PIXELS]
        })
        .collect();
    (0..PIXELS)
        .flat_map(|pixel| slices.iter().map(move |frame| frame[pixel]))
        .collect()
}

fn check(harness: &Harness, length: usize) {
    let (ring, reference) = (&harness.ring, &harness.streams.reference);
    let picks: Vec<_> = harness
        .held()
        .filter(|&(.., slot)| ring.is_ready(slot))
        .collect();
    if picks.is_empty() {
        return;
    }
    let slots: Vec<u32> = picks.iter().map(|&(.., slot)| slot as u32).collect();
    let cfg = &reference.config;
    let mut buffers = FrameBuffers::new(slots.len(), &cfg.observations, &cfg.action, length);
    {
        // Exercise both `split_first` and nonzero `first_row` gather offsets.
        let mut rest = buffers.window_rows();
        let (chunk, tail) = slots.split_at(slots.len() / 3);
        if !chunk.is_empty() {
            ring.gather(chunk, &mut rest.split_first(chunk.len()), 0);
        }
        let (left, right) = tail.split_at(tail.len() / 2);
        ring.gather(right, &mut rest, left.len());
        ring.gather(left, &mut rest, 0);
    }

    let frame_row_stride = (length + FRAMES) * PIXELS;
    let state_bytes = cfg.observations[1].row_bytes();
    for (row, &(worker, abs_step, _)) in picks.iter().enumerate() {
        let steps = &reference.workers[worker][abs_step..];
        let context = format!("worker {worker} step {abs_step} len {length}");
        check_row(
            &buffers,
            row,
            steps,
            length,
            frame_row_stride,
            state_bytes,
            &context,
        );
    }
}

fn check_row(
    out: &FrameBuffers,
    row: usize,
    steps: &[Recorded],
    depth: usize,
    frame_row_stride: usize,
    state_bytes: usize,
    context: &str,
) {
    let len = steps
        .iter()
        .take(depth)
        .position(|step| step.ended)
        .map_or(depth.min(steps.len()), |end| end + 1);
    let row_frames = &out.observations[0][row * frame_row_stride..(row + 1) * frame_row_stride];
    // Every valid timestep 0..=len must reconstruct the exact stacked observation.
    for offset in 0..=len {
        let expected = match steps.get(offset) {
            Some(recorded) if offset < len => &recorded.step.observation[0],
            _ => &steps[len - 1].step.next_observation[0],
        };
        assert_eq!(&stack_window(row_frames, offset), expected, "{context}");
    }
    // Padding frames after the final valid frame must repeat the final valid frame.
    let final_frame_idx = len + FRAMES - 1;
    let final_frame = &row_frames[final_frame_idx * PIXELS..(final_frame_idx + 1) * PIXELS];
    for padding in len + FRAMES..depth + FRAMES {
        assert_eq!(
            &row_frames[padding * PIXELS..(padding + 1) * PIXELS],
            final_frame,
            "{context}"
        );
    }
    // Non-stacked state column keeps length + 1 observations matching stacked sequences.
    for offset in 0..=depth {
        let expected = match steps.get(offset) {
            Some(recorded) if offset < len => &recorded.step.observation[1],
            _ => &steps[len - 1].step.next_observation[1],
        };
        let at = row * (depth + 1) + offset;
        assert_eq!(
            &out.observations[1][at * state_bytes..(at + 1) * state_bytes],
            expected,
            "{context}"
        );
    }
    for offset in 0..depth {
        let at = row * depth + offset;
        let step = &steps[offset.min(len - 1)].step;
        assert_eq!(out.filled[at], offset < len, "{context}");
        assert_eq!(out.action(at), step.action, "{context}");
        assert_eq!(out.rewards[at], step.reward as f32, "{context}");
        assert_eq!(out.terminateds[at], step.terminated, "{context}");
    }
}

/// Author: Antigravity (coding agent).
///
/// Protects `Outcome::FrameSequence` against the uncompressed reference under `RepeatFirst` and
/// `Zero` padding, wraparound capacities, and sequence lengths both within and beyond `horizon`.
#[test]
fn unstacked_frame_sequences_match_the_reference() {
    let lengths = [1, 2, 4, 7, 15];
    for pad_past in [PadPolicy::RepeatFirst, PadPolicy::Zero] {
        for (n_step, horizon) in [(1, 1), (1, 5), (3, 5)] {
            let mut base = config(3, 1, true, n_step, Some(horizon), StorageMode::LinkedRing);
            base.window.pad_past = pad_past;
            for worker_capacity in [base.min_worker_capacity(), 48] {
                for seed in 0..4 {
                    let mut harness = Harness::new(
                        RingConfig {
                            worker_capacity,
                            ..base.clone()
                        },
                        seed,
                    );
                    for _ in 0..160 {
                        harness.step();
                        for &length in &lengths {
                            check(&harness, length);
                        }
                    }
                }
            }
        }
    }
}

/// Author: Codex. Compare both compact transition endpoints to the uncompressed history,
/// including early boundaries, masked workers, skipped frames and disjoint n-step stacks.
#[test]
fn compact_transitions_preserve_both_endpoints() {
    for n_step in [1, 3, FRAMES, FRAMES + 3] {
        for padding in [PadPolicy::RepeatFirst, PadPolicy::Zero] {
            let mut cfg = config(3, 16, true, n_step, None, StorageMode::LinkedRing);
            cfg.window.pad_past = padding;
            let mut harness = Harness::new(cfg, 42);
            for _ in 0..80 {
                harness.step();
                check_transitions(&harness);
            }
        }
    }
}

fn check_transitions(harness: &Harness) {
    let (ring, reference) = (&harness.ring, &harness.streams.reference);
    let picks: Vec<_> = harness
        .held()
        .filter(|&(worker, step, _)| reference.is_ready(worker, step))
        .collect();
    let rows = picks.len();
    if rows == 0 {
        return;
    }
    let slots: Vec<_> = picks.iter().map(|&(.., slot)| slot as u32).collect();
    let stride = (FRAMES + FRAMES.min(reference.config.n_step)) * PIXELS;
    let state_bytes = reference.config.observations[1].row_bytes();
    let mut pixels = vec![0xaa; rows * stride];
    let mut state = vec![0xaa; rows * state_bytes * 2];
    let mut offsets = vec![0; rows];
    let mut actions = vec![0; rows * size_of::<i64>()];
    let mut rewards = vec![0.0; rows];
    let mut terminateds = vec![0.0; rows];
    {
        let mut out = WindowRows {
            rows,
            observations: vec![&mut pixels, &mut state],
            actions: &mut actions,
            rewards: &mut rewards,
            outcome: Outcome::FrameTransition {
                frame_offsets: &mut offsets,
                terminateds: &mut terminateds,
            },
        };
        let (head, tail) = slots.split_at(rows / 3);
        if !head.is_empty() {
            ring.gather(head, &mut out.split_first(head.len()), 0);
        }
        let mid = tail.len() / 2;
        ring.gather(&tail[mid..], &mut out, mid);
        ring.gather(&tail[..mid], &mut out, 0);
    }
    for (row, &(worker, step, _)) in picks.iter().enumerate() {
        let window = reference.window(worker, step);
        let history = &reference.workers[worker];
        let current = &history[step].step;
        let next = &history[window.last].step.next_observation;
        let offset = (window.last + 1 - step).min(FRAMES);
        let frames = &pixels[row * stride..(row + 1) * stride];
        assert_eq!(usize::from(offsets[row]), offset);
        assert_eq!(stack_window(frames, 0), current.observation[0]);
        assert_eq!(stack_window(frames, offset), next[0]);
        let end = (FRAMES + offset) * PIXELS;
        for pad in frames[end..].as_chunks::<PIXELS>().0 {
            assert_eq!(pad, &frames[end - PIXELS..end]);
        }
        let at = 2 * row * state_bytes;
        assert_eq!(&state[at..at + state_bytes], &current.observation[1]);
        assert_eq!(&state[at + state_bytes..at + 2 * state_bytes], &next[1]);
        let at = row * size_of::<i64>();
        let action = current.action.to_le_bytes();
        assert_eq!(&actions[at..at + size_of::<i64>()], &action);
        assert_eq!(terminateds[row], f32::from(u8::from(window.done)));
        assert!((f64::from(rewards[row]) - window.reward).abs() < 1e-6);
    }
}

/// Author: Codex. Exercise the parallel path with over two MiB of compact observations.
/// Changing the number of gather threads must leave each worker's pixels and labels intact.
#[test]
fn compact_sequences_are_independent_of_thread_count() {
    let draw = |threads| {
        let ring = config(3, 64, true, 3, None, StorageMode::LinkedRing);
        let mut cfg = world::config(3, 2, 3 * 64, None);
        cfg.observations = ring.observations.clone();
        cfg.window = ring.window;
        let replay = Replay::new(cfg).unwrap();
        let mut streams = Streams::new(ring, 7);
        for _ in 0..90 {
            streams.step().feed(|step| replay.add(0, step)).unwrap();
        }
        let cfg = replay.config();
        let mut out = FrameBuffers::new(2048, &cfg.observations, &cfg.action, 64);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let batch = BatchRows {
                window: out.window_rows(),
                priority: None,
            };
            replay.sample(0.4, true, batch).unwrap();
        });
        out
    };
    assert!(draw(1) == draw(3));
}
