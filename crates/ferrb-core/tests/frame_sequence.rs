//! Author: Antigravity (coding agent), for compact rolling frame sequences (`Outcome::FrameSequence`).
//!
//! Verifies that gathering compressed image sequences as `length + n_frames` consecutive single
//! frames matches the uncompressed reference stacks bit for bit across episode boundaries,
//! worker tips, ring wraparound, skipped frames, both padding policies, and mixed vector columns.

mod common;

use common::{FRAMES, Harness, PIXELS, Recorded, config};
use ferrb_core::ring::RingConfig;
use ferrb_core::schema::{ColumnSpec, PadPolicy, StorageMode};
use ferrb_core::window::{Outcome, WindowRows};

/// Owned buffers for `Outcome::FrameSequence`, pre-filled with sentinel bytes so any missed write
/// is caught immediately.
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
