//! Authors: Antigravity and ksjung (tinker495). Exercise series layouts against independent recorded steps.
//!
//! Verifies that gathering compressed image sequences as `length + n_frames` consecutive single
//! frames matches the uncompressed reference stacks bit for bit across episode boundaries,
//! worker tips, ring wraparound, skipped frames, both padding policies, and mixed vector columns.

mod common;

use common::{Buffers, FRAMES, Harness, PIXELS, Recorded, Streams, config, world};
use ferrb_core::replay::{BatchRows, Replay};
use ferrb_core::ring::{RingConfig, StepBatch};
use ferrb_core::schema::{ColumnSpec, PadPolicy, StorageMode};
use ferrb_core::window::{Outcome, WindowRows};

/// Owned buffers for `Outcome::SeriesSequence`, pre-filled with sentinel bytes so any missed write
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
            outcome: Outcome::SeriesSequence {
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
    let frames = row_frames.as_chunks::<PIXELS>().0;
    for padding in &frames[len + FRAMES..] {
        assert_eq!(padding, &frames[len + FRAMES - 1], "{context}");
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
/// Protects `Outcome::SeriesSequence` against the uncompressed reference under `RepeatFirst` and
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

/// Author: ksjung (tinker495). Compare both compact transition endpoints to the uncompressed history,
/// including early boundaries, masked workers, skipped frames and disjoint n-step stacks.
#[test]
fn compact_transitions_preserve_both_endpoints() {
    for storage in [StorageMode::LinkedRing, StorageMode::ExplicitNext] {
        for n_step in [1, 2, 3, 4, 10] {
            for padding in [PadPolicy::RepeatFirst, PadPolicy::Zero] {
                let mut cfg = config(3, 16, true, n_step, None, storage);
                cfg.window.pad_past = padding;
                let mut harness = Harness::new(cfg, 42);
                for _ in 0..80 {
                    harness.step();
                    check_transitions(&harness);
                    check(&harness, 5);
                }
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
    let offset = match (reference.config.storage_mode, reference.config.n_step) {
        (StorageMode::LinkedRing, 1) => 1,
        _ => FRAMES,
    };
    let stride = (FRAMES + offset) * PIXELS;
    let state_bytes = reference.config.observations[1].row_bytes();
    let mut pixels = vec![0xaa; rows * stride];
    let mut state = vec![0xaa; rows * state_bytes * 2];
    let mut actions = vec![0; rows * size_of::<i64>()];
    let mut rewards = vec![0.0; rows];
    let mut terminateds = vec![0.0; rows];
    {
        let mut out = WindowRows {
            rows,
            observations: vec![&mut pixels, &mut state],
            actions: &mut actions,
            rewards: &mut rewards,
            outcome: Outcome::SeriesTransition {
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
        let frames = &pixels[row * stride..(row + 1) * stride];
        assert_eq!(stack_window(frames, 0), current.observation[0]);
        assert_eq!(stack_window(frames, offset), next[0]);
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

/// Author: ksjung (tinker495). Exercise the parallel path with over two MiB of compact observations.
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

/// Author: ksjung (tinker495). A full u8 history must stay full when the next step wraps the ring.
#[test]
fn maximum_stack_depth_saturates() {
    let mut cfg = world::config(1, 1, 260, None);
    cfg.observations = vec![ColumnSpec {
        name: "pixels".into(),
        shape: vec![1, 1, 1],
        dtype: ferrb_core::schema::DType::U8,
        frame_stack: Some(u8::MAX),
    }];
    cfg.window.past_obs = 255;
    let replay = Replay::new(cfg).unwrap();
    let mut current = [0; 255];
    for step in 0..300_i64 {
        let mut next = current;
        next.rotate_left(1);
        next[254] = (step + 1) as u8;
        replay
            .add(
                0,
                &StepBatch {
                    observations: &[&current],
                    actions: &step.to_le_bytes(),
                    rewards: &[0.0],
                    next_observations: &[&next],
                    terminated: &[false],
                    truncated: &[false],
                    store_mask: None,
                    priorities: None,
                },
            )
            .unwrap();
        current = next;
    }
    let cfg = replay.config();
    let mut out = FrameBuffers::new(32, &cfg.observations, &cfg.action, 3);
    replay
        .sample(
            0.4,
            true,
            BatchRows {
                window: out.window_rows(),
                priority: None,
            },
        )
        .unwrap();
    for (row, frames) in out.observations[0].as_chunks::<258>().0.iter().enumerate() {
        let first = out.action(3 * row) - 254;
        for (index, &value) in frames.iter().enumerate() {
            assert_eq!(value, (first + index as i64) as u8);
        }
    }
}

/// Author: ksjung (tinker495). Compressed explicit successors must preserve readiness and
/// both stacked layouts even when the next insertion retires a frame at minimum capacity.
#[test]
fn compressed_explicit_next_matches_recorded_steps() {
    for pad in [PadPolicy::RepeatFirst, PadPolicy::Zero] {
        for (n_step, horizon) in [(1, 1), (3, 5)] {
            let mut cfg = config(3, 1, true, n_step, Some(horizon), StorageMode::ExplicitNext);
            cfg.window.pad_past = pad;
            cfg.worker_capacity = cfg.min_worker_capacity();
            let mut harness = Harness::new(cfg, 37);
            for _ in 0..160 {
                harness.step();
                let ring = &harness.ring;
                let reference = &harness.streams.reference;
                let mut ready = 0;
                for (worker, step, slot) in harness.held() {
                    let expected = reference.is_ready(worker, step);
                    assert_eq!(ring.is_ready(slot), expected, "worker {worker} step {step}");
                    if expected {
                        ready += 1;
                        check_stacked(&harness, worker, step, slot as u32);
                    }
                }
                assert_eq!(ring.ready_count(), ready);
            }
        }
    }
}

fn check_stacked(harness: &Harness, worker: usize, step: usize, slot: u32) {
    let reference = &harness.streams.reference;
    let cfg = &reference.config;
    let history = &reference.workers[worker];
    let window = reference.window(worker, step);
    let mut transition = Buffers::new(1, &cfg.observations, &cfg.action, None);
    harness
        .ring
        .gather(&[slot], &mut transition.window_rows(), 0);
    assert_eq!(transition.observations, history[step].step.observation);
    assert_eq!(
        transition.next_observations,
        history[window.last].step.next_observation
    );
    assert_eq!(transition.action(0), history[step].step.action);
    assert_eq!(transition.rewards[0], window.reward as f32);
    assert_eq!(transition.terminateds[0], f32::from(u8::from(window.done)));

    let length = cfg.horizon + 2;
    let mut sequence = Buffers::new(1, &cfg.observations, &cfg.action, Some(length));
    harness.ring.gather(&[slot], &mut sequence.window_rows(), 0);
    let mut last = step;
    for i in 0..length {
        let filled = i == 0 || (!history[last].ended && last + 1 < history.len());
        if filled && i > 0 {
            last += 1;
        }
        let recorded = &history[last].step;
        assert_eq!(sequence.filled[i], filled);
        assert_eq!(sequence.action(i), recorded.action);
        assert_eq!(sequence.rewards[i], recorded.reward as f32);
        assert_eq!(sequence.sequence_terminateds[i], recorded.terminated);
        for (column, next) in sequence.observations.iter().zip(&recorded.next_observation) {
            let start = (i + 1) * next.len();
            assert_eq!(&column[start..start + next.len()], next);
        }
    }
    for (column, first) in sequence
        .observations
        .iter()
        .zip(&history[step].step.observation)
    {
        assert_eq!(&column[..first.len()], first);
    }
}

/// Author: ksjung (tinker495). Even one surplus byte must fail before a partial gather can
/// round down its row stride and silently leave a byte unwritten.
#[test]
#[should_panic(expected = "incorrect series column size")]
fn series_sequences_reject_partial_rows() {
    let cfg = config(1, 8, true, 1, None, StorageMode::LinkedRing);
    let mut out = FrameBuffers::new(2, &cfg.observations, &cfg.action, 3);
    out.observations[0].push(0);
    let mut harness = Harness::new(cfg, 12);
    while harness.ring.ready_count() == 0 {
        harness.step();
    }
    harness.ring.gather(&[0], &mut out.window_rows(), 1);
}

/// Author: ksjung (tinker495). With 1024 rows even the shorter five-frame transitions copy
/// 2.5 MiB. Parallel series draws must match stacked draws under both sampling policies.
#[test]
fn parallel_series_match_seeded_stacked_batches() {
    const WIDTH: usize = 512;
    const ROWS: usize = 1024;
    let mut cfg = world::config(1, 1, 64, Some(0.6));
    cfg.n_step = 1;
    cfg.horizon = 1;
    cfg.window.past_obs = FRAMES;
    cfg.observations = vec![ColumnSpec {
        name: "pixels".into(),
        shape: vec![1, WIDTH, 1],
        dtype: ferrb_core::schema::DType::U8,
        frame_stack: Some(FRAMES as u8),
    }];
    let stacked = Replay::new(cfg.clone()).unwrap();
    let series = Replay::new(cfg.clone()).unwrap();
    let mut current = [0; WIDTH * FRAMES];
    for t in 0..90_i64 {
        let mut next = current;
        for (i, pixel) in next.as_chunks_mut::<FRAMES>().0.iter_mut().enumerate() {
            pixel.rotate_left(1);
            pixel[FRAMES - 1] = (i + t as usize) as u8;
        }
        let priorities = [1.0 + (t % 7) as f64];
        let step = StepBatch {
            observations: &[&current],
            actions: &t.to_le_bytes(),
            rewards: &[t as f64],
            next_observations: &[&next],
            terminated: &[false],
            truncated: &[false],
            store_mask: None,
            priorities: Some(&priorities),
        };
        stacked.add(0, &step).unwrap();
        series.add(0, &step).unwrap();
        current = next;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for uniform in [false, true] {
        for length in [None, Some(5)] {
            let mut expected = Buffers::new(ROWS, &cfg.observations, &cfg.action, length);
            let mut actual = expected.clone();
            let stride = (FRAMES + length.unwrap_or(1)) * WIDTH;
            actual.observations[0].resize(ROWS * stride, 0xaa);
            stacked
                .sample(0.7, uniform, expected.batch_rows(!uniform))
                .unwrap();
            let mut batch = actual.batch_rows(!uniform);
            batch.window.outcome = match batch.window.outcome {
                Outcome::Transition { terminateds, .. } => {
                    Outcome::SeriesTransition { terminateds }
                }
                Outcome::Sequence {
                    length,
                    terminateds,
                    filled,
                } => Outcome::SeriesSequence {
                    length,
                    terminateds,
                    filled,
                },
                _ => unreachable!(),
            };
            assert!(batch.window.series_bytes().unwrap() > 2 << 20);
            pool.install(|| series.sample(0.7, uniform, batch)).unwrap();
            assert_eq!(actual.actions, expected.actions);
            assert_eq!(actual.rewards, expected.rewards);
            assert_eq!(actual.terminateds, expected.terminateds);
            assert_eq!(actual.sequence_terminateds, expected.sequence_terminateds);
            assert_eq!(actual.filled, expected.filled);
            assert_eq!(actual.indexes, expected.indexes);
            assert_eq!(actual.weights, expected.weights);
            for (row, frames) in actual.observations[0].chunks_exact(stride).enumerate() {
                let count = length.map_or(1, |k| {
                    expected.filled[row * k..(row + 1) * k]
                        .iter()
                        .filter(|&&v| v)
                        .count()
                });
                for t in 0..=count {
                    let (column, index) = match length {
                        Some(k) => (&expected.observations[0], row * (k + 1) + t),
                        None if t == 0 => (&expected.observations[0], row),
                        None => (&expected.next_observations[0], row),
                    };
                    let start = index * WIDTH * FRAMES;
                    let image = &column[start..start + WIDTH * FRAMES];
                    for (i, pixel) in image.as_chunks::<FRAMES>().0.iter().enumerate() {
                        let rebuilt: [u8; FRAMES] =
                            std::array::from_fn(|j| frames[(t + j) * WIDTH + i]);
                        assert_eq!(*pixel, rebuilt);
                    }
                }
            }
        }
    }
}
