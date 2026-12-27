//! Rebuilds what a sample shows from the slots of a ring: transitions with their n-step
//! successor, frame stacks, and sequences of any length.

use std::ops::Range;

use crate::frames::FrameLayout;
use crate::ring::{
    FLAG_BOUNDARY, FLAG_TERMINATED, ObservationColumn, RingStore, TARGET_BOUNDARY,
    TARGET_WORKER_TIP,
};
use crate::schema::{PadPolicy, StorageMode};
use crate::storage::ColumnStore;

/// Output buffers of a batch. Each holds `rows` rows, in the same order.
#[derive(Debug)]
pub struct WindowRows<'a> {
    pub rows: usize,
    /// One buffer per observation column: a stacked observation per row, `length + 1` of them,
    /// or `length + stack_len` single frames for `Outcome::FrameSequence`.
    pub observations: Vec<&'a mut [u8]>,
    pub actions: &'a mut [u8],
    pub rewards: &'a mut [f32],
    pub outcome: Outcome<'a>,
}

#[derive(Debug)]
pub enum Outcome<'a> {
    /// Single transitions, whose reward and successor span the n-step window.
    Transition {
        next_observations: Vec<&'a mut [u8]>,
        terminateds: &'a mut [f32],
    },
    /// `length` consecutive steps with their own rewards. Past an episode end, or past the newest
    /// step of the worker, `filled` is false and the last real step repeats, so the observation at
    /// the first unfilled index is still what it led to.
    Sequence {
        length: usize,
        terminateds: &'a mut [bool],
        filled: &'a mut [bool],
    },
    /// Like `Sequence`, except frame-stacked observation columns hold `length + n_frames`
    /// consecutive single frames instead of `length + 1` interleaved stacks. Past the final valid
    /// step, the last real frame repeats.
    FrameSequence {
        length: usize,
        terminateds: &'a mut [bool],
        filled: &'a mut [bool],
    },
}

/// Splits `buffer`, holding `rows` rows, after its first `count` rows.
fn take_rows<'a, T>(buffer: &mut &'a mut [T], rows: usize, count: usize) -> &'a mut [T] {
    let stride = buffer.len() / rows;
    let (taken, rest) = std::mem::take(buffer).split_at_mut(count * stride);
    *buffer = rest;
    taken
}

impl<'a> WindowRows<'a> {
    /// Removes the first `count` rows and returns them.
    pub fn split_first(&mut self, count: usize) -> WindowRows<'a> {
        let rows = self.rows;
        let take_columns = |columns: &mut Vec<&'a mut [u8]>| {
            columns
                .iter_mut()
                .map(|column| take_rows(column, rows, count))
                .collect()
        };
        let observations = take_columns(&mut self.observations);
        let outcome = match &mut self.outcome {
            Outcome::Transition {
                next_observations,
                terminateds,
            } => Outcome::Transition {
                next_observations: take_columns(next_observations),
                terminateds: take_rows(terminateds, rows, count),
            },
            Outcome::Sequence {
                length,
                terminateds,
                filled,
            } => Outcome::Sequence {
                length: *length,
                terminateds: take_rows(terminateds, rows, count),
                filled: take_rows(filled, rows, count),
            },
            Outcome::FrameSequence {
                length,
                terminateds,
                filled,
            } => Outcome::FrameSequence {
                length: *length,
                terminateds: take_rows(terminateds, rows, count),
                filled: take_rows(filled, rows, count),
            },
        };
        let first = WindowRows {
            rows: count,
            observations,
            actions: take_rows(&mut self.actions, rows, count),
            rewards: take_rows(&mut self.rewards, rows, count),
            outcome,
        };
        self.rows -= count;
        first
    }
}

/// Rows `range` of a buffer holding `rows` rows.
fn select<T>(buffer: &mut [T], rows: usize, range: Range<usize>) -> &mut [T] {
    let stride = buffer.len() / rows;
    &mut buffer[range.start * stride..range.end * stride]
}

impl RingStore {
    /// Writes the windows of the ready `slots` to consecutive rows of `out` from `first_row` on.
    pub fn gather(&self, slots: &[u32], out: &mut WindowRows<'_>, first_row: usize) {
        debug_assert!(slots.iter().all(|&slot| self.is_ready(slot as usize)));
        let (rows, range) = (out.rows, first_row..first_row + slots.len());
        let actions = select(out.actions, rows, range.clone());
        let rewards = select(out.rewards, rows, range.clone());
        // Frames of the stack being rebuilt; reused across rows.
        let mut frames = Vec::with_capacity(self.config.window.past_obs);
        let (length, stack_frames, terminateds, filled) = match &mut out.outcome {
            Outcome::Transition {
                next_observations,
                terminateds,
            } => {
                for (column, buffer) in self.observations.iter().zip(&mut out.observations) {
                    let dst = select(buffer, rows, range.clone());
                    if column.stack.is_none() {
                        column.rows.gather_rows(slots, dst);
                        continue;
                    }
                    for (&slot, dst) in slots.iter().zip(dst.chunks_exact_mut(column.bytes())) {
                        self.write_observation(column, slot as usize, &mut frames, dst);
                    }
                }
                for (column, buffer) in self.observations.iter().zip(next_observations) {
                    let dst = select(buffer, rows, range.clone());
                    for (&slot, dst) in slots.iter().zip(dst.chunks_exact_mut(column.bytes())) {
                        let target = self.meta[slot as usize].target_slot;
                        self.write_successor(column, slot as usize, target, &mut frames, dst);
                    }
                }
                self.actions.gather_rows(slots, actions);
                let terminateds = select(terminateds, rows, range);
                for ((&slot, reward), terminated) in slots.iter().zip(rewards).zip(terminateds) {
                    let meta = &self.meta[slot as usize];
                    *reward = meta.nstep_reward;
                    *terminated = f32::from(meta.nstep_done);
                }
                return;
            }
            Outcome::Sequence {
                length,
                terminateds,
                filled,
            } => (*length, true, terminateds, filled),
            Outcome::FrameSequence {
                length,
                terminateds,
                filled,
            } => (*length, false, terminateds, filled),
        };
        let lengths: Vec<_> = slots
            .iter()
            .map(|&slot| self.filled_steps(slot as usize, length))
            .collect();
        for (column, buffer) in self.observations.iter().zip(&mut out.observations) {
            let dst = select(buffer, rows, range.clone());
            if !stack_frames && let Some(layout) = column.stack {
                debug_assert_eq!(layout.frames, self.config.window.past_obs);
                let frame_bytes = column.rows.row_bytes();
                let total_frames = length + layout.frames;
                let sequences = dst.chunks_exact_mut(total_frames * frame_bytes);
                for ((&slot, &len), dst) in slots.iter().zip(&lengths).zip(sequences) {
                    let mut cursor = 0;
                    for frame in self.stack_frames(column, slot as usize) {
                        dst[cursor..cursor + frame_bytes].copy_from_slice(frame);
                        cursor += frame_bytes;
                    }
                    for step in 1..len {
                        let next = self.later(slot as usize, step);
                        dst[cursor..cursor + frame_bytes]
                            .copy_from_slice(column.rows.read_row(next));
                        cursor += frame_bytes;
                    }
                    let last = self.later(slot as usize, len - 1);
                    self.write_successor_frame(
                        column,
                        layout,
                        last,
                        self.step_target(last),
                        &mut dst[cursor..cursor + frame_bytes],
                    );
                    let final_frame = cursor..cursor + frame_bytes;
                    for padding in len + layout.frames..total_frames {
                        dst.copy_within(final_frame.clone(), padding * frame_bytes);
                    }
                }
                continue;
            }
            let bytes = column.bytes();
            let sequences = dst.chunks_exact_mut((length + 1) * bytes);
            for ((&slot, &len), dst) in slots.iter().zip(&lengths).zip(sequences) {
                for (step, dst) in dst.chunks_exact_mut(bytes).take(len).enumerate() {
                    let slot = self.later(slot as usize, step);
                    self.write_observation(column, slot, &mut frames, dst);
                }
                let last = self.later(slot as usize, len - 1);
                let after = len * bytes..(len + 1) * bytes;
                self.write_successor(
                    column,
                    last,
                    self.step_target(last),
                    &mut frames,
                    &mut dst[after.clone()],
                );
                for padding in len + 1..=length {
                    dst.copy_within(after.clone(), padding * bytes);
                }
            }
        }
        let action_bytes = self.actions.row_bytes();
        let terminateds = select(terminateds, rows, range.clone());
        let filled = select(filled, rows, range);
        for (row, (&slot, &len)) in slots.iter().zip(&lengths).enumerate() {
            for step in 0..length {
                let slot = self.later(slot as usize, step.min(len - 1));
                let at = row * length + step;
                actions[at * action_bytes..(at + 1) * action_bytes]
                    .copy_from_slice(self.actions.read_row(slot));
                rewards[at] = self.reward(slot);
                terminateds[at] = self.meta[slot].flags & FLAG_TERMINATED != 0;
                filled[at] = step < len;
            }
        }
    }

    /// Steps of the `length` from `slot` on that are recorded and belong to its episode.
    fn filled_steps(&self, slot: usize, length: usize) -> usize {
        let recorded = length.min(self.recorded_from(slot));
        (1..recorded)
            .find(|&len| self.meta[self.later(slot, len - 1)].flags & FLAG_BOUNDARY != 0)
            .unwrap_or(recorded)
    }

    /// What the step at `slot` alone led to, in the terms of `SlotMeta::target_slot`.
    fn step_target(&self, slot: usize) -> u32 {
        if self.config.storage_mode == StorageMode::ExplicitNext {
            slot as u32
        } else if self.meta[slot].flags & FLAG_BOUNDARY != 0 {
            TARGET_BOUNDARY
        } else if self.recorded_from(slot) == 1 {
            TARGET_WORKER_TIP
        } else {
            self.later(slot, 1) as u32
        }
    }

    /// Slot `steps` after `slot` in the same ring.
    fn later(&self, slot: usize, steps: usize) -> usize {
        let capacity = self.config.worker_capacity;
        let offset = slot % capacity;
        slot - offset + (offset + steps) % capacity
    }

    /// Frames of the stack at `slot`, oldest first, padded where its stream had not started.
    fn stack_frames<'a>(
        &'a self,
        column: &'a ObservationColumn,
        slot: usize,
    ) -> impl Iterator<Item = &'a [u8]> {
        let capacity = self.config.worker_capacity;
        let depth = usize::from(self.meta[slot].stack_depth);
        (0..self.config.window.past_obs).rev().map(move |age| {
            if age >= depth && self.config.window.pad_past == PadPolicy::Zero {
                return &*column.blank;
            }
            column
                .rows
                .read_row(self.later(slot, capacity - age.min(depth - 1)))
        })
    }

    fn write_observation<'a>(
        &'a self,
        column: &'a ObservationColumn,
        slot: usize,
        frames: &mut Vec<&'a [u8]>,
        dst: &mut [u8],
    ) {
        let Some(layout) = column.stack else {
            dst.copy_from_slice(column.rows.read_row(slot));
            return;
        };
        frames.clear();
        frames.extend(self.stack_frames(column, slot));
        layout.interleave(frames, dst);
    }

    /// Writes the observation that a window at `slot` ends on, which `target` points to.
    fn write_successor<'a>(
        &'a self,
        column: &'a ObservationColumn,
        slot: usize,
        target: u32,
        frames: &mut Vec<&'a [u8]>,
        dst: &mut [u8],
    ) {
        match target {
            TARGET_WORKER_TIP => {
                let worker = slot / self.config.worker_capacity;
                dst.copy_from_slice(column.tip.read_row(worker));
            }
            TARGET_BOUNDARY => {
                let (row, last) = self.boundaries.lookup(slot);
                let boundary = column.boundary.row(row);
                let Some(layout) = column.stack else {
                    dst.copy_from_slice(boundary);
                    return;
                };
                frames.clear();
                frames.extend(self.stack_frames(column, last).skip(1));
                frames.push(boundary);
                layout.interleave(frames, dst);
            }
            target => match &column.next {
                Some(next) => dst.copy_from_slice(next.read_row(target as usize)),
                None => self.write_observation(column, target as usize, frames, dst),
            },
        }
    }

    /// Writes the newest frame of the observation that a window at `slot` ends on.
    fn write_successor_frame(
        &self,
        column: &ObservationColumn,
        layout: FrameLayout,
        slot: usize,
        target: u32,
        dst: &mut [u8],
    ) {
        match target {
            TARGET_WORKER_TIP => {
                let worker = slot / self.config.worker_capacity;
                layout.extract_newest(column.tip.read_row(worker), dst);
            }
            TARGET_BOUNDARY => {
                let (row, _) = self.boundaries.lookup(slot);
                dst.copy_from_slice(column.boundary.row(row));
            }
            target => {
                debug_assert!(column.next.is_none());
                dst.copy_from_slice(column.rows.read_row(target as usize));
            }
        }
    }
}
