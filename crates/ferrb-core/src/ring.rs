//! Per-worker rings: slot metadata, deferred n-step returns, and episode boundaries.
//!
//! A worker owns a contiguous run of slots and writes them round-robin, so its consecutive
//! steps are consecutive slots and no window ever reaches into another worker.

use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::frames::FrameLayout;
use crate::schema::{ColumnSpec, StorageMode, WindowSpec};
use crate::storage::{ColumnStore, GrowableRows, MemoryColumn};

/// `next_obs` is the slot's boundary row.
pub const TARGET_BOUNDARY: u32 = u32::MAX;
/// `next_obs` is the worker tip: the step after the window has not been recorded yet.
pub const TARGET_WORKER_TIP: u32 = u32::MAX - 1;

pub const FLAG_READY: u8 = 1 << 0;
pub const FLAG_TERMINATED: u8 = 1 << 1;
pub const FLAG_TRUNCATED: u8 = 1 << 2;
/// The step ended its episode.
pub const FLAG_BOUNDARY: u8 = FLAG_TERMINATED | FLAG_TRUNCATED;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct SlotMeta {
    /// Position in the worker's stream of steps.
    pub abs_step: u64,
    /// Increments after every terminated or truncated step.
    pub episode_id: u64,
    /// Global insertion counter, kept for staleness-aware replay.
    pub birth_step: u32,
    /// Slot holding `next_obs` of the n-step window, or one of the `TARGET_*` markers.
    pub target_slot: u32,
    /// Discounted sum of the rewards inside the window.
    pub nstep_reward: f32,
    /// 1 iff the window ended by termination; truncation still bootstraps.
    pub nstep_done: u8,
    /// Consecutive frames available to this step's stack, up to the stack length. Independent of
    /// `episode_id`: losing a life ends an episode without interrupting the frames.
    pub stack_depth: u8,
    pub flags: u8,
    pub _pad: u8,
}

const _: () = assert!(size_of::<SlotMeta>() == 32);

#[derive(Clone, Debug)]
pub struct RingConfig {
    pub workers: usize,
    /// Slots owned by each worker.
    pub worker_capacity: usize,
    pub observations: Vec<ColumnSpec>,
    pub action: ColumnSpec,
    pub n_step: usize,
    /// Steps from a slot on, itself included, that must be known before it can be sampled, unless
    /// its episode ends earlier. At least `n_step`.
    pub horizon: usize,
    pub gamma: f64,
    pub window: WindowSpec,
    pub storage_mode: StorageMode,
}

impl RingConfig {
    /// Smallest `worker_capacity` that always leaves something to sample. The newest
    /// `horizon - 1` steps may be incomplete and the oldest `past_obs - 1` may have lost frames of
    /// their stack; of the two slots left, at most one stands in for a skipped frame.
    pub fn min_worker_capacity(&self) -> usize {
        self.window.past_obs + self.horizon
    }
}

/// One step of consecutive workers. Every slice holds one row per worker.
#[derive(Clone, Copy, Debug)]
pub struct StepBatch<'a> {
    /// One slice per observation column, with every stacked frame.
    pub observations: &'a [&'a [u8]],
    pub actions: &'a [u8],
    pub rewards: &'a [f64],
    /// What the step led to. At an episode end this is the final observation, not the reset one.
    pub next_observations: &'a [&'a [u8]],
    pub terminated: &'a [bool],
    pub truncated: &'a [bool],
    /// `false` marks a dummy autoreset row, which leaves its worker untouched.
    pub store_mask: Option<&'a [bool]>,
    /// Initial priorities in tree scale; `None` inserts at the running maximum.
    pub priorities: Option<&'a [f64]>,
}

/// Change in what can be sampled, in the order it happened.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SlotEvent {
    Ready { slot: u32, priority: Option<f64> },
    Retired { slot: u32 },
}

/// A compressed observation whose frames cannot be rebuilt from single stored frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameStackError {
    /// `obs` neither continues the previous step nor starts a stream with one repeated frame.
    Discontinuous,
    /// `next_obs` is not `obs` shifted by one frame.
    NotShifted,
}

impl fmt::Display for FrameStackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Discontinuous => {
                "frame stack neither continues the previous step nor repeats its reset frame"
            }
            Self::NotShifted => {
                "next observation does not shift the frame stack by one frame; \
                 frames must be stacked along the last axis, oldest first"
            }
        })
    }
}

impl std::error::Error for FrameStackError {}

#[derive(Clone, Copy, Debug)]
struct Pending {
    reward: f64,
    priority: Option<f64>,
}

#[derive(Debug)]
struct WorkerRing {
    /// Steps recorded so far, which is also the `abs_step` of the next one.
    head: u64,
    episode_id: u64,
    /// The newest step did not end its episode.
    open: bool,
    /// Oldest step whose n-step return is not final.
    unresolved: u64,
    /// Oldest step that cannot be sampled yet.
    dormant: u64,
    /// Slot whose `next_obs` is currently the worker tip.
    at_tip: Option<usize>,
    /// Rewards and initial priorities of the newest `horizon` steps.
    recent: Vec<Pending>,
}

/// Rows holding the observation after an episode end, recycled with the slot that ended it.
#[derive(Debug)]
pub(crate) struct BoundaryRows {
    row_of_slot: Vec<u32>,
    /// Slot whose step ended the episode, per row.
    owners: Vec<u32>,
    free: Vec<u32>,
}

impl BoundaryRows {
    fn insert(&mut self, slot: usize) -> usize {
        let row = self.free.pop().unwrap_or_else(|| {
            self.owners.push(0);
            self.owners.len() as u32 - 1
        });
        self.owners[row as usize] = slot as u32;
        self.row_of_slot[slot] = row;
        row as usize
    }

    /// Row read by `slot`, and the slot whose step it follows.
    pub(crate) fn lookup(&self, slot: usize) -> (usize, usize) {
        let row = self.row_of_slot[slot] as usize;
        (row, self.owners[row] as usize)
    }
}

#[derive(Debug)]
pub(crate) struct ObservationColumn {
    pub(crate) stack: Option<FrameLayout>,
    /// One row per slot: the whole observation, or its newest frame when stacked.
    pub(crate) rows: MemoryColumn,
    /// `next_obs` per slot, in `ExplicitNext` mode.
    pub(crate) next: Option<MemoryColumn>,
    /// Same contents as `rows`, for the observations after episode ends.
    pub(crate) boundary: GrowableRows,
    /// Newest `next_obs` of each worker, with every stacked frame.
    pub(crate) tip: MemoryColumn,
    /// A zero frame, for stacks padded with zeros.
    pub(crate) blank: Box<[u8]>,
}

impl ObservationColumn {
    fn new(spec: &ColumnSpec, config: &RingConfig) -> Self {
        let slots = config.workers * config.worker_capacity;
        let next = match config.storage_mode {
            StorageMode::LinkedRing => None,
            StorageMode::ExplicitNext => Some(MemoryColumn::new(slots, spec.row_bytes())),
        };
        Self {
            stack: FrameLayout::of(spec),
            rows: MemoryColumn::new(slots, spec.row_bytes()),
            next,
            boundary: GrowableRows::new(spec.row_bytes()),
            tip: MemoryColumn::new(config.workers, spec.stacked_bytes()),
            blank: vec![0; spec.row_bytes()].into_boxed_slice(),
        }
    }

    /// Bytes of one observation as the caller sees it, with every stacked frame.
    pub(crate) fn bytes(&self) -> usize {
        self.tip.row_bytes()
    }

    /// Row `row` of a batch of such observations.
    fn select<'a>(&self, observations: &'a [u8], row: usize) -> &'a [u8] {
        let bytes = self.bytes();
        &observations[row * bytes..(row + 1) * bytes]
    }
}

/// How an observation's frame stack relates to the worker's previous step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StackJoin {
    /// It is the observation the previous step led to.
    Continues,
    /// It is one frame past it: a step in between was masked.
    SkipsOneFrame,
    Restarts,
}

/// The rings of the workers that share a shard.
#[derive(Debug)]
pub struct RingStore {
    pub(crate) config: RingConfig,
    pub(crate) meta: Vec<SlotMeta>,
    pub(crate) observations: Vec<ObservationColumn>,
    pub(crate) actions: MemoryColumn,
    /// `f32` reward of every single step, next to the n-step sums in `meta`.
    rewards: MemoryColumn,
    pub(crate) boundaries: BoundaryRows,
    workers: Vec<WorkerRing>,
    ready: usize,
}

impl RingStore {
    pub fn new(config: RingConfig) -> Self {
        let slots = config.workers * config.worker_capacity;
        assert!(
            slots < TARGET_WORKER_TIP as usize,
            "slots must fit below the target markers"
        );
        assert!(
            config.worker_capacity >= config.min_worker_capacity(),
            "worker rings too small"
        );
        assert!(
            config.horizon >= config.n_step,
            "an n-step window must fit into the horizon"
        );
        let workers = (0..config.workers)
            .map(|_| WorkerRing {
                head: 0,
                episode_id: 0,
                open: false,
                unresolved: 0,
                dormant: 0,
                at_tip: None,
                recent: vec![
                    Pending {
                        reward: 0.0,
                        priority: None
                    };
                    config.horizon
                ],
            })
            .collect();
        Self {
            meta: vec![SlotMeta::default(); slots],
            observations: config
                .observations
                .iter()
                .map(|spec| ObservationColumn::new(spec, &config))
                .collect(),
            actions: MemoryColumn::new(slots, config.action.row_bytes()),
            rewards: MemoryColumn::new(slots, size_of::<f32>()),
            boundaries: BoundaryRows {
                row_of_slot: vec![0; slots],
                owners: Vec::new(),
                free: Vec::new(),
            },
            workers,
            ready: 0,
            config,
        }
    }

    /// Slots that can be sampled.
    pub fn ready_count(&self) -> usize {
        self.ready
    }

    pub fn meta(&self, slot: usize) -> &SlotMeta {
        &self.meta[slot]
    }

    pub fn is_ready(&self, slot: usize) -> bool {
        self.meta[slot].flags & FLAG_READY != 0
    }

    /// Reward of the step at `slot` alone.
    pub(crate) fn reward(&self, slot: usize) -> f32 {
        let bytes = self.rewards.read_row(slot).try_into();
        f32::from_ne_bytes(bytes.expect("a reward is one f32"))
    }

    /// Steps recorded from `slot` on, itself included, up to the worker's newest.
    pub(crate) fn recorded_from(&self, slot: usize) -> usize {
        let head = self.workers[slot / self.config.worker_capacity].head;
        (head - self.meta[slot].abs_step) as usize
    }

    /// Steps of `worker` among which every sampleable one lies. The few exceptions inside, steps
    /// that lost a frame and fillers, are not ready.
    pub fn candidate_steps(&self, worker: usize) -> Range<u64> {
        let ring = &self.workers[worker];
        ring.head.saturating_sub(self.config.worker_capacity as u64)..ring.dormant
    }

    pub fn slot(&self, worker: usize, abs_step: u64) -> usize {
        let capacity = self.config.worker_capacity;
        worker * capacity + (abs_step % capacity as u64) as usize
    }

    /// Records rows `rows` of `step` for consecutive workers starting at `first_worker`.
    /// Rows before a rejected one stay recorded.
    pub fn record(
        &mut self,
        first_worker: usize,
        rows: Range<usize>,
        step: &StepBatch<'_>,
        births: &AtomicU32,
        events: &mut Vec<SlotEvent>,
    ) -> Result<(), FrameStackError> {
        for (worker, row) in (first_worker..).zip(rows) {
            if step.store_mask.is_none_or(|mask| mask[row]) {
                self.push(
                    worker,
                    row,
                    step,
                    births.fetch_add(1, Ordering::Relaxed),
                    events,
                )?;
            }
        }
        Ok(())
    }

    fn push(
        &mut self,
        worker: usize,
        row: usize,
        step: &StepBatch<'_>,
        birth_step: u32,
        events: &mut Vec<SlotEvent>,
    ) -> Result<(), FrameStackError> {
        let linked = self.workers[worker].open && self.matches_tip(worker, row, step);
        let join = if linked {
            StackJoin::Continues
        } else {
            self.join_stacks(worker, row, step)?
        };
        self.check_shift(row, step)?;

        if self.workers[worker].open && !linked {
            // The environment was reset without an end-of-episode signal.
            self.end_episode(worker, FLAG_TRUNCATED, events);
        }
        if join == StackJoin::SkipsOneFrame {
            self.append_filler(worker, events);
        }
        let stack_depth = match join {
            StackJoin::Restarts => 1,
            StackJoin::Continues | StackJoin::SkipsOneFrame => self.next_stack_depth(worker),
        };

        let (abs_step, slot) = self.claim(worker, events);
        for (column, observations) in self.observations.iter_mut().zip(step.observations) {
            let observation = column.select(observations, row);
            match column.stack {
                Some(layout) => layout.extract_newest(observation, column.rows.row_mut(slot)),
                None => column.rows.write_row(slot, observation),
            }
        }
        for (column, observations) in self.observations.iter_mut().zip(step.next_observations) {
            let observation = column.select(observations, row);
            column.tip.write_row(worker, observation);
            if let Some(next) = &mut column.next {
                // The other frames are the suffix of this slot's validated stack.
                match column.stack {
                    Some(layout) => layout.extract_newest(observation, next.row_mut(slot)),
                    None => next.write_row(slot, observation),
                }
            }
        }
        let action_bytes = self.actions.row_bytes();
        self.actions.write_row(
            slot,
            &step.actions[row * action_bytes..(row + 1) * action_bytes],
        );
        self.rewards
            .write_row(slot, &(step.rewards[row] as f32).to_ne_bytes());

        let ring = &mut self.workers[worker];
        self.meta[slot] = SlotMeta {
            abs_step,
            episode_id: ring.episode_id,
            birth_step,
            target_slot: TARGET_WORKER_TIP,
            stack_depth,
            ..SlotMeta::default()
        };
        let horizon = ring.recent.len() as u64;
        ring.recent[(abs_step % horizon) as usize] = Pending {
            reward: step.rewards[row],
            priority: step.priorities.map(|priorities| priorities[row]),
        };
        if let Some(previous) = ring.at_tip.take() {
            self.meta[previous].target_slot = slot as u32;
        }
        ring.open = true;

        let ended = (u8::from(step.terminated[row]) * FLAG_TERMINATED)
            | (u8::from(step.truncated[row]) * FLAG_TRUNCATED);
        if ended == 0 {
            self.settle(worker, None, events);
        } else {
            self.end_episode(worker, ended, events);
        }
        Ok(())
    }

    fn matches_tip(&self, worker: usize, row: usize, step: &StepBatch<'_>) -> bool {
        self.observations
            .iter()
            .zip(step.observations)
            .all(|(column, obs)| column.tip.read_row(worker) == column.select(obs, row))
    }

    fn join_stacks(
        &self,
        worker: usize,
        row: usize,
        step: &StepBatch<'_>,
    ) -> Result<StackJoin, FrameStackError> {
        let stacks = || {
            self.observations
                .iter()
                .zip(step.observations)
                .filter_map(|(column, obs)| {
                    Some((
                        column.stack?,
                        column.tip.read_row(worker),
                        column.select(obs, row),
                    ))
                })
        };
        let has_previous = self.workers[worker].head > 0;
        if has_previous && stacks().all(|(_, tip, obs)| tip == obs) {
            Ok(StackJoin::Continues)
        } else if stacks()
            .all(|(layout, _, obs)| layout.starts_stream(obs, self.config.window.pad_past))
        {
            Ok(StackJoin::Restarts)
        } else if has_previous && stacks().all(|(layout, tip, obs)| layout.follows(tip, obs)) {
            Ok(StackJoin::SkipsOneFrame)
        } else {
            Err(FrameStackError::Discontinuous)
        }
    }

    fn check_shift(&self, row: usize, step: &StepBatch<'_>) -> Result<(), FrameStackError> {
        let shifted = self
            .observations
            .iter()
            .zip(step.observations.iter().zip(step.next_observations))
            .all(|(column, (obs, next))| {
                column.stack.is_none_or(|layout| {
                    layout.follows(column.select(obs, row), column.select(next, row))
                })
            });
        if shifted {
            Ok(())
        } else {
            Err(FrameStackError::NotShifted)
        }
    }

    /// Stack depth of a step whose frames continue the worker's newest slot.
    fn next_stack_depth(&self, worker: usize) -> u8 {
        let newest = self.slot(worker, self.workers[worker].head - 1);
        self.meta[newest]
            .stack_depth
            .saturating_add(1)
            .min(self.config.window.past_obs as u8)
    }

    /// Takes the slot of the worker's next step and retires everything that needed its old
    /// content: the step itself and the stacks reaching back to its frame.
    fn claim(&mut self, worker: usize, events: &mut Vec<SlotEvent>) -> (u64, usize) {
        let abs_step = self.workers[worker].head;
        self.workers[worker].head += 1;
        let slot = self.slot(worker, abs_step);
        let Some(overwritten) = abs_step.checked_sub(self.config.worker_capacity as u64) else {
            return (abs_step, slot);
        };
        self.retire(slot, events);
        if self.meta[slot].flags & FLAG_BOUNDARY != 0
            && self.config.storage_mode == StorageMode::LinkedRing
        {
            self.boundaries.free.push(self.boundaries.row_of_slot[slot]);
        }
        for distance in 1..self.config.window.past_obs {
            let dependent = self.slot(worker, overwritten + distance as u64);
            if usize::from(self.meta[dependent].stack_depth) > distance {
                self.retire(dependent, events);
            }
        }
        (abs_step, slot)
    }

    fn retire(&mut self, slot: usize, events: &mut Vec<SlotEvent>) {
        let flags = &mut self.meta[slot].flags;
        if *flags & FLAG_READY != 0 {
            *flags &= !FLAG_READY;
            self.ready -= 1;
            events.push(SlotEvent::Retired { slot: slot as u32 });
        }
    }

    /// Stores the frame the worker tip ends on in a slot that is never sampled. Without it, the
    /// stack of a step that skipped this frame could not be rebuilt from consecutive slots.
    fn append_filler(&mut self, worker: usize, events: &mut Vec<SlotEvent>) {
        let stack_depth = self.next_stack_depth(worker);
        let (abs_step, slot) = self.claim(worker, events);
        for column in &mut self.observations {
            if let Some(layout) = column.stack {
                layout.extract_newest(column.tip.read_row(worker), column.rows.row_mut(slot));
            }
        }
        let ring = &mut self.workers[worker];
        ring.unresolved = ring.head;
        ring.dormant = ring.head;
        self.meta[slot] = SlotMeta {
            abs_step,
            episode_id: ring.episode_id,
            stack_depth,
            ..SlotMeta::default()
        };
    }

    /// Ends the episode at the worker's newest step: the observation it led to moves from the
    /// worker tip to a boundary row, and every step still waiting for later ones becomes final.
    fn end_episode(&mut self, worker: usize, ended: u8, events: &mut Vec<SlotEvent>) {
        let last = self.slot(worker, self.workers[worker].head - 1);
        self.meta[last].flags |= ended;
        if self.config.storage_mode == StorageMode::LinkedRing {
            let row = self.boundaries.insert(last);
            for column in &mut self.observations {
                let tip = column.tip.read_row(worker);
                match column.stack {
                    Some(layout) => layout.extract_newest(tip, column.boundary.row_mut(row)),
                    None => column.boundary.row_mut(row).copy_from_slice(tip),
                }
            }
            if let Some(slot) = self.workers[worker].at_tip.take() {
                self.meta[slot].target_slot = TARGET_BOUNDARY;
                self.boundaries.row_of_slot[slot] = row as u32;
            }
        }
        self.settle(worker, Some(ended), events);
        let ring = &mut self.workers[worker];
        ring.episode_id += 1;
        ring.open = false;
    }

    /// Finalizes the steps whose window the newest step completed. If that step `ended` the
    /// episode, all waiting windows are complete, however short.
    fn settle(&mut self, worker: usize, ended: Option<u8>, events: &mut Vec<SlotEvent>) {
        let ring = &mut self.workers[worker];
        let last = ring.head - 1;
        let capacity = self.config.worker_capacity as u64;
        let slot_of = |abs_step: u64| worker * capacity as usize + (abs_step % capacity) as usize;
        let horizon = ring.recent.len() as u64;
        // First step whose window of `steps` transitions still reaches past the newest one.
        let incomplete_from = |steps: usize| match ended {
            Some(_) => last + 1,
            None => (last + 2).saturating_sub(steps as u64),
        };

        let last_slot = slot_of(last);
        let target_slot = match (self.config.storage_mode, ended) {
            (StorageMode::ExplicitNext, _) => last_slot as u32,
            (StorageMode::LinkedRing, Some(_)) => TARGET_BOUNDARY,
            (StorageMode::LinkedRing, None) => TARGET_WORKER_TIP,
        };
        let resolved = incomplete_from(self.config.n_step);
        let mut discounted = 0.0;
        for abs_step in (ring.unresolved..=last).rev() {
            let reward = ring.recent[(abs_step % horizon) as usize].reward;
            discounted = reward + self.config.gamma * discounted;
            if abs_step >= resolved {
                continue;
            }
            let slot = slot_of(abs_step);
            let meta = &mut self.meta[slot];
            meta.nstep_reward = discounted as f32;
            meta.nstep_done = u8::from(ended.is_some_and(|flags| flags & FLAG_TERMINATED != 0));
            meta.target_slot = target_slot;
            match target_slot {
                TARGET_BOUNDARY => {
                    self.boundaries.row_of_slot[slot] = self.boundaries.row_of_slot[last_slot];
                }
                TARGET_WORKER_TIP => ring.at_tip = Some(slot),
                _ => {}
            }
        }
        ring.unresolved = ring.unresolved.max(resolved);

        let activated = incomplete_from(horizon as usize);
        for abs_step in ring.dormant..activated {
            let slot = slot_of(abs_step);
            self.meta[slot].flags |= FLAG_READY;
            events.push(SlotEvent::Ready {
                slot: slot as u32,
                priority: ring.recent[(abs_step % horizon) as usize].priority,
            });
        }
        self.ready += activated.saturating_sub(ring.dormant) as usize;
        ring.dormant = ring.dormant.max(activated);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{DType, PadPolicy};

    #[test]
    fn boundary_rows_are_recycled() {
        let column = ColumnSpec {
            name: "unified_obs".into(),
            shape: vec![1],
            dtype: DType::U8,
            frame_stack: None,
        };
        let mut ring = RingStore::new(RingConfig {
            workers: 1,
            worker_capacity: 8,
            observations: vec![column.clone()],
            action: column,
            n_step: 3,
            horizon: 3,
            gamma: 0.99,
            window: WindowSpec {
                past_obs: 1,
                pad_past: PadPolicy::RepeatFirst,
            },
            storage_mode: StorageMode::LinkedRing,
        });
        let births = AtomicU32::new(0);
        for step in 0..1000u32 {
            let batch = StepBatch {
                observations: &[&[0]],
                actions: &[0],
                rewards: &[0.0],
                next_observations: &[&[1]],
                terminated: &[step % 5 != 0],
                truncated: &[false],
                store_mask: None,
                priorities: None,
            };
            ring.record(0, 0..1, &batch, &births, &mut Vec::new())
                .unwrap();
        }
        assert!(
            ring.boundaries.owners.len() <= 8,
            "{} rows",
            ring.boundaries.owners.len()
        );
    }
}
