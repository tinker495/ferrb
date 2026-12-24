//! A shard: the rings of some workers and their priorities behind one lock, plus a summary that
//! is readable without it.

use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use parking_lot::{RwLock, RwLockReadGuard};

use crate::ring::{FrameStackError, RingConfig, RingStore, SlotEvent, StepBatch};
use crate::rng::StreamRng;
use crate::tree::{MinTree8, PriorityTree, SumTree8};
use crate::window::WindowRows;

/// What a shard offers to the router.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShardSummary {
    /// Sum over the ready slots; 0 without priorities.
    pub total_priority: f64,
    /// Smallest priority of a ready slot; infinite without any.
    pub min_priority: f64,
    pub ready_count: usize,
}

/// Position of a sample in the buffer. The generation tells apart the transitions that shared a
/// slot over time, so a late priority never lands on the transition that replaced its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotIndex {
    pub shard: u16,
    pub slot: u32,
    pub generation: u16,
}

impl SlotIndex {
    pub fn encode(self) -> u64 {
        (u64::from(self.generation) << 48) | (u64::from(self.shard) << 32) | u64::from(self.slot)
    }

    pub fn decode(index: u64) -> Self {
        Self {
            shard: (index >> 32) as u16,
            slot: index as u32,
            generation: (index >> 48) as u16,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Draw {
    pub slot: u32,
    pub generation: u16,
    pub priority: f64,
}

#[derive(Debug)]
struct PriorityTrees {
    sum: SumTree8,
    min: MinTree8,
}

#[derive(Debug)]
pub struct ShardState {
    rings: RingStore,
    trees: Option<PriorityTrees>,
    events: Vec<SlotEvent>,
    writes: Vec<(u32, f64)>,
}

impl ShardState {
    /// Applies the pending `writes`; a priority of 0 takes the slot out of both trees.
    fn commit_priorities(&mut self) {
        if let Some(trees) = &mut self.trees {
            trees.sum.set_many(self.writes.iter().copied());
            trees
                .min
                .set_many(self.writes.iter().map(|&(slot, priority)| {
                    (
                        slot,
                        if priority > 0.0 {
                            priority
                        } else {
                            f64::INFINITY
                        },
                    )
                }));
        }
    }

    fn generation(&self, slot: usize) -> u16 {
        (self.rings.meta(slot).abs_step / self.rings.config.worker_capacity as u64) as u16
    }

    /// Draws a ready slot: from stratum `stratum` out of `strata` equal parts of the priority
    /// mass, or uniformly when the shard has no priorities. The summary that promised something
    /// to sample may be outdated by now, but a ring never runs dry once it had a ready slot.
    pub fn draw(&self, stratum: usize, strata: usize, rng: &mut StreamRng) -> Draw {
        let (slot, priority) = match &self.trees {
            Some(trees) => {
                let position = (stratum as f64 + rng.unit()) / strata as f64 * trees.sum.root();
                let slot = trees.sum.sample_prefix(position);
                (slot, trees.sum.get(slot))
            }
            None => (self.draw_uniformly(rng), 1.0),
        };
        Draw {
            slot: slot as u32,
            generation: self.generation(slot),
            priority,
        }
    }

    fn draw_uniformly(&self, rng: &mut StreamRng) -> usize {
        debug_assert!(self.rings.ready_count() > 0);
        let steps = |worker| self.rings.candidate_steps(worker);
        let workers = 0..self.rings.config.workers;
        let total = workers.clone().map(|w| steps(w).end - steps(w).start).sum();
        loop {
            let mut position = rng.below(total);
            for worker in workers.clone() {
                let Range { start, end } = steps(worker);
                if position < end - start {
                    let slot = self.rings.slot(worker, start + position);
                    if self.rings.is_ready(slot) {
                        return slot;
                    }
                    // One of the few candidates that cannot be sampled: draw again.
                    break;
                }
                position -= end - start;
            }
        }
    }

    pub fn gather(&self, slots: &[u32], out: &mut WindowRows<'_>, first_row: usize) {
        self.rings.gather(slots, out, first_row);
    }
}

/// Aligned so that two shards written by different threads never share a cache line.
#[repr(align(64))]
#[derive(Debug)]
pub struct Shard {
    state: RwLock<ShardState>,
    total_priority: AtomicU64,
    min_priority: AtomicU64,
    ready_count: AtomicUsize,
}

impl Shard {
    pub fn new(config: RingConfig, prioritized: bool) -> Self {
        let slots = config.workers * config.worker_capacity;
        Self {
            state: RwLock::new(ShardState {
                rings: RingStore::new(config),
                trees: prioritized.then(|| PriorityTrees {
                    sum: SumTree8::new(slots),
                    min: MinTree8::new(slots),
                }),
                events: Vec::new(),
                writes: Vec::new(),
            }),
            total_priority: AtomicU64::new(0f64.to_bits()),
            min_priority: AtomicU64::new(f64::INFINITY.to_bits()),
            ready_count: AtomicUsize::new(0),
        }
    }

    /// Each field is from a committed state, though not necessarily all from the same one while
    /// other threads write.
    pub fn summary(&self) -> ShardSummary {
        ShardSummary {
            total_priority: f64::from_bits(self.total_priority.load(Ordering::Relaxed)),
            min_priority: f64::from_bits(self.min_priority.load(Ordering::Relaxed)),
            ready_count: self.ready_count.load(Ordering::Relaxed),
        }
    }

    pub fn read(&self) -> RwLockReadGuard<'_, ShardState> {
        self.state.read()
    }

    fn publish(&self, state: &ShardState) {
        if let Some(trees) = &state.trees {
            self.total_priority
                .store(trees.sum.root().to_bits(), Ordering::Relaxed);
            self.min_priority
                .store(trees.min.root().to_bits(), Ordering::Relaxed);
        }
        self.ready_count
            .store(state.rings.ready_count(), Ordering::Relaxed);
    }

    /// Records rows of `step` for consecutive workers of this shard. Slots that become ready
    /// without a priority of their own enter at `max_priority`.
    pub fn add(
        &self,
        first_worker: usize,
        rows: Range<usize>,
        step: &StepBatch<'_>,
        births: &AtomicU32,
        max_priority: f64,
    ) -> Result<(), FrameStackError> {
        let mut state = self.state.write();
        let ShardState {
            rings,
            events,
            writes,
            ..
        } = &mut *state;
        events.clear();
        let recorded = rings.record(first_worker, rows, step, births, events);
        writes.clear();
        writes.extend(events.iter().map(|event| match *event {
            SlotEvent::Ready { slot, priority } => (slot, priority.unwrap_or(max_priority)),
            SlotEvent::Retired { slot } => (slot, 0.0),
        }));
        state.commit_priorities();
        self.publish(&state);
        recorded
    }

    /// Sets the priorities of the transitions still in the buffer and returns the largest one
    /// set. Updates whose transition was overwritten meanwhile are dropped.
    pub fn update_priorities(&self, updates: impl Iterator<Item = (SlotIndex, f64)>) -> f64 {
        let mut state = self.state.write();
        let mut writes = std::mem::take(&mut state.writes);
        writes.clear();
        writes.extend(updates.filter_map(|(index, priority)| {
            let slot = index.slot as usize;
            let current = state.rings.is_ready(slot) && state.generation(slot) == index.generation;
            current.then_some((index.slot, priority))
        }));
        let max = writes
            .iter()
            .fold(0.0, |max: f64, &(_, priority)| max.max(priority));
        state.writes = writes;
        state.commit_priorities();
        self.publish(&state);
        max
    }
}
