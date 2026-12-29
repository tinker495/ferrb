//! The replay buffer: shards, the router that splits batches over them, and the seeded sampler.
//! Every operation takes `&self`, so any number of threads may add and sample at once.

use std::fmt;
use std::hint::black_box;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use parking_lot::Mutex;
use rayon::prelude::*;

use crate::ring::{FrameStackError, RingConfig, SlotMeta, StepBatch, TARGET_WORKER_TIP};
use crate::rng::StreamRng;
use crate::router::{PrioritizedRouter, ShardRouter, UniformRouter};
use crate::schema::{ColumnSpec, SeriesSpec, StorageMode, WindowSpec};
use crate::shard::{Shard, SlotIndex};
use crate::window::WindowRows;

/// Batches from this size on may be gathered in parallel, as may all that rebuild frame stacks.
const PARALLEL_BATCH: usize = 512;
/// Output that makes a parallel task worth it: copying less takes no longer than waking a thread.
const TASK_BYTES: usize = 1 << 20;
/// Output a chunk aims for, which bounds how long its shard locks are held.
const CHUNK_BYTES: usize = 256 << 10;
const MAX_CHUNK_ROWS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightMode {
    /// Relative to the smallest priority in the whole buffer.
    GlobalMin,
    /// Relative to the largest weight in the batch.
    BatchMax,
}

#[derive(Clone, Copy, Debug)]
pub struct PriorityConfig {
    pub alpha: f64,
    pub eps: f64,
    pub weight_mode: WeightMode,
}

impl PriorityConfig {
    /// Whether `priority` can be stored. Beyond `f32` it is an error that blew up, and a zero that
    /// no `eps` lifts would hide its transition for good.
    pub fn accepts(&self, priority: f64) -> bool {
        let magnitude = priority.abs() as f32;
        magnitude.is_finite() && (magnitude > 0.0 || self.eps > 0.0)
    }

    /// Priority as the trees hold it.
    fn scale(&self, priority: f64) -> f64 {
        debug_assert!(self.accepts(priority));
        (priority.abs() + self.eps).powf(self.alpha)
    }
}

#[derive(Clone, Debug)]
pub struct ReplayConfig {
    /// Slots over all workers; each owns `capacity / workers` of them.
    pub capacity: usize,
    pub workers: usize,
    pub shards: usize,
    pub observations: Vec<ColumnSpec>,
    pub action: ColumnSpec,
    pub n_step: usize,
    /// Steps that must follow a slot, itself included, before it can be sampled, unless its
    /// episode ends earlier. Sequences up to this long are only cut by episode ends.
    pub horizon: usize,
    pub gamma: f64,
    pub window: WindowSpec,
    pub storage_mode: StorageMode,
    /// `None` keeps no priorities and samples uniformly.
    pub priority: Option<PriorityConfig>,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigError {
    Invalid(String),
    /// The system does not grant the memory for `capacity` slots.
    OutOfMemory {
        capacity: usize,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => f.write_str(reason),
            Self::OutOfMemory { capacity } => {
                write!(f, "not enough memory for a capacity of {capacity}")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

impl ReplayConfig {
    /// Per-column layouts in observation order, shared by introspection and allocation.
    pub fn series_spec(&self, length: Option<usize>) -> impl Iterator<Item = SeriesSpec> + '_ {
        self.observations.iter().map(move |column| {
            SeriesSpec::new(column.stack_len(), self.n_step, self.storage_mode, length)
        })
    }

    fn ring(&self, workers: usize) -> RingConfig {
        RingConfig {
            workers,
            worker_capacity: self.capacity / self.workers,
            observations: self.observations.clone(),
            action: self.action.clone(),
            n_step: self.n_step,
            horizon: self.horizon,
            gamma: self.gamma,
            window: self.window,
            storage_mode: self.storage_mode,
        }
    }

    fn validate(&self) -> Result<(), ConfigError> {
        let require = |valid: bool, message: &dyn Fn() -> String| {
            if valid {
                Ok(())
            } else {
                Err(ConfigError::Invalid(message()))
            }
        };
        require(self.workers > 0, &|| {
            "worker_size must be at least 1".into()
        })?;
        require(
            (1..=self.workers.min(1 << 16)).contains(&self.shards),
            &|| {
                format!(
                    "num_shards must be between 1 and worker_size, got {}",
                    self.shards
                )
            },
        )?;
        require(!self.observations.is_empty(), &|| {
            "observation_space is empty".into()
        })?;
        let columns = || self.observations.iter().chain([&self.action]);
        for column in columns() {
            require(!column.shape.contains(&0), &|| {
                format!("{} has an empty shape {:?}", column.name, column.shape)
            })?;
        }
        require(self.n_step > 0, &|| "n_step must be at least 1".into())?;
        require((0.0..=1.0).contains(&self.gamma), &|| {
            format!("gamma must be between 0 and 1, got {}", self.gamma)
        })?;
        require(self.horizon >= self.n_step, &|| {
            format!(
                "horizon must be at least n_step, which is {}, got {}",
                self.n_step, self.horizon
            )
        })?;
        // One stack_depth counter per slot serves every compressed image, in either mode.
        let mut stacks = self
            .observations
            .iter()
            .filter_map(|column| column.frame_stack);
        let depth = stacks.next().unwrap_or(1);
        require(
            depth > 0 && self.window.past_obs == usize::from(depth) && stacks.all(|n| n == depth),
            &|| {
                "linked_ring and explicit_next require one frame stack depth matching past_obs"
                    .into()
            },
        )?;
        let ring = self.ring(self.workers.div_ceil(self.shards));
        let minimum = ring.min_worker_capacity();
        require(ring.worker_capacity >= minimum, &|| {
            format!(
                "capacity {} leaves {} slots per worker, but this configuration needs {minimum}",
                self.capacity, ring.worker_capacity
            )
        })?;
        let slots = ring.worker_capacity.checked_mul(ring.workers);
        require(
            slots.is_some_and(|slots| slots < TARGET_WORKER_TIP as usize),
            &|| "a shard cannot hold 2**32 slots; use more shards or a smaller capacity".into(),
        )?;
        // Safe Rust can only ask for zeroed pages in a way that aborts the process on failure, so
        // ask for plain ones first. They are not touched, which makes this free.
        let row_bytes = |column: &ColumnSpec| {
            let axes = column.shape.iter().copied().chain([column.stack_len()]);
            axes.fold(column.dtype.size(), usize::saturating_mul)
        };
        let widest = columns()
            .map(row_bytes)
            .fold(size_of::<SlotMeta>(), usize::max);
        let bytes = widest.saturating_mul(ring.worker_capacity * ring.workers);
        let mut probe = Vec::<u8>::new();
        let granted = probe.try_reserve_exact(bytes).is_ok();
        // The optimizer may drop an allocation that nobody looks at, and with it the failure.
        black_box(&probe);
        if !granted {
            return Err(ConfigError::OutOfMemory {
                capacity: self.capacity,
            });
        }
        if let Some(priority) = &self.priority {
            let PriorityConfig { alpha, eps, .. } = *priority;
            require(alpha.is_finite() && alpha >= 0.0, &|| {
                format!("alpha must be finite and not negative, got {alpha}")
            })?;
            require(eps.is_finite() && eps >= 0.0, &|| {
                format!("eps must be finite and not negative, got {eps}")
            })?;
            // Zero would hide a transition for good, and an infinite sum would hide the others.
            let smallest = priority.scale(if eps > 0.0 {
                0.0
            } else {
                f32::from_bits(1).into()
            });
            let largest = priority.scale(f32::MAX.into()) * self.capacity as f64;
            require(smallest.is_normal() && largest.is_finite(), &|| {
                format!("alpha {alpha} and eps {eps} do not keep priorities in range")
            })?;
        }
        Ok(())
    }
}

/// Output buffers of a batch.
#[derive(Debug)]
pub struct BatchRows<'a> {
    pub window: WindowRows<'a>,
    /// Required exactly when the batch is drawn by priority.
    pub priority: Option<PriorityRows<'a>>,
}

#[derive(Debug)]
pub struct PriorityRows<'a> {
    pub weights: &'a mut [f32],
    pub indexes: &'a mut [u64],
}

/// Nothing can be sampled yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmptyReplay;

impl fmt::Display for EmptyReplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the buffer holds no complete transition to sample")
    }
}

impl std::error::Error for EmptyReplay {}

/// An index that no batch of this buffer can have contained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnknownIndex(pub u64);

impl fmt::Display for UnknownIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "index {} does not come from this buffer", self.0)
    }
}

impl std::error::Error for UnknownIndex {}

/// How one `sample` call is split into independent chunks.
///
/// The batch has as many strata as rows, ordered by shard and then by priority mass. Chunk `c` of
/// `chunks` serves strata `c, c + chunks, c + 2 * chunks, ...`, so each chunk alone covers the
/// whole buffer evenly.
struct SamplePlan {
    seed: u64,
    chunks: usize,
    /// Strata per shard.
    counts: Vec<usize>,
    uniform: bool,
    beta: f64,
    min_priority: f64,
}

#[derive(Debug)]
pub struct Replay {
    config: ReplayConfig,
    shards: Vec<Shard>,
    /// First worker of each shard, followed by the number of workers.
    first_workers: Vec<usize>,
    rng: Mutex<StreamRng>,
    births: AtomicU32,
    /// Largest priority seen, in tree scale, as `f64` bits. The bits of positive floats order
    /// like the floats themselves.
    max_priority: AtomicU64,
    /// Bytes of one observation over all columns, with every stacked frame.
    observation_bytes: usize,
}

impl Replay {
    pub fn new(config: ReplayConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let first_workers: Vec<_> = (0..=config.shards)
            .map(|shard| shard * config.workers / config.shards)
            .collect();
        let shards = first_workers
            .windows(2)
            .map(|bounds| {
                Shard::new(
                    config.ring(bounds[1] - bounds[0]),
                    config.priority.is_some(),
                )
            })
            .collect();
        Ok(Self {
            shards,
            first_workers,
            rng: Mutex::new(StreamRng::new(config.seed)),
            births: AtomicU32::new(0),
            max_priority: AtomicU64::new(1f64.to_bits()),
            observation_bytes: config
                .observations
                .iter()
                .map(ColumnSpec::stacked_bytes)
                .sum(),
            config,
        })
    }

    pub fn config(&self) -> &ReplayConfig {
        &self.config
    }

    /// Transitions that can be sampled.
    pub fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| shard.summary().ready_count)
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether sampling rebuilds frame stacks, which is worth threads at any batch size.
    pub fn rebuilds_frames(&self) -> bool {
        self.config.window.past_obs > 1
    }

    /// Records one step of the consecutive workers starting at `first_worker`. Priorities are
    /// raw errors here. If a worker's row is rejected, those of the workers before it stay.
    pub fn add(&self, first_worker: usize, step: &StepBatch<'_>) -> Result<(), FrameStackError> {
        let workers = first_worker..first_worker + step.rewards.len();
        debug_assert!(workers.end <= self.config.workers);
        let priorities = self.config.priority.as_ref().zip(step.priorities).map(
            |(config, priorities)| -> Vec<f64> {
                priorities
                    .iter()
                    .map(|&priority| config.scale(priority))
                    .collect()
            },
        );
        if let Some(priorities) = &priorities {
            let stored = |row: usize| step.store_mask.is_none_or(|mask| mask[row]);
            let rows = priorities
                .iter()
                .enumerate()
                .filter(|&(row, _)| stored(row));
            self.raise_max_priority(rows.fold(0.0, |max, (_, &priority)| max.max(priority)));
        }
        let step = StepBatch {
            priorities: priorities.as_deref(),
            ..*step
        };
        let max_priority = f64::from_bits(self.max_priority.load(Ordering::Relaxed));

        let first_shard = self
            .first_workers
            .partition_point(|&first| first <= workers.start)
            - 1;
        for (shard, bounds) in self
            .shards
            .iter()
            .zip(self.first_workers.windows(2))
            .skip(first_shard)
        {
            let owned = bounds[0].max(workers.start)..bounds[1].min(workers.end);
            if owned.is_empty() {
                break;
            }
            let rows = owned.start - workers.start..owned.end - workers.start;
            shard.add(
                owned.start - bounds[0],
                rows,
                &step,
                &self.births,
                max_priority,
            )?;
        }
        Ok(())
    }

    fn raise_max_priority(&self, priority: f64) {
        self.max_priority
            .fetch_max(priority.to_bits(), Ordering::Relaxed);
    }

    /// Fills `out` with a batch, drawn by priority unless it is `uniform` or the buffer has none.
    /// `beta` only matters for the weights of the former. Called from one thread, the same seed
    /// and history give the same batch bit for bit, however many threads gather it.
    pub fn sample(
        &self,
        beta: f64,
        uniform: bool,
        mut out: BatchRows<'_>,
    ) -> Result<(), EmptyReplay> {
        let uniform = uniform || self.config.priority.is_none();
        assert_eq!(out.priority.is_some(), !uniform);
        let router: &dyn ShardRouter = if uniform {
            &UniformRouter
        } else {
            &PrioritizedRouter
        };
        let batch_size = out.window.rows;
        // Chunk numbers seed the random streams. Keep the same partition for both layouts,
        // but decide whether to use threads from the bytes we will actually copy.
        let outcome = &out.window.outcome;
        let row_bytes = self.observation_bytes * (outcome.steps() + 1);
        let compact = outcome.compact();
        let output_bytes = if compact {
            let columns = &out.window.observations;
            columns.iter().map(|column| column.len()).sum()
        } else {
            batch_size * row_bytes
        };
        let summaries: Vec<_> = self.shards.iter().map(Shard::summary).collect();
        if summaries.iter().all(|summary| summary.ready_count == 0) {
            return Err(EmptyReplay);
        }
        let plan = {
            let mut rng = self.rng.lock();
            SamplePlan {
                counts: router.allocate_counts(&summaries, batch_size, &mut rng),
                seed: rng.next_u64(),
                chunks: batch_size.div_ceil((CHUNK_BYTES / row_bytes).clamp(1, MAX_CHUNK_ROWS)),
                uniform,
                beta,
                min_priority: summaries
                    .iter()
                    .map(|s| s.min_priority)
                    .fold(f64::INFINITY, f64::min),
            }
        };
        let mut priority = out
            .priority
            .as_mut()
            .map(|rows| (&mut *rows.weights, &mut *rows.indexes));
        let chunks: Vec<_> = (0..plan.chunks)
            .map(|chunk| {
                let rows = (batch_size - chunk).div_ceil(plan.chunks);
                let priority = priority.as_mut().map(|(weights, indexes)| PriorityRows {
                    weights: weights.split_off_mut(..rows).expect("one weight per row"),
                    indexes: indexes.split_off_mut(..rows).expect("one index per row"),
                });
                (
                    chunk,
                    BatchRows {
                        window: out.window.split_first(rows),
                        priority,
                    },
                )
            })
            .collect();
        let tasks = output_bytes / TASK_BYTES;
        if tasks > 1 && (batch_size >= PARALLEL_BATCH || (!compact && self.rebuilds_frames())) {
            // No task holds a lock while it waits for others, so a waiting writer cannot
            // deadlock with them.
            let task_chunks = chunks.len().div_ceil(tasks);
            chunks
                .into_par_iter()
                .with_min_len(task_chunks)
                .for_each(|(chunk, rows)| self.fill(&plan, chunk, rows));
        } else {
            chunks
                .into_iter()
                .for_each(|(chunk, rows)| self.fill(&plan, chunk, rows));
        }

        let batch_max = self
            .config
            .priority
            .is_some_and(|priority| priority.weight_mode == WeightMode::BatchMax);
        if let Some(rows) = out.priority.filter(|_| batch_max) {
            let max = rows.weights.iter().copied().fold(0.0, f32::max);
            rows.weights.iter_mut().for_each(|weight| *weight /= max);
        }
        Ok(())
    }

    /// Samples one chunk. Its numbers depend only on the plan and its index, not on the thread.
    fn fill(&self, plan: &SamplePlan, chunk: usize, mut out: BatchRows<'_>) {
        let rows = out.window.rows;
        let mut rng = StreamRng::split(plan.seed, chunk as u64);
        // Strata come sorted by shard and age. Shuffled, any stretch of the batch, such as a
        // minibatch cut from it, is a fair sample too.
        let mut row_of_rank: Vec<_> = (0..rows).collect();
        rng.shuffle(&mut row_of_rank);
        let mut slots = vec![0; rows];
        let mut owners = vec![usize::MAX; rows];

        let (mut first_stratum, mut first_rank) = (0, 0);
        for (shard, &count) in plan.counts.iter().enumerate() {
            let end_stratum = first_stratum + count;
            let end_rank = end_stratum.saturating_sub(chunk).div_ceil(plan.chunks);
            if first_rank < end_rank {
                let state = self.shards[shard].read();
                for (rank, &row) in row_of_rank
                    .iter()
                    .enumerate()
                    .take(end_rank)
                    .skip(first_rank)
                {
                    owners[row] = shard;
                    if plan.uniform {
                        slots[row] = state.draw_uniformly(&mut rng);
                        continue;
                    }
                    let stratum = chunk + rank * plan.chunks - first_stratum;
                    let draw = state.draw(stratum, count, &mut rng);
                    slots[row] = draw.slot;
                    if let Some(priority) = &mut out.priority {
                        // Another thread may have lowered a priority below the minimum seen when
                        // the call started.
                        let weight = (plan.min_priority / draw.priority).powf(plan.beta).min(1.0);
                        priority.weights[row] = weight as f32;
                        priority.indexes[row] = SlotIndex {
                            shard: shard as u16,
                            slot: draw.slot,
                            generation: draw.generation,
                        }
                        .encode();
                    }
                }
                let mut row = 0;
                for run in owners.chunk_by(|a, b| a == b) {
                    if run[0] == shard {
                        state.gather(&slots[row..row + run.len()], &mut out.window, row);
                    }
                    row += run.len();
                }
            }
            (first_stratum, first_rank) = (end_stratum, end_rank);
        }
    }

    /// Replaces the priorities of sampled transitions with new raw errors. Transitions that were
    /// overwritten since they were sampled are skipped. Nothing changes if an index is unknown.
    pub fn update_priorities(
        &self,
        indexes: &[u64],
        priorities: &[f64],
    ) -> Result<(), UnknownIndex> {
        debug_assert_eq!(indexes.len(), priorities.len());
        let config = self
            .config
            .priority
            .as_ref()
            .expect("a uniform buffer has no priorities");
        let worker_capacity = self.config.capacity / self.config.workers;
        let mut updates = vec![Vec::new(); self.shards.len()];
        for (&index, &priority) in indexes.iter().zip(priorities) {
            let decoded = SlotIndex::decode(index);
            let shard = usize::from(decoded.shard);
            let known = self
                .first_workers
                .get(shard..=shard + 1)
                .is_some_and(|bounds| {
                    (decoded.slot as usize) < (bounds[1] - bounds[0]) * worker_capacity
                });
            if !known {
                return Err(UnknownIndex(index));
            }
            updates[shard].push((decoded, config.scale(priority)));
        }
        for (shard, updates) in self.shards.iter().zip(updates) {
            if !updates.is_empty() {
                self.raise_max_priority(shard.update_priorities(updates.into_iter()));
            }
        }
        Ok(())
    }
}
