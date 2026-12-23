//! The Python classes: constructor arguments, GIL handling and error mapping around the core.
//!
//! No call acquires or releases the GIL while it holds a shard lock, so a thread waiting for a
//! shard with the GIL held cannot deadlock with the one that owns the shard.

use std::collections::HashMap;

use ferrb_core::replay::{ConfigError, PriorityConfig, Replay, ReplayConfig, WeightMode};
use ferrb_core::ring::StepBatch;
use ferrb_core::schema::{ColumnSpec, DType, PadPolicy, StorageMode, WindowSpec};
use numpy::PyUntypedArray;
use pyo3::exceptions::{PyIndexError, PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use crate::arguments::{self, Column, bytes, choice};
use crate::pool::BatchPool;

/// From this many rows on, the work outweighs handing the GIL over and back.
const DETACH_ROWS: usize = 64;
/// Every batch visits every shard, so more of them stop paying off.
const DEFAULT_SHARDS: usize = 16;

/// Constructor arguments, common to all classes but for the last two.
struct Options<'a, 'py> {
    capacity: i64,
    observation_space: &'a Bound<'py, PyDict>,
    action_shape: Vec<usize>,
    observation_dtypes: Option<HashMap<String, String>>,
    action_dtype: &'a str,
    worker_size: i64,
    num_shards: Option<i64>,
    n_step: i64,
    gamma: f64,
    alpha: f64,
    eps: f64,
    compress_observations: bool,
    n_frames: i64,
    is_weight_mode: &'a str,
    storage_mode: &'a str,
    reuse_pool: bool,
    seed: i128,
    sequence_length: Option<i64>,
    prioritized: bool,
}

/// Arguments of one `add` call.
struct Step<'a, 'py> {
    obs_t: &'a Bound<'py, PyAny>,
    action: &'a Bound<'py, PyAny>,
    reward: &'a Bound<'py, PyAny>,
    nxtobs_t: &'a Bound<'py, PyAny>,
    terminated: &'a Bound<'py, PyAny>,
    truncated: Option<&'a Bound<'py, PyAny>>,
    store_mask: Option<&'a Bound<'py, PyAny>>,
    priorities: Option<&'a Bound<'py, PyAny>>,
}

fn count(value: i64, name: &str) -> PyResult<usize> {
    usize::try_from(value)
        .map_err(|_| PyValueError::new_err(format!("{name} must not be negative, got {value}")))
}

fn value_error(error: impl std::error::Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Stored form of an observation column. Images, whose stacks lie along the last axis, are
/// reduced to a single frame if `frames` asks for it.
fn observation_spec(
    name: &str,
    shape: &[usize],
    dtype: DType,
    frames: Option<u8>,
) -> PyResult<ColumnSpec> {
    let mut spec = ColumnSpec {
        name: name.into(),
        shape: shape.into(),
        dtype,
        frame_stack: frames.filter(|_| shape.len() >= 3),
    };
    let frames = spec.stack_len();
    if let Some(channels) = spec.shape.last_mut() {
        if !channels.is_multiple_of(frames) {
            return Err(PyValueError::new_err(format!(
                "{name} has {channels} channels, which is not a stack of {frames} frames"
            )));
        }
        *channels /= frames;
    }
    Ok(spec)
}

/// Transitions with uniform sampling.
#[pyclass(frozen, subclass, module = "ferrb")]
pub(crate) struct ReplayBuffer {
    replay: Replay,
    observation_keys: Vec<Py<PyString>>,
    observations: Vec<Column>,
    action: Column,
    pool: BatchPool,
}

/// Transitions sampled in proportion to their priority.
#[pyclass(frozen, subclass, extends = ReplayBuffer, module = "ferrb")]
pub(crate) struct PrioritizedReplayBuffer;

/// Sequences of consecutive transitions with uniform sampling.
#[pyclass(frozen, subclass, extends = ReplayBuffer, module = "ferrb")]
pub(crate) struct SequenceReplayBuffer;

/// Sequences sampled in proportion to the priority of their first transition.
#[pyclass(frozen, subclass, extends = PrioritizedReplayBuffer, module = "ferrb")]
pub(crate) struct PrioritizedSequenceReplayBuffer;

/// A prioritized buffer that actor threads fill one worker at a time while others sample.
#[pyclass(frozen, subclass, extends = PrioritizedReplayBuffer, module = "ferrb")]
pub(crate) struct ConcurrentPrioritizedReplayBuffer;

impl ReplayBuffer {
    fn build(py: Python<'_>, options: Options<'_, '_>) -> PyResult<Self> {
        let frames = match u8::try_from(options.n_frames) {
            Ok(frames @ 1..) => (options.compress_observations && frames > 1).then_some(frames),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "n_frames must be between 1 and 255, got {}",
                    options.n_frames
                )));
            }
        };
        let mut dtypes = options.observation_dtypes.unwrap_or_default();
        let (mut observation_keys, mut observations, mut specs) = (vec![], vec![], vec![]);
        for (key, shape) in options.observation_space {
            let name: String = key.extract()?;
            let shape: Vec<usize> = shape.extract()?;
            let default = if shape.len() >= 3 { "uint8" } else { "float32" };
            let dtype = dtypes.remove(&name).unwrap_or_else(|| default.into());
            let (column, dtype) = Column::new(py, &dtype, shape)?;
            specs.push(observation_spec(&name, &column.shape, dtype, frames)?);
            observation_keys.push(PyString::intern(py, &name).unbind());
            observations.push(column);
        }
        if let Some(unknown) = dtypes.keys().next() {
            return Err(PyValueError::new_err(format!(
                "observation_dtypes names {unknown:?}, which is not in observation_space"
            )));
        }
        let past_obs = specs.iter().map(ColumnSpec::stack_len).max().unwrap_or(1);
        if frames.is_some() && past_obs == 1 {
            return Err(PyValueError::new_err(
                "compress_observations needs an image observation of shape (H, W, C * n_frames)",
            ));
        }

        let (action, action_dtype) = Column::new(py, options.action_dtype, options.action_shape)?;
        let sequence_length = match options.sequence_length {
            Some(length) => Some(count(length, "sequence_length")?),
            None => None,
        };
        let workers = count(options.worker_size, "worker_size")?;
        let weight_modes = [
            ("global_min", WeightMode::GlobalMin),
            ("batch_max", WeightMode::BatchMax),
        ];
        let storage_modes = [
            ("linked_ring", StorageMode::LinkedRing),
            ("explicit_next", StorageMode::ExplicitNext),
        ];
        let priority = PriorityConfig {
            alpha: options.alpha,
            eps: options.eps,
            weight_mode: choice("is_weight_mode", options.is_weight_mode, &weight_modes)?,
        };
        let config = ReplayConfig {
            capacity: count(options.capacity, "capacity")?,
            workers,
            shards: match options.num_shards {
                Some(shards) => count(shards, "num_shards")?,
                None => workers.min(DEFAULT_SHARDS),
            },
            observations: specs,
            action: ColumnSpec {
                name: "action".into(),
                shape: action.shape.clone(),
                dtype: action_dtype,
                frame_stack: None,
            },
            n_step: count(options.n_step, "n_step")?,
            gamma: options.gamma,
            window: WindowSpec {
                past_obs,
                future_steps: sequence_length.unwrap_or(1),
                pad_past: PadPolicy::RepeatFirst,
                mask_future: sequence_length.is_some(),
            },
            storage_mode: choice("storage_mode", options.storage_mode, &storage_modes)?,
            priority: options.prioritized.then_some(priority),
            seed: u64::try_from(options.seed).map_err(|_| {
                let seed = options.seed;
                PyValueError::new_err(format!("seed must fit in 64 bits, unsigned; got {seed}"))
            })?,
        };
        let replay = Replay::new(config).map_err(|error| match error {
            ConfigError::Invalid(reason) => PyValueError::new_err(reason),
            ConfigError::OutOfMemory { .. } => PyMemoryError::new_err(error.to_string()),
        })?;
        let pool = BatchPool::new(
            py,
            &observations,
            &action,
            sequence_length,
            options.prioritized,
            options.reuse_pool,
        );
        Ok(Self {
            replay,
            observation_keys,
            observations,
            action,
            pool,
        })
    }

    fn observation_rows<'py>(
        &self,
        value: &Bound<'py, PyAny>,
        rows: usize,
        name: &str,
    ) -> PyResult<Vec<Bound<'py, PyUntypedArray>>> {
        let mismatch = || {
            let keys: Vec<_> = self
                .observation_keys
                .iter()
                .map(|key| key.to_string())
                .collect();
            format!("{name} must be a dict of arrays with exactly the keys {keys:?}")
        };
        let observation = value
            .cast::<PyDict>()
            .map_err(|_| PyTypeError::new_err(mismatch()))?;
        if observation.len() != self.observations.len() {
            return Err(PyValueError::new_err(mismatch()));
        }
        self.observation_keys
            .iter()
            .zip(&self.observations)
            .map(|(key, column)| match observation.get_item(key)? {
                Some(value) => column.rows(&value, rows, format_args!("{name}['{key}']")),
                None => Err(PyValueError::new_err(mismatch())),
            })
            .collect()
    }

    /// Records one row for each of `rows` consecutive workers.
    fn record(
        &self,
        py: Python<'_>,
        first_worker: usize,
        rows: usize,
        step: &Step<'_, '_>,
    ) -> PyResult<()> {
        let observations = self.observation_rows(step.obs_t, rows, "obs_t")?;
        let next_observations = self.observation_rows(step.nxtobs_t, rows, "nxtobs_t")?;
        let action = self
            .action
            .rows(step.action, rows, format_args!("action"))?;
        let store_mask = step
            .store_mask
            .map(|mask| arguments::flags(mask, rows, "store_mask"))
            .transpose()?;
        let config = self.replay.config().priority.as_ref();
        let priorities = config
            .zip(step.priorities)
            .map(|(config, priorities)| arguments::priorities(priorities, rows, config))
            .transpose()?;
        let step = StepBatch {
            observations: &observations.iter().map(bytes).collect::<Vec<_>>(),
            actions: bytes(&action),
            rewards: &arguments::numbers(step.reward, rows, "reward")?,
            next_observations: &next_observations.iter().map(bytes).collect::<Vec<_>>(),
            terminated: &arguments::flags(step.terminated, rows, "terminated")?,
            truncated: &match step.truncated {
                Some(truncated) => arguments::flags(truncated, rows, "truncated")?,
                None => vec![false; rows],
            },
            store_mask: store_mask.as_deref(),
            priorities: priorities.as_deref(),
        };
        let recorded = if rows >= DETACH_ROWS {
            py.detach(|| self.replay.add(first_worker, &step))
        } else {
            self.replay.add(first_worker, &step)
        };
        recorded.map_err(value_error)
    }
}

/// Every class takes the same arguments, and sequences their length on top.
macro_rules! replay_class {
    (
        [$($class:ident)*] $this:ident, prioritized: $prioritized:literal $(, $sequence_length:ident)?;
        $($methods:tt)*
    ) => {
        #[pymethods]
        impl $this {
            #[new]
            #[pyo3(signature = (
                capacity,
                observation_space,
                action_shape,
                *,
                $($sequence_length,)?
                observation_dtypes = None,
                action_dtype = "float32",
                worker_size = 1,
                num_shards = None,
                n_step = 1,
                gamma = 0.99,
                alpha = 0.6,
                eps = 1e-6,
                compress_observations = false,
                n_frames = 4,
                is_weight_mode = "global_min",
                storage_mode = "linked_ring",
                reuse_pool = true,
                seed = 0,
            ))]
            #[allow(clippy::too_many_arguments)]
            fn new(
                py: Python<'_>,
                capacity: i64,
                observation_space: &Bound<'_, PyDict>,
                action_shape: Vec<usize>,
                $($sequence_length: i64,)?
                observation_dtypes: Option<HashMap<String, String>>,
                action_dtype: &str,
                worker_size: i64,
                num_shards: Option<i64>,
                n_step: i64,
                gamma: f64,
                alpha: f64,
                eps: f64,
                compress_observations: bool,
                n_frames: i64,
                is_weight_mode: &str,
                storage_mode: &str,
                reuse_pool: bool,
                seed: i128,
            ) -> PyResult<PyClassInitializer<Self>> {
                let options = Options {
                    capacity,
                    observation_space,
                    action_shape,
                    observation_dtypes,
                    action_dtype,
                    worker_size,
                    num_shards,
                    n_step,
                    gamma,
                    alpha,
                    eps,
                    compress_observations,
                    n_frames,
                    is_weight_mode,
                    storage_mode,
                    reuse_pool,
                    seed,
                    sequence_length: [$($sequence_length)?].first().copied(),
                    prioritized: $prioritized,
                };
                let base = ReplayBuffer::build(py, options)?;
                Ok(PyClassInitializer::from(base)$(.add_subclass($class))*)
            }

            $($methods)*
        }
    };
}

replay_class! {
    [] ReplayBuffer, prioritized: false;

    fn __len__(&self) -> usize {
        self.replay.len()
    }

    #[pyo3(
        signature = (
            obs_t, action, reward, nxtobs_t, terminated, truncated = None, store_mask = None,
            priorities = None
        ),
        text_signature = "($self, obs_t, action, reward, nxtobs_t, terminated, truncated=False, \
                          store_mask=None, priorities=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        py: Python<'_>,
        obs_t: &Bound<'_, PyAny>,
        action: &Bound<'_, PyAny>,
        reward: &Bound<'_, PyAny>,
        nxtobs_t: &Bound<'_, PyAny>,
        terminated: &Bound<'_, PyAny>,
        truncated: Option<&Bound<'_, PyAny>>,
        store_mask: Option<&Bound<'_, PyAny>>,
        priorities: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let step = Step {
            obs_t, action, reward, nxtobs_t, terminated, truncated, store_mask, priorities,
        };
        self.record(py, 0, self.replay.config().workers, &step)
    }

    #[pyo3(signature = (batch_size, beta = 0.4))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        batch_size: i64,
        beta: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rows = count(batch_size, "batch_size")?;
        if rows == 0 {
            return Err(PyValueError::new_err("batch_size must be at least 1"));
        }
        if !(beta.is_finite() && beta >= 0.0) {
            return Err(PyValueError::new_err(format!(
                "beta must be finite and not negative, got {beta}"
            )));
        }
        let mut batch = self.pool.take(py, rows)?;
        let output = batch.as_rows();
        let sampled = if rows >= DETACH_ROWS || self.replay.rebuilds_frames() {
            py.detach(|| self.replay.sample(beta, output))
        } else {
            self.replay.sample(beta, output)
        };
        sampled.map_err(value_error)?;
        batch.into_dict(py, &self.observation_keys)
    }
}

replay_class! {
    [PrioritizedReplayBuffer] PrioritizedReplayBuffer, prioritized: true;

    fn update_priorities(
        slf: &Bound<'_, Self>,
        indexes: &Bound<'_, PyAny>,
        priorities: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let replay = &slf.as_super().get().replay;
        let config = replay.config().priority.as_ref();
        let indexes = arguments::indexes(indexes)?;
        let priorities = arguments::priorities(
            priorities,
            indexes.len(),
            config.expect("this class is prioritized"),
        )?;
        let updated = if indexes.len() >= DETACH_ROWS {
            slf.py().detach(|| replay.update_priorities(&indexes, &priorities))
        } else {
            replay.update_priorities(&indexes, &priorities)
        };
        updated.map_err(|error| PyIndexError::new_err(error.to_string()))
    }
}

replay_class! {
    [SequenceReplayBuffer] SequenceReplayBuffer, prioritized: false, sequence_length;
}

replay_class! {
    [PrioritizedReplayBuffer PrioritizedSequenceReplayBuffer] PrioritizedSequenceReplayBuffer,
    prioritized: true, sequence_length;
}

replay_class! {
    [PrioritizedReplayBuffer ConcurrentPrioritizedReplayBuffer] ConcurrentPrioritizedReplayBuffer,
    prioritized: true;

    #[pyo3(
        signature = (
            worker_id, obs_t, action, reward, nxtobs_t, terminated, truncated = None,
            store_mask = None, priorities = None
        ),
        text_signature = "($self, worker_id, obs_t, action, reward, nxtobs_t, terminated, \
                          truncated=False, store_mask=None, priorities=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn add_worker(
        slf: &Bound<'_, Self>,
        worker_id: i64,
        obs_t: &Bound<'_, PyAny>,
        action: &Bound<'_, PyAny>,
        reward: &Bound<'_, PyAny>,
        nxtobs_t: &Bound<'_, PyAny>,
        terminated: &Bound<'_, PyAny>,
        truncated: Option<&Bound<'_, PyAny>>,
        store_mask: Option<&Bound<'_, PyAny>>,
        priorities: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let base = slf.as_super().as_super().get();
        let workers = base.replay.config().workers;
        let Some(worker) = usize::try_from(worker_id).ok().filter(|&worker| worker < workers) else {
            return Err(PyIndexError::new_err(format!(
                "worker_id {worker_id} is out of range for {workers} workers"
            )));
        };
        let step = Step {
            obs_t, action, reward, nxtobs_t, terminated, truncated, store_mask, priorities,
        };
        base.record(slf.py(), worker, 1, &step)
    }
}
