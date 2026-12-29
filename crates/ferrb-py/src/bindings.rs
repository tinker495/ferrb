//! `ReplayBuffer`: constructor arguments, GIL handling and error mapping around the core.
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
use pyo3::{PyTraverseError, PyVisit};

use crate::arguments::{self, Column, bytes, choice};
use crate::memory::{BufferBackend, Cuda};
use crate::pool::{self, BatchKind, BatchPool, PoolCache};
use crate::prefetch::{Job, Prefetcher};

/// From this many rows on, the work outweighs handing the GIL over and back.
const DETACH_ROWS: usize = 64;
/// Every batch visits every shard, so more of them stop paying off.
const DEFAULT_SHARDS: usize = 16;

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

/// Checked arguments of a batch.
#[derive(Clone, Copy)]
pub(crate) struct Request {
    rows: usize,
    /// `Some` asks for sequences of that many transitions.
    length: Option<usize>,
    series: bool,
    beta: f64,
    uniform: bool,
}

impl Request {
    fn new(batch_size: i64, length: Option<i64>, beta: f64, uniform: bool) -> PyResult<Self> {
        if !(beta.is_finite() && beta >= 0.0) {
            return Err(PyValueError::new_err(format!(
                "beta must be finite and not negative, got {beta}"
            )));
        }
        Ok(Self {
            rows: at_least_one(batch_size, "batch_size")?,
            series: false,
            length: length
                .map(|length| at_least_one(length, "length"))
                .transpose()?,
            beta,
            uniform,
        })
    }

    fn series(
        batch_size: i64,
        sequence_length: Option<i64>,
        beta: f64,
        uniform: bool,
    ) -> PyResult<Self> {
        let request = Self::new(batch_size, None, beta, uniform)?;
        Ok(Self {
            length: series_length(sequence_length)?,
            series: true,
            ..request
        })
    }
}

fn series_length(length: Option<i64>) -> PyResult<Option<usize>> {
    length
        .map(|length| at_least_one(length, "sequence_length"))
        .transpose()
}

fn at_least_one(value: i64, name: &str) -> PyResult<usize> {
    match count(value, name)? {
        0 => Err(PyValueError::new_err(format!("{name} must be at least 1"))),
        value => Ok(value),
    }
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

/// Transitions and sequences, drawn uniformly or in proportion to their priority.
#[pyclass(frozen, subclass, module = "ferrb")]
pub(crate) struct ReplayBuffer {
    replay: Replay,
    observation_keys: Vec<Py<PyString>>,
    observations: Vec<Column>,
    action: Column,
    pools: PoolCache,
    reuse_pool: bool,
    memory: BufferBackend,
}

impl ReplayBuffer {
    fn kind(&self, request: &Request) -> BatchKind {
        BatchKind {
            length: request.length,
            series: request.series,
            weighted: self.replay.config().priority.is_some() && !request.uniform,
        }
    }

    /// A pool of up to `slots` arrays per output, or of none if they are not to be reused.
    fn new_pool(&self, py: Python<'_>, kind: BatchKind, slots: usize) -> BatchPool {
        let slots = if self.reuse_pool { slots } else { 0 };
        BatchPool::new(
            py,
            &self.observations,
            self.replay.config(),
            &self.action,
            kind,
            slots,
        )
    }

    /// Prefetched stacked batches always detach. Series never interleave frame stacks.
    pub(crate) fn draw<'py>(
        &self,
        py: Python<'py>,
        pool: &BatchPool,
        request: &Request,
        detach: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let &Request {
            rows,
            beta,
            uniform,
            ..
        } = request;
        let mut batch = pool.take(py, rows, &self.memory)?;
        let output = batch.as_rows();
        let sampled = if rows >= DETACH_ROWS
            || (!request.series && (detach || self.replay.rebuilds_frames()))
        {
            py.detach(|| self.replay.sample(beta, uniform, output))
        } else {
            self.replay.sample(beta, uniform, output)
        };
        sampled.map_err(value_error)?;
        batch.into_dict(py, &self.observation_keys)
    }

    fn draw_pooled<'py>(&self, py: Python<'py>, request: &Request) -> PyResult<Bound<'py, PyDict>> {
        let kind = self.kind(request);
        let pool = self.pools.get(kind, || self.new_pool(py, kind, pool::KEPT));
        self.draw(py, &pool, request, false)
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

    fn priority_config(&self) -> PyResult<&PriorityConfig> {
        self.replay.config().priority.as_ref().ok_or_else(|| {
            PyValueError::new_err("a buffer without alpha samples uniformly and has no priorities")
        })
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
        let priorities = step
            .priorities
            .map(|priorities| arguments::priorities(priorities, rows, self.priority_config()?))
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

#[pymethods]
impl ReplayBuffer {
    #[new]
    #[pyo3(signature = (
        capacity,
        observation_space,
        action_shape,
        *,
        observation_dtypes = None,
        action_dtype = "float32",
        worker_size = 1,
        num_shards = None,
        n_step = 1,
        horizon = None,
        gamma = 0.99,
        alpha = None,
        eps = None,
        is_weight_mode = None,
        compress_observations = false,
        n_frames = 4,
        storage_mode = "linked_ring",
        reuse_pool = true,
        pool_memory = "aligned",
        allocator = None,
        seed = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        capacity: i64,
        observation_space: &Bound<'_, PyDict>,
        action_shape: Vec<usize>,
        observation_dtypes: Option<HashMap<String, String>>,
        action_dtype: &str,
        worker_size: i64,
        num_shards: Option<i64>,
        n_step: i64,
        horizon: Option<i64>,
        gamma: f64,
        alpha: Option<f64>,
        eps: Option<f64>,
        is_weight_mode: Option<&str>,
        compress_observations: bool,
        n_frames: i64,
        storage_mode: &str,
        reuse_pool: bool,
        pool_memory: &str,
        allocator: Option<Py<PyAny>>,
        seed: i128,
    ) -> PyResult<Self> {
        let frames = match u8::try_from(n_frames) {
            Ok(frames @ 1..) => (compress_observations && frames > 1).then_some(frames),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "n_frames must be between 1 and 255, got {n_frames}"
                )));
            }
        };
        let mut dtypes = observation_dtypes.unwrap_or_default();
        let (mut observation_keys, mut observations, mut specs) = (vec![], vec![], vec![]);
        for (key, shape) in observation_space {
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

        let (action, action_dtype) = Column::new(py, action_dtype, action_shape)?;
        let workers = count(worker_size, "worker_size")?;
        let n_step = count(n_step, "n_step")?;
        let storage_modes = [
            ("linked_ring", StorageMode::LinkedRing),
            ("explicit_next", StorageMode::ExplicitNext),
        ];
        let replay = Replay::new(ReplayConfig {
            capacity: count(capacity, "capacity")?,
            workers,
            shards: match num_shards {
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
            n_step,
            horizon: match horizon {
                Some(horizon) => count(horizon, "horizon")?,
                None => n_step,
            },
            gamma,
            window: WindowSpec {
                past_obs,
                pad_past: PadPolicy::RepeatFirst,
            },
            storage_mode: choice("storage_mode", storage_mode, &storage_modes)?,
            priority: priority_config(alpha, eps, is_weight_mode)?,
            seed: u64::try_from(seed).map_err(|_| {
                PyValueError::new_err(format!("seed must fit in 64 bits, unsigned; got {seed}"))
            })?,
        })
        .map_err(|error| match error {
            ConfigError::Invalid(reason) => PyValueError::new_err(reason),
            ConfigError::OutOfMemory { .. } => PyMemoryError::new_err(error.to_string()),
        })?;
        Ok(Self {
            replay,
            observation_keys,
            observations,
            action,
            pools: PoolCache::default(),
            reuse_pool,
            memory: batch_memory(py, pool_memory, allocator)?,
        })
    }

    /// An allocator may refer to the buffer, as a bound method of its owner does.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        match &self.memory {
            BufferBackend::Custom(allocator) => visit.call(allocator),
            BufferBackend::Aligned64 | BufferBackend::CudaPinned(_) => Ok(()),
        }
    }

    #[getter]
    fn prioritized(&self) -> bool {
        self.replay.config().priority.is_some()
    }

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
            obs_t,
            action,
            reward,
            nxtobs_t,
            terminated,
            truncated,
            store_mask,
            priorities,
        };
        self.record(py, 0, self.replay.config().workers, &step)
    }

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
        &self,
        py: Python<'_>,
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
        let workers = self.replay.config().workers;
        let Some(worker) = usize::try_from(worker_id)
            .ok()
            .filter(|&worker| worker < workers)
        else {
            return Err(PyIndexError::new_err(format!(
                "worker_id {worker_id} is out of range for {workers} workers"
            )));
        };
        let step = Step {
            obs_t,
            action,
            reward,
            nxtobs_t,
            terminated,
            truncated,
            store_mask,
            priorities,
        };
        self.record(py, worker, 1, &step)
    }

    #[pyo3(signature = (batch_size, beta = 0.4, *, uniform = false))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        batch_size: i64,
        beta: f64,
        uniform: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.draw_pooled(py, &Request::new(batch_size, None, beta, uniform)?)
    }

    #[pyo3(signature = (batch_size, length, beta = 0.4, *, uniform = false))]
    fn sample_sequences<'py>(
        &self,
        py: Python<'py>,
        batch_size: i64,
        length: i64,
        beta: f64,
        uniform: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.draw_pooled(py, &Request::new(batch_size, Some(length), beta, uniform)?)
    }

    #[pyo3(signature = (*, sequence_length = None))]
    fn series_spec<'py>(
        &self,
        py: Python<'py>,
        sequence_length: Option<i64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let specs = self
            .replay
            .config()
            .series_spec(series_length(sequence_length)?);
        let result = PyDict::new(py);
        for (key, spec) in self.observation_keys.iter().zip(specs) {
            result.set_item(key, (spec.window, spec.next_offset))?;
        }
        Ok(result)
    }

    #[pyo3(signature = (batch_size, beta = 0.4, *, sequence_length = None, uniform = false))]
    fn sample_series<'py>(
        &self,
        py: Python<'py>,
        batch_size: i64,
        beta: f64,
        sequence_length: Option<i64>,
        uniform: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let request = Request::series(batch_size, sequence_length, beta, uniform)?;
        self.draw_pooled(py, &request)
    }

    fn update_priorities(
        &self,
        py: Python<'_>,
        indexes: &Bound<'_, PyAny>,
        priorities: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let config = self.priority_config()?;
        let indexes = arguments::indexes(indexes)?;
        let priorities = arguments::priorities(priorities, indexes.len(), config)?;
        let updated = if indexes.len() >= DETACH_ROWS {
            py.detach(|| self.replay.update_priorities(&indexes, &priorities))
        } else {
            self.replay.update_priorities(&indexes, &priorities)
        };
        updated.map_err(|error| PyIndexError::new_err(error.to_string()))
    }

    #[pyo3(signature = (
        batch_size,
        *,
        sequence_length = None,
        beta = 0.4,
        uniform = false,
        depth = 2,
        transform = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn prefetch(
        slf: &Bound<'_, Self>,
        batch_size: i64,
        sequence_length: Option<i64>,
        beta: f64,
        uniform: bool,
        depth: i64,
        transform: Option<Py<PyAny>>,
    ) -> PyResult<Prefetcher> {
        let (py, buffer) = (slf.py(), slf.get());
        let request = Request::new(batch_size, sequence_length, beta, uniform)?;
        let depth = match count(depth, "depth")? {
            0 => return Err(PyValueError::new_err("depth must be at least 1")),
            depth => depth,
        };
        check_callable(py, "transform", transform.as_ref())?;
        let job = Job {
            buffer: slf.clone().unbind(),
            // On top of the batches drawn ahead, a loop holds the one it works on, and for a
            // moment the one before.
            pool: buffer.new_pool(py, buffer.kind(&request), depth.saturating_add(2)),
            request,
            transform,
        };
        Prefetcher::start(py, job, depth)
    }

    #[pyo3(signature = (
        batch_size,
        *,
        sequence_length = None,
        beta = 0.4,
        uniform = false,
        depth = 2,
        transform = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn prefetch_series(
        slf: &Bound<'_, Self>,
        batch_size: i64,
        sequence_length: Option<i64>,
        beta: f64,
        uniform: bool,
        depth: i64,
        transform: Option<Py<PyAny>>,
    ) -> PyResult<Prefetcher> {
        let (py, buffer) = (slf.py(), slf.get());
        let request = Request::series(batch_size, sequence_length, beta, uniform)?;
        let depth = at_least_one(depth, "depth")?;
        check_callable(py, "transform", transform.as_ref())?;
        let job = Job {
            buffer: slf.clone().unbind(),
            // On top of the batches drawn ahead, a loop holds the one it works on, and for a
            // moment the one before.
            pool: buffer.new_pool(py, buffer.kind(&request), depth.saturating_add(2)),
            request,
            transform,
        };
        Prefetcher::start(py, job, depth)
    }
}

fn check_callable(py: Python<'_>, name: &str, value: Option<&Py<PyAny>>) -> PyResult<()> {
    match value {
        Some(value) if !value.bind(py).is_callable() => Err(PyTypeError::new_err(format!(
            "{name} must be callable, got {}",
            value.bind(py).get_type().name()?
        ))),
        _ => Ok(()),
    }
}

/// Priorities exist exactly when there is an `alpha`; options that would have no effect without
/// one are mistakes.
fn priority_config(
    alpha: Option<f64>,
    eps: Option<f64>,
    is_weight_mode: Option<&str>,
) -> PyResult<Option<PriorityConfig>> {
    let Some(alpha) = alpha else {
        let given = [
            ("eps", eps.is_some()),
            ("is_weight_mode", is_weight_mode.is_some()),
        ];
        return match given.iter().find(|(_, given)| *given) {
            Some((name, _)) => Err(PyValueError::new_err(format!(
                "{name} needs alpha: a buffer without alpha samples uniformly"
            ))),
            None => Ok(None),
        };
    };
    let modes = [
        ("global_min", WeightMode::GlobalMin),
        ("batch_max", WeightMode::BatchMax),
    ];
    Ok(Some(PriorityConfig {
        alpha,
        eps: eps.unwrap_or(1e-6),
        weight_mode: match is_weight_mode {
            Some(mode) => choice("is_weight_mode", mode, &modes)?,
            None => WeightMode::GlobalMin,
        },
    }))
}

fn batch_memory(
    py: Python<'_>,
    pool_memory: &str,
    allocator: Option<Py<PyAny>>,
) -> PyResult<BufferBackend> {
    let pinned = choice(
        "pool_memory",
        pool_memory,
        &[("aligned", false), ("pinned", true)],
    )?;
    check_callable(py, "allocator", allocator.as_ref())?;
    match (allocator, pinned) {
        (Some(_), true) => Err(PyValueError::new_err(
            "allocator and pool_memory='pinned' exclude each other",
        )),
        (Some(allocator), false) => Ok(BufferBackend::Custom(allocator)),
        (None, true) => Cuda::load(py).map(BufferBackend::CudaPinned),
        (None, false) => Ok(BufferBackend::Aligned64),
    }
}
