//! Output arrays, handed out again once nobody else refers to them.
//!
//! Filling the pages of a fresh batch costs more than the batch itself, so the arrays of earlier
//! batches are written over instead. An array is free when its reference count shows that only
//! the pool still holds it: views, buffers and zero-copy consumers such as JAX all hold one.

use std::slice;
use std::sync::Arc;

use ferrb_core::replay::{BatchRows, PriorityRows, ReplayConfig};
use ferrb_core::window::{self, WindowRows};
use numpy::npyffi::flags::NPY_ARRAY_CARRAY;
use numpy::prelude::*;
use numpy::{Element, PyArrayDescr, PyArrayDyn, PyUntypedArray, dtype};
use parking_lot::Mutex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use pyo3::{ffi, intern};

use crate::arguments::Column;
use crate::memory::BufferBackend;

/// Arrays that `sample` keeps per output. A loop that rebinds its batch alternates between two of
/// them; the others are for consumers that hold on to a batch for a while.
pub(crate) const KEPT: usize = 4;
/// Kinds of batches whose arrays are kept at the same time.
const KINDS: usize = 8;

/// What decides which arrays a batch consists of, apart from its number of rows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct BatchKind {
    /// `Some` is for sequences of that many transitions.
    pub(crate) length: Option<usize>,
    /// Whether to rebuild interleaved stacks for this batch.
    pub(crate) stack_frames: bool,
    /// Drawn by priority, and thus with weights and indexes.
    pub(crate) weighted: bool,
}

/// The pools of the kinds of batches drawn last. Bounded, as the length of sequences is up to
/// each call and pinned memory is scarce.
#[derive(Default)]
pub(crate) struct PoolCache(Mutex<Vec<(BatchKind, Arc<BatchPool>)>>);

impl PoolCache {
    /// The pool for `kind`, made by `make` unless it is among the last ones used.
    pub(crate) fn get(&self, kind: BatchKind, make: impl FnOnce() -> BatchPool) -> Arc<BatchPool> {
        {
            let mut pools = self.0.lock();
            if let Some(at) = pools.iter().position(|(cached, _)| *cached == kind) {
                pools[at..].rotate_left(1);
                return pools[pools.len() - 1].1.clone();
            }
        }
        let pool = Arc::new(make());
        let mut pools = self.0.lock();
        let evicted = (pools.len() >= KINDS).then(|| pools.remove(0));
        pools.push((kind, pool.clone()));
        // As in `ArrayPool::take`, dropping arrays may run Python code.
        drop(pools);
        drop(evicted);
        pool
    }
}

struct ArrayPool {
    dtype: Py<PyArrayDescr>,
    /// Shape of an array without its leading batch axis.
    row_shape: Vec<usize>,
    /// How many arrays to keep. With 0, every array is allocated anew.
    slots: usize,
    kept: Mutex<Vec<Py<PyUntypedArray>>>,
}

impl ArrayPool {
    fn take<'py>(
        &self,
        py: Python<'py>,
        rows: usize,
        backend: &BufferBackend,
    ) -> PyResult<OutputArray<'py>> {
        let free = self
            .kept
            .lock()
            .iter()
            .map(|array| array.bind(py))
            .find(|array| self.is_free(array, rows))
            .cloned();
        if let Some(array) = free {
            return Ok(OutputArray(array));
        }
        // No lock is held here: an allocator is Python code, which may sample again.
        let shape = [&[rows], self.row_shape.as_slice()].concat();
        let array = backend.allocate(py, self.dtype.bind(py), &shape)?;
        if self.slots > 0 {
            let mut kept = self.kept.lock();
            let evicted = (kept.len() >= self.slots).then(|| kept.remove(0));
            kept.push(array.clone().unbind());
            // So may weak references to the evicted array.
            drop(kept);
            drop(evicted);
        }
        Ok(OutputArray(array))
    }

    /// Whether only the pool refers to `array`, it has the requested size, and its last holder
    /// did not reshape, retype or lock it in place.
    fn is_free(&self, array: &Bound<'_, PyUntypedArray>, rows: usize) -> bool {
        // SAFETY: `array` is a live object. The caller holds the GIL, so nobody can take a
        // reference between this check and the one the pool takes for the caller.
        let (references, flags) = unsafe {
            (
                ffi::Py_REFCNT(array.as_ptr()),
                (*array.as_array_ptr()).fields.flags,
            )
        };
        references == 1
            && flags & NPY_ARRAY_CARRAY == NPY_ARRAY_CARRAY
            && array.shape().split_first() == Some((&rows, &self.row_shape))
            && array.dtype().is_equiv_to(self.dtype.bind(array.py()))
    }
}

/// An array that nobody but its pool can reach.
struct OutputArray<'py>(Bound<'py, PyUntypedArray>);

impl OutputArray<'_> {
    fn bytes(&mut self) -> &mut [u8] {
        let len = self.0.len() * self.0.dtype().itemsize();
        // SAFETY: Backends allocate C-contiguous, initialized arrays. Nobody else refers to this
        // one, `BatchPool::take` has checked that it shares no memory with the other arrays of its
        // batch, and `self` stays mutably borrowed.
        unsafe { slice::from_raw_parts_mut((*self.0.as_array_ptr()).fields.data.cast(), len) }
    }

    /// The elements, reset to zero: an earlier holder may have left bytes that are no valid `T`.
    fn elements<T: Element>(&mut self) -> &mut [T] {
        self.bytes().fill(0);
        let array = self.0.cast::<PyArrayDyn<T>>();
        // SAFETY: As in `bytes`; the cast has checked the element type.
        unsafe { array.expect("pool of another dtype").as_slice_mut() }
            .expect("pooled arrays are contiguous")
    }
}

/// Everything in a batch, as the pools its arrays come from or as the arrays themselves.
struct Outputs<T> {
    obses: Vec<T>,
    actions: T,
    rewards: T,
    outcome: Outcome<T>,
    priority: Option<Priority<T>>,
}

impl<T> Outputs<T> {
    fn iter(&self) -> impl Iterator<Item = &T> {
        let (nxtobses, outcome) = match &self.outcome {
            Outcome::Transition {
                nxtobses,
                terminateds,
            } => (nxtobses.as_slice(), [Some(terminateds), None]),
            Outcome::FrameTransition {
                terminateds,
                frame_offsets,
            } => (&[][..], [Some(terminateds), Some(frame_offsets)]),
            Outcome::Sequence {
                terminateds,
                filled,
                ..
            } => (&[][..], [Some(terminateds), Some(filled)]),
        };
        let priority = self.priority.iter();
        self.obses
            .iter()
            .chain(nxtobses)
            .chain([&self.actions, &self.rewards])
            .chain(outcome.into_iter().flatten())
            .chain(priority.flat_map(|priority| [&priority.weights, &priority.indexes]))
    }
}

enum Outcome<T> {
    Transition {
        nxtobses: Vec<T>,
        terminateds: T,
    },
    FrameTransition {
        frame_offsets: T,
        terminateds: T,
    },
    Sequence {
        stack_frames: bool,
        terminateds: T,
        filled: T,
    },
}

struct Priority<T> {
    weights: T,
    indexes: T,
}

pub(crate) struct BatchPool(Outputs<ArrayPool>);

impl BatchPool {
    /// Keeps up to `slots` arrays per output.
    pub(crate) fn new(
        py: Python<'_>,
        observations: &[Column],
        config: &ReplayConfig,
        action: &Column,
        kind: BatchKind,
        slots: usize,
    ) -> Self {
        let pool = |dtype: &Bound<'_, PyArrayDescr>, axes: &[usize], shape: &[usize]| ArrayPool {
            dtype: dtype.clone().unbind(),
            row_shape: [axes, shape].concat(),
            slots,
            kept: Mutex::default(),
        };
        let column =
            |axes: &[usize], column: &Column| pool(column.dtype.bind(py), axes, &column.shape);
        let stacked = |axes: &[usize]| observations.iter().map(|c| column(axes, c)).collect();
        let single = dtype::<f32>(py);
        let boolean = dtype::<bool>(py);
        let obses = if kind.stack_frames {
            match kind.length {
                Some(length) => stacked(&[length + 1]),
                None => stacked(&[]),
            }
        } else {
            observations
                .iter()
                .zip(&config.observations)
                .map(|(column, spec)| {
                    let frames = spec.stack_len();
                    let tail = kind.length.unwrap_or(config.n_step.min(frames));
                    pool(column.dtype.bind(py), &[frames + tail], &spec.shape)
                })
                .collect()
        };
        let (actions, rewards, outcome) = match kind.length {
            None => {
                let terminateds = pool(&single, &[1], &[]);
                let outcome = if kind.stack_frames {
                    Outcome::Transition {
                        nxtobses: stacked(&[]),
                        terminateds,
                    }
                } else {
                    Outcome::FrameTransition {
                        frame_offsets: pool(&dtype::<u8>(py), &[], &[]),
                        terminateds,
                    }
                };
                (column(&[], action), pool(&single, &[1], &[]), outcome)
            }
            Some(length) => (
                column(&[length], action),
                pool(&single, &[length], &[]),
                Outcome::Sequence {
                    stack_frames: kind.stack_frames,
                    terminateds: pool(&boolean, &[length], &[]),
                    filled: pool(&boolean, &[length], &[]),
                },
            ),
        };
        let priority = kind.weighted.then(|| Priority {
            weights: pool(&single, &[], &[]),
            indexes: pool(&dtype::<u64>(py), &[], &[]),
        });
        Self(Outputs {
            obses,
            actions,
            rewards,
            outcome,
            priority,
        })
    }

    pub(crate) fn take<'py>(
        &self,
        py: Python<'py>,
        rows: usize,
        backend: &BufferBackend,
    ) -> PyResult<Batch<'py>> {
        let take = |pool: &ArrayPool| pool.take(py, rows, backend);
        let take_all = |pools: &[ArrayPool]| pools.iter().map(take).collect::<PyResult<_>>();
        let Outputs {
            obses,
            actions,
            rewards,
            outcome,
            priority,
        } = &self.0;
        let batch = Batch {
            rows,
            arrays: Outputs {
                obses: take_all(obses)?,
                actions: take(actions)?,
                rewards: take(rewards)?,
                outcome: match outcome {
                    Outcome::Transition {
                        nxtobses,
                        terminateds,
                    } => Outcome::Transition {
                        nxtobses: take_all(nxtobses)?,
                        terminateds: take(terminateds)?,
                    },
                    Outcome::FrameTransition {
                        frame_offsets,
                        terminateds,
                    } => Outcome::FrameTransition {
                        frame_offsets: take(frame_offsets)?,
                        terminateds: take(terminateds)?,
                    },
                    Outcome::Sequence {
                        stack_frames,
                        terminateds,
                        filled,
                    } => Outcome::Sequence {
                        stack_frames: *stack_frames,
                        terminateds: take(terminateds)?,
                        filled: take(filled)?,
                    },
                },
                priority: match priority {
                    Some(Priority { weights, indexes }) => Some(Priority {
                        weights: take(weights)?,
                        indexes: take(indexes)?,
                    }),
                    None => None,
                },
            },
        };
        if matches!(backend, BufferBackend::Custom(_)) {
            batch.check_disjoint()?;
        }
        Ok(batch)
    }
}

pub(crate) struct Batch<'py> {
    rows: usize,
    arrays: Outputs<OutputArray<'py>>,
}

impl<'py> Batch<'py> {
    /// Fails if an allocator gave out the same memory twice.
    fn check_disjoint(&self) -> PyResult<()> {
        let mut spans: Vec<_> = self
            .arrays
            .iter()
            .map(|OutputArray(array)| {
                // SAFETY: `array` is a live object.
                let start = unsafe { (*array.as_array_ptr()).fields.data }.addr();
                (start, start + array.len() * array.dtype().itemsize())
            })
            .collect();
        spans.sort_unstable();
        if spans.windows(2).any(|pair| pair[1].0 < pair[0].1) {
            return Err(PyValueError::new_err(
                "allocator returned memory that another array of the same batch uses",
            ));
        }
        Ok(())
    }

    pub(crate) fn as_rows(&mut self) -> BatchRows<'_> {
        let Outputs {
            obses,
            actions,
            rewards,
            outcome,
            priority,
        } = &mut self.arrays;
        BatchRows {
            window: WindowRows {
                rows: self.rows,
                observations: obses.iter_mut().map(OutputArray::bytes).collect(),
                actions: actions.bytes(),
                rewards: rewards.elements(),
                outcome: match outcome {
                    Outcome::Transition {
                        nxtobses,
                        terminateds,
                    } => window::Outcome::Transition {
                        next_observations: nxtobses.iter_mut().map(OutputArray::bytes).collect(),
                        terminateds: terminateds.elements(),
                    },
                    Outcome::FrameTransition {
                        frame_offsets,
                        terminateds,
                    } => window::Outcome::FrameTransition {
                        frame_offsets: frame_offsets.bytes(),
                        terminateds: terminateds.elements(),
                    },
                    Outcome::Sequence {
                        stack_frames,
                        terminateds,
                        filled,
                    } => {
                        let length = filled.0.shape()[1];
                        let terminateds = terminateds.elements();
                        let filled = filled.elements();
                        if *stack_frames {
                            window::Outcome::Sequence {
                                length,
                                terminateds,
                                filled,
                            }
                        } else {
                            window::Outcome::FrameSequence {
                                length,
                                terminateds,
                                filled,
                            }
                        }
                    }
                },
            },
            priority: priority
                .as_mut()
                .map(|Priority { weights, indexes }| PriorityRows {
                    weights: weights.elements(),
                    indexes: indexes.elements(),
                }),
        }
    }

    pub(crate) fn into_dict(
        self,
        py: Python<'py>,
        observation_keys: &[Py<PyString>],
    ) -> PyResult<Bound<'py, PyDict>> {
        let observations = |arrays: Vec<OutputArray<'py>>| -> PyResult<_> {
            let dict = PyDict::new(py);
            for (key, OutputArray(array)) in observation_keys.iter().zip(arrays) {
                dict.set_item(key, array)?;
            }
            Ok(dict)
        };
        let Outputs {
            obses,
            actions,
            rewards,
            outcome,
            priority,
        } = self.arrays;
        let batch = PyDict::new(py);
        batch.set_item(intern!(py, "obses"), observations(obses)?)?;
        batch.set_item(intern!(py, "actions"), actions.0)?;
        batch.set_item(intern!(py, "rewards"), rewards.0)?;
        match outcome {
            Outcome::Transition {
                nxtobses,
                terminateds,
            } => {
                batch.set_item(intern!(py, "nxtobses"), observations(nxtobses)?)?;
                batch.set_item(intern!(py, "terminateds"), terminateds.0)?;
            }
            Outcome::FrameTransition {
                frame_offsets,
                terminateds,
            } => {
                batch.set_item(intern!(py, "frame_offsets"), frame_offsets.0)?;
                batch.set_item(intern!(py, "terminateds"), terminateds.0)?;
            }
            Outcome::Sequence {
                terminateds,
                filled,
                ..
            } => {
                batch.set_item(intern!(py, "terminateds"), terminateds.0)?;
                batch.set_item(intern!(py, "filled"), filled.0)?;
            }
        }
        if let Some(Priority { weights, indexes }) = priority {
            batch.set_item(intern!(py, "weights"), weights.0)?;
            batch.set_item(intern!(py, "indexes"), indexes.0)?;
        }
        Ok(batch)
    }
}
