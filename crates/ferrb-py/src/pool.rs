//! Output arrays, handed out again once nobody else refers to them.
//!
//! Filling the pages of a fresh batch costs more than the batch itself, so the arrays of earlier
//! batches are written over instead. An array is free when its reference count shows that only
//! the pool still holds it: views, buffers and zero-copy consumers such as JAX all hold one.

use std::slice;

use ferrb_core::replay::{BatchRows, PriorityRows};
use ferrb_core::window::{self, WindowRows};
use numpy::npyffi::flags::NPY_ARRAY_CARRAY;
use numpy::prelude::*;
use numpy::{Element, PyArrayDescr, PyArrayDyn, PyUntypedArray, dtype};
use parking_lot::Mutex;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};
use pyo3::{ffi, intern};

use crate::arguments::Column;

/// Arrays kept per output. A loop that rebinds its batch alternates between two of them; the
/// others are for consumers that hold on to a batch for a while.
const KEPT: usize = 4;

struct ArrayPool {
    dtype: Py<PyArrayDescr>,
    /// Shape of an array without its leading batch axis.
    row_shape: Vec<usize>,
    /// `None` allocates every array anew.
    kept: Option<Mutex<Vec<Py<PyUntypedArray>>>>,
}

impl ArrayPool {
    fn take<'py>(&self, py: Python<'py>, rows: usize) -> PyResult<OutputArray<'py>> {
        let Some(kept) = &self.kept else {
            return self.allocate(py, rows).map(OutputArray);
        };
        let free = kept
            .lock()
            .iter()
            .map(|array| array.bind(py))
            .find(|array| self.is_free(array, rows))
            .cloned();
        if let Some(array) = free {
            return Ok(OutputArray(array));
        }
        let array = self.allocate(py, rows)?;
        let mut kept = kept.lock();
        let evicted = (kept.len() >= KEPT).then(|| kept.remove(0));
        kept.push(array.clone().unbind());
        // Weak references to the evicted array may run Python code, which may sample again.
        drop(kept);
        drop(evicted);
        Ok(OutputArray(array))
    }

    fn allocate<'py>(&self, py: Python<'py>, rows: usize) -> PyResult<Bound<'py, PyUntypedArray>> {
        let shape = PyTuple::new(py, [&[rows], self.row_shape.as_slice()].concat())?;
        let array = py
            .import(intern!(py, "numpy"))?
            .call_method1(intern!(py, "zeros"), (shape, &self.dtype))?;
        Ok(array.cast_into()?)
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
        // SAFETY: Pools hand out C-contiguous arrays that were allocated zeroed and that nobody
        // else refers to, and `self` stays mutably borrowed.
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

enum Outcome<T> {
    Transition { nxtobses: Vec<T>, terminateds: T },
    Sequence { terminateds: T, filled: T },
}

struct Priority<T> {
    weights: T,
    indexes: T,
}

pub(crate) struct BatchPool(Outputs<ArrayPool>);

impl BatchPool {
    /// `sequence_length` selects sequences of that many transitions.
    pub(crate) fn new(
        py: Python<'_>,
        observations: &[Column],
        action: &Column,
        sequence_length: Option<usize>,
        prioritized: bool,
        reuse: bool,
    ) -> Self {
        let pool = |dtype: &Bound<'_, PyArrayDescr>, axes: &[usize], shape: &[usize]| ArrayPool {
            dtype: dtype.clone().unbind(),
            row_shape: [axes, shape].concat(),
            kept: reuse.then(Mutex::default),
        };
        let column =
            |axes: &[usize], column: &Column| pool(column.dtype.bind(py), axes, &column.shape);
        let stacked = |axes: &[usize]| observations.iter().map(|c| column(axes, c)).collect();
        let single = dtype::<f32>(py);
        let boolean = dtype::<bool>(py);
        let (obses, actions, rewards, outcome) = match sequence_length {
            None => (
                stacked(&[]),
                column(&[], action),
                pool(&single, &[1], &[]),
                Outcome::Transition {
                    nxtobses: stacked(&[]),
                    terminateds: pool(&single, &[1], &[]),
                },
            ),
            Some(length) => (
                stacked(&[length + 1]),
                column(&[length], action),
                pool(&single, &[length], &[]),
                Outcome::Sequence {
                    terminateds: pool(&boolean, &[length], &[]),
                    filled: pool(&boolean, &[length], &[]),
                },
            ),
        };
        let priority = prioritized.then(|| Priority {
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

    pub(crate) fn take<'py>(&self, py: Python<'py>, rows: usize) -> PyResult<Batch<'py>> {
        let take = |pool: &ArrayPool| pool.take(py, rows);
        let take_all = |pools: &[ArrayPool]| pools.iter().map(take).collect::<PyResult<_>>();
        let Outputs {
            obses,
            actions,
            rewards,
            outcome,
            priority,
        } = &self.0;
        Ok(Batch {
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
                    Outcome::Sequence {
                        terminateds,
                        filled,
                    } => Outcome::Sequence {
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
        })
    }
}

pub(crate) struct Batch<'py> {
    rows: usize,
    arrays: Outputs<OutputArray<'py>>,
}

impl<'py> Batch<'py> {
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
                    Outcome::Sequence {
                        terminateds,
                        filled,
                    } => window::Outcome::Sequence {
                        terminateds: terminateds.elements(),
                        filled: filled.elements(),
                    },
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
            Outcome::Sequence {
                terminateds,
                filled,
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
