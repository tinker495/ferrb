//! Batches drawn ahead of their use by a background thread.
//!
//! The thread and the `Prefetcher` share a bounded queue and nothing else, so an abandoned
//! `Prefetcher` can stop its thread. Its lock is never held while waiting for the GIL or while
//! dropping Python objects, which may run any code.

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Weak};
use std::thread::{self, ThreadId};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyCFunction;

use crate::bindings::{ReplayBuffer, Request};
use crate::pool::BatchPool;

/// Room for deep Python code in `transform`, such as a JAX trace. Rust threads get 2 MiB.
const STACK_BYTES: usize = 8 << 20;
/// How often a waiting thread lets Python handle signals such as Ctrl-C.
const SIGNAL_INTERVAL: Duration = Duration::from_millis(50);

/// Queues whose threads must end before the interpreter does.
static RUNNING: Mutex<Vec<Weak<Queue>>> = Mutex::new(Vec::new());

/// What the background thread does over and over.
pub(crate) struct Job {
    pub(crate) buffer: Py<ReplayBuffer>,
    /// Used by this job alone, so its arrays never mix with those of direct calls.
    pub(crate) pool: BatchPool,
    pub(crate) request: Request,
    pub(crate) transform: Option<Py<PyAny>>,
}

impl Job {
    /// Fills the queue until it is stopped or a batch fails.
    fn run(self, py: Python<'_>, queue: &Queue) {
        while py.detach(|| queue.wait_for_room()) {
            match self.next_batch(py) {
                Ok(batch) => queue.push(batch),
                Err(error) => return queue.fail(Failure::Error(error)),
            }
        }
    }

    fn next_batch(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let buffer = self.buffer.get();
        let batch = buffer.draw(py, &self.pool, &self.request, true)?;
        match &self.transform {
            Some(transform) => transform.call1(py, (batch,)),
            None => Ok(batch.into_any().unbind()),
        }
    }
}

enum Failure {
    Error(PyErr),
    /// A broken invariant, to be reported by the thread that asks for the next batch.
    Panic(Box<dyn Any + Send>),
}

#[derive(Default)]
struct State {
    ready: VecDeque<Py<PyAny>>,
    failure: Option<Failure>,
    /// No more batches are wanted.
    stopped: bool,
    /// The thread is done with Python.
    finished: bool,
    thread: Option<ThreadId>,
}

struct Queue {
    depth: usize,
    state: Mutex<State>,
    changed: Condvar,
}

impl Queue {
    /// Waits until another batch may be drawn, and returns false when none is wanted. Waiting
    /// first bounds the batches that were drawn ahead, unfinished one included, by `depth`.
    fn wait_for_room(&self) -> bool {
        let mut state = self.state.lock();
        self.changed.wait_while(&mut state, |state| {
            !state.stopped && state.ready.len() >= self.depth
        });
        !state.stopped
    }

    fn push(&self, batch: Py<PyAny>) {
        let mut state = self.state.lock();
        if !state.stopped {
            state.ready.push_back(batch);
            self.changed.notify_all();
        }
    }

    fn fail(&self, failure: Failure) {
        let mut state = self.state.lock();
        if !state.stopped {
            state.failure = Some(failure);
        }
    }

    /// Tells the thread to end, and returns what nobody will ask for any more.
    fn stop(&self) -> (VecDeque<Py<PyAny>>, Option<Failure>) {
        let mut state = self.state.lock();
        state.stopped = true;
        self.changed.notify_all();
        (std::mem::take(&mut state.ready), state.failure.take())
    }

    /// Waits without the GIL until `done`, unless a signal handler raises.
    fn wait(&self, py: Python<'_>, done: impl Fn(&State) -> bool + Sync) -> PyResult<()> {
        while !py.detach(|| {
            let mut state = self.state.lock();
            if !done(&state) {
                self.changed.wait_for(&mut state, SIGNAL_INTERVAL);
            }
            done(&state)
        }) {
            py.check_signals()?;
        }
        Ok(())
    }

    /// Ends the thread and waits until it no longer uses the buffer or the transform.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        drop(self.stop());
        if self.state.lock().thread == Some(thread::current().id()) {
            // The transform closed its own prefetcher, which ends once it returns.
            return Ok(());
        }
        self.wait(py, |state| state.finished)
    }
}

/// Closes every queue before the interpreter shuts down, which its threads would not survive.
fn close_at_exit(py: Python<'_>, queue: &Arc<Queue>) -> PyResult<()> {
    static REGISTERED: PyOnceLock<()> = PyOnceLock::new();
    REGISTERED.get_or_try_init(py, || {
        let close_all = PyCFunction::new_closure(py, None, None, |args, _| -> PyResult<()> {
            let running = std::mem::take(&mut *RUNNING.lock());
            running
                .iter()
                .filter_map(Weak::upgrade)
                .try_for_each(|queue| queue.close(args.py()))
        })?;
        py.import(intern!(py, "atexit"))?
            .call_method1(intern!(py, "register"), (close_all,))?;
        PyResult::Ok(())
    })?;
    let mut running = RUNNING.lock();
    running.retain(|queue| queue.strong_count() > 0);
    running.push(Arc::downgrade(queue));
    Ok(())
}

/// An endless iterator over batches that a background thread draws ahead.
#[pyclass(frozen, generic, module = "ferrb")]
pub(crate) struct Prefetcher {
    queue: Arc<Queue>,
}

impl Prefetcher {
    /// Starts drawing up to `depth` batches ahead.
    pub(crate) fn start(py: Python<'_>, job: Job, depth: usize) -> PyResult<Self> {
        let queue = Arc::new(Queue {
            depth,
            state: Mutex::default(),
            changed: Condvar::new(),
        });
        close_at_exit(py, &queue)?;
        let shared = queue.clone();
        thread::Builder::new()
            .name("ferrb-prefetch".into())
            .stack_size(STACK_BYTES)
            .spawn(move || {
                shared.state.lock().thread = Some(thread::current().id());
                // The job is dropped while the thread is still attached to the interpreter.
                let run = || Python::try_attach(|py| job.run(py, &shared));
                if let Err(panic) = catch_unwind(AssertUnwindSafe(run)) {
                    shared.fail(Failure::Panic(panic));
                }
                shared.state.lock().finished = true;
                shared.changed.notify_all();
            })?;
        Ok(Self { queue })
    }
}

#[pymethods]
impl Prefetcher {
    fn __iter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        loop {
            {
                let mut state = self.queue.state.lock();
                if let Some(batch) = state.ready.pop_front() {
                    self.queue.changed.notify_all();
                    return Ok(Some(batch));
                }
                if state.stopped || state.finished {
                    let failure = state.failure.take();
                    drop(state);
                    return match failure {
                        None => Ok(None),
                        Some(Failure::Error(error)) => Err(error),
                        Some(Failure::Panic(panic)) => resume_unwind(panic),
                    };
                }
            }
            self.queue.wait(py, |state| {
                !state.ready.is_empty() || state.stopped || state.finished
            })?;
        }
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (*_exception))]
    fn __exit__(&self, py: Python<'_>, _exception: &Bound<'_, PyAny>) -> PyResult<()> {
        self.close(py)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.queue.close(py)
    }
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        // The thread ends on its own. Waiting for it here could block the garbage collector.
        drop(self.queue.stop());
    }
}
