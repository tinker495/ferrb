//! Python extension module `ferrb._ferrb`.

mod arguments;
mod bindings;
mod pool;

#[pyo3::pymodule]
mod _ferrb {
    #[pymodule_export]
    use crate::bindings::{
        ConcurrentPrioritizedReplayBuffer, PrioritizedReplayBuffer,
        PrioritizedSequenceReplayBuffer, ReplayBuffer, SequenceReplayBuffer,
    };

    #[pymodule_export]
    #[allow(non_upper_case_globals)]
    const __version__: &str = env!("CARGO_PKG_VERSION");
}
