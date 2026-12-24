//! Python extension module `ferrb._ferrb`.

mod arguments;
mod bindings;
mod memory;
mod pool;
mod prefetch;

#[pyo3::pymodule]
mod _ferrb {
    #[pymodule_export]
    use crate::bindings::ReplayBuffer;
    #[pymodule_export]
    use crate::prefetch::Prefetcher;

    #[pymodule_export]
    #[allow(non_upper_case_globals)]
    const __version__: &str = env!("CARGO_PKG_VERSION");
}
