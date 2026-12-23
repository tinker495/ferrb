//! Python extension module `ferrb._ferrb`.

use pyo3::prelude::*;

#[pymodule]
fn _ferrb(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))
}
