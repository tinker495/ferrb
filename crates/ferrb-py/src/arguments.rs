//! Python arguments, checked and turned into the contiguous rows the core reads.

use std::{fmt, iter, slice};

use ferrb_core::replay::PriorityConfig;
use ferrb_core::schema::DType;
use numpy::prelude::*;
use numpy::{PyArrayDescr, PyUntypedArray, dtype};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;

const DTYPES: [(&str, DType); 7] = [
    ("uint8", DType::U8),
    ("int32", DType::I32),
    ("int64", DType::I64),
    ("float16", DType::F16),
    ("bfloat16", DType::BF16),
    ("float32", DType::F32),
    ("float64", DType::F64),
];

/// An array-valued column as Python sees it, with every stacked frame.
pub(crate) struct Column {
    pub(crate) dtype: Py<PyArrayDescr>,
    pub(crate) shape: Vec<usize>,
}

impl Column {
    pub(crate) fn new(py: Python<'_>, name: &str, shape: Vec<usize>) -> PyResult<(Self, DType)> {
        let core = choice("dtype", name, &DTYPES)?;
        let dtype = match core {
            // NumPy only knows this name once the package that defines it has been imported.
            DType::BF16 => PyArrayDescr::new(py, py.import("ml_dtypes")?.getattr(name)?)?,
            _ => PyArrayDescr::new(py, name)?,
        };
        Ok((
            Self {
                dtype: dtype.unbind(),
                shape,
            },
            core,
        ))
    }

    /// `value` as one contiguous row per worker.
    pub(crate) fn rows<'py>(
        &self,
        value: &Bound<'py, PyAny>,
        rows: usize,
        name: fmt::Arguments<'_>,
    ) -> PyResult<Bound<'py, PyUntypedArray>> {
        let array = contiguous(value, self.dtype.bind(value.py()), name)?;
        check_shape(&array, rows, &self.shape, name)?;
        Ok(array)
    }
}

/// The meaning of `value` among the named `choices` of an option.
pub(crate) fn choice<T: Copy>(option: &str, value: &str, choices: &[(&str, T)]) -> PyResult<T> {
    match choices.iter().find(|(name, _)| *name == value) {
        Some(&(_, choice)) => Ok(choice),
        None => {
            let names: Vec<_> = choices.iter().map(|&(name, _)| name).collect();
            Err(PyValueError::new_err(format!(
                "{option} must be one of {}, got {value:?}",
                names.join(", ")
            )))
        }
    }
}

/// `value` as a C-contiguous array of `dtype`, which is `value` itself if it already is one.
fn contiguous<'py>(
    value: &Bound<'py, PyAny>,
    dtype: &Bound<'py, PyArrayDescr>,
    name: fmt::Arguments<'_>,
) -> PyResult<Bound<'py, PyUntypedArray>> {
    if let Ok(array) = value.cast::<PyUntypedArray>()
        && array.is_c_contiguous()
        && array.dtype().is_equiv_to(dtype)
    {
        return Ok(array.clone());
    }
    let py = value.py();
    let numpy = py.import(intern!(py, "numpy"))?;
    let array = numpy.call_method1(intern!(py, "asarray"), (value,))?;
    let given = array.getattr(intern!(py, "dtype"))?;
    if !numpy
        .call_method1(intern!(py, "can_cast"), (&given, dtype, "same_kind"))?
        .is_truthy()?
    {
        return Err(PyTypeError::new_err(format!(
            "{name} has dtype {given}, which does not convert to {dtype}"
        )));
    }
    let array = numpy.call_method1(intern!(py, "ascontiguousarray"), (array, dtype))?;
    Ok(array.cast_into()?)
}

/// Axes of length 1 carry no information, so `(1, 4)`, `(4,)` and `(4, 1)` all hold one row of
/// four numbers.
fn check_shape(
    array: &Bound<'_, PyUntypedArray>,
    rows: usize,
    shape: &[usize],
    name: fmt::Arguments<'_>,
) -> PyResult<()> {
    let expected = || iter::once(&rows).chain(shape);
    let given = array.shape();
    if given
        .iter()
        .filter(|&&n| n != 1)
        .eq(expected().filter(|&&n| n != 1))
    {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "{name} has shape {given:?}, expected {:?}",
        expected().collect::<Vec<_>>()
    )))
}

/// The memory of a C-contiguous array.
pub(crate) fn bytes<'a>(array: &'a Bound<'_, PyUntypedArray>) -> &'a [u8] {
    assert!(array.is_c_contiguous());
    let len = array.len() * array.dtype().itemsize();
    // SAFETY: The elements of a C-contiguous array fill `len` bytes from `data` on, and the
    // borrowed reference keeps them alive. As for NumPy's own functions, nobody may write to an
    // argument while the call that received it is running.
    unsafe { slice::from_raw_parts((*array.as_array_ptr()).fields.data.cast(), len) }
}

/// One number per row.
pub(crate) fn numbers(value: &Bound<'_, PyAny>, rows: usize, name: &str) -> PyResult<Vec<f64>> {
    let array = value.cast::<PyUntypedArray>();
    if rows == 1
        && array.is_err()
        && let Ok(number) = value.extract()
    {
        return Ok(vec![number]);
    }
    let py = value.py();
    let single = dtype::<f32>(py);
    let is_single = array.is_ok_and(|array| array.dtype().is_equiv_to(&single));
    let dtype = if is_single { single } else { dtype::<f64>(py) };
    let array = contiguous(value, &dtype, format_args!("{name}"))?;
    check_shape(&array, rows, &[], format_args!("{name}"))?;
    let bytes = bytes(&array);
    Ok(if is_single {
        let numbers = bytes.as_chunks().0.iter();
        numbers.map(|&b| f64::from(f32::from_ne_bytes(b))).collect()
    } else {
        let numbers = bytes.as_chunks().0.iter();
        numbers.map(|&b| f64::from_ne_bytes(b)).collect()
    })
}

/// The indexes of a sampled batch. Narrower integers are no indexes: `jax.device_put` drops the
/// upper half without `jax_enable_x64`, and what remains names other transitions.
pub(crate) fn indexes(value: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    let name = format_args!("indexes");
    let py = value.py();
    let expected = dtype::<u64>(py);
    let value = match value.cast::<PyUntypedArray>() {
        Ok(array) => array.clone(),
        Err(_) => py
            .import(intern!(py, "numpy"))?
            .call_method1(intern!(py, "asarray"), (value,))?
            .cast_into()?,
    };
    if !value.dtype().is_equiv_to(&expected) {
        return Err(PyTypeError::new_err(format!(
            "indexes has dtype {}, expected the uint64 indexes of a batch; keep them on the host \
             when the batch moves to a device",
            value.dtype()
        )));
    }
    let array = contiguous(&value, &expected, name)?;
    check_shape(&array, array.len(), &[], name)?;
    let indexes = bytes(&array).as_chunks().0.iter();
    Ok(indexes.map(|&bytes| u64::from_ne_bytes(bytes)).collect())
}

/// One priority per row that a buffer with this configuration can store.
pub(crate) fn priorities(
    value: &Bound<'_, PyAny>,
    rows: usize,
    config: &PriorityConfig,
) -> PyResult<Vec<f64>> {
    let priorities = numbers(value, rows, "priorities")?;
    match priorities
        .iter()
        .find(|&&priority| !config.accepts(priority))
    {
        Some(invalid) => Err(PyValueError::new_err(format!(
            "priorities must be finite, and not zero when eps is, got {invalid}"
        ))),
        None => Ok(priorities),
    }
}

/// One flag per row. A scalar holds for every row, as the default `truncated=False` does.
pub(crate) fn flags(value: &Bound<'_, PyAny>, rows: usize, name: &str) -> PyResult<Vec<bool>> {
    if value.cast::<PyUntypedArray>().is_err()
        && let Ok(flag) = value.extract()
    {
        return Ok(vec![flag; rows]);
    }
    let array = contiguous(value, &dtype::<bool>(value.py()), format_args!("{name}"))?;
    check_shape(&array, rows, &[], format_args!("{name}"))?;
    Ok(bytes(&array).iter().map(|&byte| byte != 0).collect())
}
