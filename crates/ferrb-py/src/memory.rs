//! Where the arrays of batches live: aligned heap memory, pinned memory from CUDA, or whatever an
//! allocator of the caller returns.
//!
//! Every array owns its memory through a `PyCapsule` as its base. NumPy makes a view refer to the
//! first array that is not itself a view of another one. As a capsule is no array, that is always
//! the array of the pool, whose reference count therefore covers its views.

use std::alloc::{Layout, alloc_zeroed, dealloc};
#[cfg(unix)]
use std::ffi::CString;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
#[cfg(unix)]
use std::mem;
use std::ptr::{self, NonNull};

use numpy::npyffi::flags::NPY_ARRAY_CARRAY;
use numpy::npyffi::{self, NpyTypes, PY_ARRAY_API, npy_intp};
use numpy::prelude::*;
use numpy::{PyArrayDescr, PyUntypedArray};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyTuple};

/// JAX and other DLPack consumers alias host memory from this alignment on.
const ALIGNMENT: usize = 64;

pub(crate) enum BufferBackend {
    /// Heap memory on a 64-byte boundary.
    Aligned64,
    /// Page-locked memory from `cudaHostAlloc`.
    CudaPinned(Cuda),
    /// `allocator(shape, dtype)`, whose arrays are used as they come.
    Custom(Py<PyAny>),
}

impl BufferBackend {
    /// An array whose memory nothing else in this process uses.
    pub(crate) fn allocate<'py>(
        &self,
        py: Python<'py>,
        dtype: &Bound<'py, PyArrayDescr>,
        shape: &[usize],
    ) -> PyResult<Bound<'py, PyUntypedArray>> {
        let out_of_memory =
            || PyMemoryError::new_err(format!("not enough memory for a batch array of {shape:?}"));
        let bytes = shape
            .iter()
            .try_fold(dtype.itemsize(), |bytes, &axis| bytes.checked_mul(axis))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(out_of_memory)?;
        match self {
            Self::Aligned64 => {
                let block = HeapBlock::new(bytes).ok_or_else(out_of_memory)?;
                let data = block.data();
                // SAFETY: `data` starts `bytes` zeroed bytes that belong to `block`.
                unsafe { wrap(py, block, data, dtype, shape) }
            }
            Self::CudaPinned(cuda) => {
                // Pinning pages takes long enough for other threads to run meanwhile.
                let block = py
                    .detach(|| PinnedBlock::new(*cuda, bytes))
                    .map_err(PyRuntimeError::new_err)?;
                let data = block.data;
                // SAFETY: `data` starts `bytes` zeroed bytes that belong to `block`.
                unsafe { wrap(py, block, data, dtype, shape) }
            }
            Self::Custom(allocator) => {
                let array = allocator
                    .bind(py)
                    .call1((PyTuple::new(py, shape)?, dtype))?;
                let array = checked(&array, dtype, shape)?;
                // SAFETY: `array` is a live object of the checked layout.
                let data = unsafe { (*array.as_array_ptr()).fields.data };
                let data = NonNull::new(data.cast()).expect("a NumPy array has memory");
                // SAFETY: The checked array covers `bytes` bytes from `data` on, and keeping it
                // alive keeps them. That nobody else writes to them is what allocators promise.
                unsafe { wrap(py, array.unbind(), data, dtype, shape) }
            }
        }
    }
}

/// The result of an allocator, provided that batches can be written to it.
fn checked<'py>(
    array: &Bound<'py, PyAny>,
    dtype: &Bound<'py, PyArrayDescr>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyUntypedArray>> {
    let Ok(array) = array.cast::<PyUntypedArray>() else {
        return Err(PyTypeError::new_err(format!(
            "allocator must return a NumPy array, got {}",
            array.get_type().name()?
        )));
    };
    let given = array.dtype();
    if array.shape() != shape || !given.is_equiv_to(dtype) {
        return Err(PyValueError::new_err(format!(
            "allocator returned {given} {:?} instead of {dtype} {shape:?}",
            array.shape()
        )));
    }
    // SAFETY: `array` is a live object.
    let flags = unsafe { (*array.as_array_ptr()).fields.flags };
    if flags & NPY_ARRAY_CARRAY != NPY_ARRAY_CARRAY {
        return Err(PyValueError::new_err(
            "allocator must return arrays that are C-contiguous, writable and aligned to their \
             dtype",
        ));
    }
    Ok(array.clone())
}

/// An array over memory that `owner` frees once the array and all its views are gone.
///
/// # Safety
///
/// `data` must be aligned to `dtype`, and start as many initialized bytes as `shape` takes. They
/// must stay valid until `owner` is dropped, and nothing else may access them.
unsafe fn wrap<'py, T: Send + 'static>(
    py: Python<'py>,
    owner: T,
    data: NonNull<u8>,
    dtype: &Bound<'py, PyArrayDescr>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyUntypedArray>> {
    let base = PyCapsule::new_with_value(py, owner, c"ferrb.batch_memory")?;
    let mut dims: Vec<_> = shape.iter().map(|&axis| axis as npy_intp).collect();
    // SAFETY: The dtype is passed as an owned reference, as this call consumes it. `dims` holds
    // one entry per axis, null strides stand for a C-contiguous array, and the caller vouches for
    // the memory. The result is an owned reference, or null with an exception set.
    let array = unsafe {
        let array = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            npyffi::get_type_object(py, NpyTypes::PyArray_Type),
            dtype.clone().into_dtype_ptr(),
            dims.len() as c_int,
            dims.as_mut_ptr(),
            ptr::null_mut(),
            data.as_ptr().cast(),
            NPY_ARRAY_CARRAY,
            ptr::null_mut(),
        );
        Bound::from_owned_ptr_or_err(py, array)?
    };
    // SAFETY: `array` is a new array without a base. The call consumes the reference to `base`,
    // even when it fails.
    let set = unsafe {
        PY_ARRAY_API.PyArray_SetBaseObject(py, array.as_ptr().cast(), base.into_any().into_ptr())
    };
    if set < 0 {
        return Err(PyErr::fetch(py));
    }
    Ok(array.cast_into()?)
}

/// Zeroed heap memory with an aligned part of the requested size.
struct HeapBlock {
    start: NonNull<u8>,
    layout: Layout,
}

// SAFETY: The block is the only owner of its memory, and any thread may free it.
unsafe impl Send for HeapBlock {}

impl HeapBlock {
    fn new(bytes: usize) -> Option<Self> {
        // One spare cache line instead of an over-aligned request, which would be zeroed eagerly.
        // This way, the system hands out untouched pages.
        let layout = Layout::array::<u8>(bytes.checked_add(ALIGNMENT)?).ok()?;
        // SAFETY: The layout has at least `ALIGNMENT` bytes.
        let start = NonNull::new(unsafe { alloc_zeroed(layout) })?;
        Some(Self { start, layout })
    }

    /// The requested bytes.
    fn data(&self) -> NonNull<u8> {
        let offset = self.start.align_offset(ALIGNMENT);
        // SAFETY: The offset is below `ALIGNMENT`, which is how much was allocated on top.
        unsafe { self.start.add(offset) }
    }
}

impl Drop for HeapBlock {
    fn drop(&mut self) {
        // SAFETY: `start` came from this layout and is freed once.
        unsafe { dealloc(self.start.as_ptr(), self.layout) }
    }
}

/// Zeroed page-locked memory.
struct PinnedBlock {
    data: NonNull<u8>,
    cuda: Cuda,
}

// SAFETY: The block is the only owner of its memory, and CUDA frees it from any thread.
unsafe impl Send for PinnedBlock {}

impl PinnedBlock {
    fn new(cuda: Cuda, bytes: usize) -> Result<Self, String> {
        /// Pinned for every device, not only for the current one.
        const PORTABLE: c_uint = 1;
        let mut data = ptr::null_mut();
        // SAFETY: `host_alloc` is `cudaHostAlloc`, which writes one pointer to `data`.
        let status = unsafe { (cuda.host_alloc)(&raw mut data, bytes, PORTABLE) };
        let data = match NonNull::new(data.cast::<u8>()) {
            Some(data) if status == 0 => data,
            _ => {
                // SAFETY: `error_string` is `cudaGetErrorString`, which returns a static string
                // for any status.
                let reason = unsafe { CStr::from_ptr((cuda.error_string)(status)) };
                return Err(format!(
                    "cudaHostAlloc could not pin {bytes} bytes: {}",
                    reason.to_string_lossy()
                ));
            }
        };
        assert!(
            data.addr().get().is_multiple_of(ALIGNMENT),
            "pinned memory starts on a page"
        );
        // SAFETY: CUDA has just allocated these bytes.
        unsafe { data.write_bytes(0, bytes) };
        Ok(Self { data, cuda })
    }
}

impl Drop for PinnedBlock {
    fn drop(&mut self) {
        // SAFETY: `free_host` is `cudaFreeHost`, and `data` came from `cudaHostAlloc` and is freed
        // once. It only fails when the runtime has already shut down, and the memory with it.
        unsafe { (self.cuda.free_host)(self.data.as_ptr().cast()) };
    }
}

type HostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int;
type FreeHost = unsafe extern "C" fn(*mut c_void) -> c_int;
type ErrorString = unsafe extern "C" fn(c_int) -> *const c_char;

/// The functions of `libcudart` in use, looked up at run time so that one wheel serves machines
/// with and without CUDA. The library is never unloaded.
#[derive(Clone, Copy)]
pub(crate) struct Cuda {
    host_alloc: HostAlloc,
    free_host: FreeHost,
    error_string: ErrorString,
}

impl Cuda {
    /// Loads the CUDA runtime and checks that it can pin memory.
    pub(crate) fn load(py: Python<'_>) -> PyResult<Self> {
        const NAMES: [&str; 4] = [
            "libcudart.so",
            "libcudart.so.13",
            "libcudart.so.12",
            "libcudart.so.11",
        ];
        let mut candidates: Vec<_> = NAMES.map(String::from).into();
        // JAX and PyTorch install the runtime as a wheel, outside the loader's search path.
        let nvidia = py
            .import(intern!(py, "importlib.util"))?
            .call_method1(intern!(py, "find_spec"), ("nvidia",))?;
        if !nvidia.is_none() {
            // Wheels share the name as a namespace package, which always has locations.
            let locations = nvidia.getattr(intern!(py, "submodule_search_locations"))?;
            for location in locations.try_iter()? {
                let location: String = location?.extract()?;
                candidates.extend(NAMES.map(|name| format!("{location}/cuda_runtime/lib/{name}")));
            }
        }
        let cuda = Self::open(&candidates).ok_or_else(|| {
            PyRuntimeError::new_err(format!(
                "pool_memory='pinned' needs the CUDA runtime, but none of {} could be loaded",
                NAMES.join(", ")
            ))
        })?;
        py.detach(|| PinnedBlock::new(cuda, 1))
            .map_err(PyRuntimeError::new_err)?;
        Ok(cuda)
    }
    /// The functions of the first library that loads. One that the process already uses comes
    /// first, so that JAX or PyTorch and `ferrb` share a runtime.
    #[cfg(unix)]
    fn open(candidates: &[String]) -> Option<Self> {
        let names: Vec<_> = candidates
            .iter()
            .filter_map(|name| CString::new(name.as_str()).ok())
            .collect();
        let load = |flags| {
            // SAFETY: The names are C strings. `libcudart` has no constructors that could
            // interfere with the process.
            let open = |name: &CString| NonNull::new(unsafe { libc::dlopen(name.as_ptr(), flags) });
            names.iter().find_map(open)
        };
        let library = load(libc::RTLD_NOW | libc::RTLD_NOLOAD).or_else(|| load(libc::RTLD_NOW))?;
        let symbol = |name: &CStr| {
            // SAFETY: `library` is an open handle and the name a C string.
            NonNull::new(unsafe { libc::dlsym(library.as_ptr(), name.as_ptr()) })
        };
        let (alloc, free, error) = (
            symbol(c"cudaHostAlloc")?,
            symbol(c"cudaFreeHost")?,
            symbol(c"cudaGetErrorString")?,
        );
        // SAFETY: The types repeat the declarations in `cuda_runtime_api.h`, which are the same in
        // all versions listed above.
        unsafe {
            Some(Self {
                host_alloc: mem::transmute::<NonNull<c_void>, HostAlloc>(alloc),
                free_host: mem::transmute::<NonNull<c_void>, FreeHost>(free),
                error_string: mem::transmute::<NonNull<c_void>, ErrorString>(error),
            })
        }
    }

    #[cfg(not(unix))]
    fn open(_: &[String]) -> Option<Self> {
        None
    }
}
