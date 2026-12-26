use std::ffi::{c_int, c_void};

use libloading::Library;

#[cfg(windows)]
const CUDA_LIBRARIES: (&str, &str, &str, c_int) = (
    "cudart64_13.dll",
    "cublas64_13.dll",
    "cublasLt64_13.dll",
    13050,
);
#[cfg(not(windows))]
const CUDA_LIBRARIES: (&str, &str, &str, c_int) = (
    "libcudart.so.12",
    "libcublas.so.12",
    "libcublasLt.so.12",
    12080,
);

#[cfg(windows)]
fn system_library(name: &str) -> Option<Library> {
    use libloading::os::windows::Library as WindowsLibrary;
    use std::{env, path::PathBuf};
    use windows_sys::Win32::System::LibraryLoader::{
        LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    };

    let system32 = env::var_os("SystemRoot").map(|path| PathBuf::from(path).join("System32"));
    let search_path = env::var_os("PATH").unwrap_or_default();
    system32
        .into_iter()
        .chain(env::split_paths(&search_path))
        .filter(|dir| dir.is_absolute())
        .find_map(|dir| {
            // Use absolute paths and limit dependency resolution to trusted loader locations.
            unsafe {
                WindowsLibrary::load_with_flags(
                    dir.join(name),
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                )
                .ok()
                .map(Into::into)
            }
        })
}

#[cfg(not(windows))]
fn system_library(name: &str) -> Option<Library> {
    // Use the normal shared-library search employed by the application.
    unsafe { Library::new(name).ok() }
}

pub fn works() -> bool {
    let (runtime_name, blas_name, blas_lt_name, minimum_version) = CUDA_LIBRARIES;
    let Some(runtime) = system_library(runtime_name) else {
        return false;
    };
    let Some(_blas_lt) = system_library(blas_lt_name) else {
        return false;
    };
    let Some(blas) = system_library(blas_name) else {
        return false;
    };
    type Query = unsafe extern "C" fn(*mut c_int) -> c_int;
    type Attribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
    type SetDevice = unsafe extern "C" fn(c_int) -> c_int;
    type Create = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type Destroy = unsafe extern "C" fn(*mut c_void) -> c_int;

    // Bind the CUDA and cuBLAS public C APIs while their libraries remain loaded.
    unsafe {
        let (Ok(runtime_version), Ok(driver_version), Ok(count), Ok(attribute), Ok(set_device)) = (
            runtime.get::<Query>(b"cudaRuntimeGetVersion\0"),
            runtime.get::<Query>(b"cudaDriverGetVersion\0"),
            runtime.get::<Query>(b"cudaGetDeviceCount\0"),
            runtime.get::<Attribute>(b"cudaDeviceGetAttribute\0"),
            runtime.get::<SetDevice>(b"cudaSetDevice\0"),
        ) else {
            return false;
        };
        let (Ok(create), Ok(destroy)) = (
            blas.get::<Create>(b"cublasCreate_v2\0"),
            blas.get::<Destroy>(b"cublasDestroy_v2\0"),
        ) else {
            return false;
        };
        let (mut runtime_api, mut driver_api, mut devices) = (0, 0, 0);
        if runtime_version(&mut runtime_api) != 0
            || driver_version(&mut driver_api) != 0
            || runtime_api < minimum_version
            || driver_api < minimum_version
            || count(&mut devices) != 0
            || devices <= 0
        {
            return false;
        }
        let minimum_capability = if cfg!(target_arch = "aarch64") {
            (8, 0)
        } else {
            (7, 5)
        };
        // Whisper defaults to the first CUDA device visible to the application.
        const DEVICE: c_int = 0;
        const CAPABILITY_MAJOR: c_int = 75;
        const CAPABILITY_MINOR: c_int = 76;
        let (mut major, mut minor) = (0, 0);
        if attribute(&mut major, CAPABILITY_MAJOR, DEVICE) != 0
            || attribute(&mut minor, CAPABILITY_MINOR, DEVICE) != 0
            || (major, minor) < minimum_capability
            || set_device(DEVICE) != 0
        {
            return false;
        }
        let mut handle = std::ptr::null_mut();
        create(&mut handle) == 0 && destroy(handle) == 0
    }
}
