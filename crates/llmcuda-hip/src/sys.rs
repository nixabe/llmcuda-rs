//! The two AMD libraries this crate calls, found and bound at run time.
//!
//! `amdhip64` is the HIP runtime; `amd_comgr` is the code object manager, the
//! compiler the runtime's own `hiprtc` is a wrapper over. Both ship with the
//! Radeon display driver, so neither needs an SDK installed — and `hiprtc`
//! does not ship with the driver, which is why kernels are compiled through
//! comgr directly (see [`crate::comgr`]).
//!
//! Declarations follow `hip/hip_runtime_api.h` and `amd_comgr.h` as of ROCm
//! 7.1. Only the major versions those headers describe are accepted: comgr
//! renumbered `amd_comgr_language_t` between 2 and 3, so a library that
//! merely exports the right names is not known to mean the same thing by
//! them.

use core::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void};
use std::sync::OnceLock;

use libloading::Library;

/// `hipError_t`. Zero is success.
pub type HipStatus = c_int;
pub type RawStream = *mut c_void;
pub type RawEvent = *mut c_void;
pub type RawModule = *mut c_void;
pub type RawFunction = *mut c_void;
pub type RawGraph = *mut c_void;
pub type RawGraphExec = *mut c_void;

pub const HIP_SUCCESS: HipStatus = 0;
pub const HIP_ERROR_INVALID_VALUE: HipStatus = 1;
pub const HIP_ERROR_INVALID_DEVICE: HipStatus = 101;
/// `hipErrorNotFound`.
pub const HIP_ERROR_NOT_FOUND: HipStatus = 500;

/// `hipMemcpyKind`.
pub const MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

pub const EVENT_DEFAULT: c_uint = 0x0;
pub const EVENT_BLOCKING_SYNC: c_uint = 0x1;
pub const EVENT_DISABLE_TIMING: c_uint = 0x2;

pub const HOST_MALLOC_DEFAULT: c_uint = 0x0;
/// `hipHostMallocMapped`: the device may read the allocation in place.
pub const HOST_MALLOC_MAPPED: c_uint = 0x2;
/// `hipHostMallocNonCoherent`: the device may cache what it reads of the
/// allocation, which the host must then not change under it.
pub const HOST_MALLOC_NON_COHERENT: c_uint = 0x8000_0000;

/// `hipFuncAttributeMaxDynamicSharedMemorySize`.
pub const FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE: c_int = 8;

/// `hipStreamCaptureMode`.
pub const CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CAPTURE_MODE_RELAXED: c_int = 2;

/// `hipDeviceProp_tR0600`: what `hipGetDevicePropertiesR0600` fills.
///
/// The `R0600` suffix is the runtime's own ABI version for this layout, so
/// the struct is fixed for as long as that symbol exists. Its size and the
/// offset of `gcn_arch_name` are asserted below against what the 7.1 runtime
/// was measured to write.
#[repr(C)]
pub struct DeviceProperties {
    pub name: [c_char; 256],
    pub uuid: [c_char; 16],
    pub luid: [c_char; 8],
    pub luid_device_node_mask: c_uint,
    pub total_global_mem: usize,
    pub shared_mem_per_block: usize,
    pub regs_per_block: c_int,
    pub warp_size: c_int,
    pub mem_pitch: usize,
    pub max_threads_per_block: c_int,
    pub max_threads_dim: [c_int; 3],
    pub max_grid_size: [c_int; 3],
    pub clock_rate: c_int,
    pub total_const_mem: usize,
    pub major: c_int,
    pub minor: c_int,
    pub texture_alignment: usize,
    pub texture_pitch_alignment: usize,
    pub device_overlap: c_int,
    pub multi_processor_count: c_int,
    pub kernel_exec_timeout_enabled: c_int,
    pub integrated: c_int,
    pub can_map_host_memory: c_int,
    pub compute_mode: c_int,
    /// `maxTexture1D` through `maxSurfaceCubemapLayered`: forty `int`s of
    /// image limits this engine has no use for.
    pub texture_and_surface_limits: [c_int; 40],
    pub surface_alignment: usize,
    pub concurrent_kernels: c_int,
    pub ecc_enabled: c_int,
    pub pci_bus_id: c_int,
    pub pci_device_id: c_int,
    pub pci_domain_id: c_int,
    pub tcc_driver: c_int,
    pub async_engine_count: c_int,
    pub unified_addressing: c_int,
    pub memory_clock_rate: c_int,
    pub memory_bus_width: c_int,
    pub l2_cache_size: c_int,
    pub persisting_l2_cache_max_size: c_int,
    pub max_threads_per_multi_processor: c_int,
    pub stream_priorities_supported: c_int,
    pub global_l1_cache_supported: c_int,
    pub local_l1_cache_supported: c_int,
    pub shared_mem_per_multiprocessor: usize,
    pub regs_per_multiprocessor: c_int,
    pub managed_memory: c_int,
    pub is_multi_gpu_board: c_int,
    pub multi_gpu_board_group_id: c_int,
    pub host_native_atomic_supported: c_int,
    pub single_to_double_precision_perf_ratio: c_int,
    pub pageable_memory_access: c_int,
    pub concurrent_managed_access: c_int,
    pub compute_preemption_supported: c_int,
    pub can_use_host_pointer_for_registered_mem: c_int,
    pub cooperative_launch: c_int,
    pub cooperative_multi_device_launch: c_int,
    pub shared_mem_per_block_optin: usize,
    pub pageable_memory_access_uses_host_page_tables: c_int,
    pub direct_managed_mem_access_from_host: c_int,
    pub max_blocks_per_multi_processor: c_int,
    pub access_policy_max_window_size: c_int,
    pub reserved_shared_mem_per_block: usize,
    /// `hostRegisterSupported` through `unifiedFunctionPointers`.
    pub feature_flags: [c_int; 13],
    pub reserved: [c_int; 63],
    pub hip_reserved: [c_int; 32],
    pub gcn_arch_name: [c_char; 256],
    pub max_shared_memory_per_multi_processor: usize,
    pub clock_instruction_rate: c_int,
    /// `hipDeviceArch_t`: one word of feature bits.
    pub arch: c_uint,
    pub hdp_mem_flush_cntl: *mut c_uint,
    pub hdp_reg_flush_cntl: *mut c_uint,
    pub cooperative_multi_device_unmatched: [c_int; 4],
    pub is_large_bar: c_int,
    pub asic_revision: c_int,
}

// Measured on the 7.1 runtime: a sentinel-filled buffer came back with
// exactly this many bytes written and the architecture name at this offset.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<DeviceProperties>() == 1472);
    assert!(core::mem::offset_of!(DeviceProperties, gcn_arch_name) == 1160);
    assert!(core::mem::offset_of!(DeviceProperties, total_global_mem) == 288);
    assert!(core::mem::offset_of!(DeviceProperties, multi_processor_count) == 388);
    assert!(core::mem::offset_of!(DeviceProperties, memory_clock_rate) == 608);
};

/// Bind every named symbol of one library into a struct of function
/// pointers. The field names are the exported names.
macro_rules! library {
    (
        $(#[$meta:meta])*
        pub struct $name:ident {
            $(fn $f:ident($($a:ty),* $(,)?) -> $r:ty;)*
        }
    ) => {
        $(#[$meta])*
        #[allow(non_snake_case)]
        pub struct $name {
            /// Never unloaded: the function pointers below point into it.
            _library: Library,
            $(pub $f: unsafe extern "C" fn($($a),*) -> $r,)*
        }

        impl $name {
            #[allow(non_snake_case)]
            fn bind(library: Library) -> Result<Self, String> {
                $(
                    // SAFETY: the symbol is declared with the signature the
                    // library's own header gives it.
                    let $f = *unsafe {
                        library.get::<unsafe extern "C" fn($($a),*) -> $r>(
                            concat!(stringify!($f), "\0").as_bytes(),
                        )
                    }
                    .map_err(|e| format!("{}: {e}", stringify!($f)))?;
                )*
                Ok(Self { _library: library, $($f,)* })
            }

            /// A table of a library that is not there, whose every entry
            /// aborts: for a test to put in the ones it answers itself.
            #[cfg(all(test, unix))]
            #[allow(non_snake_case, dead_code)]
            pub fn absent() -> Self {
                $(
                    unsafe extern "C" fn $f($(_: $a),*) -> $r {
                        unimplemented!(stringify!($f))
                    }
                )*
                let library = libloading::os::unix::Library::this();
                Self { _library: library.into(), $($f,)* }
            }
        }
    };
}

library! {
    /// The HIP runtime.
    pub struct Hip {
        fn hipInit(c_uint) -> HipStatus;
        fn hipRuntimeGetVersion(*mut c_int) -> HipStatus;
        fn hipGetDeviceCount(*mut c_int) -> HipStatus;
        fn hipSetDevice(c_int) -> HipStatus;
        fn hipGetDevicePropertiesR0600(*mut DeviceProperties, c_int) -> HipStatus;
        fn hipMemGetInfo(*mut usize, *mut usize) -> HipStatus;
        fn hipDeviceSynchronize() -> HipStatus;
        fn hipGetErrorName(HipStatus) -> *const c_char;

        fn hipStreamCreate(*mut RawStream) -> HipStatus;
        fn hipStreamDestroy(RawStream) -> HipStatus;
        fn hipStreamSynchronize(RawStream) -> HipStatus;
        fn hipStreamWaitEvent(RawStream, RawEvent, c_uint) -> HipStatus;

        fn hipMalloc(*mut *mut c_void, usize) -> HipStatus;
        fn hipFree(*mut c_void) -> HipStatus;
        fn hipHostMalloc(*mut *mut c_void, usize, c_uint) -> HipStatus;
        fn hipHostFree(*mut c_void) -> HipStatus;
        fn hipHostGetDevicePointer(*mut *mut c_void, *mut c_void, c_uint) -> HipStatus;
        fn hipMemcpyAsync(*mut c_void, *const c_void, usize, c_int, RawStream) -> HipStatus;
        fn hipMemsetAsync(*mut c_void, c_int, usize, RawStream) -> HipStatus;

        fn hipModuleLoadData(*mut RawModule, *const c_void) -> HipStatus;
        fn hipModuleUnload(RawModule) -> HipStatus;
        fn hipModuleGetFunction(*mut RawFunction, RawModule, *const c_char) -> HipStatus;
        fn hipModuleLaunchKernel(
            RawFunction,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            RawStream,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> HipStatus;
        fn hipFuncSetAttribute(*const c_void, c_int, c_int) -> HipStatus;

        fn hipEventCreateWithFlags(*mut RawEvent, c_uint) -> HipStatus;
        fn hipEventDestroy(RawEvent) -> HipStatus;
        fn hipEventRecord(RawEvent, RawStream) -> HipStatus;
        fn hipEventSynchronize(RawEvent) -> HipStatus;
        fn hipEventElapsedTime(*mut f32, RawEvent, RawEvent) -> HipStatus;

        fn hipStreamBeginCapture(RawStream, c_int) -> HipStatus;
        fn hipStreamEndCapture(RawStream, *mut RawGraph) -> HipStatus;
        fn hipGraphGetNodes(RawGraph, *mut *mut c_void, *mut usize) -> HipStatus;
        fn hipGraphInstantiateWithFlags(*mut RawGraphExec, RawGraph, c_ulonglong) -> HipStatus;
        fn hipGraphUpload(RawGraphExec, RawStream) -> HipStatus;
        fn hipGraphLaunch(RawGraphExec, RawStream) -> HipStatus;
        fn hipGraphExecDestroy(RawGraphExec) -> HipStatus;
        fn hipGraphDestroy(RawGraph) -> HipStatus;
    }
}

/// A comgr handle: every one is a struct holding a single 64-bit value,
/// passed by value.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ComgrHandle(pub u64);

/// `amd_comgr_status_t`. Zero is success.
pub type ComgrStatus = c_int;

/// `amd_comgr_language_t`, as numbered from comgr 3.0.
pub const COMGR_LANGUAGE_HIP: c_int = 0x3;

/// `amd_comgr_data_kind_t`.
pub const COMGR_DATA_KIND_SOURCE: c_int = 0x1;
pub const COMGR_DATA_KIND_INCLUDE: c_int = 0x2;
pub const COMGR_DATA_KIND_LOG: c_int = 0x5;
pub const COMGR_DATA_KIND_BC: c_int = 0x6;
pub const COMGR_DATA_KIND_EXECUTABLE: c_int = 0x8;

/// `amd_comgr_action_kind_t`.
pub const COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE: c_int = 0x7;
pub const COMGR_ACTION_CODEGEN_BC_TO_ASSEMBLY: c_int = 0x5;
pub const COMGR_ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC: c_int = 0xC;
pub const COMGR_ACTION_COMPILE_SOURCE_TO_RELOCATABLE: c_int = 0xD;

library! {
    /// The code object manager.
    pub struct Comgr {
        fn amd_comgr_get_version(*mut usize, *mut usize) -> ();
        fn amd_comgr_status_string(ComgrStatus, *mut *const c_char) -> ComgrStatus;

        fn amd_comgr_create_data(c_int, *mut ComgrHandle) -> ComgrStatus;
        fn amd_comgr_release_data(ComgrHandle) -> ComgrStatus;
        fn amd_comgr_set_data(ComgrHandle, usize, *const c_char) -> ComgrStatus;
        fn amd_comgr_set_data_name(ComgrHandle, *const c_char) -> ComgrStatus;
        fn amd_comgr_get_data(ComgrHandle, *mut usize, *mut c_char) -> ComgrStatus;

        fn amd_comgr_create_data_set(*mut ComgrHandle) -> ComgrStatus;
        fn amd_comgr_destroy_data_set(ComgrHandle) -> ComgrStatus;
        fn amd_comgr_data_set_add(ComgrHandle, ComgrHandle) -> ComgrStatus;

        fn amd_comgr_create_action_info(*mut ComgrHandle) -> ComgrStatus;
        fn amd_comgr_destroy_action_info(ComgrHandle) -> ComgrStatus;
        fn amd_comgr_action_info_set_language(ComgrHandle, c_int) -> ComgrStatus;
        fn amd_comgr_action_info_set_isa_name(ComgrHandle, *const c_char) -> ComgrStatus;
        fn amd_comgr_action_info_set_option_list(
            ComgrHandle,
            *const *const c_char,
            usize,
        ) -> ComgrStatus;
        fn amd_comgr_action_info_set_logging(ComgrHandle, bool) -> ComgrStatus;

        fn amd_comgr_do_action(c_int, ComgrHandle, ComgrHandle, ComgrHandle) -> ComgrStatus;
        fn amd_comgr_action_data_count(ComgrHandle, c_int, *mut usize) -> ComgrStatus;
        fn amd_comgr_action_data_get_data(
            ComgrHandle,
            c_int,
            usize,
            *mut ComgrHandle,
        ) -> ComgrStatus;
    }
}

// SAFETY: both are tables of function pointers into libraries that are never
// unloaded; the libraries' own entry points are callable from any thread.
unsafe impl Send for Hip {}
// SAFETY: as above.
unsafe impl Sync for Hip {}
// SAFETY: as above. comgr's entry points are serialized by `crate::comgr`.
unsafe impl Send for Comgr {}
// SAFETY: as above.
unsafe impl Sync for Comgr {}

/// The major version of the HIP runtime these declarations describe.
pub const HIP_MAJOR: c_int = 7;
/// The major version of comgr these declarations describe.
pub const COMGR_MAJOR: usize = 3;

/// File names a library goes by, most specific first. An explicit path in
/// `var` replaces the search; `HIP_PATH`, which an installed SDK sets, is
/// searched before the system's own directories.
fn open(var: &str, names: &[&str]) -> Result<Library, String> {
    if let Some(path) = std::env::var_os(var) {
        // SAFETY: loading a library runs its initializers. The path is the
        // user's own statement of which library to trust.
        return unsafe { Library::new(&path) }
            .map_err(|e| format!("{var}={}: {e}", path.to_string_lossy()));
    }
    let sdk_bin =
        std::env::var_os("HIP_PATH").map(|root| std::path::PathBuf::from(root).join("bin"));
    let mut tried = Vec::new();
    for name in names {
        let candidates = sdk_bin
            .iter()
            .map(|bin| bin.join(name).into_os_string())
            .chain(core::iter::once(std::ffi::OsString::from(name)));
        for candidate in candidates {
            // SAFETY: as above; these are AMD's own library names, resolved
            // by the system loader.
            match unsafe { Library::new(&candidate) } {
                Ok(library) => return Ok(library),
                Err(e) => tried.push(format!("{}: {e}", candidate.to_string_lossy())),
            }
        }
    }
    Err(tried.join("; "))
}

#[cfg(windows)]
const HIP_NAMES: &[&str] = &["amdhip64_7.dll"];
#[cfg(not(windows))]
const HIP_NAMES: &[&str] = &["libamdhip64.so.7", "libamdhip64.so"];

#[cfg(windows)]
const COMGR_NAMES: &[&str] = &["amd_comgr_3.dll"];
#[cfg(not(windows))]
const COMGR_NAMES: &[&str] = &["libamd_comgr.so.3", "libamd_comgr.so"];

/// The most memory, in MB, the Windows runtime keeps of what was freed.
#[cfg(windows)]
pub const RESOURCE_CACHE_MB: u32 = 64;

/// Bound what the runtime keeps of freed device memory, unless the user
/// already has (`GPU_RESOURCE_CACHE_SIZE`, in MB).
///
/// The Windows runtime keeps freed allocations for reuse, and by default
/// nearly all of them: on a Radeon RX 9070, `hipFree` of 1,204 MiB in 71
/// allocations gave 64 MiB back to the system, at 64 MB of cache 921. A
/// server that frees a long sequence's caches or a vision tower's buffers
/// would otherwise hold its high-water mark of device memory for its life,
/// on a card the desktop shares. The runtime reads the variable when it
/// initializes, so this runs before the library is loaded. The Linux
/// runtime has no such cache and is left alone.
fn bound_the_resource_cache() {
    #[cfg(windows)]
    if std::env::var_os("GPU_RESOURCE_CACHE_SIZE").is_none() {
        // SAFETY: on Windows the environment is the system's, and setting
        // a variable is sound with other threads running (`set_var`'s
        // documentation).
        unsafe { std::env::set_var("GPU_RESOURCE_CACHE_SIZE", RESOURCE_CACHE_MB.to_string()) };
    }
}

/// The HIP runtime, loaded and initialized on first use.
///
/// `Err` is why it is not there, and is permanent for the process.
pub fn hip() -> Result<&'static Hip, &'static str> {
    static HIP: OnceLock<Result<Hip, String>> = OnceLock::new();
    HIP.get_or_init(|| {
        bound_the_resource_cache();
        let api = Hip::bind(open("LLMCUDA_HIP_LIBRARY", HIP_NAMES)?)?;
        // SAFETY: `hipInit` takes flags, of which zero is the only one
        // defined, and may be called more than once.
        let status = unsafe { (api.hipInit)(0) };
        if status != HIP_SUCCESS {
            return Err(format!("hipInit failed with status {status}"));
        }
        let mut version: c_int = 0;
        // SAFETY: the out-pointer is to a live `int`.
        let status = unsafe { (api.hipRuntimeGetVersion)(&mut version) };
        if status != HIP_SUCCESS {
            return Err(format!("hipRuntimeGetVersion failed with status {status}"));
        }
        // `HIP_VERSION` is major * 10^7 + minor * 10^5 + patch.
        let major = version / 10_000_000;
        if major != HIP_MAJOR {
            return Err(format!(
                "the HIP runtime is version {major}.x ({version}); this crate's declarations \
                 are for {HIP_MAJOR}.x"
            ));
        }
        Ok(api)
    })
    .as_ref()
    .map_err(String::as_str)
}

/// comgr, loaded on first use. `Err` as for [`hip`].
pub fn comgr() -> Result<&'static Comgr, &'static str> {
    static COMGR: OnceLock<Result<Comgr, String>> = OnceLock::new();
    COMGR
        .get_or_init(|| {
            let api = Comgr::bind(open("LLMCUDA_COMGR_LIBRARY", COMGR_NAMES)?)?;
            let (mut major, mut minor) = (0usize, 0usize);
            // SAFETY: both out-pointers are to live `size_t`s.
            unsafe { (api.amd_comgr_get_version)(&mut major, &mut minor) };
            if major != COMGR_MAJOR {
                return Err(format!(
                    "comgr is version {major}.{minor}; this crate's declarations are for \
                     {COMGR_MAJOR}.x"
                ));
            }
            Ok(api)
        })
        .as_ref()
        .map_err(String::as_str)
}

/// The HIP runtime's version as the one number it reports, if it loaded.
pub fn hip_version_number() -> Option<u32> {
    let api = hip().ok()?;
    let mut version: c_int = 0;
    // SAFETY: the out-pointer is to a live `int`.
    if unsafe { (api.hipRuntimeGetVersion)(&mut version) } != HIP_SUCCESS {
        return None;
    }
    u32::try_from(version).ok()
}

/// [`hip_version_number`] taken apart by the header's own formula,
/// `major * 10^7 + minor * 10^5 + patch`.
///
/// Only the major is certain. The driver's runtime carries a build number
/// for a patch, and one of six digits is indistinguishable here from a
/// larger minor: 71726434 reads as 7.17.26434 and may as well be 7.1 with
/// patch 726434.
pub fn hip_version() -> Option<(u32, u32, u32)> {
    let version = hip_version_number()?;
    Some((
        version / 10_000_000,
        version / 100_000 % 100,
        version % 100_000,
    ))
}

/// comgr's version as it reports it, if it loaded.
pub fn comgr_version() -> Option<(usize, usize)> {
    let api = comgr().ok()?;
    let (mut major, mut minor) = (0usize, 0usize);
    // SAFETY: both out-pointers are to live `size_t`s.
    unsafe { (api.amd_comgr_get_version)(&mut major, &mut minor) };
    Some((major, minor))
}
