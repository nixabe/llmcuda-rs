//! Kernel source to a loadable code object, through comgr.
//!
//! HIP's runtime compiler is `hiprtc`, and `hiprtc` is a wrapper: it adds a
//! header of HIP's spellings to the caller's source and hands both to comgr,
//! which holds the actual compiler (clang with the AMDGPU backend) and the
//! device libraries. The display driver ships the HIP runtime and comgr and
//! does not ship `hiprtc`, so this module is that wrapper — the same two
//! comgr actions with the same options, taken from
//! `hipamd/src/hiprtc/hiprtcInternal.cpp` (`RTCCompileProgram`) and
//! `hipamd/src/hip_comgr_helper.cpp` (`compileToExecutable`) as of ROCm 7.1,
//! with [`RUNTIME_HEADER`] in place of the header `hiprtc` embeds.
//!
//! The result is a code object for one architecture. It is not portable to
//! another, so the cache is keyed by architecture as well as by source.

use core::ffi::{c_char, c_int};
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{Arc, Mutex};

use tracing::debug;

use crate::sys::{self, Comgr, ComgrHandle};

/// The kernel dialect's spellings, force-included ahead of every source.
pub const RUNTIME_HEADER: &str = include_str!("runtime.h");

/// The name the header is included by.
const RUNTIME_HEADER_NAME: &str = "llmcuda_hip_runtime.h";

/// How many times comgr has actually been asked to compile, as opposed to a
/// repeat served from the cache.
static INVOCATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many times the compiler has actually been run: a compile served from
/// the cache does not count.
pub fn invocations() -> u64 {
    INVOCATIONS.load(std::sync::atomic::Ordering::Relaxed)
}

type Cache = Mutex<HashMap<(String, String), Arc<[u8]>>>;

/// Code objects by `(architecture, source)`.
static CACHE: std::sync::LazyLock<Cache> = std::sync::LazyLock::new(Default::default);

/// comgr drives one compiler instance through temporary files; nothing in
/// its interface says two actions may run at once, so they do not.
static COMPILER: Mutex<()> = Mutex::new(());

/// The comgr name of a device architecture: `gfx1201` is
/// `amdgcn-amd-amdhsa--gfx1201`.
pub fn isa_name(arch: &str) -> String {
    format!("amdgcn-amd-amdhsa--{arch}")
}

/// Compile `source` for `arch`, the device's own name for its architecture.
///
/// `name` identifies the kernel in diagnostics. A repeat of the same source
/// for the same architecture is served from a cache; failures are not
/// cached, because the compiler's diagnostics are the whole value of one.
pub fn compile(arch: &str, source: &str, name: &str) -> Result<Arc<[u8]>, String> {
    let key = (arch.to_owned(), source.to_owned());
    if let Some(hit) = CACHE
        .lock()
        .expect("the code object cache is never held across a panic")
        .get(&key)
        .cloned()
    {
        debug!("comgr {name}: {} source bytes, cache hit", source.len());
        return Ok(hit);
    }

    let api = sys::comgr().map_err(|e| format!("{name}: comgr is not available: {e}"))?;
    INVOCATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let started = std::time::Instant::now();
    let result = {
        let _one_at_a_time = COMPILER
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        compile_uncached(api, arch, source, name)
    };
    debug!(
        "comgr {name}: {} source bytes for {arch} in {:.0} ms{}",
        source.len(),
        started.elapsed().as_secs_f64() * 1e3,
        if result.is_ok() { "" } else { " — FAILED" },
    );

    let image: Arc<[u8]> = result.map_err(|e| format!("{name}: {e}"))?.into();
    CACHE
        .lock()
        .expect("the code object cache is never held across a panic")
        .insert(key, image.clone());
    Ok(image)
}

/// The options `hiprtc` compiles with, less its own header and plus ours.
fn compile_options() -> Vec<String> {
    let mut options = vec!["-O3".to_owned()];
    // The runtime runs kernels in workgroup-processor mode unless told
    // otherwise by the same variable, and a kernel is compiled for the mode
    // it will run in.
    if std::env::var("GPU_ENABLE_WGP_MODE").is_ok_and(|v| v == "0") {
        options.push("-mcumode".to_owned());
    }
    if let Some((major, minor, patch)) = sys::hip_version() {
        options.push(format!("--hip-version={major}.{minor}.{patch}"));
        options.push(format!("-DHIP_VERSION_MAJOR={major}"));
        options.push(format!("-DHIP_VERSION_MINOR={minor}"));
        options.push(format!("-DHIP_VERSION_PATCH={patch}"));
    }
    options.extend(
        [
            "-Wno-gnu-line-marker",
            "-Wno-missing-prototypes",
            // No SDK headers are assumed to exist; the dialect is the
            // force-included header and nothing else.
            "-nogpuinc",
            "-fdeclspec",
            // A product fuses into a sum where a kernel says `fmaf` and
            // nowhere else; see the arithmetic section of the header.
            "-ffp-contract=off",
            "-include",
            RUNTIME_HEADER_NAME,
        ]
        .map(str::to_owned),
    );
    if cfg!(windows) {
        options.extend(
            [
                "-target",
                "x86_64-pc-windows-msvc",
                "-fms-extensions",
                "-fms-compatibility",
            ]
            .map(str::to_owned),
        );
    }
    options
}

fn compile_uncached(api: &Comgr, arch: &str, source: &str, name: &str) -> Result<Vec<u8>, String> {
    let isa = isa_name(arch);

    let inputs = DataSet::new(api)?;
    inputs.add(
        sys::COMGR_DATA_KIND_INCLUDE,
        RUNTIME_HEADER_NAME,
        RUNTIME_HEADER.as_bytes(),
    )?;
    // The source's name is a file name to the compiler, which writes it to a
    // temporary directory and prints it in diagnostics.
    let file: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    inputs.add(
        sys::COMGR_DATA_KIND_SOURCE,
        &format!("{file}.hip"),
        source.as_bytes(),
    )?;

    let relocatable = DataSet::new(api)?;
    let compiling = Action::new(api, &isa, &compile_options())?;
    // SAFETY: every handle is live and of the kind the action takes.
    let status = unsafe {
        (api.amd_comgr_do_action)(
            sys::COMGR_ACTION_COMPILE_SOURCE_TO_RELOCATABLE,
            compiling.0,
            inputs.handle,
            relocatable.handle,
        )
    };
    if status != 0 {
        return Err(diagnostics(api, &relocatable, status));
    }
    if let Some(dir) = std::env::var_os(ASM_DIR_VAR) {
        let path = std::path::Path::new(&dir).join(format!("{file}.s"));
        match assembly(api, &isa, &inputs) {
            Ok(text) => {
                if let Err(e) = std::fs::write(&path, text) {
                    tracing::warn!("{}: {e}", path.display());
                }
            }
            Err(e) => tracing::warn!("{name}: no assembly listing: {e}"),
        }
    }

    let executable = DataSet::new(api)?;
    let linking = Action::new(api, &isa, &[])?;
    // SAFETY: as above.
    let status = unsafe {
        (api.amd_comgr_do_action)(
            sys::COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE,
            linking.0,
            relocatable.handle,
            executable.handle,
        )
    };
    if status != 0 {
        return Err(diagnostics(api, &executable, status));
    }

    match executable.count(sys::COMGR_DATA_KIND_EXECUTABLE)? {
        1 => executable.bytes(sys::COMGR_DATA_KIND_EXECUTABLE, 0),
        n => Err(format!("comgr produced {n} code objects from one source")),
    }
}

/// Names a directory to write each kernel source's device assembly into as
/// it is compiled, `<source name>.s`: what the compiler made of a kernel,
/// for reading. This backend's counterpart of `cuobjdump -sass`. A source
/// already compiled in this process is not compiled again, so not written
/// again.
pub const ASM_DIR_VAR: &str = "LLMCUDA_HIP_ASM_DIR";

/// The device assembly the compiler emits for `inputs`, by compiling them a
/// second time to bitcode and generating assembly from that: the driver's
/// comgr refuses the disassembly actions.
fn assembly(api: &Comgr, isa: &str, inputs: &DataSet<'_>) -> Result<Vec<u8>, String> {
    let bitcode = DataSet::new(api)?;
    let compiling = Action::new(api, isa, &compile_options())?;
    // SAFETY: every handle is live and of the kind the action takes.
    let status = unsafe {
        (api.amd_comgr_do_action)(
            sys::COMGR_ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC,
            compiling.0,
            inputs.handle,
            bitcode.handle,
        )
    };
    if status != 0 {
        return Err(diagnostics(api, &bitcode, status));
    }
    // Codegen takes bitcode and nothing else, and a compile's output set
    // also holds its log.
    let module = DataSet::new(api)?;
    module.add(
        sys::COMGR_DATA_KIND_BC,
        "kernels.bc",
        &bitcode.bytes(sys::COMGR_DATA_KIND_BC, 0)?,
    )?;
    let listing = DataSet::new(api)?;
    let generating = Action::new(api, isa, &["-O3".to_owned()])?;
    // SAFETY: as above.
    let status = unsafe {
        (api.amd_comgr_do_action)(
            sys::COMGR_ACTION_CODEGEN_BC_TO_ASSEMBLY,
            generating.0,
            module.handle,
            listing.handle,
        )
    };
    if status != 0 {
        return Err(diagnostics(api, &listing, status));
    }
    listing.bytes(sys::COMGR_DATA_KIND_SOURCE, 0)
}

/// What a failed action left in its log, or the status alone if nothing.
fn diagnostics(api: &Comgr, output: &DataSet<'_>, status: sys::ComgrStatus) -> String {
    let mut log = String::new();
    for index in 0..output.count(sys::COMGR_DATA_KIND_LOG).unwrap_or(0) {
        if let Ok(bytes) = output.bytes(sys::COMGR_DATA_KIND_LOG, index) {
            log.push_str(&String::from_utf8_lossy(&bytes));
        }
    }
    let log = log.trim();
    if log.is_empty() {
        status_text(api, status)
    } else {
        log.to_owned()
    }
}

fn status_text(api: &Comgr, status: sys::ComgrStatus) -> String {
    let mut text: *const c_char = core::ptr::null();
    // SAFETY: the out-pointer is live; on success it is set to a static
    // string the library owns.
    let ok = unsafe { (api.amd_comgr_status_string)(status, &mut text) } == 0;
    if ok && !text.is_null() {
        // SAFETY: a NUL-terminated static string, per the call above.
        unsafe { core::ffi::CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned()
    } else {
        format!("comgr status {status}")
    }
}

fn ok(api: &Comgr, what: &str, status: sys::ComgrStatus) -> Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{what}: {}", status_text(api, status)))
    }
}

fn c_string(what: &str, text: &str) -> Result<CString, String> {
    CString::new(text).map_err(|_| format!("{what} contains a NUL byte"))
}

/// A comgr data set, destroyed when dropped.
struct DataSet<'a> {
    api: &'a Comgr,
    handle: ComgrHandle,
}

impl<'a> DataSet<'a> {
    fn new(api: &'a Comgr) -> Result<Self, String> {
        let mut handle = ComgrHandle(0);
        // SAFETY: the out-pointer is to a live handle.
        let status = unsafe { (api.amd_comgr_create_data_set)(&mut handle) };
        ok(api, "amd_comgr_create_data_set", status)?;
        Ok(Self { api, handle })
    }

    /// Add `bytes` to the set as a data object of `kind` named `name`.
    fn add(&self, kind: c_int, name: &str, bytes: &[u8]) -> Result<(), String> {
        let api = self.api;
        let name = c_string("a comgr data name", name)?;
        let mut data = ComgrHandle(0);
        // SAFETY: the out-pointer is to a live handle.
        let status = unsafe { (api.amd_comgr_create_data)(kind, &mut data) };
        ok(api, "amd_comgr_create_data", status)?;
        // The set takes its own reference; ours is released whatever
        // happens below.
        let result = (|| {
            // SAFETY: `data` is live; comgr copies `bytes` before returning.
            let status = unsafe {
                (api.amd_comgr_set_data)(data, bytes.len(), bytes.as_ptr().cast::<c_char>())
            };
            ok(api, "amd_comgr_set_data", status)?;
            // SAFETY: `data` is live and `name` is NUL-terminated.
            let status = unsafe { (api.amd_comgr_set_data_name)(data, name.as_ptr()) };
            ok(api, "amd_comgr_set_data_name", status)?;
            // SAFETY: both handles are live.
            let status = unsafe { (api.amd_comgr_data_set_add)(self.handle, data) };
            ok(api, "amd_comgr_data_set_add", status)
        })();
        // SAFETY: `data` was created above and is released once.
        unsafe { (api.amd_comgr_release_data)(data) };
        result
    }

    /// How many data objects of `kind` an action put in the set.
    fn count(&self, kind: c_int) -> Result<usize, String> {
        let mut count = 0usize;
        // SAFETY: the handle is live and the out-pointer is to a live count.
        let status =
            unsafe { (self.api.amd_comgr_action_data_count)(self.handle, kind, &mut count) };
        ok(self.api, "amd_comgr_action_data_count", status)?;
        Ok(count)
    }

    /// The contents of the `index`th data object of `kind`.
    fn bytes(&self, kind: c_int, index: usize) -> Result<Vec<u8>, String> {
        let api = self.api;
        let mut data = ComgrHandle(0);
        // SAFETY: the handle is live and the out-pointer is to a live handle.
        let status =
            unsafe { (api.amd_comgr_action_data_get_data)(self.handle, kind, index, &mut data) };
        ok(api, "amd_comgr_action_data_get_data", status)?;
        let result = (|| {
            let mut size = 0usize;
            // SAFETY: a null buffer asks for the size alone.
            let status =
                unsafe { (api.amd_comgr_get_data)(data, &mut size, core::ptr::null_mut()) };
            ok(api, "amd_comgr_get_data", status)?;
            let mut bytes = vec![0u8; size];
            // SAFETY: the buffer is `size` bytes, which is what comgr was
            // just told it may write.
            let status = unsafe {
                (api.amd_comgr_get_data)(data, &mut size, bytes.as_mut_ptr().cast::<c_char>())
            };
            ok(api, "amd_comgr_get_data", status)?;
            bytes.truncate(size);
            Ok(bytes)
        })();
        // SAFETY: `get_data` handed out a reference, released once here.
        unsafe { (api.amd_comgr_release_data)(data) };
        result
    }
}

impl Drop for DataSet<'_> {
    fn drop(&mut self) {
        // SAFETY: created in `new`, destroyed once.
        unsafe { (self.api.amd_comgr_destroy_data_set)(self.handle) };
    }
}

/// What a comgr action is told: language, target, options. Destroyed when
/// dropped.
struct Action<'a>(ComgrHandle, &'a Comgr);

impl<'a> Action<'a> {
    fn new(api: &'a Comgr, isa: &str, options: &[String]) -> Result<Self, String> {
        let mut handle = ComgrHandle(0);
        // SAFETY: the out-pointer is to a live handle.
        let status = unsafe { (api.amd_comgr_create_action_info)(&mut handle) };
        ok(api, "amd_comgr_create_action_info", status)?;
        let action = Self(handle, api);

        // SAFETY: the handle is live.
        let status =
            unsafe { (api.amd_comgr_action_info_set_language)(handle, sys::COMGR_LANGUAGE_HIP) };
        ok(api, "amd_comgr_action_info_set_language", status)?;

        let isa_c = c_string("an architecture name", isa)?;
        // SAFETY: the handle is live and the name NUL-terminated.
        let status = unsafe { (api.amd_comgr_action_info_set_isa_name)(handle, isa_c.as_ptr()) };
        ok(api, "amd_comgr_action_info_set_isa_name", status)
            .map_err(|e| format!("{e} ({isa} is not an architecture this comgr compiles for)"))?;

        let owned = options
            .iter()
            .map(|o| c_string("a compiler option", o))
            .collect::<Result<Vec<_>, _>>()?;
        let pointers: Vec<*const c_char> = owned.iter().map(|o| o.as_ptr()).collect();
        // SAFETY: `pointers` holds `len` NUL-terminated strings that outlive
        // the call; comgr copies them.
        let status = unsafe {
            (api.amd_comgr_action_info_set_option_list)(handle, pointers.as_ptr(), pointers.len())
        };
        ok(api, "amd_comgr_action_info_set_option_list", status)?;

        // Diagnostics come back as a log data object in the action's output.
        // SAFETY: the handle is live.
        let status = unsafe { (api.amd_comgr_action_info_set_logging)(handle, true) };
        ok(api, "amd_comgr_action_info_set_logging", status)?;
        Ok(action)
    }
}

impl Drop for Action<'_> {
    fn drop(&mut self) {
        // SAFETY: created in `new`, destroyed once.
        unsafe { (self.1.amd_comgr_destroy_action_info)(self.0) };
    }
}

/// Check that `image` is something the runtime's loader can be handed: a
/// 64-bit little-endian ELF for the AMD GPU machine whose section table
/// lies inside the bytes given. The loader takes a bare pointer and finds
/// the image's extent from its own headers, so this is the only bound there
/// is.
pub fn validate_code_object(image: &[u8]) -> Result<(), String> {
    /// `EM_AMDGPU`.
    const MACHINE: u16 = 224;
    const HEADER: usize = 64;

    if image.len() < HEADER || image[..4] != [0x7f, b'E', b'L', b'F'] {
        return Err("not an ELF image".to_owned());
    }
    if image[4] != 2 || image[5] != 1 {
        return Err("not a 64-bit little-endian ELF image".to_owned());
    }
    let u16_at = |at: usize| u16::from_le_bytes([image[at], image[at + 1]]);
    let machine = u16_at(18);
    if machine != MACHINE {
        return Err(format!(
            "an ELF image for machine {machine}, not for an AMD GPU ({MACHINE})"
        ));
    }
    let section_table = u64::from_le_bytes(image[40..48].try_into().expect("eight bytes"));
    let sections = u64::from(u16_at(58)) * u64::from(u16_at(60));
    if section_table
        .checked_add(sections)
        .is_none_or(|end| end > image.len() as u64)
    {
        return Err("a truncated ELF image: its section table runs past its end".to_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_architecture_is_named_as_comgr_names_it() {
        assert_eq!(isa_name("gfx1201"), "amdgcn-amd-amdhsa--gfx1201");
    }

    #[test]
    fn the_dialect_header_is_force_included_and_needs_no_sdk_headers() {
        let options = compile_options();
        let include = options
            .iter()
            .position(|o| o == "-include")
            .expect("the header is force-included");
        assert_eq!(options[include + 1], RUNTIME_HEADER_NAME);
        assert!(options.iter().any(|o| o == "-nogpuinc"));
        assert!(RUNTIME_HEADER.contains("__global__"));
    }

    fn elf(machine: u16, len: usize, section_table: u64, sections: u16) -> Vec<u8> {
        let mut image = vec![0u8; len];
        image[..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
        image[4] = 2;
        image[5] = 1;
        image[18..20].copy_from_slice(&machine.to_le_bytes());
        image[40..48].copy_from_slice(&section_table.to_le_bytes());
        image[58..60].copy_from_slice(&64u16.to_le_bytes());
        image[60..62].copy_from_slice(&sections.to_le_bytes());
        image
    }

    #[test]
    fn only_a_whole_amd_gpu_elf_is_a_code_object() {
        assert_eq!(validate_code_object(&elf(224, 512, 128, 6)), Ok(()));
        assert!(validate_code_object(b"\x7fELF").is_err(), "too short");
        assert!(validate_code_object(&[0u8; 128]).is_err(), "no magic");
        assert!(
            validate_code_object(&elf(62, 512, 128, 6))
                .unwrap_err()
                .contains("machine 62"),
            "an x86-64 object is not a kernel"
        );
        assert!(
            validate_code_object(&elf(224, 512, 128, 7))
                .unwrap_err()
                .contains("truncated"),
            "seven 64-byte section headers from 128 run past 512"
        );
        assert!(validate_code_object(&elf(224, 512, u64::MAX, 1)).is_err());
    }
}
