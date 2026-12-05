//! Small uploads carried in a launch's arguments, in place of a copy the
//! runtime would make on its own schedule.

use super::*;

/// The most bytes an upload may be to travel as the arguments of kernels.
/// A decode step's pointer tables and a host embedding row (9 KiB) are
/// under it.
pub(super) const INLINE_UPLOAD_MAX: usize = 16 << 10;

/// The most bytes that travel as sixteen scalar arguments.
const INLINE_UPLOAD_BYTES: usize = 128;

/// The most bytes one launch of the wide kernel carries, in one aggregate
/// argument; a larger upload is several launches. The kernel argument
/// segment holds 4 KiB.
const INLINE_UPLOAD_WIDE: usize = 3 << 10;

/// Writes the first `n` bytes of sixteen words to `dst`, a thread a byte;
/// and the wide form, the first `n` bytes of an aggregate argument.
const INLINE_UPLOAD_SRC: &str = r#"
struct llmcuda_payload {
  unsigned long long w[384];
};
extern "C" __global__ void llmcuda_inline_upload_wide(unsigned char* dst, int n,
                                                      llmcuda_payload p) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    dst[i] = (unsigned char)(p.w[i >> 3] >> (8 * (i & 7)));
  }
}
extern "C" __global__ void llmcuda_inline_upload(
    unsigned char* dst, int n,
    unsigned long long w0, unsigned long long w1, unsigned long long w2, unsigned long long w3,
    unsigned long long w4, unsigned long long w5, unsigned long long w6, unsigned long long w7,
    unsigned long long w8, unsigned long long w9, unsigned long long w10, unsigned long long w11,
    unsigned long long w12, unsigned long long w13, unsigned long long w14,
    unsigned long long w15) {
  const unsigned long long w[16] = {w0, w1, w2,  w3,  w4,  w5,  w6,  w7,
                                    w8, w9, w10, w11, w12, w13, w14, w15};
  const int i = threadIdx.x;
  if (i < n) dst[i] = (unsigned char)(w[i >> 3] >> (8 * (i & 7)));
}
"#;

/// The upload kernels of each device, by ordinal, scalar and wide; `None`
/// where they could not be built, and uploads there stay copies.
static INLINE_UPLOAD: [OnceLock<Option<(HipKernel, HipKernel)>>; 16] =
    [const { OnceLock::new() }; 16];

/// On unless `LLMCUDA_HIP_INLINE_UPLOAD=0`, which keeps every upload a
/// copy, for A/B.
static INLINE_UPLOAD_ON: OnceLock<bool> = OnceLock::new();

/// A small upload as a kernel launch whose arguments are the bytes.
///
/// A copy from the host costs this runtime a wait for the stream however
/// few bytes it moves: about 50 us from an ordinary slice and 20 from
/// page-locked memory, measured on a Radeon RX 9070 (`hip_launch`), where a
/// queued kernel launch costs 1.5. A decode step uploads a handful of
/// pointers, positions and token ids, and each of those was such a wait.
/// Kernel arguments are read when the launch is submitted, so the slice has
/// been read by the time this returns, as the contract asks, and the write
/// takes its place in the stream's order.
///
/// `None` when the upload has to be a copy after all: a capture is open on
/// the stream (a graph would replay the bytes recorded, where a recorded
/// copy reads its source again), or the device has no upload kernel.
pub(super) fn inline_upload<T: Element>(
    stream: &Arc<HipStream>,
    src: &[T],
    dst: *mut c_void,
) -> Option<Result<(), HipError>> {
    if stream.capturing.load(Ordering::Relaxed)
        || !*INLINE_UPLOAD_ON
            .get_or_init(|| std::env::var("LLMCUDA_HIP_INLINE_UPLOAD").as_deref() != Ok("0"))
    {
        return None;
    }
    let (kernel, wide) = INLINE_UPLOAD
        .get(usize::try_from(stream.device.ordinal).ok()?)?
        .get_or_init(|| {
            let image = Hip::compile(&stream.context, INLINE_UPLOAD_SRC, "inline_upload").ok()?;
            let module = Hip::load(&stream.context, &image).ok()?;
            Some((
                Hip::kernel(&module, "llmcuda_inline_upload").ok()?,
                Hip::kernel(&module, "llmcuda_inline_upload_wide").ok()?,
            ))
        })
        .as_ref()?;
    let bytes = size_of_val(src);
    if bytes > INLINE_UPLOAD_BYTES {
        // SAFETY: an `Element` is plain data with no padding, so its bytes
        // are readable as bytes.
        let all = unsafe { core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), bytes) };
        return Some(inline_upload_wide(stream, wide, all, dst));
    }
    let mut words = [0u64; INLINE_UPLOAD_BYTES / 8];
    // SAFETY: an `Element` is plain data with no padding, `bytes` of it are
    // readable at `src`, and `words` holds at least that many bytes.
    unsafe {
        core::ptr::copy_nonoverlapping(
            src.as_ptr().cast::<u8>(),
            words.as_mut_ptr().cast::<u8>(),
            bytes,
        );
    }
    let address = dst as u64;
    let count = bytes as c_int;
    let mut args: [*mut c_void; 2 + INLINE_UPLOAD_BYTES / 8] = [core::ptr::null_mut(); 18];
    args[0] = core::ptr::from_ref(&address).cast_mut().cast();
    args[1] = core::ptr::from_ref(&count).cast_mut().cast();
    for (arg, word) in args[2..].iter_mut().zip(&words) {
        *arg = core::ptr::from_ref(word).cast_mut().cast();
    }
    let raw = match stream.submit() {
        Ok(raw) => raw,
        Err(e) => return Some(Err(e)),
    };
    // SAFETY: eighteen pointers to live values of the kernel's parameter
    // types, read before the call returns; the kernel writes `bytes` bytes
    // at `dst`, which the caller checked are inside the buffer.
    Some(check("hipModuleLaunchKernel", unsafe {
        (stream.api().hipModuleLaunchKernel)(
            kernel.raw,
            1,
            1,
            1,
            INLINE_UPLOAD_BYTES as c_uint,
            1,
            1,
            0,
            raw,
            args.as_mut_ptr(),
            core::ptr::null_mut(),
        )
    }))
}

/// `inline_upload` for more than sixteen words: launches of the wide kernel,
/// each carrying up to `INLINE_UPLOAD_WIDE` bytes in its one aggregate
/// argument, in order on the stream.
fn inline_upload_wide(
    stream: &Arc<HipStream>,
    kernel: &HipKernel,
    src: &[u8],
    dst: *mut c_void,
) -> Result<(), HipError> {
    let raw = stream.submit()?;
    let mut payload = [0u64; INLINE_UPLOAD_WIDE / 8];
    for (index, piece) in src.chunks(INLINE_UPLOAD_WIDE).enumerate() {
        // SAFETY: `payload` holds `INLINE_UPLOAD_WIDE` bytes and a piece is
        // at most that many.
        unsafe {
            core::ptr::copy_nonoverlapping(
                piece.as_ptr(),
                payload.as_mut_ptr().cast::<u8>(),
                piece.len(),
            );
        }
        let address = dst as u64 + (index * INLINE_UPLOAD_WIDE) as u64;
        let count = piece.len() as c_int;
        let mut args: [*mut c_void; 3] = [
            core::ptr::from_ref(&address).cast_mut().cast(),
            core::ptr::from_ref(&count).cast_mut().cast(),
            payload.as_mut_ptr().cast(),
        ];
        // SAFETY: three pointers to live values of the kernel's parameter
        // types — the aggregate is `INLINE_UPLOAD_WIDE` bytes, as `payload`
        // is — read before the call returns; the kernel writes `count`
        // bytes at `address`, inside the range the caller checked.
        check("hipModuleLaunchKernel", unsafe {
            (stream.api().hipModuleLaunchKernel)(
                kernel.raw,
                1,
                1,
                1,
                256,
                1,
                1,
                0,
                raw,
                args.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        })?;
    }
    Ok(())
}
