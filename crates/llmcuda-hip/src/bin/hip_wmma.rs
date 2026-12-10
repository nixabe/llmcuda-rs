//! What the wave matrix multiply does on device 0 with nothing in its way,
//! and what each thing the fp16 GEMM puts in its way costs.
//!
//! ```sh
//! cargo run --release -p llmcuda-hip --bin hip_wmma
//! ```
//!
//! The GEMM's inner step (`native/hgemm.h`) is `MT` activation operands,
//! `NT` weight operands and `MT * NT` multiplies a wave. This runs that
//! step with the operands held in registers, then with each load added,
//! over a grid that fills the card, and reports multiply-accumulates a
//! second: the first row is the ceiling a GEMM on this card is read
//! against, the others say which of its loads the distance is.
//! `LLMCUDA_PROBE_REPS` sets the repetitions (default 5).

use std::process::ExitCode;

use llmcuda_backend::{Backend, EventKind, KernelLaunch, LaunchDims, PushArg};
use llmcuda_hip::{Hip, HipError};
use tracing::{error, info};

const SRC: &str = r#"
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef signed char v8i8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8h load_h8(const void* p) {
  v8h v;
  __builtin_memcpy(&v, p, 16);
  return v;
}

// MODE 0: operands in registers. 1: activations loaded. 2: activations and
// binary16 weights loaded. 3: activations and Q8_0 weights (int8 and a
// scale a 32) loaded and converted.
template <int MODE, int MT, int NT>
__device__ __forceinline__ void step(const unsigned short* __restrict__ x,
                                     const unsigned short* __restrict__ wh,
                                     const signed char* __restrict__ wq,
                                     const unsigned short* __restrict__ ws,
                                     float* __restrict__ out, int K, int rows, int tokens) {
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int line = lane & 15, half = lane >> 4;
  const int unit = blockIdx.x * (blockDim.x >> 5) + wave;
  v8f acc[MT][NT];
  for (int i = 0; i < MT; ++i)
    for (int j = 0; j < NT; ++j)
      for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;
  const unsigned short* xr[MT];
  long long nr[NT];
  for (int i = 0; i < MT; ++i) xr[i] = x + (long long)((unit * 7 + i * 16 + line) % tokens) * K;
  for (int j = 0; j < NT; ++j) nr[j] = (unit * 16 * NT + j * 16 + line) % rows;
  v8h a[MT], b[NT];
  for (int i = 0; i < MT; ++i) a[i] = load_h8(xr[i]);
  for (int j = 0; j < NT; ++j) b[j] = load_h8(wh + nr[j] * K);
  for (int k16 = 0; k16 < K; k16 += 16) {
    const int k = k16 + half * 8;
    if (MODE >= 1 && MODE != 4 && MODE != 5 && MODE != 8)
      for (int i = 0; i < MT; ++i) a[i] = load_h8(xr[i] + k);
    // Tile-major: a sixteen by sixteen tile's operand is 512 contiguous
    // bytes (256 of int8), a lane's eight elements at its lane.
    if (MODE == 4 || MODE == 5 || MODE == 8)
      for (int i = 0; i < MT; ++i) {
        const long long t = (unit * 7 + i) % (tokens / 16);
        a[i] = load_h8(x + (t * (K / 16) + k16 / 16) * 256 + lane * 8);
      }
    if (MODE == 4)
      for (int j = 0; j < NT; ++j) {
        const long long t = (unit * NT + j) % (rows / 16);
        b[j] = load_h8(wh + (t * (K / 16) + k16 / 16) * 256 + lane * 8);
      }
    if (MODE == 5 || MODE == 6)
      for (int j = 0; j < NT; ++j) {
        const long long t = (unit * NT + j) % (rows / 16);
        v8i8 q;
        __builtin_memcpy(&q, wq + (t * (K / 16) + k16 / 16) * 256 + lane * 8, 8);
        const _Float16 d =
            __builtin_bit_cast(_Float16, ws[(t * (K / 32) + k16 / 32) * 16 + line]);
        b[j] = __builtin_convertvector(q, v8h) * d;
      }
    if (MODE == 2)
      for (int j = 0; j < NT; ++j) b[j] = load_h8(wh + nr[j] * K + k);
    if (MODE == 3)
      for (int j = 0; j < NT; ++j) {
        v8i8 q;
        __builtin_memcpy(&q, wq + nr[j] * K + k, 8);
        const _Float16 d = __builtin_bit_cast(_Float16, ws[nr[j] * (K >> 5) + (k >> 5)]);
        b[j] = __builtin_convertvector(q, v8h) * d;
      }
    // Records: sixteen rows' 32 elements of a k-block, 512 contiguous
    // bytes, a lane's sixteen (both steps of the block) adjacent; one
    // load a lane and one scale serve two steps.
    if (MODE == 7) {
      v8h b2[NT];
      if ((k16 & 16) == 0) {
        for (int j = 0; j < NT; ++j) {
          const long long t = (unit * NT + j) % (rows / 16);
          const long long rec = t * (K / 32) + k16 / 32;
          signed char q[16];
          __builtin_memcpy(q, wq + rec * 512 + lane * 16, 16);
          const _Float16 d = __builtin_bit_cast(_Float16, ws[rec * 16 + line]);
          v8i8 q0, q1;
          __builtin_memcpy(&q0, q, 8);
          __builtin_memcpy(&q1, q + 8, 8);
          b[j] = __builtin_convertvector(q0, v8h) * d;
          b2[j] = __builtin_convertvector(q1, v8h) * d;
        }
        for (int i = 0; i < MT; ++i)
          for (int j = 0; j < NT; ++j)
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i], b[j], acc[i][j]);
        for (int i = 0; i < MT; ++i) a[i] = load_h8(xr[i] + k + 16);
        for (int i = 0; i < MT; ++i)
          for (int j = 0; j < NT; ++j)
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i], b2[j], acc[i][j]);
      }
      continue;
    }
    for (int i = 0; i < MT; ++i)
      for (int j = 0; j < NT; ++j)
        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i], b[j], acc[i][j]);
  }
  float s = 0.0f;
  for (int i = 0; i < MT; ++i)
    for (int j = 0; j < NT; ++j)
      for (int e = 0; e < 8; ++e) s += acc[i][j][e];
  out[unit * 32 + lane] = s;
}

#define ENTRY(NAME, MODE, MT, NT)                                                        \
  extern "C" __global__ void NAME(const unsigned short* __restrict__ x,                  \
                                  const unsigned short* __restrict__ wh,                 \
                                  const signed char* __restrict__ wq,                    \
                                  const unsigned short* __restrict__ ws,                 \
                                  float* __restrict__ out, int K, int rows, int tokens) { \
    step<MODE, MT, NT>(x, wh, wq, ws, out, K, rows, tokens);                             \
  }

ENTRY(m0_44, 0, 4, 4)
ENTRY(m1_44, 1, 4, 4)
ENTRY(m2_44, 2, 4, 4)
ENTRY(m3_44, 3, 4, 4)
ENTRY(m4_44, 4, 4, 4)
ENTRY(m5_44, 5, 4, 4)
ENTRY(m6_44, 6, 4, 4)
ENTRY(m7_44, 7, 4, 4)
ENTRY(m8_44, 8, 4, 4)
ENTRY(m1_24, 1, 2, 4)
ENTRY(m8_24, 8, 2, 4)
ENTRY(m0_42, 0, 4, 2)
ENTRY(m3_42, 3, 4, 2)
ENTRY(m0_22, 0, 2, 2)
ENTRY(m3_22, 3, 2, 2)
ENTRY(m0_11, 0, 1, 1)
ENTRY(m0_48, 0, 4, 8)
ENTRY(m3_48, 3, 4, 8)
"#;

fn run() -> Result<(), HipError> {
    let device = Hip::open(0)?;
    let stream = Hip::new_stream(&device)?;
    let image = Hip::compile(&device, SRC, "probe_wmma").map_err(HipError::Kernels)?;
    let module = Hip::load(&device, &image)?;
    let reps: usize = std::env::var("LLMCUDA_PROBE_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);

    // A projection pack's shape: 8,608 rows of 2,304, 1,024 tokens.
    let env = |key: &str, d: usize| {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (k, rows, tokens) = (
        2304usize,
        env("LLMCUDA_WMMA_ROWS", 8608),
        env("LLMCUDA_WMMA_TOKENS", 1024),
    );
    // Written, every page: memory never written need not be memory at all,
    // and reads of it are not the reads a GEMM makes.
    let x = Hip::upload(&stream, &vec![0x3000u16; tokens * k])?;
    let wh = Hip::upload(&stream, &vec![0x2c00u16; rows * k])?;
    let wq = Hip::upload(&stream, &vec![3i8; rows * k])?;
    let ws = Hip::upload(&stream, &vec![0x2400u16; rows * k / 32])?;
    let blocks = 4096u32;
    let mut out = Hip::alloc_zeros::<f32>(&stream, blocks as usize * 8 * 32)?;
    let (ki, ri, ti) = (k as i32, rows as i32, tokens as i32);

    info!("{blocks} blocks, K {k}; multiply-accumulates a second, best of {reps}\n");
    info!("  kernel                     waves  ms       T MAC/s");
    for (name, label, mt, nt) in [
        ("m0_11", "1x1 registers", 1, 1),
        ("m0_22", "2x2 registers", 2, 2),
        ("m0_42", "4x2 registers", 4, 2),
        ("m0_44", "4x4 registers", 4, 4),
        ("m0_48", "4x8 registers", 4, 8),
        ("m1_44", "4x4 x loaded", 4, 4),
        ("m8_44", "4x4 tile-major x loaded", 4, 4),
        ("m1_24", "2x4 x loaded", 2, 4),
        ("m8_24", "2x4 tile-major x loaded", 2, 4),
        ("m2_44", "4x4 x, half w loaded", 4, 4),
        ("m3_44", "4x4 x, q8_0 w loaded", 4, 4),
        ("m4_44", "4x4 tile-major x, half w", 4, 4),
        ("m5_44", "4x4 tile-major x, q8_0 w", 4, 4),
        ("m6_44", "4x4 x, tile-major q8_0 w", 4, 4),
        ("m7_44", "4x4 x, q8_0 w records", 4, 4),
        ("m3_42", "4x2 x, q8_0 w loaded", 4, 2),
        ("m3_22", "2x2 x, q8_0 w loaded", 2, 2),
        ("m3_48", "4x8 x, q8_0 w loaded", 4, 8),
    ] {
        let kernel = Hip::kernel(&module, name)?;
        for waves in [4u32, 8] {
            let dims = LaunchDims {
                grid_dim: (blocks, 1, 1),
                block_dim: (waves * 32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut best = f32::MAX;
            for _ in 0..reps + 1 {
                let start = Hip::new_event(&device, EventKind::Timing)?;
                let stop = Hip::new_event(&device, EventKind::Timing)?;
                Hip::record_event(&start, &stream)?;
                let mut l = Hip::launch(&stream, &kernel);
                l.arg(&x)
                    .arg(&wh)
                    .arg(&wq)
                    .arg(&ws)
                    .arg(&mut out)
                    .arg(&ki)
                    .arg(&ri)
                    .arg(&ti);
                // SAFETY: eight arguments in the kernel's order; every
                // index is taken modulo the extents allocated above, and a
                // wave writes its own 32 floats of `out`.
                unsafe { l.launch(dims) }?;
                Hip::record_event(&stop, &stream)?;
                Hip::synchronize_event(&stop)?;
                best = best.min(Hip::elapsed_ms(&start, &stop)?);
            }
            let macs = blocks as f64 * waves as f64 * (k / 16) as f64 * (mt * nt) as f64 * 4096.0;
            info!(
                "  {label:<26} {waves:>3}  {best:>7.2}  {:>8.1}",
                macs / (best as f64 * 1e-3) / 1e12
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    llmcuda_log::init_from_args();
    if let Some(why) = llmcuda_hip::runtime_unavailable_reason() {
        error!("No HIP runtime reachable on this host: {why}");
        return ExitCode::FAILURE;
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!("{e}");
            ExitCode::FAILURE
        }
    }
}
