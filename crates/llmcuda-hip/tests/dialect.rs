//! The kernel dialect on a HIP device.
//!
//! The backend contract fixes one source dialect, and on this backend the
//! dialect's spellings come from a header this crate writes rather than from
//! the compiler (`src/runtime.h`). Each spelling in that header is exercised
//! here against a host computation of what it must produce. Every expected
//! value is an exact small integer, so nothing depends on rounding.
//!
//! With no HIP runtime, or no device, every test reports a skip.

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_hip::Hip;

type Device = <Hip as Backend>::Device;
type Stream = <Hip as Backend>::Stream;

fn open() -> Option<(Device, Stream)> {
    if let Some(why) = llmcuda_hip::runtime_unavailable_reason() {
        println!("SKIPPED: no HIP runtime in this environment ({why})");
        return None;
    }
    if Hip::device_count().expect("the runtime counts its devices") == 0 {
        println!("SKIPPED: the HIP runtime sees no device");
        return None;
    }
    let device = Hip::open(0).expect("device 0 opens");
    let stream = Hip::new_stream(&device).expect("a stream on device 0");
    Some((device, stream))
}

fn kernel(device: &Device, source: &str, name: &str, entry: &str) -> <Hip as Backend>::Kernel {
    let image = Hip::compile(device, source, name).unwrap_or_else(|e| panic!("{name}:\n{e}"));
    let module = Hip::load(device, &image).expect("the code object loads");
    Hip::kernel(&module, entry).expect("the entry point exists")
}

/// All three axes of every coordinate, on a grid no two of whose extents
/// are equal, so an axis read as another lands somewhere else.
#[test]
fn every_thread_knows_where_it_is() {
    let Some((device, stream)) = open() else {
        return;
    };
    const SOURCE: &str = r#"
extern "C" __global__ void where_am_i(unsigned int* out) {
    unsigned int block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    unsigned int thread = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    unsigned int per_block = blockDim.x * blockDim.y * blockDim.z;
    unsigned int* slot = out + 6u * (block * per_block + thread);
    slot[0] = blockIdx.x;  slot[1] = blockIdx.y;  slot[2] = blockIdx.z;
    slot[3] = threadIdx.x; slot[4] = threadIdx.y; slot[5] = threadIdx.z;
}
"#;
    let where_am_i = kernel(&device, SOURCE, "dialect_coordinates", "where_am_i");
    let (grid, block) = ((3u32, 2, 4), (5u32, 3, 2));
    let per_block = (block.0 * block.1 * block.2) as usize;
    let blocks = (grid.0 * grid.1 * grid.2) as usize;
    let mut out = Hip::alloc_zeros::<u32>(&stream, 6 * blocks * per_block).expect("alloc");
    let mut launch = Hip::launch(&stream, &where_am_i);
    launch.buffer_mut(&mut out);
    // SAFETY: one parameter; every thread writes its own six words of a
    // buffer sized for the whole grid.
    unsafe {
        launch.launch(LaunchDims {
            grid_dim: grid,
            block_dim: block,
            shared_mem_bytes: 0,
        })
    }
    .expect("launch");
    drop(launch);
    let got = Hip::download(&stream, &out).expect("download");

    let mut slot = 0;
    for bz in 0..grid.2 {
        for by in 0..grid.1 {
            for bx in 0..grid.0 {
                for tz in 0..block.2 {
                    for ty in 0..block.1 {
                        for tx in 0..block.0 {
                            assert_eq!(
                                got[slot..slot + 6],
                                [bx, by, bz, tx, ty, tz],
                                "thread {slot} of the grid",
                            );
                            slot += 6;
                        }
                    }
                }
            }
        }
    }
}

/// A block-wide reduction through shared memory: each round reads what the
/// round before wrote on the far side of a barrier. Without the barrier, or
/// with one that does not fence shared memory, the sums are wrong.
#[test]
fn a_block_reduces_through_shared_memory_across_a_barrier() {
    let Some((device, stream)) = open() else {
        return;
    };
    const SOURCE: &str = r#"
extern "C" __global__ void block_sum(const int* in, int* out) {
    extern __shared__ int scratch[];
    unsigned int t = threadIdx.x;
    scratch[t] = in[blockIdx.x * blockDim.x + t];
    __syncthreads();
    for (unsigned int half = blockDim.x / 2; half > 0; half /= 2) {
        if (t < half) scratch[t] += scratch[t + half];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = scratch[0];
}
"#;
    const BLOCKS: usize = 37;
    const THREADS: usize = 256;
    let block_sum = kernel(&device, SOURCE, "dialect_barrier", "block_sum");
    let host: Vec<i32> = (0..BLOCKS * THREADS)
        .map(|i| (i * 7 % 11) as i32 - 5)
        .collect();
    let input = Hip::upload(&stream, &host).expect("upload");
    let mut sums = Hip::alloc_zeros::<i32>(&stream, BLOCKS).expect("alloc");
    Hip::reserve_dynamic_shared_memory(&block_sum, (THREADS * 4) as u32).expect("reserve");
    let mut launch = Hip::launch(&stream, &block_sum);
    launch.buffer(&input).buffer_mut(&mut sums);
    // SAFETY: two parameters; `BLOCKS * THREADS` inputs, `BLOCKS` outputs,
    // and four bytes of shared memory a thread.
    unsafe {
        launch.launch(
            LaunchDims::linear(BLOCKS as u32, THREADS as u32).with_shared_mem((THREADS * 4) as u32),
        )
    }
    .expect("launch");
    drop(launch);
    let got = Hip::download(&stream, &sums).expect("download");
    for (block, &sum) in got.iter().enumerate() {
        let want: i32 = host[block * THREADS..(block + 1) * THREADS].iter().sum();
        assert_eq!(sum, want, "block {block}");
    }
}

/// The wave shuffles, each against the lane it must read. Blocks are one
/// wave wide, so a thread's index is its lane.
#[test]
fn a_wave_shuffles_between_its_lanes() {
    let Some((device, stream)) = open() else {
        return;
    };
    let wave = Hip::describe(&device).expect("describe").warp_size as usize;
    const SOURCE: &str = r#"
extern "C" __global__ void shuffles(
    const float* in, int* width, float* xor_sum, float* from_down, float* from_up,
    float* from_three, unsigned int* halves) {
    unsigned int lane = threadIdx.x;
    unsigned int at = blockIdx.x * blockDim.x + lane;
    float v = in[at];
    if (at == 0) width[0] = warpSize;

    // The butterfly every reduction in the engine's kernels is built from.
    float sum = v;
    for (int mask = warpSize / 2; mask > 0; mask /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, mask);
    }
    xor_sum[at] = sum;

    from_down[at] = __shfl_down_sync(0xffffffffu, v, 5);
    from_up[at] = __shfl_up_sync(0xffffffffu, v, 5);
    from_three[at] = __shfl_sync(0xffffffffu, v, 3);
    // An integer, through a segment half a wave wide: lanes swap in pairs
    // inside their own half and never across it.
    halves[at] = __shfl_xor_sync(0xffffffffu, lane, 1, warpSize / 2)
               + 100u * __shfl_sync(0xffffffffu, lane, 0, warpSize / 2);
}
"#;
    const BLOCKS: usize = 9;
    let shuffles = kernel(&device, SOURCE, "dialect_shuffles", "shuffles");
    let n = BLOCKS * wave;
    let host: Vec<f32> = (0..n).map(|i| (i * 13 % 29) as f32).collect();
    let input = Hip::upload(&stream, &host).expect("upload");
    let mut width = Hip::alloc_zeros::<i32>(&stream, 1).expect("alloc");
    let mut xor_sum = Hip::alloc_zeros::<f32>(&stream, n).expect("alloc");
    let mut from_down = Hip::alloc_zeros::<f32>(&stream, n).expect("alloc");
    let mut from_up = Hip::alloc_zeros::<f32>(&stream, n).expect("alloc");
    let mut from_three = Hip::alloc_zeros::<f32>(&stream, n).expect("alloc");
    let mut halves = Hip::alloc_zeros::<u32>(&stream, n).expect("alloc");
    let mut launch = Hip::launch(&stream, &shuffles);
    launch
        .buffer(&input)
        .buffer_mut(&mut width)
        .buffer_mut(&mut xor_sum)
        .buffer_mut(&mut from_down)
        .buffer_mut(&mut from_up)
        .buffer_mut(&mut from_three)
        .buffer_mut(&mut halves);
    // SAFETY: seven parameters; every per-thread buffer holds one element a
    // thread of the grid.
    unsafe { launch.launch(LaunchDims::linear(BLOCKS as u32, wave as u32)) }.expect("launch");
    drop(launch);

    assert_eq!(
        Hip::download(&stream, &width).expect("download"),
        [wave as i32],
        "warpSize in a kernel is the wavefront the device reports",
    );
    let xor_sum = Hip::download(&stream, &xor_sum).expect("download");
    let from_down = Hip::download(&stream, &from_down).expect("download");
    let from_up = Hip::download(&stream, &from_up).expect("download");
    let from_three = Hip::download(&stream, &from_three).expect("download");
    let halves = Hip::download(&stream, &halves).expect("download");
    for block in 0..BLOCKS {
        let lanes = &host[block * wave..(block + 1) * wave];
        let total: f32 = lanes.iter().sum();
        for lane in 0..wave {
            let at = block * wave + lane;
            assert_eq!(
                xor_sum[at], total,
                "xor reduction, block {block} lane {lane}"
            );
            // Past either end of the wave a lane reads itself.
            let down = if lane + 5 < wave {
                lanes[lane + 5]
            } else {
                lanes[lane]
            };
            let up = if lane >= 5 {
                lanes[lane - 5]
            } else {
                lanes[lane]
            };
            assert_eq!(
                from_down[at], down,
                "shuffle down, block {block} lane {lane}"
            );
            assert_eq!(from_up[at], up, "shuffle up, block {block} lane {lane}");
            assert_eq!(from_three[at], lanes[3], "shuffle from lane 3, lane {lane}");
            let half_start = lane / (wave / 2) * (wave / 2);
            assert_eq!(
                halves[at] as usize,
                (lane ^ 1) + 100 * half_start,
                "segmented shuffles, block {block} lane {lane}",
            );
        }
    }
}

/// A source and its inputs through one kernel of `(const T* in, U* out)`.
fn run<T, U>(source: &str, entry: &str, input: &[T], outputs: usize, threads: u32) -> Option<Vec<U>>
where
    T: llmcuda_backend::Element,
    U: llmcuda_backend::Element,
{
    let (device, stream) = open()?;
    let k = kernel(&device, source, entry, entry);
    let data = Hip::upload(&stream, input).expect("upload");
    let mut out = Hip::alloc_zeros::<U>(&stream, outputs).expect("alloc");
    let mut launch = Hip::launch(&stream, &k);
    launch.buffer(&data);
    launch.buffer_mut(&mut out);
    // SAFETY: two parameters; each caller's kernel reads `input` and writes
    // `outputs` elements, both of which the buffers hold.
    unsafe {
        launch.launch(LaunchDims {
            grid_dim: (1, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .expect("launch");
    drop(launch);
    Some(Hip::download(&stream, &out).expect("download"))
}

/// `uint4` is sixteen bytes read as one aligned access, its fields in
/// address order, and `make_uint4` fills them in the order it is given.
#[test]
fn a_uint4_is_four_words_in_address_order() {
    const SOURCE: &str = r#"
extern "C" __global__ void words(const unsigned int* in, unsigned int* out) {
    unsigned int i = threadIdx.x;
    uint4 v = ((const uint4*)in)[i];
    uint4 made = make_uint4(v.w, v.z, v.y, v.x);
    unsigned int* o = out + 6u * i;
    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
    o[4] = made.x - made.w;
    o[5] = (unsigned int)sizeof(uint4) + 100u * (unsigned int)alignof(uint4);
}
"#;
    const THREADS: usize = 32;
    let input: Vec<u32> = (0..4 * THREADS as u32).map(|i| 7 + 3 * i).collect();
    let Some(got) = run::<u32, u32>(SOURCE, "words", &input, 6 * THREADS, THREADS as u32) else {
        return;
    };
    for i in 0..THREADS {
        let w = &input[4 * i..4 * i + 4];
        assert_eq!(&got[6 * i..6 * i + 4], w, "fields of vector {i}");
        assert_eq!(got[6 * i + 4], w[3] - w[0], "make_uint4, vector {i}");
        assert_eq!(got[6 * i + 5], 16 + 100 * 16, "size and alignment");
    }
}

/// `float4` is `uint4`'s layout over floats: sixteen bytes, one aligned
/// access, fields in address order, `make_float4` filling them in order.
#[test]
fn a_float4_is_four_floats_in_address_order() {
    const SOURCE: &str = r#"
extern "C" __global__ void floats(const float* in, float* out) {
    unsigned int i = threadIdx.x;
    float4 v = ((const float4*)in)[i];
    float4 made = make_float4(v.w, v.z, v.y, v.x);
    float* o = out + 6u * i;
    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
    o[4] = made.x - made.w;
    o[5] = (float)(sizeof(float4) + 100u * alignof(float4));
}
"#;
    const THREADS: usize = 32;
    let input: Vec<f32> = (0..4 * THREADS).map(|i| (7 + 3 * i) as f32).collect();
    let Some(got) = run::<f32, f32>(SOURCE, "floats", &input, 6 * THREADS, THREADS as u32) else {
        return;
    };
    for i in 0..THREADS {
        let w = &input[4 * i..4 * i + 4];
        assert_eq!(&got[6 * i..6 * i + 4], w, "fields of vector {i}");
        assert_eq!(got[6 * i + 4], w[3] - w[0], "make_float4, vector {i}");
        assert_eq!(got[6 * i + 5], (16 + 100 * 16) as f32, "size and alignment");
    }
}

/// A product is fused into a sum where a kernel says `fmaf` and nowhere
/// else: the rule the engine's Rust kernels are built under, and what a
/// kernel rendered from them depends on to agree with them to the bit.
#[test]
fn a_product_fuses_only_where_the_kernel_says_so() {
    const SOURCE: &str = r#"
extern "C" __global__ void fusing(const float* in, float* out) {
    out[0] = in[0] * in[1] + in[2];
    out[1] = fmaf(in[0], in[1], in[2]);
    out[2] = __fmul_rn(in[0], in[1]) + in[2];
    out[3] = in[2] + in[0] * in[1];
}
"#;
    // (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24, and the last term is half an ulp:
    // the rounded product is 1 + 2^-11, so the unfused sum with its negation
    // is zero and the fused one is the 2^-24 the rounding dropped.
    let a = 1.0 + 2f32.powi(-12);
    let c = -(1.0 + 2f32.powi(-11));
    let Some(got) = run::<f32, f32>(SOURCE, "fusing", &[a, a, c], 4, 1) else {
        return;
    };
    assert_eq!(got[0], 0.0, "a plain product and sum were fused");
    assert_eq!(got[1], 2f32.powi(-24), "fmaf did not fuse");
    assert_eq!(got[2], 0.0);
    assert_eq!(got[3], 0.0, "a plain sum and product were fused");
}

/// The conversions and bit casts CUDA kernels reach by inline assembly or
/// by name, against the host's.
#[test]
fn binary16_and_bit_casts_are_the_hosts() {
    const SOURCE: &str = r#"
extern "C" __global__ void casts(const float* in, unsigned int* out) {
    unsigned int i = threadIdx.x;
    float f = in[i];
    unsigned int* o = out + 6u * i;
    o[0] = __llmcuda_f2h(f);
    o[1] = __float_as_uint(__llmcuda_h2f(__llmcuda_f2h(f)));
    o[2] = __float_as_uint(f);
    o[3] = __float_as_uint(roundf(f));
    o[4] = __float_as_uint(rintf(f));
    o[5] = (unsigned int)max(min((int)i, 3), 1) + (unsigned int)__float_as_int(__int_as_float(7));
}
"#;
    // Ties, a value past binary16's range, one below its subnormals.
    let input = [
        0.0f32,
        -0.0,
        0.5,
        1.5,
        2.5,
        -2.5,
        1.0 + 2f32.powi(-11),
        1.0 + 3.0 * 2f32.powi(-11),
        65519.0,
        65520.0,
        1e-9,
        3.3e-5,
        -1234.567,
        0.1,
    ];
    let n = input.len();
    let Some(got) = run::<f32, u32>(SOURCE, "casts", &input, 6 * n, n as u32) else {
        return;
    };
    for (i, &f) in input.iter().enumerate() {
        let o = &got[6 * i..][..6];
        let h = half::f16::from_f32(f);
        assert_eq!(o[0], u32::from(h.to_bits()), "f2h({f})");
        assert_eq!(o[1], h.to_f32().to_bits(), "h2f(f2h({f}))");
        assert_eq!(o[2], f.to_bits());
        assert_eq!(o[3], f.round().to_bits(), "roundf({f})");
        assert_eq!(o[4], f.round_ties_even().to_bits(), "rintf({f})");
        assert_eq!(o[5], (i as u32).clamp(1, 3) + 7);
    }
}

/// Where the wave matrix multiply holds its operands. The kernels under
/// `src/kernels/native` are written to this layout, which was measured, not
/// read from a specification:
///
/// - `A[i][k]`: lane `i + 16 * (k / 8)`, element `k % 8`
/// - `B[k][j]`: lane `j + 16 * (k / 8)`, element `k % 8`
/// - `C[i][j]`: lane `j + 16 * (i / 8)`, element `i % 8`
///
/// A is two small integers a row and B a third a column, distinct enough
/// that every entry of the product names the operands it came from.
#[test]
fn the_wave_matrix_multiply_holds_its_operands_where_the_kernels_expect() {
    let Some((device, _)) = open() else {
        return;
    };
    let info = llmcuda_hip::DeviceInfo::probe(&device).expect("device properties");
    if info.warp_size != 32 {
        println!(
            "SKIPPED: the layout is the 32-lane wave's and this device has {}",
            info.warp_size
        );
        return;
    }
    const SOURCE: &str = r#"
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
extern "C" __global__ void wmma(const unsigned short* in, float* out) {
    unsigned int t = threadIdx.x;
    v8h a, b;
    v8f c;
    for (int e = 0; e < 8; ++e) {
        a[e] = __builtin_bit_cast(_Float16, in[t * 8 + e]);
        b[e] = __builtin_bit_cast(_Float16, in[256 + t * 8 + e]);
        c[e] = 1.0f;
    }
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    for (int e = 0; e < 8; ++e) out[t * 8 + e] = c[e];
}
"#;
    // Small integers: every product and sum is exact in binary16 and fp32.
    let a = |i: usize, k: usize| ((i * 7 + k * 3) % 11) as f32 - 5.0;
    let b = |k: usize, j: usize| ((k * 5 + j * 2) % 13) as f32 - 6.0;
    let mut input = vec![0u16; 512];
    for x in 0..16 {
        for k in 0..16 {
            let slot = (x + 16 * (k / 8)) * 8 + k % 8;
            input[slot] = half::f16::from_f32(a(x, k)).to_bits();
            input[256 + slot] = half::f16::from_f32(b(k, x)).to_bits();
        }
    }
    let Some(got) = run::<u16, f32>(SOURCE, "wmma", &input, 256, 32) else {
        return;
    };
    for i in 0..16 {
        for j in 0..16 {
            // The accumulator went in as ones.
            let want = 1.0 + (0..16).map(|k| a(i, k) * b(k, j)).sum::<f32>();
            let at = (j + 16 * (i / 8)) * 8 + i % 8;
            assert_eq!(got[at], want, "C[{i}][{j}]");
        }
    }
}

/// `wm_scale_i8`, the int8 to binary16 step of every q8_0 cache read and
/// low-bit weight, against the correctly rounded binary16 of `q * d`: every
/// int8 times every finite binary16 scale, subnormal products included.
#[test]
fn int8_times_a_scale_is_the_correctly_rounded_product() {
    let Some((device, stream)) = open() else {
        return;
    };
    let source = concat!(
        include_str!("../src/kernels/native/wmma.h"),
        r#"
extern "C" __global__ void scale_i8(const unsigned short* d, unsigned short* out, int scales) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = t >> 5, g = t & 31;
    if (s >= scales) return;
    wm_v8i8 q;
    for (int e = 0; e < 8; ++e) q[e] = (signed char)(8 * g + e - 128);
    const wm_v8h h = wm_scale_i8(q, d[s]);
    __builtin_memcpy(out + (long long)s * 256 + 8 * g, &h, 16);
}
"#
    );
    let k = kernel(&device, source, "dialect_scale_i8", "scale_i8");
    let scales: Vec<u16> = (0..=u16::MAX)
        .filter(|&b| half::f16::from_bits(b).is_finite())
        .collect();
    let n = scales.len();
    let data = Hip::upload(&stream, &scales).expect("upload");
    let mut out = Hip::alloc_zeros::<u16>(&stream, n * 256).expect("alloc");
    let count = n as i32;
    let mut launch = Hip::launch(&stream, &k);
    launch.buffer(&data);
    launch.buffer_mut(&mut out);
    launch.arg(&count);
    // SAFETY: three parameters; thread t writes eight elements of scale
    // t / 32's 256, and threads past the last scale return.
    unsafe {
        launch.launch(LaunchDims {
            grid_dim: ((n * 32).div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .expect("launch");
    drop(launch);
    let got = Hip::download(&stream, &out).expect("download");
    for (s, &bits) in scales.iter().enumerate() {
        let d = half::f16::from_bits(bits).to_f64();
        for i in 0..256 {
            let q = i as f64 - 128.0;
            let want = half::f16::from_f64(q * d);
            let have = half::f16::from_bits(got[s * 256 + i]);
            // Zero's sign is the product's: either is the same value.
            assert!(
                have.to_bits() == want.to_bits() || (have.to_f64() == 0.0 && want.to_f64() == 0.0),
                "{q} * {d:e} ({bits:#06x}): {have:e} ({:#06x}), want {want:e} ({:#06x})",
                have.to_bits(),
                want.to_bits()
            );
        }
    }
}
