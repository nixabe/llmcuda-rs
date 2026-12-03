//! The kernel dialect on a HIP device.
//!
//! The backend contract fixes one source dialect, and on this backend the
//! dialect's spellings come from a header this crate writes rather than from
//! the compiler (`src/runtime.h`). Each spelling in that header is exercised
//! here against a host computation of what it must produce. Every expected
//! value is an exact small integer, so nothing depends on rounding.
//!
//! With no HIP runtime, or no device, every test reports a skip.

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims};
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
