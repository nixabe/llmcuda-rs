//! What the `moe_low` tests share: a device, stacks to run on it, and the
//! scalar reference over the same bytes.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::moe_low::{
    LowActivation, LowBuffers, LowExperts, LowFormat, LowFormats, LowMatrix, LowShape, LowStacks,
};
use llmcuda_kernels::moe::{ExpertActivation, ExpertWeights, routed_token};
use llmcuda_kernels::quant;
use llmcuda_kernels::rng::Xorshift64Star;

pub fn device() -> Option<(Arc<CudaContext>, Arc<CudaStream>)> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let ctx = match Cuda::open(0) {
        Ok(c) => c,
        Err(e) => {
            println!("SKIPPED: could not create a context on device 0: {e}");
            return None;
        }
    };
    let info = DeviceInfo::from_context(0, &ctx).expect("device properties readable");
    if !info.is_supported() {
        println!("SKIPPED: device 0 is below the sm_75 minimum");
        return None;
    }
    let stream = Cuda::default_stream(&ctx);
    Some((ctx, stream))
}

/// The weights of a run of superblocks, exactly.
pub fn dequantize(format: LowFormat, bytes: &[u8]) -> Vec<f32> {
    match format {
        LowFormat::Iq2Xxs => quant::dequantize_row_iq2_xxs(bytes),
        LowFormat::Iq2S => quant::dequantize_row_iq2_s(bytes),
        LowFormat::Iq3Xxs => quant::dequantize_row_iq3_xxs(bytes),
        LowFormat::Iq3S => quant::dequantize_row_iq3_s(bytes),
        LowFormat::Iq4Xs => quant::dequantize_row_iq4_xs(bytes),
        LowFormat::Q4K => quant::dequantize_row_q4_k(bytes),
        LowFormat::Mxfp4 => quant::dequantize_row_mxfp4(bytes),
        LowFormat::Q6K => quant::dequantize_row_q6_k(bytes),
    }
    .expect("whole superblocks")
}

/// Any bytes are weights of these formats but for the superblock scale, so
/// a stack is random bytes with a scale that puts its largest weight at
/// `largest`, a different one an expert: a kernel that read another
/// expert's weights would be off by more than any gate.
pub fn random_stack(
    format: LowFormat,
    experts: usize,
    rows: usize,
    cols: usize,
    largest: f32,
    seed: u64,
) -> Vec<u8> {
    let mut rng = Xorshift64Star::new(seed);
    let sb = format.superblock_bytes();
    let per_expert = rows * cols / 256;
    let mut bytes = vec![0u8; experts * per_expert * sb];
    // The largest `step * q` of the format, in units of `d`.
    let reach = match format {
        LowFormat::Iq2Xxs | LowFormat::Iq2S => 31.0 * 43.0 / 8.0,
        LowFormat::Iq3Xxs => 31.0 * 62.0 / 4.0,
        LowFormat::Iq3S => 31.0 * 15.0,
        LowFormat::Iq4Xs => 32.0 * 127.0,
        LowFormat::Q4K => 63.0 * 15.0,
        LowFormat::Mxfp4 => 12.0,
        LowFormat::Q6K => 128.0 * 32.0,
    };
    for (i, block) in bytes.chunks_exact_mut(sb).enumerate() {
        for chunk in block.chunks_mut(8) {
            let word = rng.next_u64().to_le_bytes();
            chunk.copy_from_slice(&word[..chunk.len()]);
        }
        let e = i / per_expert;
        let d = largest * (0.5 + 0.5 * (e % 5) as f32 / 4.0) * rng.next_f32_range(0.5, 1.0) / reach;
        if format == LowFormat::Mxfp4 {
            // Its scales are powers of two, one every 32 weights.
            for (j, sub) in block.as_chunks_mut::<17>().0.iter_mut().enumerate() {
                sub[0] = (128.0 + d.log2().floor()) as u8 - (j % 3) as u8;
            }
            continue;
        }
        let at = if format == LowFormat::Q6K { 208 } else { 0 };
        block[at..at + 2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        if format == LowFormat::Q4K {
            // Minimums of half the range centre the weights on zero.
            let m = half::f16::from_f32(d * 7.5).to_bits().to_le_bytes();
            block[2..4].copy_from_slice(&m);
        }
    }
    bytes
}

/// Rows of RMS one with a heavy tail and one outlying element each, as a
/// normalized residual has.
pub fn inputs(tokens: usize, width: usize, seed: u64) -> Vec<f32> {
    let mut rng = Xorshift64Star::new(seed);
    let mut x = Vec::with_capacity(tokens * width);
    for t in 0..tokens {
        let mut row = rng.vec_f32(width, -1.0, 1.0);
        row.iter_mut().for_each(|v| *v = v.powi(3));
        row[(t * 37) % width] = 6.0;
        let rms = (row.iter().map(|v| v * v).sum::<f32>() / width as f32).sqrt();
        x.extend(row.iter().map(|v| v / rms));
    }
    x
}

/// One layer's stacks as the file has them, whole.
pub struct FileLayer {
    /// The file's shape: `intermediate` is the whole width.
    pub shape: LowShape,
    pub activation: LowActivation,
    pub formats: LowFormats,
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
}

impl FileLayer {
    pub fn random(
        shape: LowShape,
        activation: LowActivation,
        formats: LowFormats,
        seed: u64,
    ) -> Self {
        let LowShape {
            hidden: k,
            intermediate: ff,
            output,
            num_experts: n,
            ..
        } = shape;
        // Gate and up sums of a few units, so that a limit of ten clamps
        // some and the squares stay ordinary.
        let wide = 8.0 / (k as f32).sqrt();
        Self {
            shape,
            activation,
            formats,
            gate: formats.gate.map_or(Vec::new(), |f| {
                random_stack(f, n, ff, k, 2.0 * wide, seed ^ 0x6A7E)
            }),
            up: random_stack(formats.up, n, ff, k, 2.0 * wide, seed ^ 0x0BE0),
            down: random_stack(
                formats.down,
                n,
                output,
                ff,
                2.0 / (ff as f32).sqrt(),
                seed ^ 0xD0E0,
            ),
        }
    }

    /// The experts dequantized, for [`reference`].
    pub fn weights(&self) -> Vec<ExpertWeights> {
        let n = self.shape.num_experts;
        let of = |format: LowFormat, stack: &[u8], e: usize| {
            let bytes = stack.len() / n;
            dequantize(format, &stack[e * bytes..(e + 1) * bytes])
        };
        parallel(n, |e| ExpertWeights {
            gate: self
                .formats
                .gate
                .map_or(Vec::new(), |f| of(f, &self.gate, e)),
            up: of(self.formats.up, &self.up, e),
            down: of(self.formats.down, &self.down, e),
        })
    }

    /// The scalar reference over `tokens` rows.
    pub fn reference(&self, experts: &[ExpertWeights], x: &[f32], route: &Route) -> Vec<f32> {
        let activation = match self.activation {
            LowActivation::SwigluClamp { limit } => ExpertActivation::SwigluClamp { limit },
            LowActivation::ReluSquared => ExpertActivation::ReluSquared,
            LowActivation::TanhReluSquared { limit } => ExpertActivation::TanhReluSquared { limit },
        };
        let (k, n) = (self.shape.hidden, self.shape.top_k);
        parallel(x.len() / k, |t| {
            routed_token(
                experts,
                activation,
                self.shape.output,
                &x[t * k..(t + 1) * k],
                &route.ids[t * n..(t + 1) * n],
                &route.weights[t * n..(t + 1) * n],
            )
        })
        .concat()
    }

    /// The device's stacks for `ff_start ..` of the intermediate width.
    pub fn upload(&self, stream: &Arc<CudaStream>, share: &LowShape, ff_start: usize) -> Uploaded {
        let total = self.shape.intermediate;
        let put = |m, f, file: &[u8]| {
            let packed = share.layout(m, f, total, ff_start).pack(file);
            Cuda::upload(stream, &packed.expect("the stack packs")).expect("the stack uploads")
        };
        Uploaded {
            formats: self.formats,
            gate: self
                .formats
                .gate
                .map(|f| put(LowMatrix::Gate, f, &self.gate)),
            up: put(LowMatrix::Up, self.formats.up, &self.up),
            down: put(LowMatrix::Down, self.formats.down, &self.down),
        }
    }
}

pub struct Uploaded {
    pub formats: LowFormats,
    pub gate: Option<CudaSlice<u8>>,
    pub up: CudaSlice<u8>,
    pub down: CudaSlice<u8>,
}

impl Uploaded {
    pub fn stacks(&self) -> LowStacks<'_> {
        LowStacks {
            formats: self.formats,
            gate: self.gate.as_ref(),
            up: &self.up,
            down: &self.down,
        }
    }
}

/// `[tokens][top_k]` expert ids and weights.
pub struct Route {
    pub ids: Vec<i32>,
    pub weights: Vec<f32>,
}

impl Route {
    /// Distinct experts a token but for these: expert 0 is every token's
    /// first, the last expert is nobody's, token 1 takes one expert twice,
    /// and token 2 has a pair without an expert.
    pub fn random(tokens: usize, shape: &LowShape, seed: u64) -> Self {
        let mut rng = Xorshift64Star::new(seed);
        let (k, n) = (shape.top_k, shape.num_experts as u32);
        let mut ids = Vec::with_capacity(tokens * k);
        for _ in 0..tokens {
            let mut row = vec![0i32];
            while row.len() < k {
                let e = rng.next_u32_below(n - 1) as i32;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            ids.extend(row);
        }
        if tokens > 1 {
            ids[2 * k - 1] = ids[k + 1];
        }
        if tokens > 2 {
            ids[2 * k + 1] = -1;
        }
        Self {
            weights: rng.vec_f32(tokens * k, 0.0, 4.0 / k as f32),
            ids,
        }
    }
}

/// One forward of `tokens` rows, its output read back.
#[allow(clippy::too_many_arguments)]
pub fn run(
    stream: &Arc<CudaStream>,
    experts: &LowExperts,
    buffers: &mut LowBuffers,
    layer: &Uploaded,
    x: &[f32],
    route: &Route,
) -> Vec<f32> {
    let shape = experts.shape();
    let tokens = x.len() / shape.hidden;
    let d_x = Cuda::upload(stream, x).expect("x uploads");
    let d_ids = Cuda::upload(stream, &route.ids).expect("ids upload");
    let d_weights = Cuda::upload(stream, &route.weights).expect("weights upload");
    // Whatever was there must not survive.
    let mut out = Cuda::upload(stream, &vec![f32::NAN; tokens * shape.output]).expect("out");
    experts
        .forward(
            stream,
            buffers,
            &d_x,
            &d_ids,
            &d_weights,
            &layer.stacks(),
            &mut out,
            tokens,
        )
        .expect("a forward");
    Cuda::download(stream, &out).expect("out downloads")
}

/// `f(0), .., f(n - 1)` over the host's threads.
pub fn parallel<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut done: Vec<(usize, T)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.min(n))
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            return mine;
                        }
                        mine.push((i, f(i)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("no worker panics"))
            .collect()
    });
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, v)| v).collect()
}
