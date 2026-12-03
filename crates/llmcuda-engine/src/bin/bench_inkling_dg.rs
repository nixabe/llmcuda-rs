//! The decode GEMM alone at Inkling 2 Mini's shapes, CUDA-event timed over
//! random weights: the attention projection pack (Q8_0), and the expert
//! gate/up and down projections for one token's eight experts, as NVFP4
//! and as the low-VRAM file's IQ2_S and Q2_0.
//! Prints microseconds a launch and the weight bytes streamed per second.
//!
//! Successive launches read different weights, as successive layers of the
//! model do: the dense rows cycle through `SETS` copies of the pack and
//! the expert rows through the stack's sixteen disjoint sets of eight
//! experts. One set read again and again is served from the card's caches
//! at more than its memory streams (a Radeon RX 9070 read the 21 MB pack
//! at 1,080 GB/s), which is not what a decode step sees.
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_cuda::kernels::hgemm::HalfWeight;
use llmcuda_cuda::kernels::inkling::DecodeGemm;
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn time(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    mut f: impl FnMut(usize) -> Result<()>,
) -> Result<f64> {
    // The median of seven batches, after enough launches that the card has
    // left its idle clock: one batch read 20% apart from the next on a
    // Radeon RX 9070.
    const REPS: usize = 200;
    const BATCHES: usize = 7;
    let mut launch = 0usize;
    for _ in 0..2 * REPS {
        f(launch)?;
        launch += 1;
    }
    Cuda::synchronize(stream)?;
    let start = Cuda::new_event(ctx, EventKind::Timing)?;
    let end = Cuda::new_event(ctx, EventKind::Timing)?;
    let mut batches = [0.0f64; BATCHES];
    for batch in &mut batches {
        Cuda::record_event(&start, stream)?;
        for _ in 0..REPS {
            f(launch)?;
            launch += 1;
        }
        Cuda::record_event(&end, stream)?;
        Cuda::synchronize_event(&end)?;
        *batch = f64::from(Cuda::elapsed_ms(&start, &end)?) * 1e3 / REPS as f64;
    }
    batches.sort_by(f64::total_cmp);
    Ok(batches[BATCHES / 2])
}

fn run() -> Result<()> {
    let ctx = Cuda::open(0)?;
    let stream = Cuda::default_stream(&ctx);
    let dg = DecodeGemm::new(&ctx)?;
    let noise = |n: usize, seed: u64| -> Vec<u8> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    };
    let (n, ff, experts, topk) = (2304usize, 1152usize, 128usize, 8usize);
    let half_one = 0x3C00u16;

    // The projection pack: 8608 rows of split Q8_0, `SETS` of them.
    const SETS: usize = 12;
    let rows = 8608usize;
    let mut packs = Vec::new();
    for set in 0..SETS {
        let q: Vec<i8> = noise(rows * n, 1 + 100 * set as u64)
            .into_iter()
            .map(|b| b as i8)
            .collect();
        packs.push(Cuda::upload(&stream, &q)?);
    }
    let d_s = Cuda::upload(&stream, &vec![0x2000u16; rows * n / 32])?;
    for tokens in [1usize, 3, 8] {
        let x = Cuda::upload(&stream, &vec![half_one; 3 * tokens * n])?;
        let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * rows)?;
        let us = time(&ctx, &stream, |launch| {
            dg.dense(
                &stream,
                HalfWeight::Q8_0 {
                    q: &packs[launch % SETS],
                    scales: &d_s,
                },
                &x,
                &mut out,
                rows,
                n,
                tokens,
                rows,
                tokens,
                6560,
                7584,
            )?;
            Ok(())
        })?;
        let bytes = (rows * n) as f64 * 1.0625;
        info!(
            "dense q8_0 {rows} x {n}, {tokens} rows: {us:8.1} us, {:6.1} GB/s",
            bytes / us / 1e3
        );
    }

    // One token's experts, NVFP4. Sixteen choices of eight, disjoint.
    let mut choices = Vec::new();
    for set in 0..experts / topk {
        let ids: Vec<i32> = (0..topk)
            .map(|j| ((set * topk + j) * 17 + 3) as i32 % experts as i32)
            .collect();
        choices.push(Cuda::upload(&stream, &ids)?);
    }
    let d_w = Cuda::upload(&stream, &vec![1.0f32; topk])?;
    let scales = Cuda::upload(&stream, &vec![1.0f32; experts])?;
    // Valid scale bytes: keep the top bit clear and away from 0x7F.
    let mut gu = noise(experts * 2 * ff * n / 64 * 36, 2);
    let mut dn = noise(experts * n * ff / 64 * 36, 3);
    for w in [&mut gu, &mut dn] {
        for block in w.as_chunks_mut::<36>().0 {
            for s in &mut block[..4] {
                *s = 40 + (*s & 15);
            }
        }
    }
    let (d_gu, d_dn) = (Cuda::upload(&stream, &gu)?, Cuda::upload(&stream, &dn)?);
    let x = Cuda::upload(&stream, &vec![half_one; n])?;
    let mut hidden = Cuda::alloc_zeros::<u16>(&stream, topk * ff)?;
    let us = time(&ctx, &stream, |launch| {
        dg.gate_up(
            &stream,
            HalfWeight::Nvfp4 {
                bytes: &d_gu,
                scale: 1.0,
                partner: ff,
            },
            experts,
            &choices[launch % choices.len()],
            Some(&scales),
            &x,
            &mut hidden,
            2 * ff,
            n,
            topk,
            topk,
            true,
            4.0,
            25.0,
        )?;
        Ok(())
    })?;
    let bytes = (topk * 2 * ff * n) as f64 * 0.5625;
    info!(
        "gate/up nvfp4, {topk} experts: {us:8.1} us, {:6.1} GB/s",
        bytes / us / 1e3
    );
    let mut out = Cuda::alloc_zeros::<f32>(&stream, topk * n)?;
    let us = time(&ctx, &stream, |launch| {
        dg.down(
            &stream,
            HalfWeight::Nvfp4 {
                bytes: &d_dn,
                scale: 1.0,
                partner: 8,
            },
            experts,
            &choices[launch % choices.len()],
            Some(&scales),
            &hidden,
            &d_w,
            &mut out,
            n,
            ff,
            topk,
        )?;
        Ok(())
    })?;
    let bytes = (topk * n * ff) as f64 * 0.5625;
    info!(
        "down nvfp4, {topk} experts:    {us:8.1} us, {:6.1} GB/s",
        bytes / us / 1e3
    );

    // The two-bit formats of the low-VRAM file, tile-major as the loader
    // leaves them: IQ2_S gate/up (1,312 bytes a tile's superblock, the last
    // 32 its sixteen binary16 scales) and Q2_0 down (288 bytes a tile's
    // chunk, the last 32 its scales). Random codes, small finite scales.
    let small = 0x2C00u16.to_le_bytes();
    let mut gu = noise(experts * (2 * ff / 16) * (n / 256) * 1312, 4);
    for block in gu.as_chunks_mut::<1312>().0 {
        for scale in block[1280..].as_chunks_mut::<2>().0 {
            *scale = small;
        }
    }
    let mut dn = noise(experts * (n / 16) * (ff / 64) * 288, 5);
    for block in dn.as_chunks_mut::<288>().0 {
        for scale in block[256..].as_chunks_mut::<2>().0 {
            *scale = small;
        }
    }
    let (d_gu, d_dn) = (Cuda::upload(&stream, &gu)?, Cuda::upload(&stream, &dn)?);
    let codebook: Vec<u64> = noise(1024 * 8, 6)
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u64::from_le_bytes(*b) & 0x3f3f_3f3f_3f3f_3f3f)
        .collect();
    let d_grid = Cuda::upload(&stream, &codebook)?;
    let us = time(&ctx, &stream, |launch| {
        dg.gate_up(
            &stream,
            HalfWeight::Iq2S {
                bytes: &d_gu,
                grid: &d_grid,
                scale: 1.0,
                partner: ff,
            },
            experts,
            &choices[launch % choices.len()],
            Some(&scales),
            &x,
            &mut hidden,
            2 * ff,
            n,
            topk,
            topk,
            false,
            4.0,
            25.0,
        )?;
        Ok(())
    })?;
    let bytes = (topk * 2 * ff * n) as f64 * 1312.0 / 4096.0;
    info!(
        "gate/up iq2_s, {topk} experts: {us:8.1} us, {:6.1} GB/s",
        bytes / us / 1e3
    );
    let us = time(&ctx, &stream, |launch| {
        dg.down(
            &stream,
            HalfWeight::Q2_0 {
                bytes: &d_dn,
                scale: 1.0,
                partner: 8,
            },
            experts,
            &choices[launch % choices.len()],
            Some(&scales),
            &hidden,
            &d_w,
            &mut out,
            n,
            ff,
            topk,
        )?;
        Ok(())
    })?;
    let bytes = (topk * n * ff) as f64 * 288.0 / 1024.0;
    info!(
        "down q2_0, {topk} experts:     {us:8.1} us, {:6.1} GB/s",
        bytes / us / 1e3
    );
    Ok(())
}

pub fn main() {
    llmcuda_log::init_from_args();
    if let Err(e) = run() {
        error!("{e}");
        std::process::exit(1);
    }
}
