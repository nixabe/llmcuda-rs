//! Differential test: the `qwen4exp` kernels only the CUDA forward has —
//! the masked sparse read (`kernels::qwen4_attn`), the narrow pass's mixer
//! and indexer, the two-launch selection, the image pass's rotation and the
//! MTP block's input (`kernels::qwen4_step`) — against the scalar reference
//! in `llmcuda_kernels::qwen4`, or against the wide kernel each stands in for.
//!
//! The kernels both backends have are in `qwen4_kernels_differential.rs`,
//! which `llmcuda-hip` compiles against its own backend; these are kept apart
//! because HIP's `qwen4exp` forward has none of them.
//!
//! SKIPS — reporting that it skipped — without a driver or a supported
//! device. It needs no model file.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::qwen4::{Indexer, Qwen4Kernels, Streams};
use llmcuda_kernels::compare::{Tolerance, assert_matches, compare};
use llmcuda_kernels::mrope::{MropePos, apply_imrope};
use llmcuda_kernels::qwen4::stream_mix;
use llmcuda_kernels::rng::Xorshift64Star;

const EPS: f32 = 1e-6;

/// The model's own residual geometry.
const G: Streams = Streams {
    hidden: 2048,
    streams: 4,
    rank: 256,
};

/// `qwen4_kernels_differential.rs`'s gate for tensors whose elements pass
/// through zero: a projection's output, a residual sum. `compare` floors the
/// relative
/// error's denominator, so an element near zero reports the absolute error
/// over that floor and says nothing — measured `max_rel = 0.24` at an element
/// of magnitude 1e-5 beside `max_abs = 3.3e-6` over the whole tensor. Those
/// are gated on the absolute error and the cosine alone.
const THROUGH_ZERO: Tolerance = Tolerance {
    max_abs_error: 2e-5,
    max_rel_error: f32::INFINITY,
    min_cosine_similarity: 1.0 - 1e-6,
    allow_non_finite: false,
};

fn setup() -> Option<Arc<CudaContext>> {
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
    Some(ctx)
}

fn report(what: &str, got: &[f32], want: &[f32], tolerance: &Tolerance) {
    println!("{what}: {}", compare(got, want));
    assert_matches(got, want, tolerance);
}

const IX: Indexer = Indexer {
    heads: 4,
    dim: 128,
    block: 4,
    keep: 5,
    rope_dim: 64,
    theta: 1e7,
    eps: EPS,
};

fn rms(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + EPS).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * scale * w).collect()
}

/// What the masked read is of: each row's softmax over the blocks it chose
/// and its own open block, written out in fp32.
fn masked_reference(
    ix: Indexer,
    first: usize,
    chosen: &[Vec<usize>],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (q_heads, kv_heads): (usize, usize),
) -> Vec<f32> {
    let head_dim = q.len() / (chosen.len() * q_heads);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut want = vec![0f32; q.len()];
    for (r, pick) in chosen.iter().enumerate() {
        let p = first + r;
        let keys: Vec<usize> = pick
            .iter()
            .flat_map(|&b| b * ix.block..(b + 1) * ix.block)
            .chain(ix.tail_start(p)..=p)
            .collect();
        assert_eq!(keys.len(), ix.rows_read(p));
        for h in 0..q_heads {
            let kvh = h / (q_heads / kv_heads);
            let qv = &q[(r * q_heads + h) * head_dim..][..head_dim];
            let scores: Vec<f32> = keys
                .iter()
                .map(|&j| {
                    let kv = &k[(j * kv_heads + kvh) * head_dim..][..head_dim];
                    qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f32 = weights.iter().sum();
            let out = &mut want[(r * q_heads + h) * head_dim..][..head_dim];
            for (&j, w) in keys.iter().zip(&weights) {
                let vv = &v[(j * kv_heads + kvh) * head_dim..][..head_dim];
                for (o, x) in out.iter_mut().zip(vv) {
                    *o += x * w / total;
                }
            }
        }
    }
    want
}

/// The one-launch sparse read (`kernels::qwen4_attn`): each query row attends
/// over the blocks its selection names and its own open block, and nothing
/// else — against that sum written out on the host.
///
/// Three query tiles, the last ragged, over a window that starts well before
/// the pass; every row past the budget chooses a different subset, so a row
/// that read its neighbour's bitmap, a block outside its own, or a tail from
/// the wrong block start cannot pass. A second run names every visible block
/// for every row, which is the dense read.
#[test]
fn the_masked_read_attends_over_each_rows_own_blocks() {
    use llmcuda_cuda::kernels::qwen4_attn::{MaskedAttention, Walk};
    use llmcuda_kernels::f16::{round_through_f16, to_f16_bits};

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let (q_heads, kv_heads, head_dim) = (16usize, 2usize, 256usize);
    let Some(masked) = MaskedAttention::new(&ctx, q_heads, kv_heads, head_dim).expect("compiles")
    else {
        panic!("the shipped geometry is one the masked kernel serves");
    };
    let (first, rows) = (203usize, 37usize);
    let n_keys = first + rows;

    let mut rng = Xorshift64Star::new(0x005B_A5E0);
    let q = rng.vec_f32(rows * q_heads * head_dim, -1.0, 1.0);
    let cache = |rng: &mut Xorshift64Star| -> Vec<f32> {
        rng.vec_f32(n_keys * kv_heads * head_dim, -1.0, 1.0)
            .into_iter()
            .map(round_through_f16)
            .collect()
    };
    let (k, v) = (cache(&mut rng), cache(&mut rng));
    let bits = |x: &[f32]| -> Vec<u16> { x.iter().map(|&f| to_f16_bits(f)).collect() };
    let d_q = Cuda::upload(&stream, &q).unwrap();
    let d_k = Cuda::upload(&stream, &bits(&k)).unwrap();
    let d_v = Cuda::upload(&stream, &bits(&v)).unwrap();
    let d_first = Cuda::upload(&stream, &[first as i32]).unwrap();

    // Two blocks a row leaves about a quarter of the key tiles unread by
    // every row of a query tile, which is what the skip steps over.
    for (label, keep) in [
        ("a narrow budget", 9usize),
        ("two blocks a row", 2),
        ("every block", 4096),
    ] {
        let ix = Indexer { keep, ..IX };
        assert!(MaskedAttention::serves(ix));
        let words = MaskedAttention::mask_words(ix, n_keys);
        // Each row's blocks: a pseudo-random subset of the visible ones, as
        // many as it reads, ascending.
        let chosen: Vec<Vec<usize>> = (0..rows)
            .map(|r| {
                let p = first + r;
                let mut visible: Vec<usize> = (0..ix.visible(p)).collect();
                let mut pick = Vec::new();
                for _ in 0..ix.blocks_read(p) {
                    let at = (rng.vec_f32(1, 0.0, 1.0)[0] * visible.len() as f32) as usize;
                    pick.push(visible.remove(at.min(visible.len() - 1)));
                }
                pick.sort_unstable();
                pick
            })
            .collect();
        let mut flat = vec![0i32; rows * ix.keep.min(n_keys)];
        let stride = ix.keep.min(n_keys);
        for (r, pick) in chosen.iter().enumerate() {
            for (i, &b) in pick.iter().enumerate() {
                flat[r * stride + i] = b as i32;
            }
        }
        // The kernel strides the selection by `keep`.
        let ix = Indexer { keep: stride, ..ix };
        let d_blocks = Cuda::upload(&stream, &flat).unwrap();
        let mut d_mask =
            Cuda::alloc_zeros::<u32>(&stream, MaskedAttention::mask_len(ix, rows, words)).unwrap();
        masked
            .build_mask(
                &stream,
                ix,
                &d_blocks,
                &mut d_mask,
                &d_first,
                rows,
                words,
                Walk::List,
            )
            .expect("mask");
        // Scanning every key tile, and stepping over the ones no row of a
        // query tile reads: the same bits.
        let read = |walk: Walk, d_mask: &CudaSlice<u32>| {
            let mut d_out = Cuda::alloc_zeros::<f32>(&stream, q.len()).unwrap();
            masked
                .forward(
                    &stream, ix, &d_q, &d_k, &d_v, &mut d_out, d_mask, words, rows, n_keys,
                    &d_first, walk,
                )
                .expect("masked read");
            Cuda::download(&stream, &d_out).unwrap()
        };
        let (scanned, got) = (read(Walk::Scan, &d_mask), read(Walk::Skip, &d_mask));
        let differing = scanned
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differing, 0, "skipping unread key tiles changed the read");

        let want = masked_reference(ix, first, &chosen, &q, &k, &v, (q_heads, kv_heads));
        // The query and the softmax weights are rounded to binary16 on the
        // way into the tensor cores, as the dense kernel rounds them.
        let tolerance = Tolerance {
            max_abs_error: 5e-4,
            max_rel_error: f32::INFINITY,
            min_cosine_similarity: 1.0 - 1e-5,
            allow_non_finite: false,
        };
        report(&format!("masked read, {label}"), &got, &want, &tolerance);
        // Walking each query tile's list of blocks, two a step: the same
        // keys in other groups, so the reference's read and not the scan's
        // bits.
        assert!(MaskedAttention::lists(ix));
        let listed = read(Walk::List, &d_mask);
        report(
            &format!("masked read from a list, {label}"),
            &listed,
            &want,
            &tolerance,
        );
        let apart = listed
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  the list's read and the scan's are at most {apart:e} apart");
        // A warp a query row, over the tile's list in its own order: the
        // reference's read again, in a third grouping.
        assert!(MaskedAttention::rows(ix, words));
        masked
            .build_mask(
                &stream,
                ix,
                &d_blocks,
                &mut d_mask,
                &d_first,
                rows,
                words,
                Walk::Rows,
            )
            .expect("mask for a warp a row");
        let by_row = read(Walk::Rows, &d_mask);
        report(
            &format!("masked read a warp a row, {label}"),
            &by_row,
            &want,
            &tolerance,
        );
        let apart = by_row
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  a warp a row and the scan are at most {apart:e} apart");
    }
}

/// `q4_block_list_rows` against the order it documents, at a depth where a
/// tile's list is thousands of blocks: every block some row of the tile
/// chose before the tile's first open block, by the first row that chose
/// it, then the last, then ascending.
#[test]
fn a_tiles_list_for_a_warp_a_row_is_ordered_by_the_rows_that_read_each_block() {
    use llmcuda_cuda::kernels::qwen4_attn::{MaskedAttention, Walk};

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let Some(masked) = MaskedAttention::new(&ctx, 16, 2, 256).expect("compiles") else {
        panic!("the shipped geometry is one the masked kernel serves");
    };
    let ix = Indexer { keep: 512, ..IX };
    let mut rng = Xorshift64Star::new(0x0715_7ED0);
    for (first, rows) in [(20_011usize, 50usize), (2_100, 33), (40_000, 16)] {
        let words = MaskedAttention::mask_words(ix, first + rows);
        assert!(MaskedAttention::rows(ix, words));
        // A row keeps most of the row before it's blocks, as adjacent
        // queries do, so the (first, last) pairs are of every width.
        let chosen = selections(&mut rng, ix, first, rows, 0.8);
        let flat = flat_selections(ix, &chosen);
        let d_blocks = Cuda::upload(&stream, &flat).unwrap();
        let d_first = Cuda::upload(&stream, &[first as i32]).unwrap();
        let mut d_mask =
            Cuda::alloc_zeros::<u32>(&stream, MaskedAttention::mask_len(ix, rows, words)).unwrap();
        masked
            .build_mask(
                &stream,
                ix,
                &d_blocks,
                &mut d_mask,
                &d_first,
                rows,
                words,
                Walk::Rows,
            )
            .expect("mask");
        let mask = Cuda::download(&stream, &d_mask).unwrap();
        let tiles = rows.div_ceil(16);
        let stride = MaskedAttention::list_stride(ix, words);
        for t in 0..tiles {
            let tile = &chosen[t * 16..rows.min(t * 16 + 16)];
            let tail = (first + t * 16 + 1) / ix.block;
            let mut want: Vec<(usize, usize, usize, u32)> = Vec::new();
            for b in 0..tail {
                let readers: Vec<usize> = (0..tile.len())
                    .filter(|&r| tile[r].binary_search(&b).is_ok())
                    .collect();
                if let (Some(&from), Some(&to)) = (readers.first(), readers.last()) {
                    let rmask: u32 = readers.iter().fold(0u32, |m, &r| m | (1u32 << r));
                    want.push((from, to, b, rmask));
                }
            }
            want.sort_unstable();
            let list = &mask[(rows + tiles) * words + t * stride..][..stride];
            assert_eq!(list[0] as usize, want.len(), "tile {t} at {first}: count");
            let got: Vec<(usize, u32)> = list[1..=want.len()]
                .iter()
                .map(|&e| ((e & 0xffff) as usize, e >> 16))
                .collect();
            let want: Vec<(usize, u32)> = want.into_iter().map(|(_, _, b, m)| (b, m)).collect();
            assert_eq!(got, want, "tile {t} at {first}: order and row mask");
        }
        println!("{rows} rows at {first}: {tiles} lists in the order of their rows");
    }
}

/// A pass's selections at depth: each row's blocks ascending, a row keeping
/// `kept` of the row before it's and drawing the rest of what it reads from
/// every block it can see.
fn selections(
    rng: &mut Xorshift64Star,
    ix: Indexer,
    first: usize,
    rows: usize,
    kept: f32,
) -> Vec<Vec<usize>> {
    let mut chosen: Vec<Vec<usize>> = Vec::with_capacity(rows);
    for r in 0..rows {
        let p = first + r;
        let (visible, want) = (ix.visible(p), ix.blocks_read(p));
        let mut pick: Vec<usize> = match chosen.last() {
            Some(last) => last
                .iter()
                .copied()
                .filter(|_| rng.vec_f32(1, 0.0, 1.0)[0] < kept)
                .collect(),
            None => Vec::new(),
        };
        pick.truncate(want);
        let mut has = vec![false; visible];
        for &b in &pick {
            has[b] = true;
        }
        // The blocks not yet taken, dealt from the front: a row under the
        // budget reads all of them, and drawing with replacement would
        // wait on the last.
        let mut rest: Vec<usize> = (0..visible).filter(|&b| !has[b]).collect();
        while pick.len() < want {
            let at =
                ((rng.vec_f32(1, 0.0, 1.0)[0] * rest.len() as f32) as usize).min(rest.len() - 1);
            pick.push(rest.swap_remove(at));
        }
        pick.sort_unstable();
        chosen.push(pick);
    }
    chosen
}

/// `chosen` as the kernels take it: `keep` block numbers a row.
fn flat_selections(ix: Indexer, chosen: &[Vec<usize>]) -> Vec<i32> {
    chosen
        .iter()
        .flat_map(|pick| {
            let mut row: Vec<i32> = pick.iter().map(|&b| b as i32).collect();
            row.resize(ix.keep, 0);
            row
        })
        .collect()
}

/// The masked read at the depth a prefill reaches, where a query tile's
/// list is thousands of blocks and the warp-a-row walk's windows, shares
/// and two stages are all in play: which keys a row reads, and with whose
/// values.
///
/// With a query of zeros every key a row reads weighs the same, so the read
/// is the mean of its keys' values, and a key missed, read twice or staged
/// with another's value is a part in two thousand of one. With a query
/// that leans on a few keys, against the fp32 sum: a key staged with
/// another's key vector weighs wrongly, and each walk's rounding is in the
/// one place it is largest.
#[test]
fn the_masked_read_at_depth_reads_each_rows_keys_once() {
    use llmcuda_cuda::kernels::qwen4_attn::{MaskedAttention, Walk};
    use llmcuda_kernels::f16::{round_through_f16, to_f16_bits};

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let (q_heads, kv_heads, head_dim) = (16usize, 2usize, 256usize);
    let Some(masked) = MaskedAttention::new(&ctx, q_heads, kv_heads, head_dim).expect("compiles")
    else {
        panic!("the shipped geometry is one the masked kernel serves");
    };
    let ix = Indexer { keep: 512, ..IX };
    let mut rng = Xorshift64Star::new(0x00DE_E9ED);
    // Adjacent rows that choose alike, as a prompt's do; rows that share
    // nothing, a list near its capacity; and a pass that crosses the budget,
    // whose first rows read every block. Each ends in a ragged tile.
    for (label, first, rows, kept) in [
        ("rows that choose alike", 26_624usize, 300usize, 0.8f32),
        ("rows that share nothing", 26_624, 100, 0.0),
        ("across the budget", 2_040, 40, 0.8),
    ] {
        let n_keys = first + rows;
        let words = MaskedAttention::mask_words(ix, n_keys);
        assert!(MaskedAttention::rows(ix, words));
        let chosen = selections(&mut rng, ix, first, rows, kept);
        let cache = |rng: &mut Xorshift64Star| -> Vec<f32> {
            rng.vec_f32(n_keys * kv_heads * head_dim, -1.0, 1.0)
                .into_iter()
                .map(round_through_f16)
                .collect()
        };
        let (k, v) = (cache(&mut rng), cache(&mut rng));
        let bits = |x: &[f32]| -> Vec<u16> { x.iter().map(|&f| to_f16_bits(f)).collect() };
        let d_k = Cuda::upload(&stream, &bits(&k)).unwrap();
        let d_v = Cuda::upload(&stream, &bits(&v)).unwrap();
        let d_first = Cuda::upload(&stream, &[first as i32]).unwrap();
        let d_blocks = Cuda::upload(&stream, &flat_selections(ix, &chosen)).unwrap();
        let mut d_mask =
            Cuda::alloc_zeros::<u32>(&stream, MaskedAttention::mask_len(ix, rows, words)).unwrap();
        let len = rows * q_heads * head_dim;
        // Rounded as the kernels round it on the way into the tensor
        // cores, so that what is left is the walks' own.
        let leaning: Vec<f32> = rng
            .vec_f32(len, -12.0, 12.0)
            .into_iter()
            .map(round_through_f16)
            .collect();
        let want = masked_reference(ix, first, &chosen, &leaning, &k, &v, (q_heads, kv_heads));
        let d_zero = Cuda::upload(&stream, &vec![0f32; len]).unwrap();
        let d_leaning = Cuda::upload(&stream, &leaning).unwrap();

        // The mean of each row's keys' values, a KV head's the same for
        // each of its query heads.
        let mut mean = vec![0f32; len];
        for (r, pick) in chosen.iter().enumerate() {
            let p = first + r;
            let keys: Vec<usize> = pick
                .iter()
                .flat_map(|&b| b * ix.block..(b + 1) * ix.block)
                .chain(ix.tail_start(p)..=p)
                .collect();
            assert_eq!(keys.len(), ix.rows_read(p));
            for kvh in 0..kv_heads {
                let mut sum = vec![0f64; head_dim];
                for &j in &keys {
                    let vv = &v[(j * kv_heads + kvh) * head_dim..][..head_dim];
                    for (s, x) in sum.iter_mut().zip(vv) {
                        *s += f64::from(*x);
                    }
                }
                for h in (0..q_heads).filter(|h| h / (q_heads / kv_heads) == kvh) {
                    let out = &mut mean[(r * q_heads + h) * head_dim..][..head_dim];
                    for (o, s) in out.iter_mut().zip(&sum) {
                        *o = (*s / keys.len() as f64) as f32;
                    }
                }
            }
        }
        // A key's share of a mean is 1/2051 of a value of up to 1: 4.9e-4
        // where the value is large, against sums that agree to 3e-8.
        let exact = Tolerance {
            max_abs_error: 2e-6,
            max_rel_error: f32::INFINITY,
            min_cosine_similarity: 1.0 - 1e-6,
            allow_non_finite: false,
        };
        let mut scanned = Vec::new();
        for walk in [Walk::Scan, Walk::List, Walk::Rows] {
            let build = if matches!(walk, Walk::Rows) {
                Walk::Rows
            } else {
                Walk::List
            };
            masked
                .build_mask(
                    &stream,
                    ix,
                    &d_blocks,
                    &mut d_mask,
                    &d_first,
                    rows,
                    words,
                    build,
                )
                .expect("mask");
            let read = |d_q: &CudaSlice<f32>| {
                let mut d_out = Cuda::alloc_zeros::<f32>(&stream, len).unwrap();
                masked
                    .forward(
                        &stream, ix, d_q, &d_k, &d_v, &mut d_out, &d_mask, words, rows, n_keys,
                        &d_first, walk,
                    )
                    .expect("masked read");
                Cuda::download(&stream, &d_out).unwrap()
            };
            report(
                &format!("{label}, {rows} rows at {first}, {walk:?}, every key alike"),
                &read(&d_zero),
                &mean,
                &exact,
            );
            // A key holds up to a tenth of a row's weight here, and a
            // probability is rounded to binary16 against the maximum of
            // whichever group its key falls in: the small case's tolerance.
            // A key weighed by another's vector is 1e-2 and more.
            let leant = read(&d_leaning);
            let rounded = Tolerance {
                max_abs_error: 5e-4,
                max_rel_error: f32::INFINITY,
                min_cosine_similarity: 1.0 - 1e-5,
                allow_non_finite: false,
            };
            report(
                &format!("{label}, {rows} rows at {first}, {walk:?}, a query that leans"),
                &leant,
                &want,
                &rounded,
            );
            if matches!(walk, Walk::Scan) {
                scanned = leant;
            } else {
                let apart = leant
                    .iter()
                    .zip(&scanned)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                println!("  {walk:?} and the scan are at most {apart:e} apart");
            }
        }
    }
}

/// What each walk of the masked read costs at depth, on selections a real
/// prefill made: `LLMCUDA_QWEN4_SELECTIONS` names a file of `[rows][512]`
/// little-endian block numbers, the pass's first position the number after
/// `_p` in its name. Prints; asserts nothing.
#[test]
#[ignore = "diagnostic; needs a file of selections, prints, asserts nothing"]
fn what_each_walk_of_the_masked_read_costs_at_depth() {
    use llmcuda_cuda::kernels::qwen4_attn::{MaskedAttention, Walk};

    let Ok(path) = std::env::var("LLMCUDA_QWEN4_SELECTIONS") else {
        println!("SKIPPED: LLMCUDA_QWEN4_SELECTIONS is not set");
        return;
    };
    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let (q_heads, kv_heads, head_dim) = (16usize, 2usize, 256usize);
    let masked = MaskedAttention::new(&ctx, q_heads, kv_heads, head_dim)
        .expect("compiles")
        .expect("served");
    let ix = Indexer { keep: 512, ..IX };
    let bytes = std::fs::read(&path).expect("selections");
    let flat: Vec<i32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect();
    let rows = flat.len() / ix.keep;
    let first: usize = path
        .rsplit("_p")
        .next()
        .and_then(|s| s.split('_').next())
        .and_then(|s| s.parse().ok())
        .expect("a first position in the file's name");
    let n_keys = first + rows;
    let words = MaskedAttention::mask_words(ix, n_keys);
    let mut rng = Xorshift64Star::new(0x00C0_57ED);
    let d_q = Cuda::upload(&stream, &rng.vec_f32(rows * q_heads * head_dim, -1.0, 1.0)).unwrap();
    let cache = |rng: &mut Xorshift64Star| -> Vec<u16> {
        rng.vec_f32(n_keys * kv_heads * head_dim, -1.0, 1.0)
            .into_iter()
            .map(llmcuda_kernels::f16::to_f16_bits)
            .collect()
    };
    let d_k = Cuda::upload(&stream, &cache(&mut rng)).unwrap();
    let d_v = Cuda::upload(&stream, &cache(&mut rng)).unwrap();
    let d_first = Cuda::upload(&stream, &[first as i32]).unwrap();
    let d_blocks = Cuda::upload(&stream, &flat).unwrap();
    let mut d_mask =
        Cuda::alloc_zeros::<u32>(&stream, MaskedAttention::mask_len(ix, rows, words)).unwrap();
    let mut d_out = Cuda::alloc_zeros::<f32>(&stream, rows * q_heads * head_dim).unwrap();
    println!("{rows} rows at {first}");
    for round in 0..3 {
        for walk in [Walk::Skip, Walk::List, Walk::Rows] {
            let mut time = |build: bool, read: bool| {
                stream.synchronize().unwrap();
                let start = std::time::Instant::now();
                for _ in 0..10 {
                    if build {
                        masked
                            .build_mask(
                                &stream,
                                ix,
                                &d_blocks,
                                &mut d_mask,
                                &d_first,
                                rows,
                                words,
                                walk,
                            )
                            .expect("mask");
                    }
                    if read {
                        masked
                            .forward(
                                &stream, ix, &d_q, &d_k, &d_v, &mut d_out, &d_mask, words, rows,
                                n_keys, &d_first, walk,
                            )
                            .expect("read");
                    }
                }
                stream.synchronize().unwrap();
                start.elapsed().as_secs_f64() * 100.0
            };
            let build = time(true, false);
            let read = time(false, true);
            println!("round {round} {walk:?}: mask and list {build:.3} ms, read {read:.3} ms");
        }
    }
}

/// A Q8_0 matrix from `values`: the bytes of the file's layout, and what the
/// reference reads back out of them.
fn q8_0(values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    use llmcuda_kernels::quant::{dequantize_q8_0, quantize_q8_0};
    let (mut bytes, mut back) = (Vec::new(), Vec::with_capacity(values.len()));
    for block in values.as_chunks::<32>().0 {
        let q = quantize_q8_0(block);
        bytes.extend_from_slice(&q.to_bytes());
        back.extend_from_slice(&dequantize_q8_0(&q));
    }
    (bytes, back)
}

/// The narrow pass's mixer (`kernels::qwen4_step`), two launches after the
/// norm, against the reference over the same Q8_0 weights: the injection
/// weights and the mixed output, for a layer's mixer and for the head's,
/// which has no injection rows.
#[test]
fn the_step_mixer_matches_the_reference_in_two_launches() {
    use llmcuda_cuda::kernels::mma::MmaKernels;
    use llmcuda_cuda::kernels::qwen4_step::{Qwen4StepKernels, SplitMatrix};

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let step = Qwen4StepKernels::new(&ctx).expect("step kernels compile");
    let mma = MmaKernels::new(&ctx).expect("repacker");
    assert!(Qwen4StepKernels::serves(G));
    let mut rng = Xorshift64Star::new(0x0514_57E9);
    let positions = 6;
    let (n, wide, row) = (G.hidden, G.wide(), G.bottleneck_row());

    let mut residual = rng.vec_f32(positions * wide, -1.0, 1.0);
    for (i, v) in residual.iter_mut().enumerate() {
        *v *= 0.5 + (i / n % G.streams) as f32;
    }
    let norm = rng.vec_f32(wide, 0.5, 1.5);
    let (down_bytes, down) = q8_0(&rng.vec_f32(row * wide, -0.05, 0.05));
    let (up_bytes, up) = q8_0(&rng.vec_f32(wide * G.rank, -0.2, 0.2));

    let split = |bytes: &[u8], elements: usize| {
        let src = Cuda::upload(&stream, bytes).expect("upload");
        let mut q = Cuda::alloc_zeros::<i8>(&stream, elements).expect("alloc");
        let mut s = Cuda::alloc_zeros::<u16>(&stream, elements / 32).expect("alloc");
        mma.repack_q8_0_half(&stream, &src, &mut q, &mut s, elements)
            .expect("repack");
        (q, s)
    };
    // The bottleneck rows, then the injection rows: a row is whole blocks.
    let row_bytes = wide / 32 * 34;
    let (dq, ds) = split(&down_bytes[..G.rank * row_bytes], G.rank * wide);
    let (jq, js) = split(&down_bytes[G.rank * row_bytes..], G.streams * wide);
    let (uq, us) = split(&up_bytes, wide * G.rank);

    let d_residual = Cuda::upload(&stream, &residual).expect("upload");
    let d_norm = Cuda::upload(&stream, &norm).expect("upload");
    let mut d_xn = Cuda::alloc_zeros::<f32>(&stream, positions * wide).expect("alloc");
    kernels
        .stream_norm(&stream, G, &d_residual, &d_norm, &mut d_xn, positions, EPS)
        .expect("stream norm");

    for (positions, with_inject) in [1usize, 2, 3, 4, 6]
        .into_iter()
        .flat_map(|p| [(p, true), (p, false)])
    {
        let want: Vec<_> = residual
            .chunks(wide)
            .take(positions)
            .map(|r| {
                let rows = if with_inject { row } else { G.rank };
                stream_mix(r, &norm, &down[..rows * wide], &up, n, EPS)
            })
            .collect();
        let mut d_lo = Cuda::alloc_zeros::<f32>(&stream, positions * G.rank).expect("alloc");
        let mut d_inject = Cuda::alloc_zeros::<f32>(&stream, positions * G.streams).expect("alloc");
        let mut d_mixed = Cuda::alloc_zeros::<f32>(&stream, positions * n).expect("alloc");
        step.mix_down(
            &stream,
            G,
            SplitMatrix {
                quants: &dq,
                scales: &ds,
            },
            with_inject.then_some(SplitMatrix {
                quants: &jq,
                scales: &js,
            }),
            &d_xn,
            &mut d_lo,
            &mut d_inject,
            positions,
        )
        .expect("mix down");
        step.mix_up(
            &stream,
            G,
            SplitMatrix {
                quants: &uq,
                scales: &us,
            },
            &d_lo,
            &d_xn,
            &mut d_mixed,
            positions,
        )
        .expect("mix up");
        let label = if with_inject {
            format!("a layer's p={positions}")
        } else {
            format!("the head's p={positions}")
        };
        if with_inject {
            let inject = Cuda::download(&stream, &d_inject).expect("read back");
            let want: Vec<f32> = want.iter().flat_map(|m| m.inject.clone()).collect();
            report(&format!("{label} inject"), &inject, &want, &THROUGH_ZERO);
        }
        let mixed = Cuda::download(&stream, &d_mixed).expect("read back");
        let want: Vec<f32> = want.iter().flat_map(|m| m.input.clone()).collect();
        report(&format!("{label} mixed"), &mixed, &want, &THROUGH_ZERO);
    }
}

/// Round each value to bfloat16 (round-to-nearest-even): the raw bytes as
/// stored in GGUF and the exact f32 values they represent.
fn bf16(values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    let mut back = Vec::with_capacity(values.len());
    for &v in values {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb);
        let h = (rounded >> 16) as u16;
        bytes.extend_from_slice(&h.to_le_bytes());
        back.push(f32::from_bits((h as u32) << 16));
    }
    (bytes, back)
}

/// The fused bfloat16 step mixer (`mix_down_bf16` + `mix_up_bf16`), across
/// every token tile (`t1`, `t3` exact & ragged, `t4` exact & ragged), with and
/// without injection rows, against `llmcuda_kernels::qwen4::stream_mix`.
#[test]
fn the_bf16_step_mixer_matches_the_reference_in_two_launches() {
    use llmcuda_cuda::kernels::qwen4_step::Qwen4StepKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let step = Qwen4StepKernels::new(&ctx).expect("step kernels compile");
    assert!(Qwen4StepKernels::serves(G));
    let mut rng = Xorshift64Star::new(0xBF16_57E9);
    let max_positions = 6;
    let (n, wide, row) = (G.hidden, G.wide(), G.bottleneck_row());

    let mut residual = rng.vec_f32(max_positions * wide, -1.0, 1.0);
    for (i, v) in residual.iter_mut().enumerate() {
        *v *= 0.5 + (i / n % G.streams) as f32;
    }
    let norm = rng.vec_f32(wide, 0.5, 1.5);
    let (down_bytes, down) = bf16(&rng.vec_f32(row * wide, -0.05, 0.05));
    let (up_bytes, up) = bf16(&rng.vec_f32(wide * G.rank, -0.2, 0.2));

    let row_bytes = wide * 2;
    let d_down = Cuda::upload(&stream, &down_bytes[..G.rank * row_bytes]).expect("upload");
    let d_inj = Cuda::upload(&stream, &down_bytes[G.rank * row_bytes..]).expect("upload");
    let d_up = Cuda::upload(&stream, &up_bytes).expect("upload");
    let d_norm = Cuda::upload(&stream, &norm).expect("upload");

    for positions in [1usize, 2, 3, 4, 6] {
        let res_slice = &residual[..positions * wide];
        let d_residual = Cuda::upload(&stream, res_slice).expect("upload");
        let mut d_xn = Cuda::alloc_zeros::<f32>(&stream, positions * wide).expect("alloc");
        kernels
            .stream_norm(&stream, G, &d_residual, &d_norm, &mut d_xn, positions, EPS)
            .expect("stream norm");

        for with_inject in [true, false] {
            let want: Vec<_> = res_slice
                .chunks(wide)
                .map(|r| {
                    let rows = if with_inject { row } else { G.rank };
                    stream_mix(r, &norm, &down[..rows * wide], &up, n, EPS)
                })
                .collect();
            let mut d_lo = Cuda::alloc_zeros::<f32>(&stream, positions * G.rank).expect("alloc");
            let mut d_inject =
                Cuda::alloc_zeros::<f32>(&stream, positions * G.streams).expect("alloc");
            let mut d_mixed = Cuda::alloc_zeros::<f32>(&stream, positions * n).expect("alloc");
            step.mix_down_bf16(
                &stream,
                G,
                &d_down,
                with_inject.then_some(&d_inj),
                &d_xn,
                &mut d_lo,
                &mut d_inject,
                positions,
            )
            .expect("mix down bf16");
            step.mix_up_bf16(&stream, G, &d_up, &d_lo, &d_xn, &mut d_mixed, positions)
                .expect("mix up bf16");
            let label = if with_inject { "layer" } else { "head" };
            if with_inject {
                let inject = Cuda::download(&stream, &d_inject).expect("read back");
                let want: Vec<f32> = want.iter().flat_map(|m| m.inject.clone()).collect();
                report(
                    &format!("bf16 {label} p={positions} inject"),
                    &inject,
                    &want,
                    &THROUGH_ZERO,
                );
            }
            let mixed = Cuda::download(&stream, &d_mixed).expect("read back");
            let want: Vec<f32> = want.iter().flat_map(|m| m.input.clone()).collect();
            report(
                &format!("bf16 {label} p={positions} mixed"),
                &mixed,
                &want,
                &THROUGH_ZERO,
            );
        }
    }
}

/// The narrow pass's indexer kernels are the wide pass's with the rotation
/// dealt across threads: the same block keys, carry and queries, one
/// position at a time over a run that completes blocks and leaves one open.
#[test]
fn the_step_indexer_writes_what_the_wide_one_writes() {
    use llmcuda_cuda::kernels::qwen4_step::Qwen4StepKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let step = Qwen4StepKernels::new(&ctx).expect("step kernels compile");
    let ix = IX;
    let total = 4 * ix.block + 3;
    let mut rng = Xorshift64Star::new(0x1DE7_57E9);
    let raw = rng.vec_f32(total * ix.dim, -1.0, 1.0);
    let queries = rng.vec_f32(total * ix.heads * ix.dim, -1.0, 1.0);
    let k_norm = rng.vec_f32(ix.dim, 0.5, 1.5);
    let q_norm = rng.vec_f32(ix.dim, 0.5, 1.5);
    let d_k_norm = Cuda::upload(&stream, &k_norm).unwrap();
    let d_q_norm = Cuda::upload(&stream, &q_norm).unwrap();

    let run = |wide: bool| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut pooled = Cuda::alloc_zeros::<f32>(&stream, (total / ix.block) * ix.dim).unwrap();
        let mut partial = Cuda::alloc_zeros::<f32>(&stream, ix.dim).unwrap();
        let mut rotated = Vec::new();
        for p in 0..total {
            let d_raw = Cuda::upload(&stream, &raw[p * ix.dim..][..ix.dim]).unwrap();
            let width = ix.heads * ix.dim;
            let mut d_q = Cuda::upload(&stream, &queries[p * width..][..width]).unwrap();
            let d_p = Cuda::upload(&stream, &[p as i32]).unwrap();
            if wide {
                kernels
                    .index_pool(
                        &stream,
                        ix,
                        &d_raw,
                        &mut partial,
                        &mut pooled,
                        &d_k_norm,
                        &d_p,
                        p,
                        1,
                    )
                    .unwrap();
                kernels
                    .index_query(&stream, ix, &mut d_q, &d_q_norm, &d_p, 1)
                    .unwrap();
            } else {
                step.index_pool(
                    &stream,
                    ix,
                    &d_raw,
                    &mut partial,
                    &mut pooled,
                    &d_k_norm,
                    &d_p,
                    p,
                    1,
                )
                .unwrap();
                step.index_query(&stream, ix, &mut d_q, &d_q_norm, &d_p, 1)
                    .unwrap();
            }
            rotated.extend(Cuda::download(&stream, &d_q).unwrap());
        }
        (
            Cuda::download(&stream, &pooled).unwrap(),
            Cuda::download(&stream, &partial).unwrap(),
            rotated,
        )
    };
    let (wide, narrow) = (run(true), run(false));
    for (what, a, b) in [
        ("block keys", &wide.0, &narrow.0),
        ("carry", &wide.1, &narrow.1),
        ("queries", &wide.2, &narrow.2),
    ] {
        let differing = a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        println!(
            "{what}: {differing} of {} elements differ in any bit",
            a.len()
        );
        assert_eq!(differing, 0, "{what}");
    }
}

/// A wide pass's block keys made a block of the grid each
/// (`Qwen4SelectKernels::index_pool`) against the one-block kernel that
/// walks them: the same keys and the same carry to the bit, over passes
/// that start inside a block, end inside one, complete none, and follow
/// one another so that each reads the carry the last left.
#[test]
fn the_wide_pool_writes_what_the_one_block_kernel_writes() {
    use llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let select = Qwen4SelectKernels::new(&ctx).expect("selection kernels compile");
    let ix = IX;
    // A pass that completes none, ragged ones, and one of 2,048 rows.
    let passes = [
        2usize,
        1,
        2 * ix.block + 1,
        3,
        512 * ix.block,
        64 * ix.block - 2,
        6,
    ];
    let total: usize = passes.iter().sum();
    // The last pass leaves a block open, so the carry it leaves is compared
    // as something other than the zeros a completed block resets it to.
    assert!(!total.is_multiple_of(ix.block));
    let mut rng = Xorshift64Star::new(0x9001_B10C);
    let raw = rng.vec_f32(total * ix.dim, -1.0, 1.0);
    let k_norm = rng.vec_f32(ix.dim, 0.5, 1.5);
    let d_k_norm = Cuda::upload(&stream, &k_norm).unwrap();

    let run = |wide: bool| -> (Vec<f32>, Vec<f32>) {
        let mut pooled = Cuda::alloc_zeros::<f32>(&stream, (total / ix.block) * ix.dim).unwrap();
        let mut partial = Cuda::alloc_zeros::<f32>(&stream, ix.dim).unwrap();
        let mut p = 0usize;
        for &t in &passes {
            let d_raw = Cuda::upload(&stream, &raw[p * ix.dim..][..t * ix.dim]).unwrap();
            let d_p = Cuda::upload(&stream, &[p as i32]).unwrap();
            if wide {
                select
                    .index_pool(
                        &stream,
                        ix,
                        &d_raw,
                        &mut partial,
                        &mut pooled,
                        &d_k_norm,
                        &d_p,
                        p,
                        t,
                    )
                    .unwrap();
            } else {
                kernels
                    .index_pool(
                        &stream,
                        ix,
                        &d_raw,
                        &mut partial,
                        &mut pooled,
                        &d_k_norm,
                        &d_p,
                        p,
                        t,
                    )
                    .unwrap();
            }
            p += t;
        }
        (
            Cuda::download(&stream, &pooled).unwrap(),
            Cuda::download(&stream, &partial).unwrap(),
        )
    };
    let (wide, serial) = (run(true), run(false));
    for (what, a, b) in [
        ("block keys", &wide.0, &serial.0),
        ("carry", &wide.1, &serial.1),
    ] {
        let differing = a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        println!(
            "{what}: {differing} of {} elements differ in any bit",
            a.len()
        );
        assert_eq!(differing, 0, "{what}");
        assert!(a.iter().any(|v| *v != 0.0), "{what} are all zero");
    }
}

/// A batched step's indexer, a sequence a plane of each launch
/// (`Qwen4SelectKernels::index_*_batch_raw`), against the one-sequence
/// kernels run a sequence at a time: the same block keys and carry, the
/// same rotated queries, the same scores and the same blocks, to the bit.
/// Three sequences at unrelated positions: one whose position completes a
/// block and reads sparsely, one mid-block and sparse, one still dense.
#[test]
fn the_batched_indexer_is_the_one_sequence_kernels_a_plane_each() {
    use llmcuda_cuda::kernels::qwen4_step::{Qwen4SelectKernels, Qwen4StepKernels};

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let step = Qwen4StepKernels::new(&ctx).expect("step kernels compile");
    let select = Qwen4SelectKernels::new(&ctx).expect("selection kernels compile");
    let ix = Indexer { keep: 9, ..IX };
    // The last position of a block far past the budget, the middle of one,
    // and one with fewer blocks than are kept.
    let positions = [50 * ix.block + 3, 131 * ix.block + 1, 4 * ix.block + 2];
    let n = positions.len();
    let stride = 512usize;
    let width = ix.heads * ix.dim;
    let mut rng = Xorshift64Star::new(0xBA7C_4ED1);
    let raw = rng.vec_f32(n * ix.dim, -1.0, 1.0);
    let queries = rng.vec_f32(n * width, -1.0, 1.0);
    let k_norm = Cuda::upload(&stream, &rng.vec_f32(ix.dim, 0.5, 1.5)).unwrap();
    let q_norm = Cuda::upload(&stream, &rng.vec_f32(ix.dim, 0.5, 1.5)).unwrap();
    // Each sequence's block keys so far, with two equal so that a tie
    // straddles the threshold, and its carry.
    let keys: Vec<Vec<f32>> = positions
        .iter()
        .map(|&p| {
            let blocks = ix.visible(p).max(1);
            let mut keys = rng.vec_f32(blocks * ix.dim, -1.0, 1.0);
            if blocks > 12 {
                let (a, b) = (7 * ix.dim, 11 * ix.dim);
                keys.copy_within(a..a + ix.dim, b);
            }
            keys
        })
        .collect();
    let carries: Vec<Vec<f32>> = (0..n).map(|_| rng.vec_f32(ix.dim, -1.0, 1.0)).collect();
    let d_raw = Cuda::upload(&stream, &raw).unwrap();
    let d_pos: Vec<_> = positions
        .iter()
        .map(|&p| Cuda::upload(&stream, &[p as i32]).unwrap())
        .collect();

    // (block keys, carry) a sequence, the rotated queries, the scores of the
    // sparse rows' visible blocks, and the blocks picked.
    type Out = (
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        Vec<f32>,
        Vec<Vec<f32>>,
        Vec<i32>,
    );
    let run = |together: bool| -> Out {
        let mut pooled: Vec<_> = keys
            .iter()
            .map(|k| Cuda::upload(&stream, k).unwrap())
            .collect();
        let mut partial: Vec<_> = carries
            .iter()
            .map(|c| Cuda::upload(&stream, c).unwrap())
            .collect();
        let mut d_q = Cuda::upload(&stream, &queries).unwrap();
        let mut scores = Cuda::alloc_zeros::<f32>(&stream, n * stride).unwrap();
        let mut blocks = Cuda::alloc_zeros::<i32>(&stream, n * ix.keep).unwrap();
        if together {
            let address = |b: &cudarc::driver::CudaSlice<f32>| Cuda::address(b, &stream).raw();
            let pooled_at: Vec<u64> = pooled.iter().map(address).collect();
            let partial_at: Vec<u64> = partial.iter().map(address).collect();
            let pos_at: Vec<u64> = d_pos
                .iter()
                .map(|p| Cuda::address(p, &stream).raw())
                .collect();
            let most = positions.iter().map(|&p| ix.visible(p)).max().unwrap();
            // SAFETY: every pointer is a live buffer of this closure, a
            // distinct one a sequence, sized for its position.
            unsafe {
                select
                    .index_pool_batch_raw(
                        &stream,
                        ix,
                        &d_raw,
                        &k_norm,
                        &partial_at,
                        &pooled_at,
                        &pos_at,
                    )
                    .unwrap();
                select
                    .index_query_batch_raw(&stream, ix, &mut d_q, &q_norm, &pos_at)
                    .unwrap();
                select
                    .index_select_batch_raw(
                        &stream,
                        ix,
                        &d_q,
                        &mut scores,
                        &mut blocks,
                        stride,
                        most,
                        &pooled_at,
                        &pos_at,
                    )
                    .unwrap();
            }
        } else {
            for (s, &p) in positions.iter().enumerate() {
                let row = Cuda::upload(&stream, &raw[s * ix.dim..][..ix.dim]).unwrap();
                step.index_pool(
                    &stream,
                    ix,
                    &row,
                    &mut partial[s],
                    &mut pooled[s],
                    &k_norm,
                    &d_pos[s],
                    p,
                    1,
                )
                .unwrap();
                let mut q = Cuda::upload(&stream, &queries[s * width..][..width]).unwrap();
                select
                    .index_query(&stream, ix, &mut q, &q_norm, &d_pos[s], 1)
                    .unwrap();
                Cuda::copy(&stream, &q, 0, &mut d_q, s * width, width).unwrap();
                let mut row_scores = Cuda::alloc_zeros::<f32>(&stream, stride).unwrap();
                let mut chosen = Cuda::alloc_zeros::<i32>(&stream, ix.keep).unwrap();
                select
                    .index_select(
                        &stream,
                        ix,
                        &q,
                        &pooled[s],
                        &mut row_scores,
                        &mut chosen,
                        &d_pos[s],
                        p,
                        1,
                        stride,
                    )
                    .unwrap();
                Cuda::copy(&stream, &row_scores, 0, &mut scores, s * stride, stride).unwrap();
                Cuda::copy(&stream, &chosen, 0, &mut blocks, s * ix.keep, ix.keep).unwrap();
            }
        }
        let all_scores = Cuda::download(&stream, &scores).unwrap();
        (
            pooled
                .iter()
                .map(|b| Cuda::download(&stream, b).unwrap())
                .collect(),
            partial
                .iter()
                .map(|b| Cuda::download(&stream, b).unwrap())
                .collect(),
            Cuda::download(&stream, &d_q).unwrap(),
            positions
                .iter()
                .enumerate()
                .map(|(s, &p)| {
                    let live = if ix.is_dense(p) { 0 } else { ix.visible(p) };
                    all_scores[s * stride..][..live].to_vec()
                })
                .collect(),
            Cuda::download(&stream, &blocks).unwrap(),
        )
    };
    let (batched, serial) = (run(true), run(false));
    let bits = |x: &[f32]| -> Vec<u32> { x.iter().map(|v| v.to_bits()).collect() };
    for (s, &position) in positions.iter().enumerate().take(n) {
        assert_eq!(bits(&batched.0[s]), bits(&serial.0[s]), "block keys {s}");
        assert_eq!(bits(&batched.1[s]), bits(&serial.1[s]), "carry {s}");
        assert_eq!(bits(&batched.3[s]), bits(&serial.3[s]), "scores {s}");
        let read = ix.blocks_read(position);
        assert_eq!(
            batched.4[s * ix.keep..][..read],
            serial.4[s * ix.keep..][..read],
            "blocks {s}"
        );
    }
    assert_eq!(bits(&batched.2), bits(&serial.2), "queries");
    // The pool did something: the sequence that completed a block has a new
    // key, and every carry moved.
    assert_ne!(batched.0[0], keys[0], "no block key was written");
    assert!(
        (0..n).all(|s| batched.1[s] != carries[s]),
        "a carry stood still"
    );
    println!(
        "three sequences: keys, carries, queries, scores and blocks equal to the bit; \
         sequence 1 picked {:?}",
        &batched.4[ix.keep..2 * ix.keep]
    );
}

/// A batched step's attention read (`Qwen4SelectKernels::read_batch_raw`
/// and the batch merge) against what it stands in for, a sequence at a
/// time: the rows its block list names gathered into a run
/// (`Qwen4Kernels::gather_rows`) and the run read by the split decode
/// kernels. The same output to the bit, at the model's own attention
/// geometry, for a sequence that reads sparsely from a cache much longer
/// than its run, one that reads the fewest sparse rows there are, and one
/// that reads densely.
#[test]
fn the_batched_read_is_a_gather_and_a_read_a_plane_each() {
    use llmcuda_cuda::kernels::attention::{AttentionKernels, AttnDecodeScratch};
    use llmcuda_cuda::kernels::qwen4_step::{Qwen4SelectKernels, ReadGeometry};
    use llmcuda_kernels::f16::to_f16_bits;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let (q_heads, kv_heads, head_dim) = (16usize, 2usize, 256usize);
    let attention = AttentionKernels::new(&ctx, q_heads, kv_heads, head_dim).expect("compiles");
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let select = Qwen4SelectKernels::new(&ctx).expect("selection kernels compile");
    let ix = Indexer { keep: 40, ..IX };
    let splits = attention
        .warp_decode_splits(ix.max_rows_read())
        .expect("the shipped geometry takes the warp read");
    let geometry = ReadGeometry {
        q_heads,
        kv_heads,
        head_dim,
        scale: attention.scale(),
        splits,
    };
    assert!(Qwen4SelectKernels::reads(ix, geometry));
    let (row, q_dim) = (kv_heads * head_dim, q_heads * head_dim);
    // Far past the budget and mid-block; the first position that is sparse;
    // and one that still reads everything.
    let positions = [977usize, (ix.keep + 1) * ix.block - 1, 2 * ix.block + 1];
    assert!(!ix.is_dense(positions[0]) && !ix.is_dense(positions[1]));
    assert!(ix.is_dense(positions[2]));
    let n = positions.len();
    let mut rng = Xorshift64Star::new(0x4EAD_BA7C);
    let q = rng.vec_f32(n * q_dim, -1.0, 1.0);
    let d_q = Cuda::upload(&stream, &q).unwrap();
    let cache = |rng: &mut Xorshift64Star, rows: usize| {
        let bits: Vec<u16> = rng
            .vec_f32(rows * row, -1.0, 1.0)
            .into_iter()
            .map(to_f16_bits)
            .collect();
        Cuda::upload(&stream, &bits).unwrap()
    };
    let caches: Vec<_> = positions
        .iter()
        .map(|&p| (cache(&mut rng, p + 1), cache(&mut rng, p + 1)))
        .collect();
    // A sparse sequence's blocks: a pseudo-random subset of those it sees,
    // ascending.
    let mut blocks = vec![0i32; n * ix.keep];
    let mut shape = Vec::new();
    for (s, &p) in positions.iter().enumerate() {
        if ix.is_dense(p) {
            shape.extend([0, 0, p as i32 + 1]);
            continue;
        }
        let mut visible: Vec<usize> = (0..ix.visible(p)).collect();
        let mut pick = Vec::new();
        for _ in 0..ix.blocks_read(p) {
            let at = (rng.vec_f32(1, 0.0, 1.0)[0] * visible.len() as f32) as usize;
            pick.push(visible.remove(at.min(visible.len() - 1)));
        }
        pick.sort_unstable();
        for (i, b) in pick.into_iter().enumerate() {
            blocks[s * ix.keep + i] = b as i32;
        }
        shape.extend([
            (ix.blocks_read(p) * ix.block) as i32,
            ix.tail_start(p) as i32,
            ix.rows_read(p) as i32,
        ]);
    }
    let d_blocks = Cuda::upload(&stream, &blocks).unwrap();
    let d_shape = Cuda::upload(&stream, &shape).unwrap();

    // A sequence at a time: gather, then the read `decode` makes of a run.
    let mut want = Vec::new();
    let mut one = AttnDecodeScratch::new(&stream, q_heads, head_dim).unwrap();
    let mut run_k = Cuda::alloc_zeros::<u16>(&stream, ix.max_rows_read() * row).unwrap();
    let mut run_v = Cuda::alloc_zeros::<u16>(&stream, ix.max_rows_read() * row).unwrap();
    for (s, &p) in positions.iter().enumerate() {
        let d_qs = Cuda::upload(&stream, &q[s * q_dim..][..q_dim]).unwrap();
        let mut out = Cuda::alloc_zeros::<f32>(&stream, q_dim).unwrap();
        if ix.is_dense(p) {
            let at = Cuda::upload(&stream, &[p as i32]).unwrap();
            attention
                .forward(
                    &stream,
                    &mut one,
                    &d_qs,
                    &caches[s].0,
                    &caches[s].1,
                    &mut out,
                    1,
                    p + 1,
                    p + 1,
                    &at,
                )
                .expect("the dense read");
        } else {
            let chosen = Cuda::upload(&stream, &blocks[s * ix.keep..][..ix.keep]).unwrap();
            let rows = ix.rows_read(p);
            for (src, dst) in [(&caches[s].0, &mut run_k), (&caches[s].1, &mut run_v)] {
                kernels
                    .gather_rows(
                        &stream,
                        src,
                        dst,
                        &chosen,
                        row,
                        ix.blocks_read(p),
                        ix.block,
                        ix.tail_start(p),
                        rows,
                    )
                    .expect("the gather");
            }
            let last = Cuda::upload(&stream, &[rows as i32 - 1]).unwrap();
            attention
                .forward(
                    &stream,
                    &mut one,
                    &d_qs,
                    &run_k,
                    &run_v,
                    &mut out,
                    1,
                    ix.max_rows_read(),
                    rows,
                    &last,
                )
                .expect("the read of the run");
        }
        want.extend(Cuda::download(&stream, &out).unwrap());
    }

    let mut parts = AttnDecodeScratch::new_batch(&stream, q_heads, head_dim, n).unwrap();
    let mut out = Cuda::alloc_zeros::<f32>(&stream, n * q_dim).unwrap();
    let k_at: Vec<u64> = caches
        .iter()
        .map(|c| Cuda::address(&c.0, &stream).raw())
        .collect();
    let v_at: Vec<u64> = caches
        .iter()
        .map(|c| Cuda::address(&c.1, &stream).raw())
        .collect();
    {
        let (acc, m, l) = parts.partials_mut();
        // SAFETY: each pointer is one of `caches`, live here, holding every
        // row up to its sequence's position, which is all the shapes name.
        unsafe {
            select.read_batch_raw(
                &stream, ix, geometry, &d_q, acc, m, l, &d_blocks, &d_shape, &k_at, &v_at,
            )
        }
        .expect("the batched read");
    }
    attention
        .decode_combine_batch(&stream, &parts, &mut out, n, splits)
        .expect("the batch merge");
    let got = Cuda::download(&stream, &out).unwrap();
    assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|v| *v != 0.0));
    for s in 0..n {
        let differing = got[s * q_dim..][..q_dim]
            .iter()
            .zip(&want[s * q_dim..][..q_dim])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "sequence {s} at {}: {differing} of {q_dim} elements differ in any bit",
            positions[s]
        );
        assert_eq!(differing, 0, "sequence {s}");
    }
}

/// The two-launch selection (`Qwen4SelectKernels`) against the one-block
/// kernel it stands in for: the same scores to the bit and the same blocks,
/// at the model's own indexer over a few thousand blocks, for one row and
/// for a pass of them, with duplicated keys so that ties straddle the
/// threshold, and with every score zero.
///
/// And over rows past 8,192 blocks, which the pick screens before it
/// selects: at the lengths either side of where it starts to and of where a
/// block's number passes the sixteen bits it stages one in, with thousands
/// of equal best scores in one stretch of the row — so that the selection
/// is the earliest of a tie the screen staged whole — and with more of them
/// than the screen stages or every score zero, which send the row back to
/// the walk the screen stands in for: in registers to 32,768 blocks, in
/// memory past that.
#[test]
fn the_two_launch_selection_picks_what_the_one_block_kernel_picks() {
    use llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let select = Qwen4SelectKernels::new(&ctx).expect("selection kernels compile");
    let ix = Indexer { keep: 512, ..IX };
    assert!(Qwen4SelectKernels::serves(ix));
    let mut rng = Xorshift64Star::new(0x5E1E_C7ED);
    // Past 8,192 blocks a row is screened, and past 65,536 it is not. A
    // row the screen gives back is held sixty-four keys a thread to 32,768
    // blocks and walked in memory past that.
    let shallow = 20_011;
    let blocks = 70_003;
    let stride = blocks + 7;
    let mut pooled = rng.vec_f32(blocks * ix.dim, -1.0, 1.0);
    // Every seventh key repeats the one before it: equal scores, in runs.
    for b in (7..blocks).step_by(7) {
        let (head, tail) = pooled.split_at_mut(b * ix.dim);
        tail[..ix.dim].copy_from_slice(&head[(b - 1) * ix.dim..]);
    }
    // Two stretches of one key each: 3,000 blocks, which a screened row
    // stages, and 8,500, which it does not. A query along the key scores
    // every block of its stretch alike and above the rest.
    let stretches = [(40_000usize, 3_000usize), (52_000, 8_500)];
    for (from, len) in stretches {
        let key: Vec<f32> = pooled[from * ix.dim..][..ix.dim].to_vec();
        for b in from..from + len {
            pooled[b * ix.dim..][..ix.dim].copy_from_slice(&key);
        }
    }
    let d_pooled = Cuda::upload(&stream, &pooled).unwrap();
    #[derive(Clone, Copy)]
    enum Query {
        Random,
        Zero,
        Along(usize),
    }
    use Query::{Along, Random, Zero};

    // (first position, rows): a decode step deep in, one just past the
    // budget, one still inside it, and passes that cross block boundaries.
    for (case, &(p0, rows, query)) in [
        (shallow * ix.block - 1, 1, Random),
        (ix.keep * ix.block + 5, 1, Random),
        (ix.keep * ix.block - 9, 1, Random),
        (shallow * ix.block - 40, 37, Random),
        (ix.keep * ix.block - 6, 19, Random),
        (shallow * ix.block - 40, 5, Zero),
        // A chunk of exactly sixteen keys a thread, the first row that is
        // screened, and a pass that crosses from one to the other.
        (8192 * ix.block - 1, 1, Random),
        (8193 * ix.block - 1, 1, Random),
        (8192 * ix.block - 3, 9, Random),
        (3001 * ix.block - 1, 1, Random),
        (7000 * ix.block + 2, 3, Zero),
        // Either side of the longest row a thread holds sixty-four keys
        // of, and a pass across the two.
        (32_768 * ix.block - 1, 1, Random),
        (32_769 * ix.block - 1, 1, Random),
        (32_768 * ix.block - 3, 9, Random),
        // Screened rows: one deep in, the longest whose blocks sixteen
        // bits number, the first they do not, and the whole of the keys.
        (50_000 * ix.block + 1, 3, Random),
        (65_536 * ix.block - 1, 1, Random),
        (65_537 * ix.block - 1, 1, Random),
        (blocks * ix.block - 9, 5, Random),
        // Every score zero: the screen has no floor. (The five rows near
        // 20,011 blocks above are the same, held in registers.)
        (50_000 * ix.block - 1, 2, Zero),
        // A tie of 3,000 for the best, staged whole; one cut by the row's
        // end; and one of 8,500, more than a row stages.
        (50_000 * ix.block - 1, 2, Along(0)),
        (40_300 * ix.block - 1, 2, Along(0)),
        (65_000 * ix.block - 1, 2, Along(1)),
    ]
    .iter()
    .enumerate()
    {
        let width = ix.heads * ix.dim;
        let queries = match query {
            Zero => vec![0.0f32; rows * width],
            Random => rng.vec_f32(rows * width, -1.0, 1.0),
            // Each head along the stretch's key.
            Along(which) => {
                let key = &pooled[stretches[which].0 * ix.dim..][..ix.dim];
                (0..rows * ix.heads)
                    .flat_map(|_| key.iter().copied())
                    .collect()
            }
        };
        let d_q = Cuda::upload(&stream, &queries).unwrap();
        let d_p = Cuda::upload(&stream, &[p0 as i32]).unwrap();
        let run = |two: bool| -> (Vec<f32>, Vec<i32>) {
            let mut scores = Cuda::alloc_zeros::<f32>(&stream, rows * stride).unwrap();
            let mut out = Cuda::upload(&stream, &vec![-1i32; rows * ix.keep]).unwrap();
            if two {
                select
                    .index_select(
                        &stream,
                        ix,
                        &d_q,
                        &d_pooled,
                        &mut scores,
                        &mut out,
                        &d_p,
                        p0,
                        rows,
                        stride,
                    )
                    .unwrap();
            } else {
                kernels
                    .index_select(
                        &stream,
                        ix,
                        &d_q,
                        &d_pooled,
                        &mut scores,
                        &mut out,
                        &d_p,
                        p0,
                        rows,
                        stride,
                    )
                    .unwrap();
            }
            (
                Cuda::download(&stream, &scores).unwrap(),
                Cuda::download(&stream, &out).unwrap(),
            )
        };
        let (one, two) = (run(false), run(true));
        let differing = one
            .0
            .iter()
            .zip(&two.0)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let picked = one.1.iter().zip(&two.1).filter(|(a, b)| a != b).count();
        println!(
            "case {case} (position {p0}, {rows} rows): {differing} of {} scores differ in any \
             bit, {picked} of {} selected blocks differ",
            one.0.len(),
            one.1.len()
        );
        assert_eq!(differing, 0, "case {case}: scores");
        assert_eq!(picked, 0, "case {case}: selection");
    }
}

/// A wide pass's selection from tensor-core scores, settled in fp32 where
/// the rounded score is within the rounding's reach of the threshold,
/// against the selection over fp32 scores: the same blocks, row for row.
///
/// The keys repeat in runs (equal scores, which the rounded pass must not
/// reorder), sit a hair apart (scores the rounding cannot tell apart), and
/// in one case are small enough to round to binary16's subnormals; one
/// pass's queries are zero, so that every block ties and every one is
/// settled in fp32, past what a row lists.
///
/// Rows of more than 8,192 blocks are screened before they are settled, to
/// 65,536: passes on either side of both, the small keys again past them,
/// the zero queries — rows the screen gives back, to registers where they
/// are of at most 16,384 blocks and to the walk in memory where longer —
/// and a stretch of one key that every query lies along: 3,000 blocks tied
/// for the best, more than a row lists but not more than it stages, and
/// 8,500, more than it stages.
#[test]
fn the_settled_selection_picks_what_the_fp32_scores_pick() {
    use llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let select = Qwen4SelectKernels::new(&ctx).expect("selection kernels compile");
    let ix = Indexer { keep: 512, ..IX };
    assert!(Qwen4SelectKernels::settles(ix, 64));
    let mut rng = Xorshift64Star::new(0x5E77_1ED5);
    let width = ix.heads * ix.dim;

    // (first position, rows, the keys' scale, the queries' scale, a
    // stretch of one key that the queries lie along).
    let none: Option<(usize, usize)> = None;
    for (case, &(p0, rows, key_scale, query_scale, stretch)) in [
        (20_011 * ix.block - 150, 150, 1.0f32, 1.0f32, none),
        (ix.keep * ix.block - 30, 97, 1.0, 1.0, none),
        (8192 * ix.block - 40, 80, 1.0, 3.0, none),
        (7000 * ix.block + 1, 64, 1.0, 0.0, none),
        (6000 * ix.block + 2, 70, 3.0e-5, 1.0, none),
        (9000 * ix.block + 3, 66, 20.0, 0.05, none),
        (16_384 * ix.block - 40, 80, 1.0, 1.0, none),
        (50_000 * ix.block - 70, 70, 1.0, 1.0, none),
        (65_536 * ix.block - 40, 80, 1.0, 3.0, none),
        (40_000 * ix.block + 1, 64, 1.0, 0.0, none),
        (12_000 * ix.block + 1, 64, 1.0, 0.0, none),
        (30_000 * ix.block + 2, 66, 3.0e-5, 1.0, none),
        (50_000 * ix.block + 3, 64, 1.0, 1.0, Some((31_000, 3_000))),
        (33_000 * ix.block + 3, 64, 1.0, 1.0, Some((31_000, 3_000))),
        (60_000 * ix.block + 3, 64, 1.0, 1.0, Some((41_000, 8_500))),
    ]
    .iter()
    .enumerate()
    {
        let blocks = ix.visible(p0 + rows) + 11;
        let stride = blocks + 7;
        let mut pooled = rng.vec_f32(blocks * ix.dim, -key_scale, key_scale);
        for b in (7..blocks - 1).step_by(7) {
            // A repeat of the key before it, and after that a key a few
            // parts in a hundred thousand away from it.
            let (head, tail) = pooled.split_at_mut(b * ix.dim);
            tail[..ix.dim].copy_from_slice(&head[(b - 1) * ix.dim..]);
            for j in 0..ix.dim {
                tail[ix.dim + j] = tail[j] * (1.0 + 3.0e-5 * ((j % 5) as f32 - 2.0));
            }
        }
        let key_bound = pooled
            .chunks(ix.dim)
            .map(|k| k.iter().map(|x| x * x).sum::<f32>().sqrt())
            .fold(0.0f32, f32::max)
            * 1.0001;
        let mut queries = rng.vec_f32(rows * width, -query_scale, query_scale);
        if let Some((from, len)) = stretch {
            let key: Vec<f32> = pooled[from * ix.dim..][..ix.dim].to_vec();
            // One case's rows end inside the stretch.
            for b in from..(from + len).min(blocks) {
                pooled[b * ix.dim..][..ix.dim].copy_from_slice(&key);
            }
            // Each row's heads along it, a row a little further than the
            // one before.
            for (i, q) in queries.chunks_mut(ix.dim).enumerate() {
                let along = 1.0 + (i / ix.heads) as f32 * 0.01;
                for (q, k) in q.iter_mut().zip(&key) {
                    *q = k * along;
                }
            }
        }
        let d_pooled = Cuda::upload(&stream, &pooled).unwrap();
        let d_q = Cuda::upload(&stream, &queries).unwrap();
        let d_p = Cuda::upload(&stream, &[p0 as i32]).unwrap();

        let mut scores = Cuda::alloc_zeros::<f32>(&stream, rows * stride).unwrap();
        let mut out = Cuda::upload(&stream, &vec![-1i32; rows * ix.keep]).unwrap();
        select
            .index_select(
                &stream,
                ix,
                &d_q,
                &d_pooled,
                &mut scores,
                &mut out,
                &d_p,
                p0,
                rows,
                stride,
            )
            .unwrap();
        let want = Cuda::download(&stream, &out).unwrap();
        let exact = Cuda::download(&stream, &scores).unwrap();

        let mut scores = Cuda::alloc_zeros::<f32>(&stream, rows * stride).unwrap();
        let mut out = Cuda::upload(&stream, &vec![-1i32; rows * ix.keep]).unwrap();
        let mut half =
            Cuda::alloc_zeros::<u32>(&stream, Qwen4SelectKernels::half_len(ix, blocks)).unwrap();
        select
            .index_select_settled(
                &stream,
                ix,
                &d_q,
                &d_pooled,
                &mut half,
                &mut scores,
                &mut out,
                &d_p,
                p0,
                rows,
                stride,
                key_bound,
            )
            .unwrap();
        let got = Cuda::download(&stream, &out).unwrap();
        let rounded = Cuda::download(&stream, &scores).unwrap();

        // The scores the selection was made over are the tensor cores'
        // where a row's threads held them (a row of at most 8,192 blocks,
        // or 16,384 in the wider block): how many are not the fp32 ones
        // says the two selections agree on other numbers.
        let (mut seen, mut apart) = (0usize, 0usize);
        for row in 0..rows {
            let visible = ix.visible(p0 + row);
            if visible <= ix.keep {
                continue;
            }
            for b in 0..visible {
                seen += 1;
                apart += usize::from(
                    rounded[row * stride + b].to_bits() != exact[row * stride + b].to_bits(),
                );
            }
        }
        let picked = want.iter().zip(&got).filter(|(a, b)| a != b).count();
        println!(
            "case {case} (position {p0}, {rows} rows, keys x{key_scale}, queries x{query_scale}): \
             {picked} of {} selected blocks differ; {apart} of {seen} scores it was left with \
             are not the fp32 ones",
            want.len()
        );
        assert_eq!(picked, 0, "case {case}: selection");
    }
}

/// An image sequence's indexer: the pool and query kernels given `rope_dim`
/// zero normalize without rotating, and `q4s_mrope_rotate` turns each block
/// key to its first member's `(t, h, w)` and each query to its row's, as
/// `apply_imrope` does. Rows whose three components differ test the
/// section rule; a text row's triple must reproduce the text rotation the
/// query kernel makes, to the bit.
#[test]
fn the_indexer_rotates_an_image_pass_to_its_positions() {
    use llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let select = Qwen4SelectKernels::new(&ctx).expect("selection kernels compile");
    let ix = IX;
    let sections = [11u32, 11, 10];
    let unrotated = Indexer { rope_dim: 0, ..ix };
    // A pass that starts inside a block and completes three.
    let (at, t) = (6usize, 3 * ix.block + 1);
    let first_block = at / ix.block;
    let blocks = (at + t) / ix.block - first_block;
    let mut rng = Xorshift64Star::new(0x1A6E_9051);
    let raw = rng.vec_f32((at + t) * ix.dim, -1.0, 1.0);
    let queries = rng.vec_f32(t * ix.heads * ix.dim, -1.0, 1.0);
    let k_norm = rng.vec_f32(ix.dim, 0.5, 1.5);
    let q_norm = rng.vec_f32(ix.dim, 0.5, 1.5);
    // Every row an image row with three different components, but the last,
    // which is text.
    let triple = |p: usize| -> MropePos {
        if p + 1 == at + t {
            MropePos::text(p as u32 - 3)
        } else {
            MropePos {
                t: 2 + (p / 5) as u32,
                h: 2 + (p / 5) as u32 + (p % 3) as u32,
                w: 2 + (p / 5) as u32 + (p % 5) as u32,
            }
        }
    };
    let flat = |positions: &mut dyn Iterator<Item = usize>| -> Vec<i32> {
        positions
            .flat_map(|p| {
                let m = triple(p);
                [m.t as i32, m.h as i32, m.w as i32]
            })
            .collect()
    };
    let d_rows = Cuda::upload(&stream, &flat(&mut (at..at + t))).unwrap();
    let d_blocks = Cuda::upload(
        &stream,
        &flat(&mut (first_block..first_block + blocks).map(|b| b * ix.block)),
    )
    .unwrap();

    // The blocks before the pass are pooled first, at text positions.
    let d_k_norm = Cuda::upload(&stream, &k_norm).unwrap();
    let d_q_norm = Cuda::upload(&stream, &q_norm).unwrap();
    let mut partial = Cuda::alloc_zeros::<f32>(&stream, ix.dim).unwrap();
    let mut pooled = Cuda::alloc_zeros::<f32>(&stream, (first_block + blocks) * ix.dim).unwrap();
    let before = Cuda::upload(&stream, &[0i32]).unwrap();
    let d_raw = Cuda::upload(&stream, &raw[..at * ix.dim]).unwrap();
    kernels
        .index_pool(
            &stream,
            ix,
            &d_raw,
            &mut partial,
            &mut pooled,
            &d_k_norm,
            &before,
            0,
            at,
        )
        .unwrap();
    let position = Cuda::upload(&stream, &[at as i32]).unwrap();
    let d_raw = Cuda::upload(&stream, &raw[at * ix.dim..]).unwrap();
    kernels
        .index_pool(
            &stream,
            unrotated,
            &d_raw,
            &mut partial,
            &mut pooled,
            &d_k_norm,
            &position,
            at,
            t,
        )
        .unwrap();
    select
        .mrope_rotate(
            &stream,
            ix,
            &mut pooled,
            &d_blocks,
            first_block,
            blocks,
            1,
            sections,
        )
        .unwrap();
    let mut d_q = Cuda::upload(&stream, &queries).unwrap();
    select
        .index_query(&stream, unrotated, &mut d_q, &d_q_norm, &position, t)
        .unwrap();
    select
        .mrope_rotate(&stream, ix, &mut d_q, &d_rows, 0, t, ix.heads, sections)
        .unwrap();

    let want_keys: Vec<f32> = (first_block..first_block + blocks)
        .flat_map(|b| {
            let mut mean = vec![0.0f32; ix.dim];
            for m in 0..ix.block {
                for (acc, v) in mean.iter_mut().zip(&raw[(b * ix.block + m) * ix.dim..]) {
                    *acc += v;
                }
            }
            for v in &mut mean {
                *v /= ix.block as f32;
            }
            apply_imrope(
                &rms(&mean, &k_norm),
                triple(b * ix.block),
                ix.rope_dim as u32,
                sections,
                ix.theta,
            )
        })
        .collect();
    let want_queries: Vec<f32> = (0..t * ix.heads)
        .flat_map(|i| {
            let q = &queries[i * ix.dim..][..ix.dim];
            apply_imrope(
                &rms(q, &q_norm),
                triple(at + i / ix.heads),
                ix.rope_dim as u32,
                sections,
                ix.theta,
            )
        })
        .collect();
    let keys = Cuda::download(&stream, &pooled).unwrap();
    report(
        "image block keys",
        &keys[first_block * ix.dim..],
        &want_keys,
        &THROUGH_ZERO,
    );
    let got = Cuda::download(&stream, &d_q).unwrap();
    report("image queries", &got, &want_queries, &THROUGH_ZERO);

    // The text row against the query kernel's own rotation at its position.
    let width = ix.heads * ix.dim;
    let last = t - 1;
    let text_at = Cuda::upload(&stream, &[triple(at + last).t as i32]).unwrap();
    let mut d_text = Cuda::upload(&stream, &queries[last * width..]).unwrap();
    select
        .index_query(&stream, ix, &mut d_text, &d_q_norm, &text_at, 1)
        .unwrap();
    let text = Cuda::download(&stream, &d_text).unwrap();
    let differing = text
        .iter()
        .zip(&got[last * width..])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!("text row: {differing} of {width} elements differ in any bit");
    assert_eq!(differing, 0);
}

/// The MTP block's input, `q4s_mtp_input`, against
/// `llmcuda_kernels::qwen4::mtp_input` at the model's widths: each position's
/// embedding normalized over `hidden`, each stream of its residual
/// normalized over all four streams at once. The values pass through zero,
/// and the two norms differ from the reference only by a reduction's order.
#[test]
fn the_mtp_input_matches_the_reference() {
    use llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let select = Qwen4SelectKernels::new(&ctx).expect("selection kernels compile");
    let (n, s, positions) = (G.hidden, G.streams, 3usize);
    let wide = n * s;
    let mut rng = Xorshift64Star::new(0x07F1_A9E7);
    let e = rng.vec_f32(positions * n, -1.0, 1.0);
    // Streams of different scales, so that the whole-residual norm is not
    // each stream's own.
    let h: Vec<f32> = (0..positions * wide)
        .map(|i| rng.vec_f32(1, -1.0, 1.0)[0] * (1 + (i / n) % s) as f32)
        .collect();
    let enorm = rng.vec_f32(n, 0.5, 1.5);
    let hnorm = rng.vec_f32(wide, 0.5, 1.5);
    let want: Vec<f32> = (0..positions)
        .flat_map(|p| {
            llmcuda_kernels::qwen4::mtp_input(
                &e[p * n..][..n],
                &h[p * wide..][..wide],
                &enorm,
                &hnorm,
                EPS,
            )
        })
        .collect();

    let d_e = Cuda::upload(&stream, &e).unwrap();
    let d_h = Cuda::upload(&stream, &h).unwrap();
    let d_enorm = Cuda::upload(&stream, &enorm).unwrap();
    let d_hnorm = Cuda::upload(&stream, &hnorm).unwrap();
    let mut d_out = Cuda::alloc_zeros::<f32>(&stream, positions * 2 * wide).unwrap();
    select
        .mtp_input(
            &stream, &d_e, &d_h, &d_enorm, &d_hnorm, &mut d_out, positions, n, s, EPS,
        )
        .unwrap();
    let got = Cuda::download(&stream, &d_out).unwrap();
    report("mtp input", &got, &want, &THROUGH_ZERO);
}

/// `Qwen4WideKernels::combine_norm` against the combine and the norm it
/// fuses, and its binary16 rows and factors against the residual it leaves:
/// to the bit, `residual * factor * weight`. `mix_gate` over the same three
/// is then `Qwen4Kernels::mix_gate` over that product in fp32, to the bit.
/// At the shipped width, and at one that leaves a block of either kernel
/// with idle threads; over position counts that fill `mix_gate`'s blocks and
/// that do not.
#[test]
fn the_wide_mixer_makes_the_norm_again_from_the_residual() {
    use llmcuda_cuda::kernels::qwen4_wide::Qwen4WideKernels;

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let fused = Qwen4WideKernels::new(&ctx).expect("wide kernels compile");

    let mut rng = Xorshift64Star::new(0xC0B1_1E16);
    for (hidden, positions) in [(2048usize, 7usize), (2048, 64), (260, 5)] {
        // No bottleneck in front of the injection weights, as the forward
        // lays them out.
        let g = Streams {
            hidden,
            streams: 4,
            rank: 0,
        };
        let label = format!("hidden {hidden} p={positions}");
        let wide = g.wide();
        let residual = rng.vec_f32(positions * wide, -1.0, 1.0);
        let output = rng.vec_f32(positions * hidden, -1.0, 1.0);
        let inject = rng.vec_f32(positions * g.streams, -2.0, 2.0);
        let weight = rng.vec_f32(wide, 0.5, 1.5);
        let gate = rng.vec_f32(positions * wide, -6.0, 6.0);
        let d_output = Cuda::upload(&stream, &output).unwrap();
        let d_inject = Cuda::upload(&stream, &inject).unwrap();
        let d_weight = Cuda::upload(&stream, &weight).unwrap();
        let d_gate = Cuda::upload(&stream, &gate).unwrap();

        let mut ref_res = Cuda::upload(&stream, &residual).unwrap();
        let mut ref_norm = Cuda::alloc_zeros::<f32>(&stream, positions * wide).unwrap();
        kernels
            .combine_norm(
                &stream,
                g,
                &mut ref_res,
                &d_output,
                &d_inject,
                &d_weight,
                &mut ref_norm,
                positions,
                EPS,
            )
            .unwrap();
        let mut got_res = Cuda::upload(&stream, &residual).unwrap();
        let mut factors = Cuda::upload(&stream, &vec![f32::NAN; positions * g.streams]).unwrap();
        let mut got_half = Cuda::alloc_zeros::<u16>(&stream, positions * wide).unwrap();
        fused
            .combine_norm(
                &stream,
                g,
                &mut got_res,
                &d_output,
                &d_inject,
                &d_weight,
                &mut factors,
                &mut got_half,
                positions,
                EPS,
            )
            .unwrap();
        let res = Cuda::download(&stream, &got_res).unwrap();
        report(
            &format!("{label} residual"),
            &res,
            &Cuda::download(&stream, &ref_res).unwrap(),
            &THROUGH_ZERO,
        );
        let f = Cuda::download(&stream, &factors).unwrap();
        let norm: Vec<f32> = (0..positions * wide)
            .map(|i| res[i] * f[i / hidden] * weight[i % wide])
            .collect();
        report(
            &format!("{label} normalized"),
            &norm,
            &Cuda::download(&stream, &ref_norm).unwrap(),
            &THROUGH_ZERO,
        );
        let half = Cuda::download(&stream, &got_half).unwrap();
        let differ = half
            .iter()
            .zip(&norm)
            .filter(|&(&h, &v)| h != half::f16::from_f32(v).to_bits())
            .count();
        assert_eq!(differ, 0, "{label}: binary16 rows of another norm");

        let d_norm = Cuda::upload(&stream, &norm).unwrap();
        let mut want = Cuda::alloc_zeros::<f32>(&stream, positions * hidden).unwrap();
        kernels
            .mix_gate(&stream, g, &d_norm, &d_gate, &mut want, positions)
            .unwrap();
        let mut got = Cuda::upload(&stream, &vec![f32::NAN; positions * hidden]).unwrap();
        let mut rounded = Cuda::upload(&stream, &vec![u16::MAX; positions * hidden]).unwrap();
        fused
            .mix_gate(
                &stream,
                g,
                &got_res,
                &d_weight,
                &factors,
                &d_gate,
                &mut got,
                Some(&mut rounded),
                positions,
            )
            .unwrap();
        let got = Cuda::download(&stream, &got).unwrap();
        let want = Cuda::download(&stream, &want).unwrap();
        same_bits(&format!("{label} mixed"), &got, &want);
        let rounded = Cuda::download(&stream, &rounded).unwrap();
        let differ = rounded
            .iter()
            .zip(&got)
            .filter(|&(&h, &v)| h != half::f16::from_f32(v).to_bits())
            .count();
        assert_eq!(differ, 0, "{label}: binary16 of another output");
    }
}

fn same_bits(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    assert!(want.iter().all(|v| v.is_finite()), "{label}: non-finite");
    let differ = got
        .iter()
        .zip(want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(differ, 0, "{label}: of {} elements", want.len());
}

/// `Qwen4WideKernels::norm_sigmoid_half` is `Qwen4Kernels::rms_norm_sigmoid`
/// rounded to binary16, to the bit, over a count of rows that leaves its
/// last block part empty.
#[test]
fn the_gated_norm_in_binary16_is_the_fp32_one_rounded() {
    use llmcuda_cuda::kernels::qwen4_wide::{GATED_ROW, Qwen4WideKernels};

    let Some(ctx) = setup() else { return };
    let stream = ctx.default_stream();
    let kernels = Qwen4Kernels::new(&ctx).expect("kernels load");
    let fused = Qwen4WideKernels::new(&ctx).expect("wide kernels compile");
    let mut rng = Xorshift64Star::new(0x516_401D);
    for rows in [1usize, 32 * 70, 1021] {
        let n = rows * GATED_ROW;
        let mut x = rng.vec_f32(n, -1.0, 1.0);
        for (i, v) in x.iter_mut().enumerate() {
            *v *= 1.0e-2 * (1 + i / GATED_ROW % 900) as f32;
        }
        let d_x = Cuda::upload(&stream, &x).unwrap();
        let d_w = Cuda::upload(&stream, &rng.vec_f32(GATED_ROW, 0.5, 1.5)).unwrap();
        let d_z = Cuda::upload(&stream, &rng.vec_f32(n, -8.0, 8.0)).unwrap();
        let mut normed = Cuda::alloc_zeros::<f32>(&stream, n).unwrap();
        let mut out = Cuda::alloc_zeros::<f32>(&stream, n).unwrap();
        kernels
            .rms_norm_sigmoid(
                &stream,
                &d_x,
                &d_w,
                &d_z,
                &mut normed,
                &mut out,
                rows,
                GATED_ROW,
                EPS,
            )
            .unwrap();
        let mut got = Cuda::upload(&stream, &vec![u16::MAX; n]).unwrap();
        fused
            .norm_sigmoid_half(&stream, &d_x, &d_w, &d_z, &mut got, rows, EPS)
            .unwrap();
        let want = Cuda::download(&stream, &out).unwrap();
        let differ = Cuda::download(&stream, &got)
            .unwrap()
            .iter()
            .zip(&want)
            .filter(|&(&h, &v)| h != half::f16::from_f32(v).to_bits())
            .count();
        assert_eq!(differ, 0, "{rows} rows: of {n} elements");
    }
}

/// The greedy choice of every row in two launches is the one the host makes
/// of the row ([`TokenPicker`]): the lowest index among equals, a NaN never,
/// wherever in the row it is, and the first index of a row that has nothing
/// above `-inf` — at the vocabulary's size, where a block takes several
/// strides, and at one of a few blocks.
#[test]
fn every_rows_greedy_choice_is_the_hosts() {
    use llmcuda_cuda::kernels::lm_head::ARGMAX_BLOCKS;
    use llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels;
    use llmcuda_engine::sampling::{SamplingParams, TokenPicker};

    let Some(ctx) = setup() else { return };
    let stream = Cuda::default_stream(&ctx);
    let kernels = Qwen4SelectKernels::new(&ctx).expect("kernels compile");
    let mut host = TokenPicker::new(SamplingParams::GREEDY, None);
    const ROWS: usize = 12;
    for vocab in [248_320usize, 1000, 2, 1] {
        let mut rng = Xorshift64Star::new(0xA26);
        let mut logits = rng.vec_f32(ROWS * vocab, -8.0, 8.0);
        let row = |r: usize| r * vocab..(r + 1) * vocab;
        if vocab > 2 {
            // Equal maxima: in neighbours, blocks apart, and the last entry.
            for (r, at) in [(1, [5, 6]), (2, [300, vocab - 1]), (3, [vocab - 1, 999])] {
                at.iter().for_each(|&i| logits[r * vocab + i] = 9.0);
            }
            logits[row(4)][1..]
                .iter_mut()
                .step_by(2)
                .for_each(|x| *x = f32::NAN);
            // A whole block's seeds, and its slot's.
            logits[5 * vocab..][..256].fill(f32::NAN);
        }
        // `[NaN, 5]` at a vocabulary of two.
        logits[9 * vocab] = f32::NAN;
        logits[10 * vocab] = f32::NAN;
        logits[row(10)][1..].fill(f32::NEG_INFINITY);
        logits[(11 * vocab + 1).min(12 * vocab - 1)] = f32::INFINITY;
        logits[row(6)].fill(f32::NAN);
        logits[row(7)].fill(f32::NEG_INFINITY);
        logits[row(8)].fill(0.0);
        let want: Vec<i32> = logits
            .chunks(vocab)
            .map(|row| host.pick(&mut row.to_vec(), &mut Vec::new()))
            .collect();
        // All NaN, all `-inf`, and a NaN before nothing else.
        assert_eq!([want[6], want[7], want[10]], [0; 3]);
        if vocab > 1 {
            assert!(want[9] > 0, "a NaN at the front is not the choice");
        }

        let d_logits = Cuda::upload(&stream, &logits).expect("upload");
        let scratch = ROWS * ARGMAX_BLOCKS;
        let mut values = Cuda::alloc_zeros::<f32>(&stream, scratch).expect("values");
        let mut indices = Cuda::alloc_zeros::<i32>(&stream, scratch).expect("indices");
        for rows in [1, 3, ROWS] {
            let mut out = Cuda::upload(&stream, &[-1i32; ROWS]).expect("out");
            kernels
                .argmax_rows(
                    &stream,
                    &d_logits,
                    rows,
                    vocab,
                    &mut values,
                    &mut indices,
                    &mut out,
                )
                .expect("argmax");
            let got = Cuda::download(&stream, &out).expect("download");
            assert_eq!(got[..rows], want[..rows], "{rows} rows of {vocab}");
            assert!(
                got[rows..].iter().all(|&i| i == -1),
                "wrote past {rows} rows"
            );
        }
        // Sizes whose product wraps to one that the buffers are long enough
        // for are not launched.
        let mut out = Cuda::upload(&stream, &[-1i32; ROWS]).expect("out");
        for (rows, vocab) in [(3, usize::MAX / 3 + 1), (1, (1 << 32) + 1)] {
            kernels
                .argmax_rows(
                    &stream,
                    &d_logits,
                    rows,
                    vocab,
                    &mut values,
                    &mut indices,
                    &mut out,
                )
                .expect_err("sizes that wrap");
        }
    }
}
