//! Differential tests of the kernels of DFly2.1, Hy4.1-flash's drafter,
//! against `llmcuda_kernels::hy4::dfly`.
//!
//! The bounds are those of the target's attention (`hy4/gate.rs`): keys,
//! softmax weights and what the heads read are binary16 on the device.
//!
//! `CUDA_VISIBLE_DEVICES` picks the card; without one every test reports a
//! skip.

#[path = "hy4/gate.rs"]
#[allow(dead_code)]
mod gate;
#[path = "hy4/rig.rs"]
#[allow(dead_code)]
mod rig;

use cudarc::driver::CudaSlice;
use llmcuda_backend::{Backend, DeviceAddress};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4::{
    HeadStack, LayerWeights, PICKS, Pass, PassView, RowFormat, Segment,
};
use llmcuda_cuda::kernels::hy4_dfly::{
    AttendScratch, BLOCK, Corrected, Correction, DflyKernels, DraftKeys, Drafted, Opening,
    PickScratch, QuantRows, RANK, Source, Turned,
};
use llmcuda_cuda::kernels::hy4_trunk::{Activations, Dense, Input, Run, TrunkKernels};
use llmcuda_kernels::f16::to_f16_bits;
use llmcuda_kernels::hy4 as reference;
use llmcuda_kernels::hy4::dfly;
use llmcuda_kernels::hy4::{KEY, LATENT, NOPE, POOL, QUERY, SPARSE_BASE, VALUE};
use llmcuda_kernels::mrope::MropePos;
use llmcuda_kernels::norm::rms_norm;
use llmcuda_kernels::quant::quantize_q8_0;
use llmcuda_kernels::rng::Xorshift64Star;

use gate::{LAYER, gate};
use rig::{EPS, Rig, q8_0, rig};

/// A cache's bytes in `format`, and the values they stand for.
fn cache(rows: &[f32], format: RowFormat) -> (Vec<u16>, Vec<f32>) {
    match format {
        RowFormat::Half => {
            let bits: Vec<u16> = rows.iter().map(|&v| to_f16_bits(v)).collect();
            let values = bits.iter().map(|&b| llmcuda_kernels::f16::from_f16_bits(b));
            let values = values.collect();
            (bits, values)
        }
        RowFormat::Q8_0 => {
            let mut bytes = vec![0u8; format.bytes(rows.len() / KEY)];
            for (at, row) in rows.as_chunks::<KEY>().0.iter().enumerate() {
                let pool = &mut bytes[at / POOL * 2448..][..2448];
                for (block, values) in row.as_chunks::<32>().0.iter().enumerate() {
                    let raw = quantize_q8_0(values).to_bytes();
                    let codes = at % POOL * KEY + block * 32;
                    pool[codes..codes + 32].copy_from_slice(&raw[2..]);
                    let scale = 2304 + (block * POOL + at % POOL) * 2;
                    pool[scale..scale + 2].copy_from_slice(&raw[..2]);
                }
            }
            let bits = bytes.as_chunks::<2>().0;
            let bits = bits.iter().map(|&b| u16::from_le_bytes(b)).collect();
            (bits, q8_0(rows).1)
        }
    }
}

/// Make the rows of a cache after `source` NaN.
fn hide_after(bits: &mut [u16], source: usize, format: RowFormat) {
    const NAN: u16 = 0x7e00;
    match format {
        RowFormat::Half => bits[(source + 1) * KEY..].fill(NAN),
        RowFormat::Q8_0 => {
            for (at, scales) in bits.as_chunks_mut::<1_224>().0.iter_mut().enumerate() {
                for (i, scale) in scales[1_152..].iter_mut().enumerate() {
                    if at * POOL + i % POOL > source {
                        *scale = NAN;
                    }
                }
            }
        }
    }
}

/// `count` distinct pools below `own`, in no order.
fn picks(rng: &mut Xorshift64Star, own: usize, count: usize) -> Vec<u32> {
    let mut pools: Vec<u32> = (0..own as u32).collect();
    for i in 0..count.min(own) {
        let j = i + (rng.vec_f32(1, 0.0, 1.0)[0] * (own - i) as f32) as usize;
        pools.swap(i, j.min(own - 1));
    }
    pools.truncate(count);
    pools
}

/// Every cut of the history: one row, a part of the first pool, the last
/// position that reads everything, and past it at each alignment. Longest
/// first, so that what a draft left behind its keys is there to be read by
/// one that should not.
#[test]
fn a_block_reads_what_the_targets_row_read() {
    let Some(rig) = rig() else { return };
    let kernels = DflyKernels::new(&rig.stream.context().clone()).expect("the kernels compile");
    let mut rng = Xorshift64Star::new(51);
    let positions = 2_600;
    const LAYERS: usize = 2;
    for (heads, format) in [
        (32, RowFormat::Half),
        (16, RowFormat::Half),
        (32, RowFormat::Q8_0),
    ] {
        let k_b = q8_0(&rng.vec_f32(heads * LATENT * NOPE, -0.05, 0.05));
        let v_b = q8_0(&rng.vec_f32(heads * VALUE * LATENT, -0.08, 0.08));
        let (sinks, kv_norm) = (rng.vec_f32(heads, -1.0, 6.0), rng.vec_f32(LATENT, 0.5, 1.5));
        let stacks = [
            HeadStack::upload(&rig.stream, &k_b.0, heads, LATENT, NOPE).expect("k_b"),
            HeadStack::upload(&rig.stream, &v_b.0, heads, VALUE, LATENT).expect("v_b"),
        ];
        let (sinks_d, norm_d) = (rig.up(&sinks), rig.up(&kv_norm));
        let caches: Vec<_> = (0..LAYERS)
            .map(|_| cache(&rng.vec_f32(positions * KEY, -2.0, 2.0), format))
            .collect();
        let mut keys = DraftKeys::new(&rig.stream, LAYERS).expect("keys");
        let mut scratch = AttendScratch::new(&rig.stream, heads).expect("scratch");
        for (source, rows) in [
            (2_599, 8),
            (2_598, 3),
            (2_053, 1),
            (2_048, 7),
            (2_047, 8),
            (1_000, 4),
            (62, 2),
            (5, 8),
            (0, 1),
            (0, 8),
        ] {
            let own = source / POOL;
            let chosen: Vec<Vec<u32>> = (0..LAYERS)
                .map(|_| picks(&mut rng, own, PICKS.min(own)))
                .collect();
            // Two rows of picks a layer, of which the source's is the second.
            let mut table = vec![-1i32; LAYERS * 2 * PICKS];
            for (l, picks) in chosen.iter().enumerate() {
                if own > PICKS {
                    let row = &mut table[(2 * l + 1) * PICKS..][..PICKS];
                    row.iter_mut().zip(picks).for_each(|(t, &p)| *t = p as i32);
                }
            }
            // Past the source is what it must not see.
            let held: Vec<CudaSlice<u16>> = caches
                .iter()
                .map(|(bits, _)| {
                    let mut bits = bits.clone();
                    hide_after(&mut bits, source, format);
                    rig.up(&bits)
                })
                .collect();
            let latents: Vec<u64> = held
                .iter()
                .map(|c| Cuda::address(c, &rig.stream).raw())
                .collect();
            let (latents, table) = (rig.up(&latents), rig.up(&table));
            let from = Source {
                position: source,
                latents: Cuda::address(&latents, &rig.stream),
                format,
                picks: Cuda::address(&table, &rig.stream).element::<i32>(PICKS),
                picks_stride: 2 * PICKS,
            };
            kernels
                .gather(&rig.stream, &from, &mut keys)
                .expect("gather");

            let next = source as u32 + 1;
            let at: Vec<MropePos> = (next..).take(rows).map(MropePos::text).collect();
            let planes: Vec<i32> = at.iter().flat_map(|p| [p.t as i32; 3]).collect();
            let mut turns = rig.up(&vec![0f32; rows * 64]);
            let mut other = rig.up(&vec![0f32; rows * 64]);
            rig.kernels
                .turns(&rig.stream, &rig.up(&planes), &mut turns, &mut other, rows)
                .expect("turns");
            let history = from.reads();
            let pass = Pass::new(&[Segment {
                sequence: 0,
                start: history as u32,
                rows: rows as u32,
            }]);
            let table = rig.up(pass.table());
            let view = PassView::new(&pass, &table, &turns, &other);
            let (q, kv) = (
                rng.vec_f32(rows * heads * QUERY, -3.0, 3.0),
                rng.vec_f32(rows * KEY, -2.0, 2.0),
            );
            let mut out = rig.up(&vec![f32::NAN; rows * heads * VALUE]);
            for (layer, (_, values)) in caches.iter().enumerate() {
                let own_rows = keys.own_rows(&rig.stream, layer);
                rig.kernels
                    .append(
                        &rig.stream,
                        &view,
                        &turns,
                        &own_rows,
                        &rig.up(&kv),
                        &norm_d,
                        EPS,
                    )
                    .expect("append");
                let w = LayerWeights {
                    k_b: &stacks[0],
                    v_b: &stacks[1],
                    sinks: &sinks_d,
                    kv_norm: &norm_d,
                    eps: EPS,
                };
                kernels
                    .attend(
                        &rig.stream,
                        &rig.kernels,
                        &w,
                        &keys,
                        layer,
                        history,
                        &rig.up(&q),
                        &turns,
                        rows,
                        &mut scratch,
                        &mut out,
                    )
                    .expect("attend");

                let mut rows_seen = dfly::history(values, source, &chosen[layer]);
                assert_eq!(rows_seen.len(), history * KEY, "source {source}");
                for (kv, &at) in kv.as_chunks::<KEY>().0.iter().zip(&at) {
                    let turn = reference::turn(at, SPARSE_BASE);
                    rows_seen.extend(reference::latent_row(kv, &kv_norm, EPS, &turn));
                }
                let host: Vec<f32> = (0..rows)
                    .flat_map(|r| {
                        let turn = reference::turn(at[r], SPARSE_BASE);
                        let q = &q[r * heads * QUERY..][..heads * QUERY];
                        let q = reference::absorbed_query(q, &k_b.1, heads, &turn);
                        let seen: Vec<usize> = (0..history + r + 1).collect();
                        let read = reference::attend(&q, &rows_seen, &seen, &sinks);
                        reference::project_heads(&v_b.1, &read, heads)
                    })
                    .collect();
                gate(
                    &format!(
                        "{heads} heads, {format:?}, source {source}, {rows} rows, layer {layer}"
                    ),
                    &rig.down(&out),
                    &host,
                    LAYER,
                );
            }
        }
    }
}

/// `device` within `ulps` of fp32's half of the reference's largest.
fn close(what: &str, device: &[f32], host: &[f32], ulps: f32) {
    assert_eq!(device.len(), host.len(), "{what}");
    let peak = host.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let worst = device
        .iter()
        .zip(host)
        .map(|(d, h)| (d - h).abs())
        .fold(
            0.0f32,
            |a, e| if e.is_nan() { f32::INFINITY } else { a.max(e) },
        );
    let found = worst / (peak * f32::EPSILON / 2.0);
    assert!(found <= ulps, "{what}: {found:.1} half ulps of {peak}");
    println!("{what}: {found:.1} half ulps of the largest");
}

#[test]
fn a_block_is_opened_and_its_outputs_are_added() {
    let Some(rig) = rig() else { return };
    let kernels = DflyKernels::new(&rig.stream.context().clone()).expect("the kernels compile");
    let trunk = TrunkKernels::new(&rig.stream.context().clone()).expect("the trunk compiles");
    let mut rng = Xorshift64Star::new(52);
    for (n, rows) in [(3_072, 8), (3_072, 1), (512, 2), (512, 5)] {
        let (table, embeddings) = q8_0(&rng.vec_f32(40 * n, -0.4, 0.4));
        let (last, mask) = (17usize, 39usize);
        let embedding = |t: usize| &embeddings[t * n..][..n];
        let hidden = rng.vec_f32(2 * n, -3.0, 3.0);
        let mut norm = || rng.vec_f32(n, 0.3, 1.7);
        let (embed_norm, hidden_norm, first, second, post) =
            (norm(), norm(), norm(), norm(), norm());
        let gates = rng.vec_f32(3 * n, -1.0, 1.0);
        let project = q8_0(&rng.vec_f32(2 * n * n, -0.03, 0.03));
        let host = dfly::fuse(
            embedding(last),
            embedding(mask),
            &hidden[n..],
            rows,
            &dfly::Fusion {
                embed_norm: &embed_norm,
                hidden_norm: &hidden_norm,
                project: &project.1,
                gates: &gates,
            },
            EPS,
        );

        let zeros = |len: usize| rig.up(&vec![0f32; len]);
        let (mut x, mut joined, mut fused) = (zeros(rows * n), zeros(2 * n), zeros(n));
        let mut input = zeros(rows * n);
        let state = rig.up(&hidden);
        let opening = Opening {
            table: &rig.up(&table),
            last: last as u32,
            mask: mask as u32,
            hidden: Cuda::address(&state, &rig.stream).element::<f32>(n),
            embed_norm: &rig.up(&embed_norm),
            hidden_norm: &rig.up(&hidden_norm),
        };
        kernels
            .open(&rig.stream, &opening, &mut x, &mut joined, n, rows, EPS)
            .expect("open");
        let project = dense(&rig, &project.0, n, 2 * n, 0..n, 0..2 * n);
        trunk
            .gemv(
                &rig.stream,
                Input::Rows(&joined),
                &mut [Run::new(&project, &mut fused)],
                1,
            )
            .expect("project");
        kernels
            .fuse(
                &rig.stream,
                &mut x,
                &fused,
                &rig.up(&gates),
                Turned {
                    norm: &rig.up(&first),
                    input: &mut input,
                },
                n,
                rows,
                EPS,
            )
            .expect("fuse");
        let normed = |x: &[f32], w: &[f32]| -> Vec<f32> {
            x.chunks_exact(n)
                .flat_map(|r| rms_norm(r, w, EPS))
                .collect()
        };
        let what = format!("{n} wide, {rows} rows");
        close(&format!("{what}: block"), &rig.down(&x), &host, 80.0);
        close(
            &format!("{what}: first input"),
            &rig.down(&input),
            &normed(&host, &first),
            80.0,
        );

        let y = rng.vec_f32(rows * n, -2.0, 2.0);
        let (y_d, second_d, post_d) = (rig.up(&y), rig.up(&second), rig.up(&post));
        let mut host = rig.down(&x);
        for post in [Some(&post), None] {
            kernels
                .add(
                    &rig.stream,
                    &mut x,
                    &y_d,
                    post.map(|_| &post_d),
                    Turned {
                        norm: &second_d,
                        input: &mut input,
                    },
                    n,
                    rows,
                    EPS,
                )
                .expect("add");
            let added = post.map_or(y.clone(), |w| normed(&y, w));
            host.iter_mut().zip(added).for_each(|(x, y)| *x += y);
            close(&format!("{what}: sum"), &rig.down(&x), &host, 16.0);
            let next = normed(&host, &second);
            close(
                &format!("{what}: next input"),
                &rig.down(&input),
                &next,
                16.0,
            );
        }
    }
}

/// Some rows and columns of a `[_][k]` matrix of raw Q8_0 blocks.
fn dense(
    rig: &Rig,
    q8: &[u8],
    all: usize,
    k: usize,
    rows: std::ops::Range<usize>,
    columns: std::ops::Range<usize>,
) -> Dense {
    let blocks = q8.as_chunks::<34>().0;
    assert_eq!(blocks.len(), all * k / 32);
    let (mut quants, mut scales) = (Vec::new(), Vec::new());
    for row in rows.clone() {
        for b in &blocks[row * k / 32..][columns.start / 32..columns.end / 32] {
            scales.push(u16::from_le_bytes([b[0], b[1]]));
            quants.extend(b[2..].iter().map(|&q| q as i8));
        }
    }
    Dense::upload(&rig.stream, &quants, &scales, rows.len(), columns.len()).expect("dense")
}

/// The tokens a block proposes, each chosen after the one before it: whole,
/// and with the vocabulary in two cards' halves.
#[test]
fn tokens_are_chosen_one_after_another() {
    let Some(rig) = rig() else { return };
    let kernels = DflyKernels::new(&rig.stream.context().clone()).expect("the kernels compile");
    let trunk = TrunkKernels::new(&rig.stream.context().clone()).expect("the trunk compiles");
    let mut rng = Xorshift64Star::new(53);
    let (n, width, vocab) = (512, 1_024, 70_000);
    let (table, embeddings) = q8_0(&rng.vec_f32(vocab * n, -0.4, 0.4));
    let (hidden_norm, embed_norm) = (rng.vec_f32(n, 0.3, 1.7), rng.vec_f32(n, 0.3, 1.7));
    // The gate and then the up, as the device has them.
    let joint = q8_0(&rng.vec_f32(2 * width * 2 * n, -0.05, 0.05));
    let down = rng.vec_f32(RANK * width, -0.05, 0.05);
    let out = q8_0(&rng.vec_f32(vocab * RANK, -1.0, 1.0));
    let scale = rng.vec_f32(BLOCK - 1, 0.5, 2.0);
    let (weight, bias) = (rng.vec_f32(n + RANK, -0.1, 0.1), -0.3f32);
    let hidden = rng.vec_f32((BLOCK - 1) * n, -2.0, 2.0);
    let logits = rng.vec_f32((BLOCK - 1) * vocab, -4.0, 4.0);
    let last = 60_001u32;
    let (gate_w, up_w) = joint.1.split_at(width * 2 * n);
    let row_logits = |row: &[f32]| {
        let slot = hidden.chunks_exact(n).position(|h| h == row);
        logits[slot.expect("a row of the block") * vocab..][..vocab].to_vec()
    };
    let host = dfly::draft(
        &hidden,
        last,
        &dfly::Correction {
            hidden_norm: &hidden_norm,
            embed_norm: &embed_norm,
            gate: gate_w,
            up: up_w,
            down: &down,
            out: &out.1,
            scale: &scale,
        },
        &dfly::Confidence {
            weight: &weight,
            bias,
        },
        EPS,
        &|t| embeddings[t as usize * n..][..n].to_vec(),
        &row_logits,
    );
    // The correction must decide, or the chain is not tested.
    let alone = host.iter().enumerate().filter(|(slot, p)| {
        let own = &logits[slot * vocab..][..vocab];
        own.iter().all(|v| *v <= own[p.token as usize])
    });
    assert!(alone.count() < host.len(), "the correction moves no token");

    let of_row = dense(&rig, &joint.0, 2 * width, 2 * n, 0..2 * width, 0..n);
    let of_token = dense(&rig, &joint.0, 2 * width, 2 * n, 0..2 * width, n..2 * n);
    let up = |x: &[f32]| rig.up(x);
    let (table, down, scale) = (up8(&rig, &table), up(&down), up(&scale));
    let (confidence, embed_norm) = (up(&weight), up(&embed_norm));
    let hidden_d = up(&hidden);
    let mut normed = up(&vec![0f32; hidden.len()]);
    let to = Activations {
        full: Some(&mut normed),
        half: None,
    };
    let slots = BLOCK - 1;
    trunk
        .norm(&rig.stream, &hidden_d, &up(&hidden_norm), to, n, slots, EPS)
        .expect("norm");
    let mut rows = up(&vec![0f32; slots * 2 * width]);
    let mut run = [Run::new(&of_row, &mut rows)];
    trunk
        .gemv(&rig.stream, Input::Rows(&normed), &mut run, slots)
        .expect("the rows' part");

    for cuts in [vec![0, vocab], vec![0, vocab / 2, vocab]] {
        let cards = cuts.len() - 1;
        let row_bytes = RANK / 32 * 34;
        let parts: Vec<_> = cuts
            .windows(2)
            .map(|c| {
                let own = &out.0[c[0] * row_bytes..c[1] * row_bytes];
                let own_logits: Vec<f32> = logits
                    .chunks_exact(vocab)
                    .flat_map(|l| l[c[0]..c[1]].iter().copied())
                    .collect();
                let rows = QuantRows::upload(&rig.stream, own).expect("rows");
                (c[0], rows, rig.up(&own_logits))
            })
            .collect();
        let weights = |card: usize| Correction {
            down: &down,
            scale: &scale,
            out: &parts[card].1,
            first: parts[card].0,
            cards,
            confidence: &confidence,
            bias,
            embed_norm: &embed_norm,
        };
        let mut scratch = PickScratch::new(&rig.stream, cards).expect("scratch");
        let mut before = up(&vec![0f32; n]);
        let mut token_part = up(&vec![0f32; 2 * width]);
        let (s, k) = (&rig.stream, &kernels);
        k.begin(
            s,
            &weights(0),
            &table,
            last,
            &mut before,
            n,
            EPS,
            &mut scratch,
        )
        .expect("begin");
        for (slot, host) in host.iter().enumerate() {
            let mut run = [Run::new(&of_token, &mut token_part)];
            trunk
                .gemv(s, Input::Rows(&before), &mut run, 1)
                .expect("token's part");
            let c = Corrected {
                of_rows: &rows,
                of_token: &token_part,
                width,
            };
            k.low(s, &weights(0), &c, slot, &mut scratch).expect("low");
            close(
                &format!("{cards} cards, slot {slot}: bottleneck"),
                &rig.down(scratch.low()),
                &host.low,
                200.0,
            );
            for (card, (_, _, logits)) in parts.iter().enumerate() {
                k.pick(s, &weights(card), logits, slot, card, &mut scratch)
                    .expect("pick");
            }
            // The table is whole on every card, so any card's weights do.
            let w = weights(cards - 1);
            k.next(
                s,
                &w,
                &table,
                &hidden_d,
                slot,
                &mut before,
                n,
                EPS,
                &mut scratch,
            )
            .expect("next");
            let raw = rig.down(&scratch.drafted);
            let got = Drafted::from_raw([raw[2 * slot], raw[2 * slot + 1]]);
            assert_eq!(got.token, host.token, "{cards} cards, slot {slot}");
            assert!(
                (got.confidence - host.confidence).abs() < 1e-5,
                "slot {slot}: {} against {}",
                got.confidence,
                host.confidence
            );
        }
    }
}

fn up8(rig: &Rig, bytes: &[u8]) -> CudaSlice<u8> {
    Cuda::upload(&rig.stream, bytes).expect("upload")
}

#[test]
fn a_draft_reads_as_many_rows_as_its_source_did() {
    let none = DeviceAddress::from_raw(0);
    for source in [0, 3, 4, 2_043, 2_047, 2_048, 2_051, 9_998] {
        let from = Source {
            position: source,
            latents: none,
            format: RowFormat::Half,
            picks: none,
            picks_stride: 0,
        };
        let own = source / POOL;
        let picks: Vec<u32> = (0..own as u32).rev().take(PICKS).collect();
        assert_eq!(
            from.reads(),
            reference::sparse_keys(source, &picks).len(),
            "source {source}"
        );
    }
}
