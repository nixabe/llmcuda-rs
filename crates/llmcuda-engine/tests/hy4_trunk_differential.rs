//! Hy4.1's trunk kernels against their scalar references
//! (`llmcuda_kernels::hy4`), at the model's own widths.
//!
//! With no device the tests SKIP with a printed message; a skipped test is
//! not a passing one.
#![cfg(feature = "cuda")]

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use half::f16;
use llmcuda_backend::{Backend, Collective};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::{CommConfig, CommError, Joint, Team};
use llmcuda_cuda::kernels::hy4_trunk::{
    Activations, Best, BestScratch, Dense, EngramOperands, Floats, Gate, Input, Join, Output, Read,
    Run, TrunkKernels, TurnScratch, Write,
};
use llmcuda_kernels::compare::{Tolerance, assert_matches, compare};
use llmcuda_kernels::f16::to_f16_bits;
use llmcuda_kernels::gemv::gemv;
use llmcuda_kernels::hy4::{engram, experts, streams};
use llmcuda_kernels::norm::{rms_norm, sigmoid, silu};
use llmcuda_kernels::quant::{BlockQ8_0, dequantize_q8_0, dequantize_row_iq4_nl};
use llmcuda_kernels::rng::Xorshift64Star as Rng;

const N: usize = 3072;
const S: usize = 4;
const EPS: f32 = 1e-5;
const GATE_EPS: f32 = 1e-6;

struct Rig {
    stream: Arc<CudaStream>,
    kernels: TrunkKernels,
}

fn rig() -> Option<Rig> {
    if !Cuda::available() || Cuda::device_count().unwrap_or(0) == 0 {
        println!("SKIPPED: no CUDA device");
        return None;
    }
    let ctx: Arc<CudaContext> = Cuda::open(0).expect("device 0 opens");
    Some(Rig {
        stream: Cuda::default_stream(&ctx),
        kernels: TrunkKernels::new(&ctx).unwrap_or_else(|e| panic!("{e}")),
    })
}

impl Rig {
    fn up(&self, x: &[f32]) -> CudaSlice<f32> {
        Cuda::upload(&self.stream, x).unwrap()
    }

    fn zeros(&self, n: usize) -> CudaSlice<f32> {
        Cuda::alloc_zeros(&self.stream, n).unwrap()
    }

    fn down(&self, x: &CudaSlice<f32>) -> Vec<f32> {
        Cuda::download(&self.stream, x).unwrap()
    }
}

/// Sums of a few thousand terms, in another order than the reference's.
///
/// Held by the absolute error: outputs are of the order of one, and one that
/// is a near cancellation of its terms has no bounded relative error.
fn close() -> Tolerance {
    Tolerance {
        max_abs_error: 2e-4,
        max_rel_error: f32::INFINITY,
        min_cosine_similarity: 1.0 - 1e-6,
        allow_non_finite: false,
    }
}

/// A few terms of values already near: the streams.
fn closer() -> Tolerance {
    Tolerance {
        max_abs_error: 2e-5,
        ..close()
    }
}

/// Raw Q8_0 blocks of random quants, with the split layout and the values.
fn q8(rng: &mut Rng, elements: usize) -> (Vec<u8>, Vec<i8>, Vec<u16>, Vec<f32>) {
    let (mut raw, mut quants, mut scales, mut values) = (vec![], vec![], vec![], vec![]);
    for _ in 0..elements / 32 {
        // Binary16 scales between 2^-9 and 2^-7.
        let scale: u16 = 0x1800 + rng.next_u32_below(0x800) as u16;
        raw.extend(scale.to_le_bytes());
        scales.push(scale);
        let block: Vec<i8> = (0..32)
            .map(|_| rng.next_u32_below(255) as i32 - 127)
            .map(|q| q as i8)
            .collect();
        raw.extend(block.iter().map(|&q| q as u8));
        let at = raw.len() - 34;
        values.extend(dequantize_q8_0(&BlockQ8_0::from_bytes(&raw[at..]).unwrap()));
        quants.extend(block);
    }
    (raw, quants, scales, values)
}

#[test]
fn one_launch_multiplies_by_every_matrix_of_an_input() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(1);
    // An attention block's inputs at a card's half of the heads, narrowed.
    let rows = [1024, 576, 2048, 128];
    for k in [512, 3072] {
        let made: Vec<_> = rows.iter().map(|n| q8(&mut rng, n * k)).collect();
        let w: Vec<Dense> = made
            .iter()
            .zip(rows)
            .map(|((_, quants, scales, _), n)| {
                Dense::upload(&r.stream, quants, scales, n, k).unwrap()
            })
            .collect();
        let x = rng.vec_f32(8 * k, -2.0, 2.0);
        let mut alone: Vec<Vec<f32>> = vec![];
        for t in 1..=8 {
            let xd = r.up(&x[..t * k]);
            // A stride wider than the run leaves the gap untouched.
            let mut out: Vec<_> = rows.iter().map(|n| r.zeros(t * (n + 8))).collect();
            let mut runs: Vec<Run<'_>> = out
                .iter_mut()
                .zip(&w)
                .map(|(to, w)| Run {
                    w,
                    to,
                    stride: w.rows + 8,
                })
                .collect();
            r.kernels
                .gemv(&r.stream, Input::Rows(&xd), &mut runs, t)
                .unwrap();
            for (i, (out, n)) in out.iter().zip(rows).enumerate() {
                let got = r.down(out);
                for p in 0..t {
                    let row = &got[p * (n + 8)..][..n + 8];
                    let want = gemv(&made[i].3, n, k, &x[p * k..][..k]);
                    assert_matches(&row[..n], &want, &close());
                    assert!(row[n..].iter().all(|v| *v == 0.0), "past the run");
                }
                // The first position's bits do not depend on the pass.
                if t == 1 {
                    alone.push(got);
                } else {
                    assert_eq!(got[..n], alone[i][..n], "run {i} at {t} positions");
                }
            }
        }
    }
}

/// A row normed or joined in the launch that multiplies by it, against the
/// row the separate launch makes: the same bits.
#[test]
fn a_row_made_in_the_launch_is_the_row_made_before_it() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(8);
    let matrix = |rng: &mut Rng, rows: usize, k: usize| {
        let (_, quants, scales, _) = q8(rng, rows * k);
        Dense::upload(&r.stream, &quants, &scales, rows, k).unwrap()
    };
    let products = |x: Input<'_>, w: &[Dense]| {
        let mut out: Vec<_> = w.iter().map(|w| r.zeros(w.rows)).collect();
        let mut runs: Vec<_> = w
            .iter()
            .zip(&mut out)
            .map(|(w, to)| Run::new(w, to))
            .collect();
        r.kernels.gemv(&r.stream, x, &mut runs, 1).unwrap();
        out.iter().map(|o| r.down(o)).collect::<Vec<_>>()
    };

    let k = 1024;
    let w = [matrix(&mut rng, 4096, k), matrix(&mut rng, 2048, k)];
    let (x, weight) = (
        r.up(&rng.vec_f32(k, -4.0, 4.0)),
        r.up(&rng.vec_f32(k, 0.2, 1.5)),
    );
    let mut row = r.zeros(k);
    let to = Activations {
        full: Some(&mut row),
        half: None,
    };
    r.kernels
        .norm(&r.stream, &x, &weight, to, k, 1, EPS)
        .unwrap();
    let (x, weight, eps) = (&x, &weight, EPS);
    let got = products(Input::Normed { x, weight, eps }, &w);
    assert!(got == products(Input::Rows(&row), &w), "normed");
    assert!(got[0].iter().any(|v| *v != 0.0));

    // A card's half of the shared expert, padded, and the whole of it.
    for (hidden, stride) in [(768, 2560), (1536, 3072)] {
        let latent = 1536;
        let w = [matrix(&mut rng, 3072, stride)];
        let gate_up = r.up(&rng.vec_f32(2 * hidden, -8.0, 8.0));
        let routed = r.up(&rng.vec_f32(latent, -8.0, 8.0));
        let mut row = r.zeros(stride);
        let to = Activations {
            full: Some(&mut row),
            half: None,
        };
        let shape = Join {
            hidden,
            latent,
            stride,
        };
        let from = Some(&routed);
        r.kernels
            .join(&r.stream, &gate_up, from, to, shape, 1)
            .unwrap();
        let (gate_up, routed) = (&gate_up, &routed);
        let joined = Input::Joined {
            gate_up,
            routed,
            hidden,
            latent,
        };
        assert!(
            products(joined, &w) == products(Input::Rows(&row), &w),
            "joined, {stride}"
        );
    }
}

/// Some of a matrix's rows in binary16: each code times its scale, rounded
/// once.
#[test]
fn a_matrix_in_binary16_is_each_product_rounded_once() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(10);
    let (rows, k) = (40, 1024);
    let (_, quants, scales, values) = q8(&mut rng, rows * k);
    let w = Dense::upload(&r.stream, &quants, &scales, rows, k).unwrap();
    for some in [0..rows, 7..23] {
        let mut out: CudaSlice<u16> = Cuda::alloc_zeros(&r.stream, some.len() * k).unwrap();
        r.kernels
            .dense_half(&r.stream, &w, some.clone(), &mut out)
            .unwrap();
        let got = Cuda::download(&r.stream, &out).unwrap();
        let want = &values[some.start * k..some.end * k];
        let want: Vec<u16> = want.iter().map(|&v| to_f16_bits(v)).collect();
        assert!(got == want, "rows {some:?}");
    }
}

/// In fp32, and in bf16 where the values are bf16's.
#[test]
fn the_router_product_matches_at_every_width() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(2);
    let (rows, k) = (512, N);
    let full = rng.vec_f32(rows * k, -0.05, 0.05);
    let upper = |v: &f32| f32::from_bits(v.to_bits() & 0xffff_0000);
    let brain: Vec<f32> = full.iter().map(upper).collect();
    for (w, is_brain) in [(full, false), (brain, true)] {
        let wd = Floats::upload(&r.stream, &w).unwrap();
        assert_eq!(matches!(wd, Floats::Brain { .. }), is_brain);
        assert_eq!(wd.bytes(), w.len() * if is_brain { 2 } else { 4 });
        for t in [1usize, 2, 3, 4, 7, 8, 33] {
            let x = rng.vec_f32(t * k, -2.0, 2.0);
            let mut out = r.zeros(t * rows);
            r.kernels
                .gemv_float(&r.stream, &wd, &r.up(&x), &mut out, rows, k, t)
                .unwrap();
            let want: Vec<f32> = x.chunks(k).flat_map(|x| gemv(&w, rows, k, x)).collect();
            assert_matches(&r.down(&out), &want, &close());
        }
    }
}

struct GateWeights {
    mix: Vec<f32>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

fn gate(rng: &mut Rng, halves: usize) -> GateWeights {
    GateWeights {
        mix: rng.vec_f32(halves * S * S * N, -0.02, 0.02),
        base: rng.vec_f32(halves * S, -1.0, 1.0),
        scale: rng.vec_f32(halves, 0.5, 1.5),
    }
}

impl GateWeights {
    fn device(&self, r: &Rig) -> Gate {
        Gate {
            mix: r.up(&self.mix),
            base: r.up(&self.base),
            scale: r.up(&self.scale),
        }
    }

    fn reference(&self) -> streams::GateWeights<'_> {
        streams::GateWeights {
            mix: &self.mix,
            base: &self.base,
            scale: &self.scale,
        }
    }
}

/// A block's output written and the next block's input read, in one launch,
/// against the reference's two steps; then the head's gate, which writes no
/// weights.
#[test]
fn a_turn_is_a_write_then_a_read() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(3);
    let g = gate(&mut rng, 2);
    let head = gate(&mut rng, 1);
    let (post, pre) = (rng.vec_f32(N, 0.1, 2.0), rng.vec_f32(N, 0.1, 2.0));
    let mut scratch = TurnScratch::new(&r.stream, N).unwrap();
    for t in [1usize, 3, 8, 9, 70] {
        let start = rng.vec_f32(t * S * N, -3.0, 3.0);
        let output = rng.vec_f32(t * N, -5.0, 5.0);
        let w_in = rng.vec_f32(t * S, 0.0, 2.0);
        let mut st = r.up(&start);
        let (mut x, mut w_out) = (r.zeros(t * N), r.zeros(t * S));
        let mut half: CudaSlice<u16> = Cuda::alloc_zeros(&r.stream, t * N).unwrap();
        r.kernels
            .turn(
                &r.stream,
                &mut st,
                Some(Write {
                    output: Output::Whole(&r.up(&output)),
                    norm: &r.up(&post),
                    weights: &r.up(&w_in),
                }),
                Some(Read {
                    gate: &g.device(&r),
                    norm: &r.up(&pre),
                    input: Activations {
                        full: Some(&mut x),
                        half: Some(&mut half),
                    },
                    weights: Some(&mut w_out),
                    gate_eps: GATE_EPS,
                    magnitude: 2.0,
                }),
                N,
                t,
                EPS,
                &mut scratch,
            )
            .unwrap();
        let mut want = start.clone();
        let (mut want_x, mut want_w) = (vec![], vec![]);
        for (p, st) in want.chunks_mut(S * N).enumerate() {
            let o = rms_norm(&output[p * N..][..N], &post, EPS);
            streams::write(st, &o, &w_in[p * S..][..S]);
            let read = streams::read(st, N, g.reference(), EPS, GATE_EPS, 2.0);
            want_x.extend(rms_norm(&read.input, &pre, EPS));
            want_w.extend(read.write);
        }
        assert_matches(&r.down(&st), &want, &closer());
        assert_matches(&r.down(&x), &want_x, &closer());
        assert_matches(&r.down(&w_out), &want_w, &closer());
        let half: Vec<f32> = Cuda::download(&r.stream, &half)
            .unwrap()
            .into_iter()
            .map(llmcuda_kernels::f16::from_f16_bits)
            .collect();
        let rounding = Tolerance {
            max_abs_error: 8e-3,
            ..close()
        };
        assert_matches(&half, &want_x, &rounding);

        // A write alone leaves the streams with the bits it leaves them with
        // behind a read.
        let before = r.down(&st);
        let mut alone = r.up(&start);
        r.kernels
            .turn(
                &r.stream,
                &mut alone,
                Some(Write {
                    output: Output::Whole(&r.up(&output)),
                    norm: &r.up(&post),
                    weights: &r.up(&w_in),
                }),
                None,
                N,
                t,
                EPS,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(before, r.down(&alone));

        // The head reads and leaves the streams alone.
        r.kernels
            .turn(
                &r.stream,
                &mut st,
                None,
                Some(Read {
                    gate: &head.device(&r),
                    norm: &r.up(&pre),
                    input: Activations {
                        full: Some(&mut x),
                        half: None,
                    },
                    weights: None,
                    gate_eps: GATE_EPS,
                    magnitude: 2.0,
                }),
                N,
                t,
                EPS,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(before, r.down(&st));
        let want: Vec<f32> = before
            .chunks(S * N)
            .flat_map(|st| {
                let read = streams::read(st, N, head.reference(), EPS, GATE_EPS, 2.0);
                rms_norm(&read.input, &pre, EPS)
            })
            .collect();
        assert_matches(&r.down(&x), &want, &closer());

        // A control: the gate's halves the wrong way round are not close.
        let mut swapped = GateWeights {
            mix: g.mix.clone(),
            base: g.base.clone(),
            scale: g.scale.clone(),
        };
        swapped.mix.rotate_left(S * S * N);
        swapped.base.rotate_left(S);
        let wrong: Vec<f32> = before
            .chunks(S * N)
            .flat_map(|st| {
                let read = streams::read(st, N, swapped.reference(), EPS, GATE_EPS, 2.0);
                rms_norm(&read.input, &pre, EPS)
            })
            .collect();
        assert!(compare(&wrong, &want_x).max_abs_error > 0.1);
    }
}

/// Two cards with a part each of a block's output turn it as one does that
/// has their sum: the same bits, everywhere, and the sum left on both. Both
/// may be the same card.
#[test]
fn a_turn_sums_an_output_in_parts_on_the_way() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(9);
    let g = gate(&mut rng, 2);
    let (post, pre) = (rng.vec_f32(N, 0.1, 2.0), rng.vec_f32(N, 0.1, 2.0));
    let cards = Cuda::device_count().unwrap().min(2);
    let mut team = Team::new(&[0, 1 % cards], &CommConfig::tensor(), |rank| {
        let kernels = TrunkKernels::joined(&rank.device, &rank.comm);
        Ok::<_, CommError>(Rig {
            stream: Arc::clone(&rank.stream),
            kernels: kernels.map_err(|e| CommError::Compile(e.to_string()))?,
        })
    })
    .unwrap();
    // Widths that share blocks and their counts, in turn.
    for t in [1usize, 8, 1, 3, 1, 1, 8] {
        let start = rng.vec_f32(t * S * N, -3.0, 3.0);
        let parts = [0, 1].map(|_| rng.vec_f32(t * N, -5.0, 5.0));
        let whole: Vec<f32> = parts[0].iter().zip(&parts[1]).map(|(a, b)| a + b).collect();
        let w_in = rng.vec_f32(t * S, 0.0, 2.0);
        let turn = |rig: &Rig, output: &mut CudaSlice<f32>, joint: Option<Joint>, reads: bool| {
            let mut st = rig.up(&start);
            let (mut x, mut w_out) = (rig.zeros(t * N), rig.zeros(t * S));
            let mut scratch = TurnScratch::new(&rig.stream, N).unwrap();
            let write = Write {
                output: match joint {
                    Some(joint) => Output::Part(output, joint),
                    None => Output::Whole(output),
                },
                norm: &rig.up(&post),
                weights: &rig.up(&w_in),
            };
            let read = Read {
                gate: &g.device(rig),
                norm: &rig.up(&pre),
                input: Activations {
                    full: Some(&mut x),
                    half: None,
                },
                weights: Some(&mut w_out),
                gate_eps: GATE_EPS,
                magnitude: 2.0,
            };
            let (write, read) = (Some(write), reads.then_some(read));
            rig.kernels
                .turn(&rig.stream, &mut st, write, read, N, t, EPS, &mut scratch)
                .unwrap();
            [rig.down(&st), rig.down(&x), rig.down(&w_out)]
        };
        for reads in [true, false] {
            let want = turn(&r, &mut r.up(&whole), None, reads);
            let got = team.run(|rank, rig| {
                let mut output = rig.up(&parts[rank.comm.rank()]);
                let joint = rank.comm.joint()?.expect("two cards");
                let got = turn(rig, &mut output, Some(joint), reads);
                Ok::<_, CommError>((got, rig.down(&output)))
            });
            for (got, summed) in got.unwrap() {
                assert!(got == want, "{t} positions, read {reads}");
                assert!(summed == whole, "{t} positions, read {reads}: the sum");
            }
        }
    }
}

#[test]
fn the_ngram_embedding_matches_and_skips_a_position_without_one() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(4);
    let (heads, dim) = (16usize, 96usize);
    let t = 5;
    let mut raw = vec![];
    for _ in 0..t * heads * dim / 32 {
        let scale: u16 = 0x3000 + rng.next_u32_below(0xc00) as u16;
        raw.extend(scale.to_le_bytes());
        raw.extend((0..16).map(|_| rng.next_u32_below(256) as u8));
    }
    let table = dequantize_row_iq4_nl(&raw).unwrap();
    let row_norm = rng.vec_f32(heads * dim, 0.2, 1.5);
    // Position 3 is an image's.
    let live = [1, 1, 1, 0, 1];
    let mut input = r.zeros(t * heads * dim);
    let live_d = Cuda::upload(&r.stream, &live).unwrap();
    r.kernels
        .engram_rows(
            &r.stream,
            &Cuda::upload(&r.stream, &raw).unwrap(),
            &live_d,
            &r.up(&row_norm),
            Activations {
                full: Some(&mut input),
                half: None,
            },
            heads,
            dim,
            t,
            engram::EPS,
        )
        .unwrap();
    let mut want: Vec<f32> = table
        .chunks(heads * dim)
        .flat_map(|rows| engram::normalize_rows(rows, dim, &row_norm))
        .collect();
    want[3 * heads * dim..4 * heads * dim].fill(0.0);
    assert_matches(&r.down(&input), &want, &close());

    // The projection is another kernel's: here its output is made up, and
    // the reference is given it as a bias under a zero matrix.
    let key_value = rng.vec_f32(t * (S + 1) * N, -1.0, 1.0);
    let bias = rng.vec_f32((S + 1) * N, -0.5, 0.5);
    let gate = rng.vec_f32(S * N, -1.0, 1.0);
    let (value_scale, stream_scale) = (rng.vec_f32(N, -1.0, 1.0), rng.vec_f32(S * N, -1.0, 1.0));
    let start = rng.vec_f32(t * S * N, -3.0, 3.0);
    let mut st = r.up(&start);
    let mut gates = r.zeros(t * S);
    r.kernels
        .engram_add(
            &r.stream,
            &mut st,
            &r.up(&key_value),
            EngramOperands {
                bias: &r.up(&bias),
                gate: &r.up(&gate),
                value_scale: &r.up(&value_scale),
                stream_scale: &r.up(&stream_scale),
            },
            &live_d,
            Some(&mut gates),
            N,
            t,
            engram::EPS,
        )
        .unwrap();
    let (mut want, mut want_gates) = (start.clone(), vec![0.0; t * S]);
    let zero = vec![0.0; (S + 1) * N];
    for p in (0..t).filter(|&p| live[p] == 1) {
        let sum: Vec<f32> = key_value[p * (S + 1) * N..][..(S + 1) * N]
            .iter()
            .zip(&bias)
            .map(|(a, b)| a + b)
            .collect();
        let g = engram::add(
            &mut want[p * S * N..][..S * N],
            &[1.0],
            1,
            engram::EngramWeights {
                key_value: &zero,
                key_value_bias: &sum,
                row_norm: &[1.0],
                gate: &gate,
                value_scale: &value_scale,
                stream_scale: &stream_scale,
            },
        );
        want_gates[p * S..][..S].copy_from_slice(&g);
    }
    assert_matches(&r.down(&gates), &want_gates, &close());
    let got = r.down(&st);
    assert_matches(&got, &want, &close());
    assert_eq!(got[3 * S * N..4 * S * N], start[3 * S * N..4 * S * N]);
}

#[test]
fn routing_picks_the_reference_experts_in_order() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(5);
    let (e, k, most) = (512, 16, 41);
    let mut logits = rng.vec_f32(most * e, -6.0, 6.0);
    // Ties: a position whose scores take four values.
    for v in &mut logits[..e] {
        *v = (*v / 3.0).round();
    }
    let mut bias = rng.vec_f32(e, -0.1, 0.1);
    for (i, b) in bias.iter_mut().enumerate() {
        if i % 3 != 0 {
            *b = 0.0;
        }
    }
    // A block a position, and a warp a position.
    for t in [1, 8, most] {
        let mut ids: CudaSlice<i32> = Cuda::alloc_zeros(&r.stream, t * k).unwrap();
        let mut weights = r.zeros(t * k);
        r.kernels
            .route(
                &r.stream,
                &r.up(&logits[..t * e]),
                &r.up(&bias),
                &mut ids,
                &mut weights,
                e,
                k,
                3.998,
                t,
            )
            .unwrap();
        let ids = Cuda::download(&r.stream, &ids).unwrap();
        let weights = r.down(&weights);
        // The device's expf and the host's differ in the last bit, so two keys
        // may change places where they agree to within it.
        for p in 0..t {
            let row = &logits[p * e..][..e];
            let (want, want_w) = experts::route(row, &bias, k, 3.998);
            let key = |i: usize| sigmoid(row[i]) + bias[i];
            for (pick, (&got, &want)) in ids[p * k..][..k].iter().zip(&want).enumerate() {
                let (a, b) = (key(got as usize), key(want as usize));
                assert!(
                    (a - b).abs() < 1e-6,
                    "position {p} pick {pick}: {got} for {want}"
                );
            }
            assert_matches(&weights[p * k..][..k], &want_w, &close());
        }
        // Exact ties go to the lower index.
        let mut flat: CudaSlice<i32> = Cuda::alloc_zeros(&r.stream, k).unwrap();
        let mut w = r.zeros(k);
        let (one, zero) = (r.up(&vec![1.0; e]), r.up(&vec![0.0; e]));
        r.kernels
            .route(&r.stream, &one, &zero, &mut flat, &mut w, e, k, 1.0, 1)
            .unwrap();
        let flat = Cuda::download(&r.stream, &flat).unwrap();
        assert_eq!(flat, (0..k as i32).collect::<Vec<_>>());
    }
}

#[test]
fn the_steps_between_products_match() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(6);
    let t = 3;
    let shape = Join {
        hidden: 768,
        latent: 1536,
        stride: 2560,
    };
    let gate_up = rng.vec_f32(t * 2 * shape.hidden, -8.0, 8.0);
    let routed = rng.vec_f32(t * shape.latent, -8.0, 8.0);
    let mut out = r.zeros(t * shape.stride);
    r.kernels
        .join(
            &r.stream,
            &r.up(&gate_up),
            Some(&r.up(&routed)),
            Activations {
                full: Some(&mut out),
                half: None,
            },
            shape,
            t,
        )
        .unwrap();
    let mut want = vec![0.0; t * shape.stride];
    for (p, row) in want.chunks_mut(shape.stride).enumerate() {
        let gu = &gate_up[p * 2 * shape.hidden..][..2 * shape.hidden];
        for j in 0..shape.hidden {
            row[j] = silu(gu[j]) * gu[shape.hidden + j];
        }
        row[shape.hidden..][..shape.latent]
            .copy_from_slice(&routed[p * shape.latent..][..shape.latent]);
    }
    assert_matches(&r.down(&out), &want, &close());

    // The query residual's norm, both forms of it.
    let (x, weight) = (
        rng.vec_f32(t * 1024, -4.0, 4.0),
        rng.vec_f32(1024, 0.2, 1.5),
    );
    let mut out = r.zeros(t * 1024);
    let mut half: CudaSlice<u16> = Cuda::alloc_zeros(&r.stream, t * 1024).unwrap();
    let to = Activations {
        full: Some(&mut out),
        half: Some(&mut half),
    };
    r.kernels
        .norm(&r.stream, &r.up(&x), &r.up(&weight), to, 1024, t, EPS)
        .unwrap();
    let want: Vec<f32> = x
        .chunks(1024)
        .flat_map(|x| rms_norm(x, &weight, EPS))
        .collect();
    let got = r.down(&out);
    assert_matches(&got, &want, &close());
    let half = Cuda::download(&r.stream, &half).unwrap();
    let rounded: Vec<u16> = got
        .iter()
        .map(|&v| llmcuda_kernels::f16::to_f16_bits(v))
        .collect();
    assert_eq!(half, rounded);

    let n = 5000;
    let (v, g) = (rng.vec_f32(n, -4.0, 4.0), rng.vec_f32(n, -9.0, 9.0));
    let mut out = r.zeros(n);
    let to = Activations {
        full: Some(&mut out),
        half: None,
    };
    r.kernels
        .gate(&r.stream, &r.up(&v), &r.up(&g), to, n)
        .unwrap();
    let want: Vec<f32> = v.iter().zip(&g).map(|(v, g)| v * sigmoid(*g)).collect();
    assert_matches(&r.down(&out), &want, &close());
}

#[test]
fn embedding_rows_are_the_files_in_every_stream() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(7);
    let t = 6;
    let (raw, _, _, values) = q8(&mut rng, t * N);
    let mut out = r.zeros(t * S * N);
    r.kernels
        .embed(
            &r.stream,
            &Cuda::upload(&r.stream, &raw).unwrap(),
            &mut out,
            N,
            S,
            t,
        )
        .unwrap();
    let want: Vec<f32> = values
        .chunks(N)
        .flat_map(|row| std::iter::repeat_n(row, S).flatten().copied())
        .collect();
    assert_eq!(r.down(&out), want);
}

/// An image's rows go where their tokens are, and nowhere else.
#[test]
fn an_image_s_rows_replace_embeddings_in_every_stream() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(17);
    let (held, positions) = (rng.vec_f32(9 * N, -1.0, 1.0), 12);
    let mut out = r.up(&vec![7.0; positions * S * N]);
    let rows = r.up(&held);
    // The last three of the rows held, and two of the first.
    for (from, at, count) in [(6, 9, 3), (1, 2, 2), (0, 0, 0)] {
        r.kernels
            .place(&r.stream, &rows, from, &mut out, at, N, S, count)
            .unwrap();
    }
    let mut want = vec![7.0; positions * S * N];
    for (row, at) in [(6, 9), (7, 10), (8, 11), (1, 2), (2, 3)] {
        for s in 0..S {
            want[(at * S + s) * N..][..N].copy_from_slice(&held[row * N..][..N]);
        }
    }
    assert_eq!(r.down(&out), want);
    let past = r
        .kernels
        .place(&r.stream, &rows, 7, &mut out, 0, N, S, 3)
        .unwrap_err();
    assert!(past.to_string().contains("placed rows"), "{past}");
}

#[test]
fn a_tower_s_rows_are_normed_in_binary16() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(18);
    let (rows, n) = (5, 1152);
    let mut x: Vec<f16> = rng
        .vec_f32(rows * n, -3.0, 3.0)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    // Its square is past what binary16 holds.
    x[n + 514] = f16::from_f32(-740.0);
    let weight = rng.vec_f32(n, 0.2, 2.0);
    // Longer than what is normed, as a tower's buffers are.
    let mut out: CudaSlice<f16> = Cuda::alloc_zeros(&r.stream, (rows + 2) * n).unwrap();
    r.kernels
        .norm_half(
            &r.stream,
            &Cuda::upload(&r.stream, &x).unwrap(),
            &r.up(&weight),
            &mut out,
            n,
            rows,
            EPS,
        )
        .unwrap();
    let got: Vec<f32> = Cuda::download(&r.stream, &out)
        .unwrap()
        .iter()
        .map(|v: &f16| v.to_f32())
        .collect();
    let want: Vec<f32> = x
        .chunks(n)
        .flat_map(|row| {
            let row: Vec<f32> = row.iter().map(|v| v.to_f32()).collect();
            rms_norm(&row, &weight, EPS)
        })
        .collect();
    // Half a unit of binary16 at the largest, and the sum's order.
    let bound = Tolerance {
        max_abs_error: 2f32.powi(-7),
        ..close()
    };
    assert_matches(&got[..rows * n], &want, &bound);
    assert!(got[rows * n..].iter().all(|&v| v == 0.0));
}

#[test]
fn the_best_logit_is_the_first_of_the_largest() {
    let Some(r) = rig() else { return };
    let mut rng = Rng::new(8);
    // A whole vocabulary, a card's half of it, and fewer than the slices.
    for n in [120_832usize, 60_416, 1000] {
        let rows = 19;
        let mut logits = rng.vec_f32(rows * n, -20.0, 20.0);
        // Equals far apart, the first and the last of a row, all alike.
        logits[7] = 30.0;
        logits[n - 1] = 30.0;
        logits[n] = 31.0;
        logits[3 * n - 1] = 32.0;
        logits[3 * n..4 * n].fill(-4.0);
        let mut scratch = BestScratch::new(&r.stream, rows).unwrap();
        let on_device = r.up(&logits);
        r.kernels
            .best(&r.stream, &on_device, &mut scratch, n, rows)
            .unwrap();
        let none = Best {
            value: 0.0,
            index: 0,
        };
        let mut got = vec![none; rows];
        scratch.read(&r.stream, &mut got).unwrap();
        for (row, got) in logits.chunks(n).zip(got) {
            let mut want = 0;
            for (i, v) in row.iter().enumerate() {
                if *v > row[want] {
                    want = i;
                }
            }
            assert_eq!((got.index as usize, got.value), (want, row[want]));
        }
    }
}
