//! `nemochonk`'s row kernels against the CPU reference: the residual
//! streams, the activation, the router and the recurrent layer, whole and
//! in passes.
//!
//! Skips without a device, and says so.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Element};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_cuda::kernels::muse::Act22;
use llmcuda_cuda::kernels::nemo::{
    DELTA_KEY, DELTA_RECORD, DELTA_STEPS, DELTA_VALUE, DeltaCarried, DeltaGate, DeltaInputs,
    DeltaKept, DeltaRates, DeltaRun, DeltaWeights, NemoKernels, SURE_PART, StreamRead, StreamWrite,
    surest,
};
use llmcuda_kernels::conv::causal_depthwise_conv1d;
use llmcuda_kernels::f16::{from_f16_bits, to_f16_bits};
use llmcuda_kernels::nemochonk::{
    DeltaInput, activation, delta_product, route, stream_read, stream_write,
};
use llmcuda_kernels::norm::{rms_norm, sigmoid, silu, softplus};
use llmcuda_kernels::rng::Xorshift64Star;

type Device = (Arc<CudaStream>, NemoKernels);

fn device() -> Option<Device> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver on this host");
        return None;
    }
    let ctx = Cuda::open(0).expect("device 0 opens");
    let stream = Cuda::default_stream(&ctx);
    let kernels = NemoKernels::new(&ctx).expect("the kernels compile");
    Some((stream, kernels))
}

fn up<T: Element>(stream: &Arc<CudaStream>, host: &[T]) -> CudaSlice<T> {
    Cuda::upload(stream, host).unwrap()
}

fn down<T: Element>(stream: &Arc<CudaStream>, buffer: &CudaSlice<T>) -> Vec<T> {
    Cuda::download(stream, buffer).unwrap()
}

/// Largest absolute difference over the reference's largest magnitude.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()));
    let top = want.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
    worst / top
}

/// One less the cosine between them: nothing has turned from nothing, and
/// anything has from it.
fn turned(got: &[f32], want: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        let products = a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b));
        products.sum()
    };
    let (g, w) = (dot(got, got).sqrt(), dot(want, want).sqrt());
    if g == 0.0 || w == 0.0 {
        return if g == w { 0.0 } else { 1.0 };
    }
    1.0 - dot(got, want) / (g * w)
}

fn check(name: &str, got: &[f32], want: &[f32], bound: f32) {
    let e = error(got, want);
    println!("{name}: {e:.2e}");
    assert!(e < bound, "{name}: {e}");
}

#[test]
fn a_step_writes_the_streams_and_reads_the_next_inputs() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(51);
    for (rows, n) in [(1, 3072), (7, 3072), (5, 1000), (3, 4096)] {
        let x = rng.vec_f32(rows * n, -2.0, 2.0);
        let mut h = Cuda::alloc_zeros::<f32>(&stream, 3 * rows * n).unwrap();
        k.fan_out(&stream, &up(&stream, &x), &mut h, rows, n)
            .unwrap();
        let mut want: Vec<f32> = x.chunks(n).flat_map(|r| r.repeat(3)).collect();
        assert_eq!(down(&stream, &h), want);
        // Streams that differ, so a mix-up between them shows.
        for v in &mut want {
            *v += rng.next_f32_range(-1.0, 1.0);
        }
        let mut h = up(&stream, &want);
        for (second, both) in [(false, true), (true, false)] {
            let w = StreamWrite {
                mix: rng.vec_f32(9, -1.0, 1.0).try_into().unwrap(),
                weight: rng.vec_f32(3, -1.0, 1.0).try_into().unwrap(),
            };
            let (u, u2) = (
                rng.vec_f32(rows * n, -4.0, 4.0),
                rng.vec_f32(rows * n, -4.0, 4.0),
            );
            let sum: Vec<f32> = u
                .iter()
                .zip(&u2)
                .map(|(a, b)| if second { a + b } else { *a })
                .collect();
            for (s, o) in want.chunks_mut(3 * n).zip(sum.chunks(n)) {
                stream_write(s, &w.mix, &w.weight, o);
            }
            let reads = [rng.vec_f32(3, -1.0, 1.0), rng.vec_f32(3, -1.0, 1.0)];
            let norms = [rng.vec_f32(n, 0.0, 2.0), rng.vec_f32(n, 0.0, 2.0)];
            let on = norms.clone().map(|v| up(&stream, &v));
            let mut half = Cuda::alloc_zeros::<u16>(&stream, rows * n).unwrap();
            let mut full = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
            let mut other = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
            let make = || Act22::new(&stream, rows * n).unwrap();
            let (mut planes, mut next_planes, mut alone) = (make(), make(), make());
            // A plane's block is 32 wide.
            let blocks = n.is_multiple_of(32);
            let weight = |i: usize| -> [f32; 3] { reads[i].clone().try_into().unwrap() };
            let first = StreamRead {
                weight: weight(0),
                norm: &on[0],
                out16: Some(&mut half),
                out32: Some(&mut full),
                planes: blocks.then_some(&mut planes),
            };
            let next = both.then_some(StreamRead {
                weight: weight(1),
                norm: &on[1],
                out16: None,
                out32: Some(&mut other),
                planes: blocks.then_some(&mut next_planes),
            });
            let (u, u2) = (up(&stream, &u), up(&stream, &u2));
            let write = Some((&w, &u, second.then_some(&u2)));
            k.step(&stream, &mut h, write, [Some(first), next], rows, n, 1e-5)
                .unwrap();
            let read = |i: usize| -> Vec<f32> {
                want.chunks(3 * n)
                    .flat_map(|s| rms_norm(&stream_read(s, &reads[i]), &norms[i], 1e-5))
                    .collect()
            };
            check("streams", &down(&stream, &h), &want, 1e-6);
            // The planes are those of the floats beside them.
            let mut same = |x: &CudaSlice<f32>, planes: &Act22| {
                k.quantize(&stream, x, &mut alone, rows, n).unwrap();
                let host = |p: &Act22| p.download(&stream, rows * n).unwrap();
                assert!(host(planes) == host(&alone), "the planes of a read");
            };
            if blocks {
                same(&full, &planes);
            }
            if blocks && both {
                same(&other, &next_planes);
            }
            let full = down(&stream, &full);
            check("first read", &full, &read(0), 2e-6);
            let halves: Vec<u16> = full.iter().map(|&v| to_f16_bits(v)).collect();
            assert_eq!(down(&stream, &half), halves);
            if both {
                check("second read", &down(&stream, &other), &read(1), 2e-6);
            }
        }
    }
}

#[test]
fn the_activation_matches_and_halves_round_once() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(52);
    let (rows, n) = (5, 3072);
    let x = rng.vec_f32(rows * n, -40.0, 40.0);
    let want: Vec<f32> = x.iter().map(|&v| activation(v, 16.0)).collect();
    let mut full = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
    let mut half = Cuda::alloc_zeros::<u16>(&stream, rows * n).unwrap();
    k.activate(
        &stream,
        &up(&stream, &x),
        Some(&mut half),
        Some(&mut full),
        None,
        rows,
        n,
    )
    .unwrap();
    let full = down(&stream, &full);
    check("activation", &full, &want, 1e-6);
    let halves: Vec<u16> = full.iter().map(|&v| to_f16_bits(v)).collect();
    assert_eq!(down(&stream, &half), halves);
}

#[test]
fn the_router_picks_the_reference_s_experts() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(53);
    let (rows, n, scale) = (64, 512, 3.16);
    let mut logits = rng.vec_f32(rows * n, -8.0, 4.0);
    // Rows of few distinct logits, so ties decide; one all equal.
    for v in &mut logits[..8 * n] {
        *v = v.round();
    }
    logits[8 * n..9 * n].fill(0.5);
    // Rows whose best are side by side, and rows of a slope.
    for (r, row) in logits[9 * n..13 * n].chunks_mut(n).enumerate() {
        row[100 * r..][..40].iter_mut().for_each(|v| *v += 12.0);
    }
    for (i, v) in logits[13 * n..15 * n].iter_mut().enumerate() {
        let i = i as f32 / n as f32;
        *v = if i < 1.0 { i } else { 2.0 - i };
    }
    let cases = [
        (10, false, false),
        (10, false, true),
        (10, true, false),
        (1, false, false),
        (16, true, true),
        (32, false, false),
    ];
    for (used, tied, on_logits) in cases {
        let bias = if tied {
            vec![0.0; n]
        } else {
            rng.vec_f32(n, -0.1, 0.1)
        };
        let mut ids = Cuda::alloc_zeros::<i32>(&stream, rows * used).unwrap();
        let mut weights = Cuda::alloc_zeros::<f32>(&stream, rows * used).unwrap();
        let (l, b) = (up(&stream, &logits), up(&stream, &bias));
        k.route(
            &stream,
            &l,
            &b,
            &mut ids,
            &mut weights,
            rows,
            n,
            used,
            scale,
            on_logits,
            None,
        )
        .unwrap();
        let (ids, weights) = (down(&stream, &ids), down(&stream, &weights));
        for r in 0..rows {
            let want = route(&logits[r * n..][..n], &bias, used, scale, on_logits);
            let got: Vec<u32> = ids[r * used..][..used].iter().map(|&i| i as u32).collect();
            assert_eq!(got, want.experts, "row {r}, bias on logits: {on_logits}");
            let e = error(&weights[r * used..][..used], &want.weights);
            assert!(e < 1e-6, "row {r}: {e}");
        }
    }
}

/// One recurrent layer's inputs, over `rows` tokens.
struct Recurrent {
    heads: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    conv: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    gate: Vec<f32>,
    norm: Vec<f32>,
}

/// What a pass of the recurrent layer leaves: the rule's own output, if it
/// is to be had, the norm's, the history and the state.
#[derive(PartialEq)]
struct Left {
    rule: Vec<f32>,
    out: Vec<f32>,
    hist: Vec<f32>,
    state: Vec<f32>,
}

/// A history and a state.
type Carry = (Vec<f32>, Vec<f32>);

impl Recurrent {
    fn new(rng: &mut Xorshift64Star, rows: usize, heads: usize) -> Self {
        let r = DELTA_STEPS;
        Self {
            heads,
            q: rng.vec_f32(rows * heads * DELTA_KEY, -2.0, 2.0),
            k: rng.vec_f32(rows * r * heads * DELTA_KEY, -2.0, 2.0),
            v: rng.vec_f32(rows * r * heads * DELTA_VALUE, -4.0, 4.0),
            alpha: rng.vec_f32(rows * heads, -6.0, 2.0),
            beta: rng.vec_f32(rows * r * heads, -4.0, 4.0),
            conv: rng.vec_f32(heads * DELTA_RECORD * 4, -1.0, 1.0),
            dt: rng.vec_f32(heads, -4.0, 0.0),
            a: rng.vec_f32(heads, -1.0, -0.01),
            gate: rng.vec_f32(rows * heads * DELTA_VALUE, -5.0, 5.0),
            norm: rng.vec_f32(heads * DELTA_VALUE, 0.0, 2.0),
        }
    }

    /// `rows` of the rows from `first` on.
    fn part(&self, first: usize, rows: usize) -> Self {
        let h = self.heads;
        let of = |x: &[f32], width: usize| x[first * width..][..rows * width].to_vec();
        Self {
            heads: h,
            q: of(&self.q, h * DELTA_KEY),
            k: of(&self.k, h * DELTA_STEPS * DELTA_KEY),
            v: of(&self.v, h * DELTA_STEPS * DELTA_VALUE),
            alpha: of(&self.alpha, h),
            beta: of(&self.beta, h * DELTA_STEPS),
            conv: self.conv.clone(),
            dt: self.dt.clone(),
            a: self.a.clone(),
            gate: of(&self.gate, h * DELTA_VALUE),
            norm: self.norm.clone(),
        }
    }

    /// One narrow pass over all the rows, `runs` of them of each sequence,
    /// each from its own history and state: the output, and what each
    /// sequence carries after. What it does after every row but its last is
    /// left in `kept`, a history and a state for each row of the pass.
    fn together(
        &self,
        stream: &Arc<CudaStream>,
        k: &NemoKernels,
        runs: &[usize],
        starts: &[Carry],
        kept: &mut CudaSlice<f32>,
    ) -> (Vec<f32>, Vec<Carry>) {
        let on = |x: &[f32]| up(stream, x);
        let (q, key, v) = (on(&self.q), on(&self.k), on(&self.v));
        let (alpha, beta, gate) = (on(&self.alpha), on(&self.beta), on(&self.gate));
        let (conv, dt, a, norm) = (on(&self.conv), on(&self.dt), on(&self.a), on(&self.norm));
        let mut carried: Vec<_> = starts.iter().map(|(h, s)| (on(h), on(s))).collect();
        let mut of: Vec<DeltaRun<'_>> = carried
            .iter_mut()
            .zip(runs)
            .map(|((hist, state), &rows)| DeltaRun {
                of: DeltaCarried { hist, state },
                rows,
            })
            .collect();
        let mut out = Cuda::alloc_zeros::<f32>(stream, self.gate.len()).unwrap();
        let apart = self.heads * (3 * DELTA_RECORD + DELTA_KEY * DELTA_VALUE);
        let kept = DeltaKept {
            floats: kept,
            at: 0,
            apart,
        };
        k.delta_narrow(
            stream,
            DeltaInputs {
                q: &q,
                k: &key,
                v: &v,
            },
            DeltaRates {
                alpha: &alpha,
                beta: &beta,
            },
            DeltaWeights {
                conv: &conv,
                dt: &dt,
                a: &a,
                decay_min: -4.0,
            },
            DeltaGate {
                gate: &gate,
                norm: &norm,
                eps: 1e-5,
            },
            &mut of,
            Some(kept),
            Some(&mut out),
            None,
            self.heads,
        )
        .unwrap();
        let after = carried
            .iter()
            .map(|(h, s)| (down(stream, h), down(stream, s)));
        (down(stream, &out), after.collect())
    }

    /// The rule's output, the state after it and the convolution's history,
    /// from the state and the history given.
    fn reference(
        &self,
        rows: usize,
        floor: f32,
        hist: &[f32],
        state: &mut [f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let (h, d, v, r) = (self.heads, DELTA_KEY, DELTA_VALUE, DELTA_STEPS);
        let channels = h * DELTA_RECORD;
        let mut x = Vec::new();
        for p in 0..rows {
            x.extend_from_slice(&self.q[p * h * d..][..h * d]);
            x.extend_from_slice(&self.k[p * r * h * d..][..r * h * d]);
            x.extend_from_slice(&self.v[p * r * h * v..][..r * h * v]);
        }
        // The device keeps the history by row, the reference by channel.
        let by_channel: Vec<f32> = (0..3 * channels)
            .map(|i| hist[(i % 3) * channels + i / 3])
            .collect();
        let (mixed, next) = causal_depthwise_conv1d(&x, &self.conv, &by_channel, rows, channels, 4);
        let next = (0..3 * channels)
            .map(|i| next[(i % channels) * 3 + i / channels])
            .collect();
        let mixed: Vec<f32> = mixed.into_iter().map(silu).collect();
        let mut out = vec![0.0; rows * h * v];
        for (head, state) in state.chunks_mut(v * d).enumerate() {
            for p in 0..rows {
                let row = &mixed[p * channels..][..channels];
                let steps = |at: usize, width: usize| -> Vec<f32> {
                    (0..r)
                        .flat_map(|s| row[at + (s * h + head) * width..][..width].to_vec())
                        .collect()
                };
                let mut log_decay =
                    softplus(self.alpha[p * h + head] + self.dt[head]) * self.a[head];
                if floor < 0.0 {
                    log_decay = log_decay.clamp(floor, 0.0);
                }
                let beta: Vec<f32> = (0..r)
                    .map(|s| sigmoid(self.beta[(p * r + s) * h + head]))
                    .collect();
                let read = delta_product(
                    state,
                    DeltaInput {
                        q: &row[head * d..][..d],
                        k: &steps(h * d, d),
                        v: &steps((1 + r) * h * d, v),
                        beta: &beta,
                        log_decay,
                    },
                    1e-6,
                );
                out[(p * h + head) * v..][..v].copy_from_slice(&read);
            }
        }
        (out, next)
    }

    /// What the gated norm makes of the rule's output.
    fn normed(&self, rule: &[f32]) -> Vec<f32> {
        let gated = rule.iter().zip(&self.gate).map(|(x, g)| x * silu(*g));
        let gated: Vec<f32> = gated.collect();
        let norm = self.norm.chunks(DELTA_VALUE).cycle();
        let heads = gated.chunks(DELTA_VALUE).zip(norm);
        heads.flat_map(|(x, w)| rms_norm(x, w, 1e-5)).collect()
    }

    /// The same on the device, `passes` rows at a time, in the launches of a
    /// wide pass or the one of a narrow pass.
    fn device(
        &self,
        device: &Device,
        passes: (&[usize], bool),
        floor: f32,
        hist: &[f32],
        state: &[f32],
    ) -> Left {
        self.device_keeping(device, passes, floor, hist, state, None)
    }

    /// [`Self::device`] of one narrow pass that leaves what is carried after
    /// each row in `kept`, a history and a state a row.
    fn device_keeping(
        &self,
        (stream, k): &Device,
        (passes, narrow): (&[usize], bool),
        floor: f32,
        hist: &[f32],
        state: &[f32],
        mut kept: Option<&mut CudaSlice<f32>>,
    ) -> Left {
        let h = self.heads;
        let (conv, dt, a) = (
            up(stream, &self.conv),
            up(stream, &self.dt),
            up(stream, &self.a),
        );
        let w = DeltaWeights {
            conv: &conv,
            dt: &dt,
            a: &a,
            decay_min: floor,
        };
        let (mut hist, mut state) = (up(stream, hist), up(stream, state));
        let norm = up(stream, &self.norm);
        let (mut rule, mut normed) = (Vec::new(), Vec::new());
        let mut first = 0;
        for &rows in passes {
            let part = |x: &[f32], width: usize| up(stream, &x[first * width..][..rows * width]);
            let (q, key, v) = (
                part(&self.q, h * DELTA_KEY),
                part(&self.k, h * DELTA_STEPS * DELTA_KEY),
                part(&self.v, h * DELTA_STEPS * DELTA_VALUE),
            );
            let x = DeltaInputs {
                q: &q,
                k: &key,
                v: &v,
            };
            let n = h * DELTA_VALUE;
            let (alpha, beta) = (part(&self.alpha, h), part(&self.beta, h * DELTA_STEPS));
            let gate = part(&self.gate, n);
            let rates = DeltaRates {
                alpha: &alpha,
                beta: &beta,
            };
            let g = DeltaGate {
                gate: &gate,
                norm: &norm,
                eps: 1e-5,
            };
            let of = DeltaCarried {
                hist: &mut hist,
                state: &mut state,
            };
            let mut out = Cuda::alloc_zeros::<f32>(stream, rows * n).unwrap();
            let mut planes = Act22::new(stream, rows * n).unwrap();
            let (o, to) = (Some(&mut out), Some(&mut planes));
            if narrow {
                let kept = kept.as_deref_mut().map(|floats| DeltaKept {
                    floats,
                    at: 0,
                    apart: 3 * h * DELTA_RECORD + n * DELTA_KEY,
                });
                let runs = &mut [DeltaRun { of, rows }];
                k.delta_narrow(stream, x, rates, w, g, runs, kept, o, to, h)
                    .unwrap();
            } else {
                let mixed = NemoKernels::delta_workspace(rows, h).unwrap();
                let mut mixed = Cuda::alloc_zeros::<f32>(stream, mixed).unwrap();
                let mut read = Cuda::alloc_zeros::<f32>(stream, rows * n).unwrap();
                k.delta(stream, x, rates, w, of, &mut mixed, &mut read, rows, h)
                    .unwrap();
                k.gated_norm(stream, &read, g, None, o, to, rows, h)
                    .unwrap();
                rule.extend(down(stream, &read));
            }
            let mut alone = Act22::new(stream, rows * n).unwrap();
            k.quantize(stream, &out, &mut alone, rows, n).unwrap();
            let host = |p: &Act22| p.download(stream, rows * n).unwrap();
            assert!(host(&planes) == host(&alone), "the planes of the output");
            normed.extend(down(stream, &out));
            first += rows;
        }
        Left {
            rule,
            out: normed,
            hist: down(stream, &hist),
            state: down(stream, &state),
        }
    }
}

/// A narrow pass is the reference in fp32, and the same bits however the
/// rows are cut.
#[test]
fn a_narrow_recurrent_pass_matches_and_resumes_another() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(54);
    for (rows, heads, floor) in [(1, 24, 0.0), (2, 3, -0.05), (65, 24, 0.0)] {
        let x = Recurrent::new(&mut rng, rows, heads);
        let hist = rng.vec_f32(3 * heads * DELTA_RECORD, -2.0, 2.0);
        let start = rng.vec_f32(heads * DELTA_KEY * DELTA_VALUE, -1.0, 1.0);
        let mut state = start.clone();
        let (rule, next) = x.reference(rows, floor, &hist, &mut state);
        let whole = x.device(&device, (&[rows], true), floor, &hist, &start);
        check("delta output", &whole.out, &x.normed(&rule), 3e-6);
        assert_eq!(whole.hist, next, "the history is the inputs' own bits");
        check("delta state", &whole.state, &state, 3e-6);
        if rows == 65 {
            // Down to passes shorter than the convolution.
            let few = &[1, 4, 1, 3, 2, 30, 24];
            let parts = x.device(&device, (few, true), floor, &hist, &start);
            assert!(parts == whole, "a pass did not resume another");
        }
    }
}

/// How far a wide pass's output and state may be from the reference, of its
/// largest value and in direction: its products' operands are rounded to
/// binary16, once each. The cases here of 4,000 rows are as near as those of
/// 150.
const WIDE: (f32, f64) = (1.5e-3, 5e-7);
/// And the state after a pass with one key at every step. A chunk's 48
/// corrections are then all of one number for a column, and mostly undo each
/// other, so that what is rounded of each is more of what is left. Over eight
/// draws each of 16 to 4,000 rows it was 4.4e-3 and 3.6e-6 at most, and no
/// more for more rows.
const ONE_KEY: (f32, f64) = (6e-3, 5e-6);

/// What a wide pass left against the reference's.
fn check_near(name: &str, got: &[f32], want: &[f32], within: (f32, f64)) {
    let (far, turned) = (error(got, want), turned(got, want));
    println!("{name}: {far:.2e}, 1 - cos {turned:.2e}");
    assert!(far < within.0 && turned < within.1, "{name}");
}

impl Recurrent {
    /// Wide passes of `passes` rows, one after another, against the
    /// reference, from a history and a state of its own making.
    fn check_wide(&self, device: &Device, rng: &mut Xorshift64Star, passes: &[usize], floor: f32) {
        let start = rng.vec_f32(self.heads * DELTA_KEY * DELTA_VALUE, -1.0, 1.0);
        self.check_wide_from(device, rng, passes, floor, &start, WIDE);
    }

    /// The same from the state `start`, to one that is within `held` of the
    /// reference's; and what the passes leave.
    fn check_wide_from(
        &self,
        device: &Device,
        rng: &mut Xorshift64Star,
        passes: &[usize],
        floor: f32,
        start: &[f32],
        held: (f32, f64),
    ) -> Left {
        let (rows, heads) = (passes.iter().sum(), self.heads);
        let hist = rng.vec_f32(3 * heads * DELTA_RECORD, -2.0, 2.0);
        let mut state = start.to_vec();
        let (rule, next) = self.reference(rows, floor, &hist, &mut state);
        let got = self.device(device, (passes, false), floor, &hist, start);
        assert_eq!(got.hist, next, "the history is the inputs' own bits");
        let of = format!("{passes:?} rows of {heads} heads");
        check_near(&format!("{of}, output"), &got.rule, &rule, WIDE);
        check_near(&format!("{of}, state"), &got.state, &state, held);
        // The norm is fp32, of whatever the rule left it.
        check("its norm", &got.out, &self.normed(&got.rule), 3e-6);
        got
    }

    /// The keys as they are projected, with nothing of the rows before.
    fn keys_as_given(&mut self) {
        let keys = self.heads * DELTA_KEY * 4..self.heads * DELTA_KEY * (1 + DELTA_STEPS) * 4;
        for taps in self.conv[keys].chunks_mut(4) {
            taps.copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        }
    }
}

#[test]
fn a_wide_recurrent_pass_matches_and_resumes_another() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(58);
    // Within a chunk of sixteen, at its ends, and past them.
    let cases: [(&[usize], usize, f32); 10] = [
        (&[1], 24, 0.0),
        (&[7], 3, -0.05),
        (&[8], 12, 0.0),
        (&[16], 24, 0.0),
        (&[17], 5, 0.0),
        (&[65], 24, 0.0),
        (&[7, 16, 33, 9], 12, 0.0),
        (&[2048], 12, 0.0),
        (&[1000, 41, 1007], 24, -0.05),
        (&[4000], 4, 0.0),
    ];
    for (passes, heads, floor) in cases {
        let x = Recurrent::new(&mut rng, passes.iter().sum(), heads);
        x.check_wide(&device, &mut rng, passes, floor);
    }
}

/// A prompt and the steps behind it, and a prompt behind those: a pass of
/// either kind takes up what one of the other left.
#[test]
fn passes_of_both_widths_resume_each_other() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(60);
    for (passes, heads) in [([40, 4, 23], 24), ([16, 1, 16], 12), ([129, 6, 7], 12)] {
        let x = Recurrent::new(&mut rng, passes.iter().sum(), heads);
        let mut hist = rng.vec_f32(3 * heads * DELTA_RECORD, -2.0, 2.0);
        let mut state = rng.vec_f32(heads * DELTA_KEY * DELTA_VALUE, -1.0, 1.0);
        let (first_hist, mut want) = (hist.clone(), state.clone());
        let mut first = 0;
        for (rows, narrow) in passes.into_iter().zip([false, true, false]) {
            let own = x.part(first, rows);
            let mut after = state.clone();
            let (rule, next) = own.reference(rows, 0.0, &hist, &mut after);
            let got = own.device(&device, (&[rows], narrow), 0.0, &hist, &state);
            assert_eq!(got.hist, next, "the history is the inputs' own bits");
            println!("{rows} rows, narrow: {narrow}, of {passes:?}");
            if narrow {
                check("output", &got.out, &own.normed(&rule), 3e-6);
                check("state", &got.state, &after, 3e-6);
            } else {
                check_near("output", &got.rule, &rule, WIDE);
                check_near("state", &got.state, &after, WIDE);
                check("its norm", &got.out, &own.normed(&got.rule), 3e-6);
            }
            (hist, state) = (got.hist, got.state);
            first += rows;
        }
        // And from end to end.
        let (_, next) = x.reference(first, 0.0, &first_hist, &mut want);
        assert_eq!(hist, next);
        check_near("state after all", &state, &want, WIDE);
    }
}

/// Inputs at the ends of what a head may be given.
#[test]
fn a_wide_recurrent_pass_holds_at_the_edges() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(59);
    let (rows, heads) = (150, 4);
    let every = |x: &mut [f32], width: usize, nth: usize, to: f32| {
        for row in x.chunks_mut(width).skip(3).step_by(nth) {
            row.fill(to);
        }
    };
    let fresh = |rng: &mut Xorshift64Star| Recurrent::new(rng, rows, heads);
    println!("a state that is forgotten at once, now and then, and one that is not at all");
    let mut x = fresh(&mut rng);
    every(&mut x.alpha, heads, 5, 6e4);
    x.check_wide(&device, &mut rng, &[rows], 0.0);
    x.alpha.fill(-80.0);
    x.check_wide(&device, &mut rng, &[rows], 0.0);
    println!("rates of one, of next to nothing and of nothing");
    let mut x = fresh(&mut rng);
    x.beta.fill(40.0);
    x.check_wide(&device, &mut rng, &[rows], 0.0);
    every(&mut x.beta, heads, 2, -40.0);
    x.check_wide(&device, &mut rng, &[rows], 0.0);
    assert_eq!(sigmoid(-200.0), 0.0);
    every(&mut x.beta, heads, 2, -200.0);
    x.check_wide(&device, &mut rng, &[rows], 0.0);
    x.beta.fill(-200.0);
    x.check_wide(&device, &mut rng, &[rows], 0.0);
    println!("one key at every step of every token, at rates of any size and of one");
    let width = heads * DELTA_KEY;
    for rows in [rows, 4000] {
        let mut x = Recurrent::new(&mut rng, rows, heads);
        x.keys_as_given();
        let first = x.k[..width].to_vec();
        for step in x.k.chunks_mut(width) {
            step.copy_from_slice(&first);
        }
        let start = rng.vec_f32(width * DELTA_VALUE, -1.0, 1.0);
        x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, ONE_KEY);
        x.beta.fill(40.0);
        x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, ONE_KEY);
    }
    println!("no key at all, and none now and then");
    let mut x = fresh(&mut rng);
    x.keys_as_given();
    every(&mut x.k, width, 2, 0.0);
    x.check_wide(&device, &mut rng, &[rows], 0.0);
    x.k.fill(0.0);
    x.check_wide(&device, &mut rng, &[rows], 0.0);
}

/// Values and a state that binary16 holds, whose difference it does not: a
/// value of 40,000 where the state has -40,000. The correction, 40,000 at the
/// rate one half, is finite, and so must everything be that shares a product
/// with it.
#[test]
fn a_difference_past_binary16_is_a_finite_correction() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(61);
    let (heads, large) = (3, 40_000.0f32);
    for rows in [1, 8, 9, 16, 40] {
        let mut x = Recurrent::new(&mut rng, rows, heads);
        // Values, too, as they are projected.
        x.keys_as_given();
        let values = heads * DELTA_KEY * (1 + DELTA_STEPS) * 4..;
        for taps in x.conv[values].chunks_mut(4) {
            taps.copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        }
        // No decay and rates of one half, along the first coordinate alone.
        x.alpha.fill(-200.0);
        x.beta.fill(0.0);
        for key in x.k.chunks_mut(DELTA_KEY) {
            key.fill(0.0);
            key[0] = 1_000.0;
        }
        // One head's column 5 has the difference, all else is as it was.
        let (head, column) = (1, 5);
        for step in x.v.chunks_mut(heads * DELTA_VALUE) {
            step[head * DELTA_VALUE + column] = large;
        }
        let mut start = rng.vec_f32(heads * DELTA_KEY * DELTA_VALUE, -1.0, 1.0);
        let row = (head * DELTA_VALUE + column) * DELTA_KEY;
        start[row] = -large;
        println!("{rows} rows with a difference of {}", 2.0 * large);
        let got = x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, WIDE);
        // Three corrections toward the value halve what is left of it.
        let left = 2.0 * large * 0.5f32.powi((rows * DELTA_STEPS).min(100) as i32);
        let off = (got.state[row] - (large - left)).abs() / large;
        assert!(off < WIDE.0, "the state is {} at it", got.state[row]);
        // What shares a tile with the column has its own size's precision.
        let hist = vec![0.0; 3 * heads * DELTA_RECORD];
        let mut state = start.clone();
        let (rule, _) = x.reference(rows, 0.0, &hist, &mut state);
        let got = x.device(&device, (&[rows], false), 0.0, &hist, &start);
        let others = |x: &[f32], wide: usize| -> Vec<f32> {
            let columns = x.chunks(wide).enumerate();
            let others = columns.filter(|(i, _)| i % (heads * DELTA_VALUE) != row / DELTA_KEY);
            others.flat_map(|(_, c)| c.to_vec()).collect()
        };
        check_near(
            "the others' output",
            &others(&got.rule, 1),
            &others(&rule, 1),
            WIDE,
        );
        let states = [&got.state, &state].map(|s| others(s, DELTA_KEY));
        check_near("the others' state", &states[0], &states[1], WIDE);
    }
}

/// Values and states of any size, for which binary16 alone is no measure.
#[test]
fn a_wide_recurrent_pass_holds_at_any_size() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(62);
    let (rows, heads) = (100, 3);
    let state = heads * DELTA_KEY * DELTA_VALUE;
    let sizes = [
        (1.0, 1e-6),
        (1e-6, 1.0),
        (1e-6, 1e-6),
        (7e4, 1.0),
        (1.0, 7e4),
    ];
    let more = [
        (6e4, 6e4),
        (1e6, 1e6),
        (1e15, 1.0),
        (1e15, 1e15),
        (1e30, 1e30),
        (1e-30, 1e-30),
    ];
    for (values, held) in sizes.into_iter().chain(more) {
        println!("values of {values:e}, a state of {held:e}");
        let mut x = Recurrent::new(&mut rng, rows, heads);
        x.v.iter_mut().for_each(|v| *v *= values);
        let start = rng.vec_f32(state, -held, held);
        x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, WIDE);
        x.check_wide_from(&device, &mut rng, &[rows - 33, 33], 0.0, &start, WIDE);
    }
}

impl Recurrent {
    /// The log of a row's decay, one for all heads, none of them above zero.
    fn decays(&mut self, log: impl Fn(usize) -> f32) {
        self.dt.fill(0.0);
        self.a.fill(-1.0);
        for (row, alpha) in self.alpha.chunks_mut(self.heads).enumerate() {
            // `softplus` of a large number is that number, and of -200 zero.
            let log = log(row);
            assert!(log == 0.0 || log < -20.0);
            alpha.fill(if log == 0.0 { -200.0 } else { -log });
        }
    }

    /// One head of which every step has the same unit key, every query is that
    /// key and every value one, and the convolution gives them as they are.
    /// All rates are zero, and nothing is forgotten after the first row, where
    /// everything is.
    fn along_one_key(rng: &mut Xorshift64Star, rows: usize) -> Self {
        let mut x = Self::new(rng, rows, 1);
        for taps in x.conv.chunks_mut(4) {
            taps.copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        }
        x.decays(|row| if row == 0 { -6e4 } else { 0.0 });
        x.v.fill(1.0);
        x.beta.fill(-200.0);
        for key in x.k.chunks_mut(DELTA_KEY).chain(x.q.chunks_mut(DELTA_KEY)) {
            key.fill(0.0);
            key[0] = 1_000.0;
        }
        x
    }

    /// The step `of` the row `at` goes to `value` at the rate that `beta` is
    /// of.
    fn step(&mut self, (at, of): (usize, usize), value: f32, beta: f32) {
        let step = at * DELTA_STEPS + of;
        self.v[step * DELTA_VALUE..][..DELTA_VALUE].fill(value);
        self.beta[step] = beta;
    }
}

/// One half of `silu(1)`: where a step from nothing toward a value of one
/// leaves the state, at the rate one half.
const HALF_WAY: f32 = 0.365_529_3;

/// Every column of the one head's state: `want` along the key, and nothing
/// elsewhere.
fn check_along_the_key(state: &[f32], want: f32) {
    for column in state.chunks(DELTA_KEY) {
        let off = (column[0] / want - 1.0).abs();
        assert!(off < WIDE.0, "{} and not {want}", column[0]);
        assert!(column[1..].iter().all(|&s| s == 0.0));
    }
}

/// A state of ten million, forgotten at once, and one step toward small
/// values behind it, along a unit key: the state is that step's, whatever it
/// was before and wherever in a chunk the step is.
#[test]
fn a_step_behind_a_forgotten_state_is_its_own() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(64);
    let rows = 32;
    for at in [0, 1, 9, 15, 16, 31] {
        let mut x = Recurrent::along_one_key(&mut rng, rows);
        x.step((at, 0), 1.0, 0.0);
        let start = vec![1e7; DELTA_KEY * DELTA_VALUE];
        println!("a step at row {at}");
        let got = x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, WIDE);
        check_along_the_key(&got.state, HALF_WAY);
    }
}

/// A value that no step goes to is not there, however large it is: it hides
/// neither a small state nor what was forgotten before it.
#[test]
fn a_value_at_a_rate_of_nothing_is_not_there() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(68);
    let rows = 32;
    for large in [1e15f32, 1e30, 3e38] {
        for (at, other) in [(8, 15), (8, 8), (15, 0), (0, 1), (17, 31), (24, 3)] {
            for start in [large, 0.0, 1.0] {
                println!("a step at row {at} from {start:e}, and {large:e} at row {other}");
                let mut x = Recurrent::along_one_key(&mut rng, rows);
                // It is forgotten where the step is.
                x.decays(|row| if row == at { -6e4 } else { 0.0 });
                x.step((other, 2), large, -200.0);
                x.step((at, 0), 1.0, 0.0);
                let start = vec![start.min(1e30); DELTA_KEY * DELTA_VALUE];
                let got = x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, WIDE);
                check_along_the_key(&got.state, HALF_WAY);
                let behind = &got.rule[at * DELTA_VALUE..];
                let want = HALF_WAY / (DELTA_KEY as f32).sqrt();
                assert!(behind.iter().all(|o| (o / want - 1.0).abs() < WIDE.0));
            }
        }
    }
}

/// A large value that next to nothing is taken of: what is, and the small step
/// beside it, are both there.
#[test]
fn a_large_value_at_a_rate_of_next_to_nothing_hides_none_beside_it() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(69);
    let rows = 32;
    for (large, beta) in [
        (1e15f32, -45.0f32),
        (1e30, -80.0),
        (1e30, -69.0),
        (1e6, -14.0),
        (1e4, -9.5),
        (2e3, -7.0),
    ] {
        for (at, other) in [(8, 15), (8, 8), (9, 1), (15, 0), (17, 31)] {
            println!("{large:e} at the rate of {beta} at row {other}, and a step at row {at}");
            let mut x = Recurrent::along_one_key(&mut rng, rows);
            x.step((other, 2), large, beta);
            x.step((at, 0), 1.0, 0.0);
            let start = vec![large; DELTA_KEY * DELTA_VALUE];
            let got = x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, WIDE);
            let taken = silu(large) * sigmoid(beta);
            let want = if other < at {
                taken + (silu(1.0) - taken) * 0.5
            } else {
                HALF_WAY + (silu(large) - HALF_WAY) * sigmoid(beta)
            };
            check_along_the_key(&got.state, want);
        }
    }
}

/// What the queries read before a large value comes is as exact as if it did
/// not, and so is what they read between two of them.
#[test]
fn what_is_read_before_a_large_value_does_not_know_of_it() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(70);
    let rows = 32;
    for large in [1e5f32, 1e7, 1e10, 1e15, 1e30] {
        for (at, other) in [(8, 15), (8, 9), (1, 7), (0, 8), (16, 24)] {
            for start in [0.0, large] {
                println!("a step at row {at} from {start:e}, and one to {large:e} at row {other}");
                let mut x = Recurrent::along_one_key(&mut rng, rows);
                x.step((at, 0), 1.0, 0.0);
                x.step((other, 0), large, 0.0);
                let start = vec![start; DELTA_KEY * DELTA_VALUE];
                let got = x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, WIDE);
                let between = &got.rule[at * DELTA_VALUE..other * DELTA_VALUE];
                let want = HALF_WAY / (DELTA_KEY as f32).sqrt();
                let off = between.iter().map(|o| (o / want - 1.0).abs());
                let off = off.fold(0.0, f32::max);
                assert!(off < WIDE.0, "{off:.2e} off between them");
            }
        }
    }
}

/// Values, rates, decays and keys of any size beside each other: what is read at
/// a token, and the state after them all, is as exact as the largest that the
/// state can be there asks, whatever else shares a chunk with it.
#[test]
fn tokens_of_any_size_are_each_exact_for_their_own() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(72);
    let (rows, heads) = (64, 4);
    let n = heads * DELTA_VALUE;
    // By how many powers of ten values and decays differ, how low rates go, and
    // down to what keys are as projected, if not all of an ordinary size.
    for (sizes, falls, low, short) in [
        (0.0, 1.0, -4.0f32, 0.0f32),
        (1.0, 1.0, -8.0, 0.0),
        (2.0, 0.5, -8.0, 0.0),
        (3.0, 1.0, -12.0, 0.0),
        (4.0, 1.5, -16.0, 0.0),
        (8.0, 2.0, -40.0, 0.0),
        (0.0, 1.0, -4.0, -6.0),
        (4.0, 1.5, -16.0, -6.0),
        (8.0, 2.0, -40.0, -6.0),
    ] {
        let mut most = (0.0f32, 0.0f32);
        for _ in 0..12 {
            let mut x = Recurrent::new(&mut rng, rows, heads);
            for taps in x.conv.chunks_mut(4) {
                taps.copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
            }
            x.dt.fill(0.0);
            x.a.fill(-1.0);
            for step in x.v.chunks_mut(DELTA_VALUE) {
                let size = 10f32.powf(rng.vec_f32(1, -sizes, sizes)[0]);
                step.iter_mut().for_each(|v| *v = v.abs() * size);
            }
            x.beta = rng.vec_f32(rows * DELTA_STEPS * heads, low, 4.0);
            // Of short keys one in four is none at all.
            let lengths: Vec<f32> = (0..rows * DELTA_STEPS * heads)
                .map(|_| match rng.vec_f32(2, 0.0, 1.0)[..] {
                    _ if short == 0.0 => 1.0,
                    [none, _] if none < 0.25 => 0.0,
                    [_, size] => 10f32.powf(size * short),
                    _ => unreachable!(),
                })
                .collect();
            for (key, by) in x.k.chunks_mut(DELTA_KEY).zip(&lengths) {
                key.iter_mut().for_each(|k| *k *= by);
            }
            // A decay in four is a great one.
            let great = rng.vec_f32(rows * heads, -3.0, 1.0);
            let log = rng.vec_f32(rows * heads, 0.0, 10f32.powf(falls));
            let small = rng.vec_f32(rows * heads, -12.0, -3.0);
            for (i, alpha) in x.alpha.iter_mut().enumerate() {
                *alpha = if great[i] > 0.0 { log[i] } else { small[i] };
            }
            let size = 10f32.powf(rng.vec_f32(1, -sizes, sizes)[0]);
            let start = rng.vec_f32(n * DELTA_KEY, -size, size);
            let hist = vec![0.0; 3 * heads * DELTA_RECORD];
            let mut state = start.clone();
            let (rule, _) = x.reference(rows, 0.0, &hist, &mut state);
            let got = x.device(&device, (&[rows], false), 0.0, &hist, &start);
            // `f32::max` below passes over what is no number.
            assert!(got.rule.iter().all(|v| v.is_finite()), "the output");
            assert!(got.state.iter().all(|v| v.is_finite()), "the state");
            for head in 0..heads {
                // The state's largest column, and what steps give of a value.
                let columns = start[head * DELTA_VALUE * DELTA_KEY..].chunks(DELTA_KEY);
                let norm = |c: &[f32]| c.iter().map(|s| s * s).sum::<f32>().sqrt();
                let mut can_be = columns.take(DELTA_VALUE).map(norm).fold(0.0, f32::max);
                let far = |got: &[f32], want: &[f32]| {
                    let both = got.iter().zip(want);
                    both.map(|(g, w)| (g - w).abs()).fold(0.0, f32::max)
                };
                for row in 0..rows {
                    can_be *= (-softplus(x.alpha[row * heads + head])).exp();
                    for step in 0..DELTA_STEPS {
                        let at = (row * DELTA_STEPS + step) * heads + head;
                        let values = x.v[at * DELTA_VALUE..][..DELTA_VALUE].iter();
                        let value = values.map(|&v| silu(v)).fold(0.0, f32::max);
                        let key = x.k[at * DELTA_KEY..][..DELTA_KEY].iter();
                        let square: f32 = key.map(|&k| silu(k) * silu(k)).sum();
                        let length = (square / (square + 1e-6)).sqrt();
                        can_be = can_be.max(value * sigmoid(x.beta[at]) * length);
                    }
                    let of = (row * heads + head) * DELTA_VALUE..;
                    let of = |x: &[f32]| x[of.clone()][..DELTA_VALUE].to_vec();
                    let off = far(&of(&got.rule), &of(&rule)) * (DELTA_KEY as f32).sqrt();
                    most.0 = most.0.max(off / can_be);
                }
                let of = head * DELTA_VALUE * DELTA_KEY..;
                let of = |x: &[f32]| x[of.clone()][..DELTA_VALUE * DELTA_KEY].to_vec();
                most.1 = most.1.max(far(&of(&got.state), &of(&state)) / can_be);
            }
        }
        let (read, held) = most;
        println!(
            "values of 1e{sizes} to 1e-{sizes}, keys to 1e{short}: {read:.1e} off a token, \
             {held:.1e} the state"
        );
        assert!(read < 1e-3 && held < 1e-3, "{read:.1e} and {held:.1e}");
    }
}

/// Steps at a rate that binary16 has as nothing, 2.8e-8, behind one at a rate
/// of 1e-3: that one leaves a state far smaller than the root of its rate says
/// it may be at most, beside which the others are not nothing.
#[test]
fn a_small_step_s_state_is_not_taken_for_a_larger_one() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(73);
    let rows = 32;
    let mut x = Recurrent::along_one_key(&mut rng, rows);
    x.step((0, 0), 1_000.0, -6.9);
    for row in rows / 2..rows {
        for of in 0..DELTA_STEPS {
            x.step((row, of), 16_000.0, -17.4);
        }
    }
    let start = vec![0.0; DELTA_KEY * DELTA_VALUE];
    for passes in [&[rows][..], &[rows / 2, rows / 2]] {
        let got = x.check_wide_from(&device, &mut rng, passes, 0.0, &start, WIDE);
        check_along_the_key(&got.state, 1.028_08);
    }
}

/// Steps of one small rate at every token of a pass: whatever is rounded of
/// them is rounded the same way in every chunk, and must not add up to more of
/// what they give than it is of one. By themselves, and beside steps of an
/// ordinary size along another key, for which alone no chunk would be walked.
#[test]
fn what_is_rounded_of_a_small_rate_does_not_add_up() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(74);
    let rows = 2048;
    let betas = [
        -20.0f32, -17.4, -17.1, -16.5, -14.0, -11.0, -9.8, -9.6, -8.6, -7.0,
    ];
    for (beside, beta) in [false, true]
        .into_iter()
        .flat_map(|b| betas.map(|r| (b, r)))
    {
        let mut x = Recurrent::along_one_key(&mut rng, rows);
        x.step((0, 0), 1_000.0, -6.9);
        for row in 1..rows {
            for of in 0..DELTA_STEPS {
                x.step((row, of), 127.0, beta);
            }
            if beside {
                x.step((row, 1), 1.0, 0.0);
                let key = &mut x.k[(row * DELTA_STEPS + 1) * DELTA_KEY..][..DELTA_KEY];
                key[0] = 0.0;
                key[1] = 1_000.0;
            }
        }
        println!(
            "{rows} rows at the rate {:.2e}, others beside: {beside}",
            sigmoid(beta)
        );
        let start = vec![0.0; DELTA_KEY * DELTA_VALUE];
        let got = x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, WIDE);
        let first = f64::from(silu(1_000.0) * sigmoid(-6.9));
        let steps = (rows - 1) * (DELTA_STEPS - usize::from(beside));
        let left = (1.0 - f64::from(sigmoid(beta))).powi(steps as i32);
        let want = 127.0 + (first - 127.0) * left;
        for column in got.state.chunks(DELTA_KEY) {
            let off = |got: f32, want: f64| (f64::from(got) / want - 1.0).abs();
            assert!(
                off(column[0], want) < f64::from(WIDE.0),
                "{} and not {want}",
                column[0]
            );
            let other = f64::from(silu(1.0));
            assert!(
                !beside || off(column[1], other) < f64::from(WIDE.0),
                "{}",
                column[1]
            );
            let rest = 1 + usize::from(beside);
            assert!(column[rest..].iter().all(|&s| s == 0.0));
        }
    }
}

/// A bound of the state that has grown past it takes no chunk for one that it
/// is not. Every chunk here has a step that gives the state 0.3 of a far larger
/// value, each time one that would just be near enough to what the bound has
/// come to if it were the state; and then there are steps of an ordinary size.
#[test]
fn a_bound_past_the_state_does_not_grow_from_itself() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(75);
    let steps = [
        (1.0e+03f32, -6.9f32),
        (3.1e+08, -20.8),
        (8.2e+13, -33.2),
        (2.2e+19, -45.7),
        (5.6e+24, -58.2),
        (1.5e+30, -70.7),
        (1.0, -3.0),
        (3.0, -2.0),
    ];
    let rows = 16 * steps.len();
    for each in [0, 7, 15] {
        let mut x = Recurrent::along_one_key(&mut rng, rows);
        let mut want = 0.0f64;
        for (chunk, (value, beta)) in steps.into_iter().enumerate() {
            x.step((chunk * 16 + each, 1), value, beta);
            want += (f64::from(silu(value)) - want) * f64::from(sigmoid(beta));
        }
        println!("at row {each} of every chunk, to {want:.4}");
        let start = vec![1.0; DELTA_KEY * DELTA_VALUE];
        let got = x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, WIDE);
        check_along_the_key(&got.state, want as f32);
    }
}

/// Chunks that are all just near enough to be taken at once, with a large value
/// at a small rate beside an ordinary step at every token. They take the bound
/// of a state of one to 30,000 within a pass, and nothing of its bits.
#[test]
fn a_bound_far_past_the_state_takes_no_bits_of_it() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(76);
    let rows = 2048;
    for (large, beta) in [(4e5f32, -13.8f32), (1e5, -12.4), (3e6, -18.5)] {
        let mut x = Recurrent::along_one_key(&mut rng, rows);
        for row in 0..rows {
            x.step((row, 0), 1.0, 0.0);
            x.step((row, 1), large, beta);
        }
        println!("{large:e} at the rate {:.1e} at every token", sigmoid(beta));
        let start = vec![0.0; DELTA_KEY * DELTA_VALUE];
        x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, WIDE);
        // And for keys of any direction.
        let any = Recurrent::new(&mut rng, rows, 1);
        (x.q, x.k) = (any.q, any.k);
        x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, WIDE);
    }
}

/// A step gives the state no more than its key is long. One to a large value
/// along no key at all, along one that binary16 has as none and along a very
/// short one, before a step whose value is far larger and whose rate next to
/// nothing: that one leaves 0.91, whatever the other seems to have given.
#[test]
fn a_step_along_a_short_key_hides_none_beside_it() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(77);
    let rows = 16;
    let (first, second) = (2f32.powi(27), 2f32.powi(72));
    for at in [0, 5, 15] {
        for short in [0.0f32, 1e-14, 1e-7] {
            let mut x = Recurrent::along_one_key(&mut rng, rows);
            x.step((at, 0), first, 40.0);
            x.step((at, 1), second, -50.0);
            // Along the second coordinate, so that the two do not meet.
            let key = &mut x.k[at * DELTA_STEPS * DELTA_KEY..][..DELTA_KEY];
            (key[0], key[1]) = (0.0, short);
            println!("at row {at}, a key of {short:e}");
            let start = vec![0.0; DELTA_KEY * DELTA_VALUE];
            let got = x.check_wide_from(&device, &mut rng, &[rows], 0.0, &start, WIDE);
            let want = silu(second) * sigmoid(-50.0);
            assert!((want - 0.910_826).abs() < 1e-5);
            let far = |got: f32, want: f32| (got / want - 1.0).abs();
            for column in got.state.chunks(DELTA_KEY) {
                assert!(
                    far(column[0], want) < WIDE.0,
                    "{} and not {want}",
                    column[0]
                );
            }
            let read = want / (DELTA_KEY as f32).sqrt();
            for &o in &got.rule[at * DELTA_VALUE..] {
                assert!(far(o, read) < WIDE.0, "{o} read and not {read}");
            }
        }
    }
}

/// Many small steps along one key add up to more than any of them gives: the
/// state they leave is within what the kernel takes it to be at most.
#[test]
fn small_steps_along_one_key_add_up() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(71);
    let rows = 48;
    for beta in [-2.0f32, -4.6, -6.0, -6.9, -9.0, -12.0] {
        println!("steps at the rate {:.1e}", sigmoid(beta));
        let mut x = Recurrent::along_one_key(&mut rng, rows);
        x.beta.fill(beta);
        let got = x.check_wide_from(
            &device,
            &mut rng,
            &[rows],
            0.0,
            &vec![0.0; DELTA_KEY * DELTA_VALUE],
            ONE_KEY,
        );
        let left = (1.0 - f64::from(sigmoid(beta))).powi((rows * DELTA_STEPS) as i32);
        let want = f64::from(silu(1.0)) * (1.0 - left);
        for column in got.state.chunks(DELTA_KEY) {
            let off = (f64::from(column[0]) / want - 1.0).abs();
            assert!(off < f64::from(ONE_KEY.0), "{} and not {want}", column[0]);
        }
    }
}

/// States and values that a great decay divides from others of another size:
/// what is behind it is as exact as if nothing else had been.
#[test]
fn what_is_forgotten_leaves_no_error_behind() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(65);
    let (rows, heads) = (40, 2);
    let n = heads * DELTA_VALUE;
    // Of a chunk the first row, the ends of its halves and some between.
    let places = [0, 3, 7, 8, 14, 15, 16, 21];
    for (size, log) in [
        (1e7, -6e4),
        (1e7, -25.0),
        (1e15, -40.0),
        (1e15, -6e4),
        (1e30, -80.0),
    ]
    .into_iter()
    .chain([(1e30, -6e4), (1e4, -30.0)])
    {
        for at in places {
            println!("{size:e} before row {at}, and a decay of e^{log}");
            let mut x = Recurrent::new(&mut rng, rows, heads);
            x.decays(|row| if row == at { log } else { 0.0 });
            // The values before it are of the state's size, every other time.
            if at % 2 == 1 {
                let before = at * DELTA_STEPS * n;
                x.v[..before].iter_mut().for_each(|v| *v *= size);
            }
            // The convolution reads none of the rows before.
            for taps in x.conv.chunks_mut(4) {
                taps[..3].fill(0.0);
            }
            let start = rng.vec_f32(n * DELTA_KEY, -size, size);
            let hist = vec![0.0; 3 * heads * DELTA_RECORD];
            let mut state = start.clone();
            let (rule, _) = x.reference(rows, 0.0, &hist, &mut state);
            let got = x.device(&device, (&[rows], false), 0.0, &hist, &start);
            check_near("output", &got.rule, &rule, WIDE);
            check_near("state", &got.state, &state, WIDE);
            let behind = at * n..;
            check_near("behind it", &got.rule[behind.clone()], &rule[behind], WIDE);
        }
    }
}

/// A state that doubles with every token, past all that binary16 holds, is
/// finite and the reference's where no step takes back what has grown. The
/// model has no decay above one, and its loader none of a file. Where steps do
/// take it back nothing is promised of a wide pass: its keys and values are
/// rounded to binary16, and what was rounded of them has grown as well.
#[test]
fn a_state_that_grows_is_the_reference_s() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(66);
    let (rows, heads) = (60, 2);
    let state = heads * DELTA_KEY * DELTA_VALUE;
    for floor in [0.0, -0.05] {
        println!("decays of two at every token, bounded from below by {floor}");
        let mut x = Recurrent::new(&mut rng, rows, heads);
        x.alpha.fill(0.0);
        x.dt.fill(0.0);
        x.a.fill(1.0);
        x.check_wide(&device, &mut rng, &[rows], floor);
        x.beta.fill(-200.0);
        let got = x.check_wide_from(&device, &mut rng, &[rows], floor, &vec![1.0; state], WIDE);
        // A bound from below is one from above too, at a decay of one.
        let want = if floor < 0.0 {
            1.0
        } else {
            2f32.powi(rows as i32)
        };
        assert!(got.state.iter().all(|s| (s / want - 1.0).abs() < 1e-4));
    }
    println!("now and then a decay above one among others");
    let mut x = Recurrent::new(&mut rng, rows, heads);
    x.a.copy_from_slice(&[-0.5, 0.5]);
    x.check_wide(&device, &mut rng, &[rows], 0.0);
}

/// What does not fit is refused, and nothing has moved.
#[test]
fn a_wide_pass_that_does_not_fit_leaves_the_history() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(63);
    let (rows, heads) = (20, 3);
    let x = Recurrent::new(&mut rng, rows, heads);
    let on = |x: &[f32]| up(&stream, x);
    let (q, key, v) = (on(&x.q), on(&x.k), on(&x.v));
    let (alpha, beta) = (on(&x.alpha), on(&x.beta));
    let (conv, dt, a) = (on(&x.conv), on(&x.dt), on(&x.a));
    let before = rng.vec_f32(3 * heads * DELTA_RECORD, -2.0, 2.0);
    let mut hist = on(&before);
    let words = NemoKernels::delta_workspace(rows, heads).unwrap();
    let state = heads * DELTA_KEY * DELTA_VALUE;
    let out = rows * heads * DELTA_VALUE;
    let mut run = |rows: usize, [words, state, out]: [usize; 3]| {
        let zeros = |n: usize| Cuda::alloc_zeros::<f32>(&stream, n).unwrap();
        let (mut chunks, mut state, mut out) = (zeros(words), zeros(state), zeros(out));
        let x = DeltaInputs {
            q: &q,
            k: &key,
            v: &v,
        };
        let r = DeltaRates {
            alpha: &alpha,
            beta: &beta,
        };
        let w = DeltaWeights {
            conv: &conv,
            dt: &dt,
            a: &a,
            decay_min: 0.0,
        };
        let of = DeltaCarried {
            hist: &mut hist,
            state: &mut state,
        };
        let done = k.delta(&stream, x, r, w, of, &mut chunks, &mut out, rows, heads);
        (done.is_ok(), down(&stream, &hist) == before)
    };
    assert_eq!(run(rows, [words - 1, state, out]), (false, true));
    assert_eq!(run(rows, [words, state - 1, out]), (false, true));
    assert_eq!(run(rows, [words, state, out - 1]), (false, true));
    assert_eq!(run(rows + 1, [words, state, out]), (false, true));
    assert_eq!(run(1_048_561, [words, state, out]), (false, true));
    assert_eq!(run(usize::MAX, [words, state, out]), (false, true));
    assert_eq!(run(rows, [words, state, out]), (true, false));
}

/// Shapes that a narrow pass does not take, which leave everything as it
/// was, and one that is nothing to do.
#[test]
fn a_narrow_pass_that_does_not_fit_leaves_the_history() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(67);
    let (rows, heads) = (3, 2);
    let x = Recurrent::new(&mut rng, rows, heads);
    let on = |x: &[f32]| up(&stream, x);
    let (q, key, v) = (on(&x.q), on(&x.k), on(&x.v));
    let (alpha, beta, gate) = (on(&x.alpha), on(&x.beta), on(&x.gate));
    let (conv, dt, a, norm) = (on(&x.conv), on(&x.dt), on(&x.a), on(&x.norm));
    let one = heads * (3 * DELTA_RECORD + DELTA_KEY * DELTA_VALUE);
    let before = rng.vec_f32(3 * heads * DELTA_RECORD, -2.0, 2.0);
    let run = |each: &[usize], heads: usize, (at, apart): (usize, usize)| {
        let mut carried: Vec<_> = each
            .iter()
            .map(|_| {
                (
                    on(&before),
                    on(&vec![0.5; x.heads * DELTA_KEY * DELTA_VALUE]),
                )
            })
            .collect();
        let mut runs: Vec<_> = carried
            .iter_mut()
            .zip(each)
            .map(|((hist, state), &rows)| DeltaRun {
                of: DeltaCarried { hist, state },
                rows,
            })
            .collect();
        let mut floats = on(&vec![7.0; 3 * one]);
        let kept = DeltaKept {
            floats: &mut floats,
            at,
            apart,
        };
        let x = DeltaInputs {
            q: &q,
            k: &key,
            v: &v,
        };
        let r = DeltaRates {
            alpha: &alpha,
            beta: &beta,
        };
        let w = DeltaWeights {
            conv: &conv,
            dt: &dt,
            a: &a,
            decay_min: 0.0,
        };
        let g = DeltaGate {
            gate: &gate,
            norm: &norm,
            eps: 1e-5,
        };
        let done = k.delta_narrow(
            &stream,
            x,
            r,
            w,
            g,
            &mut runs,
            Some(kept),
            None,
            None,
            heads,
        );
        let mut unmoved = down(&stream, &floats).iter().all(|&v| v == 7.0);
        unmoved &= carried.iter().all(|(h, _)| down(&stream, h) == before);
        (done.is_ok(), unmoved)
    };
    let fits = (0, one);
    assert_eq!(run(&[0, 3], heads, fits), (false, true));
    assert_eq!(run(&[2, 0, 1], heads, fits), (false, true));
    assert_eq!(run(&[0], heads, fits), (false, true));
    assert_eq!(run(&[3], heads, (0, one - 4)), (false, true));
    assert_eq!(run(&[3], heads, (one + 4, one)), (false, true));
    // The card writes four floats at a time, from a multiple of four on.
    for off in [1, 2, 3] {
        assert_eq!(run(&[2], heads, (off, one)), (false, true));
        assert_eq!(run(&[3], heads, (0, one + off)), (false, true));
    }
    assert_eq!(run(&[3], heads, (one, usize::MAX - 3)), (false, true));
    assert_eq!(run(&[3], heads, (0, 1 << 63)), (false, true));
    assert_eq!(run(&[3], usize::MAX, fits), (false, true));
    assert_eq!(run(&[3], 0, fits), (true, true));
    assert_eq!(run(&[1, 2], heads, fits), (true, false));
    assert_eq!(run(&[2], heads, (4, 1)), (true, false));
    assert_eq!(run(&[3], heads, (8, one + 4)), (true, false));
}

/// What a pass over drafts leaves of a row that stands is what a pass that
/// ends at that row leaves, and keeping it changes nothing.
#[test]
fn a_narrow_pass_keeps_what_is_carried_after_each_row() {
    let Some(device) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(55);
    for (rows, heads) in [(6, 24), (4, 24), (2, 24), (1, 24), (3, 5)] {
        let x = Recurrent::new(&mut rng, rows, heads);
        let hist = rng.vec_f32(3 * heads * DELTA_RECORD, -2.0, 2.0);
        let start = rng.vec_f32(heads * DELTA_KEY * DELTA_VALUE, -1.0, 1.0);
        let ends = |rows: usize| x.device(&device, (&[rows], true), 0.0, &hist, &start);
        let one = hist.len() + start.len();
        let nothing = vec![7.0; rows * one];
        let mut kept = up(&device.0, &nothing);
        let passes: (&[usize], bool) = (&[rows], true);
        let whole = x.device_keeping(&device, passes, 0.0, &hist, &start, Some(&mut kept));
        assert!(whole == ends(rows), "keeping rows changed the pass");
        let kept = down(&device.0, &kept);
        for (r, kept) in kept.chunks(one).enumerate() {
            if r + 1 == rows {
                assert!(kept == &nothing[..one], "the last row is not kept apart");
                continue;
            }
            let alone = ends(r + 1);
            assert!(kept[..hist.len()] == alone.hist, "history after row {r}");
            assert!(kept[hist.len()..] == alone.state, "state after row {r}");
        }
    }
}

/// A narrow pass over a few rows of each of several sequences: each one's
/// output, history and state are the reference's, and to the bit those of a
/// pass over its rows alone.
#[test]
fn sequences_of_a_narrow_pass_do_not_meet() {
    let Some(device) = device() else {
        return;
    };
    let (stream, k) = &device;
    let mut rng = Xorshift64Star::new(57);
    let heads = 24;
    let cases: [&[usize]; 10] = [
        &[1, 1, 1, 1],
        &[1, 1],
        &[1, 1, 1],
        &[2, 1, 1],
        &[1, 3],
        &[2, 2],
        &[4],
        &[2, 1, 3],
        &[1; 6],
        &[6],
    ];
    for runs in cases {
        let rows = runs.iter().sum::<usize>();
        let x = Recurrent::new(&mut rng, rows, heads);
        let starts: Vec<Carry> = runs
            .iter()
            .map(|_| {
                let hist = rng.vec_f32(3 * heads * DELTA_RECORD, -2.0, 2.0);
                let state = rng.vec_f32(heads * DELTA_KEY * DELTA_VALUE, -1.0, 1.0);
                (hist, state)
            })
            .collect();
        let one = heads * (3 * DELTA_RECORD + DELTA_KEY * DELTA_VALUE);
        let mut kept = up(stream, &vec![7.0; rows * one]);
        let (out, carried) = x.together(stream, k, runs, &starts, &mut kept);
        let kept = down(stream, &kept);
        let (n, mut first, mut worst) = (heads * DELTA_VALUE, 0, 0.0f32);
        // Those of every row but a sequence's last lie one behind the other.
        let mut kept = kept.chunks(one);
        for ((&rows, (hist, state)), carried) in runs.iter().zip(&starts).zip(&carried) {
            let own = x.part(first, rows);
            let out = &out[first * n..][..rows * n];
            let alone = own.device(&device, (&[rows], true), -4.0, hist, state);
            assert!(out == alone.out, "output in {runs:?}");
            assert!(carried.0 == alone.hist, "history in {runs:?}");
            assert!(carried.1 == alone.state, "state in {runs:?}");
            for (r, kept) in (1..rows).zip(&mut kept) {
                let ends = own.device(&device, (&[r], true), -4.0, hist, state);
                let ends = [ends.hist, ends.state].concat();
                assert!(kept == ends, "after {r} rows of one in {runs:?}");
            }
            let mut after = state.clone();
            let (rule, next) = own.reference(rows, -4.0, hist, &mut after);
            let want = own.normed(&rule);
            assert!(carried.0 == next, "the history is the last three rows");
            worst = worst.max(error(out, &want)).max(error(&carried.1, &after));
            first += rows;
        }
        println!("rows {runs:?} of {} sequences: {worst:.2e}", runs.len());
        assert!(worst < 3e-6, "{runs:?}: {worst}");
    }
}

/// The MTP block's inputs as streams, and how sure it is of its choice.
#[test]
fn a_draft_s_inputs_are_paired_and_its_certainty_is_the_softmax() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(56);
    let n = 3072;
    // Rows of each of up to three buffers, which have more.
    for each in [&[1][..], &[1, 4], &[4], &[0, 3], &[2, 1, 3]] {
        let rows = each.iter().sum::<usize>();
        let x = rng.vec_f32(rows * n, -1.0, 1.0);
        let trunk = each.iter().map(|_| rng.vec_f32(5 * n, -9.0, 9.0));
        let trunk: Vec<Vec<f32>> = trunk.collect();
        let mut h = up(&stream, &vec![5.0; 3 * rows * n]);
        let on: Vec<_> = trunk.iter().map(|v| up(&stream, v)).collect();
        let on: Vec<_> = on.iter().zip(each.iter().copied()).collect();
        k.pair(&stream, &up(&stream, &x), &on, &mut h, rows, n)
            .unwrap();
        let read = trunk.iter().zip(each).flat_map(|(v, &rows)| &v[..rows * n]);
        let trunk: Vec<f32> = read.copied().collect();
        let rows_of = x.chunks(n).zip(trunk.chunks(n));
        let want: Vec<f32> = rows_of
            .flat_map(|(x, t)| [x, t, &vec![0.0; n]].concat())
            .collect();
        assert!(down(&stream, &h) == want, "{each:?} rows of the trunk's");
    }

    // A vocabulary that ends inside a part, a tie across parts, and one
    // logit above all.
    for (n, spread) in [(262_144, 12.0), (5_000, 3.0), (2_048, 60.0)] {
        let mut x = rng.vec_f32(2 * n, -spread, 0.0);
        (x[n - 3], x[7]) = (0.5, 0.5);
        x[n + n / 2] = 40.0;
        let mut parts = Cuda::alloc_zeros::<u32>(&stream, 8 * n.div_ceil(SURE_PART)).unwrap();
        k.sure(&stream, &up(&stream, &x), &mut parts, 2, n).unwrap();
        let parts = down(&stream, &parts);
        let rows = parts.as_chunks().0.chunks(n.div_ceil(SURE_PART));
        for (row, (parts, x)) in rows.zip(x.chunks(n)).enumerate() {
            let (token, sure) = surest(parts);
            let sum: f64 = x.iter().map(|&v| f64::from(v).exp()).sum();
            assert_eq!(token as usize, [7, n / 2][row], "the first of the largest");
            let want = f64::from(x[token as usize]).exp() / sum;
            let off = (f64::from(sure) / want - 1.0).abs();
            println!("{n} logits, row {row}: {sure:.4}, off by {off:.1e}");
            assert!(off < 1e-5, "{sure} for {want}");
        }
    }
}

#[test]
fn a_norm_matches_and_writes_its_planes() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(56);
    for (rows, n) in [(1, 768), (4, 768), (2, 4096)] {
        let x = rng.vec_f32(rows * n, -3.0, 3.0);
        let w = rng.vec_f32(n, 0.0, 2.0);
        let want: Vec<f32> = x.chunks(n).flat_map(|x| rms_norm(x, &w, 1e-5)).collect();
        let (x, w) = (up(&stream, &x), up(&stream, &w));
        let mut out = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
        let make = || Act22::new(&stream, rows * n).unwrap();
        let (mut planes, mut alone) = (make(), make());
        k.norm(&stream, &x, &w, &mut out, &mut planes, rows, n, 1e-5)
            .unwrap();
        check("norm", &down(&stream, &out), &want, 2e-6);
        k.quantize(&stream, &out, &mut alone, rows, n).unwrap();
        let host = |p: &Act22| p.download(&stream, rows * n).unwrap();
        assert!(host(&planes) == host(&alone), "the planes of the norm");
    }
}

#[test]
fn the_gated_norm_matches() {
    let Some((stream, k)) = device() else {
        return;
    };
    let mut rng = Xorshift64Star::new(55);
    let (rows, heads) = (9, 24);
    let n = heads * DELTA_VALUE;
    let x = rng.vec_f32(rows * n, -2.0, 2.0);
    let gate = rng.vec_f32(rows * n, -5.0, 5.0);
    let norm = rng.vec_f32(n, 0.0, 2.0);
    let want: Vec<f32> = x
        .chunks(DELTA_VALUE)
        .zip(gate.chunks(DELTA_VALUE))
        .zip(norm.chunks(DELTA_VALUE).cycle())
        .flat_map(|((x, g), w)| {
            let gated: Vec<f32> = x.iter().zip(g).map(|(x, g)| x * silu(*g)).collect();
            rms_norm(&gated, w, 1e-5)
        })
        .collect();
    let mut half = Cuda::alloc_zeros::<u16>(&stream, rows * n).unwrap();
    let mut full = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
    let (x, gate, norm) = (up(&stream, &x), up(&stream, &gate), up(&stream, &norm));
    let g = DeltaGate {
        gate: &gate,
        norm: &norm,
        eps: 1e-5,
    };
    let (to16, to32) = (Some(&mut half), Some(&mut full));
    k.gated_norm(&stream, &x, g, to16, to32, None, rows, heads)
        .unwrap();
    let full = down(&stream, &full);
    check("gated norm", &full, &want, 2e-6);
    for (h, f) in down(&stream, &half).iter().zip(&full) {
        assert_eq!(from_f16_bits(*h), from_f16_bits(to_f16_bits(*f)));
    }
}
