//! `nemochonk`'s kernels of a narrow pass that two cards work on, against
//! the same on one: to the bit, for whether a pass is shared may not show.
//!
//! The words go from card to card, and by way of host memory. With one card
//! two streams of it stand for two. Skips without a device, and says so.
//!
//! One test at a time has the cards ([`alone`]).

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Element};
use llmcuda_cuda::comm::{Swaps, WireIn, WireOut, Wires};
use llmcuda_cuda::device::driver_available;
use llmcuda_cuda::kernels::hgemm::LowBit;
use llmcuda_cuda::kernels::muse::Act22;
use llmcuda_cuda::kernels::nemo::{
    Between, CacheRow, GEMV_MAX_ROWS, HalfWalk, INDEX_DIM, INDEX_HEADS, KeyValue, LastProduct,
    Made, NemoKernels, NemoWeight, RowAt, STACK_BLOCK, StackRun, StackWeight, StreamRead,
    StreamWrite, TakenRun, WiredRun,
};
use llmcuda_cuda::{CommError, CommPath, Cuda};
use llmcuda_kernels::rng::Xorshift64Star;

/// Width of the rows.
const N: usize = 3072;

struct End {
    stream: Arc<CudaStream>,
    k: NemoKernels,
}

impl End {
    fn up<T: Element>(&self, host: &[T]) -> CudaSlice<T> {
        Cuda::upload(&self.stream, host).unwrap()
    }

    fn zeros(&self, len: usize) -> CudaSlice<f32> {
        Cuda::alloc_zeros(&self.stream, len).unwrap()
    }

    fn planes(&self, rows: usize, k: usize) -> Act22 {
        Act22::new(&self.stream, rows * k).unwrap()
    }

    fn bits(&self, buffer: &CudaSlice<f32>) -> Vec<u32> {
        let values = Cuda::download(&self.stream, buffer).unwrap();
        assert!(values.iter().all(|v| v.is_finite()));
        values.iter().map(|v| v.to_bits()).collect()
    }
}

/// The cards, for one test.
///
/// The tests are threads of one process, which has one context a card and one
/// default stream in it. So a test that read back what it had computed stood in
/// line behind another test's kernel that waited for the other card, and the
/// driver holds the context's lock for as long as such a read takes. The other
/// test came to that lock, to free a buffer, before it had launched what its
/// kernel waited for: neither went on until the kernel gave up, two minutes
/// later, with nothing written. See [`llmcuda_cuda::comm`], "What else can hold
/// a rank"; a server's cards are one thread's.
fn alone() -> MutexGuard<'static, ()> {
    static CARDS: Mutex<()> = Mutex::new(());
    CARDS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Wait for both cards, and ask whether every message came. What a kernel that
/// gave up was to write is as it was before, and to compare that would say
/// that the bits are wrong, and not why.
fn all_came([a, b]: [&End; 2], check: impl FnOnce() -> Result<(), CommError>) {
    for end in [a, b] {
        end.stream.synchronize().unwrap();
    }
    check().unwrap();
}

/// Two cards, or two streams of the one there is, for the test that has them.
fn ends(_alone: &MutexGuard<'static, ()>) -> Option<[End; 2]> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver on this host");
        return None;
    }
    let first = Cuda::open(0).expect("device 0 opens");
    let two = Cuda::device_count().expect("the driver counts its devices") > 1;
    println!("over {}", if two { "two cards" } else { "one card" });
    let second = match two {
        true => Cuda::default_stream(&Cuda::open(1).expect("device 1 opens")),
        false => Cuda::new_stream(&first).expect("a second stream"),
    };
    let end = |stream: Arc<CudaStream>| {
        let k = NemoKernels::new(stream.context()).expect("the kernels compile");
        End { stream, k }
    };
    Some([end(Cuda::default_stream(&first)), end(second)])
}

/// Random superblocks of `bytes` each with a sane scale at `at`: any bits are
/// a block then.
fn blocks(count: usize, bytes: usize, at: usize, rng: &mut Xorshift64Star) -> Vec<u8> {
    let mut all = Vec::with_capacity(count * bytes);
    for _ in 0..count {
        let d = half::f16::from_f32(rng.next_f32_range(1e-4, 1e-2));
        let from = all.len();
        all.extend((0..bytes).map(|_| rng.next_u64() as u8));
        all[from + at..][..2].copy_from_slice(&d.to_le_bytes());
    }
    all
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Q4K,
    Q6K,
    Q8_0,
}

/// A matrix `[rows][N]`, as its bytes in the file.
struct Host {
    kind: Kind,
    rows: usize,
    bytes: Vec<u8>,
}

/// Rows of it on a card: Q8_0's codes and scales apart.
enum Placed {
    Whole(CudaSlice<u8>),
    Split(CudaSlice<i8>, CudaSlice<u16>),
}

impl Host {
    fn new(kind: Kind, rows: usize, rng: &mut Xorshift64Star) -> Self {
        let (weights, size, at) = match kind {
            Kind::Q4K => (256, 144, 2),
            Kind::Q6K => (256, 210, 208),
            Kind::Q8_0 => (32, 34, 0),
        };
        let mut bytes = blocks(rows * N / weights, size, at, rng);
        if kind == Kind::Q4K {
            // Its second scale is of its minimums.
            for block in bytes.chunks_mut(size) {
                let d = half::f16::from_f32(rng.next_f32_range(1e-4, 1e-2));
                block[..2].copy_from_slice(&d.to_le_bytes());
            }
        }
        Self { kind, rows, bytes }
    }

    /// Rows `from ..` on a card.
    fn on(&self, end: &End, from: usize) -> Placed {
        let row = self.bytes.len() / self.rows;
        let (rows, bytes) = (self.rows - from, &self.bytes[from * row..]);
        match self.kind {
            Kind::Q4K => Placed::Whole(end.up(bytes)),
            Kind::Q6K => Placed::Whole(end.up(&LowBit::Q6K.planes(bytes, rows, N))),
            Kind::Q8_0 => {
                let blocks = bytes.as_chunks::<34>().0;
                let codes = blocks.iter().flat_map(|b| b[2..].iter().map(|&c| c as i8));
                let scales = blocks.iter().map(|b| u16::from_le_bytes([b[0], b[1]]));
                let (codes, scales): (Vec<_>, Vec<_>) = (codes.collect(), scales.collect());
                Placed::Split(end.up(&codes), end.up(&scales))
            }
        }
    }

    fn weight<'a>(&self, on: &'a Placed, codebooks: &'a CudaSlice<u64>) -> StackWeight<'a> {
        match on {
            Placed::Split(q, scales) => StackWeight::Nemo(NemoWeight::Q8_0 { q, scales }),
            Placed::Whole(bytes) if self.kind == Kind::Q6K => {
                StackWeight::Nemo(NemoWeight::LowBit {
                    format: LowBit::Q6K,
                    bytes,
                    codebooks,
                })
            }
            Placed::Whole(bytes) => StackWeight::Q4K(bytes),
        }
    }
}

const PATHS: [CommPath; 2] = [CommPath::Auto, CommPath::Host];

/// The first of two cards contracts with the first rows of every matrix, from
/// activations it has, and the second with the others, from the rows the
/// first leaves it.
#[test]
fn a_stack_in_two_parts_is_the_whole_ones_bits() {
    let cards = alone();
    let Some(ends) = ends(&cards) else {
        return;
    };
    // As a Q4_K_M file has them, and one with Q8_0 outside its experts.
    for kinds in [[Kind::Q4K, Kind::Q6K, Kind::Q4K], [Kind::Q8_0; 3]] {
        a_stack_in_two_parts(&ends, kinds);
    }
}

fn a_stack_in_two_parts([a, b]: &[End; 2], [first, second, third]: [Kind; 3]) {
    let mut rng = Xorshift64Star::new(71);
    // `own` of each is the first card's.
    let hosts = [
        (first, 1536, 816),
        (second, 2304, 1232),
        (third, 4608, 4608),
    ];
    let hosts = hosts.map(|(kind, rows, own)| (Host::new(kind, rows, &mut rng), own));
    assert!(hosts.iter().all(|(_, own)| own % STACK_BLOCK == 0));
    let books = [a, b].map(|end| Cuda::alloc_zeros::<u64>(&end.stream, 4096).unwrap());
    let whole = hosts.each_ref().map(|(host, _)| host.on(a, 0));
    let rests = hosts
        .each_ref()
        .map(|(host, own)| (host.rows > *own).then(|| host.on(b, *own)));
    for path in PATHS {
        let words = [GEMV_MAX_ROWS * 8448, GEMV_MAX_ROWS * N];
        let wires = Wires::new([&a.stream, &b.stream], words, path).unwrap();
        for rows in 1..=GEMV_MAX_ROWS {
            let x = a.up(&rng.vec_f32(rows * N, -3.0, 3.0));
            let mut planes = a.planes(rows, N);
            a.k.quantize(&a.stream, &x, &mut planes, rows, N).unwrap();
            let mut want = hosts.each_ref().map(|(host, _)| a.zeros(rows * host.rows));
            let mut runs: Vec<_> = (hosts.iter().zip(&whole).zip(&mut want))
                .map(|(((host, _), bytes), out)| StackRun {
                    w: host.weight(bytes, &books[0]),
                    out,
                    rows: host.rows,
                })
                .collect();
            a.k.stack(&a.stream, &planes, &x, &mut runs, rows, N)
                .unwrap();

            let there = wires.next(1, rows * N);
            // SAFETY: a message as long as the rows.
            unsafe { a.k.leave(&a.stream, &x, there.leave, rows * N) }.unwrap();
            let mut taken = b.planes(rows, N);
            // SAFETY: the same, on the other card.
            unsafe { b.k.take_planes(&b.stream, there.take, &mut taken, rows, N) }.unwrap();
            let same = |end: &End, planes: &Act22| planes.download(&end.stream, rows * N).unwrap();
            let lent: usize = hosts.iter().map(|(host, own)| host.rows - own).sum();
            let back = wires.next(0, rows * lent);
            let (mut runs, mut takes, mut at) = (Vec::new(), Vec::new(), 0);
            let got = hosts.each_ref().map(|(host, _)| a.zeros(rows * host.rows));
            for (((host, own), rest), out) in hosts.iter().zip(&rests).zip(&got) {
                let Some(rest) = rest else { continue };
                let count = host.rows - own;
                runs.push(WiredRun {
                    w: host.weight(rest, &books[1]),
                    rows: count,
                    some: count,
                    out: 0,
                    apart: count,
                    to: back.leave.past(at),
                });
                takes.push(TakenRun {
                    from: back.take.past(at),
                    rows: count,
                    out: Cuda::address(out, &a.stream).raw() + (own * size_of::<f32>()) as u64,
                    apart: host.rows,
                });
                at += rows * count;
            }
            // SAFETY: nothing is written on `b` but the message, of as many
            // words as `a` takes.
            unsafe {
                b.k.stack_wired(&b.stream, &taken, None, &runs, &[], rows, N)
            }
            .unwrap();
            let runs =
                (hosts.iter().zip(&whole).zip(&got)).map(|(((host, own), bytes), out)| WiredRun {
                    w: host.weight(bytes, &books[0]),
                    rows: host.rows,
                    some: *own,
                    out: Cuda::address(out, &a.stream).raw(),
                    apart: host.rows,
                    to: WireOut::NONE,
                });
            let runs: Vec<_> = runs.collect();
            // SAFETY: each output has `rows` rows of its matrix's.
            unsafe {
                a.k.stack_wired(&a.stream, &planes, Some(&x), &runs, &takes, rows, N)
            }
            .unwrap();
            all_came([a, b], || wires.check());
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                assert!(
                    a.bits(got) == a.bits(want),
                    "{path:?}, {rows} rows, matrix {i}"
                );
            }
            assert!(same(a, &planes) == same(b, &taken), "the planes there");
        }
    }
}

/// What a step leaves: the streams, and a read's floats and planes.
struct Stepped {
    h: CudaSlice<f32>,
    full: [CudaSlice<f32>; 2],
    planes: [Act22; 2],
}

struct Step<'a> {
    h: &'a [f32],
    write: StreamWrite,
    norms: [Vec<f32>; 2],
    weights: [[f32; 3]; 2],
    u2: Option<Vec<f32>>,
    rows: usize,
}

impl Step<'_> {
    fn on(&self, end: &End, u: Option<&[f32]>, between: Between) -> Stepped {
        let (u, u2) = (u.map(|u| end.up(u)), self.u2.as_ref().map(|u| end.up(u)));
        self.launched(end, |h, reads| {
            let write = Some((&self.write, u.as_ref(), u2.as_ref()));
            // SAFETY: the messages are the caller's, of `rows` rows.
            unsafe {
                (end.k).step_between(&end.stream, h, write, reads, self.rows, N, 1e-5, between)
            }
            .unwrap();
        })
    }

    /// What a launch over the streams, with these reads, leaves.
    fn launched(
        &self,
        end: &End,
        launch: impl FnOnce(&mut CudaSlice<f32>, [Option<StreamRead<'_>>; 2]),
    ) -> Stepped {
        let rows = self.rows;
        let mut to = Stepped {
            h: end.up(self.h),
            full: [end.zeros(rows * N), end.zeros(rows * N)],
            planes: [end.planes(rows, N), end.planes(rows, N)],
        };
        let norms = self.norms.each_ref().map(|norm| end.up(norm));
        let [first, second] = &mut to.full;
        let [first_planes, second_planes] = &mut to.planes;
        let read = |i: usize, out32, planes| {
            Some(StreamRead {
                weight: self.weights[i],
                norm: &norms[i],
                out16: None,
                out32: Some(out32),
                planes: Some(planes),
            })
        };
        let reads = [read(0, first, first_planes), read(1, second, second_planes)];
        launch(&mut to.h, reads);
        to
    }
}

/// The bits of all that a step left.
fn all_of(end: &End, to: &Stepped, rows: usize) -> (Vec<Vec<u32>>, bool) {
    let floats = [&to.h, &to.full[0], &to.full[1]].map(|b| end.bits(b));
    let mut alone = end.planes(rows, N);
    let mut whole = true;
    for (full, planes) in to.full.iter().zip(&to.planes) {
        end.k
            .quantize(&end.stream, full, &mut alone, rows, N)
            .unwrap();
        let host = |p: &Act22| p.download(&end.stream, rows * N).unwrap();
        whole &= host(planes) == host(&alone);
    }
    (floats.to_vec(), whole)
}

/// Two cards that each have a part of a block's output step to the bits of
/// one that has the sum; and one that has none of it, but another's message,
/// to those of one that has it, and leaves its first read there.
#[test]
fn a_step_between_two_cards_is_the_step_of_one() {
    let cards = alone();
    let Some([a, b]) = ends(&cards) else {
        return;
    };
    let mut rng = Xorshift64Star::new(72);
    for path in PATHS {
        let words = GEMV_MAX_ROWS * N;
        let swaps = Swaps::new([&a.stream, &b.stream], words, path).unwrap();
        let wires = Wires::new([&a.stream, &b.stream], [words; 2], path).unwrap();
        for rows in 1..=GEMV_MAX_ROWS {
            let h = rng.vec_f32(3 * rows * N, -2.0, 2.0);
            let step = Step {
                h: &h,
                write: StreamWrite {
                    mix: rng.vec_f32(9, -1.0, 1.0).try_into().unwrap(),
                    weight: rng.vec_f32(3, -1.0, 1.0).try_into().unwrap(),
                },
                norms: [rng.vec_f32(N, 0.0, 2.0), rng.vec_f32(N, 0.0, 2.0)],
                weights: [0, 1].map(|_| rng.vec_f32(3, -1.0, 1.0).try_into().unwrap()),
                u2: (rows % 2 == 0).then(|| rng.vec_f32(rows * N, -4.0, 4.0)),
                rows,
            };
            let parts = [0, 1].map(|_| rng.vec_f32(rows * N, -4.0, 4.0));
            let sum: Vec<f32> = parts[0].iter().zip(&parts[1]).map(|(a, b)| a + b).collect();
            let (want, whole) = all_of(&a, &step.on(&a, Some(&sum), Between::NONE), rows);
            assert!(whole, "the planes of a read");

            let made = [&a, &b].into_iter().zip(&parts).enumerate();
            let made: Vec<_> = made
                .map(|(card, (end, part))| {
                    let (take, part_to) = swaps.next(card, rows * N);
                    let between = Between {
                        take,
                        part: part_to,
                        leave: WireOut::NONE,
                    };
                    step.on(end, Some(part), between)
                })
                .collect();
            all_came([&a, &b], || swaps.check());
            for (card, (end, made)) in [&a, &b].into_iter().zip(&made).enumerate() {
                let (got, whole) = all_of(end, made, rows);
                assert!(got == want, "{path:?}, {rows} rows, card {card}'s part");
                assert!(whole, "the planes of a read");
            }

            // The output comes from `b` whole, and the first read goes there.
            let output = wires.next(0, rows * N);
            let read = wires.next(1, rows * N);
            let there = b.up(&sum);
            // SAFETY: a message as long as the rows.
            unsafe { b.k.leave(&b.stream, &there, output.leave, rows * N) }.unwrap();
            let between = Between {
                take: output.take,
                part: WireOut::NONE,
                leave: read.leave,
            };
            let made = step.on(&a, None, between);
            let mut taken = b.planes(rows, N);
            // SAFETY: the same, on the other card.
            unsafe { b.k.take_planes(&b.stream, read.take, &mut taken, rows, N) }.unwrap();
            all_came([&a, &b], || wires.check());
            let (got, whole) = all_of(&a, &made, rows);
            assert!(got == want && whole, "{path:?}, {rows} rows, by message");
            let host = |end: &End, p: &Act22| p.download(&end.stream, rows * N).unwrap();
            assert!(
                host(&b, &taken) == host(&a, &made.planes[0]),
                "the read there"
            );
        }
    }
}

/// A matrix `[N][k]` in Q8_0, and a few rows of activations.
struct Factor {
    q: CudaSlice<i8>,
    scales: CudaSlice<u16>,
    planes: Act22,
    k: usize,
}

impl Factor {
    fn new(end: &End, rows: usize, k: usize, rng: &mut Xorshift64Star) -> Self {
        let q: Vec<i8> = (0..N * k).map(|_| rng.next_u64() as i8).collect();
        let step = |_| half::f16::from_f32(rng.next_f32_range(1e-5, 1e-3)).to_bits();
        let scales: Vec<u16> = (0..N * k / 32).map(step).collect();
        let mut planes = end.planes(rows, k);
        let x = end.up(&rng.vec_f32(rows * k, -3.0, 3.0));
        (end.k.quantize(&end.stream, &x, &mut planes, rows, k)).unwrap();
        let (q, scales) = (end.up(&q), end.up(&scales));
        Self {
            q,
            scales,
            planes,
            k,
        }
    }

    fn weight(&self) -> NemoWeight<'_> {
        let (q, scales) = (&self.q, &self.scales);
        NemoWeight::Q8_0 { q, scales }
    }

    /// Their product by itself.
    fn product(&self, end: &End, rows: usize) -> Vec<f32> {
        let mut y = end.zeros(rows * N);
        let (s, w, x) = (&end.stream, self.weight(), &self.planes);
        end.k.gemv(s, w, x, &mut y, rows, N, self.k).unwrap();
        Cuda::download(&end.stream, &y).unwrap()
    }
}

/// A block's last product and the step that takes it in one launch are the
/// two one after the other, to the bit: with the routed experts' part made
/// meanwhile on another stream, there before or not at all, by one card and
/// by two that each make a part of the sum.
#[test]
fn a_product_with_its_step_is_one_after_the_other() {
    let cards = alone();
    let Some([a, b]) = ends(&cards) else {
        return;
    };
    let mut rng = Xorshift64Star::new(74);
    let words = GEMV_MAX_ROWS * N;
    let swaps = Swaps::new([&a.stream, &b.stream], words, CommPath::Auto).unwrap();
    let beside = [&a, &b].map(|end| Cuda::new_stream(end.stream.context()).unwrap());
    for (k, rows) in [768, 2048, 6144]
        .into_iter()
        .flat_map(|k| (1..=GEMV_MAX_ROWS).map(move |rows| (k, rows)))
    {
        let factors = [&a, &b].map(|end| Factor::new(end, rows, k, &mut rng));
        // Both cards have all of the experts' part.
        let seed = rng.next_u64();
        let widened =
            [&a, &b].map(|end| Factor::new(end, rows, 768, &mut Xorshift64Star::new(seed)));
        let parts = [(&a, &factors[0]), (&b, &factors[1])].map(|(end, f)| f.product(end, rows));
        let sum: Vec<f32> = parts[0].iter().zip(&parts[1]).map(|(a, b)| a + b).collect();
        let h = rng.vec_f32(3 * rows * N, -2.0, 2.0);
        let mut step = Step {
            h: &h,
            write: StreamWrite {
                mix: rng.vec_f32(9, -1.0, 1.0).try_into().unwrap(),
                weight: rng.vec_f32(3, -1.0, 1.0).try_into().unwrap(),
            },
            norms: [rng.vec_f32(N, 0.0, 2.0), rng.vec_f32(N, 0.0, 2.0)],
            weights: [0, 1].map(|_| rng.vec_f32(3, -1.0, 1.0).try_into().unwrap()),
            u2: None,
            rows,
        };
        let second = widened[0].product(&a, rows);
        // Not there, there before, and made meanwhile.
        for way in 0..3 {
            step.u2 = (way > 0).then(|| second.clone());
            for two in [false, true] {
                let u = if two { &sum } else { &parts[0] };
                let (want, whole) = all_of(&a, &step.on(&a, Some(u), Between::NONE), rows);
                assert!(whole, "the planes of a read");
                let cards = [&a, &b].into_iter().enumerate();
                let made: Vec<_> = cards
                    .take(if two { 2 } else { 1 })
                    .map(|(card, end)| {
                        let (f, e) = (&factors[card], &widened[card]);
                        let between = match two {
                            true => {
                                let (take, part) = swaps.next(card, rows * N);
                                let leave = WireOut::NONE;
                                Between { take, part, leave }
                            }
                            false => Between::NONE,
                        };
                        let there = end.up(&second);
                        let (s, w, x) = (&end.stream, f.weight(), &f.planes);
                        let product = LastProduct::new(s, w, x, rows, N, k).unwrap();
                        let experts = match way {
                            0 => None,
                            1 => Some(Made::before(s, &there)),
                            _ => {
                                let (w, x) = (e.weight(), &e.planes);
                                Some(end.k.made(&beside[card], w, x, rows, N, 768).unwrap())
                            }
                        };
                        step.launched(end, |h, reads| {
                            // SAFETY: the factors are borrowed past the
                            // launch, and the messages are of `rows` rows.
                            unsafe {
                                end.k.last(
                                    s,
                                    product.expect("a kernel for it"),
                                    h,
                                    &step.write,
                                    experts,
                                    reads,
                                    rows,
                                    N,
                                    1e-5,
                                    between,
                                )
                            }
                            .unwrap();
                        })
                    })
                    .collect();
                all_came([&a, &b], || swaps.check());
                for (card, (end, made)) in [&a, &b].into_iter().zip(&made).enumerate() {
                    let (got, whole) = all_of(end, made, rows);
                    let which = format!("{rows} rows of {k}, way {way}, of two {two}");
                    assert!(got == want, "{which}: card {card}");
                    assert!(whole, "{which}: the planes of a read");
                }
            }
        }
    }
}

/// What a sequence's keys are to the queries of the test below.
#[derive(Debug, Clone, Copy)]
enum Keys {
    Spread,
    /// Every score is zero.
    Zero,
    /// Seven keys over and over.
    Few,
    /// The positions that a floor's sample takes are the worst of all, so far
    /// more than a list holds reach it, or the best, so too few do.
    Misled(bool),
}

/// Where place `place` of a sample of one position in every `step` is, as
/// `np_position` has it.
fn sampled(place: usize, step: usize) -> usize {
    let spread = (place as u32).wrapping_mul(0x9E37_79B1) >> 16;
    place * step + ((spread * step as u32) >> 16) as usize
}

impl Keys {
    fn make(self, positions: usize, rng: &mut Xorshift64Star) -> Vec<u16> {
        let mut keys = rng.vec_f32(positions * INDEX_DIM, -1.0, 1.0);
        let width = INDEX_DIM;
        match self {
            Self::Spread => {}
            Self::Zero => keys.iter_mut().for_each(|v| *v = -v.abs()),
            Self::Few => (7..positions)
                .for_each(|p| keys.copy_within(p % 7 * width..(p % 7 + 1) * width, p * width)),
            Self::Misled(best) => {
                let (seen, rest) = if best { (1.0, 0.1) } else { (0.1, 1.0) };
                keys.iter_mut().for_each(|v| *v = v.abs() * rest);
                for at in (0..).map(|i| sampled(i, 32)) {
                    let Some(key) = keys.get_mut(at * width..(at + 1) * width) else {
                        break;
                    };
                    key.iter_mut().for_each(|v| *v *= seen / rest);
                }
            }
        }
        let halves = keys.iter().map(|&v| half::f16::from_f32(v).to_bits());
        halves.collect()
    }
}

/// Two cards that look through half of a sequence's positions each pick what
/// one does that looks through all, and so does a row without the others.
#[test]
fn halves_of_the_positions_are_picked_from_as_all_of_them() {
    let cards = alone();
    let Some([a, b]) = ends(&cards) else {
        return;
    };
    let mut rng = Xorshift64Star::new(75);
    const BUDGET: usize = 2048;
    let words = NemoKernels::picks_words();
    let swaps = Swaps::new([&a.stream, &b.stream], words, CommPath::Auto).unwrap();
    // The rows of a pass: which sequence, and its position there.
    let passes: [&[(usize, usize)]; 4] = [
        &[(0, 40_000)],
        &[(0, 39_997), (0, 39_998), (0, 39_999), (0, 40_000)],
        &[(0, 39_999), (0, 40_000), (1, 100), (2, 9_000), (2, 9_001)],
        &[
            (0, 20_000),
            (1, 2_047),
            (1, 2_048),
            (2, 40_000),
            (0, 20_001),
            (0, 20_002),
        ],
    ];
    let queries = GEMV_MAX_ROWS * INDEX_HEADS * INDEX_DIM;
    for keys in [
        Keys::Spread,
        Keys::Zero,
        Keys::Few,
        Keys::Misled(false),
        Keys::Misled(true),
    ] {
        let sequences: Vec<Vec<u16>> = (0..3).map(|_| keys.make(40_001, &mut rng)).collect();
        let mut q = rng.vec_f32(queries, -1.0, 1.0);
        let mut w = rng.vec_f32(GEMV_MAX_ROWS * INDEX_HEADS, -0.5, 2.0);
        if !matches!(keys, Keys::Spread | Keys::Few) {
            q.iter_mut().for_each(|v| *v = v.abs());
            w.iter_mut().for_each(|v| *v = v.abs() + 0.1);
        }
        let of_end = |end: &End| {
            let keys: Vec<_> = sequences.iter().map(|keys| end.up(keys)).collect();
            (keys, end.up(&q), end.up(&w))
        };
        let on = [&a, &b].map(of_end);
        // The picks of the pass's rows from `from` on, on one card.
        let pick = |card: usize, rows: &[(usize, usize)], from: usize, half: Option<HalfWalk>| {
            let end = [&a, &b][card];
            let (keys, q, w) = &on[card];
            let at = |&(sequence, at): &(usize, usize)| RowAt {
                kv: KeyValue {
                    row: CacheRow::F16,
                    keys: 0,
                    values: 0,
                    index: Cuda::address(&keys[sequence], &end.stream).raw(),
                    capacity: 40_001,
                },
                at,
            };
            let rows: Vec<RowAt> = rows.iter().map(at).collect();
            let some = rows.len() * INDEX_HEADS;
            let (q, w) = match from {
                0 => (q.clone(), w.clone()),
                _ => {
                    let q = Cuda::download(&end.stream, q).unwrap();
                    let w = Cuda::download(&end.stream, w).unwrap();
                    let from = from * INDEX_HEADS;
                    let q = &q[from * INDEX_DIM..][..some * INDEX_DIM];
                    (end.up(q), end.up(&w[from..][..some]))
                }
            };
            let lists = NemoKernels::few_lists(rows.len());
            let mut lists = Cuda::alloc_zeros::<f32>(&end.stream, lists).unwrap();
            let mut sel = end.up(&vec![-1i32; rows.len() * BUDGET]);
            // SAFETY: the keys hold every row's position, and both cards are
            // given their halves.
            unsafe {
                let (s, lists, sel) = (&end.stream, &mut lists, &mut sel);
                (end.k).select_each(s, &q, &w, &rows, lists, sel, BUDGET, 0.04, half)
            }
            .unwrap();
            sel
        };
        for (case, rows) in passes.iter().enumerate() {
            let which = format!("{keys:?}, pass {case}");
            let whole = Cuda::download(&a.stream, &pick(0, rows, 0, None)).unwrap();
            let halves = [0, 1].map(|card| {
                let (take, leave) = swaps.next(card, words);
                let second = card == 1;
                pick(
                    card,
                    rows,
                    0,
                    Some(HalfWalk {
                        second,
                        take,
                        leave,
                    }),
                )
            });
            all_came([&a, &b], || swaps.check());
            for (card, (end, sel)) in [&a, &b].into_iter().zip(&halves).enumerate() {
                let sel = Cuda::download(&end.stream, sel).unwrap();
                assert!(sel == whole, "{which}: card {card}");
            }
            for (r, (row, picks)) in rows.iter().zip(whole.chunks(BUDGET)).enumerate() {
                let alone = pick(0, core::slice::from_ref(row), r, None);
                let alone = Cuda::download(&a.stream, &alone).unwrap();
                assert!(alone == picks, "{which}: row {r} alone");
                if row.1 < BUDGET {
                    assert!(
                        picks.iter().all(|&p| p == -1),
                        "{which}: row {r} has no list"
                    );
                    continue;
                }
                assert!(picks.windows(2).all(|p| p[0] < p[1]), "{which}: row {r}");
                assert!(picks[0] >= 0 && picks[BUDGET - 1] as usize <= row.1);
                if matches!(keys, Keys::Zero) {
                    let first: Vec<i32> = (0..BUDGET as i32).collect();
                    assert!(picks == first, "{which}: row {r}, all equal");
                }
            }
        }
    }
}

#[test]
fn a_norm_of_two_cards_parts_is_the_norm_of_their_sum() {
    let cards = alone();
    let Some([a, b]) = ends(&cards) else {
        return;
    };
    const LATENT: usize = 768;
    let mut rng = Xorshift64Star::new(73);
    for path in PATHS {
        let swaps = Swaps::new([&a.stream, &b.stream], GEMV_MAX_ROWS * LATENT, path).unwrap();
        for rows in 1..=GEMV_MAX_ROWS {
            let weight = rng.vec_f32(LATENT, 0.0, 2.0);
            let parts = [0, 1].map(|_| rng.vec_f32(rows * LATENT, -4.0, 4.0));
            let sum: Vec<f32> = parts[0].iter().zip(&parts[1]).map(|(a, b)| a + b).collect();
            let norm = |end: &End, x: &[f32], between: Option<Between>| {
                let (x, w) = (end.up(x), end.up(&weight));
                let (mut out, mut planes) = (end.zeros(rows * LATENT), end.planes(rows, LATENT));
                let (s, k, n) = (&end.stream, &end.k, LATENT);
                match between {
                    None => k.norm(s, &x, &w, &mut out, &mut planes, rows, n, 1e-5),
                    // SAFETY: messages of as many words, between the two.
                    Some(between) => unsafe {
                        k.norm_between(s, &x, &w, &mut out, &mut planes, rows, n, 1e-5, between)
                    },
                }
                .unwrap();
                (out, planes)
            };
            let made: Vec<_> = [&a, &b]
                .into_iter()
                .zip(&parts)
                .enumerate()
                .map(|(card, (end, part))| {
                    let (take, to) = swaps.next(card, rows * LATENT);
                    assert_ne!(take, WireIn::NONE);
                    let between = Between {
                        take,
                        part: to,
                        leave: WireOut::NONE,
                    };
                    norm(end, part, Some(between))
                })
                .collect();
            all_came([&a, &b], || swaps.check());
            let (want, planes) = norm(&a, &sum, None);
            let host = |end: &End, p: &Act22| p.download(&end.stream, rows * LATENT).unwrap();
            for (end, (got, got_planes)) in [&a, &b].into_iter().zip(&made) {
                assert!(end.bits(got) == a.bits(&want), "{path:?}, {rows} rows");
                assert!(host(end, got_planes) == host(&a, &planes));
            }
        }
    }
}
