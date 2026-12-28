//! Several cards working on one model: what each collective leaves on every
//! rank, against the same thing computed on the host.
//!
//! Ranks take the visible cards in turn, so teams of three and four run on
//! two cards, or on one. With no driver every test here reports a skip and
//! checks nothing.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use llmcuda_backend::{Backend, CaptureScope, Collective, Element, GraphCapture};
use llmcuda_cuda::comm::{Cause, Pair, RUNS_AHEAD, Swaps, Wires};
use llmcuda_cuda::{Comm, CommConfig, CommError, CommPath, Cuda, Link, Rank, Team};

/// A kernel that waits holds its card, and teams of other tests with it.
static CARDS: Mutex<()> = Mutex::new(());

type Exclusive = std::sync::MutexGuard<'static, ()>;

/// The cards, one test at a time, and how many there are.
fn cards() -> Option<(usize, Exclusive)> {
    if !Cuda::available() {
        println!("SKIPPED: no CUDA driver in this environment");
        return None;
    }
    let count = Cuda::device_count().expect("the driver counts its devices");
    if count == 0 {
        println!("SKIPPED: no CUDA device is visible");
        return None;
    }
    let exclusive = CARDS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if count == 1 {
        println!("only one card is visible: every rank is on it, and no peer path is tested");
    }
    Some((count, exclusive))
}

fn team(ranks: usize, cards: usize, config: &CommConfig) -> Team<()> {
    let ordinals: Vec<usize> = (0..ranks).map(|rank| rank % cards).collect();
    Team::new(&ordinals, config, |_| Ok::<_, CommError>(())).expect("the cards join")
}

/// `buffer`, once its stream is idle. A copy to ordinary memory waits with a
/// lock of its context held, and ranks that share a card share that: the one
/// that is waited for could not submit its part.
fn read<T: Element>(
    rank: &Rank,
    buffer: &<Cuda as Backend>::Buffer<T>,
) -> Result<Vec<T>, CommError> {
    Cuda::synchronize(&rank.stream)?;
    Ok(Cuda::download(&rank.stream, buffer)?)
}

const PATHS: [CommPath; 2] = [CommPath::Auto, CommPath::Host];

fn on(path: CommPath) -> CommConfig {
    CommConfig {
        path,
        ..CommConfig::tensor()
    }
}

/// A sequence that differs by `seed`, over many magnitudes, so that a sum
/// taken in another order would differ too.
struct Values(u64);

impl Values {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn float(&mut self) -> f32 {
        let bits = self.next();
        let unit = (bits >> 40) as f32 / 8_388_608.0 - 1.0;
        unit * ((bits & 15) as f32 - 8.0).exp2()
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 33) as usize % n
    }
}

fn floats(seed: usize, len: usize) -> Vec<f32> {
    let mut values = Values(0x9E37_79B9 * (seed as u64 + 1));
    (0..len).map(|_| values.float()).collect()
}

/// The first element at which two runs of bits differ.
fn differs(got: &[f32], want: &[f32]) -> Option<(usize, f32, f32)> {
    assert_eq!(got.len(), want.len());
    let pair = got.iter().zip(want);
    pair.enumerate()
        .find(|(_, (g, w))| g.to_bits() != w.to_bits())
        .map(|(i, (&g, &w))| (i, g, w))
}

/// The sum in the order of the ranks, as `f32` adds.
fn sum(parts: &[Vec<f32>]) -> Vec<f32> {
    let mut sum = parts[0].clone();
    for part in &parts[1..] {
        for (s, p) in sum.iter_mut().zip(part) {
            *s += p;
        }
    }
    sum
}

const SIZES: [usize; 11] = [
    1,
    2,
    255,
    1025,
    3072,
    16_384,
    16_385,
    65_536,
    2 * 1024 * 1024 + 5,
    4 * 1024 * 1024 + 33,
    4096 * 3072,
];

#[test]
fn a_sum_is_the_hosts_to_the_bit_on_every_rank() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    // What each rank gives, for the longest; a shorter one is its beginning.
    let parts: Vec<Vec<f32>> = (0..4).map(|r| floats(r, SIZES[SIZES.len() - 1])).collect();
    let sums: Vec<Vec<f32>> = (1..=4).map(|n| sum(&parts[..n])).collect();
    for path in PATHS {
        for ranks in 1..=4 {
            let mut team = team(ranks, cards, &on(path));
            team.run(|rank, ()| {
                let me = rank.comm.rank();
                assert_eq!(rank.comm.size(), ranks);
                let direct = path == CommPath::Auto || ranks == 1;
                assert!(direct || !rank.comm.is_direct());
                for len in SIZES {
                    // Not at the start of the buffer, with a guard behind.
                    let mut host = vec![7.0; 3];
                    host.extend_from_slice(&parts[me][..len]);
                    host.push(9.0);
                    let mut x = Cuda::upload(&rank.stream, &host)?;
                    rank.comm.all_reduce_sum(&mut x, 3, len)?;
                    let got = read(rank, &x)?;
                    let wrong = differs(&got[3..3 + len], &sums[ranks - 1][..len]);
                    assert_eq!(wrong, None, "{len} over {ranks}, {path:?}, on {me}");
                    assert_eq!((&got[..3], got[3 + len]), (&[7.0; 3][..], 9.0));
                }
                Ok::<_, CommError>(())
            })
            .unwrap_or_else(|e| panic!("{ranks} ranks, {path:?}: {e}"));
        }
    }
}

/// Of what each rank's elements round to in binary16, and by itself a card
/// leaves its own alone.
#[test]
fn a_half_sum_is_that_of_the_rounded_on_every_rank() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    let sizes = [2, 256, 3072, 9 * 3072, 1024 * 1024 + 34, 2048 * 3072];
    let parts: Vec<Vec<f32>> = (0..4).map(|r| floats(r, 2048 * 3072)).collect();
    let round = |v: &Vec<f32>| -> Vec<f32> {
        let round = |&v: &f32| half::f16::from_f32(v).to_f32();
        v.iter().map(round).collect()
    };
    let rounded: Vec<Vec<f32>> = parts.iter().map(round).collect();
    for path in PATHS {
        for ranks in 1..=4 {
            let want = match ranks {
                1 => parts[0].clone(),
                _ => sum(&rounded[..ranks]),
            };
            let mut team = team(ranks, cards, &on(path));
            team.run(|rank, ()| {
                let me = rank.comm.rank();
                for len in sizes {
                    let mut host = vec![7.0; 4];
                    host.extend_from_slice(&parts[me][..len]);
                    host.push(9.0);
                    let mut x = Cuda::upload(&rank.stream, &host)?;
                    rank.comm.all_reduce_sum_half(&mut x, 4, len)?;
                    // Another kind of exchange takes the same mailboxes.
                    rank.comm.all_reduce_sum(&mut x, 0, 2)?;
                    let got = read(rank, &x)?;
                    let wrong = differs(&got[4..4 + len], &want[..len]);
                    assert_eq!(wrong, None, "{len} over {ranks}, {path:?}, on {me}");
                    assert_eq!((&got[2..4], got[4 + len]), (&[7.0; 2][..], 9.0));
                }
                Ok::<_, CommError>(())
            })
            .unwrap_or_else(|e| panic!("{ranks} ranks, {path:?}: {e}"));
        }
    }
}

/// Runs of a sum that copy engines carry, two on the way at a time: what
/// [`a_half_sum_is_that_of_the_rounded_on_every_rank`] asks, more runs than
/// the mailboxes have slots, and each card at its own speed.
#[test]
fn a_sum_by_runs_is_that_of_the_rounded_on_every_rank() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    const RUNS: [usize; 7] = [3072, 768 * 3072, 8, 512 * 3072, 512 * 3072, 24, 129 * 3072];
    let whole: usize = RUNS.iter().sum();
    let parts: Vec<Vec<half::f16>> = (0..4)
        .map(|r| {
            let of = floats(r, whole);
            of.iter().map(|&v| half::f16::from_f32(v)).collect()
        })
        .collect();
    let rounded: Vec<Vec<f32>> = parts
        .iter()
        .map(|part| part.iter().map(|v| v.to_f32()).collect())
        .collect();
    // A block that waits keeps its place on its card, and those of three
    // ranks can fill one: a fourth there would not get to what they wait for.
    let most = if cards == 1 { 3 } else { 4 };
    for path in PATHS {
        for ranks in 2..=most {
            let want = sum(&rounded[..ranks]);
            let config = on(path).with_runs(768 * 3072);
            let mut team = team(ranks, cards, &config);
            team.run(|rank, ()| {
                let (me, comm) = (rank.comm.rank(), &rank.comm);
                assert_eq!(comm.run_room(), 768 * 3072);
                let mine: Vec<u16> = parts[me].iter().map(|v| v.to_bits()).collect();
                let part = Cuda::upload(&rank.stream, &mine)?;
                for round in 0..3 {
                    let mut out = Cuda::upload(&rank.stream, &vec![7.0f32; whole + 8])?;
                    let mut taken = 0;
                    let take = |out: &mut _, i: usize| {
                        let at = RUNS[..i].iter().sum::<usize>();
                        comm.take_run(&part, at, out, at, RUNS[i])
                    };
                    let mut at = 0;
                    for (i, len) in RUNS.into_iter().enumerate() {
                        if i - taken == RUNS_AHEAD as usize {
                            take(&mut out, taken)?;
                            taken += 1;
                        }
                        if (me + round) % 2 == 0 {
                            std::thread::sleep(std::time::Duration::from_millis(3));
                        }
                        comm.send_run(&part, at, len)?;
                        at += len;
                    }
                    // One more would be written over what is not taken.
                    assert!(comm.send_run(&part, 0, 8).is_err());
                    (taken..RUNS.len()).try_for_each(|i| take(&mut out, i))?;
                    assert!(take(&mut out, 0).is_err(), "nothing is left to take");
                    // Another kind of exchange takes the same mailboxes.
                    comm.all_reduce_sum(&mut out, whole, 2)?;
                    let got = read(rank, &out)?;
                    let wrong = differs(&got[..whole], &want);
                    assert_eq!(wrong, None, "{ranks} ranks, {path:?}, on {me}");
                    assert_eq!(
                        got[whole..whole + 3],
                        [7.0 * ranks as f32, 7.0 * ranks as f32, 7.0]
                    );
                }
                Ok::<_, CommError>(())
            })
            .unwrap_or_else(|e| panic!("{ranks} ranks, {path:?}: {e}"));
        }
    }
}

/// Two cards that each need the sum of their own rows alone send each other
/// those, of different lengths, and rows they have made: as many runs each
/// way, some of nothing, with a card that is late now and then.
#[test]
fn two_cards_sum_their_own_rows_and_swap_them() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    const ROW: usize = 3072;
    // What the first card has, in the order the second sends its parts of
    // it, and what the second has.
    const SHARES: [[(usize, usize); 4]; 2] = [
        [(0, 512), (512, 256), (0, 0), (0, 0)],
        [(1536, 512), (1024, 512), (768, 256), (0, 0)],
    ];
    let whole = 2048 * ROW;
    let parts: Vec<Vec<half::f16>> = (0..2)
        .map(|r| {
            let of = floats(r, whole);
            of.iter().map(|&v| half::f16::from_f32(v)).collect()
        })
        .collect();
    let want: Vec<f32> = (0..whole)
        .map(|i| parts[0][i].to_f32() + parts[1][i].to_f32())
        .collect();
    for path in PATHS {
        let config = on(path).with_runs(768 * ROW);
        let mut team = team(2, cards, &config);
        team.run(|rank, ()| {
            let (me, comm) = (rank.comm.rank(), &rank.comm);
            let mine: Vec<u16> = parts[me].iter().map(|v| v.to_bits()).collect();
            let part = Cuda::upload(&rank.stream, &mine)?;
            for round in 0..5 {
                let mut out = Cuda::upload(&rank.stream, &vec![7.0f32; whole])?;
                if (me + round) % 2 == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(3));
                }
                for (at, len) in SHARES[1 - me] {
                    comm.send_run(&part, at * ROW, len * ROW)?;
                }
                assert!(comm.send_run(&part, 0, 0).is_err(), "over one not taken");
                for (at, len) in SHARES[me] {
                    comm.take_run(&part, at * ROW, &mut out, at * ROW, len * ROW)?;
                }
                let got = read(rank, &out)?;
                let own = [0..768 * ROW, 768 * ROW..whole][me].clone();
                assert_eq!(
                    differs(&got[own.clone()], &want[own]),
                    None,
                    "{path:?} on {me}"
                );
                let other = [768 * ROW..whole, 0..768 * ROW][me].clone();
                assert!(got[other].iter().all(|&v| v == 7.0), "{path:?} on {me}");
                // Then the sums, by halves of a run: a row in fp32 is twice
                // as long.
                let half = |(at, len): (usize, usize), second: bool| match second {
                    true => ((at + len / 2) * ROW, len / 2 * ROW),
                    false => (at * ROW, len / 2 * ROW),
                };
                for (mine, other) in SHARES[me].into_iter().zip(SHARES[1 - me]) {
                    for second in [false, true] {
                        let ((from, len), (to, other)) = (half(mine, second), half(other, second));
                        comm.send_rows(&out, from, len)?;
                        comm.take_rows(&mut out, to, other)?;
                    }
                }
                let got = read(rank, &out)?;
                assert_eq!(differs(&got, &want), None, "{path:?} on {me}");
            }
            Ok::<_, CommError>(())
        })
        .unwrap_or_else(|e| panic!("{path:?}: {e}"));
    }
}

#[test]
fn a_gather_and_a_broadcast_leave_the_same_everywhere() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    let of = |rank: usize, i: usize| (rank as u64) << 40 | i as u64;
    for path in PATHS {
        for ranks in 1..=4 {
            let mut team = team(ranks, cards, &on(path));
            team.run(|rank, ()| {
                let me = rank.comm.rank();
                for len in [1, 7, 4096, 40_000, 1_300_000] {
                    // Two words an element.
                    let mut host = vec![u64::MAX; 1 + ranks * len];
                    for i in 0..len {
                        host[1 + me * len + i] = of(me, i);
                    }
                    let mut x = Cuda::upload(&rank.stream, &host)?;
                    rank.comm.all_gather(&mut x, 1, len)?;
                    let got = read(rank, &x)?;
                    assert_eq!(got[0], u64::MAX);
                    let wrong = (0..ranks * len).find(|&i| got[1 + i] != of(i / len, i % len));
                    assert_eq!(
                        wrong, None,
                        "gather of {len} over {ranks}, {path:?}, on {me}"
                    );

                    for root in 0..ranks {
                        let host: Vec<i32> = (0..len + 1).map(|i| (me * len + i) as i32).collect();
                        let mut x = Cuda::upload(&rank.stream, &host)?;
                        rank.comm.broadcast(&mut x, 1, len, root)?;
                        let got = read(rank, &x)?;
                        assert_eq!(got[0], host[0]);
                        let wrong = (1..=len).find(|&i| got[i] != (root * len + i) as i32);
                        assert_eq!(
                            wrong, None,
                            "{len} from {root} of {ranks}, {path:?}, on {me}"
                        );
                    }
                }
                Ok::<_, CommError>(())
            })
            .unwrap_or_else(|e| panic!("{ranks} ranks, {path:?}: {e}"));
        }
    }
}

/// Pieces of a prompt through a layer split: each rank takes a piece from
/// the one before, adds its own to it and passes it on.
#[test]
fn passes_arrive_in_order_whatever_their_length() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    // More than a slot holds, and less than a block.
    let lengths = [12_288, 100, 700_000, 1, 65_536, 65_537, 12_288, 262_144, 5];
    for path in PATHS {
        for (ranks, slots) in [(1, 2), (2, 1), (2, 2), (3, 2), (4, 3)] {
            let config = CommConfig {
                path,
                ..CommConfig::layer(200_000, slots)
            };
            let mut team = team(ranks, cards, &config);
            let results = team
                .run(|rank, ()| {
                    let me = rank.comm.rank();
                    let mut got = Vec::new();
                    for (piece, &len) in lengths.iter().cycle().take(40).enumerate() {
                        let mine = floats(me * 1000 + piece, len);
                        // The sum of what came and this rank's own.
                        let mut x = Cuda::alloc_zeros::<f32>(&rank.stream, 2 * len)?;
                        rank.comm.recv_prev(&mut x, 0, len)?;
                        let mut host = read(rank, &x)?;
                        for (h, m) in host.iter_mut().zip(&mine) {
                            *h += m;
                        }
                        Cuda::copy_from_host(&rank.stream, &host[..len], &mut x, len)?;
                        rank.comm.send_next(&x, len, len)?;
                        if rank.comm.is_last() {
                            got.push(host[..len].to_vec());
                        }
                    }
                    Ok::<_, CommError>(got)
                })
                .unwrap_or_else(|e| panic!("{ranks} ranks, {path:?}: {e}"));
            for (piece, got) in results[ranks - 1].iter().enumerate() {
                let len = lengths[piece % lengths.len()];
                let mut want = vec![0.0; len];
                for rank in 0..ranks {
                    for (w, v) in want.iter_mut().zip(floats(rank * 1000 + piece, len)) {
                        *w += v;
                    }
                }
                assert_eq!(
                    differs(got, &want),
                    None,
                    "piece {piece}, {ranks} ranks, {path:?}"
                );
            }
        }
    }
}

/// The first card goes on while the next is busy, for as many passes as the
/// team holds.
#[test]
fn a_send_does_not_wait_for_its_receive() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    let mut team = team(2, cards, &CommConfig::layer(50_000, 2));
    team.run(|rank, ()| {
        let mut x = Cuda::upload(&rank.stream, &floats(rank.comm.rank(), 50_000))?;
        if rank.comm.is_first() {
            let start = Instant::now();
            rank.comm.send_next(&x, 0, 50_000)?;
            rank.comm.send_next(&x, 0, 50_000)?;
            Cuda::synchronize(&rank.stream)?;
            let took = start.elapsed();
            assert!(took < Duration::from_millis(250), "sent in {took:?}");
        } else {
            std::thread::sleep(Duration::from_millis(500));
            for _ in 0..2 {
                rank.comm.recv_prev(&mut x, 0, 50_000)?;
                let got = read(rank, &x)?;
                assert_eq!(differs(&got, &floats(0, 50_000)), None);
            }
        }
        Ok::<_, CommError>(())
    })
    .unwrap();
}

/// One of a random sequence of operations that every rank draws alike.
#[derive(Clone, Copy)]
enum Step {
    Sum(usize, usize),
    Gather(usize),
    Broadcast(usize, usize, usize),
    Pass(usize),
    /// Free the scratch buffer and allocate another.
    Allocate(usize),
}

/// What `step` makes of the ranks' buffers, on the host.
fn on_host(step: Step, x: &mut [Vec<f32>]) {
    let ranks = x.len();
    match step {
        Step::Sum(at, len) => {
            let parts: Vec<Vec<f32>> = x.iter().map(|x| x[at..at + len].to_vec()).collect();
            let sum = sum(&parts);
            // Kept from growing without end, as on the device below.
            x.iter_mut()
                .for_each(|x| x[at..at + len].copy_from_slice(&sum));
        }
        Step::Gather(len) => {
            for from in 0..ranks {
                let part = x[from][from * len..][..len].to_vec();
                x.iter_mut()
                    .for_each(|x| x[from * len..][..len].copy_from_slice(&part));
            }
        }
        Step::Broadcast(at, len, root) => {
            let part = x[root][at..at + len].to_vec();
            x.iter_mut()
                .for_each(|x| x[at..at + len].copy_from_slice(&part));
        }
        Step::Pass(len) => {
            let before: Vec<Vec<f32>> = x.iter().map(|x| x[..len].to_vec()).collect();
            for (x, sent) in x.iter_mut().skip(1).zip(&before) {
                x[..len].copy_from_slice(sent);
            }
        }
        Step::Allocate(_) => {}
    }
}

fn on_device(
    step: Step,
    rank: &Rank,
    x: &mut <Cuda as Backend>::Buffer<f32>,
    scratch: &mut <Cuda as Backend>::Buffer<f32>,
) -> Result<(), CommError> {
    match step {
        Step::Sum(at, len) => rank.comm.all_reduce_sum(x, at, len),
        Step::Gather(len) => rank.comm.all_gather(x, 0, len),
        Step::Broadcast(at, len, root) => rank.comm.broadcast(x, at, len, root),
        Step::Pass(len) => {
            rank.comm.send_next(x, 0, len)?;
            rank.comm.recv_prev(x, 0, len)
        }
        Step::Allocate(len) => {
            *scratch = Cuda::alloc_zeros(&rank.stream, len)?;
            Ok(())
        }
    }
}

#[test]
fn thousands_of_mixed_operations_back_to_back() {
    const LEN: usize = 400_000;
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    for path in PATHS {
        for (ranks, count) in [(2, 6000), (3, 2000), (4, 2000)] {
            let mut draw = Values(1234 + ranks as u64);
            let steps: Vec<Step> = (0..count)
                .map(|_| {
                    // Mostly small, as a decode step's are.
                    let most = if draw.below(20) == 0 { LEN } else { 9000 };
                    let len = 1 + draw.below(most);
                    let at = draw.below(LEN - len + 1);
                    match draw.below(9) {
                        0 => Step::Gather(len.div_ceil(ranks)),
                        1 => Step::Broadcast(at, len, draw.below(ranks)),
                        2 => Step::Pass(len),
                        3 => Step::Allocate(len),
                        _ => Step::Sum(at, len),
                    }
                })
                .collect();
            let given: Vec<Vec<f32>> = (0..ranks).map(|r| floats(r, LEN)).collect();
            let config = CommConfig {
                path,
                ..CommConfig::layer(LEN, 2)
            };
            let mut team = team(ranks, cards, &config);
            let start = Instant::now();
            let got = team
                .run(|rank, ()| {
                    let mut x = Cuda::upload(&rank.stream, &given[rank.comm.rank()])?;
                    let mut scratch = Cuda::alloc_zeros(&rank.stream, 1)?;
                    for &step in &steps {
                        on_device(step, rank, &mut x, &mut scratch)?;
                    }
                    read(rank, &x)
                })
                .unwrap_or_else(|e| panic!("{ranks} ranks, {path:?}: {e}"));
            println!(
                "{count} over {ranks} ranks, {path:?}: {:?}",
                start.elapsed()
            );
            let mut want = given;
            steps.iter().for_each(|&step| on_host(step, &mut want));
            for (rank, (got, want)) in got.iter().zip(&want).enumerate() {
                // Sums of sums overflow in the end, and one NaN is any other.
                let same =
                    |(g, w): (&f32, &f32)| g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
                let wrong = got.iter().zip(want).position(|pair| !same(pair));
                assert_eq!(wrong, None, "rank {rank} of {ranks}, {path:?}");
            }
        }
    }
}

/// Counts are kept on the device, so a captured exchange is one more each
/// time it is replayed.
#[test]
fn a_captured_sum_replays() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    let mut team = team(2, cards, &CommConfig::tensor());
    let got = team
        .run(|rank, ()| {
            let mut x = Cuda::upload(&rank.stream, &vec![1.0f32; 100_000])?;
            Cuda::synchronize(&rank.stream)?;
            Cuda::begin_capture(&rank.stream, CaptureScope::ThreadLocal)?;
            let small = rank.comm.all_reduce_sum(&mut x, 0, 3072);
            let large = rank.comm.all_reduce_sum(&mut x, 3072, 96_928);
            let graph = Cuda::end_capture(&rank.stream)?.expect("two launches");
            small.and(large)?;
            for _ in 0..20 {
                Cuda::launch_graph(&graph)?;
            }
            // One submitted between replays keeps its place.
            rank.comm.all_reduce_sum(&mut x, 0, 3072)?;
            Cuda::launch_graph(&graph)?;
            read(rank, &x)
        })
        .unwrap();
    for got in got {
        assert!(got[..3072].iter().all(|&v| v == 22f32.exp2()));
        assert!(got[3072..].iter().all(|&v| v == 21f32.exp2()));
    }
}

#[derive(Debug)]
enum Failure {
    Comm(CommError),
    Mine(usize),
}

impl From<CommError> for Failure {
    fn from(e: CommError) -> Self {
        Self::Comm(e)
    }
}

/// What it takes to see one rank's `x` summed with the others'.
fn summed(rank: &Rank) -> Result<f32, Failure> {
    let mut x = Cuda::upload(&rank.stream, &[1.0f32; 100]).map_err(CommError::from)?;
    rank.comm.all_reduce_sum(&mut x, 0, 100)?;
    Ok(read(rank, &x)?[99])
}

#[test]
fn an_error_releases_the_ranks_that_wait_and_the_team_goes_on() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    for path in PATHS {
        for ranks in [2, 3] {
            let mut team = team(ranks, cards, &on(path));
            for round in 0..5 {
                let failing = round % ranks;
                let start = Instant::now();
                let error = team
                    .run(|rank, ()| {
                        summed(rank)?;
                        if rank.comm.rank() == failing {
                            // The others are waiting by now, on the device.
                            std::thread::sleep(Duration::from_millis(20));
                            return Err(Failure::Mine(round));
                        }
                        summed(rank)
                    })
                    .expect_err("one rank fails");
                assert_eq!(error.rank, failing);
                assert!(matches!(error.cause, Cause::Failed(Failure::Mine(r)) if r == round));
                assert!(start.elapsed() < Duration::from_secs(5));
                let sums = team.run(|rank, ()| summed(rank)).expect("it goes on");
                assert_eq!(sums, vec![ranks as f32; ranks]);
            }
        }
    }
}

#[test]
fn a_panic_releases_the_ranks_that_wait_and_stops_the_team() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    let mut team = team(2, cards, &CommConfig::tensor());
    let error = team
        .run(|rank, ()| {
            assert!(rank.comm.is_first(), "this rank is not the first");
            summed(rank)
        })
        .expect_err("one rank panics");
    assert_eq!(error.rank, 1);
    assert!(matches!(error.cause, Cause::Panicked(what) if what.contains("not the first")));
    let after = team.run(|rank, ()| summed(rank)).expect_err("it stopped");
    assert!(matches!(after.cause, Cause::Stopped));
}

#[test]
fn ranks_out_of_step_are_noticed() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    let config = CommConfig {
        patience: Duration::from_millis(200),
        ..CommConfig::tensor()
    };
    let mut team = team(2, cards, &config);
    let error = team
        .run(|rank, ()| {
            if rank.comm.is_first() {
                summed(rank)?;
            }
            Ok(())
        })
        .expect_err("the first waits for nothing");
    assert!(matches!(
        error.cause,
        Cause::Failed(Failure::Comm(CommError::Late {
            rank: 0,
            waited_for: 1
        }))
    ));
    assert_eq!(team.run(|rank, ()| summed(rank)).unwrap(), [2.0, 2.0]);
}

#[test]
fn a_card_that_is_not_there_fails_the_team() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    let made = Team::new(&[0, cards + 7], &CommConfig::tensor(), |_| {
        Ok::<_, CommError>(())
    });
    assert_eq!(made.err().expect("no such card").rank, 1);
    let made = Team::<()>::new(&[], &CommConfig::tensor(), |_| Ok::<_, CommError>(()));
    assert!(made.is_err());
}

#[test]
fn a_card_by_itself_has_nothing_to_do() {
    let Some((_cards, _exclusive)) = cards() else {
        return;
    };
    let comm = Comm::solo();
    assert!(comm.is_first() && comm.is_last() && comm.check().is_ok());
    let rank = Rank::solo(0).unwrap();
    let mut x = Cuda::upload(&rank.stream, &[1.0f32, 2.0]).unwrap();
    rank.comm.all_reduce_sum(&mut x, 0, 2).unwrap();
    rank.comm.all_gather(&mut x, 0, 2).unwrap();
    rank.comm.broadcast(&mut x, 0, 2, 0).unwrap();
    rank.comm.send_next(&x, 0, 2).unwrap();
    rank.comm.recv_prev(&mut x, 0, 2).unwrap();
    assert_eq!(Cuda::download(&rank.stream, &x).unwrap(), [1.0, 2.0]);
}

/// Messages from one card to the next, each written over behind its send and
/// sent before the last was looked at, the receiver a message behind on a
/// queue of its own.
#[test]
fn a_link_carries_each_message_whole_and_in_order() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    const LEN: usize = 1 << 20;
    const MESSAGES: usize = 6;
    let open = |rank: usize| Cuda::new_stream(&Cuda::open(rank % cards).unwrap()).unwrap();
    let (from, to) = (open(0), open(1));
    for path in PATHS {
        let link = Link::new(&from, &to, 4 * LEN, path).unwrap();
        println!("{path:?}: card to card {}", link.is_direct());
        assert!(link.is_direct() || cards > 1 || path == CommPath::Host);
        let sent: Vec<Vec<f32>> = (0..MESSAGES).map(|m| floats(m, LEN - m)).collect();
        let on_card: Vec<_> = sent
            .iter()
            .map(|m| Cuda::upload(&from, m).unwrap())
            .collect();
        let mut message = Cuda::alloc_zeros::<f32>(&from, LEN).unwrap();
        let mut inbox = Cuda::alloc_zeros::<f32>(&to, LEN).unwrap();
        let mut kept: Vec<_> = (0..MESSAGES)
            .map(|_| Cuda::alloc_zeros::<f32>(&to, LEN).unwrap())
            .collect();
        let mut busy = Cuda::alloc_zeros::<f32>(&to, 64 * LEN).unwrap();
        for (m, kept) in kept.iter_mut().enumerate() {
            let len = LEN - m;
            Cuda::copy(&from, &on_card[m], 0, &mut message, 0, len).unwrap();
            link.send(&message, len).unwrap();
            Cuda::zero(&from, &mut message).unwrap();
            for _ in 0..8 {
                Cuda::zero(&to, &mut busy).unwrap();
            }
            link.receive(&mut inbox, len).unwrap();
            Cuda::copy(&to, &inbox, 0, kept, 0, len).unwrap();
        }
        for (m, (kept, sent)) in kept.iter().zip(&sent).enumerate() {
            let got = Cuda::download(&to, kept).unwrap();
            assert_eq!(differs(&got[..sent.len()], sent), None, "message {m}");
            assert!(got[sent.len()..].iter().all(|&v| v == 0.0));
        }
    }
}

/// Two streams, of two cards where there are as many.
fn two_streams(cards: usize) -> [<Cuda as Backend>::Stream; 2] {
    let first = Cuda::open(0).expect("the first card opens");
    let second = match cards {
        1 => Cuda::new_stream(&first),
        _ => Ok(Cuda::default_stream(
            &Cuda::open(1).expect("the second card opens"),
        )),
    };
    [
        Cuda::default_stream(&first),
        second.expect("a second stream"),
    ]
}

/// One thread submits both ends of each exchange, one after the other.
#[test]
fn one_thread_drives_both_ends_of_a_pair() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    let streams = two_streams(cards);
    let ends = [&streams[0], &streams[1]];
    const LEN: usize = 3 * 4096;
    for path in PATHS {
        let pair = Pair::new(ends, &on(path)).expect("the cards join");
        let half = |v: f32| half::f16::from_f32(v).to_f32();
        for round in 0..20 {
            let parts = [0, 1].map(|rank| floats(2 * round + rank, LEN));
            let up = |rank: usize| Cuda::upload(ends[rank], &parts[rank]).unwrap();
            let (mut sums, mut halves, mut rows) = (
                [up(0), up(1)],
                [up(0), up(1)],
                // Each has its own half in place.
                [up(0), up(1)],
            );
            for (rank, buffer) in sums.iter_mut().enumerate() {
                pair.end(rank).all_reduce_sum(buffer, 0, LEN).unwrap();
            }
            for (rank, buffer) in halves.iter_mut().enumerate() {
                pair.end(rank).all_reduce_sum_half(buffer, 0, LEN).unwrap();
            }
            for (rank, buffer) in rows.iter_mut().enumerate() {
                pair.end(rank).all_gather(buffer, 0, LEN / 2).unwrap();
            }
            let want = sum(&parts);
            let rounded = parts
                .each_ref()
                .map(|p| p.iter().map(|&v| half(v)).collect());
            let want_half = sum(&rounded);
            let mut want_rows = parts[0][..LEN / 2].to_vec();
            want_rows.extend(&parts[1][LEN / 2..]);
            for (rank, stream) in ends.into_iter().enumerate() {
                Cuda::synchronize(stream).unwrap();
                let read = |b: &<Cuda as Backend>::Buffer<f32>| Cuda::download(stream, b).unwrap();
                assert_eq!(differs(&read(&sums[rank]), &want), None);
                assert_eq!(differs(&read(&halves[rank]), &want_half), None);
                assert_eq!(differs(&read(&rows[rank]), &want_rows), None);
                pair.end(rank).check().unwrap();
            }
        }
    }
}

/// An end that never gets its other half is let go, and the pair goes on.
#[test]
fn a_pair_that_lost_an_end_starts_over() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    let streams = two_streams(cards);
    let ends = [&streams[0], &streams[1]];
    let pair = Pair::new(ends, &CommConfig::tensor()).expect("the cards join");
    for round in 0..3 {
        let parts = [0, 1].map(|rank| floats(2 * round + rank, 64));
        let up = |rank: usize| Cuda::upload(ends[rank], &parts[rank]).unwrap();
        let mut lost = up(round % 2);
        (pair.end(round % 2))
            .all_reduce_sum(&mut lost, 0, 64)
            .unwrap();
        pair.reset().expect("both cards come to rest");
        let mut both = [up(0), up(1)];
        for (rank, buffer) in both.iter_mut().enumerate() {
            pair.end(rank).all_reduce_sum(buffer, 0, 64).unwrap();
        }
        for (rank, stream) in ends.into_iter().enumerate() {
            Cuda::synchronize(stream).unwrap();
            let got = Cuda::download(stream, &both[rank]).unwrap();
            assert_eq!(differs(&got, &sum(&parts)), None);
            pair.end(rank).check().unwrap();
        }
    }
}

#[test]
fn messages_have_numbers_of_their_own_each_way() {
    let Some((cards, _exclusive)) = cards() else {
        return;
    };
    let streams = two_streams(cards);
    let ends = [&streams[0], &streams[1]];
    for path in PATHS {
        let wires = Wires::new(ends, [64, 1000], path).expect("the cards join");
        assert!(path == CommPath::Auto || !wires.is_direct());
        let (a, b, back) = (wires.next(1, 1000), wires.next(1, 8), wires.next(0, 64));
        assert!(a.leave != b.leave && a.take != b.take && a.leave != back.leave);
        wires.check().unwrap();
        // What an end leaves is not what it takes, nor what the other leaves.
        let swaps = Swaps::new(ends, 64, path).expect("the cards join");
        for _ in 0..9 {
            let [first, second] = [0, 1].map(|end| swaps.next(end, 64));
            assert!(first.0 != second.0 && first.1 != second.1);
        }
        swaps.next(0, 64);
        swaps.reset().expect("nothing waits");
        swaps.check().unwrap();
    }
    assert_eq!(Wires::bytes_for([1, 17]), [4 * 16 * 8, 4 * 32 * 8]);
    assert_eq!(Swaps::bytes_for(17), 4 * 32 * 8);
}
