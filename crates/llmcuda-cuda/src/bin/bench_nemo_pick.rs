//! NemoChonk's picks alone: which positions each row of a pass reads, deep
//! into its sequence. Of a few rows, or of a prompt's (`wide`).
//!
//! ```sh
//! CUDA_VISIBLE_DEVICES=1,2 cargo run --release -p llmcuda-cuda --bin bench_nemo_pick \
//!     [at=32768,131072,520000] [rows=1,2,4,1+1+1,2+2+2] [wide=1024] [rounds=15]
//! ```
//!
//! `rows` are passes, the rows of each of a pass's sequences. Keys and queries
//! are made up. The time is the host's for eight picks one after another,
//! the median of the rounds: a walk over all of a sequence's keys on one card,
//! and half of it on each of two, if there are two. Their picks are compared.
//! `wide` is a prompt's rows in place of those, on the first card alone, and a
//! checksum of the picks is printed, for another build's to be held against.

use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::comm::Swaps;
use llmcuda_cuda::kernels::nemo::{
    Attend, CacheRow, HalfWalk, INDEX_DIM, INDEX_HEADS, KeyValue, NemoKernels, RowAt,
};
use llmcuda_cuda::{CommPath, Cuda};
use tracing::{info, warn};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const TOGETHER: usize = 8;
const BUDGET: usize = 2048;
/// Rows and sequences of a pass at most.
const ROWS: usize = 6;

struct Card {
    stream: Arc<CudaStream>,
    k: NemoKernels,
    /// Each sequence's keys.
    keys: Vec<CudaSlice<u16>>,
    q: CudaSlice<f32>,
    w: CudaSlice<f32>,
    lists: CudaSlice<f32>,
    sel: CudaSlice<i32>,
}

/// Numbers around zero that look like nothing in particular.
fn numbers(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 40) as f32 / (1u32 << 24) as f32 - 0.5
    };
    (0..n).map(|_| next() + next() + next()).collect()
}

impl Card {
    fn new(device: usize, sequences: usize, positions: usize) -> Res<Self> {
        let stream = Cuda::default_stream(&Cuda::open(device)?);
        let keys = numbers(positions * INDEX_DIM, 77).into_iter();
        let keys: Vec<u16> = keys.map(|v| half::f16::from_f32(v).to_bits()).collect();
        // Each in memory of its own, to be read from there.
        let keys = (0..sequences).map(|_| Ok(Cuda::upload(&stream, &keys)?));
        let keys = keys.collect::<Res<_>>()?;
        Ok(Self {
            k: NemoKernels::new(stream.context())?,
            keys,
            q: Cuda::upload(&stream, &numbers(ROWS * INDEX_HEADS * INDEX_DIM, 5))?,
            w: Cuda::upload(&stream, &[0.7; ROWS * INDEX_HEADS])?,
            lists: Cuda::alloc_zeros(&stream, NemoKernels::few_lists(ROWS))?,
            sel: Cuda::alloc_zeros(&stream, ROWS * BUDGET)?,
            stream,
        })
    }

    fn rows(&self, pass: &[usize], at: usize) -> Vec<RowAt> {
        let of = |(keys, &rows): (&CudaSlice<u16>, &usize)| {
            let kv = KeyValue {
                row: CacheRow::F16,
                keys: 0,
                values: 0,
                index: Cuda::address(keys, &self.stream).raw(),
                capacity: at + ROWS,
            };
            (0..rows).map(move |r| RowAt { kv, at: at + r })
        };
        self.keys.iter().zip(pass).flat_map(of).collect()
    }

    fn pick(&mut self, rows: &[RowAt], half: Option<HalfWalk>) -> Res<()> {
        self.stream.context().bind_to_thread()?;
        let (s, lists, sel) = (&self.stream, &mut self.lists, &mut self.sel);
        // SAFETY: the keys were made for every position of the rows, and both
        // cards join in every exchange.
        unsafe { (self.k).select_each(s, &self.q, &self.w, rows, lists, sel, BUDGET, 0.04, half) }?;
        Ok(())
    }

    fn picked(&self, rows: usize) -> Res<Vec<i32>> {
        let mut sel = Cuda::download(&self.stream, &self.sel)?;
        sel.truncate(rows * BUDGET);
        Ok(sel)
    }
}

/// Ms a layer that the picks of a prompt's `rows` at `at` take, and a checksum
/// of them.
fn wide(card: &Card, at: usize, rows: usize, rounds: usize) -> Res<(f64, u64)> {
    let s = &card.stream;
    s.context().bind_to_thread()?;
    let q = Cuda::upload(s, &numbers(rows * INDEX_HEADS * INDEX_DIM, 5))?;
    let w = Cuda::upload(s, &vec![0.7; rows * INDEX_HEADS])?;
    let mut q16 = Cuda::alloc_zeros(s, rows * INDEX_HEADS * INDEX_DIM)?;
    let mut lists = Cuda::alloc_zeros(s, NemoKernels::few_lists(rows).max(at + rows))?;
    let mut work = Cuda::alloc_zeros(s, NemoKernels::pick_workspace(1))?;
    let mut sel = Cuda::alloc_zeros(s, rows * BUDGET)?;
    let kv = KeyValue {
        row: CacheRow::F16,
        keys: 0,
        values: 0,
        index: Cuda::address(&card.keys[0], s).raw(),
        capacity: at + rows,
    };
    let pass = Attend {
        first: at,
        rows,
        budget: BUDGET,
    };
    let mut times = Vec::with_capacity(rounds);
    for round in 0..rounds + 3 {
        let started = Instant::now();
        for _ in 0..TOGETHER {
            // SAFETY: the keys were made for every position of the rows.
            unsafe {
                (card.k).select(
                    s, &q, &mut q16, &w, kv, &mut lists, &mut work, &mut sel, pass, 0.04,
                )
            }?;
        }
        Cuda::synchronize(s)?;
        if round >= 3 {
            times.push(started.elapsed().as_secs_f64() * 1e3 / TOGETHER as f64);
        }
    }
    times.sort_by(f64::total_cmp);
    let picks = Cuda::download(s, &sel)?;
    let sum = picks.iter().fold(0u64, |sum, &p| {
        (sum ^ p as u64)
            .wrapping_mul(0x0100_0000_01b3)
            .rotate_left(23)
    });
    Ok((times[times.len() / 2], sum))
}

fn main() -> Res<()> {
    let args = llmcuda_log::init_from_args();
    if !Cuda::available() {
        warn!("SKIPPED: no CUDA driver present");
        return Ok(());
    }
    let given = |name: &str, default: &str| {
        let of = |a: &String| Some(a.strip_prefix(name)?.strip_prefix('=')?.to_owned());
        args.iter().find_map(of).unwrap_or(default.to_owned())
    };
    let numbers = |list: &str, by: char| -> Res<Vec<usize>> {
        Ok(list
            .split(by)
            .map(str::parse)
            .collect::<Result<Vec<_>, _>>()?)
    };
    let depths = numbers(&given("at", "32768,131072,520000"), ',')?;
    let passes = given("rows", "1,2,4,1+1+1,2+2+2");
    let passes = passes.split(',').map(|pass| numbers(pass, '+'));
    let passes: Vec<Vec<usize>> = passes.collect::<Res<_>>()?;
    let rounds = numbers(&given("rounds", "15"), ',')?[0];
    let wides = given("wide", "0").parse::<usize>()?;
    let most = depths.iter().max().ok_or("no depth")? + ROWS.max(wides);
    let sequences = passes.iter().map(Vec::len).max().ok_or("no pass")?;
    let count = Cuda::device_count()?.min(2);
    let cards = (0..count).map(|device| Card::new(device, sequences, most));
    let mut cards: Vec<Card> = cards.collect::<Res<_>>()?;
    let swaps = match &cards[..] {
        [a, b] => Some(Swaps::new(
            [&a.stream, &b.stream],
            NemoKernels::picks_words(),
            CommPath::Auto,
        )?),
        _ => None,
    };
    if wides > 0 {
        for &at in &depths {
            let (ms, sum) = wide(&cards[0], at, wides, rounds)?;
            info!("at {at}, {wides} rows of a prompt: {ms:.2} ms a layer, picks {sum:016x}");
        }
        return Ok(());
    }
    for &at in &depths {
        for pass in &passes {
            let count: usize = pass.iter().sum();
            let rows: Vec<Vec<RowAt>> = cards.iter().map(|c| c.rows(pass, at)).collect();
            let mut line = String::new();
            let mut alone = Vec::new();
            for way in ["one card", "two"] {
                if way == "two" && swaps.is_none() {
                    continue;
                }
                let mut times = Vec::with_capacity(rounds);
                for round in 0..rounds + 3 {
                    let started = Instant::now();
                    for _ in 0..TOGETHER {
                        match (way, &swaps) {
                            ("two", Some(swaps)) => {
                                for (i, card) in cards.iter_mut().enumerate() {
                                    let (take, leave) = swaps.next(i, NemoKernels::picks_words());
                                    let half = HalfWalk {
                                        second: i == 1,
                                        take,
                                        leave,
                                    };
                                    card.pick(&rows[i], Some(half))?;
                                }
                            }
                            _ => cards[0].pick(&rows[0], None)?,
                        }
                    }
                    for card in &cards {
                        Cuda::synchronize(&card.stream)?;
                    }
                    if round >= 3 {
                        times.push(started.elapsed().as_secs_f64() * 1e6 / TOGETHER as f64);
                    }
                }
                times.sort_by(f64::total_cmp);
                line.push_str(&format!("  {way} {:.1}", times[times.len() / 2]));
                match way {
                    "one card" => alone = cards[0].picked(count)?,
                    "two" => {
                        for card in &cards {
                            if card.picked(count)? != alone {
                                return Err("two cards pick others".into());
                            }
                        }
                    }
                    _ => {}
                }
            }
            info!("at {at}, rows {pass:?}, us a layer:{line}");
        }
    }
    Ok(())
}
