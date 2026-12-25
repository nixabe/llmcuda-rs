//! Hy4.1-flash's drafter on the device, the published weights over a
//! stand-in for the target, against `llmcuda_kernels::hy4::dfly`.
//!
//! The target is random: caches, picks, hidden states, embeddings and a head
//! of the model's own sizes. So this says that a draft is computed as the
//! reference computes it, whole and shared by two cards; what the drafts are
//! worth only the real target says.
//!
//! Reads `LLMCUDA_HY4_DRAFTER`, the GGUF `tools/convert/hy4_dfly.py` writes
//! with `--type q8_0`, and SKIPS without it or a device: a skipped test is
//! not a passing one. The shared halves want two devices visible.
#![cfg(feature = "cuda")]

#[path = "hy4_common/mod.rs"]
mod common;

use cudarc::driver::CudaSlice;
use llmcuda_backend::{Backend, Collective, DeviceAddress};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::{CommConfig, Rank, Team};
use llmcuda_cuda::kernels::hy4::{Hy4Kernels, PICKS, RowFormat};
use llmcuda_cuda::kernels::hy4_dfly::{BLOCK, Drafted};
use llmcuda_cuda::kernels::hy4_trunk::TrunkKernels;
use llmcuda_cuda::kernels::lm_head::{LmHeadGeometry, LmHeadKernels};
use llmcuda_engine::models::hy_v4_flash::cuda::dfly::{Drafter, Job, Target};
use llmcuda_engine::models::hy_v4_flash::cuda::{HyError, Share};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::f16::{from_f16_bits, to_f16_bits};
use llmcuda_kernels::hy4::{KEY, POOL, dfly};
use llmcuda_kernels::mrope::MropePos;
use llmcuda_kernels::norm::rms_norm;
use llmcuda_kernels::quant::dequantize_row_q8_0;
use llmcuda_kernels::rng::Xorshift64Star as Rng;
use llmcuda_model::DflyConfig;

use common::{HIDDEN, VOCAB, embeddings, flash, head};

const TOKENS: usize = 7;
const LAYERS: usize = 5;
const Q8_ROW: usize = HIDDEN / 32 * 34;

/// Rows of the target's pass before a draft, and the one it goes on from,
/// the third from the last.
const PASS: usize = 20;
const SOURCE_ROW: usize = 17;

type Res<T> = Result<T, HyError>;

fn other(e: impl std::fmt::Display) -> HyError {
    HyError(e.to_string())
}

/// What the target left at one position.
struct Case {
    source: usize,
    last: u32,
    /// The last token's rotary time: of a longer sequence, one less by what
    /// an image in it has more tokens than lines and columns.
    time: u32,
    /// `[LAYERS][source + 1][KEY]` binary16.
    caches: Vec<Vec<u16>>,
    /// `[LAYERS][511]`
    picks: Vec<Vec<u32>>,
    hidden: Vec<f32>,
}

impl Case {
    fn random(rng: &mut Rng, source: usize) -> Self {
        let own = source / POOL;
        let cache = |rng: &mut Rng| {
            let rows = rng.vec_f32((source + 1) * KEY, -0.8, 0.8);
            rows.iter().map(|&v| to_f16_bits(v)).collect()
        };
        let caches = (0..LAYERS).map(|_| cache(rng)).collect();
        // Every so many pools, from another first one a layer.
        let picks = (0..LAYERS as u32).map(|l| {
            let step = (own / PICKS).max(1) as u32;
            let spare = own.saturating_sub(PICKS * step as usize) as u32;
            (0..PICKS.min(own) as u32)
                .map(|i| i * step + l.min(spare))
                .collect()
        });
        Self {
            source,
            time: match source {
                2_402 => 2_403 - 1_023,
                text => text as u32 + 1,
            },
            last: rng.next_u32_below(VOCAB as u32),
            caches,
            picks: picks.collect(),
            hidden: rng.vec_f32(HIDDEN, -1.7, 1.7),
        }
    }
}

/// The host's half: the target's two matrices, and a draft by the
/// reference.
struct Host {
    file: GgufFile,
    config: DflyConfig,
    embeddings: Vec<u8>,
    head: Vec<u8>,
}

struct Expected {
    states: Vec<f32>,
    drafted: Vec<dfly::Proposed>,
}

impl Host {
    fn embedding(&self, token: u32) -> Vec<f32> {
        let row = &self.embeddings[token as usize * Q8_ROW..][..Q8_ROW];
        dequantize_row_q8_0(row).expect("whole blocks")
    }

    fn logits(&self, row: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; VOCAB];
        let part = VOCAB.div_ceil(8);
        std::thread::scope(|scope| {
            for (out, head) in out
                .chunks_mut(part)
                .zip(self.head.chunks(part * HIDDEN * 2))
            {
                scope.spawn(move || {
                    for (out, w) in out.iter_mut().zip(head.as_chunks::<{ HIDDEN * 2 }>().0) {
                        let w = w.as_chunks::<2>().0.iter();
                        let w = w.map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16));
                        *out = w.zip(row).map(|(w, x)| w * x).sum();
                    }
                });
            }
        });
        out
    }

    fn draft(&self, w: &dfly::Weights, case: &Case) -> Expected {
        let eps = self.config.rms_eps;
        let mut x = dfly::fuse(
            &self.embedding(case.last),
            &self.embedding(self.config.mask_token),
            &case.hidden,
            TOKENS,
            &w.fusion(),
            eps,
        );
        let at: Vec<_> = (case.time..).take(TOKENS).map(MropePos::text).collect();
        for layer in 0..LAYERS {
            let cache: Vec<f32> = case.caches[layer]
                .iter()
                .map(|&b| from_f16_bits(b))
                .collect();
            let read = dfly::history(&cache, case.source, &case.picks[layer]);
            w.layer(layer).forward(&mut x, &read, &at, eps);
        }
        let rows = x.as_chunks::<HIDDEN>().0.iter();
        let states: Vec<f32> = rows
            .flat_map(|row| rms_norm(row, w.output_norm(), eps))
            .collect();
        let drafted = dfly::draft(
            &states,
            case.last,
            &w.correction(),
            &w.confidence(),
            eps,
            &|t| self.embedding(t),
            &|row| self.logits(row),
        );
        Expected { states, drafted }
    }
}

/// One card: the drafter, and what of the target it needs.
struct Card {
    trunk: TrunkKernels,
    attention: Hy4Kernels,
    head: LmHeadKernels,
    output: CudaSlice<u8>,
    drafter: Drafter,
}

impl Card {
    /// `shared`: whether the layers are divided over the cards too.
    fn new(rank: &Rank, host: &Host, shared: bool) -> Res<Self> {
        let (part, parts) = (rank.comm.rank(), rank.comm.size());
        let of = |part, parts| Share {
            layers: 0..LAYERS,
            part,
            parts,
        };
        let vocab = of(part, parts).vocab(VOCAB);
        let geometry = LmHeadGeometry {
            hidden: HIDDEN,
            vocab: vocab.len(),
            max_tokens: BLOCK,
        };
        let (ctx, stream) = (&rank.device, &rank.stream);
        let own = &host.head[vocab.start * HIDDEN * 2..vocab.end * HIDDEN * 2];
        Ok(Self {
            trunk: TrunkKernels::new(ctx).map_err(other)?,
            attention: Hy4Kernels::new(ctx).map_err(other)?,
            head: LmHeadKernels::new(ctx, geometry).map_err(other)?,
            output: Cuda::upload(stream, own).map_err(other)?,
            drafter: Drafter::load(
                stream,
                &host.file,
                &flash(),
                &host.embeddings,
                if shared { of(part, parts) } else { of(0, 1) },
                vocab,
                parts,
            )?,
        })
    }

    /// Give the drafter what a pass of the target would.
    fn enter(&mut self, rank: &Rank, case: &Case) -> Res<Vec<CudaSlice<u16>>> {
        let stream = &rank.stream;
        for (layer, picks) in case.picks.iter().enumerate() {
            let mut rows = vec![-1i32; PASS * PICKS];
            let row = &mut rows[SOURCE_ROW * PICKS..][..PICKS];
            row.iter_mut()
                .zip(picks)
                .for_each(|(to, &p)| *to = p as i32);
            let rows = Cuda::upload(stream, &rows).map_err(other)?;
            let layer = self.drafter.target_layers()[layer] as usize;
            self.drafter.keep_picks(stream, layer, &rows, PASS)?;
        }
        let mut rows = vec![f32::NAN; PASS * HIDDEN];
        rows[SOURCE_ROW * HIDDEN..][..HIDDEN].copy_from_slice(&case.hidden);
        let rows = Cuda::upload(stream, &rows).map_err(other)?;
        self.drafter.keep_hidden(stream, &rows, PASS)?;
        let caches = case.caches.iter();
        caches
            .map(|c| Cuda::upload(stream, c).map_err(other))
            .collect()
    }

    fn draft(
        &mut self,
        rank: &Rank,
        case: &Case,
        caches: &[CudaSlice<u16>],
        tokens: usize,
    ) -> Res<()> {
        let latents: Vec<DeviceAddress> = caches
            .iter()
            .map(|c| Cuda::address(c, &rank.stream))
            .collect();
        let target = Target {
            trunk: &self.trunk,
            attention: &self.attention,
            head: &self.head,
            output: &self.output,
        };
        let job = Job {
            tokens,
            last: case.last,
            source: case.source,
            time: case.time as i32,
            kept: SOURCE_ROW - (PASS - BLOCK),
            sequence: case.source as u64 + 1,
            latents: &latents,
            format: RowFormat::Half,
        };
        self.drafter.draft(rank, &target, &job)
    }

    fn read(&self, rank: &Rank, tokens: usize) -> Res<Vec<Drafted>> {
        let mut out = vec![
            Drafted {
                token: 0,
                confidence: 0.0
            };
            tokens
        ];
        self.drafter.read(&rank.stream, &mut out)?;
        Ok(out)
    }
}

/// The drafter's file and as many of the visible cards as there are, or why
/// there is nothing to run.
fn fixtures() -> Option<(GgufFile, usize)> {
    let Some(path) = std::env::var_os("LLMCUDA_HY4_DRAFTER") else {
        println!("SKIPPED: LLMCUDA_HY4_DRAFTER is not set");
        return None;
    };
    let cards = match Cuda::available() {
        true => Cuda::device_count().unwrap_or(0),
        false => 0,
    };
    if cards == 0 {
        println!("SKIPPED: no CUDA device");
        return None;
    }
    let file = GgufFile::open(path).expect("the drafter's GGUF");
    Some((file, cards.min(2)))
}

fn host(file: GgufFile) -> Host {
    let config = DflyConfig::from_gguf(&file, &flash()).expect("its metadata");
    let (embeddings, head) = std::thread::scope(|scope| {
        let a = scope.spawn(|| embeddings(&mut Rng::new(61)));
        let b = scope.spawn(|| head(&mut Rng::new(62)));
        (a.join().unwrap(), b.join().unwrap())
    });
    Host {
        file,
        config,
        embeddings,
        head,
    }
}

/// How the cards divide a draft: one alone, two with the layers on each,
/// two with a part of the layers each.
fn arrangements(cards: usize) -> Vec<(&'static str, usize, bool)> {
    let all = [
        ("one card", 1, false),
        ("two cards alike", 2, false),
        ("two cards' shares", 2, true),
    ];
    let missing = all.iter().filter(|a| a.1 > cards).count();
    if missing > 0 {
        println!("SKIPPED: {missing} of 3 arrangements want a second card");
    }
    all.into_iter().filter(|a| a.1 <= cards).collect()
}

#[test]
fn a_draft_is_the_references() {
    let Some((file, cards)) = fixtures() else {
        return;
    };
    let host = host(file);
    let mut rng = Rng::new(63);
    let cases: Vec<Case> = [9, 2_047, 2_402]
        .into_iter()
        .map(|source| Case::random(&mut rng, source))
        .collect();
    let weights = dfly::Weights::read(&host.file, &host.config).expect("its tensors");
    let expected: Vec<Expected> = std::thread::scope(|scope| {
        let runs: Vec<_> = cases
            .iter()
            .map(|case| scope.spawn(|| host.draft(&weights, case)))
            .collect();
        runs.into_iter().map(|r| r.join().unwrap()).collect()
    });
    drop(weights);

    for (what, cards, shared) in arrangements(cards) {
        let ordinals: Vec<usize> = (0..cards).collect();
        let mut team = Team::new(&ordinals, &CommConfig::tensor(), |rank| {
            Card::new(rank, &host, shared)
        })
        .unwrap_or_else(|e| panic!("{what}: {e}"));
        for (case, expected) in cases.iter().zip(&expected) {
            let found = team
                .run(|rank, card| {
                    let caches = card.enter(rank, case)?;
                    card.draft(rank, case, &caches, TOKENS)?;
                    let states = Cuda::download(&rank.stream, card.drafter.states());
                    let whole = card.read(rank, TOKENS)?;
                    // A shorter block is the beginning of a longer one, to
                    // the bit.
                    for tokens in 1..TOKENS {
                        card.draft(rank, case, &caches, tokens)?;
                        let short = card.read(rank, tokens)?;
                        if short != whole[..tokens] {
                            return Err(other(format!(
                                "{tokens} tokens: {short:?}, not {whole:?}"
                            )));
                        }
                    }
                    Res::Ok((states.map_err(other)?, whole))
                })
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            for (states, drafted) in &found {
                assert_eq!(drafted, &found[0].1, "{what}: the cards differ");
                hold(what, case.source, states, drafted, expected);
            }
        }
    }
}

fn hold(what: &str, source: usize, states: &[f32], drafted: &[Drafted], expected: &Expected) {
    let peak = expected.states.iter().fold(0f32, |m, v| m.max(v.abs()));
    let states = &states[..TOKENS * HIDDEN];
    let off = states
        .iter()
        .zip(&expected.states)
        .map(|(a, b)| (a - b).abs())
        .fold(
            0f32,
            |m, e| if e.is_nan() { f32::INFINITY } else { m.max(e) },
        );
    let sure = drafted
        .iter()
        .zip(&expected.drafted)
        .map(|(a, b)| (a.confidence - b.confidence).abs())
        .fold(0f32, f32::max);
    let tokens: Vec<u32> = drafted.iter().map(|d| d.token).collect();
    let wanted: Vec<u32> = expected.drafted.iter().map(|d| d.token).collect();
    println!(
        "{what}, source {source}: states {:.2e} of the peak off, confidences {sure:.2e}, {tokens:?}",
        off / peak
    );
    assert_eq!(tokens, wanted, "{what}, source {source}");
    assert!(
        off / peak < 0.01,
        "{what}, source {source}: {off} of {peak}"
    );
    assert!(sure < 0.01, "{what}, source {source}: {drafted:?}");
}

/// Milliseconds of a draft by its tokens, each arrangement in turn, from
/// submitting it to having its tokens on the host.
///
/// `cargo test --release --test hy4_dfly -- --ignored --nocapture`, with
/// `LLMCUDA_DFLY_ONLY=shares` for the arrangement whose name has that in it.
#[test]
#[ignore = "a measurement"]
fn how_long_a_draft_takes() {
    let Some((file, cards)) = fixtures() else {
        return;
    };
    let host = host(file);
    let case = Case::random(&mut Rng::new(64), 30_002);
    let only = std::env::var("LLMCUDA_DFLY_ONLY").unwrap_or_default();
    let arrangements = arrangements(cards)
        .into_iter()
        .filter(|(what, ..)| what.contains(&only))
        .collect::<Vec<_>>();
    const ROUNDS: usize = 3;
    const DRAFTS: usize = 20;
    for round in 0..2 {
        for &(what, cards, shared) in &arrangements {
            let ordinals: Vec<usize> = (0..cards).collect();
            let mut team = Team::new(&ordinals, &CommConfig::tensor(), |rank| {
                Card::new(rank, &host, shared)
            })
            .unwrap_or_else(|e| panic!("{what}: {e}"));
            let times = team.run(|rank, card| {
                let caches = card.enter(rank, &case)?;
                let mut times = [[0f64; TOKENS]; ROUNDS];
                for times in &mut times {
                    for (i, time) in times.iter_mut().enumerate() {
                        let started = std::time::Instant::now();
                        for _ in 0..DRAFTS {
                            card.draft(rank, &case, &caches, i + 1)?;
                            card.read(rank, i + 1)?;
                        }
                        *time = started.elapsed().as_secs_f64() * 1e3 / DRAFTS as f64;
                    }
                }
                Res::Ok(times)
            });
            let times = times.unwrap_or_else(|e| panic!("{what}: {e}"));
            let median = |tokens: usize| {
                let mut of: Vec<f64> = times[0].iter().map(|t| t[tokens]).collect();
                of.sort_by(f64::total_cmp);
                of[ROUNDS / 2]
            };
            let line: Vec<String> = (0..TOKENS).map(|t| format!("{:.2}", median(t))).collect();
            println!(
                "round {round}, {what}: 1 to {TOKENS} tokens {} ms",
                line.join(" ")
            );
        }
    }
}
