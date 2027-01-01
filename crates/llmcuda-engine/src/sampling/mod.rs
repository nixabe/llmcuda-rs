//! Host-side token sampling: temperature, top-k, top-p, and min-p over a
//! logit vector the device copied back.
//!
//! # Why the host, when argmax runs on the device
//!
//! Greedy decoding reduces 993 KiB of logits to four bytes on the device,
//! inside the captured decode graph, and that path is untouched: a request
//! that does not ask for sampling costs exactly what it cost before. A
//! request that does ask pays for one logits row across PCIe and an `O(vocab)`
//! host pass per token. That price buys three things a device sampler would
//! have to re-earn: the filtering pipeline is plain code with unit tests
//! rather than a kernel needing a differential harness, per-request RNG state
//! lives in ordinary structs instead of graph-stable device buffers, and the
//! captured decode graph does not change shape at all. Measured, the price
//! is 2.7% of a token at one session and 4.3% at three, with a top-k
//! selection that does not materialize the vocabulary and the row landing
//! in page-locked memory (`docs/BENCHMARKS.md`, "Sampling"). A device
//! sampler would be competing for what is left.
//!
//! # Distribution semantics
//!
//! The filters run in the sequence llama.cpp's default sampler chain uses
//! (`src/llama-sampling.cpp`, `llama_sampler_top_k_impl` /
//! `llama_sampler_top_p_impl` / `llama_sampler_min_p_impl`): top-k keeps the
//! k largest logits, top-p keeps the smallest prefix of the survivors —
//! sorted by descending probability, normalized over the survivors — whose
//! cumulative mass reaches `p`, min-p drops survivors whose probability is
//! below `min_p` times the most likely token's, and the final draw
//! renormalizes over what is left.
//!
//! Temperature scales the surviving logits only after top-k, top-p, and
//! min-p, matching llama.cpp's default chain (`common/common.h`,
//! `common_params_sampling::samplers`). Applying it before truncation changes
//! which tokens remain reachable even when both servers receive the same
//! settings. RNG algorithms still differ, so equal seeds do not imply equal
//! sampled text across engines.
//!
//! Speculative decoding needs no changes to stay exact under sampling: the
//! runtime samples the *target* model's token and accepts a draft only when
//! it equals that token, so every emitted token is drawn from the true
//! conditional distribution given the tokens before it. Lower temperatures
//! just accept fewer drafts.

#[cfg(feature = "device")]
pub(crate) mod picker;
#[cfg(feature = "device")]
pub use picker::TokenPicker;
#[cfg(feature = "device")]
mod row;
#[cfg(feature = "device")]
pub use row::{HostRow, HostRowError};
mod whole;

/// What a request asked the sampler to do.
///
/// `temperature == 0` is greedy argmax — the caller-visible contract every
/// serving API documents — and the runtime treats it as "no sampler at all",
/// which is what keeps the greedy hot path free of this module.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature. Zero selects greedy argmax; values above zero
    /// scale the surviving logits by `1/temperature` after filtering.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens. Zero disables the filter.
    pub top_k: u32,
    /// Keep the smallest set of tokens whose cumulative probability reaches
    /// `top_p`. One disables the filter.
    pub top_p: f32,
    /// Keep only tokens whose probability is at least `min_p` times the most
    /// likely token's. Zero disables the filter.
    pub min_p: f32,
    /// RNG seed. Equal seeds with equal parameters draw equal token
    /// sequences; the serving layer fills this with entropy when the caller
    /// did not pin it.
    pub seed: u64,
}

impl SamplingParams {
    /// Greedy argmax.
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        seed: 0,
    };

    /// Whether these parameters are greedy argmax in disguise, so the
    /// on-device path can serve them.
    ///
    /// `top_k == 1` is greedy no matter the temperature: one candidate
    /// survives the filter, and sampling among one candidate is a lookup.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }
}

/// xoshiro256++, seeded through SplitMix64.
///
/// Written out rather than pulled from the `rand` crate because the workspace
/// does not depend on `rand`, and a serving engine's sampler needs exactly
/// two operations: seed deterministically, draw `u64`s. Algorithms from
/// Blackman & Vigna, <https://prng.di.unimi.it/> (public domain reference
/// implementations `xoshiro256plusplus.c` and `splitmix64.c`).
#[derive(Debug, Clone)]
struct Xoshiro256pp {
    s: [u64; 4],
}

impl Xoshiro256pp {
    fn new(seed: u64) -> Self {
        // SplitMix64 expands one word into the four-word state; the reference
        // seeding recommendation, and it cannot produce the all-zero state.
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform in `[0, 1)`: the high 53 bits, the standard double conversion.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Per-sequence sampler state: the parameters and the RNG they seed.
#[derive(Debug, Clone)]
pub struct Sampler {
    params: SamplingParams,
    rng: Xoshiro256pp,
}

/// Candidate sizes the top-p escalation tries before giving up and taking
/// the whole vocabulary. Nucleus cuts land within the first few hundred
/// tokens for any distribution a language model actually emits; the tail
/// sizes exist so a near-uniform distribution still gets the exact answer
/// rather than a truncated one.
const TOP_P_LADDER: [usize; 4] = [128, 1024, 16_384, usize::MAX];

impl Sampler {
    /// A sampler for `params`. Callers should route [`SamplingParams::is_greedy`]
    /// parameters to the device argmax path instead; a greedy `Sampler` would
    /// answer correctly but pay the host round-trip for nothing.
    pub fn new(params: SamplingParams) -> Self {
        Self {
            rng: Xoshiro256pp::new(params.seed),
            params,
        }
    }

    /// Draw one token id from `logits`.
    ///
    /// `scratch` is caller-owned candidate storage, cleared and refilled here,
    /// so a serving runtime can pre-size it once (AGENTS.md rule 6: no
    /// allocation on the hot path). Non-finite logits are treated as
    /// negative infinity — absent, exactly as a probability of zero would be.
    pub fn sample(&mut self, logits: &[f32], scratch: &mut Vec<(f32, u32)>) -> i32 {
        assert!(
            !logits.is_empty(),
            "cannot sample from an empty logit vector"
        );
        let top_k = self.params.top_k as usize;
        let every = top_k == 0 || top_k >= logits.len();
        let max = if every {
            whole::max(logits)
        } else {
            top_k_into(logits, top_k, scratch);
            scratch.iter().fold(f32::NEG_INFINITY, |m, c| m.max(c.0))
        };
        // Every survivor at -inf means every logit was non-finite; sampling
        // weights would be NaN. Answer index 0, the same token the device
        // argmax answers for an all-NaN vector.
        if !max.is_finite() {
            return 0;
        }

        let weight = |logit: f32| f64::from(logit - max).exp();

        if self.params.top_p < 1.0 {
            let target = f64::from(self.params.top_p.max(0.0));
            // The mass the cut must reach is measured against *all* current
            // candidates, so it is summed before any of them are dropped.
            let total: f64 = if every {
                whole::mass(logits, max, 1.0, scratch)
            } else {
                scratch.iter().map(|&(logit, _)| weight(logit)).sum()
            };
            let candidates = if every { logits.len() } else { scratch.len() };
            for cap in TOP_P_LADDER {
                let sorted = cap.min(candidates);
                // The `sorted` largest to the front, and in order: the
                // nucleus is defined by a *descending* cumulative scan.
                if every {
                    whole::largest(logits, sorted, scratch);
                } else if sorted < candidates {
                    scratch.select_nth_unstable_by(sorted - 1, |a, b| b.0.total_cmp(&a.0));
                }
                scratch[..sorted].sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                let mut mass = 0.0f64;
                let mut keep = None;
                for (index, &(logit, _)) in scratch.iter().take(sorted).enumerate() {
                    mass += weight(logit);
                    if mass >= target * total {
                        keep = Some(index + 1);
                        break;
                    }
                }
                match keep {
                    Some(keep) => {
                        scratch.truncate(keep);
                        break;
                    }
                    // The scan covered every candidate without reaching the
                    // target — floating-point shortfall at `top_p` ~ 1. Keep
                    // everything; that is what the target asked for.
                    None if sorted == candidates => break,
                    None => {}
                }
            }
        } else if every && self.params.min_p > 0.0 {
            whole::largest(logits, logits.len(), scratch);
        } else if every {
            // Nothing cuts the vocabulary, so nothing has to list it.
            let inv_t = self.params.temperature.recip();
            return whole::draw(logits, max, inv_t, self.rng.next_f64(), scratch) as i32;
        }

        if self.params.min_p > 0.0 {
            // The most likely candidate survives every earlier filter and its
            // weight is exactly 1 — its logit *is* `max` — so the relative cut
            // `w >= min_p * w_max` is a plain threshold, and it can never
            // empty the candidate set while `min_p <= 1`.
            let threshold = f64::from(self.params.min_p);
            scratch.retain(|&(logit, _)| weight(logit) >= threshold);
        }

        // llama.cpp truncates at temperature 1, then heats/cools the draw.
        let inv_t = f64::from(self.params.temperature).recip();
        let weight = |logit: f32| (f64::from(logit - max) * inv_t).exp();
        let total: f64 = scratch.iter().map(|&(logit, _)| weight(logit)).sum();
        let mut draw = self.rng.next_f64() * total;
        for &(logit, index) in scratch.iter() {
            draw -= weight(logit);
            if draw <= 0.0 {
                return index as i32;
            }
        }
        // Rounding pushed the draw past the last cumulative step; the last
        // candidate is the one the draw was converging on.
        scratch.last().map_or(0, |&(_, index)| index as i32)
    }
}

/// A non-finite logit can never be chosen: it sorts below every real one.
#[inline(always)]
fn finite_or_floor(logit: f32) -> f32 {
    if logit.is_finite() {
        logit
    } else {
        f32::NEG_INFINITY
    }
}

/// Leave the `k` largest logits in `scratch`, as `(logit, token)`, in no
/// particular order. `0 < k < logits.len()`.
///
/// One pass over the row against the smallest survivor so far, kept at the
/// root of a `k`-entry min-heap. Almost every one of a vocabulary's logits
/// loses that single comparison, so the pass costs a read and a predictable
/// branch per token. Materializing every `(logit, token)` pair and
/// partitioning them — what this replaced — wrote 2 MiB and moved it around
/// to keep twenty entries, and was most of what a sampled token cost over a
/// greedy one.
fn top_k_into(logits: &[f32], k: usize, scratch: &mut Vec<(f32, u32)>) {
    debug_assert!(k > 0 && k < logits.len());
    scratch.clear();
    scratch.extend(
        logits[..k]
            .iter()
            .enumerate()
            .map(|(index, &logit)| (finite_or_floor(logit), index as u32)),
    );
    let heap = scratch.as_mut_slice();
    for root in (0..k / 2).rev() {
        sift_down(heap, root);
    }
    let mut floor = heap[0].0;
    for (index, &logit) in logits.iter().enumerate().skip(k) {
        // `NaN > floor` is false and `+inf` is excluded by hand, which is
        // `finite_or_floor` without the store; `-inf` never beats a floor.
        if logit > floor && logit < f32::INFINITY {
            heap[0] = (logit, index as u32);
            sift_down(heap, 0);
            floor = heap[0].0;
        }
    }
}

/// Restore the min-heap property below `root`.
fn sift_down(heap: &mut [(f32, u32)], mut root: usize) {
    loop {
        let left = 2 * root + 1;
        if left >= heap.len() {
            return;
        }
        let right = left + 1;
        let child = if right < heap.len() && heap[right].0 < heap[left].0 {
            right
        } else {
            left
        };
        if heap[root].0 <= heap[child].0 {
            return;
        }
        heap.swap(root, child);
        root = child;
    }
}

#[cfg(test)]
mod tests;
