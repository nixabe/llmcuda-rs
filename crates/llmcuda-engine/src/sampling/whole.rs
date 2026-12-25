//! Passes over a whole vocabulary's logits, for a request that names no
//! top-k: a file may ask for that itself (Hy4.1-flash does).
//!
//! A token's weight is one `exp`, and called one at a time they were most of
//! what sampling cost, over a millisecond a token at 120,832. Written without
//! a branch or a call, the loops below are the compiler's to vectorize, once
//! for the processors every build runs on and once for those with AVX2. The
//! arithmetic is the same in both, and so are the bits.

use super::{finite_or_floor, top_k_into};

/// Logits summed together. A draw finds its run by the runs' sums, and only
/// then its token.
const RUN: usize = 512;

/// Accumulators of a loop. With fewer the compiler unrolls it whole before it
/// looks for vectors, and finds none.
const LANES: usize = 32;

/// `$name` as `$body`, compiled for AVX2 beside the baseline and chosen when
/// it is called.
macro_rules! vectorized {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? = $body:ident) => {
        $(#[$doc])*
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn wide($($arg: $ty),*) $(-> $ret)? {
                    $body($($arg),*)
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: the processor has AVX2.
                    return unsafe { wide($($arg),*) };
                }
            }
            $body($($arg),*)
        }
    };
}

vectorized! {
    /// The largest finite logit, or negative infinity.
    pub(super) fn max(logits: &[f32]) -> f32 = max_of
}

vectorized! {
    /// The sum of a run's weights, for every run of the vocabulary.
    fn run_masses(logits: &[f32], max: f32, inv_t: f32, into: &mut Vec<(f32, u32)>) = masses_of
}

#[inline(always)]
fn max_of(logits: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; LANES];
    let (whole, rest) = logits.as_chunks::<LANES>();
    for chunk in whole {
        for (m, &logit) in lanes.iter_mut().zip(chunk) {
            let logit = finite_or_floor(logit);
            *m = if logit > *m { logit } else { *m };
        }
    }
    let rest = rest.iter().map(|&l| finite_or_floor(l));
    lanes
        .into_iter()
        .chain(rest)
        .fold(f32::NEG_INFINITY, f32::max)
}

/// `exp(x)` for `x <= 0`, to two units in the last place; nothing below the
/// smallest normal number. Cephes' `expf` polynomial.
#[inline(always)]
fn exp(x: f32) -> f32 {
    const LEAST: f32 = -87.0;
    // Adding this leaves the nearest integer in the low bits.
    const ROUND: f32 = 12_582_912.0;
    let clamped = if x > LEAST { x } else { LEAST };
    let shifted = clamped * core::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = clamped - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let p = 1.987_569_1e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_5e-1;
    let p = p * r + 0.5;
    let p = p * r * r + r + 1.0;
    let exponent = shifted.to_bits().wrapping_sub(ROUND.to_bits());
    let scale = f32::from_bits(exponent.wrapping_add(127) << 23);
    if x >= LEAST { p * scale } else { 0.0 }
}

/// The weight of a logit beside the largest.
#[inline(always)]
fn weight(logit: f32, max: f32, inv_t: f32) -> f32 {
    exp((finite_or_floor(logit) - max) * inv_t)
}

#[inline(always)]
fn masses_of(logits: &[f32], max: f32, inv_t: f32, into: &mut Vec<(f32, u32)>) {
    into.clear();
    // Not by `extend`, which is a function of its own and the baseline's.
    for (i, run) in logits.chunks(RUN).enumerate() {
        into.push((run_mass(run, max, inv_t), i as u32));
    }
}

/// The sum of a run's weights.
#[inline(always)]
fn run_mass(run: &[f32], max: f32, inv_t: f32) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let (whole, rest) = run.as_chunks::<LANES>();
    for chunk in whole {
        for (sum, &logit) in lanes.iter_mut().zip(chunk) {
            *sum += weight(logit, max, inv_t);
        }
    }
    let rest: f32 = rest.iter().map(|&l| weight(l, max, inv_t)).sum();
    lanes.iter().sum::<f32>() + rest
}

/// The sum of every token's weight, the most likely one's being 1. `scratch`
/// is written over.
pub(super) fn mass(logits: &[f32], max: f32, inv_t: f32, scratch: &mut Vec<(f32, u32)>) -> f64 {
    run_masses(logits, max, inv_t, scratch);
    scratch.iter().map(|run| f64::from(run.0)).sum()
}

/// The `k` largest logits and their tokens, in no particular order.
pub(super) fn largest(logits: &[f32], k: usize, into: &mut Vec<(f32, u32)>) {
    if k < logits.len() {
        return top_k_into(logits, k, into);
    }
    into.clear();
    let tokens = logits.iter().enumerate();
    into.extend(tokens.map(|(token, &logit)| (finite_or_floor(logit), token as u32)));
}

/// The token at `uniform`, in `[0, 1)`, of the distribution's mass in the
/// vocabulary's order. `scratch` holds the runs' sums.
pub(super) fn draw(
    logits: &[f32],
    max: f32,
    inv_t: f32,
    uniform: f64,
    scratch: &mut Vec<(f32, u32)>,
) -> usize {
    let total = mass(logits, max, inv_t, scratch);
    let mut left = uniform * total;
    // Rounding may push the draw past the last step: the last token of any
    // weight is the one it was converging on.
    let mut last = 0;
    for &(mass, run) in scratch.iter() {
        let first = run as usize * RUN;
        if mass == 0.0 {
            continue;
        }
        let here = left <= f64::from(mass);
        if !here {
            left -= f64::from(mass);
            last = first;
            continue;
        }
        for (token, &logit) in logits[first..].iter().take(RUN).enumerate() {
            let weight = f64::from(weight(logit, max, inv_t));
            if weight > 0.0 {
                last = first + token;
                left -= weight;
                if left <= 0.0 {
                    break;
                }
            }
        }
        return last;
    }
    let run = logits[last..].iter().take(RUN);
    let weighs = |&(_, &logit): &(usize, &f32)| weight(logit, max, inv_t) > 0.0;
    last + run.enumerate().filter(weighs).last().map_or(0, |(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(n: usize) -> Vec<f32> {
        // Spread as a model's are: most of a vocabulary far below the best.
        let mut x = 1u64;
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(0x5851_F42D_4C95_7F2D)
                    .wrapping_add(0x1405_7B7E_F767_814F);
                let u = (x >> 40) as f32 / (1u64 << 24) as f32;
                12.0 - 30.0 * u.powf(0.2)
            })
            .collect()
    }

    #[test]
    fn the_exponential_is_the_librarys_to_a_few_units() {
        for i in 0..=870_000 {
            let x = -(i as f32) * 1e-4;
            let (got, want) = (f64::from(exp(x)), f64::from(x).exp());
            assert!(
                (got - want).abs() <= 3e-7 * want,
                "exp({x}): {got} for {want}"
            );
        }
        assert_eq!(exp(0.0), 1.0);
        for x in [-87.5, -1e30, f32::NEG_INFINITY] {
            assert_eq!(exp(x), 0.0);
        }
    }

    #[test]
    fn a_draw_is_the_plain_sums_token() {
        for n in [1, 7, 511, 512, 513, 120_832] {
            let logits = logits(n);
            let max = max(&logits);
            assert_eq!(
                max,
                logits.iter().copied().fold(f32::NEG_INFINITY, f32::max)
            );
            for inv_t in [1.0f32, 1.0 / 0.9, 0.5] {
                let weigh = |l: f32| (f64::from(l - max) * f64::from(inv_t)).exp();
                let total: f64 = logits.iter().map(|&l| weigh(l)).sum();
                let sum = mass(&logits, max, inv_t, &mut vec![]);
                assert!((sum - total).abs() < 1e-6 * total, "{sum} for {total}");
                for i in 0..40 {
                    // Clear of a token's edges by more than the sums differ.
                    let mut before = 0.0;
                    let at = (f64::from(i) + 0.5) / 40.0;
                    let want = logits.iter().position(|&l| {
                        before += weigh(l);
                        before >= at * total
                    });
                    let edge = (before - at * total)
                        .min(weigh(logits[want.unwrap()]) - (before - at * total));
                    let got = draw(&logits, max, inv_t, at, &mut vec![]);
                    if edge > 2e-6 * total {
                        assert_eq!(Some(got), want, "{n} logits at {at}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_draw_never_lands_on_a_token_without_weight() {
        let mut logits = vec![f32::NEG_INFINITY; 2000];
        logits[700] = 1.0;
        logits[701] = f32::NAN;
        logits[702] = f32::INFINITY;
        logits[1500] = 1.0;
        let max = max(&logits);
        assert_eq!(max, 1.0);
        for at in [0.0, 0.25, 0.5, 0.75, 1.0 - 1e-16, 1.0, 1.1] {
            let got = draw(&logits, max, 1.0, at, &mut vec![]);
            assert_eq!(got, if at <= 0.5 { 700 } else { 1500 }, "at {at}");
        }
    }
}
