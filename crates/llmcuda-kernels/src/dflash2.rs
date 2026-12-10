//! CPU references for the DFlash2 drafter's own steps: the dynamic
//! convolution around each sublayer, the head's largest candidates a
//! position, and the selector's walk over them.
//!
//! Transcribed from llama.cpp at `6dfe9daa38d`: `src/models/dflash2.cpp`
//! (`build_dflash2_conv`, `build_dflash2_selector`) and
//! `common/speculative.cpp` (`common_speculative_impl_draft_dflash2::draft`,
//! the greedy walk).

/// One side of a two-tap dynamic convolution over `rows` rows of `n`
/// channels: `out[i][c] = w0 * x[i][c] + w1 * x[i - 1][c]`, the row before
/// the first being zero, with `w_tap = dynamic[i][side][tap][c / group] +
/// base[side][tap][c]`. `dynamic` is `[rows][2][2][n / group]` and `base`
/// `[2][2][n]`.
pub fn conv(
    x: &[f32],
    dynamic: &[f32],
    base: &[f32],
    rows: usize,
    n: usize,
    group: usize,
    side: usize,
) -> Vec<f32> {
    let groups = n / group;
    assert_eq!(groups * group, n);
    assert!(side < 2);
    assert_eq!(x.len(), rows * n);
    assert_eq!(dynamic.len(), rows * 4 * groups);
    assert_eq!(base.len(), 4 * n);
    let base = &base[side * 2 * n..][..2 * n];
    let mut out = vec![0.0f32; rows * n];
    for r in 0..rows {
        let d = &dynamic[r * 4 * groups + side * 2 * groups..][..2 * groups];
        for c in 0..n {
            let g = c / group;
            let mut acc = (d[g] + base[c]) * x[r * n + c];
            if r > 0 {
                acc += (d[groups + g] + base[n + c]) * x[(r - 1) * n + c];
            }
            out[r * n + c] = acc;
        }
    }
    out
}

/// The `k` largest of `row`, largest first and the lowest index first
/// among equals, each with its value.
pub fn top_k(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut order: Vec<u32> = (0..row.len() as u32).collect();
    order.sort_by(|&a, &b| {
        row[b as usize]
            .total_cmp(&row[a as usize])
            .then_with(|| a.cmp(&b))
    });
    order
        .into_iter()
        .take(k)
        .map(|i| (i, row[i as usize]))
        .collect()
}

/// The selector's greedy walk along a block.
///
/// Position `i` of `positions` has `k` candidate tokens (`candidates`,
/// `[positions][k]`) with their logits (`unary`) and a gate of `rank`
/// values (`gate`, `[positions][rank]`). A candidate's score is its logit
/// plus `sum_r successor(candidate)[r] * predecessor(previous)[r] *
/// gate[r]`, where `previous` is the token chosen at the position before
/// (`anchor` for the first); the position's token is the candidate that
/// scores highest, the first of equals. `predecessor` and `successor` fill
/// a token's row of the selector's two tables.
///
/// With `p_min` above zero the walk stops before the first token whose
/// probability among its position's candidates (the softmax of their
/// scores) is under it. The tokens chosen are appended to `out`.
#[allow(clippy::too_many_arguments)]
pub fn select(
    anchor: u32,
    candidates: &[u32],
    unary: &[f32],
    gate: &[f32],
    k: usize,
    rank: usize,
    predecessor: &mut dyn FnMut(u32, &mut [f32]),
    successor: &mut dyn FnMut(u32, &mut [f32]),
    p_min: f32,
    out: &mut Vec<u32>,
) {
    let positions = candidates.len() / k;
    assert_eq!(candidates.len(), positions * k);
    assert_eq!(unary.len(), positions * k);
    assert_eq!(gate.len(), positions * rank);
    let mut cond = vec![0.0f32; rank];
    let mut next = vec![0.0f32; rank];
    let mut scores = vec![0.0f32; k];
    let mut previous = anchor;
    for i in 0..positions {
        predecessor(previous, &mut cond);
        for (c, g) in cond.iter_mut().zip(&gate[i * rank..][..rank]) {
            *c *= g;
        }
        let ids = &candidates[i * k..][..k];
        for (a, score) in scores.iter_mut().enumerate() {
            successor(ids[a], &mut next);
            let pair: f32 = next.iter().zip(&cond).map(|(s, c)| s * c).sum();
            *score = pair + unary[i * k + a];
        }
        let mut best = 0usize;
        for a in 1..k {
            if scores[a] > scores[best] {
                best = a;
            }
        }
        if p_min > 0.0 {
            let mass: f32 = scores.iter().map(|s| (s - scores[best]).exp()).sum();
            if mass.recip() < p_min {
                break;
            }
        }
        previous = ids[best];
        out.push(previous);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_convolution_weights_a_row_and_the_one_before_it() {
        // Two rows of four channels in groups of two. Side 1's weights:
        // tap 0 is base 1 plus the dynamic, tap 1 is the dynamic alone.
        let (rows, n, group) = (2, 4, 2);
        let x = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let mut base = vec![0.0f32; 4 * n];
        base[2 * n..3 * n].fill(1.0);
        // [rows][side][tap][groups]
        let mut dynamic = vec![0.0f32; rows * 4 * 2];
        // Row 1, side 1, tap 0: +1 on group 0; tap 1: 0.5 on group 1.
        dynamic[8 + 4] = 1.0;
        dynamic[8 + 4 + 2 + 1] = 0.5;
        let out = conv(&x, &dynamic, &base, rows, n, group, 1);
        // Row 0 has no row before it and unit weights.
        assert_eq!(&out[..4], &x[..4]);
        // Row 1: group 0 doubled; group 1 gains half of row 0.
        assert_eq!(&out[4..], &[20.0, 40.0, 31.5, 42.0]);
        // Side 0 has no weights at all here.
        assert!(
            conv(&x, &dynamic, &base, rows, n, group, 0)
                .iter()
                .all(|v| *v == 0.0)
        );
    }

    #[test]
    fn the_largest_come_first_and_ties_go_to_the_lower_index() {
        let row = [0.5, 3.0, -1.0, 3.0, 2.0];
        assert_eq!(top_k(&row, 3), vec![(1, 3.0), (3, 3.0), (4, 2.0)]);
    }

    #[test]
    fn the_walk_follows_the_pairwise_term() {
        // Rank 1, two candidates a position. A token's predecessor row is
        // its id, its successor row its id too, so the pairwise term is
        // `previous * candidate * gate`.
        let mut pred = |t: u32, row: &mut [f32]| row[0] = t as f32;
        let mut succ = |t: u32, row: &mut [f32]| row[0] = t as f32;
        let candidates = [2, 3, 5, 7];
        // The logits alone prefer 2 and 5.
        let unary = [1.0, 0.0, 1.0, 0.0];
        let mut out = Vec::new();
        // No gate: the logits decide.
        select(
            1,
            &candidates,
            &unary,
            &[0.0, 0.0],
            2,
            1,
            &mut pred,
            &mut succ,
            0.0,
            &mut out,
        );
        assert_eq!(out, vec![2, 5]);
        // A gate of one, after token 2: 2 * 3 beats 2 * 2 + 1, then 3 * 7
        // beats 3 * 5 + 1.
        out.clear();
        select(
            2,
            &candidates,
            &unary,
            &[1.0, 1.0],
            2,
            1,
            &mut pred,
            &mut succ,
            0.0,
            &mut out,
        );
        assert_eq!(out, vec![3, 7]);
        // Equal scores at the first position, each half the mass: a floor
        // above a half stops the walk there.
        out.clear();
        select(
            1,
            &[2, 3],
            &[0.0, 0.0],
            &[0.0],
            2,
            1,
            &mut pred,
            &mut succ,
            0.6,
            &mut out,
        );
        assert!(out.is_empty());
    }
}
