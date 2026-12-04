//! The vision tower's binary16 GEMM on this backend
//! (`native/vision_gemm.h`) against the same contractions on the host.
//!
//! The CUDA backend hands these to its vendor library, so this file is
//! this backend's own and is not shared: it holds a kernel only HIP has.
//! Each of the launcher's three calls is checked at shapes that are not
//! multiples of anything the kernel tiles by — a contraction with a ragged
//! last group of eight, outputs that do not fill a block — with a bias and
//! without, overwriting and accumulating.
//!
//! The operands are binary16 on both sides, their products are exact in
//! fp32, and the kernel accumulates in fp32 and rounds once. The host sums
//! in f64 and rounds once, so the two differ by the order of an fp32 sum
//! and, where that crosses a rounding boundary, one unit of binary16: the
//! gate is that unit at the element's magnitude.
//!
//! The towers built on these are checked end to end by
//! `llmcuda-engine-hip`'s `inkling_vision` and `vision_differential`.
//!
//! Skips, and says so, with no HIP runtime.

use half::f16;
use llmcuda_backend::Backend;
use llmcuda_hip::Hip;
use llmcuda_hip::kernels::vision::VisionKernels;
use llmcuda_kernels::rng::Xorshift64Star;

fn halves(rng: &mut Xorshift64Star, n: usize, scale: f32) -> Vec<f16> {
    rng.vec_f32(n, -scale, scale)
        .into_iter()
        .map(f16::from_f32)
        .collect()
}

/// One binary16 unit at `want`'s magnitude, and a floor for values near
/// zero, where an fp32 sum of cancelling terms is all there is.
fn close(got: f16, want: f64) -> bool {
    let tolerance = want.abs() / 1024.0 + 2e-4;
    (f64::from(got.to_f32()) - want).abs() <= tolerance
}

fn kernels() -> Option<(VisionKernels, std::sync::Arc<llmcuda_hip::HipStream>)> {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return None;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = VisionKernels::new(&ctx, stream.clone()).expect("the vision kernels load");
    Some((kernels, stream))
}

#[test]
fn a_projection_matches_the_host_with_and_without_bias_and_accumulation() {
    let Some((kernels, stream)) = kernels() else {
        return;
    };
    // (tokens, in, out): a patch embedding's ragged contraction, a square
    // one that fills its tiles exactly, and one narrower than a tile.
    for (tokens, in_dim, out_dim) in [(37usize, 588usize, 70usize), (64, 96, 64), (5, 33, 7)] {
        for (with_bias, beta) in [(false, 0.0f32), (true, 0.0), (true, 1.0), (false, 1.0)] {
            let mut rng = Xorshift64Star::new(0x0F16_6E33 ^ (tokens * in_dim + out_dim) as u64);
            let x = halves(&mut rng, tokens * in_dim, 1.0);
            let w = halves(&mut rng, out_dim * in_dim, 0.25);
            let bias = halves(&mut rng, out_dim, 1.0);
            let y0 = halves(&mut rng, tokens * out_dim, 2.0);
            let d_x = Hip::upload(&stream, &x).expect("upload");
            let d_w = Hip::upload(&stream, &w).expect("upload");
            let d_bias = Hip::upload(&stream, &bias).expect("upload");
            let mut d_y = Hip::upload(&stream, &y0).expect("upload");
            kernels
                .proj(
                    &d_x,
                    &d_w,
                    with_bias.then_some(&d_bias),
                    &mut d_y,
                    tokens,
                    in_dim,
                    out_dim,
                    beta,
                )
                .expect("the projection launches");
            let got = Hip::download(&stream, &d_y).expect("read back");
            Hip::synchronize(&stream).expect("sync");
            for t in 0..tokens {
                for o in 0..out_dim {
                    let mut want: f64 = (0..in_dim)
                        .map(|k| {
                            f64::from(x[t * in_dim + k].to_f32())
                                * f64::from(w[o * in_dim + k].to_f32())
                        })
                        .sum();
                    want += f64::from(beta) * f64::from(y0[t * out_dim + o].to_f32());
                    if with_bias {
                        want += f64::from(bias[o].to_f32());
                    }
                    let g = got[t * out_dim + o];
                    assert!(
                        close(g, want),
                        "{tokens}x{in_dim}->{out_dim} bias {with_bias} beta {beta}: \
                         [{t}][{o}] is {g}, the host has {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn per_head_scores_and_outputs_match_the_host_in_the_packed_row_layout() {
    let Some((kernels, stream)) = kernels() else {
        return;
    };
    // Rows are `[q | k | v]`, each `heads * head_dim` wide, as the tower
    // packs them; a token count that fills no tile and one that fills two.
    for (tokens, heads, head_dim) in [(45usize, 3usize, 64usize), (64, 2, 32), (7, 5, 16)] {
        let hidden = heads * head_dim;
        let row_len = 3 * hidden;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut rng = Xorshift64Star::new(0x5C0_4E5 ^ (tokens * hidden) as u64);
        let qkv = halves(&mut rng, tokens * row_len, 1.0);
        let d_qkv = Hip::upload(&stream, &qkv).expect("upload");
        let mut d_scores =
            Hip::alloc_zeros::<f16>(&stream, heads * tokens * tokens).expect("allocate");
        kernels
            .attn_scores(
                &d_qkv,
                0,
                hidden,
                &mut d_scores,
                tokens,
                row_len,
                head_dim,
                heads,
                scale,
            )
            .expect("the scores launch");
        let scores = Hip::download(&stream, &d_scores).expect("read back");
        Hip::synchronize(&stream).expect("sync");
        for h in 0..heads {
            for q in 0..tokens {
                for k in 0..tokens {
                    let dot: f64 = (0..head_dim)
                        .map(|d| {
                            f64::from(qkv[q * row_len + h * head_dim + d].to_f32())
                                * f64::from(qkv[k * row_len + hidden + h * head_dim + d].to_f32())
                        })
                        .sum();
                    let want = dot * f64::from(scale);
                    let g = scores[(h * tokens + q) * tokens + k];
                    assert!(
                        close(g, want),
                        "{tokens} tokens, {heads}x{head_dim}: score [{h}][{q}][{k}] is {g}, \
                         the host has {want}"
                    );
                }
            }
        }

        // Probabilities of any values will do for a contraction: a row of
        // them is the left operand, the value column the right.
        let probs = halves(&mut rng, heads * tokens * tokens, 0.125);
        let d_probs = Hip::upload(&stream, &probs).expect("upload");
        let sentinel = f16::from_f32(-77.0);
        let mut d_out = Hip::upload(&stream, &vec![sentinel; tokens * hidden]).expect("upload");
        kernels
            .attn_output(
                &d_probs,
                &d_qkv,
                2 * hidden,
                &mut d_out,
                0,
                tokens,
                row_len,
                hidden,
                head_dim,
                heads,
            )
            .expect("the output launches");
        let out = Hip::download(&stream, &d_out).expect("read back");
        Hip::synchronize(&stream).expect("sync");
        for h in 0..heads {
            for q in 0..tokens {
                for d in 0..head_dim {
                    let want: f64 = (0..tokens)
                        .map(|k| {
                            f64::from(probs[(h * tokens + q) * tokens + k].to_f32())
                                * f64::from(
                                    qkv[k * row_len + 2 * hidden + h * head_dim + d].to_f32(),
                                )
                        })
                        .sum();
                    let g = out[q * hidden + h * head_dim + d];
                    assert!(
                        close(g, want),
                        "{tokens} tokens, {heads}x{head_dim}: output [{q}][{h}][{d}] is {g}, \
                         the host has {want}"
                    );
                }
            }
        }
    }
}
