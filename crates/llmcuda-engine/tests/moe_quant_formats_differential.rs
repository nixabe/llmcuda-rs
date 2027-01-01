//! Differential test: the MoE grouped GEMM's **community-quant** prologues
//! against the `llmcuda-kernels` scalar reference.
//!
//! ## Why this is separate from `moe_differential.rs`
//!
//! That file tests the shipped model's own expert stacks — Q6_K gate/up, Q8_0
//! down — on the real geometry, on real weights, through both the integer
//! tensor-core path and the fp32 one. It is the test that guards the numbers
//! in `docs/BENCHMARKS.md`.
//!
//! This one guards a path those files never take. `Q4_K_M`, the most common
//! community build of either architecture, stores `ffn_*_exps` as a *mixture*
//! of Q4_K, Q5_K and Q6_K depending on the layer, so an engine reading only
//! Q6_K and Q8_0 cannot load one at all. These three formats have no int8
//! tensor-core body — the MMA pair selection returns `None` for any pair
//! involving them — so
//! what is under test here is specifically the fp32 `dequant_tile` prologue.
//!
//! ## Why a small synthetic geometry and synthetic weights
//!
//! Both are forced. No file on this host holds a Q4_K expert stack, so the
//! weights have to be built; and requantizing one real layer's stacks (268 M
//! elements per projection) into three formats would dominate the suite's
//! runtime to exercise arithmetic that is identical at any width.
//!
//! What the geometry does have to keep is every property the prologue's
//! correctness rests on: `hidden` and `intermediate` are multiples of the
//! 128-element tile *and* of the 256-element k-quant superblock, so a lane's
//! four consecutive elements never straddle a scale group — which is the
//! assumption that lets these prologues read a scale once per tile.
//!
//! ## What is compared
//!
//! Device output against `naive_forward` over the **dequantized** weights —
//! not the pre-quantization floats. Comparing against those would fold each
//! format's own quantization error into the gate and measure the format
//! rather than the kernel. Routing is asserted to agree first, because a
//! divergence there would make the output comparison meaningless.
//!
//! SKIPS — reporting that it skipped — without a driver or a supported device.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice};
use llmcuda_cuda::device::{DeviceInfo, driver_available};
use llmcuda_cuda::kernels::moe::{
    ExpertQuant, MoeBuffers, MoeGeometry, MoeKernels, QuantTensor, to_device_layout,
};
use llmcuda_kernels::compare::{Tolerance, assert_matches, compare};
use llmcuda_kernels::moe::gemm::{ExpertWeights, naive_forward};
use llmcuda_kernels::moe::router::route_batch;
use llmcuda_kernels::quant::{
    QK_K, QK4_0, dequantize_q4_0, dequantize_q4_k, dequantize_q5_k, dequantize_q6_k,
    dequantize_q8_0, quantize_q4_0, quantize_q4_k, quantize_q5_k, quantize_q6_k, quantize_q8_0,
};
use llmcuda_kernels::rng::Xorshift64Star;

/// Whether a wide pass over stacks in these formats contracts binary16
/// activations from end to end (`MoeKernels::routed_fp16`): a gate and up of
/// a community format, or of two formats, and a K-quant down. The tuned
/// integer kernels quantize theirs, and make nothing infinite of an infinite
/// activation.
fn runs_fp16(gate: ExpertQuant, up: ExpertQuant, down: ExpertQuant) -> bool {
    use ExpertQuant::{Iq4Xs, Q4K, Q5K, Q8_0};
    (gate != up || matches!(gate, Iq4Xs | Q4K | Q5K)) && down != Q8_0
}

/// Small, but with every divisibility the real geometry has.
///
/// `hidden` and `intermediate` are multiples of 256, so they are multiples of
/// the 128-element tile and of a k-quant superblock at once. Shrinking either
/// below 256 would silently stop testing the k-quant path's group-alignment
/// assumption, which is the thing most likely to be wrong.
const HIDDEN: usize = 512;
const INTERMEDIATE: usize = 256;
const EXPERTS: usize = 8;
const TOP_K: usize = 2;
const BLOCK_SIZE: usize = 32;

fn geometry_at(max_tokens: usize) -> MoeGeometry {
    geometry_with(max_tokens, BLOCK_SIZE)
}

fn geometry_with(max_tokens: usize, block_size: usize) -> MoeGeometry {
    MoeGeometry {
        num_experts: EXPERTS,
        experts_per_token: TOP_K,
        hidden: HIDDEN,
        intermediate: INTERMEDIATE,
        block_size,
        max_tokens,
    }
}

fn device() -> Option<Arc<CudaContext>> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let ctx = match Cuda::open(0) {
        Ok(c) => c,
        Err(e) => {
            println!("SKIPPED: could not create a context on device 0: {e}");
            return None;
        }
    };
    let info = DeviceInfo::from_context(0, &ctx).expect("device properties readable");
    if !info.is_supported() {
        println!("SKIPPED: device 0 is below the sm_75 minimum");
        return None;
    }
    Some(ctx)
}

/// Quantize `src` into `quant` and return the serialized bytes plus the fp32
/// the scalar reference gets back out of them.
///
/// The second is what the kernel is claimed to compute with, so it is what
/// the reference must be run over.
fn pack(quant: ExpertQuant, src: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::new();
    let mut back = Vec::with_capacity(src.len());
    match quant {
        ExpertQuant::Q6K => {
            for x in src.as_chunks::<QK_K>().0 {
                let b = quantize_q6_k(x);
                bytes.extend_from_slice(&b.to_bytes());
                back.extend_from_slice(&dequantize_q6_k(&b));
            }
        }
        ExpertQuant::Q8_0 => {
            for x in src.as_chunks::<32>().0 {
                let b = quantize_q8_0(x);
                bytes.extend_from_slice(&b.to_bytes());
                back.extend_from_slice(&dequantize_q8_0(&b));
            }
        }
        ExpertQuant::Q4_0 => {
            for x in src.as_chunks::<QK4_0>().0 {
                let b = quantize_q4_0(x);
                bytes.extend_from_slice(&b.to_bytes());
                back.extend_from_slice(&dequantize_q4_0(&b));
            }
        }
        ExpertQuant::Q4K => {
            for x in src.as_chunks::<QK_K>().0 {
                let b = quantize_q4_k(x);
                bytes.extend_from_slice(&b.to_bytes());
                back.extend_from_slice(&dequantize_q4_k(&b));
            }
        }
        ExpertQuant::Q5K => {
            for x in src.as_chunks::<QK_K>().0 {
                let b = quantize_q5_k(x);
                bytes.extend_from_slice(&b.to_bytes());
                back.extend_from_slice(&dequantize_q5_k(&b));
            }
        }
        ExpertQuant::Iq4Xs => {
            for x in src.as_chunks::<QK_K>().0 {
                let b = llmcuda_kernels::quant::quantize_iq4_xs(x);
                bytes.extend_from_slice(&b);
                back.extend_from_slice(
                    &llmcuda_kernels::quant::dequantize_row_iq4_xs(&b).expect("one superblock"),
                );
            }
        }
    }
    (bytes, back)
}

/// Weight-like values: centred on zero, order 0.05, and *different per
/// expert* so a kernel that indexed the wrong expert stack cannot pass.
fn stack(seed: u64, experts: usize, out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut rng = Xorshift64Star::new(seed);
    let mut v = Vec::with_capacity(experts * out_dim * in_dim);
    for e in 0..experts {
        let scale = 0.02 * (1.0 + e as f32);
        for x in rng.vec_f32(out_dim * in_dim, -1.0, 1.0) {
            v.push(x * scale);
        }
    }
    v
}

/// The tolerance is looser than the LM head's because this is a two-layer
/// composition — a gate/up GEMM, a SwiGLU, then a down GEMM — summed in a
/// different order on each side and then accumulated over `TOP_K` experts.
/// Cosine is the gate that matters; `max_abs` is scaled to the output
/// magnitude rather than to the weights'.
const GATE: Tolerance = Tolerance {
    max_abs_error: 2e-4,
    max_rel_error: 1.0,
    min_cosine_similarity: 1.0 - 1e-7,
    allow_non_finite: false,
};

/// Every width the routing branches on.
///
/// The community path is selected per projection and then has to *not* be
/// launched twice, and which tuned branch it has to suppress depends on the
/// token count: one token takes the GEMV pair, `<= MOE_NARROW_DECODE_MAX`
/// takes the flat direct kernels, and above that the tiled ones. A bug in any
/// one of those is invisible at the other widths, and a double dispatch of
/// the down projection can pass a Q6_K control outright, because the second
/// kernel overwrites the first with the right answer.
fn check_widths(quant: ExpertQuant, label: &str, force_community: bool) {
    for (max_tokens, num_tokens) in [(1usize, 1usize), (2, 2), (4, 3), (8, 6)] {
        check_at(
            quant,
            &format!("{label} n={num_tokens}/{max_tokens}"),
            force_community,
            max_tokens,
            num_tokens,
        );
    }
}

fn check_at(
    quant: ExpertQuant,
    label: &str,
    force_community: bool,
    max_tokens: usize,
    num_tokens: usize,
) {
    check_mixed_at(quant, quant, label, force_community, max_tokens, num_tokens);
}

fn check_mixed_at(
    quant: ExpertQuant,
    down_quant: ExpertQuant,
    label: &str,
    force_community: bool,
    max_tokens: usize,
    num_tokens: usize,
) {
    check_case(
        quant,
        down_quant,
        label,
        force_community,
        geometry_at(max_tokens),
        num_tokens,
        None,
    );
}

/// The bound the integer tensor-core path is held to: its activations are
/// rounded to int8 a 32-element block, twice — into the gate and up
/// projections and again into the down projection — so it cannot meet the
/// fp32 gate, and is not asked to. The weights are exact on both paths, so
/// a mis-decoded format is far outside this: a wrong nibble, scale or
/// minimum moves the cosine in the second decimal.
const INT8_GATE: Tolerance = Tolerance {
    // The tuned kernels' own worst case through this harness is 3.5e-2, on
    // outputs of order one.
    max_abs_error: 1e-1,
    // Excluded, as `moe_differential.rs` excludes it for the tuned integer
    // path: the rounding is absolute, and the output has near-zero elements.
    max_rel_error: f32::INFINITY,
    min_cosine_similarity: 0.9999,
    allow_non_finite: false,
};

/// One case. `int8` is the tolerance of the tensor-core path, which is then
/// left on; `None` compares the fp32 path at [`GATE`].
fn check_case(
    quant: ExpertQuant,
    down_quant: ExpertQuant,
    label: &str,
    force_community: bool,
    g: MoeGeometry,
    num_tokens: usize,
    int8: Option<&Tolerance>,
) {
    check_triple_case(
        quant,
        quant,
        down_quant,
        label,
        force_community,
        g,
        num_tokens,
        int8,
    );
}

#[allow(clippy::too_many_arguments)]
fn check_triple_case(
    gate_quant: ExpertQuant,
    up_quant: ExpertQuant,
    down_quant: ExpertQuant,
    label: &str,
    force_community: bool,
    g: MoeGeometry,
    num_tokens: usize,
    int8: Option<&Tolerance>,
) {
    let mut rng = Xorshift64Star::new(0x0F17_0005);
    let logits: Vec<Vec<f32>> = (0..num_tokens)
        .map(|_| rng.vec_f32(EXPERTS, -1.0, 1.0))
        .collect();
    check_routed_case(
        [gate_quant, up_quant, down_quant],
        label,
        force_community,
        g,
        &logits,
        int8,
    );
}

/// A case whose tokens, a row of `logits` each, are routed by them.
fn check_routed_case(
    [gate_quant, up_quant, down_quant]: [ExpertQuant; 3],
    label: &str,
    force_community: bool,
    g: MoeGeometry,
    logits: &[Vec<f32>],
    int8: Option<&Tolerance>,
) {
    let Some(ctx) = device() else { return };
    let (num_tokens, num_experts, top_k) = (logits.len(), g.num_experts, g.experts_per_token);
    let (max_tokens, intermediate) = (g.max_tokens, g.intermediate);
    let stream = Cuda::default_stream(&ctx);
    let mut kernels = MoeKernels::new(&ctx, g).expect("kernels compile for sm_75");
    // Every format here is compared on the **fp32 path**, which is the one
    // under test: the three community-quant formats have no int8 body at all,
    // and forcing Q6_K and Q8_0 down the same path is what makes them a
    // control for this harness rather than a second measurement of the
    // tensor-core kernels that `moe_differential.rs` already covers.
    //
    // Without this the control fails — and instructively. Q6_K through the
    // int8 path lands at cosine 0.999989, max_abs 5.5e-4 against a reference
    // the fp32 path matches to 2e-4, because that path quantizes the
    // *activations* to int8 as well. That is a property of the integer
    // kernels, not of the Q6_K unpacking, and it is not what this file is
    // asking about.
    if int8.is_none() {
        kernels.disable_tensor_cores();
    }
    // The community formats have no tuned instantiation, so they always take
    // the `*_community` kernels while Q6_K and Q8_0 take the tuned ones. A
    // control that runs a *different kernel* from the cases is not a control
    // -- see `the_shipped_formats_pass_through_the_community_kernels_too`.
    kernels.force_community(force_community);
    let mut buffers = kernels.buffers(&stream).expect("buffers allocate");

    // --- weights ----------------------------------------------------------
    let gate_src = stack(0x6A7E_0001, num_experts, intermediate, HIDDEN);
    let up_src = stack(0x0BE0_0002, num_experts, intermediate, HIDDEN);
    let down_src = stack(0xD0E0_0003, num_experts, HIDDEN, intermediate);

    let (gate_bytes, gate_ref) = pack(gate_quant, &gate_src);
    let (up_bytes, up_ref) = pack(up_quant, &up_src);
    let (down_bytes, down_ref) = pack(down_quant, &down_src);

    let amax = gate_ref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let nonzero = gate_ref.iter().filter(|v| **v != 0.0).count();
    println!(
        "{label}: {} experts, gate |w| max {amax:.4e}, {:.1}% non-zero",
        num_experts,
        100.0 * nonzero as f64 / gate_ref.len() as f64,
    );
    assert!(amax > 0.0, "{label}: requantized gate stack is all zeros");
    assert!(
        nonzero > gate_ref.len() / 2,
        "{label}: over half the requantized stack is zero; the quantizer or \
         the serializer is wrong and every comparison below is vacuous",
    );

    let d_gate =
        Cuda::upload(&stream, &to_device_layout(gate_quant, &gate_bytes)).expect("upload gate");
    let d_up = Cuda::upload(&stream, &to_device_layout(up_quant, &up_bytes)).expect("upload up");
    let d_down =
        Cuda::upload(&stream, &to_device_layout(down_quant, &down_bytes)).expect("upload down");

    // --- activations and routing -----------------------------------------
    let mut rng = Xorshift64Star::new(0xAC17_0004);
    let hidden_states: Vec<Vec<f32>> = (0..num_tokens)
        .map(|_| rng.vec_f32(HIDDEN, -1.0, 1.0))
        .collect();
    let mut flat_hidden: Vec<f32> = hidden_states.concat();
    flat_hidden.resize(max_tokens * HIDDEN, 0.0);
    let d_hidden = Cuda::upload(&stream, &flat_hidden).expect("upload hidden");

    let mut flat_logits: Vec<f32> = logits.concat();
    flat_logits.resize(max_tokens * num_experts, 0.0);
    let d_logits = Cuda::upload(&stream, &flat_logits).expect("upload logits");

    let mut d_out = Cuda::alloc_zeros::<f32>(&stream, max_tokens * HIDDEN).expect("out allocates");
    let mut forward = |buffers: &mut MoeBuffers, tokens: usize, hidden: &CudaSlice<f32>| {
        kernels
            .set_valid_tokens(&stream, buffers, tokens)
            .expect("valid_tokens");
        // Through the entry the forward pass uses, which decides whether a
        // dispatch table is built. Routing and building it by hand here once
        // hid that a batch of two to four tokens in a community format got
        // none, and read a stale one.
        kernels
            .route_and_dispatch(
                &stream,
                buffers,
                &d_logits,
                [gate_quant, up_quant, down_quant],
            )
            .expect("route");
        kernels
            .grouped_forward(
                &stream,
                buffers,
                QuantTensor {
                    bytes: &d_gate,
                    quant: gate_quant,
                },
                QuantTensor {
                    bytes: &d_up,
                    quant: up_quant,
                },
                QuantTensor {
                    bytes: &d_down,
                    quant: down_quant,
                },
                hidden,
                &mut d_out,
            )
            .expect("grouped forward");
    };

    // --- device -----------------------------------------------------------
    // A pass of every row before the one that is compared, which leaves no
    // finite number in the scratch: not every path clears what it writes its
    // pairs' outputs to, so a pair it missed, or a row past the live ones it
    // read, would otherwise be a plausible number out of that pass.
    let poison = vec![f32::INFINITY; max_tokens * HIDDEN];
    let d_poison = Cuda::upload(&stream, &poison).expect("upload poison");
    forward(&mut buffers, max_tokens, &d_poison);
    let left = Cuda::download(&stream, buffers.partial()).expect("partials back");
    let pairs = max_tokens * top_k * HIDDEN;
    assert!(
        int8.is_some_and(|_| !runs_fp16(gate_quant, up_quant, down_quant))
            || left[..pairs].iter().all(|x| !x.is_finite()),
        "{label}: the pass before left finite partials, so the next proves nothing of them",
    );
    forward(&mut buffers, num_tokens, &d_hidden);
    Cuda::synchronize(&stream).expect("sync");
    let got = Cuda::download(&stream, &d_out).expect("out back");

    // --- reference over the dequantized weights ---------------------------
    let routing = route_batch(logits, top_k);
    let ids = Cuda::download(&stream, buffers.topk_ids()).expect("ids back");
    for (t, decision) in routing.iter().enumerate() {
        let routed = ids[t * top_k..][..top_k].iter().map(|&e| e as u32);
        assert!(
            routed.eq(decision.expert_ids.iter().copied()),
            "{label}, token {t}: routed to {:?}, not {:?}",
            &ids[t * top_k..][..top_k],
            decision.expert_ids
        );
    }
    let experts: Vec<ExpertWeights> = (0..num_experts)
        .map(|e| {
            let gu = intermediate * HIDDEN;
            let dn = HIDDEN * intermediate;
            ExpertWeights {
                gate: gate_ref[e * gu..(e + 1) * gu].to_vec(),
                up: up_ref[e * gu..(e + 1) * gu].to_vec(),
                down: down_ref[e * dn..(e + 1) * dn].to_vec(),
            }
        })
        .collect();
    let reference = naive_forward(&hidden_states, &routing, &experts, HIDDEN, intermediate);

    for (t, want) in reference.iter().enumerate() {
        let have = &got[t * HIDDEN..(t + 1) * HIDDEN];
        println!("{label}, token {t}: {}", compare(have, want));
        assert_matches(have, want, int8.unwrap_or(&GATE));
    }
}

/// The community formats on the integer tensor cores (`kernels::moe_kq`):
/// every gate/up format against every down format it can sit beside, at
/// both compiled slot tiles, with dispatch blocks that are full, ragged and
/// more than one to an expert.
#[test]
fn the_community_formats_match_the_reference_on_the_tensor_cores() {
    use ExpertQuant::{Iq4Xs, Q4K, Q5K, Q6K, Q8_0};
    for (gate, down, label) in [
        // The control: the tuned integer kernels, through this harness.
        (Q6K, Q8_0, "q6_K / q8_0"),
        (Q4K, Q4K, "q4_K / q4_K"),
        (Q5K, Q5K, "q5_K / q5_K"),
        (Iq4Xs, Iq4Xs, "iq4_xs / iq4_xs"),
        (Q4K, Q6K, "q4_K / q6_K"),
        (Q4K, Q5K, "q4_K / q5_K"),
        (Iq4Xs, Q5K, "iq4_xs / q5_K"),
        (Q5K, Q6K, "q5_K / q6_K"),
        // The tuned down kernel reading what the community gate/up wrote.
        (Q5K, Q8_0, "q5_K / q8_0"),
        // And the community down kernel reading the tuned gate/up's output.
        (Q6K, Q5K, "q6_K / q5_K"),
        (Q8_0, Q4K, "q8_0 / q4_K"),
    ] {
        for (max_tokens, num_tokens, block_size) in [
            (64usize, 6usize, 32usize),
            (64, 64, 32),
            (96, 77, 32),
            (160, 160, 64),
            (256, 201, 64),
        ] {
            check_case(
                gate,
                down,
                &format!("{label} int8 n={num_tokens}/{max_tokens} block {block_size}"),
                false,
                geometry_with(max_tokens, block_size),
                num_tokens,
                Some(&INT8_GATE),
            );
        }
    }
}

/// Router logits of `rows` tokens most of which have no softmax, a kind
/// after another from kind `first` on: a NaN among finite ones, a `+inf`, a
/// real row, nothing but `-inf`, nothing but NaN.
fn logits_without_a_softmax(rows: usize, first: usize, experts: usize) -> Vec<Vec<f32>> {
    let mut rng = Xorshift64Star::new(0x0F17_0006);
    (first..first + rows)
        .map(|t| {
            let mut row = rng.vec_f32(experts, -1.0, 1.0);
            match t % 5 {
                0 => row[t % experts] = f32::NAN,
                1 => row[t % experts] = f32::INFINITY,
                2 => {}
                3 => row.fill(f32::NEG_INFINITY),
                _ => row.fill(f32::NAN),
            }
            row
        })
        .collect()
}

/// A token whose router logits are not all numbers is routed to experts there
/// are, each once, like any other: the kernels read an expert's weights at
/// its id, and the one of them that writes its pairs' rows over the last
/// pass's without clearing them has to be given every pair. The rows are
/// those of a pass of infinities before, as in every case here.
#[test]
fn a_token_with_no_softmax_reaches_experts_that_are_there() {
    use ExpertQuant::{Iq4Xs, Q4K, Q5K, Q6K, Q8_0};
    for (formats, label) in [
        ([Iq4Xs, Iq4Xs, Q4K], "iq4_xs/iq4_xs/q4_K"),
        ([Q4K, Q5K, Q6K], "q4_K/q5_K/q6_K"),
        ([Q6K, Q6K, Q8_0], "q6_K/q6_K/q8_0"),
    ] {
        for (max_tokens, num_tokens) in [(1usize, 1usize), (3, 3), (8, 6), (8, 8)] {
            for first in 0..5 {
                check_routed_case(
                    formats,
                    &format!("{label} n={num_tokens}/{max_tokens}, no softmax from {first}"),
                    false,
                    geometry_at(max_tokens),
                    &logits_without_a_softmax(num_tokens, first, EXPERTS),
                    None,
                );
            }
        }
        for (max_tokens, num_tokens, block_size) in
            [(64usize, 48usize, 32usize), (64, 64, 32), (160, 140, 64)]
        {
            check_routed_case(
                formats,
                &format!("{label} n={num_tokens}/{max_tokens} block {block_size}, no softmax"),
                false,
                geometry_with(max_tokens, block_size),
                &logits_without_a_softmax(num_tokens, 0, EXPERTS),
                Some(&INT8_GATE),
            );
        }
    }
}

/// The same where a narrow pass lays its table in pair order, which it does
/// of no more pairs than there are experts: eight tokens of eight pairs,
/// every one the same row, so that they name the same experts. More of them
/// would name one than a block has slots, were a token's own not distinct.
#[test]
fn a_batch_with_no_softmax_shares_its_experts_blocks() {
    let g = MoeGeometry {
        num_experts: 64,
        experts_per_token: 8,
        ..geometry_at(8)
    };
    for kind in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        check_routed_case(
            [ExpertQuant::Q4K; 3],
            &format!("q4_K, eight rows of {kind}"),
            false,
            g,
            &vec![vec![kind; 64]; 8],
            None,
        );
    }
}

/// The table a narrow pass lays from its tokens' ids (`kq_quant16_flat`)
/// stays inside its blocks for ids no router leaves: one expert for every
/// pair of a token, whose later pairs are more than a block has slots for,
/// and experts there are none of.
#[test]
fn a_table_laid_from_ids_no_router_leaves_stays_in_its_blocks() {
    let Some(ctx) = device() else { return };
    let (tokens, top_k, experts) = (8usize, 8usize, 64usize);
    let g = MoeGeometry {
        num_experts: experts,
        experts_per_token: top_k,
        ..geometry_at(tokens)
    };
    let stream = Cuda::default_stream(&ctx);
    let mut kernels = MoeKernels::new(&ctx, g).expect("kernels compile for sm_75");
    kernels.disable_tensor_cores();
    let mut buffers = kernels.buffers(&stream).expect("buffers allocate");
    let quant = ExpertQuant::Q4K;
    // Only where they are read from matters.
    let bytes = g.stack_elements() / quant.block_elements() * quant.block_bytes();
    let weights = || Cuda::alloc_zeros::<u8>(&stream, bytes).expect("weights");
    let (gate, up, down) = (weights(), weights(), weights());
    let hidden = Cuda::upload(&stream, &vec![0.5f32; tokens * HIDDEN]).expect("upload");
    let logits = Cuda::alloc_zeros::<f32>(&stream, tokens * experts).expect("logits");
    let mut out = Cuda::alloc_zeros::<f32>(&stream, tokens * HIDDEN).expect("out");
    let tensor = |bytes| QuantTensor { bytes, quant };
    let pairs = tokens * top_k;
    for (ids, live) in [
        (vec![3i32; pairs], true),
        (vec![experts as i32; pairs], false),
        (vec![i32::MAX; pairs], false),
        (vec![i32::MIN; pairs], false),
    ] {
        kernels
            .set_valid_tokens(&stream, &mut buffers, tokens)
            .expect("valid_tokens");
        kernels
            .route_and_dispatch(&stream, &mut buffers, &logits, [quant; 3])
            .expect("route");
        // Over what the router wrote.
        assert_eq!(buffers.topk_ids().len(), pairs);
        // SAFETY: any bits are an integer, and all are written here.
        let mut host = unsafe { Cuda::alloc_host::<i32>(&ctx, pairs) }.expect("host");
        Cuda::host_slice_mut(&mut host)
            .expect("slice")
            .copy_from_slice(&ids);
        let at = Cuda::address(buffers.topk_ids(), &stream);
        // SAFETY: the whole of the ids, which `buffers` keeps past the
        // synchronize below.
        unsafe { Cuda::copy_from_pinned_raw(&stream, &host, 0, at, pairs * size_of::<i32>()) }
            .expect("ids over");
        kernels
            .grouped_forward(
                &stream,
                &mut buffers,
                tensor(&gate),
                tensor(&up),
                tensor(&down),
                &hidden,
                &mut out,
            )
            .expect("grouped forward");
        Cuda::synchronize(&stream).expect("sync");
        let owners = Cuda::download(&stream, buffers.expert_ids()).expect("owners back");
        let slots = Cuda::download(&stream, buffers.sorted_token_ids()).expect("slots back");
        if !live {
            assert!(owners.iter().all(|&e| e == -1), "{}: {owners:?}", ids[0]);
            continue;
        }
        // The first token's pairs each have a block, full, of their own and
        // the later tokens' pairs in order.
        for (p, block) in slots.chunks(BLOCK_SIZE).take(top_k).enumerate() {
            let later = (top_k..).take(BLOCK_SIZE - 1);
            let want: Vec<i32> = [p].into_iter().chain(later).map(|q| q as i32).collect();
            assert_eq!((owners[p], block), (3, &want[..]), "block {p}");
        }
        assert!(owners[top_k..].iter().all(|&e| e == -1), "{owners:?}");
    }
}

#[test]
fn the_q4_0_expert_prologue_matches_the_scalar_reference() {
    check_widths(ExpertQuant::Q4_0, "q4_0", false);
}

#[test]
fn the_q4_k_expert_prologue_matches_the_scalar_reference() {
    check_widths(ExpertQuant::Q4K, "q4_K", false);
}

#[test]
fn the_q5_k_expert_prologue_matches_the_scalar_reference() {
    check_widths(ExpertQuant::Q5K, "q5_K", false);
}

#[test]
fn the_iq4_xs_expert_prologue_matches_the_scalar_reference() {
    check_widths(ExpertQuant::Iq4Xs, "iq4_xs", false);
}

/// The narrow integer kernels at the other row widths of the down
/// projection's input. They cover two superblocks a trip: 512, a shipped
/// expert's, is one trip, whose activations a warp keeps across its rows;
/// 768 is a trip and a half, read again for every group of rows; and 256,
/// every other test's here, half of one.
#[test]
fn the_narrow_kernels_match_the_reference_at_one_trip_and_at_several() {
    use ExpertQuant::{Iq4Xs, Q4K, Q5K};
    for (quant, down, label) in [
        (Iq4Xs, Iq4Xs, "iq4_xs/iq4_xs"),
        (Iq4Xs, Q4K, "iq4_xs/q4_K"),
        (Q4K, Q5K, "q4_K/q5_K"),
        (Q5K, Q4K, "q5_K/q4_K"),
    ] {
        for intermediate in [512usize, 768] {
            for (max_tokens, num_tokens) in [(1usize, 1usize), (3, 3), (8, 6)] {
                check_case(
                    quant,
                    down,
                    &format!("{label} n={num_tokens}/{max_tokens} rows of {intermediate}"),
                    false,
                    MoeGeometry {
                        intermediate,
                        ..geometry_at(max_tokens)
                    },
                    num_tokens,
                    None,
                );
            }
        }
    }
}

/// The three tests above run a narrow pass's own kernels for these formats
/// (`kernels::moe_kq`, one warp a row with its scales read once). This runs
/// the `*_community` kernels they replaced there, which a wide fp32 pass and
/// Q4_0 still take.
#[test]
fn the_community_kernels_still_read_the_formats_they_were_written_for() {
    for (q, l) in [
        (ExpertQuant::Q4K, "q4_K"),
        (ExpertQuant::Q5K, "q5_K"),
        (ExpertQuant::Iq4Xs, "iq4_xs"),
    ] {
        check_widths(q, &format!("{l} community"), true);
    }
}

/// The two formats the shipped files use, on the fp32 path, through the same
/// synthetic harness.
///
/// Not redundant with `moe_differential.rs`: this runs them at a geometry and
/// a weight distribution that file never exercises, so a prologue that was
/// accidentally depending on the real shape shows up here. It is also the
/// control — if these fail, the harness is wrong rather than the community
/// prologues, and the tolerance below is not evidence about anything.
#[test]
fn the_shipped_formats_pass_the_same_harness() {
    check_widths(ExpertQuant::Q6K, "q6_K", false);
    check_widths(ExpertQuant::Q8_0, "q8_0", false);
}

/// The control that actually covers the code under test.
///
/// `the_shipped_formats_pass_the_same_harness` above runs Q6_K and Q8_0
/// through the *tuned* kernels, because those are the only formats with a
/// tuned instantiation. So it proves the harness is sound and proves nothing
/// about the `*_community` kernels the three cases above run on -- a control
/// on a different kernel from the cases, which is the exact trap
/// `docs/TESTING.md` records from the first attempt at these formats.
///
/// This one pins `force_community`, so Q6_K and Q8_0 go through the same four
/// kernels the community formats do. If the community kernels are wrong, this
/// fails on a format whose unpacking is independently known-good, which
/// separates "the kernel is wrong" from "the unpacker is wrong" in one run.
#[test]
fn the_shipped_formats_pass_through_the_community_kernels_too() {
    check_widths(ExpertQuant::Q6K, "q6_K via community", true);
    check_widths(ExpertQuant::Q8_0, "q8_0 via community", true);
}

/// The shared expert's community kernels, against a host SwiGLU MLP.
///
/// `grouped_forward` above drives the *routed* experts only, so without this
/// `moe_shared_ffn_community` and `moe_shared_down_community` would ship with
/// no differential at all -- which `AGENTS.md` says is not done, however
/// carefully the routed pair was checked.
///
/// Same control discipline: Q6_K and Q8_0 are run through the community
/// kernels too, so a green result on the three community formats is not resting on
/// a control that took a different path.
fn check_shared(quant: ExpertQuant, label: &str, force_community: bool, max_tokens: usize) {
    let Some(ctx) = device() else { return };
    let g = geometry_at(max_tokens);
    let stream = Cuda::default_stream(&ctx);
    let mut kernels = MoeKernels::new(&ctx, g).expect("kernels compile for sm_75");
    kernels.disable_tensor_cores();
    kernels.force_community(force_community);
    let mut buffers = kernels.buffers(&stream).expect("buffers allocate");

    let gate_src = stack(0x5EED_0011, 1, INTERMEDIATE, HIDDEN);
    let up_src = stack(0x5EED_0012, 1, INTERMEDIATE, HIDDEN);
    let down_src = stack(0x5EED_0013, 1, HIDDEN, INTERMEDIATE);
    let (gate_bytes, gate_ref) = pack(quant, &gate_src);
    let (up_bytes, up_ref) = pack(quant, &up_src);
    let (down_bytes, down_ref) = pack(quant, &down_src);
    // Through `to_device_layout` like every other upload: Q6_K is re-strided
    // from the file's 210 bytes per superblock to the device's 224, and
    // skipping it makes the tensor look 480 superblocks long instead of 512.
    let d_gate = Cuda::upload(&stream, &to_device_layout(quant, &gate_bytes)).expect("gate up");
    let d_up = Cuda::upload(&stream, &to_device_layout(quant, &up_bytes)).expect("up up");
    let d_down = Cuda::upload(&stream, &to_device_layout(quant, &down_bytes)).expect("down up");

    let mut rng = Xorshift64Star::new(0x_5A5E_0001);
    let mut x = rng.vec_f32(max_tokens * HIDDEN, -1.0, 1.0);
    x.resize(max_tokens * HIDDEN, 0.0);
    let d_x = Cuda::upload(&stream, &x).expect("x up");
    let mut d_out = Cuda::alloc_zeros::<f32>(&stream, max_tokens * HIDDEN).expect("out alloc");
    kernels
        .set_valid_tokens(&stream, &mut buffers, max_tokens)
        .expect("valid tokens");
    kernels
        .shared_expert(
            &stream,
            &mut buffers,
            QuantTensor {
                bytes: &d_gate,
                quant,
            },
            QuantTensor {
                bytes: &d_up,
                quant,
            },
            QuantTensor {
                bytes: &d_down,
                quant,
            },
            &d_x,
            &mut d_out,
        )
        .expect("shared expert");
    Cuda::synchronize(&stream).expect("sync");
    let got = Cuda::download(&stream, &d_out).expect("out back");

    // Host reference over the *dequantized* weights, so quantization error is
    // on both sides and what is left is the unpacking and the contraction.
    for t in 0..max_tokens {
        let xt = &x[t * HIDDEN..(t + 1) * HIDDEN];
        let mut want = vec![0.0f32; HIDDEN];
        let mut act = vec![0.0f32; INTERMEDIATE];
        for r in 0..INTERMEDIATE {
            let (mut gsum, mut usum) = (0.0f32, 0.0f32);
            for k in 0..HIDDEN {
                gsum += gate_ref[r * HIDDEN + k] * xt[k];
                usum += up_ref[r * HIDDEN + k] * xt[k];
            }
            act[r] = (gsum / (1.0 + (-gsum).exp())) * usum;
        }
        for h in 0..HIDDEN {
            let mut acc = 0.0f32;
            for j in 0..INTERMEDIATE {
                acc += down_ref[h * INTERMEDIATE + j] * act[j];
            }
            want[h] = acc;
        }
        let have = &got[t * HIDDEN..(t + 1) * HIDDEN];
        println!("{label} shared, token {t}: {}", compare(have, &want));
        assert_matches(have, &want, &GATE);
    }
}

#[test]
fn the_shared_expert_reads_the_community_formats() {
    for (q, l) in [
        (ExpertQuant::Q4_0, "q4_0"),
        (ExpertQuant::Q4K, "q4_K"),
        (ExpertQuant::Q5K, "q5_K"),
        (ExpertQuant::Iq4Xs, "iq4_xs"),
    ] {
        for width in [1usize, 4, 8] {
            check_shared(q, l, false, width);
        }
    }
}

#[test]
fn the_shared_expert_control_goes_through_the_community_kernels() {
    for (q, l) in [(ExpertQuant::Q6K, "q6_K"), (ExpertQuant::Q8_0, "q8_0")] {
        for width in [1usize, 4, 8] {
            check_shared(q, l, true, width);
            check_shared(q, l, false, width);
        }
    }
}

/// A narrow batch must keep gate/up and down in the same dispatch order.
#[test]
fn k2_mixed_q4_q6_batches_match_the_scalar_reference() {
    for (gate, down) in [
        (ExpertQuant::Q4K, ExpertQuant::Q6K),
        (ExpertQuant::Q6K, ExpertQuant::Q4K),
    ] {
        for width in [2, 4, 8] {
            check_mixed_at(
                gate,
                down,
                &format!("mixed {gate:?}/{down:?} n={width}"),
                false,
                width,
                width,
            );
        }
    }
}

/// Mixed gate/up expert formats (as `QUASAR-Q4_K_M` and `QUASAR-Q4_K_XL`
/// store on several layers) take `moe_kq` at both narrow and wide widths.
#[test]
fn mixed_gate_up_formats_match_the_reference_narrow_and_wide() {
    use ExpertQuant::{Iq4Xs, Q4K, Q5K, Q6K};
    for (gate, up, down, label) in [
        (Iq4Xs, Q4K, Q4K, "iq4_xs/q4_K/q4_K"),
        (Q4K, Iq4Xs, Q4K, "q4_K/iq4_xs/q4_K"),
        (Q5K, Iq4Xs, Q4K, "q5_K/iq4_xs/q4_K"),
        (Iq4Xs, Q5K, Q4K, "iq4_xs/q5_K/q4_K"),
        (Q4K, Q5K, Q5K, "q4_K/q5_K/q5_K"),
        (Q5K, Q4K, Q5K, "q5_K/q4_K/q5_K"),
    ] {
        for (max_tokens, num_tokens) in [(1usize, 1usize), (3, 3), (8, 6)] {
            check_triple_case(
                gate,
                up,
                down,
                &format!("{label} narrow n={num_tokens}/{max_tokens}"),
                false,
                geometry_at(max_tokens),
                num_tokens,
                None,
            );
        }
        for (max_tokens, num_tokens, block_size) in [(64usize, 48usize, 32usize), (160, 140, 64)] {
            check_triple_case(
                gate,
                up,
                down,
                &format!("{label} wide n={num_tokens}/{max_tokens} block {block_size}"),
                false,
                geometry_with(max_tokens, block_size),
                num_tokens,
                Some(&INT8_GATE),
            );
        }
    }
    // Mixed Q6_K + K-quant gate/up on the wide tensor-core path.
    for (gate, up, down, label) in [
        (Q4K, Q6K, Q4K, "q4_K/q6_K/q4_K"),
        (Q6K, Q5K, Q5K, "q6_K/q5_K/q5_K"),
    ] {
        check_triple_case(
            gate,
            up,
            down,
            &format!("{label} wide n=64/64 block 32"),
            false,
            geometry_with(64, 32),
            64,
            Some(&INT8_GATE),
        );
    }
}
