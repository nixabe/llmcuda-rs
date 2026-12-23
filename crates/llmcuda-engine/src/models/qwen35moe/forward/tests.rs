use super::*;

fn config() -> ModelConfig {
    ModelConfig::qwen3_6_35b_a3b()
}

/// `alias_q8_0` must refuse every format `alias_projection` accepts but
/// the GDN block cannot read.
///
/// `alias_projection` accepts Q8_0, bf16, Q6_K and f16 because the head
/// GEMV has a reader for each; letting one of the others through here
/// would unpack 210-byte superblocks with the 34-byte Q8_0 unpacker and
/// generate fluent, wrong text.
///
/// The check is tested through the pure `require_q8_0` rather than
/// `alias_q8_0` because the latter needs a *resident* tensor in a format
/// no file on this host stores.
#[test]
fn only_q8_0_may_be_aliased_as_q8_0() {
    assert!(
        require_q8_0(Role::GdnQkv, Some(0), GgmlType::Q8_0).is_ok(),
        "the format both shipped files store must still load",
    );

    // Every other format `alias_projection` will hand back bytes for.
    for found in [GgmlType::Q6K, GgmlType::Bf16, GgmlType::F16] {
        let err = require_q8_0(Role::GdnQkv, Some(0), found)
            .expect_err("a format the GDN block cannot read must be refused");
        let ForwardError::WrongQuant {
            role,
            layer,
            found: reported,
            expected,
        } = err
        else {
            panic!("expected WrongQuant for {found:?}, got {err}");
        };
        assert_eq!(role, Role::GdnQkv);
        assert_eq!(layer, Some(0));
        assert_eq!(reported, found, "the error must name the format found");
        assert_eq!(expected, GgmlType::Q8_0);
    }

    // And a format it would have rejected anyway, so the guard does not
    // accidentally narrow to only the four above.
    assert!(require_q8_0(Role::GdnOut, None, GgmlType::F32).is_err());
}

/// The fallback embedding gather against the scalar references, on a
/// device, for every format it claims to read.
///
/// Exact equality, not a tolerance. A gather does no summation — it
/// unpacks a code and applies at most a scale and a min — so the device
/// result is bit-identical to `dequantize_*` or the unpacking is wrong. A
/// tolerance could hide a systematically wrong sub-scale, which is the
/// failure mode the k-quants actually have. The affine formats stay exact
/// only because the kernel is built with implicit fusion off and spells
/// no `mul_add`; were the subtraction to contract into an FMA, this test
/// is what fails.
///
/// The tables are synthetic because no file on this host stores
/// `token_embd.weight` in any of these formats — that is precisely why
/// the kernel exists. Rows differ in magnitude from one another so a
/// kernel that dropped `d`, or fixed a sub-scale, shows up.
///
/// SKIPS — reporting that it skipped — without a driver or a device.
#[test]
fn the_fallback_embedding_gather_matches_the_scalar_references() {
    use llmcuda_cuda::device::driver_available;
    use llmcuda_kernels::quant::{
        dequantize_q4_0, dequantize_q4_k, dequantize_q5_k, dequantize_q6_k, dequantize_row_f16,
        quantize_q4_0, quantize_q4_k, quantize_q5_k, quantize_q6_k,
    };

    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let Ok(ctx) = Cuda::open(0) else {
        println!("SKIPPED: could not create a context on device 0");
        return;
    };

    const HIDDEN: usize = 512;
    const VOCAB: usize = 16;

    // Rows that differ in scale as well as in shape.
    let rows: Vec<[f32; HIDDEN]> = (0..VOCAB)
        .map(|v| {
            let mut row = [0.0f32; HIDDEN];
            for (i, x) in row.iter_mut().enumerate() {
                let t = (i as f32) / (HIDDEN as f32) * std::f32::consts::TAU;
                *x = t.sin() * (1.0 + v as f32) * 0.01;
            }
            row
        })
        .collect();

    let module = llmcuda_cuda::kernels::load_rust_kernels(&ctx).expect("load module");
    let f = Cuda::kernel(&module, "fwd_embed_quant").expect("the fallback gather entry point");
    let stream = Cuda::default_stream(&ctx);

    // Ids out of order and with a repeat, so a kernel that ignored `ids`
    // and walked the table sequentially cannot pass.
    let ids: Vec<i32> = vec![3, 0, 15, 7, 7];
    let tokens = ids.len();
    let d_ids = Cuda::upload(&stream, ids.as_slice()).expect("upload ids");

    // (name, format code, packer) for every format the gather claims.
    type Packer = fn(&[[f32; HIDDEN]]) -> (Vec<u8>, Vec<f32>);
    let cases: [(&str, i32, Packer); 5] = [
        ("q6_K", 0, |rows| {
            let (mut b, mut r) = (Vec::new(), Vec::new());
            for row in rows {
                for sb in row.as_chunks::<256>().0 {
                    let q = quantize_q6_k(sb);
                    b.extend_from_slice(&q.to_bytes());
                    r.extend_from_slice(&dequantize_q6_k(&q));
                }
            }
            (b, r)
        }),
        ("q4_0", 1, |rows| {
            let (mut b, mut r) = (Vec::new(), Vec::new());
            for row in rows {
                for blk in row.as_chunks::<32>().0 {
                    let q = quantize_q4_0(blk);
                    b.extend_from_slice(&q.to_bytes());
                    r.extend_from_slice(&dequantize_q4_0(&q));
                }
            }
            (b, r)
        }),
        ("q4_K", 2, |rows| {
            let (mut b, mut r) = (Vec::new(), Vec::new());
            for row in rows {
                for sb in row.as_chunks::<256>().0 {
                    let q = quantize_q4_k(sb);
                    b.extend_from_slice(&q.to_bytes());
                    r.extend_from_slice(&dequantize_q4_k(&q));
                }
            }
            (b, r)
        }),
        ("q5_K", 3, |rows| {
            let (mut b, mut r) = (Vec::new(), Vec::new());
            for row in rows {
                for sb in row.as_chunks::<256>().0 {
                    let q = quantize_q5_k(sb);
                    b.extend_from_slice(&q.to_bytes());
                    r.extend_from_slice(&dequantize_q5_k(&q));
                }
            }
            (b, r)
        }),
        ("f16", 4, |rows| {
            let mut b = Vec::new();
            for row in rows {
                for &v in row.iter() {
                    b.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                }
            }
            let r = dequantize_row_f16(&b);
            (b, r)
        }),
    ];

    for (name, code, pack) in cases {
        let (table, reference) = pack(&rows);
        assert_eq!(reference.len(), VOCAB * HIDDEN, "{name}: reference length");

        let d_table = Cuda::upload(&stream, table.as_slice()).expect("upload table");
        let mut d_out =
            Cuda::alloc_zeros::<f32>(&stream, tokens * HIDDEN).expect("allocate output");

        let (hidden_i32, tokens_i32) = (HIDDEN as i32, tokens as i32);
        let cfg = LaunchDims {
            grid_dim: (tokens as u32, 1, 1),
            block_dim: (EMBED_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(&stream, &f);
        builder
            .arg(&d_table)
            .arg(&d_ids)
            .arg(&mut d_out)
            .arg(&hidden_i32)
            .arg(&tokens_i32)
            .arg(&code);
        // SAFETY: one block per token, the in-row loop is bounded by
        // `hidden`, every id is below `VOCAB`, and the table holds
        // `VOCAB * HIDDEN` elements in the format `code` names, as the
        // length assertion above checks.
        unsafe { builder.launch(cfg) }.expect("launch the fallback gather");
        let got = Cuda::download(&stream, &d_out).expect("copy back");

        for (t, &id) in ids.iter().enumerate() {
            let want = &reference[id as usize * HIDDEN..(id as usize + 1) * HIDDEN];
            let have = &got[t * HIDDEN..(t + 1) * HIDDEN];
            assert_eq!(
                have, want,
                "{name}, token {t} (id {id}): the gather is not \
                     bit-identical to the scalar reference",
            );
        }
        println!("{name} gather: {tokens} rows x {HIDDEN}, bit-identical");
    }
}

#[test]
fn the_embedding_grid_comes_from_the_geometry_and_the_count_from_an_argument() {
    // AGENTS.md rule 5. The grid is `max_tokens` blocks and the live count
    // is a guard inside the kernel, so the launch shape does not change
    // with the batch and stays replayable from a captured graph.
    assert!(
        llmcuda_cuda::kernels::rust_kernel_source("fwd_embed_quant")
            .contains("if t >= n_tokens {\n        return;")
    );
}

/// The engine's filter drops what a block holds in a form of its own,
/// and nothing else: the attention projections in every format, the GDN
/// projections only when Q8_0 (any other format has no repack and the
/// stored bytes are the only copy).
#[test]
fn the_entry_filter_drops_only_what_a_block_holds_itself() {
    let c = config();
    let ffn = c.ffn;
    for role in [Role::AttnQGate, Role::AttnK, Role::AttnV, Role::AttnOut] {
        for ty in [GgmlType::Q8_0, GgmlType::Bf16, GgmlType::Q6K, GgmlType::F16] {
            assert!(!arena_holds_entry(ffn, role, ty), "{role} {ty:?}");
        }
    }
    for role in [Role::GdnQkv, Role::GdnGate, Role::GdnOut] {
        assert!(!arena_holds_entry(ffn, role, GgmlType::Q8_0), "{role} Q8_0");
        for ty in [GgmlType::Q6K, GgmlType::Q4K, GgmlType::Bf16] {
            assert!(arena_holds_entry(ffn, role, ty), "{role} {ty:?}");
        }
    }
    // The norms the blocks copy stay: 60 KiB a layer, and `InputNorm`
    // is one role across both layer kinds.
    for role in [
        Role::InputNorm,
        Role::AttnQNorm,
        Role::AttnKNorm,
        Role::GdnConv1d,
        Role::GdnNorm,
        Role::GdnAlpha,
        Role::TokenEmbedding,
        Role::LmHead,
    ] {
        assert!(arena_holds_entry(ffn, role, GgmlType::F32), "{role}");
    }
    // And the FFN split is untouched by the format.
    for role in MOE_OWNED_ROLES {
        assert!(!arena_holds_entry(ffn, role, GgmlType::Q6K), "{role}");
    }
    let dense = ModelConfig::qwen3_8_27b();
    for role in DENSE_FFN_OWNED_ROLES {
        assert!(
            !arena_holds_entry(dense.ffn, role, GgmlType::Q8_0),
            "{role}"
        );
    }
}
