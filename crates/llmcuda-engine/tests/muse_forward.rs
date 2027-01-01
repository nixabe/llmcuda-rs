//! The `muse-glimmer` device forward against a llama.cpp capture
//! (`tools/oracle/capture`, `.golden/muse-golden.bin`), and against itself
//! across the ways a prompt can be cut into passes and decode steps.
//!
//! Needs a device, the model and its capture; skips without them. To make
//! the capture:
//!
//! ```text
//! tools/oracle/capture models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
//!     .golden/muse-golden.bin "The capital of France is Paris. The capital of Germany is \
//!     Berlin. The capital of Japan is" 'l_out-[0-9]+,result_output'
//! ```
#![cfg(feature = "cuda")]

#[path = "golden.rs"]
mod golden;

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::models::muse_glimmer::MuseError;
use llmcuda_engine::models::muse_glimmer::cuda::{HostRow, MuseModel, MusePass, MuseState, Tap};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;

const DEFAULT_MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
);
const DEFAULT_GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.golden/muse-golden.bin");

/// Floor on a layer's residual stream against llama.cpp's. Both sides
/// round activations before each product — llama.cpp to q8_1, this
/// forward to binary16 — so the streams part by quantization noise that
/// grows with depth. Measured on UD-Q4_K_XL: 0.99999 at layer 0, worst
/// 0.99989 at layer 50.
const L_OUT_COSINE: f32 = 0.9995;
/// Floor on the last position's logits. Measured: 0.999988, max-abs 0.22
/// on logits capped at 20. The argmax is asserted equal.
const LOGIT_COSINE: f32 = 0.9999;
/// Floor on a layer, and the logits, through the library against through
/// `hgemm`: the same operands summed in another order.
const LIBRARY_COSINE: f32 = 0.99999;

/// Held by each test while its model is resident: the weights are 14.6
/// GiB and the card 47.3, so four tests at once fail out of memory instead
/// of running slower.
static RESIDENT_MODEL: Mutex<()> = Mutex::new(());

struct Setup {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    model: MuseModel,
    golden: golden::Golden,
    // Last, so it is released after the model is freed.
    _resident: MutexGuard<'static, ()>,
}

fn setup() -> Option<Setup> {
    let resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let path =
        std::env::var_os("LLMCUDA_MUSE_MODEL").map_or_else(|| DEFAULT_MODEL.into(), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no Muse model at {}", path.display());
        return None;
    }
    let gpath = std::env::var_os("LLMCUDA_MUSE_GOLDEN")
        .map_or_else(|| DEFAULT_GOLDEN.into(), PathBuf::from);
    if !gpath.exists() {
        println!("SKIPPED: no Muse capture at {}", gpath.display());
        return None;
    }
    let golden = golden::Golden::load(gpath).expect("the capture loads");
    let file = GgufFile::open(&path).expect("the model parses");
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let model = MuseModel::load(&ctx, &stream, &file).expect("the model loads");
    Some(Setup {
        ctx,
        stream,
        model,
        golden,
        _resident: resident,
    })
}

fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}

fn logits(s: &Setup, pass: &MusePass, rows: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * s.model.vocab()];
    Cuda::copy_to_host(&s.stream, pass.logits(), 0, &mut out).unwrap();
    out
}

#[test]
fn the_forward_follows_llama_cpp_layer_by_layer() {
    let Some(s) = setup() else { return };
    let _ = &s.ctx;
    let tokens: Vec<u32> = s.golden.tokens().iter().map(|&t| t as u32).collect();
    let n = tokens.len();
    let hidden = s.model.config().hidden_size as usize;
    let mut pass = MusePass::new(&s.stream, &s.model, 64, 4096).unwrap();
    let mut state = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    let mut worst = (1.0f32, 0usize);
    let golden = &s.golden;
    let stream = s.stream.clone();
    let mut tap = |layer: usize, h: &cudarc::driver::CudaSlice<f32>| {
        let mut got = vec![0.0f32; n * hidden];
        Cuda::copy_to_host(&stream, h, 0, &mut got).unwrap();
        let want = golden.f32(&format!("l_out-{layer}"));
        let c = compare(&got, &want[..n * hidden]);
        println!(
            "l_out-{layer}: cos {:.6} max_abs {:.3e}",
            c.cosine_similarity, c.max_abs_error
        );
        if c.cosine_similarity < worst.0 {
            worst = (c.cosine_similarity, layer);
        }
        Ok(())
    };
    pass.prefill(
        &s.stream,
        &s.model,
        &mut state,
        &tokens,
        true,
        Some(&mut tap),
    )
    .unwrap();
    println!("worst layer {} at cosine {:.6}", worst.1, worst.0);
    assert!(worst.0 >= L_OUT_COSINE, "layer {} at {}", worst.1, worst.0);
    let got = logits(&s, &pass, 1);
    let want = s.golden.f32("result_output");
    let c = compare(&got, want);
    println!(
        "logits: cos {:.6} max_abs {:.3e}, argmax {} (llama.cpp {})",
        c.cosine_similarity,
        c.max_abs_error,
        argmax(&got),
        argmax(want)
    );
    assert!(c.cosine_similarity >= LOGIT_COSINE);
    assert_eq!(argmax(&got), argmax(want));
}

#[test]
fn pieces_and_decode_steps_agree_with_one_pass() {
    let Some(s) = setup() else { return };
    let tokens: Vec<u32> = s.golden.tokens().iter().map(|&t| t as u32).collect();
    let n = tokens.len();
    let mut pass = MusePass::new(&s.stream, &s.model, 64, 4096).unwrap();
    let mut whole = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    pass.prefill(&s.stream, &s.model, &mut whole, &tokens, true, None)
        .unwrap();
    let want = logits(&s, &pass, 1);

    // Three pieces.
    let mut cut = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    pass.prefill(&s.stream, &s.model, &mut cut, &tokens[..7], false, None)
        .unwrap();
    pass.prefill(&s.stream, &s.model, &mut cut, &tokens[7..12], false, None)
        .unwrap();
    pass.prefill(&s.stream, &s.model, &mut cut, &tokens[12..], true, None)
        .unwrap();
    let got = logits(&s, &pass, 1);
    let c = compare(&got, &want);
    println!(
        "pieces: cos {:.7} max_abs {:.3e}",
        c.cosine_similarity, c.max_abs_error
    );
    assert!(c.cosine_similarity >= 0.9999);
    assert_eq!(argmax(&got), argmax(&want));

    // The last four tokens as decode steps.
    let mut stepped = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    pass.prefill(
        &s.stream,
        &s.model,
        &mut stepped,
        &tokens[..n - 4],
        false,
        None,
    )
    .unwrap();
    for &t in &tokens[n - 4..] {
        pass.decode(&s.stream, &s.model, &mut [&mut stepped], &[t])
            .unwrap();
    }
    let got = logits(&s, &pass, 1);
    let c = compare(&got, &want);
    println!(
        "decode: cos {:.7} max_abs {:.3e}",
        c.cosine_similarity, c.max_abs_error
    );
    assert!(c.cosine_similarity >= 0.999);
    assert_eq!(argmax(&got), argmax(&want));
}

/// A piece wide enough for the library GEMM (`muse::library`) against the
/// same piece with every projection through `hgemm`: the two contract the
/// same binary16 weights in fp32 and differ only in summation order, so
/// they agree at every layer to that order's rounding.
///
/// The prompt is ordinary tokens that do not repeat. The capture's 19
/// tokens cycled to the same length make a prompt that amplifies any
/// rounding: there `hgemm` alone, cutting the piece in two, parts from
/// itself to cosine 0.9993 by layer 38, and the library no further.
#[test]
fn a_wide_piece_through_the_library_follows_hgemm() {
    let Some(s) = setup() else { return };
    // Past the library's narrowest piece, not a multiple of its padding.
    let tokens: Vec<u32> = (0..700u32).map(|i| 1000 + (i * 7919) % 90_000).collect();
    let n = tokens.len();
    let hidden = s.model.config().hidden_size as usize;
    let watched = [0usize, 12, 25, 38, 51];
    let run = |pass: &mut MusePass| {
        let mut state = MuseState::new(&s.stream, &s.model, 4096).unwrap();
        let mut seen: Vec<Vec<f32>> = Vec::new();
        let stream = s.stream.clone();
        let mut tap = |layer: usize, h: &cudarc::driver::CudaSlice<f32>| {
            if watched.contains(&layer) {
                let mut got = vec![0.0f32; n * hidden];
                Cuda::copy_to_host(&stream, h, 0, &mut got).unwrap();
                seen.push(got);
            }
            Ok(())
        };
        pass.prefill(
            &s.stream,
            &s.model,
            &mut state,
            &tokens,
            true,
            Some(&mut tap),
        )
        .unwrap();
        (seen, logits(&s, pass, 1))
    };
    let mut library = MusePass::new(&s.stream, &s.model, 2048, 4096).unwrap();
    let (lib_layers, lib_logits) = run(&mut library);
    drop(library);
    let mut plain = MusePass::new(&s.stream, &s.model, 2048, 4096)
        .unwrap()
        .without_library();
    let (hg_layers, hg_logits) = run(&mut plain);
    for ((layer, got), want) in watched.iter().zip(&lib_layers).zip(&hg_layers) {
        let c = compare(got, want);
        println!(
            "l_out-{layer}: cos {:.8} max_abs {:.3e}",
            c.cosine_similarity, c.max_abs_error
        );
        assert!(c.cosine_similarity >= LIBRARY_COSINE, "layer {layer}");
    }
    let c = compare(&lib_logits, &hg_logits);
    println!(
        "logits: cos {:.8} max_abs {:.3e}",
        c.cosine_similarity, c.max_abs_error
    );
    assert!(c.cosine_similarity >= LIBRARY_COSINE);
    assert_eq!(argmax(&lib_logits), argmax(&hg_logits));
}

/// Matrices kept in binary16 are what a wide piece would have turned them
/// into, so they change no bit of it: with none, with room for some and with
/// most, the logits after a prompt in wide pieces and those of a step after it
/// are the same. And what is taken is never more than the room.
#[test]
fn matrices_kept_in_binary16_change_no_bit() {
    let Some(mut s) = setup() else { return };
    let tokens: Vec<u32> = (0..2800u32).map(|i| 1000 + (i * 7919) % 90_000).collect();
    let mut pass = MusePass::new(&s.stream, &s.model, 2048, 4096).unwrap();
    let mut want: Option<[Vec<u32>; 2]> = None;
    let mut held = 0;
    for room in [0usize, 100 << 20, 3 << 30, 20 << 30] {
        let taken = (s.model.keep_halves(&s.stream, room - held)).expect("matrices kept");
        assert!(taken <= room - held, "{taken} bytes in {}", room - held);
        assert!(room == 0 || taken > 0, "nothing kept in {room} bytes");
        held += taken;
        let mut state = MuseState::new(&s.stream, &s.model, 4096).unwrap();
        for (i, piece) in tokens.chunks(2048).enumerate() {
            pass.prefill(&s.stream, &s.model, &mut state, piece, i == 1, None)
                .unwrap();
        }
        let bits = |x: Vec<f32>| -> Vec<u32> {
            assert!(x.iter().all(|v| v.is_finite()));
            x.iter().map(|v| v.to_bits()).collect()
        };
        let prompt = bits(logits(&s, &pass, 1));
        pass.decode(&s.stream, &s.model, &mut [&mut state], &[40_171])
            .unwrap();
        let got = [prompt, bits(logits(&s, &pass, 1))];
        assert!(
            want.get_or_insert_with(|| got.clone()) == &got,
            "other logits with {held} bytes kept"
        );
        println!("{} MiB kept: the same bits", held >> 20);
    }
}

/// Matrices that were kept and dropped again, some and then all, leave the
/// bits as they were: a product reads what there is of its matrix.
#[test]
fn matrices_dropped_again_change_no_bit() {
    let Some(mut s) = setup() else { return };
    let tokens: Vec<u32> = (0..2048u32).map(|i| 1000 + (i * 7919) % 90_000).collect();
    let mut pass = MusePass::new(&s.stream, &s.model, 2048, 4096).unwrap();
    let kept = s.model.keep_halves(&s.stream, 6 << 30).unwrap();
    assert_eq!(kept, s.model.kept_bytes());
    let mut want: Option<Vec<u32>> = None;
    for bytes in [0, 1, 2 << 30, usize::MAX] {
        let before = s.model.kept_bytes();
        let given = s.model.drop_halves(&s.stream, bytes).unwrap();
        assert!(given >= bytes.min(before), "{given} bytes of {bytes}");
        assert_eq!(s.model.kept_bytes(), before - given);
        let mut state = MuseState::new(&s.stream, &s.model, 4096).unwrap();
        pass.prefill(&s.stream, &s.model, &mut state, &tokens, true, None)
            .unwrap();
        let got: Vec<u32> = logits(&s, &pass, 1).iter().map(|v| v.to_bits()).collect();
        assert!(
            want.get_or_insert_with(|| got.clone()) == &got,
            "other logits with {} bytes dropped",
            kept - s.model.kept_bytes()
        );
        println!("{} MiB left: the same bits", s.model.kept_bytes() >> 20);
    }
    assert_eq!(s.model.kept_bytes(), 0);
}

/// A row of logits comes to page-locked memory as it comes to ordinary, and a
/// row the last pass did not leave is refused: past its own, those of a wider
/// pass before it, any after a piece nobody samples from or a pass that was
/// refused, and every one by a row that is not as long as the pass's.
#[test]
fn a_row_of_logits_in_page_locked_memory_is_the_passes() {
    let Some(s) = setup() else { return };
    let tokens: Vec<u32> = s.golden.tokens().iter().map(|&t| t as u32).collect();
    let vocab = s.model.vocab();
    let mut pass = MusePass::new(&s.stream, &s.model, 64, 4096).unwrap();
    let mut state = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    pass.prefill(&s.stream, &s.model, &mut state, &tokens, false, None)
        .unwrap();
    pass.verify(&s.stream, &s.model, &mut state, &[40_171, 13, 220], None)
        .unwrap();
    let want = logits(&s, &pass, 3);
    let mut row = HostRow::new(&s.stream, vocab).unwrap();
    for at in [0, 2, 1] {
        let got = row.read(&s.stream, &pass, at).unwrap();
        let same = |(a, b): (&f32, &f32)| a.is_finite() && a.to_bits() == b.to_bits();
        assert_eq!(got.len(), vocab);
        assert!(got.iter().zip(&want[at * vocab..]).all(same), "row {at}");
        // A sampler works in the row; the next is read over it.
        got.fill(f32::NEG_INFINITY);
    }
    let mut left = |pass: &mut MusePass, live: usize| {
        assert_eq!(pass.logits_rows(), live);
        for at in [live, live + 1, 7, usize::MAX] {
            assert!(row.read(&s.stream, pass, at).is_err(), "row {at} of {live}");
        }
        assert!(pass.greedy(&s.stream, &s.model, live + 1).is_err());
        for vocab in [vocab / 2, vocab - 1, vocab + 1, 2 * vocab] {
            let mut other = HostRow::new(&s.stream, vocab).unwrap();
            let read = other.read(&s.stream, pass, 0);
            assert!(read.is_err(), "a row of {vocab}");
        }
        if live > 0 {
            let want = logits(&s, pass, live);
            let got = row.read(&s.stream, pass, live - 1).unwrap();
            assert!(got == &want[(live - 1) * vocab..]);
            assert_eq!(pass.greedy(&s.stream, &s.model, live).unwrap().len(), live);
        }
    };
    left(&mut pass, 3);
    // A piece that leaves one row over the three, and one that leaves none.
    for asked in [true, false] {
        pass.prefill(&s.stream, &s.model, &mut state, &[13, 220], asked, None)
            .unwrap();
        left(&mut pass, usize::from(asked));
    }
    // After a step, a pass that is refused and one that fails on its way.
    let mut fails =
        |_: usize, _: &cudarc::driver::CudaSlice<f32>| Err(MuseError("a tap".to_string()));
    for refused in [true, false] {
        pass.decode(&s.stream, &s.model, &mut [&mut state], &[13])
            .unwrap();
        left(&mut pass, 1);
        let (tokens, tap): (&[u32], Option<Tap<'_>>) = match refused {
            true => (&[13; 64], None),
            false => (&[13; 2], Some(&mut fails)),
        };
        let ran = pass.verify(&s.stream, &s.model, &mut state, tokens, tap);
        assert!(ran.is_err());
        left(&mut pass, 0);
    }
}

#[test]
fn a_decode_row_is_the_same_bits_batched_or_alone() {
    let Some(s) = setup() else { return };
    let tokens: Vec<u32> = s.golden.tokens().iter().map(|&t| t as u32).collect();
    let vocab = s.model.vocab();
    let mut pass = MusePass::new(&s.stream, &s.model, 64, 4096).unwrap();
    // Three sequences at different depths.
    let cuts = [tokens.len(), 9, 14];
    let mut states: Vec<MuseState> = cuts
        .iter()
        .map(|&c| {
            let mut st = MuseState::new(&s.stream, &s.model, 4096).unwrap();
            pass.prefill(&s.stream, &s.model, &mut st, &tokens[..c], false, None)
                .unwrap();
            st
        })
        .collect();
    let next = [40171u32, 13, 220];
    // Alone, each from a copy of its state's position.
    let mut alone = Vec::new();
    for (i, st) in states.iter_mut().enumerate() {
        pass.decode(&s.stream, &s.model, &mut [&mut *st], &next[i..i + 1])
            .unwrap();
        alone.push(logits(&s, &pass, 1));
        assert!(st.rewind_in_place(&s.model, cuts[i]));
    }
    // Together.
    {
        let mut refs: Vec<&mut MuseState> = states.iter_mut().collect();
        pass.decode(&s.stream, &s.model, &mut refs, &next).unwrap();
    }
    let together = logits(&s, &pass, 3);
    for (i, a) in alone.iter().enumerate() {
        let b = &together[i * vocab..][..vocab];
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "row {i} differs batched"
        );
    }
}

/// Rows given in place of token embeddings (`MusePass::prefill_with_rows`,
/// what an image's or a video's rows take) are normalized as a token's
/// embedding is, and land where they are given whichever piece they fall
/// in.
///
/// - Given each token's own embedding, read from the file and dequantized
///   on the host, a prefill is the prefill of the tokens alone: the given
///   rows' norm is the embedding's.
/// - Given other rows over positions 5..12, a prompt cut into pieces at 7
///   and 12 (so the span straddles a cut) gives the logits one piece
///   gives, to the bound `pieces_and_decode_steps_agree_with_one_pass`
///   holds plain pieces to; and those logits are not the plain prompt's.
#[test]
fn given_rows_stand_in_for_embeddings_in_any_piece() {
    use llmcuda_engine::models::muse_glimmer::cuda::EmbedRows;
    use llmcuda_gguf::GgmlType;
    use llmcuda_kernels::quant;

    let Some(s) = setup() else { return };
    let tokens: Vec<u32> = s.golden.tokens().iter().map(|&t| t as u32).collect();
    let n = tokens.len();
    let hidden = s.model.config().hidden_size as usize;
    let mut pass = MusePass::new(&s.stream, &s.model, 64, 4096).unwrap();
    let mut plain = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    pass.prefill(&s.stream, &s.model, &mut plain, &tokens, true, None)
        .unwrap();
    let want_plain = logits(&s, &pass, 1);

    // The file's own embedding rows for the prompt.
    let path =
        std::env::var_os("LLMCUDA_MUSE_MODEL").map_or_else(|| DEFAULT_MODEL.into(), PathBuf::from);
    let file = GgufFile::open(&path).expect("the model parses");
    let info = file
        .tensor("token_embd.weight")
        .expect("an embedding table");
    let bytes = file.tensor_bytes("token_embd.weight").expect("its bytes");
    let row_bytes = bytes.len() / info.dims[1] as usize;
    let mut own = Vec::with_capacity(n * hidden);
    for &t in &tokens {
        let row = &bytes[t as usize * row_bytes..(t as usize + 1) * row_bytes];
        own.extend(match info.ggml_type {
            GgmlType::F16 => quant::dequantize_row_f16(row),
            GgmlType::Bf16 => quant::dequantize_row_bf16(row),
            GgmlType::Q8_0 => quant::dequantize_row_q8_0(row).unwrap(),
            GgmlType::Q6K => quant::dequantize_row_q6_k(row).unwrap(),
            GgmlType::Q5K => quant::dequantize_row_q5_k(row).unwrap(),
            GgmlType::Q4K => quant::dequantize_row_q4_k(row).unwrap(),
            other => panic!("an embedding table of {other:?}: no host dequantizer here"),
        });
    }
    let own = Cuda::upload(&s.stream, &own).unwrap();
    let mut given = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    pass.prefill_with_rows(
        &s.stream,
        &s.model,
        &mut given,
        &tokens,
        &[EmbedRows {
            row: 0,
            count: n,
            src: &own,
            src_row: 0,
        }],
        true,
        None,
    )
    .unwrap();
    let got = logits(&s, &pass, 1);
    let c = compare(&got, &want_plain);
    println!(
        "own embeddings given: cos {:.8} max_abs {:.3e} ({:?})",
        c.cosine_similarity, c.max_abs_error, info.ggml_type
    );
    assert!(c.cosine_similarity >= LIBRARY_COSINE);
    assert_eq!(argmax(&got), argmax(&want_plain));

    // Other rows over 5..12: smooth, of the embeddings' scale, and unlike
    // any token's.
    let (from, to) = (5usize, 12usize);
    let rows: Vec<f32> = (0..(to - from) * hidden)
        .map(|i| 0.02 * ((i as f32) * 0.37).sin())
        .collect();
    let rows = Cuda::upload(&s.stream, &rows).unwrap();
    let span = |row: usize, count: usize, src_row: usize| EmbedRows {
        row,
        count,
        src: &rows,
        src_row,
    };
    let mut whole = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    pass.prefill_with_rows(
        &s.stream,
        &s.model,
        &mut whole,
        &tokens,
        &[span(from, to - from, 0)],
        true,
        None,
    )
    .unwrap();
    let want = logits(&s, &pass, 1);
    let c = compare(&want, &want_plain);
    println!("given rows against none: cos {:.6}", c.cosine_similarity);
    assert!(
        c.cosine_similarity < 0.9999,
        "seven given rows changed nothing"
    );

    let mut cut = MuseState::new(&s.stream, &s.model, 4096).unwrap();
    pass.prefill_with_rows(
        &s.stream,
        &s.model,
        &mut cut,
        &tokens[..7],
        &[span(from, 7 - from, 0)],
        false,
        None,
    )
    .unwrap();
    pass.prefill_with_rows(
        &s.stream,
        &s.model,
        &mut cut,
        &tokens[7..12],
        &[span(0, 12 - 7, 7 - from)],
        false,
        None,
    )
    .unwrap();
    pass.prefill(&s.stream, &s.model, &mut cut, &tokens[12..], true, None)
        .unwrap();
    let got = logits(&s, &pass, 1);
    let c = compare(&got, &want);
    println!(
        "given rows across pieces: cos {:.7} max_abs {:.3e}",
        c.cosine_similarity, c.max_abs_error
    );
    assert!(c.cosine_similarity >= 0.9999);
    assert_eq!(argmax(&got), argmax(&want));

    // Rows past the piece are refused, not read.
    assert!(
        pass.prefill_with_rows(
            &s.stream,
            &s.model,
            &mut MuseState::new(&s.stream, &s.model, 4096).unwrap(),
            &tokens[..4],
            &[span(2, 3, 0)],
            false,
            None,
        )
        .is_err()
    );
}
