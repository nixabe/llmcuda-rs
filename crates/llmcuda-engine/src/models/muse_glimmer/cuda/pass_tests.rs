//! A pass and a model that is not its own, over trunks of no layers: what is
//! refused is refused before a layer is run. Needs a device and no model.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_cuda::kernels::hgemm::HgemmKernels;
use llmcuda_cuda::kernels::muse::MuseKernels;
use llmcuda_model::{ModelConfig, MuseConfig};

use super::model::MuseModel;
use super::pass::MusePass;
use super::state::MuseState;
use super::weights::{Matrix, Product};

const HIDDEN: usize = 512;

/// A trunk with a head over `vocab` tokens, every weight zero.
fn trunk(stream: &Arc<CudaStream>, vocab: usize) -> MuseModel {
    let muse = MuseConfig {
        sliding_layers: 0,
        sliding_window: 2048,
        rope_base_bits: 500_000f32.to_bits(),
        rms_eps_bits: 1e-5f32.to_bits(),
        logit_scale_bits: 1f32.to_bits(),
        softcap_bits: 20f32.to_bits(),
        serving_pass_rows: MuseConfig::SERVING_PASS_ROWS,
        vision_on_demand: false,
    };
    let ctx = Cuda::stream_device(stream);
    let table = vocab * HIDDEN / 256 * 144;
    MuseModel {
        config: ModelConfig::qwen3_6_35b_a3b(),
        muse,
        kernels: MuseKernels::new(ctx).unwrap(),
        hgemm: HgemmKernels::new(ctx).unwrap(),
        embed: Cuda::alloc_zeros(stream, table).unwrap(),
        output: Matrix::zeros_q4k(stream, table),
        output_norm: Cuda::alloc_zeros(stream, HIDDEN).unwrap(),
        layers: Vec::new(),
        hidden: HIDDEN,
        q_heads: 2,
        kv_heads: 1,
        ffn: HIDDEN,
        vocab,
        weight_bytes: 0,
    }
}

/// A pass is of one vocabulary. A model of a smaller one or a larger neither
/// runs in it, by any of its ways in, nor chooses tokens from what it left;
/// and a pass that was refused for that leaves nothing for its own model.
#[test]
fn a_pass_is_of_one_vocabulary() {
    if !driver_available() || Cuda::device_count().unwrap_or(0) == 0 {
        println!("SKIPPED: no device");
        return;
    }
    let stream = Cuda::default_stream(&Cuda::open(0).unwrap());
    let stream = &stream;
    let own = trunk(stream, 1024);
    let mut pass = MusePass::new(stream, &own, 64, 64).unwrap();
    for other in [512, 2048] {
        let other = trunk(stream, other);
        let mut state = MuseState::new(stream, &other, 64).unwrap();
        for way in 0..6 {
            // Logits of its own, by the head alone.
            pass.head(stream, &own, 2, Product::Gemv).unwrap();
            assert_eq!(pass.logits_rows(), 2);
            assert_eq!(pass.greedy(stream, &own, 2).unwrap().len(), 2);
            let one = &mut [&mut state];
            let (ran, left) = match way {
                0 => (pass.greedy(stream, &other, 1).map(|_| ()), 2),
                1 => (pass.decode(stream, &other, one, &[1]), 0),
                2 => (pass.verify(stream, &other, one[0], &[1, 2], None), 0),
                3 => {
                    let ran = pass.verify_many(stream, &other, one, &[1, 2], &[2], None);
                    (ran, 0)
                }
                4 => (pass.prefill(stream, &other, one[0], &[1], true, None), 0),
                _ => (pass.prefill(stream, &other, one[0], &[1], false, None), 0),
            };
            let why = ran.expect_err("another vocabulary").to_string();
            assert!(why.contains("vocabulary of 1024"), "way {way}: {why}");
            assert_eq!(pass.logits_rows(), left, "way {way}");
            assert_eq!(pass.greedy(stream, &own, 1).is_ok(), left > 0);
            assert_eq!(state.position(), 0);
        }
    }
}
