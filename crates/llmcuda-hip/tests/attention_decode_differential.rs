//! `llmcuda-engine`'s decode-attention differential tests, run on the HIP
//! backend, and what this backend's part of the set must refuse.
//!
//! The shared source is the engine's own file; see
//! `layer_ops_differential.rs` for how one file serves both backends.
//!
//! Skips, and says so, with no HIP runtime.

extern crate llmcuda_hip as cudarc;
extern crate llmcuda_hip as llmcuda_cuda;

#[path = "../../llmcuda-engine/tests/attention_decode_differential.rs"]
mod shared;

use llmcuda_backend::Backend;
use llmcuda_hip::Hip;
use llmcuda_hip::kernels::attention::{AttentionKernels, AttnDecodeScratch};

/// This backend has the set's decode entry points and none of its prefill
/// ones. A call that needs one has to fail, naming it: the alternative is a
/// launch that computes nothing into a buffer the caller then reads.
#[test]
fn a_prefill_call_fails_by_the_name_of_the_kernel_this_backend_lacks() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let (q_heads, kv_heads, head_dim) = (24, 8, 128);
    let kernels = AttentionKernels::new(&ctx, q_heads, kv_heads, head_dim).expect("compiles");
    let mut dec = AttnDecodeScratch::new(&stream, q_heads, head_dim).expect("scratch");
    let rows = 64;
    let q = Hip::alloc_zeros::<f32>(&stream, rows * q_heads * head_dim).expect("allocate");
    let k = Hip::alloc_zeros::<u16>(&stream, rows * kv_heads * head_dim).expect("allocate");
    let v = Hip::alloc_zeros::<u16>(&stream, rows * kv_heads * head_dim).expect("allocate");
    let mut out = Hip::alloc_zeros::<f32>(&stream, rows * q_heads * head_dim).expect("allocate");
    let position = Hip::upload(&stream, &[0i32]).expect("upload");
    let refused = kernels
        .forward(
            &stream, &mut dec, &q, &k, &v, &mut out, rows, rows, rows, &position,
        )
        .expect_err("a prefill launch has no kernel here");
    let text = refused.to_string();
    println!("{text}");
    assert!(
        text.contains("attn_flash_causal"),
        "the refusal names the entry point: {text}"
    );
}
