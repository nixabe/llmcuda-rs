// -------------------------------------------------------------------------
// 3b. The same gate/up projection on the integer tensor cores.
// -------------------------------------------------------------------------
//
// # Why Q6_K is an integer format and not a float one
//
// A Q6_K weight is `d * scale[sub] * (raw - 32)`, where `raw - 32` lands in
// `[-32, 31]` — an int8 with two bits of headroom. The two multipliers are
// constant over a 16-element run and a 256-element superblock respectively,
// so they factor straight out of the contraction:
//
//     sum_k w[k] x[k]  =  d * sum_sub scale[sub] * ( sum_{k in sub} q[k] x[k] )
//
// The inner sum is 16 int8 products. `mma.m8n8k16` contracts **exactly 16**,
// so one instruction is one sub-block, the scale application lands on a clean
// boundary, and no partial scale ever has to be carried across an MMA. The
// shapes were not chosen to match; they already did.
//
// This is why the file's dominant format is a gift rather than an obstacle.
// Dequantizing Q6_K to fp32 and multiplying — what `moe_expert_ffn` above
// does — discards an integer representation the hardware multiplies eight
// times faster than the float one it is being converted into.
//
// # Accumulator width
//
// `|q| <= 32` and `|x| <= 127`, so one MMA accumulates at most
// `32 * 127 * 16 = 65,024`. int32 is not close to overflowing and the integer
// half of every dot product is **exact** — all of the error in this kernel is
// the activation quantization, none of it is accumulation.
//
// # What this kernel does not do
//
// `ffn_down` is Q8_0 in this file, not Q6_K, and stays on the fp32 path. Its
// 34-byte block stride puts every fragment load off a word boundary, which is
// a different problem with a different fix — see `kernels::mma`.
//
// grid: (ceil(intermediate / MOE_MMA_ROWS), expert_block_capacity),
// blockDim MOE_MMA_WARPS * 32. One warp owns 8 output rows — one N fragment —
// and every warp in the block shares the staged activation tile.


// Two compiled variants of the same body, chosen by the host at Forward
// construction time (see `MoeKernels::new` and `forward.rs`'s
// `moe_block_size`) rather than by a device-side branch: the two differ in
// `__launch_bounds__`'s occupancy target, which is a property of the
// compiled function, not something a runtime branch inside one function
// could vary per launch.
__global__ void __launch_bounds__(MOE_MMA_WARPS * 32, 3)
moe_expert_ffn_mma_narrow(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const signed char* __restrict__ xq,
    const float* __restrict__ xscale,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    float* __restrict__ inter,
    signed char* __restrict__ iq,
    float* __restrict__ iq_scales
) {
    moe_expert_ffn_mma_impl<32, 4>(
        gate_q, up_q, xq, xscale, sorted_token_ids, expert_ids, valid_tokens,
        top_k, block_size, hidden, intermediate, inter, iq, iq_scales);
}

__global__ void __launch_bounds__(MOE_MMA_WARPS * 32, MOE_MMA_BLOCKS_PER_SM)
moe_expert_ffn_mma_fused_iq(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const signed char* __restrict__ xq,
    const float* __restrict__ xscale,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    float* __restrict__ inter,
    signed char* __restrict__ iq,
    float* __restrict__ iq_scales
) {
    moe_expert_ffn_mma_impl<MOE_MMA_M, MOE_MMA_MF, true>(
        gate_q, up_q, xq, xscale, sorted_token_ids, expert_ids, valid_tokens,
        top_k, block_size, hidden, intermediate, inter, iq, iq_scales);
}

