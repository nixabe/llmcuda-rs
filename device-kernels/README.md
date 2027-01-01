# Rust device kernels

This standalone crate compiles `src/` with cuda-oxide from
[NVIDIA/cuda-rust](https://github.com/NVIDIA/cuda-rust) at
`f35d6ccc2e03a54e73e3796f415f11313e439d50` (0.4.0, Rust 1.99.1 with `rustc-dev`). The
compiler used to live at `NVlabs/cuda-oxide`, which now redirects to that
monorepo; cuda-oxide is its `cuda-oxide/` directory.
The engine loads the result through cudarc. Which kernels launch from it, and
what a port has to show before it does, is in
[DEVELOPMENT.md](../docs/DEVELOPMENT.md#rust-cuda-kernels). Normal builds
need no cuda-oxide. The embedded PTX is generated code, not an independently
maintained kernel.

`regenerate.py` sets `CUDA_OXIDE_NO_FMA=1`: cuda-oxide otherwise lets the
backend fuse any multiply into a following add, and several of these kernels
are compared bit for bit with CUDA C++ originals that deny that fusion. A
kernel fuses where its source says `mul_add`.

Install the matching compiler, with the CUDA 13 toolkit and libclang available:

```sh
cargo +1.99.1 install --git https://github.com/NVIDIA/cuda-rust \
  --rev f35d6ccc2e03a54e73e3796f415f11313e439d50 cargo-oxide
```

For a local compiler checkout, put its `target/debug` directory on `PATH` and
set `CUDA_OXIDE_BACKEND` to the matching `librustc_codegen_cuda.so`. Both must
come from the pinned revision. Regenerate from the repository root:

```sh
python3 device-kernels/regenerate.py
git diff -- crates/llmcuda-cuda/src/kernels/rust/tensor_add.ptx
```

The compiler's host crates need a CUDA 13.0+ toolkit (headers including
`crt/`, `libnvvm`, `libnvJitLink`); the engine itself still builds and runs
against CUDA 12.8. On the target host, which has no system CUDA 13, the
toolkit was assembled from NVIDIA's `cu13` pip wheels into one prefix and the
build used these overrides (libclang from `pip install --target ... libclang`):

```sh
export CUDA_HOME=/path/to/cu13          # include/, lib64/, nvvm/, bin/
export CUDA_TOOLKIT_PATH=$CUDA_HOME
export PATH=$CUDA_HOME/bin:$PATH
export LIBCLANG_PATH=/path/to/python/clang/native
export BINDGEN_EXTRA_CLANG_ARGS='-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include'
```

The device library is part of what is compiled: the PTX carries the bodies of
`pow` and of the range reduction of `sin` and `cos` as `libdevice.10.bc` has
them. The committed file is of CUDA 13.5's (`nvidia-nvvm` 13.5.37, in
`nvvm/libdevice`); with 13.3's or 13.0's, `vision_rope_qk` and
`__internal_accurate_pow` come out otherwise. Regenerate from unchanged sources
first: an empty diff is what says the toolchain is the same one.

`cargo oxide doctor` still warns about the clang resource directory with this
layout; the build succeeds. A cached build does not re-emit the PTX, so touch
a source file if `llmcuda_rust_device.ptx` is missing.

## Layout

One module per kernel family, named after the launcher that loads it where
there is one. Kernels are `#[kernel]` functions at item level; a device
helper lives in the module that uses it, or in `common` when more than one
does.

| Module | Kernels |
| --- | --- |
| `layer_ops` | residual add, SwiGLU, sigmoid gating, RMSNorm and its fused forms, softplus, standalone RoPE, the causal depthwise convolution |
| `attention` | query/gate split, RoPE, KV-cache appends, the decode combine |
| `moe` | routing, dispatch, alignment, and the block's activation, reduce and gate-and-combine |
| `gdn` | the prelude's splits, gates and normalizers, the fp32 projection, the recurrent decode step |
| `k2` | combine, values, gate, norm, dispatch passes, the rotary table, apply and cache append |
| `sampling` | block and final argmax, argmax with its probability |
| `gemm` | binary16 conversions, the split-K reduce, activation quantization, Q8_0 repacks |
| `vision` | the vision tower's elementwise and row kernels |
| `decision` | the decision head's LayerNorm, reductions, gathers, features and scores |
| `dense` | the dense FFN's narrow-layout kernels |
| `quant` | embedding gathers and whole-tensor dequantization |
| `glue` | the MTP concat and the DFlash tap |
| `qwen4` | the stream mixers, the sigmoid-gated DeltaNet tail, the n-gram table gather, gate and convolution, the sparse-attention indexer (block keys, queries, selection, cache gather), the masked read's query-tile bitmap union |
| `common` | block and warp reductions, binary16 conversion, strided contractions, the convolution step |

`regenerate.py` carries the list of entry points the PTX must export; add a
new kernel's name there.

## Checking a kernel

Run outside the sandbox, on an idle GPU:

```sh
CUDA_VISIBLE_DEVICES=0 cargo test --release -p llmcuda-cuda
CUDA_VISIBLE_DEVICES=0 cargo test --release -p llmcuda-engine \
  --test layer_ops_differential \
  --test gdn_tail_differential --test gdn_conv_silu_differential \
  --test gdn_verify_differential --test attention_differential
```

`layer_ops_differential` holds each kernel to its CPU reference, with the
spans that must be bit-identical (the rotary tail copy, the residual add)
gated exactly. The Gated DeltaNet tests compare these kernels exactly
with the fused CUDA C++ paths that share their arithmetic, which is what
catches a port that is close but not identical.

## Porting another kernel

1. Add the kernel here with the CUDA C++ launch ABI and regenerate.
2. In a test, load both the CUDA C++ entry and the Rust one, run them on the
   same inputs through the same launch geometry, and compare `to_bits()`.
   Two things break this in a port that reads like a transcription: a
   multiply-add NVRTC fuses and the Rust does not spell as `mul_add` (or the
   reverse, where the C++ says `__fmul_rn`), and a reduction that adds in a
   different order.
3. Time both in alternating pairs, then confirm in the model
   (`bench_decode_batch`, `bench_forward`) from two prebuilt target
   directories. The port does not have to win; it has to not cost anything
   measurable.
4. Switch the launch site and delete the CUDA C++.

Things cuda-oxide does differently from NVRTC that have cost throughput
here, each of which made a bit-identical port look like it had to stay C++:

- **Loads are issued where the source reads.** A GPU thread executes in
  order, so a load interleaved with a dependent chain waits on it. Read a
  group of elements into locals, then compute: sixteen for a warp's strided
  contraction, eight for a block-strided loop, four ahead of exponentials.
  Same order of operations, so still bit-identical. Bigger groups are not
  always better; measure.
- **No 16-byte loads.** A bandwidth-bound kernel that NVRTC reads through
  `float4` needs `ld.global.v4.f32` / `st.global.v4.f32` in `ptx_asm!`
  (`load4`/`store4` here).
- **No strength reduction of a 64-bit divide.** Carry a row and a column
  along a strided walk instead of dividing the index per element.
- A fixed-size local array indexed by a loop variable stays in local memory;
  index it with literals (a small macro) and it stays in registers.
- A `usize`/`i64` index product inside a loop is a 64-bit multiply per
  iteration. Walk a pointer instead.

Non-coherent loads (`ld.global.nc`) and unrolling without grouping did not
help. Measured results are in
[BENCHMARKS.md](../docs/BENCHMARKS.md#rust-kernel-authoring-can-keep-the-existing-launcher).

The tiled attention kernel `attn_rope_partial_neox` reuses frequencies over
16 tokens and reads the base position from device memory. Grids of at most 72
blocks use both halves of the rotary threads for alternate tokens; larger
grids keep 16-token frequency reuse. This heuristic targets the 72-SM RTX
8000. Fused batched decode rotary/append and multimodal IMRoPE remain CUDA
C++.
