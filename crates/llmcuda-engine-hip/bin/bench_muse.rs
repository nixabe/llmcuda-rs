//! `llmcuda-engine`'s `bench_muse`, built against the HIP backend: the
//! `muse-glimmer` HIP forward. The source is the engine's own file; this
//! names the crates it imports.

extern crate llmcuda_cuda as cudarc;
extern crate llmcuda_engine_hip as llmcuda_engine;

#[path = "../../llmcuda-engine/src/bin/bench_muse.rs"]
mod shared;

fn main() {
    shared::main();
}
