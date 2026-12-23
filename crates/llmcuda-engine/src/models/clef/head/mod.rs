//! Clef's joint schema head on the device.
//!
//! Reads the backbone's final RMS-normed hidden state at every prompt
//! position and returns one score per answer option. The scalar oracle is
//! [`llmcuda_kernels::decision::joint_schema_head`]; the kernels are
//! [`llmcuda_cuda::kernels::decision`], and the order they run in here is
//! llama.cpp's `llama_model_clef::graph::build_head` (`src/models/clef.cpp`).
//!
//! [`DecisionHead::load`] builds kernels, dequantizes the head's weights to
//! f32 on the host, uploads them once and preallocates a workspace sized by
//! [`DecisionLimits`]; [`DecisionHead::forward`] queues the head on a stream
//! and copies back one f32 per option, allocating nothing (AGENTS.md rule 6).
//!
//! # Shape of a pass
//!
//! Prompt-length work is the memory projection (`hidden -> width` for every
//! position) and, per head layer, one K/V projection of that memory: twelve
//! `width -> width` GEMMs over every position, against ~34 MFLOP per token in
//! total. Everything else is sized by the question and option counts. The
//! hidden-state LayerNorm is never materialized — its row statistics are
//! folded into the GEMM and span means that read it — so the largest
//! prompt-sized buffers are the memory (`[positions][width]`) and one layer's
//! K/V (`[positions][2 * width]`).

mod error;
mod run;
mod scorer;
mod weights;
mod workspace;

pub use error::DecisionHeadError;
pub use scorer::DecisionHead;
pub use workspace::DecisionLimits;
