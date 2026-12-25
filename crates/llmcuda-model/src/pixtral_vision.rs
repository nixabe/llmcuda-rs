//! The Pixtral vision tower (mmproj, projector type `pixtral`) as
//! NemoChonk Nano ships it: images to rows of the language model's width.
//!
//! Like the other towers, the weights are a separate GGUF
//! (`general.architecture = clip`, `general.type = mmproj`) whose path the
//! server takes explicitly.
//!
//! The tower is a ViT without a class token, a learned position or a bias:
//!
//! - **Input.** One patch convolution, then an RMS norm.
//! - **Blocks.** Pre-norm blocks of attention over the whole image and a
//!   gated SiLU feed-forward, every norm an RMS norm with a weight. The
//!   rotary turns a head's first half by the patch's row and its second by
//!   the column, at the even and the odd frequencies of one ladder.
//! - **Output.** An RMS norm, each 2×2 cell of patches as one row through
//!   the patch merger, and a two-matrix GELU adapter into the language
//!   model's width.
//!
//! In a prompt the rows of an image's grid are parted by the vocabulary's
//! `[IMG_BREAK]` and closed by its `[IMG_END]`. The file holds the first
//! one's embedding as `v.token_embd.img_break`; it is the language model's
//! own for that token, so nothing here needs it.
//!
//! Transcribed from llama.cpp at 0fd7adf8e: `tools/mtmd/models/pixtral.cpp`
//! (`mtmd_graph_pixtral::build`), and the `PROJECTOR_TYPE_PIXTRAL` arms of
//! `tools/mtmd/mtmd-model.cpp` (hyperparameters, tensor loading) and
//! `tools/mtmd/mtmd-subcontext.cpp` (positions). Older Pixtral files, which
//! have no patch merger or another resize, are refused.

use llmcuda_gguf::{GgufFile, GgufValue};

use crate::weights::WeightError;

/// The `clip.projector_type` this module implements.
pub const PIXTRAL_PROJECTOR_TYPE: &str = "pixtral";

/// The `clip.vision.image_resize_algo` this module implements.
const RESIZE: &str = "bicubic_opencv";

/// The tensor the file repeats of the language model's embedding.
const BREAK_ROW: &str = "v.token_embd.img_break";

/// Structural description of a `pixtral` tower and its adapter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixtralConfig {
    /// Transformer blocks in the tower.
    pub num_layers: u32,
    /// Hidden width of the tower.
    pub hidden_size: u32,
    /// Attention heads per block. Bidirectional, no GQA.
    pub num_heads: u32,
    /// Width of the gated feed-forward.
    pub ffn_size: u32,
    /// Square patch edge in pixels.
    pub patch_size: u32,
    /// The longest edge an image keeps, in pixels.
    pub longest_edge: u32,
    /// Edge of the cell of patches that becomes one row.
    pub spatial_merge: u32,
    /// Output width of the adapter, the language model's hidden size.
    pub projection_dim: u32,
    /// Epsilon of every RMS norm.
    pub norm_eps: f32,
    /// Rotary base.
    pub rope_theta: f32,
    /// Per-channel normalization: `(pixel - mean) / std`, applied after
    /// scaling bytes to `[0, 1]`.
    pub image_mean: [f32; 3],
    /// See [`Self::image_mean`].
    pub image_std: [f32; 3],
}

impl PixtralConfig {
    /// The tower shipped as `mmproj-NemoChonk-Nano-95B-A7B-Preview-*.gguf`.
    ///
    /// Transcribed from that file's metadata; the
    /// `the_published_mmproj_reads` test holds it to the file.
    pub const fn nemochonk() -> Self {
        Self {
            num_layers: 30,
            hidden_size: 2048,
            num_heads: 16,
            ffn_size: 6144,
            patch_size: 14,
            longest_edge: 1540,
            spatial_merge: 2,
            projection_dim: 3072,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            image_mean: [0.481_454_67, 0.457_827_5, 0.408_210_72],
            image_std: [0.268_629_55, 0.261_302_6, 0.275_777_1],
        }
    }

    /// Read a `pixtral` tower from its own mmproj, for a language model of
    /// `target_hidden` wide embeddings.
    ///
    /// A file whose graph or preprocessing would be another is refused.
    pub fn from_gguf(file: &GgufFile, target_hidden: u32) -> Result<Self, crate::ConfigLoadError> {
        use crate::metadata::Metadata;
        let m = Metadata(file);
        m.text("general.architecture", crate::vision::MMPROJ_ARCHITECTURE)?;
        m.text("clip.projector_type", PIXTRAL_PROJECTOR_TYPE)?;
        m.text("clip.vision.image_resize_algo", RESIZE)?;
        if !matches!(file.get("clip.use_silu"), Some(GgufValue::Bool(true))) {
            return Err(Metadata::error("clip.use_silu", "expected true"));
        }
        let c = Self {
            num_layers: m.positive("clip.vision.block_count")?,
            hidden_size: m.positive("clip.vision.embedding_length")?,
            num_heads: m.positive("clip.vision.attention.head_count")?,
            ffn_size: m.positive("clip.vision.feed_forward_length")?,
            patch_size: m.positive("clip.vision.patch_size")?,
            longest_edge: m.positive("clip.vision.preproc_image_size")?,
            spatial_merge: m.positive("clip.vision.spatial_merge_size")?,
            projection_dim: m.positive("clip.vision.projection_dim")?,
            norm_eps: m.float("clip.vision.attention.layer_norm_epsilon")?,
            rope_theta: m.float("clip.rope.freq_base")?,
            image_mean: m.rgb("clip.vision.image_mean", false)?,
            image_std: m.rgb("clip.vision.image_std", true)?,
        };
        if c.projection_dim != target_hidden {
            return Err(Metadata::error(
                "clip.vision.projection_dim",
                "must match the target hidden width",
            ));
        }
        // Each head splits in two halves, one per image axis, and each half
        // rotates adjacent pairs.
        if !c.hidden_size.is_multiple_of(c.num_heads) || !c.head_dim().is_multiple_of(4) {
            return Err(Metadata::error(
                "clip.vision.attention.head_count",
                "must divide hidden width into heads divisible by four",
            ));
        }
        if c.spatial_merge != 2 {
            return Err(Metadata::error(
                "clip.vision.spatial_merge_size",
                "requires two-by-two cells",
            ));
        }
        Ok(c)
    }

    /// Dimension of each attention head.
    pub const fn head_dim(&self) -> u32 {
        self.hidden_size / self.num_heads
    }

    /// Patches one cell gathers.
    pub const fn merge_factor(&self) -> u32 {
        self.spatial_merge * self.spatial_merge
    }

    /// Width of a cell's row entering the patch merger.
    pub const fn merger_input_dim(&self) -> u32 {
        self.hidden_size * self.merge_factor()
    }

    /// Elements of one flattened patch: `channels × patch × patch`.
    pub const fn patch_elems(&self) -> u32 {
        3 * self.patch_size * self.patch_size
    }

    /// Pixels along one edge of a cell.
    pub const fn cell(&self) -> u32 {
        self.patch_size * self.spatial_merge
    }

    /// The most cells an image can have: a square one of the longest edge.
    pub const fn max_cells(&self) -> u32 {
        let side = self.longest_edge.div_ceil(self.cell());
        side * side
    }
}

/// One tensor the tower needs, with its expected shape in GGUF order
/// (`dims[0]` fastest).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PixtralTensorSpec {
    /// Full GGUF tensor name.
    pub name: String,
    /// Expected dimensions.
    pub dims: Vec<u64>,
}

/// Every tensor a `pixtral` tower needs, from a config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PixtralWeightSchema {
    specs: Vec<PixtralTensorSpec>,
}

impl PixtralWeightSchema {
    /// Build the schema for `config`.
    pub fn new(config: &PixtralConfig) -> Self {
        let h = u64::from(config.hidden_size);
        let ffn = u64::from(config.ffn_size);
        let patch = u64::from(config.patch_size);
        let proj = u64::from(config.projection_dim);
        let merged = u64::from(config.merger_input_dim());
        let spec = |name: String, dims: &[u64]| PixtralTensorSpec {
            name,
            dims: dims.to_vec(),
        };
        let mut specs = vec![
            spec("v.patch_embd.weight".into(), &[patch, patch, 3, h]),
            spec("v.pre_ln.weight".into(), &[h]),
            spec("mm.input_norm.weight".into(), &[h]),
            spec("mm.patch_merger.weight".into(), &[merged, h]),
            spec("mm.1.weight".into(), &[h, proj]),
            spec("mm.2.weight".into(), &[proj, proj]),
            spec(BREAK_ROW.into(), &[proj]),
        ];
        for layer in 0..config.num_layers {
            let p = |s: &str| format!("v.blk.{layer}.{s}.weight");
            for norm in ["ln1", "ln2"] {
                specs.push(spec(p(norm), &[h]));
            }
            for m in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                specs.push(spec(p(m), &[h, h]));
            }
            specs.push(spec(p("ffn_gate"), &[h, ffn]));
            specs.push(spec(p("ffn_up"), &[h, ffn]));
            specs.push(spec(p("ffn_down"), &[ffn, h]));
        }
        Self { specs }
    }

    /// Every tensor in the schema.
    pub fn specs(&self) -> &[PixtralTensorSpec] {
        &self.specs
    }

    /// Match the schema against an mmproj `file`: every tensor's existence
    /// and shape. Returns all mismatches, not the first.
    pub fn resolve(&self, file: &GgufFile) -> Result<(), Vec<WeightError>> {
        let mut errors = Vec::new();
        for spec in &self.specs {
            match file.tensor(&spec.name) {
                None => errors.push(WeightError::Missing {
                    name: spec.name.clone(),
                }),
                Some(info) if info.dims != spec.dims => errors.push(WeightError::ShapeMismatch {
                    name: spec.name.clone(),
                    expected: spec.dims.clone(),
                    found: info.dims.clone(),
                }),
                Some(_) => {}
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Names of the tensors in `file` this schema does not claim.
    ///
    /// llama.cpp's graph picks up optional tensors when a file has them (a
    /// post-norm, biases, layer scales). The published file has none and
    /// nothing here runs one, so a loader refuses a file for which this is
    /// not empty rather than run a silently different model.
    pub fn unclaimed<'a>(&self, file: &'a GgufFile) -> Vec<&'a str> {
        file.tensors()
            .iter()
            .map(|t| t.name.as_str())
            .filter(|name| !self.specs.iter().any(|s| s.name == *name))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_image_is_a_square_of_the_longest_edge() {
        assert_eq!(PixtralConfig::nemochonk().max_cells(), 55 * 55);
    }

    #[test]
    fn the_published_mmproj_reads() {
        let mut read = 0;
        for quant in ["Q8_0", "BF16"] {
            let path = format!(
                "{}/../../models/NemoChonk-Nano-95B-A7B-Preview-GGUF/\
                 mmproj-NemoChonk-Nano-95B-A7B-Preview-{quant}.gguf",
                env!("CARGO_MANIFEST_DIR")
            );
            let Ok(file) = GgufFile::open(&path) else {
                println!("SKIPPED: no {path}");
                continue;
            };
            let c = PixtralConfig::from_gguf(&file, 3072).expect("the mmproj reads");
            assert_eq!(c, PixtralConfig::nemochonk());
            let schema = PixtralWeightSchema::new(&c);
            // Nine a block across 30 blocks, and seven beside them.
            assert_eq!(schema.specs().len(), 277);
            schema.resolve(&file).expect("every tensor, every shape");
            assert_eq!(schema.unclaimed(&file), Vec::<&str>::new());
            assert!(PixtralConfig::from_gguf(&file, 2048).is_err());
            read += 1;
        }
        println!("{read} files read");
    }
}
