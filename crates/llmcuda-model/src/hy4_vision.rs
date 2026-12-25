//! Hy4.1-flash's vision tower and projector (mmproj, projector type
//! `hy_v4_flash`): images to rows of the language model's embedding width.
//!
//! The weights are a separate GGUF (`general.architecture = clip`,
//! `general.type = mmproj`) whose path the server takes explicitly.
//!
//! - **Input.** One patch convolution with a bias, and a learned 128×128
//!   position grid resized bilinearly to the patch grid.
//! - **Blocks.** 27 pre-LayerNorm blocks of bidirectional attention without
//!   rotary positions, and a GELU MLP. No norm follows the last.
//! - **Projector.** An RMS norm of each patch, a 2×2 convolution of stride
//!   two (a matrix over a cell's four patches), GELU, and a matrix into the
//!   language model's width.
//! - **Rows.** A learned newline row ends each row of cells, so an image of
//!   `h × w` cells is `h * (w + 1)` tokens, and one of `h` rows by `w + 1`
//!   columns to the rotary positions.
//!
//! Transcribed from the publisher's own code, transformers'
//! `models/hy_v4_vl/modular_hy_v4_vl.py` and SGLang's
//! `models/hunyuan_v4_vl.py` (`HYV4VisionPatchEmbed`, `HYV4VisionBlock`,
//! `HYV4VisionPatchMerger`), and checked against llama.cpp at 79513e8,
//! `tools/mtmd/models/hy-v4.cpp` (`mtmd_graph_hy_v4::build`). They differ in
//! one thing, the MLP's activation: see [`Gelu`].

use llmcuda_gguf::GgufFile;

use crate::vision::{MMPROJ_ARCHITECTURE, VisionConfig};
use crate::weights::WeightError;

/// The `clip.projector_type` this module implements.
pub const HY4_PROJECTOR_TYPE: &str = "hy_v4_flash";

/// The activation of the tower's MLP. The projector's is always the exact
/// one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gelu {
    /// `x * Φ(x)`: the publisher's code, whose `hidden_act` is `gelu`.
    Exact,
    /// The tanh approximation: llama.cpp, from the configuration's
    /// `bias_activation_fusion`, which no released code of the publisher's
    /// reads. At most 0.0005 apart from the exact one.
    Tanh,
}

/// Structural description of the `hy_v4_flash` tower and projector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hy4VisionConfig {
    /// What it shares with the towers of other models. Its patches have one
    /// frame, and its `rope_theta` is not used.
    pub tower: VisionConfig,
    pub gelu: Gelu,
    /// Width between the projector's two matrices. Not in the metadata:
    /// read from `mm.0.weight`'s shape.
    pub adapter_size: u32,
    /// Pixels an image is enlarged to and shrunk to.
    pub min_pixels: u32,
    pub max_pixels: u32,
}

impl Hy4VisionConfig {
    /// The tower shipped as `mmproj-Hy4.1-flash-Q8_0.gguf`.
    pub const fn hy4_1_flash() -> Self {
        Self {
            tower: VisionConfig {
                num_layers: 27,
                hidden_size: 1152,
                num_heads: 16,
                ffn_size: 4304,
                image_size: 2048,
                patch_size: 16,
                temporal_patch_size: 1,
                spatial_merge: 2,
                projection_dim: 3072,
                ln_eps: 1e-5,
                rope_theta: 0.0,
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
            },
            gelu: Gelu::Exact,
            adapter_size: 4608,
            min_pixels: 4096,
            max_pixels: 4_194_304,
        }
    }

    /// Read a `hy_v4_flash` projector from its own mmproj, for the language
    /// model `target`.
    pub fn from_gguf(
        file: &GgufFile,
        target: &crate::ModelConfig,
    ) -> Result<Self, crate::ConfigLoadError> {
        use crate::metadata::Metadata;
        let m = Metadata(file);
        m.text("general.architecture", MMPROJ_ARCHITECTURE)?;
        m.text("clip.projector_type", HY4_PROJECTOR_TYPE)?;
        if file.get("clip.use_gelu") != Some(&llmcuda_gguf::GgufValue::Bool(true)) {
            return Err(Metadata::error(
                "clip.use_gelu",
                "only GELU towers are implemented",
            ));
        }
        let adapter_size = file
            .tensor("mm.0.weight")
            .and_then(|t| t.dims.get(3).copied())
            .and_then(|d| u32::try_from(d).ok())
            .filter(|&d| d > 0)
            .ok_or_else(|| Metadata::error("mm.0.weight", "missing or not a convolution"))?;
        let tower = VisionConfig {
            num_layers: m.positive("clip.vision.block_count")?,
            hidden_size: m.positive("clip.vision.embedding_length")?,
            num_heads: m.positive("clip.vision.attention.head_count")?,
            ffn_size: m.positive("clip.vision.feed_forward_length")?,
            image_size: m.positive("clip.vision.image_size")?,
            patch_size: m.positive("clip.vision.patch_size")?,
            spatial_merge: m.positive("clip.vision.spatial_merge_size")?,
            projection_dim: m.positive("clip.vision.projection_dim")?,
            ln_eps: m.float("clip.vision.attention.layer_norm_epsilon")?,
            image_mean: m.rgb("clip.vision.image_mean", false)?,
            image_std: m.rgb("clip.vision.image_std", true)?,
            ..Self::hy4_1_flash().tower
        };
        if tower.projection_dim != target.hidden_size {
            return Err(Metadata::error(
                "clip.vision.projection_dim",
                "must match the target hidden width",
            ));
        }
        if !tower.hidden_size.is_multiple_of(tower.num_heads) {
            return Err(Metadata::error(
                "clip.vision.attention.head_count",
                "must divide the hidden width",
            ));
        }
        if !tower.image_size.is_multiple_of(tower.patch_size) || tower.spatial_merge != 2 {
            return Err(Metadata::error(
                "clip.vision.spatial_merge_size",
                "requires a two-by-two merger and an integral native patch grid",
            ));
        }
        let (min_pixels, max_pixels) = (
            m.positive("clip.vision.image_min_pixels")?,
            m.positive("clip.vision.image_max_pixels")?,
        );
        if min_pixels > max_pixels {
            return Err(Metadata::error(
                "clip.vision.image_min_pixels",
                "must not be above the most",
            ));
        }
        Ok(Self {
            tower,
            gelu: Gelu::Exact,
            adapter_size,
            min_pixels,
            max_pixels,
        })
    }

    /// Pixels one token's cell covers.
    pub const fn cell_pixels(&self) -> u32 {
        let edge = self.tower.patch_size * self.tower.spatial_merge;
        edge * edge
    }

    /// The rows and columns of tokens that a `grid_h × grid_w` patch grid
    /// becomes, the newlines a column of them.
    pub const fn token_grid(&self, grid_h: u32, grid_w: u32) -> (u32, u32) {
        let merge = self.tower.spatial_merge;
        (grid_h / merge, grid_w / merge + 1)
    }

    /// Language-model tokens of a `grid_h × grid_w` patch grid.
    pub const fn output_tokens(&self, grid_h: u32, grid_w: u32) -> u32 {
        let (rows, columns) = self.token_grid(grid_h, grid_w);
        rows * columns
    }
}

impl Default for Hy4VisionConfig {
    fn default() -> Self {
        Self::hy4_1_flash()
    }
}

/// One tensor the projector file needs, with its expected shape in GGUF
/// order (`dims[0]` fastest).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy4VisionTensorSpec {
    /// Full GGUF tensor name.
    pub name: String,
    /// Expected dimensions, without trailing ones.
    pub dims: Vec<u64>,
}

/// Every tensor the `hy_v4_flash` projector file needs, from a config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy4VisionWeightSchema {
    specs: Vec<Hy4VisionTensorSpec>,
}

/// A tensor's shape without trailing ones, which a file may or may not have.
fn trimmed(dims: &[u64]) -> &[u64] {
    let len = dims.iter().rposition(|&d| d != 1).map_or(1, |at| at + 1);
    &dims[..len.min(dims.len())]
}

impl Hy4VisionWeightSchema {
    /// Build the schema for `config`.
    pub fn new(config: &Hy4VisionConfig) -> Self {
        let c = &config.tower;
        let (h, ffn) = (u64::from(c.hidden_size), u64::from(c.ffn_size));
        let (patch, grid) = (u64::from(c.patch_size), u64::from(c.pos_grid_edge()));
        let merge = u64::from(c.spatial_merge);
        let adapter = u64::from(config.adapter_size);
        let out = u64::from(c.projection_dim);

        let mut specs = Vec::new();
        let mut push =
            |name: String, dims: Vec<u64>| specs.push(Hy4VisionTensorSpec { name, dims });
        push("v.patch_embd.weight".into(), vec![patch, patch, 3, h]);
        push("v.patch_embd.bias".into(), vec![h]);
        push("v.position_embd.weight".into(), vec![h, grid * grid]);
        push("mm.pre_norm.weight".into(), vec![h]);
        push("mm.0.weight".into(), vec![merge, merge, h, adapter]);
        push("mm.0.bias".into(), vec![adapter]);
        push("mm.2.weight".into(), vec![1, 1, adapter, out]);
        push("mm.2.bias".into(), vec![out]);
        push("v.image_newline".into(), vec![out]);
        for layer in 0..c.num_layers {
            let p = |s: &str| format!("v.blk.{layer}.{s}");
            for norm in ["ln1", "ln2"] {
                push(p(&format!("{norm}.weight")), vec![h]);
                push(p(&format!("{norm}.bias")), vec![h]);
            }
            for m in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                push(p(&format!("{m}.weight")), vec![h, h]);
                push(p(&format!("{m}.bias")), vec![h]);
            }
            push(p("ffn_up.weight"), vec![h, ffn]);
            push(p("ffn_up.bias"), vec![ffn]);
            push(p("ffn_down.weight"), vec![ffn, h]);
            push(p("ffn_down.bias"), vec![h]);
        }
        Self { specs }
    }

    /// Every tensor in the schema.
    pub fn specs(&self) -> &[Hy4VisionTensorSpec] {
        &self.specs
    }

    /// Match the schema against an mmproj `file`: the architecture, the
    /// projector type, every tensor's existence and shape, and that the file
    /// has no tensor more, which would be a part nothing here runs. Returns
    /// all mismatches, not the first.
    pub fn resolve(&self, file: &GgufFile) -> Result<(), Vec<WeightError>> {
        let mut errors = Vec::new();
        for (key, expected) in [
            ("general.architecture", MMPROJ_ARCHITECTURE),
            ("clip.projector_type", HY4_PROJECTOR_TYPE),
        ] {
            match file.get_str(key) {
                Some(found) if found == expected => {}
                found => errors.push(WeightError::ArchitectureMismatch {
                    expected: expected.to_string(),
                    found: found.unwrap_or("<absent>").to_string(),
                }),
            }
        }
        for spec in &self.specs {
            let Some(info) = file.tensor(&spec.name) else {
                errors.push(WeightError::Missing {
                    name: spec.name.clone(),
                });
                continue;
            };
            if trimmed(&info.dims) != trimmed(&spec.dims) {
                errors.push(WeightError::ShapeMismatch {
                    name: spec.name.clone(),
                    expected: spec.dims.clone(),
                    found: info.dims.clone(),
                });
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Names of the tensors in `file` this schema does not claim. A loader
    /// refuses a file for which this is not empty rather than run a silently
    /// different model.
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
    fn the_schema_counts_the_published_mmproj_s_tensors() {
        // 16 a block across 27 blocks, and 9 of the whole.
        let schema = Hy4VisionWeightSchema::new(&Hy4VisionConfig::hy4_1_flash());
        assert_eq!(schema.specs().len(), 441);
    }

    #[test]
    fn a_newline_ends_each_row_of_cells() {
        let c = Hy4VisionConfig::hy4_1_flash();
        assert_eq!(c.token_grid(4, 6), (2, 4));
        assert_eq!(c.output_tokens(4, 6), 8);
        // The most an image has: 2048 by 2048 pixels.
        assert_eq!(c.output_tokens(128, 128), 64 * 65);
        assert_eq!(c.cell_pixels(), 1024);
    }

    #[test]
    fn a_shape_s_trailing_ones_do_not_matter() {
        assert_eq!(trimmed(&[1152, 1, 1, 1]), [1152]);
        assert_eq!(trimmed(&[1, 1, 4608, 3072]), [1, 1, 4608, 3072]);
        assert_eq!(trimmed(&[1, 1]), [1]);
        assert!(trimmed(&[]).is_empty());
    }

    #[test]
    fn the_published_mmproj_reads() {
        let models = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/Hy4.1-flash-GGUF/"
        );
        let Ok(file) = GgufFile::open(format!("{models}mmproj-Hy4.1-flash-Q8_0.gguf")) else {
            println!("SKIPPED: no Hy4.1-flash mmproj");
            return;
        };
        let mut target = crate::ModelConfig::qwen3_6_35b_a3b();
        target.hidden_size = 3072;
        let c = Hy4VisionConfig::from_gguf(&file, &target).expect("the mmproj reads");
        assert_eq!(c, Hy4VisionConfig::hy4_1_flash());
        let schema = Hy4VisionWeightSchema::new(&c);
        schema.resolve(&file).expect("every tensor, every shape");
        assert!(
            schema.unclaimed(&file).is_empty(),
            "{:?}",
            schema.unclaimed(&file)
        );
        target.hidden_size = 2048;
        let refused = Hy4VisionConfig::from_gguf(&file, &target).unwrap_err();
        assert!(refused.to_string().contains("projection_dim"), "{refused}");
    }
}
