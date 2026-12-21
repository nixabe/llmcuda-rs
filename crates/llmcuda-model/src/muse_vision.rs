//! Muse Glimmer 1.5's perception encoder (mmproj, projector type
//! `muse-glimmer-1.5`): images and video frames to rows of the language
//! model's embedding width.
//!
//! Like the other towers, the weights ship as a separate GGUF
//! (`general.architecture = clip`, `general.type = mmproj`) whose path the
//! server takes explicitly.
//!
//! The tower is a ViT without a class token:
//!
//! - **Input.** Two bias-free patch convolutions, one for each frame of a
//!   two-frame temporal patch; a still image is both frames. A learned 32×32
//!   position grid is resized bilinearly to the patch grid.
//! - **Blocks.** A pre-LayerNorm, then 50 pre-LN blocks with 2D rotary
//!   attention and an erf-GELU MLP. Three blocks of every four attend only
//!   within 32×32-patch windows, and every fourth and the last attend
//!   globally. A post-LayerNorm follows.
//! - **Output.** A 2×2 pixel shuffle (channel-outer), then a bias-free
//!   three-matrix erf-GELU adapter whose last matrix lands in the language
//!   model's width.
//! - **Video.** A frame pair's patch grid is average-pooled 2×2 before the
//!   shuffle.
//!
//! Transcribed from llama.cpp at 79513e8: `tools/mtmd/models/muse-glimmer.cpp`
//! (`mtmd_graph_muse_glimmer::build`), and the `PROJECTOR_TYPE_MUSE_GLIMMER_1_5`
//! arms of `tools/mtmd/mtmd-model.cpp` (hyperparameters, tensor loading) and
//! `tools/mtmd/mtmd-subcontext.cpp` (window grouping, positions).

use llmcuda_gguf::GgufFile;

use crate::weights::WeightError;

/// The `clip.vision.projector_type` this module implements.
pub const MUSE_PROJECTOR_TYPE: &str = "muse-glimmer-1.5";

/// Structural description of the `muse-glimmer-1.5` encoder and adapter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuseVisionConfig {
    /// Transformer blocks in the tower.
    pub num_layers: u32,
    /// Hidden width of the tower.
    pub hidden_size: u32,
    /// Attention heads per block. Bidirectional, no GQA.
    pub num_heads: u32,
    /// MLP intermediate width (erf-GELU, up and down only, no gate).
    pub ffn_size: u32,
    /// Square input the position grid was trained at, in pixels.
    pub image_size: u32,
    /// Square patch edge in pixels.
    pub patch_size: u32,
    /// Edge of the learned position grid in patches, and of an attention
    /// window: llama.cpp's `pgrid`, `sqrt` of `v.position_embd`'s rows (32
    /// in the published file, not `image_size / patch_size`).
    pub pos_grid: u32,
    /// Edge of the pixel shuffle: `merge²` adjacent patches become one row.
    pub spatial_merge: u32,
    /// Width of the adapter's hidden layers (`mm.0` and `mm.1` outputs).
    ///
    /// Not in the metadata: read from `mm.0.weight`'s shape.
    pub adapter_size: u32,
    /// Output width of the adapter, the language model's hidden size.
    pub projection_dim: u32,
    /// LayerNorm epsilon (full LayerNorm with bias).
    pub ln_eps: f32,
    /// Rotary base of the 2D RoPE.
    ///
    /// Not in the file: llama.cpp sets `hparams.rope_theta = 10000.0f` for
    /// this projector type.
    pub rope_theta: f32,
    /// Blocks in one sparse cycle: blocks `sparse_factor - 1`,
    /// `2 * sparse_factor - 1`, … and the last attend globally, the rest
    /// within windows. Not in the file: llama.cpp's
    /// `muse_glimmer_sparse_factor = 4`.
    pub sparse_factor: u32,
    /// Per-channel normalization: `(pixel - mean) / std`, applied after
    /// scaling bytes to `[0, 1]`.
    pub image_mean: [f32; 3],
    /// See [`Self::image_mean`].
    pub image_std: [f32; 3],
    /// Most language-model tokens one image may produce before it is
    /// shrunk. Not in the file: llama.cpp's `set_default_max_tokens(32*32)`,
    /// which `--image-max-tokens` overrides up to
    /// [`Self::MAX_IMAGE_TOKENS`].
    pub default_image_tokens: u32,
    /// Edge of the average pool a video frame pair's patch grid takes
    /// before the shuffle. Not in the file: `video_pool_factor = 2` for
    /// 1.5.
    pub video_pool: u32,
    /// Most language-model tokens one video frame pair produces. Not in
    /// the file: `video_max_frame_tokens = 256` for 1.5.
    pub video_pair_tokens: u32,
    /// Most frames sampled from one video. Not in the file:
    /// `video_max_frames = 600` for 1.5.
    pub video_max_frames: u32,
}

impl MuseVisionConfig {
    /// llama.cpp's `set_limit_image_tokens(1, 4096)`: the ceiling an image's
    /// token count may be raised to.
    pub const MAX_IMAGE_TOKENS: u32 = 4096;

    /// Frames sampled each second of a video, before the frame ceiling:
    /// `mtmd_video_config_init`'s `cfg.fps = 2.0f`.
    pub const VIDEO_FPS: f64 = 2.0;

    /// The encoder shipped as `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`.
    ///
    /// Transcribed from that file's `clip.vision.*` metadata; the
    /// `the_published_mmproj_reads` test holds it to the file.
    pub const fn muse_glimmer_1_5() -> Self {
        Self {
            num_layers: 50,
            hidden_size: 1536,
            num_heads: 16,
            ffn_size: 8960,
            image_size: 896,
            patch_size: 14,
            pos_grid: 32,
            spatial_merge: 2,
            adapter_size: 4096,
            projection_dim: 6656,
            ln_eps: 1e-5,
            rope_theta: 10_000.0,
            sparse_factor: 4,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            default_image_tokens: 1024,
            video_pool: 2,
            video_pair_tokens: 256,
            video_max_frames: 600,
        }
    }

    /// Read a `muse-glimmer-1.5` encoder from its own mmproj.
    ///
    /// Every other projector type is refused, as is an adapter that does
    /// not land in `target`'s embedding width. The constants the field
    /// docs name are the projector family's, not metadata.
    pub fn from_gguf(
        file: &GgufFile,
        target: &crate::ModelConfig,
    ) -> Result<Self, crate::ConfigLoadError> {
        use crate::metadata::Metadata;
        let m = Metadata(file);
        m.text("general.architecture", crate::vision::MMPROJ_ARCHITECTURE)?;
        m.text("clip.vision.projector_type", MUSE_PROJECTOR_TYPE)?;
        let adapter_size = file
            .tensor("mm.0.weight")
            .and_then(|t| t.dims.get(1).copied())
            .and_then(|d| u32::try_from(d).ok())
            .filter(|&d| d > 0)
            .ok_or_else(|| Metadata::error("mm.0.weight", "missing or not a matrix"))?;
        let pos_rows = file
            .tensor("v.position_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .unwrap_or(0);
        let pos_grid = (pos_rows as f64).sqrt() as u32;
        if pos_grid == 0 || u64::from(pos_grid) * u64::from(pos_grid) != pos_rows {
            return Err(Metadata::error(
                "v.position_embd.weight",
                "missing or not a square grid",
            ));
        }
        let c = Self {
            num_layers: m.positive("clip.vision.block_count")?,
            hidden_size: m.positive("clip.vision.embedding_length")?,
            num_heads: m.positive("clip.vision.attention.head_count")?,
            ffn_size: m.positive("clip.vision.feed_forward_length")?,
            image_size: m.positive("clip.vision.image_size")?,
            patch_size: m.positive("clip.vision.patch_size")?,
            pos_grid,
            spatial_merge: m.positive("clip.vision.spatial_merge_size")?,
            adapter_size,
            projection_dim: m.positive("clip.vision.projection_dim")?,
            ln_eps: m.float("clip.vision.attention.layer_norm_epsilon")?,
            image_mean: m.rgb("clip.vision.image_mean", false)?,
            image_std: m.rgb("clip.vision.image_std", true)?,
            ..Self::muse_glimmer_1_5()
        };
        if c.projection_dim != target.hidden_size {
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
        // Windows hold whole token cells, of an image and of a pooled video
        // pair alike.
        if c.spatial_merge != 2 || !c.pos_grid.is_multiple_of(c.spatial_merge * c.video_pool) {
            return Err(Metadata::error(
                "clip.vision.spatial_merge_size",
                "requires a two-by-two shuffle and windows of whole cells",
            ));
        }
        Ok(c)
    }

    /// Dimension of each attention head.
    pub const fn head_dim(&self) -> u32 {
        self.hidden_size / self.num_heads
    }

    /// Patches one shuffle cell gathers.
    pub const fn merge_factor(&self) -> u32 {
        self.spatial_merge * self.spatial_merge
    }

    /// Width of a shuffled row entering the adapter.
    pub const fn adapter_input_dim(&self) -> u32 {
        self.hidden_size * self.merge_factor()
    }

    /// Edge of an attention window in patches: the position grid's.
    pub const fn window_edge(&self) -> u32 {
        self.pos_grid
    }

    /// Elements of one flattened patch fed to a patch conv:
    /// `channels × patch × patch`.
    pub const fn patch_elems(&self) -> u32 {
        3 * self.patch_size * self.patch_size
    }

    /// Whether block `layer` attends across the whole image.
    pub const fn is_global(&self, layer: u32) -> bool {
        layer + 1 == self.num_layers || (layer + 1).is_multiple_of(self.sparse_factor)
    }

    /// Pixels along one edge of an image's token cell: `patch * merge`.
    pub const fn image_cell(&self) -> u32 {
        self.patch_size * self.spatial_merge
    }

    /// Pixels along one edge of a video pair's token cell:
    /// `patch * merge * pool`.
    pub const fn video_cell(&self) -> u32 {
        self.image_cell() * self.video_pool
    }

    /// Language-model tokens a `grid_h × grid_w` patch grid produces: an
    /// image's, or with `video` a frame pair's, pooled first.
    pub const fn output_tokens(&self, grid_h: u32, grid_w: u32, video: bool) -> u32 {
        let pool = if video { self.video_pool } else { 1 };
        (grid_h / pool) * (grid_w / pool) / self.merge_factor()
    }
}

impl Default for MuseVisionConfig {
    fn default() -> Self {
        Self::muse_glimmer_1_5()
    }
}

/// One tensor the encoder needs, with its expected shape in GGUF order
/// (`dims[0]` fastest).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseVisionTensorSpec {
    /// Full GGUF tensor name.
    pub name: String,
    /// Expected dimensions.
    pub dims: Vec<u64>,
}

/// Every tensor the `muse-glimmer-1.5` encoder needs, from a config.
///
/// Names are those llama.cpp's loader asks for (`TN_PATCH_EMBD`, its `.1`
/// temporal slice, `TN_POS_EMBD`, `TN_LLAVA_PROJ` and the generic
/// `v.blk.N.*` set in `tools/mtmd/mtmd-impl.h`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseVisionWeightSchema {
    specs: Vec<MuseVisionTensorSpec>,
}

impl MuseVisionWeightSchema {
    /// Build the schema for `config`.
    pub fn new(config: &MuseVisionConfig) -> Self {
        let h = u64::from(config.hidden_size);
        let ffn = u64::from(config.ffn_size);
        let patch = u64::from(config.patch_size);
        let grid = u64::from(config.pos_grid);
        let adapter_in = u64::from(config.adapter_input_dim());
        let adapter = u64::from(config.adapter_size);
        let proj = u64::from(config.projection_dim);

        let mut specs = Vec::new();
        let mut push =
            |name: String, dims: Vec<u64>| specs.push(MuseVisionTensorSpec { name, dims });
        push("v.patch_embd.weight".into(), vec![patch, patch, 3, h]);
        push("v.patch_embd.weight.1".into(), vec![patch, patch, 3, h]);
        push("v.position_embd.weight".into(), vec![h, grid * grid]);
        for side in ["pre_ln", "post_ln"] {
            push(format!("v.{side}.weight"), vec![h]);
            push(format!("v.{side}.bias"), vec![h]);
        }
        push("mm.0.weight".into(), vec![adapter_in, adapter]);
        push("mm.1.weight".into(), vec![adapter, adapter]);
        push("mm.2.weight".into(), vec![adapter, proj]);
        for layer in 0..config.num_layers {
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
    pub fn specs(&self) -> &[MuseVisionTensorSpec] {
        &self.specs
    }

    /// Match the schema against an mmproj `file`: the architecture, the
    /// projector type, and every tensor's existence and shape. Returns all
    /// mismatches, not the first.
    pub fn resolve(&self, file: &GgufFile) -> Result<(), Vec<WeightError>> {
        let mut errors = Vec::new();
        for (key, expected) in [
            ("general.architecture", crate::vision::MMPROJ_ARCHITECTURE),
            ("clip.vision.projector_type", MUSE_PROJECTOR_TYPE),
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
            if info.dims != spec.dims {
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

    /// Names of the tensors in `file` this schema does not claim.
    ///
    /// llama.cpp's graph picks up optional tensors when a file has them (a
    /// patch bias, a fused QKV matrix, layer scales, adapter biases). The
    /// published file has none and the reference implements none, so a
    /// loader refuses a file for which this is not empty rather than run a
    /// silently different model.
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
        // 16 a block across 50 blocks, and 10 global.
        let schema = MuseVisionWeightSchema::new(&MuseVisionConfig::muse_glimmer_1_5());
        assert_eq!(schema.specs().len(), 810);
    }

    #[test]
    fn every_fourth_block_and_the_last_attend_globally() {
        let c = MuseVisionConfig::muse_glimmer_1_5();
        let global: Vec<u32> = (0..c.num_layers).filter(|&l| c.is_global(l)).collect();
        assert_eq!(global, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49]);
    }

    #[test]
    fn the_published_mmproj_reads() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
        );
        let model = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
        );
        let (Ok(file), Ok(model)) = (GgufFile::open(path), GgufFile::open(model)) else {
            println!("SKIPPED: no Muse model or mmproj");
            return;
        };
        let target = crate::ModelConfig::from_gguf(&model).expect("the model reads");
        let c = MuseVisionConfig::from_gguf(&file, &target).expect("the mmproj reads");
        assert_eq!(c, MuseVisionConfig::muse_glimmer_1_5());
        let schema = MuseVisionWeightSchema::new(&c);
        schema.resolve(&file).expect("every tensor, every shape");
        assert!(
            schema.unclaimed(&file).is_empty(),
            "{:?}",
            schema.unclaimed(&file)
        );
    }
}
