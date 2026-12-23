//! The tower's shape, from its projector file.

use llmcuda_gguf::{GgufArray, GgufFile, GgufValue};

/// The `clip.vision.projector_type` this module implements.
pub const PROJECTOR_TYPE: &str = "muse-glimmer-1.5";

/// Pixel edge of one patch. [`grid_size`](super::image::grid_size) and [`preprocess`](super::image::preprocess) assume it;
/// [`MuseVisionConfig::from_gguf`] rejects a file with another.
pub const PATCH: usize = 14;

/// Patches per edge of one merged output token. Assumed like [`PATCH`].
pub const MERGE: usize = 2;

/// Pixel edge of one merged output token, `PATCH * MERGE`.
pub const CELL: u32 = (PATCH * MERGE) as u32;

/// The output-token cap llama.cpp applies by default
/// (`set_default_max_tokens(32 * 32)`); the model's own limit is 4096.
pub const DEFAULT_MAX_TOKENS: usize = 1024;

/// Hyperparameters of the vision path, read from an mmproj GGUF.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseVisionConfig {
    /// `clip.vision.patch_size`, 14.
    pub patch: usize,
    /// `clip.vision.spatial_merge_size`, 2.
    pub merge: usize,
    /// `clip.vision.embedding_length`, 1536.
    pub width: usize,
    /// `clip.vision.attention.head_count`, 16.
    pub heads: usize,
    /// `clip.vision.block_count`, 50.
    pub layers: usize,
    /// `clip.vision.feed_forward_length`, 8960.
    pub ffn: usize,
    /// `clip.vision.attention.layer_norm_epsilon`, 1e-5, for every
    /// LayerNorm.
    pub eps: f32,
    /// Projector output width, `mm.2.weight` rows: 6656, the language
    /// model's residual width.
    pub out: usize,
    /// Edge of the learned position grid, `sqrt` of the
    /// `v.position_embd.weight` rows: 32.
    pub pos_side: usize,
    /// Edge of an attention window in patches; llama.cpp takes it from the
    /// position grid, so 32.
    pub window: usize,
    /// Every `global_every`-th block (and the last) attends globally, 4.
    /// llama.cpp's `muse_glimmer_sparse_factor`; not in the file.
    pub global_every: usize,
    /// 2D RoPE base, 1e4. llama.cpp's `rope_theta`; not in the file.
    pub rope_theta: f32,
    /// Cap on merged output tokens per image, [`DEFAULT_MAX_TOKENS`].
    pub max_tokens: usize,
}

fn meta_u32(file: &GgufFile, key: &str) -> Result<usize, String> {
    file.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| format!("missing or non-u32 metadata `{key}`"))
}

impl MuseVisionConfig {
    /// Read the configuration of a `muse-glimmer-1.5` mmproj.
    ///
    /// Fails on another projector type, on missing keys, on an image
    /// normalization other than mean 0.5 / std 0.5 (which [`preprocess`](super::image::preprocess)
    /// hardcodes), and on a patch or merge size other than [`PATCH`] and
    /// [`MERGE`] (which [`grid_size`](super::image::grid_size) hardcodes).
    pub fn from_gguf(file: &GgufFile) -> Result<Self, String> {
        match file.get_str("clip.vision.projector_type") {
            Some(PROJECTOR_TYPE) => {}
            other => {
                return Err(format!(
                    "projector type is {other:?}, expected `{PROJECTOR_TYPE}`"
                ));
            }
        }
        let patch = meta_u32(file, "clip.vision.patch_size")?;
        let merge = file
            .get_u32("clip.vision.spatial_merge_size")
            .map_or(2, |v| v as usize);
        if patch != PATCH || merge != MERGE {
            return Err(format!(
                "patch {patch} / merge {merge}; only {PATCH} / {MERGE} are implemented"
            ));
        }
        for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
            match file.get(key) {
                Some(GgufValue::Array(GgufArray::F32(v))) if v == &[0.5, 0.5, 0.5] => {}
                other => return Err(format!("`{key}` is {other:?}, expected [0.5; 3]")),
            }
        }
        let width = meta_u32(file, "clip.vision.embedding_length")?;
        let heads = meta_u32(file, "clip.vision.attention.head_count")?;
        if heads == 0 || !width.is_multiple_of(heads) || !(width / heads).is_multiple_of(4) {
            return Err(format!("width {width} does not split into {heads} heads"));
        }
        let eps = file
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .ok_or("missing `clip.vision.attention.layer_norm_epsilon`")?;
        let pos = file
            .tensor("v.position_embd.weight")
            .ok_or("missing `v.position_embd.weight`")?;
        let rows = pos.dims.get(1).copied().unwrap_or(0) as usize;
        let pos_side = rows.isqrt();
        if pos_side == 0 || pos_side * pos_side != rows {
            return Err(format!("position table has {rows} rows, not a square"));
        }
        let mm2 = file.tensor("mm.2.weight").ok_or("missing `mm.2.weight`")?;
        let out = mm2.dims.get(1).copied().unwrap_or(0) as usize;
        if let Some(dim) = file.get_u32("clip.vision.projection_dim")
            && dim as usize != out
        {
            return Err(format!("projection_dim {dim} but mm.2 has {out} rows"));
        }
        Ok(Self {
            patch,
            merge,
            width,
            heads,
            layers: meta_u32(file, "clip.vision.block_count")?,
            ffn: meta_u32(file, "clip.vision.feed_forward_length")?,
            eps,
            out,
            pos_side,
            window: pos_side,
            global_every: 4,
            rope_theta: 1e4,
            max_tokens: DEFAULT_MAX_TOKENS,
        })
    }

    /// Channels per attention head, 96.
    pub fn head_dim(&self) -> usize {
        self.width / self.heads
    }

    /// Whether block `layer` attends over the whole image rather than
    /// within its window: every `global_every`-th block and the last.
    pub fn is_global(&self, layer: usize) -> bool {
        layer + 1 == self.layers || (layer + 1).is_multiple_of(self.global_every)
    }

    /// Values in one patch, `3 * patch * patch`.
    pub fn patch_len(&self) -> usize {
        3 * self.patch * self.patch
    }
}
