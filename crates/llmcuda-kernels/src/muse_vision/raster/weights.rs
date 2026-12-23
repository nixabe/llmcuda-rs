//! The tower's weights as fp32.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use llmcuda_gguf::GgufFile;

use super::config::MuseVisionConfig;
use crate::quant::dequantize_tensor;

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// One block's weights, fp32, matrices `[out][in]`.
#[derive(Debug, Clone)]
pub struct MuseVisionLayerWeights {
    /// `v.blk.N.ln1.weight`, `[width]`.
    pub ln1_w: Vec<f32>,
    /// `v.blk.N.ln1.bias`.
    pub ln1_b: Vec<f32>,
    /// `v.blk.N.attn_q.weight`, `[width][width]`, in the interleaved
    /// (NORM) RoPE layout the converter writes.
    pub q_w: Vec<f32>,
    /// `v.blk.N.attn_q.bias`.
    pub q_b: Vec<f32>,
    /// `v.blk.N.attn_k.weight`, like `q_w`.
    pub k_w: Vec<f32>,
    /// `v.blk.N.attn_k.bias`.
    pub k_b: Vec<f32>,
    /// `v.blk.N.attn_v.weight`, `[width][width]`.
    pub v_w: Vec<f32>,
    /// `v.blk.N.attn_v.bias`.
    pub v_b: Vec<f32>,
    /// `v.blk.N.attn_out.weight`, `[width][width]`.
    pub o_w: Vec<f32>,
    /// `v.blk.N.attn_out.bias`.
    pub o_b: Vec<f32>,
    /// `v.blk.N.ln2.weight`.
    pub ln2_w: Vec<f32>,
    /// `v.blk.N.ln2.bias`.
    pub ln2_b: Vec<f32>,
    /// `v.blk.N.ffn_up.weight`, `[ffn][width]`.
    pub up_w: Vec<f32>,
    /// `v.blk.N.ffn_up.bias`, `[ffn]`.
    pub up_b: Vec<f32>,
    /// `v.blk.N.ffn_down.weight`, `[width][ffn]`.
    pub down_w: Vec<f32>,
    /// `v.blk.N.ffn_down.bias`.
    pub down_b: Vec<f32>,
}

/// The whole vision path's weights, dequantized to fp32.
#[derive(Debug, Clone)]
pub struct MuseVisionWeights {
    /// `v.patch_embd.weight`, `[width][3 * patch * patch]` in `(c, ky, kx)`
    /// order: the kernel of temporal frame 0. No bias.
    pub patch0: Vec<f32>,
    /// `v.patch_embd.weight.1`, the kernel of temporal frame 1. A still
    /// image is fed to both.
    pub patch1: Vec<f32>,
    /// `v.position_embd.weight`, `[pos_side * pos_side][width]`, row
    /// `gy * pos_side + gx`.
    pub pos: Vec<f32>,
    /// `v.pre_ln.weight`.
    pub pre_ln_w: Vec<f32>,
    /// `v.pre_ln.bias`.
    pub pre_ln_b: Vec<f32>,
    /// `v.post_ln.weight`.
    pub post_ln_w: Vec<f32>,
    /// `v.post_ln.bias`.
    pub post_ln_b: Vec<f32>,
    /// The blocks, in order.
    pub layers: Vec<MuseVisionLayerWeights>,
    /// `mm.0.weight`, `[mm_hidden][4 * width]`. No bias.
    pub mm0: Vec<f32>,
    /// `mm.1.weight`, `[mm_hidden][mm_hidden]`. No bias.
    pub mm1: Vec<f32>,
    /// `mm.2.weight`, `[out][mm_hidden]`. No bias.
    pub mm2: Vec<f32>,
    /// Inner width of the projector, `mm.0.weight` rows: 4096.
    pub mm_hidden: usize,
}

impl MuseVisionWeights {
    /// Dequantize every tensor of a `muse-glimmer-1.5` mmproj to fp32, in
    /// parallel. About 1.9 billion values (7.6 GB).
    ///
    /// Every tensor is checked against the shape `cfg` implies, and the
    /// file may hold no tensor the reference would ignore (a patch bias,
    /// projector biases, ...): llama.cpp's graph would use it.
    pub fn load(file: &GgufFile, cfg: &MuseVisionConfig) -> Result<Self, String> {
        let (c, p, f) = (cfg.width as u64, cfg.patch as u64, cfg.ffn as u64);
        let side = cfg.pos_side as u64;
        let merged = c * (cfg.merge * cfg.merge) as u64;
        let mm_hidden = file
            .tensor("mm.0.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or("missing `mm.0.weight`")?;
        let mut jobs: Vec<(String, Vec<u64>)> = vec![
            ("v.patch_embd.weight".into(), vec![p, p, 3, c]),
            ("v.patch_embd.weight.1".into(), vec![p, p, 3, c]),
            ("v.position_embd.weight".into(), vec![c, side * side]),
            ("v.pre_ln.weight".into(), vec![c]),
            ("v.pre_ln.bias".into(), vec![c]),
            ("v.post_ln.weight".into(), vec![c]),
            ("v.post_ln.bias".into(), vec![c]),
            ("mm.0.weight".into(), vec![merged, mm_hidden]),
            ("mm.1.weight".into(), vec![mm_hidden, mm_hidden]),
            ("mm.2.weight".into(), vec![mm_hidden, cfg.out as u64]),
        ];
        const LAYER: [&str; 16] = [
            "ln1.weight",
            "ln1.bias",
            "attn_q.weight",
            "attn_q.bias",
            "attn_k.weight",
            "attn_k.bias",
            "attn_v.weight",
            "attn_v.bias",
            "attn_out.weight",
            "attn_out.bias",
            "ln2.weight",
            "ln2.bias",
            "ffn_up.weight",
            "ffn_up.bias",
            "ffn_down.weight",
            "ffn_down.bias",
        ];
        for il in 0..cfg.layers {
            for name in LAYER {
                let dims = match name {
                    "ffn_up.weight" => vec![c, f],
                    "ffn_up.bias" => vec![f],
                    "ffn_down.weight" => vec![f, c],
                    n if n.ends_with(".weight") && n.starts_with("attn_") => vec![c, c],
                    _ => vec![c],
                };
                jobs.push((format!("v.blk.{il}.{name}"), dims));
            }
        }

        let mut problems = Vec::new();
        for (name, dims) in &jobs {
            match file.tensor(name) {
                None => problems.push(format!("missing `{name}`")),
                Some(t) if &t.dims != dims => {
                    problems.push(format!("`{name}` has dims {:?}, expected {dims:?}", t.dims));
                }
                Some(_) => {}
            }
        }
        let claimed: std::collections::HashSet<&str> =
            jobs.iter().map(|(n, _)| n.as_str()).collect();
        for t in file.tensors() {
            if !claimed.contains(t.name.as_str()) {
                problems.push(format!("unexpected tensor `{}`", t.name));
            }
        }
        if !problems.is_empty() {
            return Err(problems.join("; "));
        }

        // Largest first, for balance; a shared cursor hands them out.
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(file.tensor(&jobs[i].0).map_or(0, |t| t.n_bytes)));
        let slots: Vec<OnceLock<Result<Vec<f32>, String>>> =
            (0..jobs.len()).map(|_| OnceLock::new()).collect();
        let cursor = AtomicUsize::new(0);
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    loop {
                        let k = cursor.fetch_add(1, Ordering::Relaxed);
                        let Some(&i) = order.get(k) else { break };
                        let name = &jobs[i].0;
                        let result = match (file.tensor(name), file.tensor_bytes(name)) {
                            (Some(info), Some(bytes)) => dequantize_tensor(info.ggml_type, bytes)
                                .map_err(|e| format!("`{name}`: {e}")),
                            _ => Err(format!("`{name}` has no readable data")),
                        };
                        let _ = slots[i].set(result);
                    }
                });
            }
        });
        let mut values = slots
            .into_iter()
            .map(|s| s.into_inner().expect("every job ran"))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter();
        let mut next = || values.next().expect("one value per job");
        let patch0 = next();
        let patch1 = next();
        let pos = next();
        let pre_ln_w = next();
        let pre_ln_b = next();
        let post_ln_w = next();
        let post_ln_b = next();
        let mm0 = next();
        let mm1 = next();
        let mm2 = next();
        let layers = (0..cfg.layers)
            .map(|_| MuseVisionLayerWeights {
                ln1_w: next(),
                ln1_b: next(),
                q_w: next(),
                q_b: next(),
                k_w: next(),
                k_b: next(),
                v_w: next(),
                v_b: next(),
                o_w: next(),
                o_b: next(),
                ln2_w: next(),
                ln2_b: next(),
                up_w: next(),
                up_b: next(),
                down_w: next(),
                down_b: next(),
            })
            .collect();
        Ok(Self {
            patch0,
            patch1,
            pos,
            pre_ln_w,
            pre_ln_b,
            post_ln_w,
            post_ln_b,
            layers,
            mm0,
            mm1,
            mm2,
            mm_hidden: mm_hidden as usize,
        })
    }
}
