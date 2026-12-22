//! `muse-glimmer`'s vision tower on HIP (projector `muse-glimmer-1.5`): an
//! image's patches to the rows that stand in for its positions'
//! embeddings.
//!
//! `llmcuda_kernels::muse_vision::raster` is the reference, transcribed from
//! llama.cpp b13574 (`tools/mtmd/models/muse-glimmer.cpp`); this is its
//! device form. The matrices stay as the projector file stores them and
//! are `gq` products, each in its own format — a Q8_0 projector held as
//! binary16 would be 3.8 GB, more than the card has beside the model — and
//! the rest of a block is `gq::GqMuseVision`.
//!
//! **Order.** The tower runs in llama.cpp's window-grouped order
//! (`sp_perm`): the patches of each 32 x 32 window together, windows in
//! raster order. A windowed layer's query then reads one interval of keys,
//! its window's; the merge gathers back by raster position. Every per-patch
//! table — the patches, their position embedding, their rotary positions,
//! the key intervals, the merge's sources — is made on the host a request
//! and uploaded with it.
//!
//! **Precision.** Activations are fp32 rows. The products read them as the
//! trunk's do (binary16 on the wave matrix multiply); the attention reads
//! binary16 queries, keys and values, as llama.cpp's flash attention does,
//! and sums in fp32.
//!
//! Nothing is allocated on an encode: the scratch is made for
//! `max_patches` at load.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gq::{
    Bias, Format, GqKernels, GqMuseVision, Q8_1_BLOCK, Q8_1_BYTES, Span, VISION_HEAD,
};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::muse_vision::raster::{MuseVisionConfig, position_embed};
use llmcuda_kernels::quant;
use llmcuda_kernels::vision::PreprocessedImage;

use super::{Input, Mat, Res, err, matrix, product, product_to};

/// Rows of the feed-forward a pass takes: its 8,960-wide activations a
/// piece at a time.
const MLP_ROWS: usize = 1024;

struct Layer {
    ln1_w: CudaSlice<f32>,
    ln1_b: CudaSlice<f32>,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    bq: CudaSlice<f32>,
    bk: CudaSlice<f32>,
    bv: CudaSlice<f32>,
    bo: CudaSlice<f32>,
    ln2_w: CudaSlice<f32>,
    ln2_b: CudaSlice<f32>,
    up: Mat,
    b_up: CudaSlice<f32>,
    down: Mat,
    b_down: CudaSlice<f32>,
}

/// The tower on one device: weights, kernels and scratch.
pub struct MuseVision {
    cfg: MuseVisionConfig,
    gq: GqKernels,
    k: GqMuseVision,
    /// The two temporal slices of the patch convolution, `[width][588]`.
    patch: [Mat; 2],
    /// `[pos_side^2][width]`, on the host: resized a request.
    pos_table: Vec<f32>,
    pre_w: CudaSlice<f32>,
    pre_b: CudaSlice<f32>,
    post_w: CudaSlice<f32>,
    post_b: CudaSlice<f32>,
    layers: Vec<Layer>,
    mm: [Mat; 3],
    weight_bytes: usize,
    max_patches: usize,

    patches: CudaSlice<f32>,
    h: CudaSlice<f32>,
    a: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k_: CudaSlice<f32>,
    v: CudaSlice<f32>,
    att: CudaSlice<f32>,
    tmp: CudaSlice<f32>,
    q16: CudaSlice<u16>,
    k16: CudaSlice<u16>,
    v16: CudaSlice<u16>,
    up: CudaSlice<f32>,
    copy: CudaSlice<u8>,
    /// `[patches][2]` rotary positions, then `[patches][2]` key intervals,
    /// then the merge's sources, `[patches]`.
    ints: CudaSlice<i32>,

    host_patches: Vec<f32>,
    host_pos: Vec<f32>,
    host_ints: Vec<i32>,
}

/// A float vector of the projector by name, `n` long.
fn floats(stream: &Arc<CudaStream>, file: &GgufFile, name: &str, n: usize) -> Res<CudaSlice<f32>> {
    let values = host_floats(file, name, n)?;
    Cuda::upload(stream, &values).map_err(err)
}

fn host_floats(file: &GgufFile, name: &str, n: usize) -> Res<Vec<f32>> {
    let info = file
        .tensor(name)
        .ok_or_else(|| err(format!("the projector has no {name}")))?;
    let bytes = file
        .tensor_bytes(name)
        .ok_or_else(|| err(format!("the projector's {name} has no data")))?;
    let values = quant::dequantize_tensor(info.ggml_type, bytes).map_err(err)?;
    if values.len() != n {
        return Err(err(format!(
            "the projector's {name} holds {} values, not {n}",
            values.len()
        )));
    }
    Ok(values)
}

/// Device bytes of the scratch [`MuseVision::load`] makes for images of up
/// to `max_patches` patches: what a server plans with.
pub fn scratch_bytes(cfg: &MuseVisionConfig, max_patches: usize) -> u64 {
    let (n, c) = (max_patches, cfg.width);
    let outs = n / 4;
    let floats = n * 3 * cfg.patch * cfg.patch
        + 6 * n * c
        + (n * c).max(outs * cfg.out)
        + MLP_ROWS.min(n) * cfg.ffn;
    let halves = 3 * n * c;
    let widest = (n * c).max(MLP_ROWS.min(n) * cfg.ffn).max(outs * 4 * c);
    let copy = (widest.div_ceil(Q8_1_BLOCK) * Q8_1_BYTES).max(2 * widest);
    (4 * floats + 2 * halves + copy + 4 * 5 * n) as u64
}

impl MuseVision {
    /// Upload the projector in `file` for images of up to `max_patches`
    /// patches (four a row of the language model's).
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        max_patches: usize,
    ) -> Res<Self> {
        let cfg = MuseVisionConfig::from_gguf(file).map_err(err)?;
        let (c, ffn) = (cfg.width, cfg.ffn);
        if cfg.head_dim() != VISION_HEAD || c != cfg.heads * VISION_HEAD {
            return Err(err(format!(
                "a tower of {} heads of {}; the kernels here take heads of {VISION_HEAD}",
                cfg.heads,
                cfg.head_dim()
            )));
        }
        if cfg.merge != 2 {
            return Err(err("a merge other than 2 x 2"));
        }
        let max_patches = max_patches.max(4).next_multiple_of(4);
        let mut formats: Vec<Format> = Vec::new();
        let mut weight_bytes = 0usize;
        let mut mat = |name: &str, rows: usize, cols: usize| -> Res<Mat> {
            let m = matrix(stream, file, name, rows, cols)?;
            weight_bytes += m.len();
            let f = Format(m.ty as u32);
            if !m.is_float() && !formats.contains(&f) {
                formats.push(f);
            }
            Ok(m)
        };

        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let n = |what: &str| format!("v.blk.{i}.{what}");
            layers.push(Layer {
                q: mat(&n("attn_q.weight"), c, c)?,
                k: mat(&n("attn_k.weight"), c, c)?,
                v: mat(&n("attn_v.weight"), c, c)?,
                o: mat(&n("attn_out.weight"), c, c)?,
                up: mat(&n("ffn_up.weight"), ffn, c)?,
                down: mat(&n("ffn_down.weight"), c, ffn)?,
                ln1_w: floats(stream, file, &n("ln1.weight"), c)?,
                ln1_b: floats(stream, file, &n("ln1.bias"), c)?,
                bq: floats(stream, file, &n("attn_q.bias"), c)?,
                bk: floats(stream, file, &n("attn_k.bias"), c)?,
                bv: floats(stream, file, &n("attn_v.bias"), c)?,
                bo: floats(stream, file, &n("attn_out.bias"), c)?,
                ln2_w: floats(stream, file, &n("ln2.weight"), c)?,
                ln2_b: floats(stream, file, &n("ln2.bias"), c)?,
                b_up: floats(stream, file, &n("ffn_up.bias"), ffn)?,
                b_down: floats(stream, file, &n("ffn_down.bias"), c)?,
            });
        }
        let mm = [
            mat("mm.0.weight", 4096, 4 * c)?,
            mat("mm.1.weight", 4096, 4096)?,
            mat("mm.2.weight", cfg.out, 4096)?,
        ];
        if mm[0].rows != mm[1].cols {
            return Err(err("the projector's matrices do not chain"));
        }

        // The patch convolution's two temporal slices, `[14, 14, 3, width]`
        // in ggml's order: a row a channel out, `x + 14 y + 196 c` within.
        let k_in = 3 * cfg.patch * cfg.patch;
        let slice = |name: &str| -> Res<Mat> {
            let values = host_floats(file, name, c * k_in)?;
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            Ok(Mat {
                bytes: Cuda::upload(stream, &bytes).map_err(err)?,
                ty: GgmlType::F32,
                rows: c,
                cols: k_in,
            })
        };
        let patch = [
            slice("v.patch_embd.weight")?,
            slice("v.patch_embd.weight.1")?,
        ];
        weight_bytes += 2 * c * k_in * 4 + cfg.layers * (10 * c + ffn) * 4;
        let pos_table = host_floats(
            file,
            "v.position_embd.weight",
            cfg.pos_side * cfg.pos_side * c,
        )?;

        let n = max_patches;
        let outs = n / 4;
        let f = |len: usize| Cuda::alloc_zeros::<f32>(stream, len.max(1)).map_err(err);
        let hf = |len: usize| Cuda::alloc_zeros::<u16>(stream, len.max(1)).map_err(err);
        let mlp = MLP_ROWS.min(n);
        let widest = (n * c).max(mlp * ffn).max(outs * 4 * c);
        let copy = (widest.div_ceil(Q8_1_BLOCK) * Q8_1_BYTES).max(2 * widest);
        Ok(Self {
            gq: GqKernels::new(ctx, &formats, &[]).map_err(err)?,
            k: GqMuseVision::new(ctx).map_err(err)?,
            patch,
            pos_table,
            pre_w: floats(stream, file, "v.pre_ln.weight", c)?,
            pre_b: floats(stream, file, "v.pre_ln.bias", c)?,
            post_w: floats(stream, file, "v.post_ln.weight", c)?,
            post_b: floats(stream, file, "v.post_ln.bias", c)?,
            layers,
            mm,
            weight_bytes,
            max_patches: n,
            patches: f(n * k_in)?,
            h: f(n * c)?,
            a: f(n * c)?,
            q: f(n * c)?,
            k_: f(n * c)?,
            v: f(n * c)?,
            att: f(n * c)?,
            tmp: f((n * c).max(outs * cfg.out))?,
            q16: hf(n * c)?,
            k16: hf(n * c)?,
            v16: hf(n * c)?,
            up: f(mlp * ffn)?,
            copy: Cuda::alloc_zeros::<u8>(stream, copy).map_err(err)?,
            ints: Cuda::alloc_zeros::<i32>(stream, 5 * n).map_err(err)?,
            host_patches: Vec::with_capacity(n * k_in),
            host_pos: Vec::with_capacity(n * c),
            host_ints: Vec::with_capacity(5 * n),
            cfg,
        })
    }

    /// The tower's shape.
    pub fn config(&self) -> &MuseVisionConfig {
        &self.cfg
    }

    /// Device bytes of the weights.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Most patches one image may have.
    pub fn max_patches(&self) -> usize {
        self.max_patches
    }

    /// `image`'s rows, `[grid_h / 2 * grid_w / 2][out]`, row-major over the
    /// merged grid, into `out`: the projector's output, before the language
    /// model's embedding norm. `image.patches` holds its patches in raster
    /// order, `x + 14 y + 196 c` each.
    pub fn encode(
        &mut self,
        stream: &Arc<CudaStream>,
        image: &PreprocessedImage,
        out: &mut Vec<f32>,
    ) -> Res<()> {
        let cfg = &self.cfg;
        let (wp, hp) = (image.grid_w as usize, image.grid_h as usize);
        let n = wp * hp;
        let (c, ffn, heads) = (cfg.width, cfg.ffn, cfg.heads);
        let k_in = 3 * cfg.patch * cfg.patch;
        if n == 0 || !wp.is_multiple_of(2) || !hp.is_multiple_of(2) {
            return Err(err(format!("a patch grid of {wp} x {hp}")));
        }
        if n > self.max_patches {
            return Err(err(format!(
                "an image of {n} patches; the tower was made for {}",
                self.max_patches
            )));
        }
        if image.patches.len() != n * k_in {
            return Err(err("the image's patches are not its grid's"));
        }

        // Window-grouped order (llama.cpp `mtmd-subcontext.cpp`, `sp_perm`):
        // windows in raster order, a window's patches in raster order.
        let win = cfg.window;
        let mut perm = Vec::with_capacity(n);
        let mut range = vec![(0i32, 0i32); n];
        for wy in 0..hp.div_ceil(win) {
            for wx in 0..wp.div_ceil(win) {
                let start = perm.len();
                for y in wy * win..((wy + 1) * win).min(hp) {
                    for x in wx * win..((wx + 1) * win).min(wp) {
                        perm.push(y * wp + x);
                    }
                }
                for r in &mut range[start..perm.len()] {
                    *r = (start as i32, perm.len() as i32);
                }
            }
        }
        let mut inv = vec![0usize; n];
        for (i, &raster) in perm.iter().enumerate() {
            inv[raster] = i;
        }
        let pos_raster = position_embed(&self.pos_table, wp, hp, c);
        self.host_patches.clear();
        self.host_pos.clear();
        self.host_ints.clear();
        for &raster in &perm {
            self.host_patches
                .extend_from_slice(&image.patches[raster * k_in..(raster + 1) * k_in]);
            self.host_pos
                .extend_from_slice(&pos_raster[raster * c..(raster + 1) * c]);
        }
        for &raster in &perm {
            self.host_ints
                .extend([(raster % wp) as i32 + 1, (raster / wp) as i32 + 1]);
        }
        for &(lo, hi) in &range {
            self.host_ints.extend([lo, hi]);
        }
        let outs = n / 4;
        for oy in 0..hp / 2 {
            for ox in 0..wp / 2 {
                for (ry, rx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    self.host_ints
                        .push(inv[(oy * 2 + ry) * wp + ox * 2 + rx] as i32);
                }
            }
        }
        Cuda::copy_from_host(stream, &self.host_patches, &mut self.patches, 0).map_err(err)?;
        Cuda::copy_from_host(stream, &self.host_pos, &mut self.tmp, 0).map_err(err)?;
        Cuda::copy_from_host(stream, &self.host_ints, &mut self.ints, 0).map_err(err)?;

        fn of<'b>(stream: &Arc<CudaStream>) -> impl Fn(&'b CudaSlice<f32>) -> Span<'b> {
            move |b| Span::of(b, stream)
        }
        fn of16<'b>(stream: &Arc<CudaStream>) -> impl Fn(&'b CudaSlice<u16>) -> Span<'b> {
            move |b| Span::of(b, stream)
        }
        let sp = of(stream);
        let h16 = of16(stream);
        let ints = Span::of(&self.ints, stream);
        let (pos, ranges, src) = (ints, ints.skip::<i32>(2 * n), ints.skip::<i32>(4 * n));
        let copy = Span::of(&self.copy, stream);
        let (gq, k) = (&self.gq, &self.k);
        let eps = cfg.eps;

        // The patch convolution, both slices of a still image summed in
        // fp32, then the position embedding.
        {
            let input = Input::new(sp(&self.patches), k_in, copy);
            product(gq, stream, &self.patch[0], &input, n, sp(&self.h), c)?;
            product_to(gq, stream, &self.patch[1], &input, n, sp(&self.h), c, true)?;
        }
        k.bias(
            stream,
            sp(&self.tmp),
            None,
            Some(sp(&self.h)),
            n,
            c,
            Bias::Residual,
        )
        .map_err(err)?;
        k.layer_norm(
            stream,
            sp(&self.h),
            sp(&self.pre_w),
            sp(&self.pre_b),
            sp(&self.h),
            n,
            c,
            eps,
        )
        .map_err(err)?;

        let scale = 1.0 / (VISION_HEAD as f32).sqrt();
        for (li, layer) in self.layers.iter().enumerate() {
            k.layer_norm(
                stream,
                sp(&self.h),
                sp(&layer.ln1_w),
                sp(&layer.ln1_b),
                sp(&self.a),
                n,
                c,
                eps,
            )
            .map_err(err)?;
            let input = Input::new(sp(&self.a), c, copy);
            product(gq, stream, &layer.q, &input, n, sp(&self.q), c)?;
            product(gq, stream, &layer.k, &input, n, sp(&self.k_), c)?;
            product(gq, stream, &layer.v, &input, n, sp(&self.v), c)?;
            k.qkv(
                stream,
                [sp(&self.q), sp(&self.k_), sp(&self.v)],
                [sp(&layer.bq), sp(&layer.bk), sp(&layer.bv)],
                pos,
                [h16(&self.q16), h16(&self.k16), h16(&self.v16)],
                n,
                heads,
                cfg.rope_theta,
            )
            .map_err(err)?;
            let windowed = !cfg.is_global(li);
            k.attention(
                stream,
                [h16(&self.q16), h16(&self.k16), h16(&self.v16)],
                windowed.then_some(ranges),
                sp(&self.att),
                n,
                heads,
                scale,
            )
            .map_err(err)?;
            let attended = Input::new(sp(&self.att), c, copy);
            product(gq, stream, &layer.o, &attended, n, sp(&self.tmp), c)?;
            k.bias(
                stream,
                sp(&self.tmp),
                Some(sp(&layer.bo)),
                Some(sp(&self.h)),
                n,
                c,
                Bias::Residual,
            )
            .map_err(err)?;

            k.layer_norm(
                stream,
                sp(&self.h),
                sp(&layer.ln2_w),
                sp(&layer.ln2_b),
                sp(&self.a),
                n,
                c,
                eps,
            )
            .map_err(err)?;
            let mut row = 0;
            while row < n {
                let rows = MLP_ROWS.min(n - row);
                let input = Input::new(sp(&self.a).skip::<f32>(row * c), c, copy);
                product(gq, stream, &layer.up, &input, rows, sp(&self.up), ffn)?;
                k.bias(
                    stream,
                    sp(&self.up),
                    Some(sp(&layer.b_up)),
                    None,
                    rows,
                    ffn,
                    Bias::Gelu,
                )
                .map_err(err)?;
                let act = Input::new(sp(&self.up), ffn, copy);
                let tmp = sp(&self.tmp).skip::<f32>(row * c);
                product(gq, stream, &layer.down, &act, rows, tmp, c)?;
                k.bias(
                    stream,
                    tmp,
                    Some(sp(&layer.b_down)),
                    Some(sp(&self.h).skip::<f32>(row * c)),
                    rows,
                    c,
                    Bias::Residual,
                )
                .map_err(err)?;
                row += rows;
            }
        }
        k.layer_norm(
            stream,
            sp(&self.h),
            sp(&self.post_w),
            sp(&self.post_b),
            sp(&self.a),
            n,
            c,
            eps,
        )
        .map_err(err)?;

        // The 2 x 2 merge back to raster order, then the projector: no
        // biases, erf's GELU between.
        k.merge(stream, sp(&self.a), src, sp(&self.q), n, outs, c)
            .map_err(err)?;
        let mid = self.mm[0].rows;
        let merged = Input::new(sp(&self.q), 4 * c, copy);
        product(gq, stream, &self.mm[0], &merged, outs, sp(&self.k_), mid)?;
        k.bias(stream, sp(&self.k_), None, None, outs, mid, Bias::Gelu)
            .map_err(err)?;
        let x = Input::new(sp(&self.k_), mid, copy);
        product(gq, stream, &self.mm[1], &x, outs, sp(&self.v), mid)?;
        k.bias(stream, sp(&self.v), None, None, outs, mid, Bias::Gelu)
            .map_err(err)?;
        let x = Input::new(sp(&self.v), mid, copy);
        product(gq, stream, &self.mm[2], &x, outs, sp(&self.tmp), cfg.out)?;

        out.clear();
        out.resize(outs * cfg.out, 0.0);
        Cuda::copy_to_host(stream, &self.tmp, 0, &mut out[..]).map_err(err)?;
        Cuda::synchronize(stream).map_err(err)
    }
}
