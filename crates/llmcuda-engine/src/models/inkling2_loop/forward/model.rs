//! The model's weights on the device, and what a caller sets of them.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::{InklingConfig, ModelConfig};

use super::super::device::kernels::hgemm::HgemmKernels;
use super::super::device::kernels::inkling::InklingKernels;
use super::super::device::kernels::k2_route::K2Route;
use super::super::device::kernels::layer_ops::LayerOpsKernels;
use super::super::device::kernels::q8_repack::Q8Repack;
use super::super::device::viewslice::subslice;
use super::super::device::{Buffer, Context, Device, Stream};
use super::decode;
use super::error::{Res, bad};
use super::loader::Loader;
use super::weights::{Controller, Embedding, Layer, LoopLayer, Matrix};

/// The resident model.
pub struct InklingModel {
    pub(super) config: ModelConfig,
    pub(super) k: InklingConfig,
    pub(super) kernels: InklingKernels,
    pub(super) hg: HgemmKernels,
    pub(super) ops: LayerOpsKernels,
    pub(super) route: K2Route,
    pub(super) dg: super::super::device::kernels::inkling::DecodeGemm,
    pub(super) dec: super::super::device::kernels::inkling::InklingDecodeKernels,
    pub(super) layers: Vec<Layer>,
    tok_embd: Embedding,
    embd_bf16: bool,
    pub(super) tok_norm: Buffer<f32>,
    pub(super) out_norm: Buffer<f32>,
    pub(super) out_query: Buffer<f32>,
    /// Every looped layer's `msg_query`, in layer order: `[loop layers][4][n]`,
    /// for a decode step to mix a pass's messages in one launch.
    pub(super) loop_msg_queries: Buffer<f32>,
    pub(super) head: Matrix,
    weight_bytes: usize,
    /// Whether the full-attention applications keep q8_0 caches.
    pub(super) kv_q8: bool,
    /// Hidden states every pass and step keeps for a drafter: the residual
    /// stream entering these layer visits, and for the index one past the
    /// last visit the output norm's result. Empty for none.
    pub(super) feature_taps: Vec<u32>,
}

impl InklingModel {
    /// Upload the model in `file`.
    pub fn load(ctx: &Arc<Context>, stream: &Arc<Stream>, file: &GgufFile) -> Res<Self> {
        Self::load_with(ctx, stream, file, false)
    }

    /// [`Self::load`] followed by [`Self::keep_embeddings_on_host`], without
    /// the table ever being on the device: loading it there to drop it is
    /// 0.46 GiB (0.86 as bf16) the device has to have free at the peak of
    /// the load and has no use for after.
    pub fn load_embeddings_on_host(
        ctx: &Arc<Context>,
        stream: &Arc<Stream>,
        file: &GgufFile,
    ) -> Res<Self> {
        Self::load_with(ctx, stream, file, true)
    }

    fn load_with(
        ctx: &Arc<Context>,
        stream: &Arc<Stream>,
        file: &GgufFile,
        embeddings_on_host: bool,
    ) -> Res<Self> {
        let config = ModelConfig::from_gguf(file).map_err(|e| bad(e.to_string()))?;
        let k = config
            .get::<llmcuda_model::InklingConfig>()
            .copied()
            .ok_or_else(|| bad("not an inkling2_loop file"))?;
        let moe = config.moe().ok_or_else(|| bad("no routed experts"))?;
        let n = config.hidden_size as usize;
        let (heads, kv_heads, dim) = (
            config.attention.q_heads as usize,
            config.attention.kv_heads as usize,
            config.attention.head_dim as usize,
        );
        let (n_rel, taps) = (k.relative_length as usize, k.conv_taps as usize);
        let (experts, ff) = (moe.num_experts as usize, moe.expert_intermediate as usize);
        let rank = k.gate_rank as usize;
        let mut l = Loader {
            stream,
            file,
            mma: Q8Repack::new(ctx)?,
            bytes: 0,
            repack: Vec::new(),
            iq2s_grid: None,
        };

        let mut layers = Vec::with_capacity(config.num_layers as usize);
        let mut loop_msg_queries = Vec::new();
        for i in 0..config.num_layers {
            let name = |s: &str| format!("blk.{i}.{s}");
            let sliding = k.is_sliding(i);
            let extent = if sliding {
                k.sliding_window
            } else {
                k.relative_extent
            } as usize;
            let norms = if sliding {
                vec![l.floats(&name("attn_norm.weight"), n)?]
            } else {
                vec![
                    l.floats(&name("attn_q_inp_norm.weight"), n)?,
                    l.floats(&name("attn_k_inp_norm.weight"), n)?,
                    l.floats(&name("attn_v_inp_norm.weight"), n)?,
                ]
            };
            let looped = if (k.loop_start..k.loop_end).contains(&i) {
                let mut ctrl = Vec::with_capacity(4);
                for which in ["q", "k", "v", "ffn"] {
                    let part = |p: &str| name(&format!("loop_{which}_ctrl_{p}.weight"));
                    ctrl.push(Controller {
                        down: l.matrix(&part("down"), rank, 2 * n)?,
                        gain: l.matrix(&part("gain"), n, rank)?,
                        forget: l.matrix(&part("forget"), n, rank)?,
                    });
                }
                let msg_query = l.host_floats(&name("loop_msg_query.weight"), 4 * n)?;
                loop_msg_queries.extend_from_slice(&msg_query);
                l.bytes += msg_query.len() * 4;
                Some(LoopLayer {
                    msg_query: Device::upload(stream, &msg_query)?,
                    ctrl: ctrl.try_into().ok().expect("four controllers"),
                })
            } else {
                None
            };
            // The decode pack first: a projection it holds as Q8_0 is the
            // same codes and scales the prefill GEMM reads, so prefill reads
            // those rows instead of keeping a copy (0.6 GiB over the model).
            let pack = decode::DecodeLayer::load(&mut l, i, &config)?;
            let mut projection = |index: usize, tensor: &str, rows: usize| -> Res<Matrix> {
                match pack.q8_rows(stream, index, rows, n) {
                    Some(w) => Ok(Matrix { w, rows, k: n }),
                    None => l.matrix(&name(tensor), rows, n),
                }
            };
            let q = projection(decode::PACK_Q, "attn_q.weight", heads * dim)?;
            let rel = projection(decode::PACK_REL, "attn_rel.weight", heads * n_rel)?;
            let sink = projection(decode::PACK_SINK, "attn_sink_proj.weight", heads)?;
            let gate = projection(decode::PACK_GATE, "attn_gate.weight", heads * dim)?;
            let key = projection(decode::PACK_K, "attn_k.weight", kv_heads * dim)?;
            let value = projection(decode::PACK_V, "attn_v.weight", kv_heads * dim)?;
            let (k_conv_proj, v_conv_proj) = if sliding {
                (None, None)
            } else {
                (
                    Some(projection(
                        decode::PACK_K_TAPS,
                        "attn_k_conv_proj.weight",
                        kv_heads * taps,
                    )?),
                    Some(projection(
                        decode::PACK_V_TAPS,
                        "attn_v_conv_proj.weight",
                        kv_heads * taps,
                    )?),
                )
            };
            layers.push(Layer {
                sliding,
                q,
                k: key,
                v: value,
                o: l.dense_matrix(&name("attn_output.weight"), n, heads * dim)?,
                gate,
                rel,
                sink,
                k_conv_proj,
                v_conv_proj,
                norms,
                q_clip: l.floats(&name("attn_q_clip.weight"), heads * dim)?,
                rel_clip: l.floats(&name("attn_rel_clip.weight"), heads * n_rel)?,
                rel_bias: l.floats(&name("attn_rel_bias.weight"), extent * n_rel)?,
                k_conv: l.floats(&name("attn_k_conv.weight"), kv_heads * dim * taps)?,
                v_conv: l.floats(&name("attn_v_conv.weight"), kv_heads * dim * taps)?,
                attn_conv: l.floats(&name("attn_post_conv.weight"), n * taps)?,
                ffn_conv: l.floats(&name("ffn_post_conv.weight"), n * taps)?,
                attn_query: if i == 0 {
                    None
                } else {
                    Some(l.floats(
                        &name("attn_res_query.weight"),
                        if sliding { n } else { 3 * n },
                    )?)
                },
                ffn_query: l.floats(&name("ffn_res_query.weight"), n)?,
                ffn_norm: l.floats(&name("ffn_norm.weight"), n)?,
                router: l.floats(&name("ffn_gate_inp.weight"), experts * n)?,
                route_bias: match l.optional_floats(&name("exp_probs_b.bias"), experts)? {
                    Some(b) => b,
                    None => Device::alloc_zeros::<f32>(stream, experts)?,
                },
                gate_up: l.experts(&name("ffn_gate_up_exps.weight"), experts, 2 * ff, n, ff)?,
                down: l.experts(&name("ffn_down_exps.weight"), experts, n, ff, 8)?,
                looped,
                decode: pack,
            });
        }

        let (ty, bytes, _) = l.info("token_embd.weight")?;
        let embd_bf16 = match ty {
            GgmlType::Q8_0 => false,
            GgmlType::Bf16 => true,
            other => {
                return Err(bad(format!(
                    "token_embd.weight: {} unsupported",
                    other.name()
                )));
            }
        };
        let tok_embd = if embeddings_on_host {
            Embedding::Host(bytes.to_vec())
        } else {
            l.bytes += bytes.len();
            Embedding::Device(Device::upload(stream, bytes)?)
        };
        let model = Self {
            tok_embd,
            embd_bf16,
            tok_norm: l.floats("token_embd_norm.weight", n)?,
            out_norm: l.floats("output_norm.weight", n)?,
            out_query: l.floats("output_res_query.weight", n)?,
            loop_msg_queries: {
                l.bytes += loop_msg_queries.len() * 4;
                Device::upload(stream, &loop_msg_queries)?
            },
            // Only the real vocabulary's rows: the padded tail is never a
            // token.
            head: l.dense_matrix("output.weight", config.vocab_size as usize, n)?,
            weight_bytes: l.bytes,
            kv_q8: false,
            feature_taps: Vec::new(),
            layers,
            kernels: InklingKernels::new(ctx)?,
            hg: HgemmKernels::new(ctx)?,
            ops: LayerOpsKernels::new(ctx)?,
            route: K2Route::new(ctx)?,
            dg: super::super::device::kernels::inkling::DecodeGemm::new(ctx)?,
            dec: super::super::device::kernels::inkling::InklingDecodeKernels::new(ctx)?,
            config,
            k,
        };
        Device::synchronize(stream)?;
        Ok(model)
    }

    /// Keep, in every pass and step built after this, the hidden states a
    /// drafter reads: the residual stream entering each of these layer
    /// visits (a looped layer is a visit a pass), or for the index one past
    /// the last visit the output norm's result. They are the planes of
    /// [`InklingPass::features`](super::pass::InklingPass::features), in this order.
    pub fn keep_features(&mut self, taps: &[u32]) -> Res {
        let visits = self.slots() as u32;
        if taps.iter().any(|tap| *tap > visits) {
            return Err(bad(format!(
                "a hidden-state tap past the model's {visits} layer visits"
            )));
        }
        self.feature_taps = taps.to_vec();
        Ok(())
    }

    /// Copy `h`, `[rows][n]`, into every feature plane tapping `visit`.
    pub(super) fn keep_feature(
        &self,
        stream: &Arc<Stream>,
        visit: usize,
        h: &Buffer<f32>,
        features: Option<&mut Buffer<f32>>,
    ) -> Res {
        let Some(features) = features else {
            return Ok(());
        };
        let plane = h.len();
        for (i, _) in self
            .feature_taps
            .iter()
            .enumerate()
            .filter(|(_, tap)| **tap as usize == visit)
        {
            // SAFETY: plane `i` of the `[taps][rows][n]` buffer.
            let mut dst = unsafe { subslice(stream, features, i * plane, plane) };
            Device::copy_all(stream, h, &mut *dst)?;
        }
        Ok(())
    }

    /// The configuration the file declared.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Run prefill on the plain reference kernels instead of the
    /// tensor-core attention and the tiled fp32 projection. For A/B
    /// measurement and tests.
    pub fn use_reference_kernels(&self, on: bool) {
        self.kernels.use_reference_kernels(on);
    }

    /// Choose the decode attention kernel. For A/B measurement and tests.
    pub fn use_decode_attention(
        &self,
        which: super::super::device::kernels::inkling::DecodeAttention,
    ) {
        self.dec.use_decode_attention(which);
    }

    /// Bytes of weights resident on the device.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Choose the cache format of sequences built from here on. A q8_0
    /// cache holds the keys and values of the applications that attend over
    /// everything as Q8_0 blocks, 17/32 the bytes, and needs both halves
    /// q8_0; the sliding applications' rings are
    /// [`Self::set_sliding_cache`]'s.
    pub fn set_kv_cache(&mut self, kv: llmcuda_model::KvCacheTypes) -> Res {
        use llmcuda_model::KvCacheType::{F16, Q8_0};
        self.kv_q8 = match (kv.k, kv.v) {
            (F16, F16) => false,
            (Q8_0, Q8_0) => true,
            _ => {
                return Err(bad(
                    "inkling2_loop takes --cache-type-k and --cache-type-v together: both f16 or both q8_0",
                ));
            }
        };
        self.config.kv_cache = kv;
        Ok(())
    }

    /// Choose the format of the sliding applications' ring caches in
    /// sequences built from here on: q8_0 rows as the full applications'
    /// q8_0 cache keeps them, 17/32 the bytes, or binary16 (the default).
    /// Independent of [`Self::set_kv_cache`]. A q8_0 ring is read by the
    /// tensor-core attention alone, which the launches check.
    pub fn set_sliding_cache(&mut self, q8: bool) {
        self.k.sliding_q8 = q8;
        if let Some(k) = self.config.get_mut::<llmcuda_model::InklingConfig>() {
            k.sliding_q8 = q8;
        }
    }

    /// Whether sequences keep q8_0 ring caches for the sliding
    /// applications.
    pub fn sliding_q8(&self) -> bool {
        self.k.sliding_q8
    }

    /// Keep the token embedding table in host memory instead of on the
    /// device: `file` is the file this model was loaded from.
    ///
    /// A step reads one row of it a token, so the table (0.46 GiB as Q8_0,
    /// 0.86 as bf16) earns nothing by being resident; its rows are widened
    /// on the host — the same `q * d`, or the same bf16 bits — and uploaded
    /// with the step. The values are the device table's exactly.
    pub fn keep_embeddings_on_host(&mut self, file: &GgufFile) -> Res {
        let bytes = file
            .tensor_bytes("token_embd.weight")
            .ok_or_else(|| bad("token_embd.weight has no data"))?;
        let held = match &self.tok_embd {
            Embedding::Device(table) => table.len(),
            Embedding::Host(table) => table.len(),
        };
        if bytes.len() != held {
            return Err(bad("not the file this model was loaded from"));
        }
        if matches!(self.tok_embd, Embedding::Device(_)) {
            self.weight_bytes -= held;
        }
        self.tok_embd = Embedding::Host(bytes.to_vec());
        Ok(())
    }

    /// Whether [`Self::keep_embeddings_on_host`] is in effect.
    pub fn embeds_on_host(&self) -> bool {
        matches!(self.tok_embd, Embedding::Host(_))
    }

    /// The embedding rows of `tokens` as fp32 in `out` (`[tokens][n]`,
    /// exactly). `ids` already holds the tokens on the device; `scratch`
    /// is host room for the rows when the table lives there.
    pub(super) fn embed(
        &self,
        stream: &Arc<Stream>,
        tokens: &[i32],
        ids: &Buffer<i32>,
        out: &mut Buffer<f32>,
        scratch: &mut Vec<f32>,
    ) -> Res {
        let n = self.config.hidden_size as usize;
        match &self.tok_embd {
            Embedding::Device(table) => {
                self.kernels
                    .embed(stream, table, ids, out, n, tokens.len(), self.embd_bf16)?;
            }
            Embedding::Host(table) => {
                // Sized when the scratch was built; no allocation here.
                scratch.clear();
                let row_bytes = if self.embd_bf16 { n * 2 } else { n / 32 * 34 };
                for &token in tokens {
                    let row = &table[token as usize * row_bytes..][..row_bytes];
                    if self.embd_bf16 {
                        scratch.extend(
                            row.as_chunks::<2>()
                                .0
                                .iter()
                                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)),
                        );
                    } else {
                        for block in row.as_chunks::<34>().0 {
                            let d = half::f16::from_bits(u16::from_le_bytes([block[0], block[1]]))
                                .to_f32();
                            scratch.extend(block[2..].iter().map(|q| f32::from(*q as i8) * d));
                        }
                    }
                }
                Device::copy_from_host(stream, scratch.as_slice(), out, 0)?;
            }
        }
        Ok(())
    }

    /// Whether sequences keep q8_0 caches for the full-attention
    /// applications.
    pub fn kv_q8(&self) -> bool {
        self.kv_q8
    }

    pub(super) fn slots(&self) -> usize {
        self.k.slots(self.config.num_layers) as usize
    }

    pub(super) fn kv_width(&self) -> usize {
        (self.config.attention.kv_heads * self.config.attention.head_dim) as usize
    }
}
