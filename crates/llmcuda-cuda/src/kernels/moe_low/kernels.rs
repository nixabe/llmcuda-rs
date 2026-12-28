//! The kernels, and a layer's launches.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::buffers::{LowBuffers, block_capacity};
use super::source::{
    DOWN_ROWS, FFN_ROWS, SHARED_DOWN_ROWS, SHARED_FFN_ROWS, names, source, wide_threads,
};
use super::{LowActivation, LowError, LowFormats, LowMatrix, LowShape, NARROW_TOKENS, codebooks};
use crate::backend::Cuda;

/// The kernels of one layer's formats, as `Names` has them.
struct Layer {
    formats: LowFormats,
    ffn: [CudaFunction; 3],
    down: [CudaFunction; 3],
}

/// One model's routed experts: kernels compiled for its shape, its
/// activation and the formats its layers have.
pub struct LowExperts {
    shape: LowShape,
    layers: Vec<Layer>,
    quant: CudaFunction,
    to_half: CudaFunction,
    dispatch: CudaFunction,
    sum: CudaFunction,
    codebooks: CudaSlice<u32>,
}

/// One layer's stacks on the device, each packed by
/// [`super::StackLayout`], and their formats.
#[derive(Clone, Copy)]
pub struct LowStacks<'a> {
    /// The formats, among those [`LowExperts::new`] was given.
    pub formats: LowFormats,
    /// `[experts][intermediate][hidden]`; `None` without a gate.
    pub gate: Option<&'a CudaSlice<u8>>,
    /// `[experts][intermediate][hidden]`.
    pub up: &'a CudaSlice<u8>,
    /// `[experts][output][intermediate]`.
    pub down: &'a CudaSlice<u8>,
}

fn dims(x: usize, y: usize, threads: usize) -> LaunchDims {
    LaunchDims {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl LowExperts {
    /// Compile for `shape`, `activation` and every combination of formats in
    /// `layers`; repeats cost nothing.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        shape: LowShape,
        activation: LowActivation,
        layers: &[LowFormats],
    ) -> Result<Self, LowError> {
        shape.check()?;
        let gated = matches!(activation, LowActivation::SwigluClamp { .. });
        if let Some(&odd) = layers.iter().find(|l| l.gate.is_some() != gated) {
            return Err(LowError::Formats(odd));
        }
        let src = source(&shape, activation, layers);
        let ptx = Cuda::compile(ctx, &src, "moe_low").map_err(LowError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let mut loaded: Vec<Layer> = Vec::new();
        for &formats in layers {
            if loaded.iter().any(|l| l.formats == formats) {
                continue;
            }
            let names = names(&formats);
            let of = |[one, several, wide]: &[String; 3]| -> Result<_, LowError> {
                let kernel = |name| Cuda::kernel(&module, name);
                Ok([kernel(one)?, kernel(several)?, kernel(wide)?])
            };
            loaded.push(Layer {
                formats,
                ffn: of(&names.ffn)?,
                down: of(&names.down)?,
            });
        }
        Ok(Self {
            shape,
            layers: loaded,
            quant: Cuda::kernel(&module, "ml_quant")?,
            to_half: Cuda::kernel(&module, "ml_to_half")?,
            dispatch: Cuda::kernel(&module, "ml_dispatch")?,
            sum: Cuda::kernel(&module, "ml_sum")?,
            codebooks: Cuda::upload(stream, &codebooks::device_words())?,
        })
    }

    /// The shape compiled for.
    pub fn shape(&self) -> &LowShape {
        &self.shape
    }

    /// Buffers for passes of up to `max_tokens`. One set serves every layer
    /// of a stream.
    pub fn buffers(
        &self,
        stream: &Arc<CudaStream>,
        max_tokens: usize,
    ) -> Result<LowBuffers, LowError> {
        LowBuffers::new(stream, self.shape, max_tokens)
    }

    /// `out[t] = sum over k of weights[t][k] * expert ids[t][k] of x[t]` for
    /// the first `tokens` rows.
    ///
    /// `x` is `[tokens][hidden]`, `ids` and `weights` `[tokens][top_k]`,
    /// `out` `[tokens][output]`. A token may name an expert twice; an id is
    /// under `num_experts`, or negative for a pair that adds nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut LowBuffers,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        weights: &CudaSlice<f32>,
        stacks: &LowStacks<'_>,
        out: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), LowError> {
        let layer = self.check(buffers, Some(x), ids, weights, stacks, out, tokens)?;
        if tokens == 0 {
            return Ok(());
        }
        if tokens <= NARROW_TOKENS {
            return self.narrow(
                stream,
                layer,
                buffers,
                Some(x),
                ids,
                weights,
                stacks,
                out,
                tokens,
            );
        }
        let pass = buffers.wide.as_ref().map_or(tokens, |w| w.tokens);
        let parts = tokens.div_ceil(pass);
        let mut row = 0;
        for part in 0..parts {
            let end = tokens * (part + 1) / parts;
            self.wide(
                stream,
                layer,
                buffers,
                x,
                ids,
                weights,
                stacks,
                out,
                row,
                end - row,
            )?;
            row = end;
        }
        Ok(())
    }

    /// [`Self::forward`] for up to [`NARROW_TOKENS`] rows whose input is in
    /// the buffers already ([`LowBuffers::quantized`]).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_quantized(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut LowBuffers,
        ids: &CudaSlice<i32>,
        weights: &CudaSlice<f32>,
        stacks: &LowStacks<'_>,
        out: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), LowError> {
        let layer = self.check(buffers, None, ids, weights, stacks, out, tokens)?;
        if tokens > NARROW_TOKENS {
            return Err(LowError::Shape(self.shape, "quantized rows are a few"));
        }
        if tokens == 0 {
            return Ok(());
        }
        self.narrow(
            stream, layer, buffers, None, ids, weights, stacks, out, tokens,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn check(
        &self,
        buffers: &LowBuffers,
        x: Option<&CudaSlice<f32>>,
        ids: &CudaSlice<i32>,
        weights: &CudaSlice<f32>,
        stacks: &LowStacks<'_>,
        out: &CudaSlice<f32>,
        tokens: usize,
    ) -> Result<&Layer, LowError> {
        let s = &self.shape;
        let layer = self
            .layers
            .iter()
            .find(|l| l.formats == stacks.formats)
            .ok_or(LowError::Formats(stacks.formats))?;
        if !buffers.shape.has_room_for(s) {
            return Err(LowError::Shape(buffers.shape, "buffers of another shape"));
        }
        let pairs = tokens * s.top_k;
        for (name, expected, found) in [
            ("buffers", tokens, buffers.max_tokens),
            ("x", tokens * s.hidden, x.map_or(usize::MAX, |x| x.len())),
            ("ids", pairs, ids.len()),
            ("weights", pairs, weights.len()),
            ("out", tokens * s.output, out.len()),
        ] {
            if found < expected {
                return Err(LowError::Buffer {
                    name,
                    expected,
                    found,
                });
            }
        }
        let of = |m, f| s.layout(m, f, s.intermediate, 0).device_expert_bytes() * s.num_experts;
        let f = &stacks.formats;
        if f.gate.is_some() != stacks.gate.is_some() {
            return Err(LowError::Formats(*f));
        }
        for (expected, found) in [
            (of(LowMatrix::Up, f.up), stacks.up.len()),
            (of(LowMatrix::Down, f.down), stacks.down.len()),
            (
                f.gate.map_or(0, |g| of(LowMatrix::Gate, g)),
                stacks.gate.map_or(0, |g| g.len()),
            ),
        ] {
            if expected != found {
                return Err(LowError::StackBytes { expected, found });
            }
        }
        Ok(layer)
    }

    /// Up to [`NARROW_TOKENS`] rows. One has kernels of its own; of several
    /// an expert is read once for the rows that share it. A row's bits are
    /// the same from both. Without `x` its planes are made already.
    #[allow(clippy::too_many_arguments)]
    fn narrow(
        &self,
        stream: &Arc<CudaStream>,
        layer: &Layer,
        buffers: &mut LowBuffers,
        x: Option<&CudaSlice<f32>>,
        ids: &CudaSlice<i32>,
        weights: &CudaSlice<f32>,
        stacks: &LowStacks<'_>,
        out: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), LowError> {
        let s = &self.shape;
        let (xs, inter) = (&mut buffers.x, &mut buffers.inter);
        let (pairs, one) = (tokens * s.top_k, tokens == 1);
        let count = pairs as i32;

        if let Some(x) = x {
            let mut launch = Cuda::launch(stream, &self.quant);
            launch.arg(x).arg(&mut xs.q).arg(&mut xs.d).arg(&xs.rows);
            // SAFETY: a block a superblock of a row, `tokens` of them inside
            // `x` (`check`) and inside `xs`, whose rows are at least the
            // narrow path's and at most `max_tokens`.
            unsafe { launch.launch(dims(tokens, s.hidden / 256, 256)) }?;
        }

        let mut launch = Cuda::launch(stream, &layer.ffn[usize::from(!one)]);
        launch
            .arg(stacks.gate.unwrap_or(stacks.up))
            .arg(stacks.up)
            .arg(ids);
        if !one {
            launch.arg(&count);
        }
        launch
            .arg(&xs.q)
            .arg(&xs.d)
            .arg(&xs.rows)
            .arg(&self.codebooks)
            .arg(&mut inter.q)
            .arg(&mut inter.d)
            .arg(&inter.rows);
        let (rows, threads) = match (one, stacks.gate) {
            (true, _) => (FFN_ROWS, 2 * FFN_ROWS),
            (false, Some(_)) => (SHARED_FFN_ROWS, 2 * SHARED_FFN_ROWS),
            (false, None) => (SHARED_FFN_ROWS, SHARED_FFN_ROWS),
        };
        // SAFETY: `check` held both stacks to the bytes the compiled shape
        // indexes for ids under `num_experts`, which is the caller's to
        // keep, and `ids` to `pairs`; `rows` rows a block divide
        // `intermediate`, a multiple of 256, and stay inside a row of
        // `inter`, which has a row a pair.
        unsafe { launch.launch(dims(s.intermediate / rows, pairs, threads)) }?;

        let mut launch = Cuda::launch(stream, &layer.down[usize::from(!one)]);
        launch.arg(stacks.down).arg(ids);
        if !one {
            launch.arg(&count);
        }
        launch
            .arg(weights)
            .arg(&inter.q)
            .arg(&inter.d)
            .arg(&inter.rows)
            .arg(&self.codebooks)
            .arg(&mut buffers.weighted);
        if one {
            launch.arg(&mut buffers.done).arg(out);
            let threads = 2 * DOWN_ROWS;
            // SAFETY: as above, reading the rows the launch before wrote and
            // writing one row of `out`; `weighted` has a row a pair and
            // `done` a count a token and 16 rows, zero between launches.
            unsafe { launch.launch(dims(s.output / DOWN_ROWS, pairs, threads)) }?;
            return Ok(());
        }
        // SAFETY: as above, writing the rows of `weighted` of the pairs that
        // have an expert.
        unsafe { launch.launch(dims(s.output / SHARED_DOWN_ROWS, pairs, SHARED_DOWN_ROWS)) }?;

        let mut launch = Cuda::launch(stream, &self.sum);
        launch.arg(&buffers.weighted).arg(ids).arg(&0i32).arg(out);
        // SAFETY: reads the rows just written and writes `tokens` of `out`.
        unsafe { launch.launch(dims(tokens, s.output / 256, 256)) }?;
        Ok(())
    }

    /// `tokens` rows from `row`, at most the wide buffers' count.
    #[allow(clippy::too_many_arguments)]
    fn wide(
        &self,
        stream: &Arc<CudaStream>,
        layer: &Layer,
        buffers: &mut LowBuffers,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        weights: &CudaSlice<f32>,
        stacks: &LowStacks<'_>,
        out: &mut CudaSlice<f32>,
        row: usize,
        tokens: usize,
    ) -> Result<(), LowError> {
        let s = &self.shape;
        let w = buffers
            .wide
            .as_mut()
            .expect("buffers past the narrow path's width hold the wide path's");
        let f = &stacks.formats;
        let pairs = tokens * s.top_k;
        let blocks = block_capacity(s, pairs);
        let (row, pair) = (row as i32, (row * s.top_k) as i32);
        let (pair_count, block_count) = (pairs as i32, blocks as i32);

        let mut launch = Cuda::launch(stream, &self.to_half);
        launch.arg(x).arg(&row).arg(&mut w.x);
        // SAFETY: `tokens` rows of `x` from `row`, inside it by `check`,
        // into as many of `w.x`.
        unsafe { launch.launch(dims(tokens, s.hidden / 256, 64)) }?;

        let mut launch = Cuda::launch(stream, &self.dispatch);
        launch
            .arg(ids)
            .arg(&pair)
            .arg(&pair_count)
            .arg(&block_count)
            .arg(&mut w.sorted)
            .arg(&mut w.expert_of);
        // SAFETY: the kernel writes `blocks` experts and at most `blocks`
        // times 64 pairs, the capacity no routing of `pairs` pairs passes
        // and both tables hold.
        unsafe { launch.launch(dims(1, 1, 1024)) }?;

        let mut launch = Cuda::launch(stream, &layer.ffn[2]);
        launch
            .arg(stacks.gate.unwrap_or(stacks.up))
            .arg(stacks.up)
            .arg(&w.x)
            .arg(&w.sorted)
            .arg(&w.expert_of)
            .arg(&self.codebooks)
            .arg(&mut w.inter);
        let rows = if stacks.gate.is_some() { 64 } else { 128 };
        // SAFETY: the stacks as in `narrow`; a block past the live ones
        // returns on its expert, and a pair writes its own row of `inter`,
        // which holds `pairs`.
        unsafe {
            launch.launch(dims(
                s.intermediate / rows,
                blocks,
                wide_threads(f.gate.unwrap_or(f.up), f.up),
            ))
        }?;

        let mut launch = Cuda::launch(stream, &layer.down[2]);
        launch
            .arg(stacks.down)
            .arg(&w.inter)
            .arg(weights)
            .arg(&pair)
            .arg(&w.sorted)
            .arg(&w.expert_of)
            .arg(&self.codebooks)
            .arg(&mut w.partial);
        // SAFETY: as above, a pair writing its own row of `partial`.
        unsafe { launch.launch(dims(s.output / 128, blocks, wide_threads(f.down, f.down))) }?;

        let mut launch = Cuda::launch(stream, &self.sum);
        launch.arg(&w.partial).arg(ids).arg(&row).arg(out);
        // SAFETY: `tokens` rows of `out` from `row`, inside it by `check`,
        // from the pair rows the launch before wrote.
        unsafe { launch.launch(dims(tokens, s.output / 256, 256)) }?;
        Ok(())
    }
}
