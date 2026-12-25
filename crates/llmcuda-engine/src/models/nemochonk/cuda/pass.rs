//! A pass over consecutive positions of one sequence.

use core::ops::Deref;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hgemm::HgemmKernels;
use llmcuda_cuda::kernels::moe_low::LowBuffers;
use llmcuda_cuda::kernels::muse::Act22;
use llmcuda_cuda::kernels::nemo::{GEMV_MAX_ROWS, StreamRead, StreamWrite};

use llmcuda_model::{ModelConfig, NemoConfig};

use super::dims::Dims;
use super::experts::{ExpertPass, ExpertPlan};
use super::fp32::Fp32Gemm;
use super::mixer::{MixerPass, MixerPlan};
use super::model::{Experts, FeedForward, Layer, Mixer, NemoModel, Read};
use super::scratch::{Layout, Part, Scratch};
use super::state::NemoState;
use super::weights::{Input, InputPlan, Products, by_library, is_narrow};
use super::{NemoError, Res, err};
use crate::device::cuda::library::LibraryGemm;

/// What a pass shows of itself as it runs: a node's name, its layer, and
/// its rows. `l_out` is the three streams after a layer, `[rows][3]
/// [hidden]`; `read` what its mixer reads out, before the output
/// projection.
pub type Tap<'a> = &'a mut dyn FnMut(&str, usize, &CudaSlice<f32>) -> Result<(), NemoError>;

/// The memory of passes of up to a width, and the last one's results.
pub struct NemoPass {
    width: usize,
    scratch: Scratch,
    parts: Kept,
    mixer: MixerPass,
    experts: ExpertPass,
    /// The feed-forward block's activations.
    inner: Input,
    /// What the block about to run reads.
    x: Input,
    /// What the layer's routed experts read.
    routed: Input,
    /// The head's input.
    last: Input,
    fp32: Fp32Gemm,
    /// For passes wide enough for it.
    library: Option<LibraryGemm>,
    embeddings: Vec<f32>,
}

/// The parts of the scratch that no block's own lie over, and the
/// feed-forward block's inner rows and the embeddings, which others' do.
struct Kept {
    /// The residual streams, `[rows][3][hidden]`.
    h: Part<f32>,
    /// A block's output, and the routed experts' beside it.
    out: Part<f32>,
    out2: Part<f32>,
    workspace: Part<f32>,
    logits: Part<f32>,
    ids: Part<i32>,
    up: Part<f32>,
    embedded: Part<f32>,
}

/// [`NemoPass`] before it is allocated.
struct Plan {
    layout: Layout,
    parts: Kept,
    mixer: MixerPlan,
    experts: ExpertPlan,
    inner: InputPlan,
    x: InputPlan,
    routed: InputPlan,
    last: InputPlan,
}

impl Plan {
    /// For passes of up to `width` rows over sequences of up to `capacity`
    /// positions, on a card of `sms` shader modules.
    fn new(dims: &Dims, width: usize, capacity: usize, sms: usize) -> Self {
        let n = dims.hidden;
        // The library's product computes whole tiles of rows.
        let wide = Fp32Gemm::padded(width);
        let split = |(rows, k)| HgemmKernels::workspace_elems_on(sms, width, rows, k);
        let workspace = dims.matrices().map(split).max().unwrap_or(0);
        let widest = dims.dense.max(dims.shared);
        let mut layout = Layout::default();
        let to = &mut layout;
        let x = InputPlan::new(to, wide, wide, n);
        let routed = InputPlan::new(to, wide, wide, n);
        let last = InputPlan::new(to, GEMV_MAX_ROWS, GEMV_MAX_ROWS, n);
        let (h, out, out2) = (
            to.part(3 * width * n),
            to.part(width * n),
            to.part(width * n),
        );
        let workspace = to.part(workspace.max(1));
        let logits = to.part(GEMV_MAX_ROWS * dims.vocab);
        let ids = to.part(GEMV_MAX_ROWS);
        let embedded = to.over(|to| to.part(width * n));
        let (up, inner) = to.over(|to| {
            let up = to.part(width * widest);
            (up, InputPlan::new(to, width, 0, widest))
        });
        let mixer = to.over(|to| MixerPlan::new(to, dims, wide, capacity));
        let experts = to.over(|to| ExpertPlan::new(to, &dims.experts, width, wide));
        let parts = Kept {
            h,
            out,
            out2,
            workspace,
            logits,
            ids,
            up,
            embedded,
        };
        Self {
            layout,
            parts,
            mixer,
            experts,
            inner,
            x,
            routed,
            last,
        }
    }
}

/// The matrices a wide pass contracts with through the library.
fn library_shapes(dims: &Dims) -> Vec<(usize, usize, usize)> {
    dims.matrices().filter_map(by_library).collect()
}

/// What follows a block's write to the streams.
enum Then<'a> {
    /// The mixer of a layer, and its routed experts.
    Layer(&'a Layer),
    /// The feed-forward block.
    Block(&'a FeedForward),
    /// The head.
    Head(&'a Read),
}

impl<'a> Then<'a> {
    /// The inputs it reads, and whether a wide pass wants each in fp32 too.
    fn reads(&self) -> ((&'a Read, bool), Option<(&'a Read, bool)>) {
        match *self {
            Self::Layer(l) => {
                let routed = |e: &'a Experts| {
                    let fp32 = e.router.in_fp32() || e.narrow.in_fp32();
                    (&e.read, fp32)
                };
                ((&l.read, l.mixer.reads_fp32()), l.experts().map(routed))
            }
            Self::Block(f) => ((&f.read, f.up.in_fp32()), None),
            // The head has the last rows only, and takes them from fp32.
            Self::Head(read) => ((read, true), None),
        }
    }
}

impl NemoPass {
    /// For passes of up to `width` rows over sequences of up to `capacity`
    /// positions.
    pub fn new(
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        width: usize,
        capacity: usize,
    ) -> Res<Self> {
        let dims = Dims::new(&model.config, &model.nemo)?;
        let plan = Plan::new(&dims, width, capacity, model.hgemm.shader_modules());
        Ok(Self {
            width,
            scratch: Scratch::new(stream, &plan.layout)?,
            parts: plan.parts,
            mixer: plan.mixer.make(stream)?,
            experts: plan.experts.make(stream, model, width)?,
            inner: plan.inner.make(stream)?,
            x: plan.x.make(stream)?,
            routed: plan.routed.make(stream)?,
            last: plan.last.make(stream)?,
            fp32: Fp32Gemm::new(stream, width, dims.experts.num_experts, dims.hidden)?,
            library: LibraryGemm::new(stream, width, &library_shapes(&dims)).map_err(err)?,
            embeddings: Vec::with_capacity(width * dims.hidden),
        })
    }

    /// Device bytes such a pass takes, on a card of `sms` shader modules:
    /// its scratch, the experts' buffers, the picked positions and the
    /// library's. A narrow pass's planes, under a megabyte, are not counted.
    pub(in crate::models::nemochonk) fn bytes_for(
        config: &ModelConfig,
        nemo: &NemoConfig,
        width: usize,
        capacity: usize,
        sms: usize,
    ) -> Res<usize> {
        let dims = Dims::new(config, nemo)?;
        let plan = Plan::new(&dims, width, capacity, sms);
        let experts = LowBuffers::bytes_for(&dims.experts, width).map_err(err)?;
        let library = LibraryGemm::bytes(width, &library_shapes(&dims));
        Ok(plan.layout.bytes() + plan.mixer.own_bytes() + experts + library)
    }

    /// Rows of the widest pass.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Run `tokens` at `state`'s next positions, and leave the logits of
    /// the last `logits` of them, at most [`GEMV_MAX_ROWS`].
    pub fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        state: &mut NemoState,
        tokens: &[u32],
        logits: usize,
        mut tap: Option<Tap<'_>>,
    ) -> Res<()> {
        let (rows, n) = (tokens.len(), model.hidden());
        if rows == 0 || rows > self.width || logits > rows.min(GEMV_MAX_ROWS) {
            return Err(err(format!(
                "a pass of {rows} rows, {logits} of them to the head, in one of {}",
                self.width
            )));
        }
        if state.position + rows > state.capacity {
            return Err(err(format!(
                "{} positions past a sequence of {}",
                state.position + rows,
                state.capacity
            )));
        }
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= model.vocab()) {
            return Err(err(format!("token {t} is outside the vocabulary")));
        }
        self.embeddings.clear();
        for &t in tokens {
            model.embedding(t, &mut self.embeddings);
        }
        let mut embedded = self.scratch.get(stream, &self.parts.embedded);
        Cuda::copy_from_host(stream, &self.embeddings, &mut embedded, 0).map_err(err)?;
        let mut h = self.scratch.get(stream, &self.parts.h);
        let k = &model.nemo_kernels;
        k.fan_out(stream, &embedded, &mut h, rows, n).map_err(err)?;
        self.enter(stream, model, 0, rows)?;
        for l in 0..model.layers.len() {
            self.layer(stream, model, state, l, state.position, rows, &mut tap)?;
        }
        state.position += rows;
        if logits > 0 {
            let from = (rows - logits) * n;
            let hidden = self.scratch.get(stream, &self.x.full);
            let mut last = self.scratch.get(stream, &self.last.full);
            Cuda::copy(stream, &hidden, from, &mut last, 0, logits * n).map_err(err)?;
            self.head(stream, model, logits)?;
        }
        Ok(())
    }

    /// The head's input of every row of the last pass, `[rows][hidden]`.
    pub fn hidden(&self, stream: &Arc<CudaStream>) -> impl Deref<Target = CudaSlice<f32>> + '_ {
        self.scratch.get(stream, &self.x.full)
    }

    /// The logits the last pass left, a row of the vocabulary each.
    pub fn logits(&self, stream: &Arc<CudaStream>) -> impl Deref<Target = CudaSlice<f32>> + '_ {
        self.scratch.get(stream, &self.parts.logits)
    }

    /// The likeliest token of each of the first `rows` rows of logits.
    pub fn greedy(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        rows: usize,
    ) -> Res<Vec<i32>> {
        let mut host = vec![0i32; rows];
        let logits = self.scratch.get(stream, &self.parts.logits);
        let mut ids = self.scratch.get(stream, &self.parts.ids);
        model
            .muse_kernels
            .argmax(stream, &logits, rows, model.vocab(), &mut ids)
            .map_err(err)?;
        Cuda::copy_to_host(stream, &ids, 0, &mut host).map_err(err)?;
        Ok(host)
    }

    /// Run one layer alone over `streams` `[rows][3][hidden]` at positions
    /// `first ..`, and return the streams after it: what a test holds to
    /// another implementation's layer, from that one's own input. `state`
    /// does not move.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_from(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        state: &mut NemoState,
        l: usize,
        streams: &[f32],
        first: usize,
        mut tap: Option<Tap<'_>>,
    ) -> Res<Vec<f32>> {
        let rows = streams.len() / (3 * model.hidden());
        if rows == 0 || rows > self.width || first + rows > state.capacity {
            return Err(err(format!("a layer over {rows} rows")));
        }
        let mut h = self.scratch.get(stream, &self.parts.h);
        Cuda::copy_from_host(stream, streams, &mut h, 0).map_err(err)?;
        self.enter(stream, model, l, rows)?;
        self.layer(stream, model, state, l, first, rows, &mut tap)?;
        let mut after = vec![0.0; streams.len()];
        Cuda::copy_to_host(stream, &h, 0, &mut after).map_err(err)?;
        Ok(after)
    }

    /// The logits of rows of the head's input `[rows][hidden]`, at most
    /// [`GEMV_MAX_ROWS`]: for a caller that wants those of every row
    /// [`Self::hidden`] has.
    pub fn head_of(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        hidden: &[f32],
    ) -> Res<Vec<f32>> {
        let rows = hidden.len() / model.hidden();
        if rows == 0 || rows > GEMV_MAX_ROWS {
            return Err(err(format!("{rows} rows to the head")));
        }
        let mut last = self.scratch.get(stream, &self.last.full);
        Cuda::copy_from_host(stream, hidden, &mut last, 0).map_err(err)?;
        self.head(stream, model, rows)?;
        let mut logits = vec![0.0; rows * model.vocab()];
        Cuda::copy_to_host(stream, &self.logits(stream), 0, &mut logits).map_err(err)?;
        Ok(logits)
    }

    /// The positions the last attention layer run read, `[rows][budget]`,
    /// ascending, for its rows past the budget.
    pub fn selected(&self) -> &CudaSlice<i32> {
        &self.mixer.selected
    }

    /// The logits of the first `rows` rows of `self.last`.
    fn head(&mut self, stream: &Arc<CudaStream>, model: &NemoModel, rows: usize) -> Res<()> {
        self.last
            .quantize(stream, model, &self.scratch, rows, model.hidden())?;
        let mut p = Products {
            stream,
            model,
            scratch: &self.scratch,
            fp32: &mut self.fp32,
            library: &mut self.library,
            workspace: &self.parts.workspace,
            rows,
        };
        p.run(&model.output, &self.last, &self.parts.logits)
    }

    /// What layer `l` reads of the streams as they stand.
    fn enter(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        l: usize,
        rows: usize,
    ) -> Res<()> {
        self.step(stream, model, None, Then::Layer(&model.layers[l]), rows)
    }

    /// Layer `l`, whose inputs are read, and the inputs of what follows it.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        state: &mut NemoState,
        l: usize,
        first: usize,
        rows: usize,
        tap: &mut Option<Tap<'_>>,
    ) -> Res<()> {
        let layer = &model.layers[l];
        let mut p = Products {
            stream,
            model,
            scratch: &self.scratch,
            fp32: &mut self.fp32,
            library: &mut self.library,
            workspace: &self.parts.workspace,
            rows,
        };
        let (own, x, out) = (&mut state.layers[l], &self.x, &self.parts.out);
        match &layer.mixer {
            Mixer::Recurrent(w) => self.mixer.recurrent(&mut p, w, own, x, out)?,
            Mixer::Attention(w) => {
                self.mixer.attention(&mut p, w, own, x, out, first)?;
            }
        }
        if let Some(tap) = tap {
            tap("read", l, &self.scratch.get(stream, &self.mixer.read))?;
        }
        let next = match model.layers.get(l + 1) {
            Some(next) => Then::Layer(next),
            None => Then::Head(&model.head),
        };
        if let Some(f) = &layer.ffn {
            let mixed = Some((&layer.write, false));
            self.step(stream, model, mixed, Then::Block(f), rows)?;
            let mut p = Products {
                stream,
                model,
                scratch: &self.scratch,
                fp32: &mut self.fp32,
                library: &mut self.library,
                workspace: &self.parts.workspace,
                rows,
            };
            if let Some(e) = &f.experts {
                self.experts
                    .run(&mut p, e, &self.routed, &self.parts.out2)?;
            }
            p.run(&f.up, &self.x, &self.parts.up)?;
            let narrow = is_narrow(rows);
            let mut half = p.get(&self.inner.half);
            model
                .nemo_kernels
                .activate(
                    stream,
                    &p.get(&self.parts.up),
                    (!narrow).then_some(&mut *half),
                    None,
                    narrow.then_some(&mut self.inner.planes),
                    rows,
                    f.up.rows,
                )
                .map_err(err)?;
            p.run(&f.down, &self.inner, &self.parts.out)?;
            let wrote = Some((&f.write, f.experts.is_some()));
            self.step(stream, model, wrote, next, rows)?;
        } else {
            self.step(stream, model, Some((&layer.write, false)), next, rows)?;
        }
        if let Some(tap) = tap {
            tap("l_out", l, &self.scratch.get(stream, &self.parts.h))?;
        }
        Ok(())
    }

    /// Write a block's output to the streams, with the routed experts'
    /// where it says so, and read what comes next.
    fn step(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        write: Option<(&StreamWrite, bool)>,
        then: Then<'_>,
        rows: usize,
    ) -> Res<()> {
        let n = model.hidden();
        let narrow = is_narrow(rows);
        let (first, second) = then.reads();
        let get = |part| self.scratch.get(stream, part);
        let (mut h, out, out2) = (
            get(&self.parts.h),
            get(&self.parts.out),
            get(&self.parts.out2),
        );
        let write = write.map(|(w, both)| (w, &*out, both.then_some(&*out2)));
        let floats = |x: &Input| {
            let half = self.scratch.get(stream, &x.half);
            (half, self.scratch.get(stream, &x.full))
        };
        let (mut to, mut routed) = (floats(&self.x), floats(&self.routed));
        let (planes, routed_planes) = (&mut self.x.planes, &mut self.routed.planes);
        let reads = [
            Some(read_into(first, &mut to.0, &mut to.1, planes, narrow)),
            second.map(|r| read_into(r, &mut routed.0, &mut routed.1, routed_planes, narrow)),
        ];
        let eps = model.nemo.rms_eps();
        model
            .nemo_kernels
            .step(stream, &mut h, write, reads, rows, n, eps)
            .map_err(err)
    }
}

fn read_into<'a>(
    (read, fp32): (&'a Read, bool),
    half: &'a mut CudaSlice<u16>,
    full: &'a mut CudaSlice<f32>,
    planes: &'a mut Act22,
    narrow: bool,
) -> StreamRead<'a> {
    StreamRead {
        weight: read.weight,
        norm: &read.norm,
        out16: (!narrow).then_some(half),
        out32: (narrow || fp32).then_some(full),
        planes: narrow.then_some(planes),
    }
}
