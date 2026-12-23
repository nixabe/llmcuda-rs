//! The kernels: norms, routing, products, combining.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::k2_route::{K2Route, K2RouteError, ROUTE_SRC};
use super::super::moe::{ExpertQuant, MoeError};
use super::dispatch::K2Dispatch;
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream};

pub(crate) const K2_ROUTED_TILE: usize = 64;

const SRC: &str = include_str!("k2.cu");

/// The quantized projection format code, shared with the MoE unpackers.
pub fn quant_code(q: ExpertQuant) -> i32 {
    match q {
        ExpertQuant::Q6K => 0,
        ExpertQuant::Q8_0 => 1,
        ExpertQuant::Q4_0 => 2,
        ExpertQuant::Q4K => 3,
        ExpertQuant::Q5K => 4,
        ExpertQuant::Iq4Xs => 5,
    }
}

/// Compiled operations, shared across layers and shapes.
pub struct K2Kernels {
    norm: CudaFunction,
    route: K2Route,
    project: CudaFunction,
    project_tiles: [CudaFunction; 2],
    dispatch: CudaFunction,
    dispatch_count: CudaFunction,
    dispatch_prefix: CudaFunction,
    dispatch_gather: CudaFunction,
    project_grouped: CudaFunction,
    values: CudaFunction,
    combine: CudaFunction,
    combine_residual: CudaFunction,
    gate: CudaFunction,
}

/// The compiled source: the quant unpackers `MOE_SRC` already has, the
/// router, then the K2 kernels.
pub(crate) fn source() -> String {
    let prologue = super::super::moe::MOE_SRC
        .split("// The GEMM prologue, with the format")
        .next()
        .unwrap();
    format!("{prologue}\nextern \"C\" {{\n{ROUTE_SRC}}}\n{SRC}")
}

impl K2Kernels {
    /// Reuse the existing, tested quant unpackers; compile only their helpers.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, MoeError> {
        let module = Cuda::load(
            ctx,
            &Cuda::compile(ctx, &source(), "k2_horizon").map_err(MoeError::Compile)?,
        )?;
        let rust = super::super::load_rust_kernels(ctx)?;
        Ok(Self {
            norm: Cuda::kernel(&rust, "k2_norm")?,
            route: K2Route::from_module(&module).map_err(route_error)?,
            project: Cuda::kernel(&module, "k2_project")?,
            project_tiles: [
                Cuda::kernel(&module, "k2_project_b4")?,
                Cuda::kernel(&module, "k2_project_b8")?,
            ],
            dispatch: Cuda::kernel(&module, "k2_dispatch")?,
            dispatch_count: Cuda::kernel(&rust, "k2_dispatch_count")?,
            dispatch_prefix: Cuda::kernel(&rust, "k2_dispatch_prefix")?,
            dispatch_gather: Cuda::kernel(&rust, "k2_dispatch_gather")?,
            project_grouped: Cuda::kernel(&module, "k2_project_grouped")?,
            values: Cuda::kernel(&rust, "k2_values")?,
            combine: Cuda::kernel(&rust, "k2_combine")?,
            combine_residual: Cuda::kernel(&rust, "k2_combine_residual")?,
            gate: Cuda::kernel(&rust, "k2_gate")?,
        })
    }
    /// Normalize contiguous groups with a full-width learned weight vector.
    #[allow(clippy::too_many_arguments)]
    pub fn norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        width: usize,
        groups: usize,
        eps: f32,
    ) -> Result<(), MoeError> {
        check("group norm input", y.len(), x.len())?;
        check("group norm weight", width, w.len())?;
        if groups == 0
            || width == 0
            || !width.is_multiple_of(groups)
            || !x.len().is_multiple_of(width)
        {
            return Err(MoeError::WrongElementCount {
                which: "group norm geometry",
                expected: width,
                found: groups,
            });
        }
        let cfg = LaunchDims {
            grid_dim: ((x.len() / width * groups) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (width, groups) = (width as i32, groups as i32);
        unsafe {
            Cuda::launch(stream, &self.norm)
                .arg(x)
                .arg(w)
                .arg(y)
                .arg(&width)
                .arg(&groups)
                .arg(&eps)
                .launch(cfg)
        }?;
        Ok(())
    }
    /// Bias selects routes; unbiased sigmoid probabilities supply their weights.
    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        stream: &Arc<CudaStream>,
        logits: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        ids: &mut CudaSlice<i32>,
        weights: &mut CudaSlice<f32>,
        topk: usize,
        scale: f32,
    ) -> Result<(), MoeError> {
        self.route
            .route(stream, logits, bias, ids, weights, topk, scale)
            .map_err(route_error)
    }
    /// Dense or selected stacked projections; all launch dimensions are fixed.
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        quant: Option<ExpertQuant>,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        inner: usize,
        rows: usize,
        experts: usize,
        topk: usize,
        routed: bool,
    ) -> Result<(), MoeError> {
        self.project_with_tile(
            stream,
            w,
            quant,
            x,
            ids,
            out,
            inner,
            rows,
            experts,
            topk,
            routed,
            if routed || topk != 1 {
                1
            } else if x.len() / inner.max(1) >= 8 {
                8
            } else {
                4
            },
        )
    }
    /// Projection tile control for differential tests and kernel benchmarks.
    /// Routed projections currently use the one-token kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn project_with_tile(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        quant: Option<ExpertQuant>,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        inner: usize,
        rows: usize,
        experts: usize,
        topk: usize,
        routed: bool,
        tile: usize,
    ) -> Result<(), MoeError> {
        if ![1, 4, 8].contains(&tile) || (tile != 1 && (routed || topk != 1)) {
            return Err(MoeError::WrongElementCount {
                which: "K2 projection tile",
                expected: 8,
                found: tile,
            });
        }
        if inner == 0
            || !inner.is_multiple_of(128)
            || topk == 0
            || rows == 0
            || experts == 0
            || (!routed && experts != 1)
            || quant.is_some_and(|q| !inner.is_multiple_of(q.block_elements()))
        {
            return Err(MoeError::WrongElementCount {
                which: "K2 projection geometry",
                expected: 128,
                found: inner,
            });
        }
        let tokens = x.len() / inner;
        check("K2 projection input", tokens * inner, x.len())?;
        check("K2 projection output", tokens * topk * rows, out.len())?;
        if routed {
            check("K2 projection ids", tokens * topk, ids.len())?;
        }
        let elems = inner * rows * experts;
        let bytes = match quant {
            Some(q) => elems / q.block_elements() * q.block_bytes(),
            None => elems * 4,
        };
        check("K2 projection weights", bytes, w.len())?;
        let code = quant.map(quant_code).unwrap_or(5);
        if tile != 1 {
            // Four row warps per block; the eight-token tile gives each warp
            // four rows.
            let per_block = if tile == 8 { 16 } else { 4 };
            let cfg = LaunchDims {
                grid_dim: (
                    (rows as u32).div_ceil(per_block),
                    tokens.div_ceil(tile) as u32,
                    1,
                ),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            let (inner, rows, tokens) = (inner as i32, rows as i32, tokens as i32);
            let f = &self.project_tiles[usize::from(tile == 8)];
            unsafe {
                Cuda::launch(stream, f)
                    .arg(w)
                    .arg(&code)
                    .arg(x)
                    .arg(out)
                    .arg(&inner)
                    .arg(&rows)
                    .arg(&tokens)
                    .launch(cfg)
            }?;
            return Ok(());
        }
        let (inner, rows, topk, routed) =
            (inner as i32, rows as i32, topk as i32, i32::from(routed));
        let cfg = LaunchDims {
            grid_dim: ((rows as u32).div_ceil(4), tokens as u32 * topk as u32, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            Cuda::launch(stream, &self.project)
                .arg(w)
                .arg(&code)
                .arg(x)
                .arg(ids)
                .arg(out)
                .arg(&inner)
                .arg(&rows)
                .arg(&topk)
                .arg(&routed)
                .launch(cfg)
        }?;
        Ok(())
    }
    /// Group selected value projections by expert, preserving each dot's
    /// fp32 contraction order. Dispatch and launch sizes stay device-resident.
    #[allow(clippy::too_many_arguments)]
    pub fn project_grouped(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        quant: ExpertQuant,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        inner: usize,
        rows: usize,
        dispatch: &mut K2Dispatch,
    ) -> Result<(), MoeError> {
        if inner == 0
            || !inner.is_multiple_of(128)
            || !inner.is_multiple_of(quant.block_elements())
            || rows == 0
        {
            return Err(MoeError::WrongElementCount {
                which: "K2 grouped projection geometry",
                expected: quant.block_elements(),
                found: inner,
            });
        }
        let (tokens, topk, experts) = (dispatch.tokens, dispatch.topk, dispatch.experts);
        check("K2 grouped input", tokens * inner, x.len())?;
        check("K2 grouped ids", tokens * topk, ids.len())?;
        check("K2 grouped output", tokens * topk * rows, out.len())?;
        check(
            "K2 grouped weights",
            inner * rows * experts / quant.block_elements() * quant.block_bytes(),
            w.len(),
        )?;
        check("K2 scalar dispatch tile", 8, dispatch.tile)?;
        let tile = dispatch.tile as i32;
        let capacity = dispatch.owners.len() as i32;
        let (tokens, topk, experts, inner, rows, code) = (
            tokens as i32,
            topk as i32,
            experts as i32,
            inner as i32,
            rows as i32,
            quant_code(quant),
        );
        unsafe {
            Cuda::launch(stream, &self.dispatch)
                .arg(ids)
                .arg(&mut dispatch.sorted)
                .arg(&mut dispatch.owners)
                .arg(&tokens)
                .arg(&topk)
                .arg(&experts)
                .arg(&capacity)
                .arg(&tile)
                .launch(LaunchDims {
                    grid_dim: (1, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Cuda::launch(stream, &self.project_grouped)
                .arg(w)
                .arg(&code)
                .arg(x)
                .arg(&dispatch.sorted)
                .arg(&dispatch.owners)
                .arg(out)
                .arg(&inner)
                .arg(&rows)
                .arg(&tokens)
                .arg(&topk)
                .launch(LaunchDims {
                    grid_dim: ((rows as u32).div_ceil(4), capacity as u32, 1),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
    /// Build fixed expert runs on-device for the batched contraction.
    pub fn dispatch_gemm(
        &self,
        stream: &Arc<CudaStream>,
        ids: &CudaSlice<i32>,
        d: &mut K2Dispatch,
    ) -> Result<(), MoeError> {
        if ![8, 16, 32, 64].contains(&d.tile) {
            return Err(MoeError::WrongElementCount {
                which: "K2 dispatch tile",
                expected: 64,
                found: d.tile,
            });
        };
        check("K2 BLAS dispatch ids", d.tokens * d.topk, ids.len())?;
        Cuda::copy_all(stream, ids, &mut d.direct)?;
        // Small shapes read direct ids and never consume padded runs.
        if d.tokens < 8 {
            return Ok(());
        }
        let pairs = (d.tokens * d.topk) as i32;
        let experts = d.experts as i32;
        let capacity = d.owners.len() as i32;
        let tile = d.tile as i32;
        // SAFETY: one fixed block per expert, disjoint count and padded runs;
        // the prefix is device-resident and capacity includes expert padding.
        unsafe {
            let cfg = LaunchDims {
                grid_dim: (d.experts as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            Cuda::launch(stream, &self.dispatch_count)
                .arg(ids)
                .arg(&mut d.counts)
                .arg(&pairs)
                .launch(cfg)?;
            Cuda::launch(stream, &self.dispatch_prefix)
                .arg(&d.counts)
                .arg(&mut d.starts)
                .arg(&mut d.owners)
                .arg(&experts)
                .arg(&capacity)
                .arg(&tile)
                .launch(LaunchDims {
                    grid_dim: (1, 1, 1),
                    ..cfg
                })?;
            Cuda::launch(stream, &self.dispatch_gather)
                .arg(ids)
                .arg(&d.counts)
                .arg(&d.starts)
                .arg(&mut d.sorted)
                .arg(&pairs)
                .arg(&tile)
                .launch(cfg)?;
        }
        Ok(())
    }
    /// Sum routed FFN projections in route order without an activation.
    pub fn combine(
        &self,
        stream: &Arc<CudaStream>,
        p: &CudaSlice<f32>,
        weights: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        topk: usize,
    ) -> Result<(), MoeError> {
        if rows == 0 || topk == 0 {
            return Err(MoeError::WrongElementCount {
                which: "K2 combine geometry",
                expected: 1,
                found: 0,
            });
        }
        let tokens = out.len() / rows;
        check("K2 combine output", tokens * rows, out.len())?;
        check("K2 combine partial", tokens * topk * rows, p.len())?;
        check("K2 combine weights", tokens * topk, weights.len())?;
        let (rows, topk) = (rows as i32, topk as i32);
        // SAFETY: output, partial and route-weight checks bound every access.
        unsafe {
            Cuda::launch(stream, &self.combine)
                .arg(p)
                .arg(weights)
                .arg(out)
                .arg(&rows)
                .arg(&topk)
                .launch(LaunchDims {
                    grid_dim: ((rows as u32).div_ceil(256), tokens as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
    /// `combine` into `ffn = routed + shared` and the block output
    /// `out = x + ffn`, bit for bit as `combine` and two element-wise adds.
    #[allow(clippy::too_many_arguments)]
    pub fn combine_residual(
        &self,
        stream: &Arc<CudaStream>,
        p: &CudaSlice<f32>,
        weights: &CudaSlice<f32>,
        shared: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        ffn: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        topk: usize,
    ) -> Result<(), MoeError> {
        if rows == 0 || topk == 0 {
            return Err(MoeError::WrongElementCount {
                which: "K2 combine geometry",
                expected: 1,
                found: 0,
            });
        }
        let tokens = out.len() / rows;
        check("K2 combine output", tokens * rows, out.len())?;
        check("K2 combine FFN output", out.len(), ffn.len())?;
        check("K2 combine shared input", out.len(), shared.len())?;
        check("K2 combine residual", out.len(), x.len())?;
        check("K2 combine partial", tokens * topk * rows, p.len())?;
        check("K2 combine weights", tokens * topk, weights.len())?;
        let (rows, topk) = (rows as i32, topk as i32);
        // SAFETY: every buffer was checked against the output geometry.
        unsafe {
            Cuda::launch(stream, &self.combine_residual)
                .arg(p)
                .arg(weights)
                .arg(shared)
                .arg(x)
                .arg(ffn)
                .arg(out)
                .arg(&rows)
                .arg(&topk)
                .launch(LaunchDims {
                    grid_dim: ((rows as u32).div_ceil(256), tokens as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
    /// Apply SiLU to each value projection before the weighted sum.
    pub fn values(
        &self,
        stream: &Arc<CudaStream>,
        p: &CudaSlice<f32>,
        weights: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        topk: usize,
    ) -> Result<(), MoeError> {
        if rows == 0 || topk == 0 {
            return Err(MoeError::WrongElementCount {
                which: "K2 values geometry",
                expected: 1,
                found: 0,
            });
        }
        let tokens = out.len() / rows;
        check("K2 values output", tokens * rows, out.len())?;
        check("K2 values projections", tokens * topk * rows, p.len())?;
        check("K2 values weights", tokens * topk, weights.len())?;
        let cfg = LaunchDims {
            grid_dim: ((rows as u32).div_ceil(256), tokens as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (rows, topk) = (rows as i32, topk as i32);
        unsafe {
            Cuda::launch(stream, &self.values)
                .arg(p)
                .arg(weights)
                .arg(out)
                .arg(&rows)
                .arg(&topk)
                .launch(cfg)
        }?;
        Ok(())
    }
    /// Attention output gate: softplus(gate * ln(2)) / ln(2).
    pub fn gate(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        check("K2 gate", x.len(), gate.len())?;
        check("K2 gate output", x.len(), out.len())?;
        let n = x.len() as i64;
        let cfg = LaunchDims {
            grid_dim: ((n as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            Cuda::launch(stream, &self.gate)
                .arg(x)
                .arg(gate)
                .arg(out)
                .arg(&n)
                .launch(cfg)
        }?;
        Ok(())
    }
}

/// The router's errors, as this set reports them.
fn route_error(e: K2RouteError) -> MoeError {
    match e {
        K2RouteError::Compile(m) => MoeError::Compile(m),
        K2RouteError::Driver(e) => MoeError::Driver(e),
        K2RouteError::WrongElementCount {
            which,
            expected,
            found,
        } => MoeError::WrongElementCount {
            which,
            expected,
            found,
        },
    }
}

fn check(which: &'static str, expected: usize, found: usize) -> Result<(), MoeError> {
    if expected == found {
        Ok(())
    } else {
        Err(MoeError::WrongElementCount {
            which,
            expected,
            found,
        })
    }
}
