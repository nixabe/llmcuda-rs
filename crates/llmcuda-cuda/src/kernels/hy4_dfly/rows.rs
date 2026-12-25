//! The block's rows between the products.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{BLOCK, DflyKernels, MAX_HIDDEN, ROW_THREADS, grid, need};
use crate::backend::Cuda;
use crate::kernels::hy4::Hy4Error;

/// What a block begins with.
pub struct Opening<'a> {
    /// The target's token embeddings, raw Q8_0 blocks a row a token.
    pub table: &'a CudaSlice<u8>,
    /// The last token, which the target has not consumed yet.
    pub last: u32,
    /// The token the other rows are, whose embedding was trained for it.
    pub mask: u32,
    /// The target's hidden state of the token before the last one, behind
    /// its final norm: `[n]`.
    pub hidden: DeviceAddress,
    /// `[n]` each.
    pub embed_norm: &'a CudaSlice<f32>,
    pub hidden_norm: &'a CudaSlice<f32>,
}

/// The norm a sublayer is entered through, and where its input goes.
pub struct Turned<'a> {
    pub norm: &'a CudaSlice<f32>,
    pub input: &'a mut CudaSlice<f32>,
}

fn block(rows: usize, n: usize) -> Result<(), Hy4Error> {
    if (1..=BLOCK).contains(&rows) && (32..=MAX_HIDDEN).contains(&n) && n.is_multiple_of(32) {
        Ok(())
    } else {
        Err(Hy4Error::Shape("a block of one to eight hidden states"))
    }
}

impl DflyKernels {
    /// The block's embeddings, `[rows][n]`, and the input of the product that
    /// joins the last token's and the target's state, `[2 n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        &self,
        stream: &Arc<CudaStream>,
        o: &Opening,
        x: &mut CudaSlice<f32>,
        joined: &mut CudaSlice<f32>,
        n: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), Hy4Error> {
        block(rows, n)?;
        let tokens = o.table.len() / (n / 32 * 34);
        if o.last as usize >= tokens || o.mask as usize >= tokens {
            return Err(Hy4Error::Shape("a token past the embedding table"));
        }
        need("draft embedding norm", o.embed_norm.len(), n)?;
        need("draft state norm", o.hidden_norm.len(), n)?;
        need("draft rows", x.len(), rows * n)?;
        need("draft state", joined.len(), 2 * n)?;
        let (last, mask, n_i) = (o.last as i32, o.mask as i32, n as i32);
        let mut l = Cuda::launch(stream, &self.open);
        l.arg(o.table)
            .arg(&o.hidden)
            .arg(o.embed_norm)
            .arg(o.hidden_norm)
            .arg(x)
            .arg(joined)
            .arg(&last)
            .arg(&mask)
            .arg(&n_i)
            .arg(&eps);
        // SAFETY: a block a row and one for the state, whose `n` floats are
        // the caller's contract; the rest was checked above.
        unsafe { l.launch(grid(rows + 1, 1, ROW_THREADS)) }?;
        Ok(())
    }

    /// Add `fused`, `[n]`, to as many of the first rows as there are
    /// `gates`, `[gated][n]`, and norm the rows into the first layer.
    #[allow(clippy::too_many_arguments)]
    pub fn fuse(
        &self,
        stream: &Arc<CudaStream>,
        x: &mut CudaSlice<f32>,
        fused: &CudaSlice<f32>,
        gates: &CudaSlice<f32>,
        next: Turned,
        n: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), Hy4Error> {
        block(rows, n)?;
        need("draft rows", x.len(), rows * n)?;
        need("draft fused state", fused.len(), n)?;
        need("draft norm", next.norm.len(), n)?;
        need("draft input", next.input.len(), rows * n)?;
        let (gated, n_i) = ((gates.len() / n) as i32, n as i32);
        let mut l = Cuda::launch(stream, &self.fuse);
        l.arg(x)
            .arg(fused)
            .arg(gates)
            .arg(next.norm)
            .arg(next.input)
            .arg(&gated)
            .arg(&n_i)
            .arg(&eps);
        // SAFETY: a block a row, inside the lengths checked above; a row
        // past the gates reads none.
        unsafe { l.launch(grid(rows, 1, ROW_THREADS)) }?;
        Ok(())
    }

    /// Add a sublayer's output `y`, through its norm `post` if it has one,
    /// to the rows, and norm them into the next.
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &self,
        stream: &Arc<CudaStream>,
        x: &mut CudaSlice<f32>,
        y: &CudaSlice<f32>,
        post: Option<&CudaSlice<f32>>,
        next: Turned,
        n: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), Hy4Error> {
        block(rows, n)?;
        need("draft rows", x.len(), rows * n)?;
        need("draft output", y.len(), rows * n)?;
        need("draft norm", next.norm.len(), n)?;
        need("draft input", next.input.len(), rows * n)?;
        let n_i = n as i32;
        let mut l = Cuda::launch(stream, &self.add);
        l.arg(x).arg(y);
        match post {
            Some(w) => {
                need("draft output norm", w.len(), n)?;
                l.arg(w)
            }
            None => l.arg(&self.null),
        };
        l.arg(next.norm).arg(next.input).arg(&n_i).arg(&eps);
        // SAFETY: a block a row, inside the lengths checked above.
        unsafe { l.launch(grid(rows, 1, ROW_THREADS)) }?;
        Ok(())
    }
}
