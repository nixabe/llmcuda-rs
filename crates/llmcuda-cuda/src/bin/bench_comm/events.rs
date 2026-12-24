//! The two ways of summing over cards that `llmcuda_cuda::comm` is not: a
//! copy to the other card and an addition there, and a kernel that reads the
//! other card's memory. Both order the cards with events, which one host
//! thread may wait for only once the other has recorded them.

use std::sync::atomic::{AtomicU64, Ordering};

use cudarc::driver::{
    CudaEvent, CudaFunction, DriverError, LaunchConfig, PushKernelArg, result, sys,
};
use llmcuda_backend::{Backend, Collective, EventKind};
use llmcuda_cuda::{CommError, Cuda, Rank};

const SUM: &str = r#"
extern "C" __global__ void keep(const float* x, float* out, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        out[i] = x[i];
}
extern "C" __global__ void add(const float* first, const float* second, float* x, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        x[i] = first[i] + second[i];
}
"#;

/// Which card's memory the addition reads the other's part from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Way {
    /// Its own: the other copied it there.
    Copied,
    /// The other's.
    Read,
}

/// Events in turn: an event is recorded again only after the other rank has
/// submitted its wait for the time before.
const EVENTS: usize = 4;

/// What the two ranks know of each other.
#[derive(Default)]
pub struct Meeting {
    /// Where each keeps what the other gives it, and what it gives.
    boxes: [[AtomicU64; 2]; 2],
    events: [[AtomicU64; EVENTS]; 2],
    /// Exchanges whose event each has recorded.
    recorded: [AtomicU64; 2],
}

pub struct ByEvents {
    keep: CudaFunction,
    add: CudaFunction,
    inbox: u64,
    outbox: u64,
    events: Vec<CudaEvent>,
    done: u64,
}

impl ByEvents {
    /// A rank's half, with room for `len` floats. Its memory is not freed: a
    /// bench ends soon.
    pub fn new(rank: &Rank, meeting: &Meeting, len: usize) -> Result<Self, CommError> {
        let image = Cuda::compile(&rank.device, SUM, "sum").map_err(CommError::Compile)?;
        let module = Cuda::load(&rank.device, &image)?;
        // Not from the pool, which a peer cannot reach.
        // SAFETY: a context is current; both are written before they are read.
        let allocate = || unsafe { result::malloc_sync(4 * len) };
        let made = Self {
            keep: Cuda::kernel(&module, "keep")?,
            add: Cuda::kernel(&module, "add")?,
            inbox: allocate()?,
            outbox: allocate()?,
            events: (0..EVENTS)
                .map(|_| Cuda::new_event(&rank.device, EventKind::Marker))
                .collect::<Result<_, _>>()?,
            done: 0,
        };
        let me = rank.comm.rank();
        meeting.boxes[me][0].store(made.inbox, Ordering::Release);
        meeting.boxes[me][1].store(made.outbox, Ordering::Release);
        for (at, event) in meeting.events[me].iter().zip(&made.events) {
            at.store(event.cu_event() as u64, Ordering::Release);
        }
        Ok(made)
    }

    /// Sum `n` floats at `x` over the two ranks.
    pub fn sum(
        &mut self,
        rank: &Rank,
        meeting: &Meeting,
        way: Way,
        x: u64,
        n: usize,
    ) -> Result<(), DriverError> {
        let (me, stream) = (rank.comm.rank(), &rank.stream);
        let other = 1 - me;
        let count = n as i32;
        let grid = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(256).min(512), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        rank.device.bind_to_thread()?;
        match way {
            Way::Copied => {
                let to = meeting.boxes[other][0].load(Ordering::Acquire);
                // SAFETY: both ranges are `n` floats of live allocations, and
                // the ranks' contexts can reach each other.
                unsafe { sys::cuMemcpyDtoDAsync_v2(to, x, 4 * n, stream.cu_stream()) }.result()?;
            }
            Way::Read => {
                let mut launch = stream.launch_builder(&self.keep);
                launch.arg(&x).arg(&self.outbox).arg(&count);
                // SAFETY: `keep(x, out, n)` over `n` floats of each.
                unsafe { launch.launch(grid) }?;
            }
        }
        let slot = self.done as usize % EVENTS;
        self.events[slot].record(stream)?;
        self.done += 1;
        meeting.recorded[me].store(self.done, Ordering::Release);
        while meeting.recorded[other].load(Ordering::Acquire) < self.done {
            core::hint::spin_loop();
        }
        let event = meeting.events[other][slot].load(Ordering::Acquire) as sys::CUevent;
        // SAFETY: the other rank's event, recorded for this exchange.
        unsafe { sys::cuStreamWaitEvent(stream.cu_stream(), event, 0) }.result()?;

        let (own, others) = match way {
            Way::Copied => (x, self.inbox),
            Way::Read => (self.outbox, meeting.boxes[other][1].load(Ordering::Acquire)),
        };
        let (first, second) = if me == 0 {
            (own, others)
        } else {
            (others, own)
        };
        let mut launch = stream.launch_builder(&self.add);
        launch.arg(&first).arg(&second).arg(&x).arg(&count);
        // SAFETY: `add(first, second, x, n)`: as above, and `x` is not read
        // by the other card.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}
