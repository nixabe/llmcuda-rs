//! Device time by stage, for a bench.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;

use super::{Qwen4Error, err};

/// Device time by stage, for a bench: events recorded between a pass's
/// stages and summed by label. A pass run without one records nothing.
pub struct Profile {
    events: Vec<<Cuda as Backend>::Event>,
    labels: Vec<&'static str>,
    used: usize,
}

impl Profile {
    /// Room for `capacity` marks; a 40-layer pass makes about 330.
    pub fn new(ctx: &Arc<CudaContext>, capacity: usize) -> Result<Self, Qwen4Error> {
        let events = (0..capacity)
            .map(|_| Cuda::new_event(ctx, llmcuda_backend::EventKind::Timing).map_err(err))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            events,
            labels: vec![""; capacity],
            used: 0,
        })
    }

    /// Forget the marks so far.
    pub fn clear(&mut self) {
        self.used = 0;
    }

    pub(super) fn mark(
        &mut self,
        stream: &Arc<CudaStream>,
        label: &'static str,
    ) -> Result<(), Qwen4Error> {
        let Some(event) = self.events.get(self.used) else {
            return Err(err("the profile is out of events"));
        };
        Cuda::record_event(event, stream).map_err(err)?;
        self.labels[self.used] = label;
        self.used += 1;
        Ok(())
    }

    /// Milliseconds by label, in first-seen order: each span between two
    /// marks belongs to the later mark's label. Waits for the last mark.
    pub fn totals(&self) -> Result<Vec<(&'static str, f32)>, Qwen4Error> {
        let mut out: Vec<(&'static str, f32)> = Vec::new();
        if self.used < 2 {
            return Ok(out);
        }
        Cuda::synchronize_event(&self.events[self.used - 1]).map_err(err)?;
        for i in 1..self.used {
            let ms = Cuda::elapsed_ms(&self.events[i - 1], &self.events[i]).map_err(err)?;
            let label = self.labels[i];
            match out.iter_mut().find(|(l, _)| *l == label) {
                Some(entry) => entry.1 += ms,
                None => out.push((label, ms)),
            }
        }
        Ok(out)
    }
}
