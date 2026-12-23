//! Time by stage.

use std::sync::Arc;

use llmcuda_backend::{Backend, EventKind};

use super::super::device::{Device, Stream};
use super::error::Res;

/// Device time per stage, from CUDA events recorded at the stage
/// boundaries and read back once the pass has finished.
///
/// Events rather than a synchronized host clock: synchronizing at every
/// boundary measured ~115 us a stage of its own, which at a decode step's
/// ~440 stages was more than twice the step.
pub(super) struct Profile {
    events: Vec<<Device as Backend>::Event>,
    /// The stage each recorded event closes; `None` opens a pass.
    closes: Vec<Option<&'static str>>,
    pub(super) stages: Vec<(&'static str, f64)>,
}

impl Profile {
    pub(super) fn start() -> Self {
        Self {
            events: Vec::new(),
            closes: Vec::new(),
            stages: Vec::new(),
        }
    }

    fn record(&mut self, stream: &Arc<Stream>, closes: Option<&'static str>) -> Res {
        let at = self.closes.len();
        if at == self.events.len() {
            self.events.push(Device::new_event(
                Device::stream_device(stream),
                EventKind::Timing,
            )?);
        }
        Device::record_event(&self.events[at], stream)?;
        self.closes.push(closes);
        Ok(())
    }

    /// Open a pass: what ran since the last mark was not a stage of it.
    pub(super) fn restart(&mut self, stream: &Arc<Stream>) -> Res {
        self.resolve()?;
        self.record(stream, None)
    }

    /// Close the stage that just ran.
    pub(super) fn mark(&mut self, stream: &Arc<Stream>, stage: &'static str) -> Res {
        self.record(stream, Some(stage))
    }

    /// Wait for the recorded events and add their intervals to the stages.
    pub(super) fn resolve(&mut self) -> Res {
        if let Some(last) = self.closes.len().checked_sub(1) {
            Device::synchronize_event(&self.events[last])?;
        }
        for at in 1..self.closes.len() {
            let Some(stage) = self.closes[at] else {
                continue;
            };
            let dt = f64::from(Device::elapsed_ms(&self.events[at - 1], &self.events[at])?) * 1e-3;
            match self.stages.iter_mut().find(|(name, _)| *name == stage) {
                Some((_, total)) => *total += dt,
                None => self.stages.push((stage, dt)),
            }
        }
        self.closes.clear();
        Ok(())
    }
}
