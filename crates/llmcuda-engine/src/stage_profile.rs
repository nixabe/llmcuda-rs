//! Device time by stage, for a bench: what the HIP forwards mark.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::sync::Arc;

use crate::device::Device;
use crate::device::{Context, Stream};
use llmcuda_backend::Backend;

/// Device time by stage, for a bench: events recorded between a pass's
/// stages and summed by label. A pass run without one records nothing.
pub struct Profile {
    events: Vec<<Device as Backend>::Event>,
    labels: RefCell<Vec<Cow<'static, str>>>,
    used: Cell<usize>,
}

impl Profile {
    /// Room for `capacity` marks; a `qwen4exp` pass makes about 330, a
    /// `muse-glimmer` one about 750.
    pub fn new(ctx: &Arc<Context>, capacity: usize) -> Result<Self, String> {
        let events = (0..capacity)
            .map(|_| {
                Device::new_event(ctx, llmcuda_backend::EventKind::Timing)
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            events,
            labels: RefCell::new(vec![Cow::Borrowed(""); capacity]),
            used: Cell::new(0),
        })
    }

    /// Forget the marks so far.
    pub fn clear(&mut self) {
        self.used.set(0);
    }

    /// A mark at this point of `stream`'s queue. Takes the profile shared:
    /// a pass marks between launches whose buffers it still holds.
    pub(crate) fn mark(
        &self,
        stream: &Arc<Stream>,
        label: impl Into<Cow<'static, str>>,
    ) -> Result<(), String> {
        let used = self.used.get();
        let Some(event) = self.events.get(used) else {
            return Err("the profile is out of events".to_owned());
        };
        Device::record_event(event, stream).map_err(|e| e.to_string())?;
        self.labels.borrow_mut()[used] = label.into();
        self.used.set(used + 1);
        Ok(())
    }

    /// Milliseconds by label, in first-seen order: each span between two
    /// marks belongs to the later mark's label. Waits for the last mark.
    pub fn totals(&self) -> Result<Vec<(String, f32)>, String> {
        let mut out: Vec<(String, f32)> = Vec::new();
        let used = self.used.get();
        if used < 2 {
            return Ok(out);
        }
        Device::synchronize_event(&self.events[used - 1]).map_err(|e| e.to_string())?;
        let labels = self.labels.borrow();
        for i in 1..used {
            let ms = Device::elapsed_ms(&self.events[i - 1], &self.events[i])
                .map_err(|e| e.to_string())?;
            let label = &labels[i];
            match out.iter_mut().find(|(l, _)| l == label) {
                Some(entry) => entry.1 += ms,
                None => out.push((label.to_string(), ms)),
            }
        }
        Ok(out)
    }
}
