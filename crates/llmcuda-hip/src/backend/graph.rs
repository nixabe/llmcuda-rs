//! Graph capture on HIP.

use super::*;

/// A captured stream, instantiated for replay on the stream it was captured
/// from.
pub struct HipGraph {
    stream: Arc<HipStream>,
    graph: sys::RawGraph,
    exec: sys::RawGraphExec,
}

impl Drop for HipGraph {
    fn drop(&mut self) {
        let api = self.stream.api();
        // A replay still queued must not outlive what it replays.
        // SAFETY: the stream is live for as long as this holds its `Arc`;
        // both graph handles were created in `end_capture` and are
        // destroyed once.
        unsafe {
            (api.hipStreamSynchronize)(self.stream.raw);
            (api.hipGraphExecDestroy)(self.exec);
            (api.hipGraphDestroy)(self.graph);
        }
    }
}

impl GraphCapture for Hip {
    type Graph = HipGraph;

    fn begin_capture(stream: &Arc<HipStream>, scope: CaptureScope) -> Result<(), HipError> {
        let mode = match scope {
            CaptureScope::Global => sys::CAPTURE_MODE_GLOBAL,
            CaptureScope::ThreadLocal => sys::CAPTURE_MODE_THREAD_LOCAL,
            CaptureScope::Relaxed => sys::CAPTURE_MODE_RELAXED,
        };
        // The default stream is not capturable here; the runtime says so
        // itself (`hipErrorStreamCaptureUnsupported`).
        let raw = stream.submit()?;
        // SAFETY: the handle is live, or null for the default stream.
        check("hipStreamBeginCapture", unsafe {
            (stream.api().hipStreamBeginCapture)(raw, mode)
        })?;
        stream.capturing.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn end_capture(stream: &Arc<HipStream>) -> Result<Option<HipGraph>, HipError> {
        let api = stream.api();
        let raw = stream.submit()?;
        stream.capturing.store(false, Ordering::Relaxed);
        let mut graph: sys::RawGraph = core::ptr::null_mut();
        // SAFETY: the handle is live and the out-pointer is to a live
        // handle.
        check("hipStreamEndCapture", unsafe {
            (api.hipStreamEndCapture)(raw, &mut graph)
        })?;
        if graph.is_null() {
            return Ok(None);
        }
        // From here the graph is destroyed on every path that does not
        // hand it to a `HipGraph`.
        let destroy = |status: Result<(), HipError>| {
            // SAFETY: created by the capture above, destroyed once.
            unsafe { (api.hipGraphDestroy)(graph) };
            status
        };

        // A capture that recorded nothing still yields a graph, with no
        // nodes in it.
        let mut nodes = 0usize;
        // SAFETY: a null array asks for the count alone.
        let counted = check("hipGraphGetNodes", unsafe {
            (api.hipGraphGetNodes)(graph, core::ptr::null_mut(), &mut nodes)
        });
        if let Err(e) = counted {
            return destroy(Err(e)).map(|()| None);
        }
        if nodes == 0 {
            return destroy(Ok(())).map(|()| None);
        }

        let mut exec: sys::RawGraphExec = core::ptr::null_mut();
        // SAFETY: the graph is live and the out-pointer is to a live
        // handle. No instantiate flag is asked for: the one a capture of
        // launches could use, automatic upload, is `prepare_graph`.
        let instantiated = check("hipGraphInstantiateWithFlags", unsafe {
            (api.hipGraphInstantiateWithFlags)(&mut exec, graph, 0)
        });
        if let Err(e) = instantiated {
            return destroy(Err(e)).map(|()| None);
        }
        Ok(Some(HipGraph {
            stream: stream.clone(),
            graph,
            exec,
        }))
    }

    fn prepare_graph(graph: &HipGraph) -> Result<(), HipError> {
        let raw = graph.stream.submit()?;
        // SAFETY: both handles are live.
        check("hipGraphUpload", unsafe {
            (graph.stream.api().hipGraphUpload)(graph.exec, raw)
        })
    }

    #[inline(always)]
    fn launch_graph(graph: &HipGraph) -> Result<(), HipError> {
        let raw = graph.stream.submit()?;
        // SAFETY: both handles are live.
        check("hipGraphLaunch", unsafe {
            (graph.stream.api().hipGraphLaunch)(graph.exec, raw)
        })
    }
}
