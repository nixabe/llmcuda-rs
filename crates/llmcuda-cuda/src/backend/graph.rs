//! Launches captured as a graph.

use cudarc::driver::{CudaGraph, DriverError, sys};
use llmcuda_backend::{CaptureScope, GraphCapture};

use super::driver::Cuda;

impl GraphCapture for Cuda {
    type Graph = CudaGraph;

    fn begin_capture(stream: &Self::Stream, scope: CaptureScope) -> Result<(), DriverError> {
        use sys::CUstreamCaptureMode as M;
        let mode = match scope {
            CaptureScope::Global => M::CU_STREAM_CAPTURE_MODE_GLOBAL,
            CaptureScope::ThreadLocal => M::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            CaptureScope::Relaxed => M::CU_STREAM_CAPTURE_MODE_RELAXED,
        };
        stream.begin_capture(mode)
    }

    fn end_capture(stream: &Self::Stream) -> Result<Option<CudaGraph>, DriverError> {
        // The one instantiate flag the driver accepts without a stream
        // parameter. It concerns memory nodes a graph owns; a captured
        // stream of launches owns none, so it is inert. `UPLOAD` and
        // `USE_NODE_PRIORITY` were both tried and both return
        // `CUDA_ERROR_INVALID_VALUE` through `cuGraphInstantiateWithFlags`.
        stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        )
    }

    fn prepare_graph(graph: &CudaGraph) -> Result<(), DriverError> {
        graph.upload()
    }

    fn launch_graph(graph: &CudaGraph) -> Result<(), DriverError> {
        graph.launch()
    }
}
