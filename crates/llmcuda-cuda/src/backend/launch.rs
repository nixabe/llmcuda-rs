//! One launch and its arguments.

use cudarc::driver::{
    CudaSlice, CudaView, CudaViewMut, DeviceRepr, DriverError, LaunchArgs, LaunchConfig,
    PushKernelArg,
};
use llmcuda_backend::{
    DeviceAddress, Element, KernelLaunch, LaunchDims, PushArg, Scalar, ScalarRef,
};

use super::driver::Cuda;
use crate::comm::Joint;

/// A CUDA kernel launch being assembled: the driver wrapper's own builder,
/// fed through the contract.
pub struct CudaLaunch<'a> {
    pub(super) args: LaunchArgs<'a>,
}

impl<'a> CudaLaunch<'a> {
    /// A kernel's struct parameter, by value: `T` is laid out as the
    /// kernel's own.
    pub(crate) fn value<T: DeviceRepr>(&mut self, value: &'a T) -> &mut Self {
        self.args.arg(value);
        self
    }
}

impl<'a> KernelLaunch<'a, Cuda> for CudaLaunch<'a> {
    #[inline(always)]
    fn scalar<T: Scalar>(&mut self, value: &'a T) -> &mut Self {
        match value.scalar_ref() {
            ScalarRef::I8(v) => self.args.arg(v),
            ScalarRef::U8(v) => self.args.arg(v),
            ScalarRef::I16(v) => self.args.arg(v),
            ScalarRef::U16(v) => self.args.arg(v),
            ScalarRef::I32(v) => self.args.arg(v),
            ScalarRef::U32(v) => self.args.arg(v),
            ScalarRef::I64(v) => self.args.arg(v),
            ScalarRef::U64(v) => self.args.arg(v),
            ScalarRef::F32(v) => self.args.arg(v),
            ScalarRef::F64(v) => self.args.arg(v),
        };
        self
    }

    #[inline(always)]
    fn buffer<T: Element>(&mut self, buffer: &'a CudaSlice<T>) -> &mut Self {
        self.args.arg(buffer);
        self
    }

    #[inline(always)]
    fn buffer_mut<T: Element>(&mut self, buffer: &'a mut CudaSlice<T>) -> &mut Self {
        self.args.arg(buffer);
        self
    }

    #[inline(always)]
    fn address(&mut self, address: &'a DeviceAddress) -> &mut Self {
        // A device pointer parameter is its 64-bit address, by value.
        self.args.arg(address.as_raw());
        self
    }

    #[inline(always)]
    unsafe fn launch(&mut self, dims: LaunchDims) -> Result<(), DriverError> {
        let cfg = LaunchConfig {
            grid_dim: dims.grid_dim,
            block_dim: dims.block_dim,
            shared_mem_bytes: dims.shared_mem_bytes,
        };
        // SAFETY: the caller's contract is this call's.
        unsafe { self.args.launch(cfg) }?;
        Ok(())
    }
}

macro_rules! push_scalar {
    ($($t:ty),*) => {$(
        impl<'a, 'b: 'a> PushArg<&'b $t> for CudaLaunch<'a> {
            #[inline(always)]
            fn arg(&mut self, arg: &'b $t) -> &mut Self {
                self.args.arg(arg);
                self
            }
        }
    )*};
}

push_scalar!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

impl<'a, 'b: 'a> PushArg<&'b DeviceAddress> for CudaLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b DeviceAddress) -> &mut Self {
        self.args.arg(arg.as_raw());
        self
    }
}

impl<'a, 'b: 'a, T> PushArg<&'b CudaSlice<T>> for CudaLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b CudaSlice<T>) -> &mut Self {
        self.args.arg(arg);
        self
    }
}

impl<'a, 'b: 'a, T> PushArg<&'b mut CudaSlice<T>> for CudaLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut CudaSlice<T>) -> &mut Self {
        self.args.arg(arg);
        self
    }
}

/// The other cards, for a kernel that sums over them on its way.
impl<'a, 'b: 'a> PushArg<&'b Joint> for CudaLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b Joint) -> &mut Self {
        self.args.arg(arg);
        self
    }
}

/// A sub-range of a buffer, as the driver wrapper spells it. Not part of
/// the contract, which hands a kernel the middle of a buffer as a
/// [`DeviceAddress`]; here so a launch that already holds a view can pass
/// it.
impl<'a, 'b: 'a, 'c: 'b, T> PushArg<&'b CudaView<'c, T>> for CudaLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b CudaView<'c, T>) -> &mut Self {
        self.args.arg(arg);
        self
    }
}

impl<'a, 'b: 'a, 'c: 'b, T> PushArg<&'b mut CudaViewMut<'c, T>> for CudaLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut CudaViewMut<'c, T>) -> &mut Self {
        self.args.arg(arg);
        self
    }
}
