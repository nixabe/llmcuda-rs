//! A kernel launch being built: its arguments, then its grid.

use super::*;

/// Arguments held without allocating, for any kernel this engine has.
const INLINE_ARGS: usize = 32;

/// A HIP kernel launch being assembled.
///
/// The runtime takes a kernel's arguments as an array of pointers, one to
/// each value, and reads each at the size the code object records for that
/// parameter. The array lives in the builder; the values are the caller's,
/// borrowed for `'a`.
pub struct HipLaunch<'a> {
    stream: &'a HipStream,
    kernel: &'a HipKernel,
    args: SmallVec<[*mut c_void; INLINE_ARGS]>,
    borrows: PhantomData<&'a ()>,
}

impl<'a> HipLaunch<'a> {
    /// A launch of `kernel` on `stream`, no argument given yet.
    #[inline(always)]
    pub(super) fn new(stream: &'a HipStream, kernel: &'a HipKernel) -> Self {
        Self {
            stream,
            kernel,
            args: SmallVec::new(),
            borrows: PhantomData,
        }
    }

    /// Push a pointer to an argument's value. The runtime does not write
    /// through it; the parameter array is merely typed `void**`.
    #[inline(always)]
    fn push<V>(&mut self, value: &V) -> &mut Self {
        self.args
            .push(core::ptr::from_ref(value).cast_mut().cast::<c_void>());
        self
    }
}

impl<'a> KernelLaunch<'a, Hip> for HipLaunch<'a> {
    #[inline(always)]
    fn scalar<T: Scalar>(&mut self, value: &'a T) -> &mut Self {
        match value.scalar_ref() {
            ScalarRef::I8(v) => self.push(v),
            ScalarRef::U8(v) => self.push(v),
            ScalarRef::I16(v) => self.push(v),
            ScalarRef::U16(v) => self.push(v),
            ScalarRef::I32(v) => self.push(v),
            ScalarRef::U32(v) => self.push(v),
            ScalarRef::I64(v) => self.push(v),
            ScalarRef::U64(v) => self.push(v),
            ScalarRef::F32(v) => self.push(v),
            ScalarRef::F64(v) => self.push(v),
        }
    }

    #[inline(always)]
    fn buffer<T: Element>(&mut self, buffer: &'a HipBuffer<T>) -> &mut Self {
        self.push(&buffer.address)
    }

    #[inline(always)]
    fn buffer_mut<T: Element>(&mut self, buffer: &'a mut HipBuffer<T>) -> &mut Self {
        self.push(&buffer.address)
    }

    #[inline(always)]
    fn address(&mut self, address: &'a DeviceAddress) -> &mut Self {
        // A device pointer parameter is its 64-bit address, by value.
        self.push(address.as_raw())
    }

    #[inline(always)]
    unsafe fn launch(&mut self, dims: LaunchDims) -> Result<(), HipError> {
        if let Some(entry) = &self.kernel.unported {
            return Err(HipError::NoEntryPoint {
                entry: entry.to_string(),
                status: sys::HIP_ERROR_NOT_FOUND,
            });
        }
        let raw = self.stream.submit()?;
        let (grid, block) = (dims.grid_dim, dims.block_dim);
        // SAFETY: the caller's contract is this call's: one pointer for each
        // of the kernel's parameters, each to a live value of the
        // parameter's type.
        check("hipModuleLaunchKernel", unsafe {
            (self.stream.api().hipModuleLaunchKernel)(
                self.kernel.raw,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                dims.shared_mem_bytes,
                raw,
                self.args.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        })
    }
}

macro_rules! push_scalar {
    ($($t:ty),*) => {$(
        impl<'a, 'b: 'a> PushArg<&'b $t> for HipLaunch<'a> {
            #[inline(always)]
            fn arg(&mut self, arg: &'b $t) -> &mut Self {
                self.push(arg)
            }
        }
    )*};
}

push_scalar!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

impl<'a, 'b: 'a> PushArg<&'b DeviceAddress> for HipLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b DeviceAddress) -> &mut Self {
        self.push(arg.as_raw())
    }
}

impl<'a, 'b: 'a, T> PushArg<&'b HipBuffer<T>> for HipLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b HipBuffer<T>) -> &mut Self {
        self.push(&arg.address)
    }
}

impl<'a, 'b: 'a, T> PushArg<&'b mut HipBuffer<T>> for HipLaunch<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut HipBuffer<T>) -> &mut Self {
        self.push(&arg.address)
    }
}
