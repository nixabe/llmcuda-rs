//! The plain data the contract is stated in.

/// The element type of device memory, as a value.
///
/// A buffer's Rust element type does not always say what a kernel or a GEMM
/// reads from it — fp16 is commonly staged in a `u16` buffer — so operations
/// that care are told with one of these.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    /// IEEE binary16.
    F16,
    /// The top sixteen bits of an IEEE binary32.
    BF16,
    F32,
    F64,
}

impl DType {
    /// Bytes one element occupies.
    pub const fn size(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }
}

/// A type device memory can hold.
///
/// # Safety
///
/// The type has no padding, no invalid bit patterns — all-zero included — and
/// the same layout on the device as on the host, and [`Self::DTYPE`] names
/// it. A backend copies these as bytes and zero-fills them without asking.
pub unsafe trait Element: Copy + Send + Sync + 'static {
    /// This type as a [`DType`].
    const DTYPE: DType;
}

macro_rules! elements {
    ($($t:ty => $d:ident),* $(,)?) => {$(
        // SAFETY: a primitive number: no padding, every bit pattern valid,
        // one layout everywhere.
        unsafe impl Element for $t {
            const DTYPE: DType = DType::$d;
        }
    )*};
}

elements! {
    u8 => U8, i8 => I8, u16 => U16, i16 => I16, u32 => U32, i32 => I32,
    u64 => U64, i64 => I64, f32 => F32, f64 => F64,
    half::f16 => F16, half::bf16 => BF16,
}

/// A borrowed kernel argument passed by value.
///
/// The closed set of [`Scalar`] types, so a backend can hand each to its
/// driver as the concrete type it is.
#[derive(Debug, Clone, Copy)]
pub enum ScalarRef<'a> {
    I8(&'a i8),
    U8(&'a u8),
    I16(&'a i16),
    U16(&'a u16),
    I32(&'a i32),
    U32(&'a u32),
    I64(&'a i64),
    U64(&'a u64),
    F32(&'a f32),
    F64(&'a f64),
}

/// A value a kernel takes by value.
///
/// Fixed-width only: `usize` is not here because a kernel's parameter list is
/// an ABI, and its width should be written down where the launch is.
pub trait Scalar: Copy + 'static {
    /// This value as the variant naming its type.
    fn scalar_ref(&self) -> ScalarRef<'_>;
}

macro_rules! scalars {
    ($($t:ty => $v:ident),* $(,)?) => {$(
        impl Scalar for $t {
            #[inline(always)]
            fn scalar_ref(&self) -> ScalarRef<'_> {
                ScalarRef::$v(self)
            }
        }
    )*};
}

scalars! {
    i8 => I8, u8 => U8, i16 => I16, u16 => U16, i32 => I32, u32 => U32,
    i64 => I64, u64 => U64, f32 => F32, f64 => F64,
}

/// An address in device memory.
///
/// A number, not a handle: it owns nothing, keeps nothing alive, and is
/// meaningful only on the device whose buffer it came from, for as long as
/// that buffer lives. Offsets are in bytes.
///
/// Passed to a kernel it is a pointer parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct DeviceAddress(u64);

impl DeviceAddress {
    /// Wrap a raw device address.
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// The raw address.
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// The raw address by reference, for a driver that takes kernel
    /// arguments as pointers to their values.
    pub const fn as_raw(&self) -> &u64 {
        &self.0
    }

    /// The address `bytes` further on.
    ///
    /// # Panics
    /// If the sum does not fit the address space.
    #[must_use]
    pub const fn byte_add(self, bytes: usize) -> Self {
        match self.0.checked_add(bytes as u64) {
            Some(raw) => Self(raw),
            None => panic!("device address overflow"),
        }
    }

    /// The address of element `index` of a `T` array starting here.
    #[must_use]
    pub const fn element<T: Element>(self, index: usize) -> Self {
        match index.checked_mul(size_of::<T>()) {
            Some(bytes) => self.byte_add(bytes),
            None => panic!("device address overflow"),
        }
    }
}

/// The grid a kernel is launched over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchDims {
    /// Blocks along each axis.
    pub grid_dim: (u32, u32, u32),
    /// Threads a block along each axis.
    pub block_dim: (u32, u32, u32),
    /// Dynamic shared memory a block, in bytes.
    pub shared_mem_bytes: u32,
}

impl LaunchDims {
    /// A one-dimensional grid with no dynamic shared memory.
    pub const fn linear(blocks: u32, threads: u32) -> Self {
        Self {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// The same grid with `bytes` of dynamic shared memory a block.
    #[must_use]
    pub const fn with_shared_mem(mut self, bytes: u32) -> Self {
        self.shared_mem_bytes = bytes;
        self
    }
}

/// What a device says about itself.
///
/// The figures launches are sized from. Anything a backend cannot report is
/// `None` rather than a plausible constant.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceDescription {
    /// Ordinal the device was opened by.
    pub ordinal: usize,
    /// Product name.
    pub name: String,
    /// The architecture kernels are compiled for, in the backend's own
    /// spelling. Compared for equality across a fleet; not parsed.
    pub arch: String,
    /// Total device memory in bytes.
    pub total_memory: u64,
    /// Independent compute units — what "one block a unit" divides a grid
    /// by.
    pub compute_units: u32,
    /// Threads that execute in lockstep. Kernels that reduce across a group
    /// are written for one width; check it rather than trust it.
    pub warp_size: u32,
    /// Most shared memory one block may use, in bytes.
    pub max_shared_memory_per_block: u32,
    /// Last-level cache in bytes, where the device reports one.
    pub l2_cache_bytes: Option<u64>,
    /// Theoretical peak memory bandwidth in GB/s, where it can be derived.
    pub peak_bandwidth_gb_s: Option<f64>,
}

/// Device memory as the driver accounts it, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryInfo {
    pub free: u64,
    pub total: u64,
}

/// What an event is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    /// Carries a timestamp; two of them bound a span.
    Timing,
    /// A position in a stream and nothing else. Cheaper where the device
    /// makes the distinction.
    Marker,
}

/// Whose activity may disturb a capture in progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureScope {
    /// Any thread's potentially unsafe call invalidates the capture.
    Global,
    /// Only the capturing thread's calls are restricted. What concurrent
    /// workers capturing on their own streams need.
    ThreadLocal,
    /// No call is restricted.
    Relaxed,
}

/// One input of a GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmOperand {
    /// What the memory holds.
    pub dtype: DType,
    /// Use the stored matrix transposed.
    pub transpose: bool,
    /// Rows between the starts of consecutive stored columns.
    pub leading_dim: usize,
}

impl GemmOperand {
    /// A densely stored operand: the leading dimension is its stored row
    /// count.
    pub const fn dense(dtype: DType, transpose: bool, stored_rows: usize) -> Self {
        Self {
            dtype,
            transpose,
            leading_dim: stored_rows,
        }
    }
}

/// `C = alpha * op(A) * op(B) + beta * C`, in the BLAS convention.
///
/// Storage is column-major. `op(A)` is `m x k`, `op(B)` is `k x n`, `C` is
/// `m x n`; an operand marked `transpose` is stored with its two dimensions
/// swapped. A row-major `[rows][cols]` array is a column-major `cols x rows`
/// matrix, which is how a row-major weight becomes a left operand: stored
/// `k x m`, transposed.
///
/// Accumulation is at least fp32 whatever the operand types. The summation
/// order is the library's and may change with the shape, so results are not
/// promised bit-identical across shapes or backends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemmSpec {
    /// Rows of `op(A)` and of `C`.
    pub m: usize,
    /// Columns of `op(B)` and of `C`.
    pub n: usize,
    /// The contraction: columns of `op(A)`, rows of `op(B)`.
    pub k: usize,
    pub a: GemmOperand,
    pub b: GemmOperand,
    /// What `C` holds.
    pub c_dtype: DType,
    /// Rows between the starts of consecutive columns of `C`.
    pub c_leading_dim: usize,
    pub alpha: f32,
    /// Zero means `C` is written without being read.
    pub beta: f32,
}

/// Why a [`GemmSpec`] describes no multiplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmSpecError {
    /// A dimension is zero.
    Empty,
    /// A leading dimension is shorter than the stored rows it strides over.
    LeadingDim {
        operand: char,
        leading_dim: usize,
        stored_rows: usize,
    },
}

impl core::fmt::Display for GemmSpecError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Empty => write!(f, "a GEMM dimension is zero"),
            Self::LeadingDim {
                operand,
                leading_dim,
                stored_rows,
            } => write!(
                f,
                "leading dimension {leading_dim} of {operand} is shorter than its \
                 {stored_rows} stored rows"
            ),
        }
    }
}

impl core::error::Error for GemmSpecError {}

impl GemmSpec {
    /// `(rows, columns)` of `A` as stored.
    pub const fn a_stored(&self) -> (usize, usize) {
        if self.a.transpose {
            (self.k, self.m)
        } else {
            (self.m, self.k)
        }
    }

    /// `(rows, columns)` of `B` as stored.
    pub const fn b_stored(&self) -> (usize, usize) {
        if self.b.transpose {
            (self.n, self.k)
        } else {
            (self.k, self.n)
        }
    }

    /// Elements the `A` address must be good for.
    pub const fn a_elements(&self) -> usize {
        span(self.a.leading_dim, self.a_stored())
    }

    /// Elements the `B` address must be good for.
    pub const fn b_elements(&self) -> usize {
        span(self.b.leading_dim, self.b_stored())
    }

    /// Elements the `C` address must be good for.
    pub const fn c_elements(&self) -> usize {
        span(self.c_leading_dim, (self.m, self.n))
    }

    /// Check the dimensions agree with each other.
    pub fn validate(&self) -> Result<(), GemmSpecError> {
        if self.m == 0 || self.n == 0 || self.k == 0 {
            return Err(GemmSpecError::Empty);
        }
        for (operand, leading_dim, stored_rows) in [
            ('A', self.a.leading_dim, self.a_stored().0),
            ('B', self.b.leading_dim, self.b_stored().0),
            ('C', self.c_leading_dim, self.m),
        ] {
            if leading_dim < stored_rows {
                return Err(GemmSpecError::LeadingDim {
                    operand,
                    leading_dim,
                    stored_rows,
                });
            }
        }
        Ok(())
    }
}

/// Elements from the first of a strided column-major matrix to its last.
const fn span(leading_dim: usize, (rows, cols): (usize, usize)) -> usize {
    if rows == 0 || cols == 0 {
        0
    } else {
        leading_dim * (cols - 1) + rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> GemmSpec {
        GemmSpec {
            m: 5,
            n: 3,
            k: 4,
            a: GemmOperand::dense(DType::F16, true, 4),
            b: GemmOperand::dense(DType::F16, false, 4),
            c_dtype: DType::F32,
            c_leading_dim: 5,
            alpha: 1.0,
            beta: 0.0,
        }
    }

    #[test]
    fn a_transposed_operand_is_stored_with_its_dimensions_swapped() {
        let s = spec();
        assert_eq!(s.a_stored(), (4, 5));
        assert_eq!(s.b_stored(), (4, 3));
        assert_eq!(s.a_elements(), 20);
        assert_eq!(s.b_elements(), 12);
        assert_eq!(s.c_elements(), 15);
        assert_eq!(s.validate(), Ok(()));
    }

    #[test]
    fn a_strided_operand_needs_no_tail_after_its_last_column() {
        let mut s = spec();
        s.c_leading_dim = 8;
        // Two full strides and the five rows of the last column.
        assert_eq!(s.c_elements(), 8 * 2 + 5);
    }

    #[test]
    fn a_leading_dimension_shorter_than_the_rows_is_rejected() {
        let mut s = spec();
        s.a.leading_dim = 3;
        assert_eq!(
            s.validate(),
            Err(GemmSpecError::LeadingDim {
                operand: 'A',
                leading_dim: 3,
                stored_rows: 4,
            })
        );
        let mut s = spec();
        s.k = 0;
        assert_eq!(s.validate(), Err(GemmSpecError::Empty));
    }

    #[test]
    fn addresses_step_in_bytes_and_in_elements() {
        let base = DeviceAddress::from_raw(0x1000);
        assert_eq!(base.byte_add(256).raw(), 0x1100);
        assert_eq!(base.element::<f32>(3).raw(), 0x100c);
        assert_eq!(base.element::<half::f16>(3).raw(), 0x1006);
        assert_eq!(*base.as_raw(), 0x1000);
    }

    #[test]
    fn every_element_names_a_dtype_of_its_own_size() {
        fn check<T: Element>() {
            assert_eq!(T::DTYPE.size(), size_of::<T>());
        }
        check::<u8>();
        check::<i8>();
        check::<u16>();
        check::<i16>();
        check::<u32>();
        check::<i32>();
        check::<u64>();
        check::<i64>();
        check::<f32>();
        check::<f64>();
        check::<half::f16>();
        check::<half::bf16>();
    }
}
