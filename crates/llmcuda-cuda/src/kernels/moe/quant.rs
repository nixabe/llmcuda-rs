//! Expert weight formats and their device layout.

use super::*;

/// Storage format of one expert weight stack.
///
/// The real `Qwen3.6-35B-A3B-UD-Q6_K_XL` file is **mixed**: `ffn_gate_exps`
/// and `ffn_up_exps` are Q6_K, but `ffn_down_exps` is Q8_0 (verified against
/// the file's tensor directory, not assumed). A kernel that hard-coded Q6_K
/// would read the down projection as garbage, so the format travels with the
/// pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertQuant {
    /// 256 elements per superblock: 210 bytes in the file, 224 on the device.
    Q6K,
    /// 32 elements per 34-byte block.
    Q8_0,
    /// 32 elements per 18-byte block, codes centred by -8.
    ///
    /// This and the two below are **community-quant formats**: no shipped file
    /// stores an expert stack in them, and none has an int8 tensor-core body,
    /// so they take the four `*_community` kernels at every token count. See
    /// `dequant_tile_community` in the kernel source for why that is a
    /// separate path rather than three more arms of the tuned one.
    Q4_0,
    /// 256 elements per 144-byte superblock, affine (`d*sc*q - dmin*m`).
    Q4K,
    /// 256 elements per 176-byte superblock, affine, with a fifth bit plane.
    Q5K,
    /// 256 elements per 136-byte superblock: 4-bit indices into a fixed
    /// non-linear table, a 6-bit multiplier per 32 elements. Community, as
    /// the three above: unsloth's `UD-Q4_K_M` of Qwen4-35B-A3B stores eight
    /// layers' gate and up stacks in it.
    Iq4Xs,
}

impl ExpertQuant {
    /// The integer the kernel switches on.
    pub(super) const fn code(self) -> i32 {
        match self {
            Self::Q6K => 0,
            Self::Q8_0 => 1,
            Self::Q4_0 => 2,
            Self::Q4K => 3,
            Self::Q5K => 4,
            Self::Iq4Xs => 5,
        }
    }

    /// Index into the tuned kernels' per-format arrays.
    ///
    /// `dequant_tile_ct` takes the format as a template parameter, so each
    /// tuned family is compiled once per shipped format. Community formats
    /// have no tuned instantiation -- the caller must route them to the
    /// `*_community` kernels before reaching this.
    pub(super) fn tuned_index(self) -> usize {
        match self {
            Self::Q6K => 0,
            Self::Q8_0 => 1,
            other => unreachable!("{other:?} has no tuned entry point"),
        }
    }

    /// Whether this format is read only by the `*_community` kernels.
    ///
    /// The tuned families are instantiated at two formats and must stay at
    /// exactly two; everything else routes to the plain path.
    pub const fn is_community(self) -> bool {
        matches!(self, Self::Q4_0 | Self::Q4K | Self::Q5K | Self::Iq4Xs)
    }

    /// Elements per serialized block.
    pub const fn block_elements(self) -> usize {
        match self {
            Self::Q6K => QK_K,
            Self::Q8_0 => QK8_0,
            Self::Q4_0 => QK4_0,
            Self::Q4K | Self::Q5K | Self::Iq4Xs => QK_K,
        }
    }

    /// Bytes per block **as the file stores them**.
    ///
    /// What a GGUF tensor's length must be a multiple of. Not what the device
    /// copy is strided by — see [`Self::block_bytes`].
    pub const fn file_block_bytes(self) -> usize {
        match self {
            Self::Q6K => BLOCK_Q6_K_BYTES,
            Self::Q8_0 => BLOCK_Q8_0_BYTES,
            Self::Q4_0 => BLOCK_Q4_0_BYTES,
            Self::Q4K => BLOCK_Q4_K_BYTES,
            Self::Q5K => BLOCK_Q5_K_BYTES,
            Self::Iq4Xs => BLOCK_IQ4_XS_BYTES,
        }
    }

    /// Bytes per block **as the device holds them**.
    ///
    /// Q6_K is padded from 210 to 224 on the way in. 210 is even and nothing
    /// else: `210 * s` is 4-byte aligned only for even `s`, so every load from
    /// a superblock has to be 16 bits wide, and the grouped GEMM's staging
    /// loop -- which is a third of the kernel that is a fifth of prefill --
    /// spends four instructions per weight row moving 106 bytes. 224 is a
    /// multiple of 16, so every field of every superblock is 16-byte aligned
    /// and one `int4` load stages eight rows at a time.
    ///
    /// The 14 pad bytes are never read; they cost 6.7% more sectors and 1.2
    /// GiB of the 47 GiB card. See [`to_device_layout`].
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q6K => BLOCK_Q6_K_DEVICE_BYTES,
            Self::Q8_0 => BLOCK_Q8_0_BYTES,
            // No re-striding: 18, 144 and 176 are all even *and* their fields
            // are byte-addressed by the community prologue, which makes no
            // alignment claim. Only Q6_K's 210 needed padding, and only
            // because the staged path loads it as `int4`.
            Self::Q4_0 => BLOCK_Q4_0_BYTES,
            Self::Q4K => BLOCK_Q4_K_BYTES,
            Self::Q5K => BLOCK_Q5_K_BYTES,
            Self::Iq4Xs => BLOCK_IQ4_XS_BYTES,
        }
    }
}

/// Rewrite a GGUF expert stack into the layout the device kernels index.
///
/// Q6_K superblocks are re-strided from 210 bytes to
/// [`BLOCK_Q6_K_DEVICE_BYTES`]; the 210 payload bytes are copied unchanged and
/// the rest is left zero. Q8_0 is returned as-is. Every upload of an
/// [`ExpertQuant`] tensor must go through this, because the kernels address
/// superblocks by [`ExpertQuant::block_bytes`].
pub fn to_device_layout(quant: ExpertQuant, bytes: &[u8]) -> Cow<'_, [u8]> {
    let src_stride = quant.file_block_bytes();
    let dst_stride = quant.block_bytes();
    if src_stride == dst_stride {
        // Q8_0 is already the layout the kernels index; borrow it rather than
        // copying 285 MiB per down projection for nothing.
        return Cow::Borrowed(bytes);
    }
    let blocks = bytes.len() / src_stride;
    let mut out = vec![0u8; blocks * dst_stride];

    // Threaded, because this runs over 17.6 GiB of expert weights at load and
    // single-threaded it added 28 s to building a shape. The output is split
    // into disjoint block ranges, so no two threads touch the same byte.
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(blocks.max(1));
    let per = blocks.div_ceil(threads);
    std::thread::scope(|scope| {
        for (t, dst) in out.chunks_mut(per * dst_stride).enumerate() {
            let src = &bytes[t * per * src_stride..];
            scope.spawn(move || {
                for (b, chunk) in src
                    .chunks_exact(src_stride)
                    .take(dst.len() / dst_stride)
                    .enumerate()
                {
                    dst[b * dst_stride..b * dst_stride + src_stride].copy_from_slice(chunk);
                }
            });
        }
    });
    Cow::Owned(out)
}

/// A quantized weight stack resident on the device, with its format.
#[derive(Clone, Copy)]
pub struct QuantTensor<'a> {
    /// Raw serialized blocks, exactly as they appear in the GGUF file.
    pub bytes: &'a CudaSlice<u8>,
    /// How to unpack them.
    pub quant: ExpertQuant,
}

impl QuantTensor<'_> {
    /// Elements this buffer holds, given its format.
    pub(super) fn elements(&self) -> usize {
        self.bytes.len() / self.quant.block_bytes() * self.quant.block_elements()
    }

    pub(super) fn is_whole_blocks(&self) -> bool {
        self.bytes.len().is_multiple_of(self.quant.block_bytes())
    }
}
