//! The embedding table, which stays in host memory as the file has it.

use half::f16;
use llmcuda_gguf::GgmlType;
use llmcuda_kernels::quant::{
    BLOCK_Q4_K_BYTES, BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES, BlockQ4K, BlockQ6K, BlockQ8_0,
    BlockSizeError, QK_K, QK8_0, dequantize_q4_k, dequantize_q6_k, dequantize_q8_0,
};

use super::{Res, err};

/// How a row's bytes are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rows {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q6K,
    Q4K,
}

/// A table `[vocab][hidden]`.
pub(super) struct Embeddings {
    rows: Rows,
    row_bytes: usize,
    table: Box<dyn AsRef<[u8]> + Send + Sync>,
}

impl Embeddings {
    /// The table of a file's `vocab` rows of `hidden`, whose bytes are
    /// `table`'s.
    pub(super) fn new(
        ty: GgmlType,
        vocab: usize,
        hidden: usize,
        table: Box<dyn AsRef<[u8]> + Send + Sync>,
    ) -> Res<Self> {
        let (rows, block, bytes) = match ty {
            GgmlType::F32 => (Rows::F32, 1, 4),
            GgmlType::F16 => (Rows::F16, 1, 2),
            GgmlType::Bf16 => (Rows::Bf16, 1, 2),
            GgmlType::Q8_0 => (Rows::Q8_0, QK8_0, BLOCK_Q8_0_BYTES),
            GgmlType::Q6K => (Rows::Q6K, QK_K, BLOCK_Q6_K_BYTES),
            GgmlType::Q4K => (Rows::Q4K, QK_K, BLOCK_Q4_K_BYTES),
            other => return Err(err(format!("an embedding table in {other:?}"))),
        };
        let row_bytes = hidden / block * bytes;
        let len = (*table).as_ref().len();
        if !hidden.is_multiple_of(block) || len != vocab * row_bytes {
            return Err(err(format!(
                "an embedding table of {len} bytes for {vocab} rows of {hidden}"
            )));
        }
        Ok(Self {
            rows,
            row_bytes,
            table,
        })
    }

    /// Append the row of `token` to `out`.
    pub(super) fn read(&self, token: u32, out: &mut Vec<f32>) {
        let table: &[u8] = (*self.table).as_ref();
        let row = &table[token as usize * self.row_bytes..][..self.row_bytes];
        match self.rows {
            Rows::F32 => out.extend(row.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b))),
            Rows::F16 => {
                let halves = row.as_chunks().0.iter();
                out.extend(halves.map(|&b| f16::from_le_bytes(b).to_f32()));
            }
            Rows::Bf16 => {
                let words = row.as_chunks().0.iter();
                out.extend(words.map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)));
            }
            Rows::Q8_0 => {
                let blocks = row.as_chunks::<BLOCK_Q8_0_BYTES>().0.iter();
                blocks.for_each(|b| out.extend(dequantize_q8_0(&whole(BlockQ8_0::from_bytes(b)))));
            }
            Rows::Q6K => {
                let blocks = row.as_chunks::<BLOCK_Q6_K_BYTES>().0.iter();
                blocks.for_each(|b| out.extend(dequantize_q6_k(&whole(BlockQ6K::from_bytes(b)))));
            }
            Rows::Q4K => {
                let blocks = row.as_chunks::<BLOCK_Q4_K_BYTES>().0.iter();
                blocks.for_each(|b| out.extend(dequantize_q4_k(&whole(BlockQ4K::from_bytes(b)))));
            }
        }
    }
}

fn whole<T>(block: Result<T, BlockSizeError>) -> T {
    block.expect("a chunk of a block's size")
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmcuda_kernels::quant::dequantize_tensor;

    #[test]
    fn a_row_is_the_files_values_in_every_format() {
        const VOCAB: usize = 5;
        const HIDDEN: usize = 512;
        // Any bits, but for the exponents: no infinity and no NaN.
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut byte = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u8 & 0x3F
        };
        for (ty, bytes) in [
            (GgmlType::F32, 4 * HIDDEN),
            (GgmlType::F16, 2 * HIDDEN),
            (GgmlType::Bf16, 2 * HIDDEN),
            (GgmlType::Q8_0, HIDDEN / 32 * 34),
            (GgmlType::Q6K, HIDDEN / 256 * 210),
            (GgmlType::Q4K, HIDDEN / 256 * 144),
        ] {
            let table: Vec<u8> = (0..VOCAB * bytes).map(|_| byte()).collect();
            let values = dequantize_tensor(ty, &table).unwrap();
            let short = Embeddings::new(ty, VOCAB + 1, HIDDEN, Box::new(table.clone()));
            assert!(short.is_err(), "{ty:?}");
            let rows = Embeddings::new(ty, VOCAB, HIDDEN, Box::new(table)).unwrap();
            let mut got = Vec::new();
            for token in [3, 0, 4] {
                got.clear();
                rows.read(token, &mut got);
                let want = &values[token as usize * HIDDEN..][..HIDDEN];
                assert!(got == want, "{ty:?} {token}");
            }
        }
        let other = Embeddings::new(GgmlType::Iq3S, 1, 256, Box::new(vec![0u8; 110]));
        assert!(other.is_err());
    }
}
