//! A capture of what a model's sparse layer asks for.

use llmcuda_cuda::kernels::hy4::{INDEX_DIM, INDEX_HEADS, POOL, pool_key_bytes, pool_key_place};

use super::Failure;

/// What a sparse layer's indexer had in one pass of a model.
pub struct Real {
    pub queries: Vec<f32>,
    pub weights: Vec<f32>,
    pub turns: Vec<f32>,
    pools: Vec<u16>,
}

impl Real {
    /// From the four files `path` names with `{}` for each.
    pub fn read(path: &str) -> Result<Self, Failure> {
        let floats = |name: &str| -> Result<Vec<f32>, Failure> {
            let bytes = std::fs::read(path.replace("{}", name))?;
            let words = bytes.as_chunks::<4>().0.iter();
            Ok(words.map(|&b| f32::from_le_bytes(b)).collect())
        };
        let pools = std::fs::read(path.replace("{}", "pools"))?;
        let pools = pools.as_chunks::<2>().0.iter();
        Ok(Self {
            queries: floats("queries")?,
            weights: floats("weights")?,
            turns: floats("turns")?,
            pools: pools.map(|&b| u16::from_le_bytes(b)).collect(),
        })
    }

    /// The first `rows` rows of the queries.
    pub fn queries(&self, rows: usize) -> Result<&[f32], Failure> {
        first(&self.queries, rows * INDEX_HEADS * INDEX_DIM)
    }

    /// The keys of `pools` pools as they lie on the device. Past those that
    /// were captured, one is what two of them have over the mean, over the
    /// root of two: no two alike, and with the mean and the spread of all.
    pub fn pools(&self, pools: usize) -> Vec<u16> {
        let held = self.pools.len() / INDEX_DIM;
        let of =
            |p: usize, e: usize| half::f16::from_bits(self.pools[pool_key_place(p, e)]).to_f32();
        let mean: Vec<f32> = (0..INDEX_DIM)
            .map(|e| (0..held).map(|p| of(p, e)).sum::<f32>() / held as f32)
            .collect();
        let mut keys = self.pools.clone();
        keys.resize(pool_key_bytes(pools.max(held) * POOL) / 2, 0);
        for p in held..pools {
            // A pool of the capture with one that moves on by another step in
            // every round of it.
            let (a, b) = (p % held, (p * 7_919 + p / held * 104_729) % held);
            for (e, mean) in mean.iter().enumerate() {
                let over = (of(a, e) + of(b, e) - 2.0 * mean) * std::f32::consts::FRAC_1_SQRT_2;
                keys[pool_key_place(p, e)] = half::f16::from_f32(mean + over).to_bits();
            }
        }
        keys
    }
}

/// The first `n` of a capture.
pub fn first(x: &[f32], n: usize) -> Result<&[f32], Failure> {
    x.get(..n)
        .ok_or_else(|| "the capture has fewer rows".into())
}
