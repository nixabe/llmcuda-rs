//! The model's weights from the file, onto one device or divided over
//! several.

use core::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hgemm::{HgemmKernels, LowBit};
use llmcuda_cuda::kernels::moe_low::{LowActivation, LowExperts, LowFormats};
use llmcuda_cuda::kernels::muse::MuseKernels;
use llmcuda_cuda::kernels::nemo::{
    DELTA_KEY, DELTA_STEPS, DELTA_VALUE, HEAD_DIM, INDEX_DIM, INDEX_HEADS, NemoKernels, Q_HEADS,
};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::iq_grids::{IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};
use llmcuda_kernels::iq2s_grid::IQ2S_GRID;
use llmcuda_model::{ModelConfig, NemoConfig};

use super::dims::Dims;
use super::embed::Embeddings;
use super::load::{Loader, Place, Upload};
use super::model::{Head, Layer, NemoModel};
use super::{Res, err};

/// The widths the kernels are built for.
fn check(c: &ModelConfig, nemo: &NemoConfig) -> Res<()> {
    let a = &c.attention;
    let same = [
        ("query heads", a.q_heads as usize, Q_HEADS),
        ("key heads", a.kv_heads as usize, 1),
        ("head width", a.head_dim as usize, HEAD_DIM),
        ("indexer heads", nemo.indexer_heads as usize, INDEX_HEADS),
        ("indexer width", nemo.indexer_head_dim as usize, INDEX_DIM),
        ("recurrent key width", c.gdn.head_dim as usize, DELTA_KEY),
        (
            "recurrent value width",
            nemo.value_dim as usize,
            DELTA_VALUE,
        ),
        ("convolution taps", c.gdn.conv_kernel as usize, 4),
        ("residual streams", nemo.streams as usize, 3),
        ("delta updates", NemoConfig::STEPS as usize, DELTA_STEPS),
    ];
    match same.iter().find(|(_, got, built)| got != built) {
        Some((what, got, built)) => Err(err(format!(
            "{got} {what}; the kernels are built for {built}"
        ))),
        None => Ok(()),
    }
}

/// What the file says of the model as a whole, read once for every card.
struct Whole {
    config: ModelConfig,
    nemo: NemoConfig,
    embed: Arc<Embeddings>,
}

impl Whole {
    fn read(file: &GgufFile, to: &mut impl Place) -> Res<Self> {
        const TABLE: &str = "token_embd.weight";
        let config = ModelConfig::from_gguf(file).map_err(err)?;
        let nemo: NemoConfig = *config
            .get()
            .ok_or_else(|| err("the file is not nemochonk"))?;
        check(&config, &nemo)?;
        let (n, vocab) = (config.hidden_size as usize, config.vocab_size as usize);
        let table = file.tensor(TABLE).zip(file.tensor_bytes(TABLE));
        let (info, bytes) = table.ok_or_else(|| err(format!("tensor {TABLE} missing")))?;
        let embed = Embeddings::new(info.ggml_type, vocab, n, to.table(TABLE, bytes))?;
        file.release_range(bytes);
        Ok(Self {
            config,
            nemo,
            embed: Arc::new(embed),
        })
    }
}

impl NemoModel {
    /// Read the model's weights onto the device `stream` is on.
    pub fn load(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, file: &GgufFile) -> Res<Self> {
        Self::load_with(ctx, stream, file, &mut Upload)
    }

    /// [`Self::load`], the weights put on the device by `to`.
    pub fn load_with(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        to: &mut impl Place,
    ) -> Res<Self> {
        let whole = Whole::read(file, to)?;
        let layers = 0..whole.config.num_layers as usize;
        Self::load_part(ctx, stream, file, &whole, layers, true, None, to)
    }

    /// The model over the devices of `streams`, the layers `ranges` names on
    /// each, one after another's: the head goes with the last of them, on
    /// whichever layer that ends.
    pub fn load_over(
        streams: &[Arc<CudaStream>],
        file: &GgufFile,
        ranges: &[Range<usize>],
    ) -> Res<Vec<Self>> {
        let whole = Whole::read(file, &mut Upload)?;
        let after = ranges.iter().skip(1).map(|r| r.start);
        let follow = ranges.iter().map(|r| r.end).zip(after).all(|(a, b)| a == b);
        let layers = whole.config.num_layers as usize;
        let inside = ranges.iter().all(|r| !r.is_empty() && r.end <= layers);
        if ranges.len() != streams.len() || !follow || !inside {
            return Err(err(format!(
                "layers {ranges:?} of {layers} on {} cards",
                streams.len()
            )));
        }
        let part = |i: usize| {
            let (stream, layers) = (&streams[i], ranges[i].clone());
            let last = i + 1 == ranges.len();
            let ctx = stream.context();
            Self::load_part(ctx, stream, file, &whole, layers, last, None, &mut Upload)
        };
        at_once(ranges.len(), part)
    }

    /// The model over the devices of two streams, half of every layer on each
    /// and the head with the second.
    pub fn load_halves(streams: &[Arc<CudaStream>; 2], file: &GgufFile) -> Res<Vec<Self>> {
        let whole = Whole::read(file, &mut Upload)?;
        let layers = whole.config.num_layers as usize;
        at_once(2, |i| {
            let (stream, half, last) = (&streams[i], Some(i), i == 1);
            let ctx = stream.context();
            Self::load_part(
                ctx,
                stream,
                file,
                &whole,
                0..layers,
                last,
                half,
                &mut Upload,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_part(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        whole: &Whole,
        layers: Range<usize>,
        last: bool,
        half: Option<usize>,
        to: &mut impl Place,
    ) -> Res<Self> {
        let (config, nemo) = (whole.config.clone(), whole.nemo);
        let (n, vocab) = (config.hidden_size as usize, config.vocab_size as usize);
        let mut hgemm = HgemmKernels::new(ctx).map_err(err)?;
        hgemm.enable_low_bit(ctx).map_err(err)?;
        let mut loader = Loader {
            file,
            stream,
            to,
            alone: false,
            half,
        };
        // In the file's order: a cold disk reads it front to back.
        let head = match last {
            true => Some(Head {
                output: loader.matrix("output.weight", vocab, n)?,
                read: loader.read("hc_head_read.weight", "output_norm.weight", n)?,
            }),
            false => None,
        };
        let last = match (&head, half) {
            (None, Some(_)) => Some(loader.read("hc_head_read.weight", "output_norm.weight", n)?),
            _ => None,
        };
        let first = layers.start;
        let layers = layers
            .map(|l| {
                let (attends, ffn) = (nemo.is_attention(l as u32), nemo.ffn(l as u32));
                loader.layer(&config, &nemo, l, attends, ffn)
            })
            .collect::<Res<Vec<_>>>()?;
        let formats: Vec<LowFormats> = layers
            .iter()
            .filter_map(Layer::experts)
            .map(|e| e.formats)
            .collect();
        let dims = Dims::new(&config, &nemo)?;
        let shape = if half.is_some() { dims.halved()? } else { dims }.experts;
        let activation = LowActivation::TanhReluSquared {
            limit: NemoConfig::RELU_LIMIT,
        };
        let experts = LowExperts::new(ctx, stream, shape, activation, &formats).map_err(err)?;
        let words = LowBit::codebooks(&IQ2S_GRID, &IQ2XXS_GRID, &IQ3S_GRID, &IQ3XXS_GRID);
        Ok(Self {
            nemo_kernels: NemoKernels::new(ctx).map_err(err)?,
            muse_kernels: MuseKernels::new(ctx).map_err(err)?,
            hgemm,
            experts,
            codebooks: Cuda::upload(stream, &words).map_err(err)?,
            config,
            nemo,
            embed: Arc::clone(&whole.embed),
            first,
            layers,
            head,
            last,
            half,
        })
    }
}

/// `part` of each of `count` devices, all at once: packing a layer keeps one
/// core busy, and a disk serves several readers no slower than one.
fn at_once(count: usize, part: impl Fn(usize) -> Res<NemoModel> + Sync) -> Res<Vec<NemoModel>> {
    std::thread::scope(|threads| {
        let part = &part;
        let others = (1..count).map(|i| threads.spawn(move || part(i)));
        let others: Vec<_> = others.collect();
        let mut parts = vec![part(0)];
        for other in others {
            parts.push(other.join().expect("a loader does not panic"));
        }
        parts.into_iter().collect()
    })
}
