//! An image encoder alone: one picture from its patches to its rows in host
//! memory, for each size asked for.
//!
//! `bench_vision <model.gguf> <mmproj.gguf> [WxH,...] [repeats] [cards]`,
//! defaults `333x207,1000x600,1920x1080`, 20 and 1. The encoder is chosen by
//! the model's architecture: `nemochonk`, whose blocks two cards may have by
//! halves, as in a tensor split, `muse-glimmer`, or the Qwen family's. Host
//! clocks, since the caller waits for the rows; the first three encodes of a
//! size are not counted. A checksum of the rows' bits is printed, so that two
//! builds can be held against each other.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_engine::models::muse_glimmer::cuda::vision::MuseVisionForward;
use llmcuda_engine::models::nemochonk::cuda::vision::NemoVision;
use llmcuda_engine::models::qwen35moe::vision::cuda::{VisionForward, load_vision_weights};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::{muse_vision, pixtral_vision, vision};
use llmcuda_model::{ModelConfig, MuseVisionConfig, PixtralConfig, VisionConfig};
use tracing::{error, info};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Patches and rows of a picture of this width and height.
type Encode<'a> = Box<dyn FnMut(u32, u32, usize) -> Result<(usize, Vec<f64>, Vec<f32>)> + 'a>;

/// Encodes before those that count.
const WARM: usize = 3;
/// Largest picture, in tokens.
const TOKENS: u32 = 1024;

/// A deterministic picture with structure at several scales.
fn picture(width: u32, height: u32) -> Vec<u8> {
    let at = |x: u32, y: u32| {
        let checker = (x / 16 + y / 16) % 2 * 90;
        [
            (x * 255 / width / 2 + checker) as u8,
            (y * 255 / height / 2 + checker) as u8,
            ((x * 7 + y * 13) % 251 / 2 + checker) as u8,
        ]
    };
    (0..height)
        .flat_map(|y| (0..width).flat_map(move |x| at(x, y)))
        .collect()
}

/// Milliseconds of each of `repeats` calls after the first few, and what the
/// last one gave.
fn timed(
    repeats: usize,
    mut run: impl FnMut() -> Result<Vec<f32>>,
) -> Result<(Vec<f64>, Vec<f32>)> {
    let (mut ms, mut rows) = (Vec::new(), Vec::new());
    for i in 0..WARM + repeats.max(1) {
        let start = Instant::now();
        rows = run()?;
        if i >= WARM {
            ms.push(1e3 * start.elapsed().as_secs_f64());
        }
    }
    Ok((ms, rows))
}

fn encoder<'a>(streams: &'a [Arc<CudaStream>], model: &Path, mmproj: &Path) -> Result<Encode<'a>> {
    let config = ModelConfig::from_gguf(&GgufFile::open(model)?)?;
    let file = GgufFile::open(mmproj)?;
    let patches = 4 * TOKENS as usize;
    let stream = &streams[0];
    let ctx = Cuda::stream_device(stream);
    match config.architecture {
        "nemochonk" => {
            let cfg = PixtralConfig::from_gguf(&file, config.hidden_size)?;
            let mut tower = NemoVision::load(streams, &file, &cfg, TOKENS as usize, false)?;
            let work = tower.own_scratch()?;
            Ok(Box::new(move |w, h, repeats| {
                let image = pixtral_vision::preprocess(&cfg, &picture(w, h), w, h, TOKENS)?;
                let (ms, rows) = timed(repeats, || Ok(tower.encode_in(&work, &image, None)?))?;
                Ok(((image.grid_w * image.grid_h) as usize, ms, rows))
            }))
        }
        _ if streams.len() > 1 => Err("this encoder is on one card".into()),
        "muse-glimmer" => {
            let cfg = MuseVisionConfig::from_gguf(&file, &config)?;
            let weights = muse_vision::MuseVisionWeights::from_gguf(&file, &cfg)?;
            let mut tower =
                MuseVisionForward::new(ctx, stream.clone(), &cfg, &weights, patches, false)?;
            Ok(Box::new(move |w, h, repeats| {
                let image = muse_vision::preprocess_image(&cfg, &picture(w, h), w, h, TOKENS)?;
                let (ms, rows) = timed(repeats, || Ok(tower.encode_to_host(&image)?))?;
                Ok((image.n_patches(), ms, rows))
            }))
        }
        _ => {
            let cfg = VisionConfig::from_gguf(&file, &config)?;
            let weights = load_vision_weights(&file, &cfg, false)?;
            let mut tower = VisionForward::new(ctx, stream.clone(), &cfg, &weights, patches)?;
            Ok(Box::new(move |w, h, repeats| {
                let image = vision::preprocess_bounded(&cfg, &picture(w, h), w, h, TOKENS);
                let (ms, rows) = timed(repeats, || Ok(tower.encode_to_host(&image)?))?;
                Ok(((image.grid_w * image.grid_h) as usize, ms, rows))
            }))
        }
    }
}

fn run(args: &[String]) -> Result<()> {
    let [model, mmproj, rest @ ..] = args else {
        return Err("bench_vision <model.gguf> <mmproj.gguf> [WxH,...] [repeats] [cards]".into());
    };
    let sizes = rest.first().map_or("333x207,1000x600,1920x1080", |s| s);
    let repeats = rest.get(1).map_or(Ok(20), |n| n.parse())?;
    let cards = rest.get(2).map_or(Ok(1), |n| n.parse())?;
    let open = |card| Ok(Cuda::default_stream(&Cuda::open(card)?));
    let streams = (0..cards).map(open).collect::<Result<Vec<_>>>()?;
    let mut encode = encoder(&streams, Path::new(model), Path::new(mmproj))?;
    for size in sizes.split(',') {
        let (w, h) = size.split_once('x').ok_or("a size is WxH")?;
        let (patches, mut ms, rows) = encode(w.parse()?, h.parse()?, repeats)?;
        ms.sort_by(f64::total_cmp);
        // FNV-1a over the rows' bits.
        let sum = rows.iter().fold(0xcbf2_9ce4_8422_2325u64, |sum, v| {
            (sum ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
        });
        info!(
            "{size:>10} {patches:>5} patches  {:>7.1} ms  ({:.1} to {:.1})  rows {sum:016x}",
            ms[ms.len() / 2],
            ms[0],
            ms[ms.len() - 1],
        );
    }
    Ok(())
}

fn main() {
    let args = llmcuda_log::init_from_args();
    if let Err(why) = run(&args) {
        error!("{why}");
        std::process::exit(1);
    }
}
