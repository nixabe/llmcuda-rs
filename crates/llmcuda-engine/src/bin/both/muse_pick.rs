//! What a Muse-Glimmer step costs whose token is picked on the host, as a
//! sampled or constrained one is.

use std::sync::Arc;
use std::time::Instant;

use llmcuda_backend::Backend;
use llmcuda_engine::sampling::{SamplingParams, TokenPicker};
use llmcuda_gguf::GgufFile;
use tracing::info;

use super::bench_muse::Result;
use super::on::muse_glimmer::{HostRow, MuseModel, MusePass, MuseState};
use super::on::{Device, Stream};
use super::tool_call::Call;

/// Where a step's token is picked, and from what memory. The grammar is that
/// of a call in Qwen's XML ([`Call`]): this model writes its own calls in
/// ATEM, which no grammar here constrains, so those two say what a mask over
/// its vocabulary costs and not what its tool calls do.
const WAYS: [&str; 5] = [
    "on the card",
    "sampled from ordinary memory",
    "sampled from page-locked",
    "constrained (synthetic Qwen XML call) from ordinary",
    "constrained (synthetic Qwen XML call) from page-locked",
];

/// The token ids in `text`, between spaces. Refused where there are none, for
/// there would be no logits to pick the first token from, and where one is not
/// of the `vocab` tokens of the model, whose embedding a kernel reads without
/// asking.
pub fn prompt(text: &str, vocab: usize) -> Result<Vec<u32>> {
    let ids = text.split_whitespace().map(str::parse);
    let ids: Vec<u32> = ids.collect::<std::result::Result<_, _>>()?;
    if ids.is_empty() {
        return Err("a prompt without a token".into());
    }
    match ids.iter().find(|&&id| id as usize >= vocab) {
        Some(id) => Err(format!("token {id}, and the model has {vocab}").into()),
        None => Ok(ids),
    }
}

/// Milliseconds of a step of one row until its token is there, picked each
/// of the [`WAYS`] in turns, there and back, over `tokens` steps after
/// `prompt`: the medians of each third of them. The copy of the row and the
/// serving runtime's own [`TokenPicker::pick`] over all of it are in the
/// time. Whatever is picked, the next step reads the likeliest token, so
/// every way has the same text.
pub fn steps(
    stream: &Arc<Stream>,
    model: &MuseModel,
    pass: &mut MusePass,
    file: &GgufFile,
    prompt: &[u32],
    tokens: usize,
) -> Result<()> {
    let call = Call::new(file)?;
    // A top-p and no top-k goes over the row several times.
    let sampling = SamplingParams {
        temperature: 1.0,
        top_p: 0.95,
        seed: 7,
        ..SamplingParams::GREEDY
    };
    let mut state = MuseState::new(stream, model, prompt.len() + tokens + 1)?;
    for (i, piece) in prompt.chunks(pass.width()).enumerate() {
        let last = (i + 1) * pass.width() >= prompt.len();
        pass.prefill(stream, model, &mut state, piece, last, None)?;
    }
    let mut sampled = TokenPicker::new(sampling, None);
    let mut times = [const { Vec::new() }; WAYS.len()];
    let mut locked = HostRow::new(stream, model.vocab())?;
    let mut ordinary = vec![0.0; model.vocab()];
    let mut scratch = Vec::with_capacity(model.vocab());
    let mut token = pass.greedy(stream, model, 1)?[0] as u32;
    for i in 0..tokens {
        let (round, turn) = (i / WAYS.len(), i % WAYS.len());
        let way = match round % 2 {
            0 => turn,
            _ => WAYS.len() - 1 - turn,
        };
        let mut constrained = call.picker()?;
        Device::synchronize(stream)?;
        let started = Instant::now();
        pass.decode(stream, model, &mut [&mut state], &[token])?;
        if way == 0 {
            token = pass.greedy(stream, model, 1)?[0] as u32;
        } else {
            let logits = match way % 2 {
                0 => locked.read(stream, pass, 0)?,
                _ => {
                    Device::copy_to_host(stream, pass.logits(), 0, &mut ordinary)?;
                    &mut ordinary[..]
                }
            };
            let picker = if way < 3 {
                &mut sampled
            } else {
                &mut constrained
            };
            std::hint::black_box(picker.pick(logits, &mut scratch));
        }
        times[way].push(started.elapsed().as_secs_f64() * 1e3);
        if way != 0 {
            token = pass.greedy(stream, model, 1)?[0] as u32;
        }
    }
    for (way, times) in WAYS.iter().zip(times) {
        let median = |third: &[f64]| {
            let mut third = third.to_vec();
            third.sort_by(f64::total_cmp);
            format!("{:.3}", third.get(third.len() / 2).unwrap_or(&f64::NAN))
        };
        let thirds: Vec<_> = (times.chunks(times.len().div_ceil(3).max(1)))
            .map(median)
            .collect();
        info!("a step {} ms, its token {way}", thirds.join(" "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::prompt;

    #[test]
    fn a_prompt_is_of_the_models_tokens_and_not_empty() {
        assert_eq!(prompt(" 3 0\n9\t", 10).unwrap(), [3, 0, 9]);
        for text in ["", " \n", "3 10", "4294967295", "4294967296", "-1", "3,4"] {
            assert!(prompt(text, 10).is_err(), "{text:?}");
        }
    }
}
