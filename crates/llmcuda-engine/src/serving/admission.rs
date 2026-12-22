//! What every runtime checks of a request before admitting it.

use llmcuda_sched::request::NewRequest;

use crate::serving::runtime::RuntimeError;

/// Refuse a prompt that is not the length the request declares, or holds a
/// token outside the vocabulary.
pub(crate) fn check_prompt(
    req: &NewRequest,
    prompt: &[i32],
    vocab: u32,
) -> Result<(), RuntimeError> {
    if prompt.len() != req.prompt_tokens as usize {
        return Err(RuntimeError::PromptLength {
            declared: req.prompt_tokens,
            actual: prompt.len(),
        });
    }
    match prompt
        .iter()
        .find(|&&token| token < 0 || token as u32 >= vocab)
    {
        Some(&token) => Err(RuntimeError::TokenOutOfRange { token, vocab }),
        None => Ok(()),
    }
}
