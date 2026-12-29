//! Hy4.1-flash's own chat template, as llama.cpp renders it.
//!
//! `hy_v4_prompts.json` holds request bodies and the prompt llama.cpp
//! 79513e8 makes of each (`oaicompat_chat_params_parse`, what its
//! `/apply-template` runs, without the assistant prefill), its media marker
//! replaced by the three tokens it puts around an image's embeddings. The
//! template is the publisher's and is read from the model file.

use super::chat::{ChatRequest, reasoning};
use super::history::conversation;
use super::*;
use crate::http::jinja::ChatTemplate;
use crate::http::tools::OfferedTools;

#[derive(Deserialize)]
struct Case {
    name: String,
    body: Value,
    prompt: String,
}

#[test]
fn the_models_template_renders_as_in_llama_cpp() {
    let path = std::env::var_os("LLMCUDA_HY4_MODEL").map_or_else(
        || {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/Hy4.1-flash-GGUF/Hy4.1-flash-IQ3_S-00001-of-00002.gguf")
        },
        std::path::PathBuf::from,
    );
    if !path.exists() {
        eprintln!("SKIPPED: no Hy4.1-flash model at {}", path.display());
        return;
    }
    let source = crate::tokenizer::chat_template_from_gguf(&path)
        .expect("the file reads")
        .expect("the model carries a chat template");
    let template = ChatTemplate::compile(source).expect("the template compiles");
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("hy_v4_prompts.json")).expect("the fixture parses");
    assert_eq!(cases.len(), 30);
    for case in cases {
        let request: ChatRequest = serde_json::from_value(case.body).expect("a request");
        let (thinking, effort) = reasoning(
            request.chat_template_kwargs.as_ref(),
            request.reasoning_effort,
            true,
        );
        let mut conversation = conversation(request.messages).expect("a conversation");
        let tools = request.tools.unwrap_or_default();
        conversation.tools = OfferedTools::from_openai(&tools)
            .expect("tools")
            .definitions;
        let prompt = template.render_at(&conversation, thinking, effort.as_deref());
        assert_eq!(prompt.expect("renders"), case.prompt, "{}", case.name);
    }
}
