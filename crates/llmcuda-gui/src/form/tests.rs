use gpui::TestAppContext;

use super::*;

/// A model file as the form would have read it.
fn model(architecture: &str, mtp: bool) -> ModelFile {
    ModelFile {
        path: PathBuf::from("model.gguf"),
        size: 0,
        name: None,
        architecture: Some(architecture.to_owned()),
        role: Role::Model { supported: true },
        details: String::new(),
        mtp,
    }
}

/// A profile set up for one model keeps its settings when the form is
/// pointed at another, and the launch leaves out what that one refuses.
#[gpui::test]
fn what_a_model_refuses_stays_off_the_command_line(cx: &mut TestAppContext) {
    let mut settings = Settings::default();
    settings.launch.backend = Backend::Hip;
    for (id, value) in [
        ("engram", "device"),
        ("host_expert_layers", "10"),
        ("host_expert_cache", "64"),
        ("cache_type_k", "q8_0"),
        ("spec_type", "draft-mtp"),
        ("spec_draft_n_max", "5"),
        ("port", "8189"),
    ] {
        settings
            .launch
            .values
            .insert(id.to_owned(), value.to_owned());
    }
    settings
        .launch
        .flags
        .insert("host_embeddings".to_owned(), true);
    let window = cx.add_window(|_, cx| LaunchForm::new(&settings, cx));
    let args_for = |cx: &mut TestAppContext, file: Option<ModelFile>| {
        window
            .update(cx, |form, _, cx| {
                let path = PathBuf::from("model.gguf");
                form.described.insert("model".to_owned(), (path, file));
                form.command_line(cx).0.join(" ")
            })
            .expect("the window is open")
    };

    // Not read yet: everything as set.
    let unknown = args_for(cx, None);
    for flag in [
        "--engram device",
        "--host-embeddings",
        "--spec-type draft-mtp",
    ] {
        assert!(unknown.contains(flag), "{flag} in `{unknown}`");
    }

    // qwen4exp on the HIP build: its own settings, its MTP block's
    // drafting, and nothing of Inkling's.
    let qwen4 = args_for(cx, Some(model("qwen4exp", true)));
    for flag in [
        "--engram device",
        "--host-expert-layers 10",
        "--host-expert-cache 64",
        "--cache-type-k q8_0",
        "--spec-type draft-mtp",
        "--spec-draft-n-max 5",
        "--port 8189",
    ] {
        assert!(qwen4.contains(flag), "{flag} in `{qwen4}`");
    }
    assert!(!qwen4.contains("--host-embeddings"), "in `{qwen4}`");
    // A file of it without the block: no decoder.
    let bare = args_for(cx, Some(model("qwen4exp", false)));
    for flag in ["--spec-type", "--spec-draft-n-max"] {
        assert!(!bare.contains(flag), "{flag} in `{bare}`");
    }

    // inkling2_loop: the reverse, and no MTP head to draft with, so its
    // decoder's settings go too.
    let inkling = args_for(cx, Some(model("inkling2_loop", false)));
    for flag in ["--host-embeddings", "--cache-type-k q8_0", "--port 8189"] {
        assert!(inkling.contains(flag), "{flag} in `{inkling}`");
    }
    for flag in [
        "--engram",
        "--host-expert-layers",
        "--host-expert-cache",
        "--spec-type",
        "--spec-draft-n-max",
    ] {
        assert!(!inkling.contains(flag), "{flag} in `{inkling}`");
    }
}
