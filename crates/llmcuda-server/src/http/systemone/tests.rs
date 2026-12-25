use super::*;
const IMAGE_PAD: &str = "<|image_pad|>";
const VISION_START: &str = "<|vision_start|>";
const VISION_END: &str = "<|vision_end|>";

/// A 1x1 red PNG.
const PNG_1X1: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ\
                           AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

fn images_of(request: Value) -> Result<Vec<DecodedImage>, String> {
    request_images(request.as_object().unwrap())
}

#[test]
fn images_are_data_urls_and_unserved_media_is_refused() {
    let q = json!({"q": {"type": "noul"}});
    for absent in [json!({}), json!({"images": null}), json!({"images": []})] {
        assert!(images_of(absent).unwrap().is_empty());
    }
    let one = images_of(json!({"images": [PNG_1X1]})).unwrap();
    assert_eq!((one.len(), one[0].width, one[0].height), (1, 1, 1));

    let err = |r: Value| images_of(r).expect_err("refused");
    assert!(err(json!({"images": PNG_1X1})).contains("array"));
    assert!(err(json!({"images": [PNG_1X1, 7]})).starts_with("images[1]"));
    assert!(err(json!({"images": ["https://example.com/a.png"]})).contains("does not fetch"));
    assert!(err(json!({"videos": [[1]], "questions": q})).contains("videos"));
    // `media_kwargs` changes what the reference's processor does, so it
    // is refused beside images and, as there, ignored without them.
    assert!(
        err(json!({"images": [PNG_1X1], "media_kwargs": {"max_pixels": 1}}))
            .contains("media_kwargs")
    );
    assert!(images_of(json!({"media_kwargs": {"max_pixels": 1}})).is_ok());
    assert!(images_of(json!({"images": [PNG_1X1], "media_kwargs": {}})).is_ok());
}

fn gray(width: u32, height: u32) -> DecodedImage {
    DecodedImage {
        rgb: vec![128u8; (width * height * 3) as usize],
        width,
        height,
        video: None,
    }
}

/// The layout `encode_record` gives a record with images, on the real
/// vocabulary: the media span sits between the prefix and the state,
/// every span moves by its length, and only the state gives way to a
/// short limit. SKIPS without `LLMCUDA_CLEF_MODEL`.
#[test]
fn images_sit_between_the_prefix_and_the_state() {
    let Some(path) = std::env::var_os("LLMCUDA_CLEF_MODEL") else {
        eprintln!("SKIPPED: set LLMCUDA_CLEF_MODEL to a clef GGUF");
        return;
    };
    let tok = crate::tokenizer::from_gguf(std::path::Path::new(&path)).expect("tokenizer");
    let id = |s: &str| tok.token_to_id(s).expect("vision token") as i32;
    let vision = VisionServing {
        images: llmcuda_engine::models::published_projector("qwen3vl_merger")
            .expect("a known projector")
            .into(),
        max_tokens: 1024,
        image_pad: id(IMAGE_PAD) as u32,
        wrap: None,
        row_ends: None,
        video: None,
    };
    // The processor's 64-token floor grows both: 96x96 -> 256x256, 8x8
    // merged tokens; 128x64 -> 384x192, 12x6.
    let (media_ids, placed) =
        media(&tok, Some(&vision), &[gray(96, 96), gray(128, 64)]).expect("two images expand");
    let mut want = vec![id(VISION_START)];
    want.extend([id(IMAGE_PAD); 64]);
    want.extend([id(VISION_END), id(VISION_START)]);
    want.extend([id(IMAGE_PAD); 72]);
    want.push(id(VISION_END));
    want.extend(tokens(&tok, "\n").unwrap());
    assert_eq!(media_ids, want);
    let spans: Vec<(usize, usize)> = placed
        .iter()
        .map(|i| (i.placement.start, i.placement.tokens()))
        .collect();
    assert_eq!(
        spans,
        [(1, 64), (67, 72)],
        "placements relative to the span"
    );
    assert!(
        media(&tok, None, &[gray(96, 96)]).is_err(),
        "no tower, no images"
    );

    let request = json!({
        "state": "the account is overdue",
        "questions": {"q": {"type": "choice", "criteria": {"a": "x", "b": "y"}}},
    });
    let request = request.as_object().unwrap();
    let text = encode(&tok, request, 16384, &[]).unwrap();
    let with = encode(&tok, request, 16384, &media_ids).unwrap();
    let (at, n) = (text.media_start, media_ids.len());
    assert_eq!(with.media_start, at);
    assert_eq!(with.tokens[..at], text.tokens[..at]);
    assert_eq!(with.tokens[at..at + n], media_ids[..]);
    assert_eq!(with.tokens[at + n..], text.tokens[at..]);
    for (a, b) in text.questions.iter().zip(&with.questions) {
        assert_eq!(b.span, (a.span.0 + n, a.span.1 + n));
        for ((_, sa), (_, sb)) in a.options.iter().zip(&b.options) {
            assert_eq!(*sb, (sa.0 + n, sa.1 + n));
        }
    }

    let state_len = tokens(&tok, "the account is overdue").unwrap().len();
    assert!(state_len > 1);
    let limit = with.tokens.len() - state_len + 1;
    let cut = encode(&tok, request, limit, &media_ids).unwrap();
    assert_eq!(cut.tokens.len(), limit, "one state token survives");
    assert_eq!(
        cut.tokens[at..at + n],
        media_ids[..],
        "images are never cut"
    );
    assert!(encode(&tok, request, limit - 2, &media_ids).is_err());
}

#[test]
fn json_is_compact_sorted_and_keeps_non_ascii() {
    let v = json!({"b": 1, "a": {"z": [1, 2.5, "é"], "y": null}});
    assert_eq!(
        compact_sorted(&v),
        r#"{"a":{"y":null,"z":[1,2.5,"é"]},"b":1}"#
    );
    assert_eq!(render(&json!("plain text")), "plain text");
}

#[test]
fn options_follow_the_reference_order() {
    let q = json!({"criteria": {"paid": "p", "draft": "d", "overdue": "o"}});
    let opts = question_options("s", QuestionKind::Choice, q.as_object().unwrap()).unwrap();
    let ids: Vec<&str> = opts.iter().map(|o| o.0.as_str()).collect();
    assert_eq!(ids, ["draft", "overdue", "paid"]);

    let q = json!({"criteria": {"false": "nope"}});
    let opts = question_options("n", QuestionKind::Noul, q.as_object().unwrap()).unwrap();
    assert_eq!(
        opts[0],
        (
            "true".into(),
            json!("The proposition is true or the answer is yes.")
        )
    );
    assert_eq!(opts[1], ("false".into(), json!("nope")));

    let q = json!({"criteria": ["low", null, "high"]});
    let opts = question_options("u", QuestionKind::Score, q.as_object().unwrap()).unwrap();
    assert_eq!(opts[1], ("1".into(), Value::Null));
}

#[test]
fn answers_softmax_per_question_in_prompt_order() {
    let request = json!({
        "state": "x",
        "questions": {
            "c": {"type": "choice", "criteria": {"b": null, "a": null}},
            "n": {"type": "noul"},
            "s": {"type": "score", "criteria": ["lo", "hi"]},
        }
    });
    let record = EncodedRecord {
        tokens: vec![],
        media_start: 0,
        questions: vec![
            EncodedQuestion {
                id: "c".into(),
                kind: QuestionKind::Choice,
                span: (0, 1),
                options: vec![("a".into(), (1, 2)), ("b".into(), (2, 3))],
            },
            EncodedQuestion {
                id: "n".into(),
                kind: QuestionKind::Noul,
                span: (0, 1),
                options: vec![("true".into(), (1, 2)), ("false".into(), (2, 3))],
            },
            EncodedQuestion {
                id: "s".into(),
                kind: QuestionKind::Score,
                span: (0, 1),
                options: vec![("0".into(), (1, 2)), ("1".into(), (2, 3))],
            },
        ],
    };
    let a = answers(
        request.as_object().unwrap(),
        &record,
        &[0.0, 0.0, 2.0, 0.0, 0.0, 1.0_f32.ln() + 3.0_f32.ln()],
    )
    .unwrap();
    assert_eq!(
        a["c"]["choice"], "b",
        "ties keep the request's first option"
    );
    assert_eq!(a["c"]["probabilities"]["a"], 0.5);
    assert_eq!(a["n"]["noul"], 0.8808);
    assert_eq!(a["s"]["score"], 0.75);
    assert_eq!(a["s"]["confidence"], 0.75);
    assert_eq!(a["s"]["legend"]["1"], "hi");
}
