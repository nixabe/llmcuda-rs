use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use tower::ServiceExt as _;

use super::super::vision::tests::{gray, looking};
use super::super::{AppState, router};
pub(crate) use super::space::tests::Scratch;
use super::*;

const OPENAI: Dialect = Dialect::OpenAi;

fn named(kind: Kind, source: Source) -> EncodedImage {
    EncodedImage::named(Named { kind, source })
}

fn url(kind: Kind, url: &str) -> EncodedImage {
    named(kind, Source::Url(url.to_owned()))
}

fn media(scratch: &Scratch, fetcher: Option<Fetcher>) -> Arc<Media> {
    Arc::new(Media::under(&scratch.0, 1 << 20, fetcher))
}

/// Brings in `image` alone.
async fn bring(
    media: &Arc<Media>,
    vision: &VisionServing,
    image: EncodedImage,
) -> Result<EncodedImage, String> {
    let mut images = [image];
    let brought = media.bring(Some(vision), OPENAI, &mut images).await;
    brought.map_err(|why| why.message().to_owned())?;
    let [image] = images;
    Ok(image)
}

/// A server of one PNG and of bytes that pass for a clip, on loopback.
async fn server(png: Vec<u8>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = listener.expect("a port");
    let address = listener.local_addr().expect("an address");
    let app = axum::Router::new()
        .route("/a.png", axum::routing::get(|| async { png }))
        .route("/a.mp4", axum::routing::get(|| async { vec![9u8; 5000] }))
        .route("/none.mp4", axum::routing::get(|| async { "" }));
    tokio::spawn(async move { axum::serve(listener, app).await });
    format!("http://{address}")
}

#[tokio::test]
async fn urls_are_fetched_only_when_asked_to() {
    let scratch = Scratch::new();
    let there = server(gray(96, 64).file().to_vec()).await;
    let vision = looking(true);
    let off = media(&scratch, None);
    for kind in [Kind::Image, Kind::Video] {
        let image = url(kind, &format!("{there}/a.png"));
        let refused = bring(&off, &vision, image).await.expect_err("off");
        assert!(refused.contains("--media-urls"), "{refused}");
        assert!(refused.contains("/v1/files"), "{refused}");
    }
    // On, but this host is not the public internet.
    let on = media(&scratch, Some(Fetcher::new()));
    let image = url(Kind::Image, &format!("{there}/a.png"));
    let refused = bring(&on, &vision, image).await.expect_err("inside");
    assert!(refused.contains("image 0: "), "{refused}");
    assert!(refused.contains("public internet"), "{refused}");

    let on = media(&scratch, Some(Fetcher::allowing(|_| true)));
    let image = url(Kind::Image, &format!("{there}/a.png"));
    let image = bring(&on, &vision, image).await.expect("fetched");
    assert_eq!((image.width, image.height), (96, 64));
    assert!(image.named.is_none() && !image.is_video());
    let clip = url(Kind::Video, &format!("{there}/a.mp4"));
    let clip = bring(&on, &vision, clip).await.expect("fetched");
    let file = clip.video.as_ref().expect("a clip").file();
    let path = file.path().to_owned();
    assert_eq!(std::fs::read(&path).expect("staged"), vec![9; 5000]);
    drop(clip);
    assert!(!path.exists(), "gone with its request");
    let empty = url(Kind::Video, &format!("{there}/none.mp4"));
    assert!(bring(&on, &vision, empty).await.is_err());
}

#[tokio::test]
async fn nothing_is_brought_in_for_a_request_that_is_refused() {
    let scratch = Scratch::new();
    let media = media(&scratch, Some(Fetcher::allowing(|_| panic!("it asked"))));
    let clip = || url(Kind::Video, "http://127.0.0.1:1/a.mp4");
    let refused = media.bring(None, OPENAI, &mut [clip()]).await;
    let refused = refused.expect_err("no projector");
    assert!(refused.message().contains("--mmproj"), "{refused:?}");
    let refused = bring(&media, &looking(false), clip()).await;
    let refused = refused.expect_err("images only");
    assert!(refused.contains("takes images"), "{refused}");
}

#[tokio::test]
async fn a_clip_sent_inline_becomes_a_file_and_the_rest_stays() {
    let scratch = Scratch::new();
    let media = media(&scratch, None);
    let clip = named(Kind::Video, Source::Clip(Arc::from([1, 2, 3])));
    let mut images = [gray(32, 32), clip];
    let vision = looking(true);
    for _ in 0..2 {
        // The second time there is nothing left to bring in.
        let brought = media.bring(Some(&vision), OPENAI, &mut images).await;
        brought.expect("brought in");
        assert!(images.iter().all(|image| image.named.is_none()));
    }
    let file = images[1].video.as_ref().expect("a clip").file();
    assert_eq!(std::fs::read(file.path()).expect("staged"), [1, 2, 3]);
}

/// A state that takes images and video and stages under `scratch`.
fn state(scratch: &Scratch, disk: u64) -> AppState {
    let mut state = super::super::tests::state();
    state.vision = Some(Arc::new(looking(true)));
    state.media = Arc::new(Media::under(&scratch.0, disk, None));
    state
}

async fn send(state: &AppState, request: Request<Body>) -> (StatusCode, Value) {
    let response = router(state.clone()).oneshot(request).await;
    let response = response.expect("answers");
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await;
    let body = serde_json::from_slice(&body.expect("a body")).expect("JSON");
    (status, body)
}

async fn ask(state: &AppState, method: &str, path: &str) -> (StatusCode, Value) {
    let request = Request::builder().method(method).uri(path);
    send(state, request.body(Body::empty()).expect("a request")).await
}

/// A form of `fields`: name, file name, content.
fn form(fields: &[(&str, Option<&str>, &[u8])]) -> Request<Body> {
    let mut body = Vec::new();
    for (name, file, content) in fields {
        let file = file.map_or(String::new(), |file| format!("; filename=\"{file}\""));
        let head =
            format!("--xyz\r\nContent-Disposition: form-data; name=\"{name}\"{file}\r\n\r\n");
        body.extend_from_slice(head.as_bytes());
        body.extend_from_slice(content);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--xyz--\r\n");
    Request::post("/v1/files")
        .header("content-type", "multipart/form-data; boundary=xyz")
        .header("content-length", body.len())
        .body(Body::from(body))
        .expect("a request")
}

fn upload(name: &str, content: &[u8]) -> Request<Body> {
    form(&[
        ("purpose", None, b"user_data"),
        ("file", Some(name), content),
    ])
}

#[tokio::test]
async fn an_uploaded_image_is_kept_listed_named_and_deleted() {
    let scratch = Scratch::new();
    let state = state(&scratch, 1 << 20);
    let mut ids = Vec::new();
    for (name, width) in [("a.png", 32), ("b.png", 64), ("c.png", 96)] {
        let content = gray(width, 32).file().to_vec();
        let (status, file) = send(&state, upload(name, &content)).await;
        assert_eq!(status, StatusCode::OK, "{file}");
        assert_eq!(file["object"], "file");
        assert_eq!(file["filename"], name);
        assert_eq!(file["bytes"], content.len());
        assert_eq!(file["purpose"], "user_data");
        assert_eq!(file["status"], "uploaded");
        assert!(file["created_at"].as_u64().is_some_and(|at| at > 0));
        let id = file["id"].as_str().expect("an id").to_owned();
        let (status, again) = ask(&state, "GET", &format!("/v1/files/{id}")).await;
        assert_eq!((status, again), (StatusCode::OK, file));
        ids.push(id);
    }

    // The newest first, as OpenAI lists them, in pages.
    let listed = async |query: &str| {
        let (status, page) = ask(&state, "GET", &format!("/v1/files{query}")).await;
        assert_eq!(status, StatusCode::OK, "{page}");
        let ids = page["data"].as_array().expect("files").iter();
        let ids: Vec<String> = ids
            .map(|file| file["id"].as_str().unwrap().to_owned())
            .collect();
        (ids, page["has_more"] == json!(true))
    };
    let (a, b, c) = (ids[0].clone(), ids[1].clone(), ids[2].clone());
    let newest_first = vec![c.clone(), b.clone(), a.clone()];
    assert_eq!(listed("").await, (newest_first, false));
    assert_eq!(listed("?limit=2").await, (vec![c.clone(), b.clone()], true));
    let rest = listed(&format!("?limit=2&after={b}")).await;
    assert_eq!(rest, (vec![a.clone()], false));
    let ascending = listed(&format!("?order=asc&after={a}")).await;
    assert_eq!(ascending, (vec![b.clone(), c], false));
    assert_eq!(listed("?purpose=vision").await, (vec![], false));
    for bad in ["?limit=0", "?order=up", "?after=file-image-x", "?limit=x"] {
        let (status, body) = ask(&state, "GET", &format!("/v1/files{bad}")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}: {body}");
    }

    // Named in a request, and kept for it when it is deleted meanwhile.
    let vision = looking(true);
    let of = |id: &str, kind| named(kind, Source::File(id.to_owned()));
    let image = bring(&state.media, &vision, of(&b, Kind::Image)).await;
    let image = image.expect("it is there");
    assert_eq!((image.width, image.height), (64, 32));
    let refused = bring(&state.media, &vision, of(&b, Kind::Video)).await;
    let refused = refused.expect_err("no video");
    assert!(refused.contains("is of an image"), "{refused}");
    let held = state.media.files.open(&b, Kind::Image).expect("there");
    let path = format!("/v1/files/{b}");
    let (status, gone) = ask(&state, "DELETE", &path).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(gone, json!({"id": b, "object": "file", "deleted": true}));
    assert!(held.path().exists());
    let on_disk = held.path().to_owned();
    drop(held);
    assert!(!on_disk.exists());
    for method in ["GET", "DELETE"] {
        let (status, body) = ask(&state, method, &path).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(body["error"]["message"].is_string(), "{body}");
    }
    let refused = bring(&state.media, &vision, of(&b, Kind::Image)).await;
    assert!(refused.expect_err("deleted").contains("no file"));
}

#[tokio::test]
async fn an_upload_that_no_request_could_use_is_refused() {
    let scratch = Scratch::new();
    let content = gray(32, 32).file().to_vec();
    let small = state(&scratch, 1 << 20);
    let file = ("file", Some("a.png"), &content[..]);
    let user_data = ("purpose", None, &b"user_data"[..]);
    for (request, why) in [
        (form(&[file]), "purpose"),
        (form(&[user_data]), "`file`"),
        (form(&[("purpose", None, b"batch"), file]), "`batch`"),
        (form(&[user_data, file, file]), "one `file`"),
        (upload("empty.png", b""), "empty"),
        // Whatever it is called.
        (upload("a.mp4", b"%PDF-1.7 and so on"), "neither"),
        (
            Request::post("/v1/files")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .expect("a request"),
            "boundary",
        ),
    ] {
        let (status, body) = send(&small, request).await;
        let said = body["error"]["message"].as_str().expect("a message");
        assert_eq!(status, StatusCode::BAD_REQUEST, "{said}");
        assert!(said.contains(why), "{why}: {said}");
    }
    let (_, listed) = ask(&small, "GET", "/v1/files").await;
    assert_eq!(listed["data"], json!([]));
    assert!(small.media.space.has_room_for(1 << 20), "nothing stayed");

    // A space of one block takes one small file.
    let tiny = state(&scratch, 4096);
    let (status, _) = send(&tiny, upload("a.png", &content)).await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = send(&tiny, upload("b.png", &content)).await;
    let said = body["error"]["message"].as_str().expect("a message");
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(said.contains("--media-disk"), "{said}");

    let mut blind = state(&scratch, 1 << 20);
    blind.vision = None;
    let (status, body) = send(&blind, upload("a.png", &content)).await;
    let said = body["error"]["message"].as_str().expect("a message");
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(said.contains("--mmproj"), "{said}");
}

#[tokio::test]
async fn files_are_behind_the_key_of_the_other_routes() {
    let scratch = Scratch::new();
    let mut state = state(&scratch, 1 << 20);
    state.api_key = Some(Arc::from("key"));
    for (method, path) in [
        ("GET", "/v1/files"),
        ("GET", "/v1/files/file-image-1"),
        ("DELETE", "/v1/files/file-image-1"),
        ("POST", "/v1/files"),
    ] {
        let (status, _) = ask(&state, method, path).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
    }
}

#[test]
fn a_request_has_room_for_the_largest_clip_and_a_conversation() {
    let clip = MOST_INLINE.div_ceil(3) * 4;
    assert!(BODY_LIMIT > clip + (4 << 20));
    assert!(files::UPLOAD_LIMIT as u64 > MOST_STAGED);
}
