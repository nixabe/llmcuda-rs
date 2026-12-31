use super::*;

fn projector(kind: &str) -> Arc<dyn ImageInput> {
    llmcuda_engine::models::published_projector(kind)
        .expect("a known projector")
        .into()
}

fn serving() -> VisionServing {
    VisionServing {
        images: projector("qwen3vl_merger"),
        max_tokens: 1024,
        image_pad: 7,
        wrap: None,
        row_ends: None,
        video: None,
        recent: VisionServing::recent(0),
    }
}

/// The `muse-glimmer-1.5` tower's geometry, as its projector holds it.
fn muse() -> VisionServing {
    VisionServing {
        images: projector("muse-glimmer-1.5"),
        max_tokens: 1024,
        image_pad: 7,
        wrap: Some((100, 101)),
        row_ends: None,
        video: None,
        recent: VisionServing::recent(0),
    }
}

#[test]
fn a_muse_image_is_its_rows_between_its_start_and_end() {
    // 640 x 420 is 23 x 15 cells of 28 pixels (llama.cpp's
    // `muse_glimmer_grid_size`: 15 x 23 is nearer the aspect than 15 x
    // 22): 345 rows.
    let serving = muse();
    let image = gray(640, 420);
    let (tokens, images) = expanded(
        Some(&serving),
        Dialect::OpenAi,
        vec![1, 7, 2],
        std::slice::from_ref(&image),
    )
    .expect("expands");
    assert_eq!(tokens.len(), 3 + 345 + 1);
    assert_eq!(&tokens[..2], &[1, 100]);
    assert!(tokens[2..2 + 345].iter().all(|&t| t == 7));
    assert_eq!(&tokens[2 + 345..], &[101, 2]);
    let placement = images[0].placement;
    assert_eq!((placement.start, placement.tokens()), (2, 345));
    assert_eq!((images[0].image.grid_w, images[0].image.grid_h), (46, 30));
    assert_eq!(images[0].image.patches.len(), 46 * 30 * 588);
    assert_eq!(
        expanded_token_count(Some(&serving), Dialect::OpenAi, 3, &[image]).unwrap(),
        tokens.len()
    );
}

/// Hy4.1's template writes the start and the end itself, and each row of
/// cells has a newline's token after it.
#[cfg(feature = "cuda")]
#[test]
fn a_hy4_image_has_a_column_of_newlines() {
    let serving = VisionServing {
        images: projector("hy_v4_flash"),
        ..serving()
    };
    // 640 x 420 is 13 x 20 cells of 32 pixels.
    let image = gray(640, 420);
    let (tokens, images) = expanded(
        Some(&serving),
        Dialect::OpenAi,
        vec![1, 7, 2],
        std::slice::from_ref(&image),
    )
    .expect("expands");
    let placement = images[0].placement;
    assert_eq!((placement.grid_h, placement.grid_w), (13, 21));
    assert_eq!((images[0].image.grid_h, images[0].image.grid_w), (26, 40));
    assert_eq!(tokens.len(), 2 + 13 * 21);
    assert!(tokens[1..=13 * 21].iter().all(|&t| t == 7));
    assert_eq!(
        expanded_token_count(Some(&serving), Dialect::OpenAi, 3, &[image]).unwrap(),
        tokens.len()
    );
    // The server's bound is on cells: 1,024, and a newline for each row.
    let (tokens, images) = expanded(
        Some(&serving),
        Dialect::OpenAi,
        vec![7],
        &[gray(2000, 2000)],
    )
    .unwrap();
    assert_eq!(
        (images[0].placement.grid_h, images[0].placement.grid_w),
        (32, 33)
    );
    assert_eq!(tokens.len(), 32 * 33);
}

#[cfg(feature = "cuda")]
#[test]
fn a_pixtral_image_ends_each_row_of_its_grid() {
    // 80 x 56 is 3 x 2 cells of 28 pixels.
    let serving = VisionServing {
        images: projector("pixtral"),
        max_tokens: 1024,
        image_pad: 7,
        wrap: None,
        row_ends: Some((8, 9)),
        video: None,
        recent: VisionServing::recent(0),
    };
    let image = gray(80, 56);
    let (tokens, images) = expanded(
        Some(&serving),
        Dialect::OpenAi,
        vec![1, 7, 2, 7],
        &[image.clone(), image.clone()],
    )
    .expect("expands");
    let grid = [7, 7, 7, 8, 7, 7, 7, 9];
    assert_eq!(tokens, [&[1], &grid[..], &[2], &grid[..]].concat());
    for (at, image) in [1, 10].into_iter().zip(&images) {
        let placement = image.placement;
        assert_eq!((placement.start, placement.tokens()), (at, 8));
        assert_eq!((placement.grid_w, placement.grid_h), (4, 2));
        assert_eq!((image.image.grid_w, image.image.grid_h), (6, 4));
    }
    assert_eq!(
        expanded_token_count(Some(&serving), Dialect::OpenAi, 3, &[image]).unwrap(),
        3 - 1 + 8
    );
}

/// `rgb` as a file.
fn png(width: u32, height: u32, rgb: Vec<u8>) -> Vec<u8> {
    let image = image::RgbImage::from_raw(width, height, rgb).expect("as many pixels");
    let mut file = Cursor::new(Vec::new());
    let written = image.write_to(&mut file, image::ImageFormat::Png);
    written.expect("a PNG is written");
    file.into_inner()
}

pub(crate) fn gray(width: u32, height: u32) -> EncodedImage {
    let rgb = vec![128u8; (width * height * 3) as usize];
    EncodedImage::new(png(width, height, rgb)).expect("it reads back")
}

/// The Qwen tower with video, over tokens of a test's own.
pub(crate) fn qwen_video(stamp: Tokenize) -> VisionServing {
    let vision = Some((50, 51));
    VisionServing {
        video: Some(VideoMarkup {
            pad: 60,
            dropped: vision,
            around: None,
            wrap: vision,
            row: 60,
            stamp,
        }),
        ..serving()
    }
}

/// A tower of images, or of images and video.
pub(crate) fn looking(video: bool) -> VisionServing {
    let markup = VideoMarkup {
        pad: 200,
        dropped: None,
        around: Some((201, 202)),
        wrap: None,
        row: 7,
        stamp: Arc::new(|text| text.bytes().map(u32::from).collect()),
    };
    match video {
        true => VisionServing {
            video: Some(markup),
            ..muse()
        },
        false => serving(),
    }
}

impl EncodedImage {
    /// The image as it was sent.
    pub(crate) fn file(&self) -> &[u8] {
        &self.bytes
    }
}

fn expanded(
    vision: Option<&VisionServing>,
    dialect: Dialect,
    tokens: Vec<u32>,
    images: &[EncodedImage],
) -> Result<(Vec<u32>, Vec<SequenceImage>), ApiError> {
    expand_images(vision, dialect, tokens, images, Sizing::Generation)
}

#[test]
fn an_image_read_before_is_the_same_and_not_read_again() {
    let serving = VisionServing {
        recent: VisionServing::recent(1 << 24),
        ..serving()
    };
    let read = |images: &[EncodedImage]| {
        let tokens = vec![7; images.len()];
        let (_, read) = expanded(Some(&serving), Dialect::OpenAi, tokens, images).unwrap();
        read
    };
    let (small, wide) = (gray(96, 96), gray(200, 64));
    let first = read(&[small.clone(), wide.clone()]);
    // The same files sent again, and one more between them.
    let again = read(&[gray(200, 64), gray(64, 160), gray(96, 96)]);
    assert!(Arc::ptr_eq(&first[0].image, &again[2].image));
    assert!(Arc::ptr_eq(&first[1].image, &again[0].image));
    assert_eq!(
        again[0].placement.content_hash,
        first[1].placement.content_hash
    );
    // Sized by another rule, it is another image.
    let decided = read_all(&serving, &[small], Sizing::Decision);
    let decided = decided[0].get().unwrap().as_ref().unwrap();
    assert!(!Arc::ptr_eq(&decided.image, &first[0].image));
}

#[test]
fn many_images_are_read_in_their_order() {
    let serving = serving();
    let images: Vec<EncodedImage> = (1..=20).map(|n| gray(64, 32 * n)).collect();
    let (_, read) = expanded(Some(&serving), Dialect::OpenAi, vec![7; 20], &images).unwrap();
    let one_by_one = |image| expanded(Some(&serving), Dialect::OpenAi, vec![7], &[image]);
    for (read, image) in read.iter().zip(images) {
        let alone = &one_by_one(image).unwrap().1[0];
        assert_eq!(read.image, alone.image);
    }
}

#[test]
fn a_damaged_image_is_refused_by_its_number() {
    let serving = serving();
    let mut file = png(96, 96, vec![128; 96 * 96 * 3]);
    // The header is whole, and what follows is not.
    file.truncate(60);
    let damaged = EncodedImage::new(file).expect("its size can be read");
    assert_eq!((damaged.width, damaged.height), (96, 96));
    let images = [gray(96, 96), damaged];
    let refused = expanded(Some(&serving), Dialect::OpenAi, vec![7, 7], &images);
    let refused = refused.expect_err("it cannot be decoded");
    let said = refused.message();
    assert!(said.starts_with("image 1: the image could not"), "{said}");
}

#[test]
fn an_image_over_the_pixel_limit_is_refused_by_its_header() {
    // A header that claims 16384 x 16384, and no such pixels.
    let mut file = png(1, 1, vec![0; 3]);
    file[16..20].copy_from_slice(&16384u32.to_be_bytes());
    file[20..24].copy_from_slice(&16384u32.to_be_bytes());
    let crc = crc32(&file[12..29]);
    file[29..33].copy_from_slice(&crc.to_be_bytes());
    let refused = EncodedImage::new(file).expect_err("too large");
    assert!(refused.contains("pixel limit"), "{refused}");
}

/// PNG's checksum of a chunk.
fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg())
        })
    })
}

#[test]
fn expansion_replaces_one_pad_with_the_merged_token_span() {
    let serving = serving();
    // 96x96 -> 6x6 patches -> 3x3 merged tokens.
    let (tokens, images) = expanded(
        Some(&serving),
        Dialect::OpenAi,
        vec![1, 2, 7, 3],
        &[gray(96, 96)],
    )
    .expect("one marker, one image");
    assert_eq!(tokens, vec![1, 2, 7, 7, 7, 7, 7, 7, 7, 7, 7, 3]);
    assert_eq!(images.len(), 1);
    let placement = images[0].placement;
    assert_eq!(placement.start, 2);
    assert_eq!((placement.grid_h, placement.grid_w), (3, 3));
    assert_eq!(placement.tokens(), 9);
}

#[test]
fn two_identical_images_hash_identically_and_two_different_do_not() {
    let serving = serving();
    let (_, images) = expanded(
        Some(&serving),
        Dialect::OpenAi,
        vec![7, 0, 7],
        &[gray(96, 96), gray(96, 96)],
    )
    .expect("two markers, two images");
    assert_eq!(
        images[0].placement.content_hash,
        images[1].placement.content_hash
    );
    let red = png(96, 96, [255, 128, 128].repeat(96 * 96));
    let red = EncodedImage::new(red).unwrap();
    let (_, unequal) = expanded(
        Some(&serving),
        Dialect::OpenAi,
        vec![7, 0, 7],
        &[gray(96, 96), red],
    )
    .expect("two markers, two images");
    assert_ne!(
        unequal[0].placement.content_hash,
        unequal[1].placement.content_hash
    );
}

#[test]
fn images_without_a_vision_tower_are_refused() {
    let refused = expanded(None, Dialect::OpenAi, vec![7], &[gray(96, 96)])
        .expect_err("no --mmproj means no images");
    assert!(refused.message().contains("--mmproj"), "{refused:?}");
    assert!(
        expanded_token_count(None, Dialect::OpenAi, 4, &[gray(96, 96)]).is_err(),
        "counting must refuse what serving refuses"
    );
}

#[test]
fn a_literal_pad_beyond_the_sent_images_is_refused() {
    let serving = serving();
    let refused = expanded(Some(&serving), Dialect::OpenAi, vec![7, 7], &[gray(96, 96)])
        .expect_err("two markers, one image");
    assert!(refused.message().contains("more"), "{refused:?}");
}

#[test]
fn no_images_passes_tokens_through_even_with_pads_present() {
    // Literal marker text in a text-only request is just text; nothing
    // expands and nothing is refused, with or without a tower.
    let (tokens, images) =
        expanded(None, Dialect::OpenAi, vec![7, 7], &[]).expect("no images, no work");
    assert_eq!(tokens, vec![7, 7]);
    assert!(images.is_empty());
}

#[test]
fn the_count_matches_a_real_expansion() {
    let serving = serving();
    let images = [gray(96, 96), gray(640, 480)];
    let (expanded, _) = expanded(
        Some(&serving),
        Dialect::OpenAi,
        vec![1, 7, 2, 7, 3],
        &images,
    )
    .expect("expands");
    assert_eq!(
        expanded_token_count(Some(&serving), Dialect::OpenAi, 5, &images).expect("counts"),
        expanded.len()
    );
}

#[test]
fn the_token_ceiling_bounds_every_expansion() {
    let serving = VisionServing {
        max_tokens: 64,
        ..serving()
    };
    let (_, images) = expanded(
        Some(&serving),
        Dialect::OpenAi,
        vec![7],
        &[gray(1920, 1080)],
    )
    .expect("expands");
    assert!(
        images[0].placement.tokens() <= 64,
        "{} tokens",
        images[0].placement.tokens()
    );
}

#[test]
fn a_url_is_read_or_named_or_refused() {
    // A 1x1 red PNG.
    const PNG_1X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4\
                               2mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let image =
        decode_image_url(&format!("data:image/png;base64,{PNG_1X1}")).expect("a data URI decodes");
    assert_eq!((image.width, image.height), (1, 1));

    for url in ["https://example.com/cat.png", "HTTP://example.com/cat.png"] {
        let named = decode_image_url(url).expect("named, and not looked at");
        assert!(named.named.is_some());
        // Forgotten, it is this server's mistake and no image.
        let forgotten = expanded(Some(&serving()), Dialect::OpenAi, vec![7], &[named]);
        let said = forgotten.expect_err("not brought in");
        assert!(said.message().contains("brought in"), "{said:?}");
    }
    for url in [
        "file:///etc/passwd",
        "ftp://example.com/cat.png",
        "cat.png",
        "",
    ] {
        let refused = decode_image_url(url).expect_err("neither");
        assert!(refused.contains("`data:`"), "{refused}");
    }
    assert!(decode_image_url("data:image/png,plain").is_err());
    assert!(decode_base64_image("!!!").is_err());
    assert!(
        decode_base64_image(PNG_1X1).is_ok(),
        "bare base64 decodes without a data: wrapper"
    );
}

#[test]
fn a_clip_goes_in_the_place_of_its_pad() {
    let stamp: Tokenize = Arc::new(|text| text.bytes().map(u32::from).collect());
    let pairs = || {
        ["a", "bc"].map(|stamp| video::Pair {
            stamp: stamp.to_owned(),
            image: PreprocessedImage {
                patches: vec![0.5; 8],
                grid_h: 2,
                grid_w: 4,
            },
        })
    };
    let expand = |serving: &VisionServing, before: &[u32], next| {
        let (mut tokens, mut images) = (before.to_vec(), Vec::new());
        let markup = serving.video.as_ref().expect("takes video");
        let input = serving.images.video().expect("takes video");
        let dropped = markup.expand(input, pairs().into(), next, &mut tokens, &mut images);
        let starts: Vec<_> = images.iter().map(|i| i.placement.start).collect();
        assert!(images.iter().all(|i| i.video));
        (tokens, starts, dropped)
    };
    // Qwen's: the template's two go, and each pair has its own.
    let qwen = qwen_video(stamp);
    let rows = vec![97, 50, 60, 60, 51, 98, 99, 50, 60, 60, 51];
    let (tokens, starts, dropped) = expand(&qwen, &[1, 50], Some(51));
    assert_eq!(tokens, [&[1], &rows[..]].concat());
    assert_eq!((starts, dropped), (vec![3, 9], true));
    // Not one of the two alone.
    let (tokens, _, dropped) = expand(&qwen, &[1, 50], Some(2));
    assert_eq!(tokens, [&[1, 50], &rows[..]].concat());
    assert!(!dropped);
    // Muse's: the two around the clip, and its rows bare, in cells of 4x4.
    let (tokens, starts, dropped) = expand(&looking(true), &[1, 50], Some(51));
    assert_eq!(tokens[..3], [1, 50, 201]);
    assert_eq!(tokens.last(), Some(&202));
    assert_eq!((starts.len(), dropped), (2, false));
}
