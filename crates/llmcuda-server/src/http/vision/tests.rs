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
    }
}

#[test]
fn a_muse_image_is_its_rows_between_its_start_and_end() {
    // 640 x 420 is 23 x 15 cells of 28 pixels (llama.cpp's
    // `muse_glimmer_grid_size`: 15 x 23 is nearer the aspect than 15 x
    // 22): 345 rows.
    let serving = muse();
    let image = gray(640, 420);
    let (tokens, images) = expand_images(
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
    let (tokens, images) = expand_images(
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
    let (tokens, images) = expand_images(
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
    };
    let image = gray(80, 56);
    let (tokens, images) = expand_images(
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

fn gray(width: u32, height: u32) -> DecodedImage {
    DecodedImage {
        rgb: vec![128u8; (width * height * 3) as usize],
        width,
        height,
        video: None,
    }
}

#[test]
fn expansion_replaces_one_pad_with_the_merged_token_span() {
    let serving = serving();
    // 96x96 -> 6x6 patches -> 3x3 merged tokens.
    let (tokens, images) = expand_images(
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
    let (_, images) = expand_images(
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
    let mut red = gray(96, 96);
    for pixel in red.rgb.as_chunks_mut::<3>().0 {
        pixel[0] = 255;
    }
    let (_, unequal) = expand_images(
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
    let refused = expand_images(None, Dialect::OpenAi, vec![7], &[gray(96, 96)])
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
    let refused = expand_images(Some(&serving), Dialect::OpenAi, vec![7, 7], &[gray(96, 96)])
        .expect_err("two markers, one image");
    assert!(refused.message().contains("more"), "{refused:?}");
}

#[test]
fn no_images_passes_tokens_through_even_with_pads_present() {
    // Literal marker text in a text-only request is just text; nothing
    // expands and nothing is refused, with or without a tower.
    let (tokens, images) =
        expand_images(None, Dialect::OpenAi, vec![7, 7], &[]).expect("no images, no work");
    assert_eq!(tokens, vec![7, 7]);
    assert!(images.is_empty());
}

#[test]
fn the_count_matches_a_real_expansion() {
    let serving = serving();
    let images = [gray(96, 96), gray(640, 480)];
    let (expanded, _) = expand_images(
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
    let (_, images) = expand_images(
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
fn data_uris_decode_and_remote_urls_are_refused() {
    // A 1x1 red PNG.
    const PNG_1X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4\
                               2mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let image =
        decode_image_url(&format!("data:image/png;base64,{PNG_1X1}")).expect("a data URI decodes");
    assert_eq!((image.width, image.height), (1, 1));
    assert_eq!(image.rgb.len(), 3);

    let refused =
        decode_image_url("https://example.com/cat.png").expect_err("remote fetch is refused");
    assert!(refused.contains("does not fetch"), "{refused}");
    assert!(decode_image_url("data:image/png,plain").is_err());
    assert!(decode_base64_image("!!!").is_err());
    assert!(
        decode_base64_image(PNG_1X1).is_ok(),
        "bare base64 decodes without a data: wrapper"
    );
}
