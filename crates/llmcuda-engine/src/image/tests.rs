use super::*;

fn placement(start: usize, hash: u64) -> ImagePlacement {
    ImagePlacement {
        start,
        grid_h: 2,
        grid_w: 3,
        content_hash: hash,
    }
}

#[test]
fn lanes_differ_per_slot_and_per_image() {
    let a = placement(0, 0xDEAD_BEEF);
    let b = placement(0, 0xDEAD_BEE0);
    assert_ne!(a.lane(0), a.lane(1), "slots of one image must differ");
    assert_ne!(a.lane(0), b.lane(0), "images must differ at every slot");
}

#[test]
fn lanes_are_deterministic() {
    let a = placement(7, 42);
    assert_eq!(
        a.lane(3),
        placement(99, 42).lane(3),
        "start does not enter the lane"
    );
}

#[test]
fn triples_match_the_reference_assignment() {
    use llmcuda_kernels::mrope::{ImageSpan, assign_positions};
    let images = [
        ImagePlacement {
            start: 3,
            grid_h: 4,
            grid_w: 2,
            content_hash: 1,
        },
        ImagePlacement {
            start: 15,
            grid_h: 2,
            grid_w: 5,
            content_hash: 2,
        },
    ];
    let seq_len = 30usize;
    let spans: Vec<ImageSpan> = images
        .iter()
        .map(|p| ImageSpan {
            start: p.start,
            grid_h: p.grid_h,
            grid_w: p.grid_w,
        })
        .collect();
    let (reference, next) = assign_positions(seq_len, &spans);

    // Whole-sequence fill in one chunk, and again in ragged chunks.
    for chunks in [vec![(0usize, 30usize)], vec![(0, 7), (7, 10), (17, 13)]] {
        let mut got = Vec::new();
        let mut buf = Vec::new();
        for (start, width) in chunks {
            fill_mrope_triples(&images, start, width, &mut buf);
            got.extend_from_slice(&buf);
        }
        for (i, r) in reference.iter().enumerate() {
            assert_eq!(
                &got[3 * i..3 * i + 3],
                &[r.t as i32, r.h as i32, r.w as i32],
                "token {i}"
            );
        }
    }

    // The scalar decode continuation equals the reference's next base.
    assert_eq!(
        seq_len as i32 + rope_delta_at(&images, seq_len),
        next as i32
    );
}

#[test]
fn overlap_detection_covers_edges() {
    let images = [ImagePlacement {
        start: 4,
        grid_h: 2,
        grid_w: 2,
        content_hash: 0,
    }];
    assert!(!chunk_overlaps_images(&images, 0, 4));
    assert!(chunk_overlaps_images(&images, 0, 5));
    assert!(chunk_overlaps_images(&images, 7, 1));
    assert!(!chunk_overlaps_images(&images, 8, 10));
}

#[test]
fn validation_rejects_overlap_and_overhang() {
    let ok = [placement(0, 1), placement(6, 2)];
    assert!(validate_placements(&ok, 12).is_ok());
    let overlapping = [placement(0, 1), placement(5, 2)];
    assert!(validate_placements(&overlapping, 64).is_err());
    let overhanging = [placement(0, 1)];
    assert!(validate_placements(&overhanging, 5).is_err());
    assert!(validate_placements(&[], 0).is_ok());
}
