use cudarc::driver::CudaFunction;
use llmcuda_backend::Backend;

use super::kernels::{HEADS_THREADS, SRC};
use super::*;
use crate::Cuda;
use crate::device::driver_available;

/// The value of a `#define` of the kernels' source.
fn defined(name: &str) -> usize {
    let line = SRC
        .lines()
        .find(|l| l.split_whitespace().nth(1) == Some(name))
        .unwrap_or_else(|| panic!("the source defines {name}"));
    let value = line.split_whitespace().nth(2).expect("a value");
    value.parse().expect("a number")
}

#[test]
fn the_sources_constants_are_these() {
    for (name, value) in [
        ("HY_NOPE", NOPE),
        ("HY_ROPE", ROPE),
        ("HY_QUERY", QUERY),
        ("HY_LATENT", LATENT),
        ("HY_KEY", ROW),
        ("HY_VALUE", VALUE),
        ("HY_POOL", POOL),
        ("HY_PICKS", PICKS),
        ("HY_IX_HEADS", INDEX_HEADS),
        ("HY_IX_DIM", INDEX_DIM),
        ("HY_OPEN", OPEN_RING),
        ("HY_Q8_POOL", RowFormat::Q8_0.bytes(POOL)),
        ("HY_Q8_SCALES", POOL * ROW),
        ("HY_HEADS_WARPS", 8),
        ("HY_ATTN_WARPS", 8),
        ("HY_WIDE_WARPS", 8),
        ("HY_WIDE_KEYS", WINDOW),
        ("HY_PICK_THREADS", 512),
        ("HY_LIST_WORDS", select::LIST_WORDS),
        ("HY_SAMPLED", select::SAMPLED),
        ("HY_BOARD_WORDS", front::BOARD_WORDS),
        ("HY_SIFT_ROWS", sift::ROWS / 8),
        ("HY_SIFT_WARPS", 8),
        ("HY_SIFT_POOL_BITS", sift::NAMED.ilog2() as usize),
    ] {
        assert_eq!(defined(name), value, "{name}");
    }
}

#[test]
fn a_q8_0_row_is_seventeen_thirty_seconds_of_a_binary16_one() {
    let positions = 1 << 20;
    let (half, q8) = (
        RowFormat::Half.bytes(positions),
        RowFormat::Q8_0.bytes(positions),
    );
    assert_eq!(half, 1_152 << 20);
    assert_eq!(q8 * 32, half * 17);
    assert_eq!(RowFormat::Q8_0.bytes(5), 2 * 2_448);
    assert_eq!(RowFormat::Q8_0.bytes(POOL) % 16, 0);
}

#[test]
fn a_pass_lists_its_rows_and_where_their_sequences_start_and_end() {
    let segment = |sequence, start, rows| Segment {
        sequence,
        start,
        rows,
    };
    let pass = Pass::new(&[segment(1, 7, 2), segment(0, 2_047, 1), segment(2, 0, 0)]);
    assert_eq!(pass.table(), [7, 1, 0, 2, 8, 1, 0, 2, 2_047, 0, 2, 3]);
    assert_eq!((pass.rows(), pass.pools(), pass.longest()), (3, 511, 2));
    assert!(!pass.selects(), "511 pools are read whole");
    assert!(Pass::new(&[segment(0, 2_048, 1)]).selects());
}

#[test]
fn a_window_is_one_of_rotary_time() {
    let text: Vec<u32> = (0..600).collect();
    assert_eq!(window_starts(&text, 0, 2), [0, 0]);
    assert_eq!(window_starts(&text, 510, 4), [0, 0, 1, 2]);
    // Ten positions at one time: rows after them reach nine further back.
    let mut image = vec![5u32; 15];
    image[..5].copy_from_slice(&[0, 1, 2, 3, 4]);
    image.extend(6..700);
    assert_eq!(image[525], 516);
    assert_eq!(window_starts(&image, 525, 2), [5, 15]);
}

#[test]
fn a_ring_outlives_a_pass_and_what_it_undoes() {
    for (rows, rollback) in [(1, 0), (1, 16), (2_048, 16), (17, 16), (64, 3)] {
        let ring = window_ring(WINDOW, rows, rollback);
        assert!(ring.is_multiple_of(POOL));
        // Written to `length + rollback`, gone back, then `rows` more: the
        // first of them reads from `length - 511`.
        let length = 10_000;
        let written = length + rows.max(rollback);
        assert!(written - ring <= length - (WINDOW - 1));
    }
}

/// The next layer's launches start while a decode step's last blocks run, if
/// those leave room: no more than half a multiprocessor's registers a block,
/// and a quarter of its shared memory.
///
/// Two launches of a pass this narrow are not held to it: the read of a
/// window with an image in it, and the pick past 32,768 positions.
#[test]
fn a_decode_steps_blocks_leave_room_beside_them() {
    let ctx = match driver_available().then(|| Cuda::open(0)) {
        Some(Ok(ctx)) => ctx,
        _ => return println!("SKIPPED: no CUDA device"),
    };
    let k = Hy4Kernels::new(&ctx).expect("the kernels compile");
    let check = |name: &str, f: &CudaFunction| {
        let registers = f.num_regs().expect("registers") as u32 * HEADS_THREADS;
        let shared = f.shared_size_bytes().expect("shared memory");
        assert!(registers <= 32_768, "{name}: {registers} registers");
        assert!(shared <= 24 << 10, "{name}: {shared} bytes shared");
    };
    for f in k.front.iter().flatten() {
        check("front", f);
    }
    for f in k.once.iter().flatten() {
        check("once", f);
    }
    check("expand", &k.expand[1]);
}
