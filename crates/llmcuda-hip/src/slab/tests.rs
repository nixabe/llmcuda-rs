use super::*;

/// Slab bases far enough apart that no two overlap.
fn grower() -> impl FnMut(usize) -> Result<u64, ()> {
    let mut next = 0x1_0000_0000u64;
    move |bytes| {
        assert_eq!(bytes, SLAB_BYTES);
        let base = next;
        next += 2 * SLAB_BYTES as u64;
        Ok(base)
    }
}

#[test]
fn what_is_carved_is_what_the_runtime_would_round_by_a_sixteenth() {
    // Too small, exact powers of two, barely under one, and too large.
    for bytes in [
        64 << 10,
        1 << 20,
        2 << 20,
        (1 << 20) - 4096,
        4 << 20,
        9 << 20,
    ] {
        assert!(!carves(bytes), "{bytes}");
    }
    // A pass's rows by the model's width, and its halves.
    for bytes in [
        256 * 2304 * 4,
        128 * 2304 * 4,
        600 << 10,
        3 << 20,
        (1 << 20) + 1,
    ] {
        assert!(carves(bytes), "{bytes}");
    }
    assert_eq!(carved_bytes((1 << 20) + 1), (1 << 20) + 4096);
    assert_eq!(carved_bytes(8192), 8192);
}

#[test]
fn ranges_do_not_overlap_and_a_slab_is_filled_before_another_is_made() {
    let mut slabs = Slabs::new();
    let mut grow = grower();
    let size = carved_bytes(256 * 2304 * 4);
    let per_slab = SLAB_BYTES / size;
    let mut got: Vec<u64> = (0..2 * per_slab + 1)
        .map(|_| slabs.alloc(size, &mut grow).unwrap())
        .collect();
    assert_eq!(slabs.slabs.len(), 3);
    got.sort_unstable();
    assert!(got.windows(2).all(|w| w[0] + size as u64 <= w[1]));
    assert!(got.iter().all(|a| a.is_multiple_of(ALIGN as u64)));
}

#[test]
fn freed_ranges_coalesce_and_an_empty_slab_is_handed_back() {
    let mut slabs = Slabs::new();
    let mut grow = grower();
    let size = 1 << 20;
    let ranges: Vec<u64> = (0..SLAB_BYTES / size)
        .map(|_| slabs.alloc(size, &mut grow).unwrap())
        .collect();
    let base = ranges[0];
    assert!(slabs.slabs[0].free.is_empty());
    // Every other megabyte, then the ones between: four ways to meet
    // a neighbour, and the last free empties the slab.
    for r in ranges.iter().step_by(2) {
        assert_eq!(slabs.free(*r, size), None);
    }
    assert_eq!(slabs.slabs[0].free.len(), ranges.len() / 2);
    // Three megabytes do not fit a one-megabyte hole: a second slab.
    let wide = slabs.alloc(3 * size, &mut grow).unwrap();
    assert_eq!(slabs.slabs.len(), 2);
    let odd: Vec<u64> = ranges.iter().copied().skip(1).step_by(2).collect();
    for (i, r) in odd.iter().enumerate() {
        let emptied = slabs.free(*r, size);
        assert_eq!(emptied, (i + 1 == odd.len()).then_some(base));
    }
    assert_eq!(slabs.slabs.len(), 1);
    // A freed hole is used again before the slab's tail.
    let again = slabs.alloc(size, &mut grow).unwrap();
    assert_eq!(again, wide + 3 * size as u64);
    assert_eq!(slabs.free(wide, 3 * size), None);
    assert_eq!(slabs.alloc(2 * size, &mut grow).unwrap(), wide);
}

#[test]
#[should_panic(expected = "a carved range is freed once")]
fn a_second_free_of_a_range_is_caught() {
    let mut slabs = Slabs::new();
    let mut grow = grower();
    let a = slabs.alloc(1 << 20, &mut grow).unwrap();
    let _b = slabs.alloc(1 << 20, &mut grow).unwrap();
    slabs.free(a, 1 << 20);
    slabs.free(a, 1 << 20);
}

#[test]
fn a_refused_slab_is_the_callers_error_and_changes_nothing() {
    let mut slabs = Slabs::new();
    assert_eq!(
        slabs.alloc(1 << 20, |_| Err::<u64, _>("no memory")),
        Err("no memory")
    );
    assert!(slabs.slabs.is_empty());
}
