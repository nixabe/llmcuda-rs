use super::{nv4_tile_major, nv4_tiles_fit};

/// Every stored byte lands once, where the kernels' address map reads
/// it: record `g * 4 + t` of the tile's chunk, the partner's half
/// eight bytes on, scales after the thirty-two records.
#[test]
fn tile_major_is_a_permutation_the_address_map_inverts() {
    let (rows, k) = (32usize, 128usize);
    let chunks = k / 64;
    // A byte that names its own place: wraps, so compare by position.
    let src: Vec<u8> = (0..rows * chunks * 36)
        .map(|i| (i * 7 + i / 251) as u8)
        .collect();
    for partner in [8, rows / 2] {
        assert!(nv4_tiles_fit(rows, partner));
        let mut dst = vec![0u8; src.len()];
        nv4_tile_major(&src, &mut dst, rows, k, partner);
        let mut hist = [[0usize; 256]; 2];
        for (a, b) in src.iter().zip(&dst) {
            hist[0][*a as usize] += 1;
            hist[1][*b as usize] += 1;
        }
        assert_eq!(hist[0], hist[1], "partner {partner}: not a permutation");
        for n in 0..rows {
            let hb = if partner == 8 {
                (n >> 3) & 1
            } else {
                usize::from(n >= partner)
            };
            let r = if partner == 8 { n } else { n - hb * partner };
            let tile = if partner == 8 { n >> 4 } else { r >> 3 };
            for c in 0..chunks {
                let blk = &src[(n * chunks + c) * 36..][..36];
                let tb = &dst[(tile * chunks + c) * 576..][..576];
                for sb in 0..4 {
                    let rec = (r & 7) * 4 + sb;
                    assert_eq!(tb[rec * 16 + hb * 8..][..8], blk[4 + sb * 8..][..8]);
                    assert_eq!(tb[512 + rec * 2 + hb], blk[sb]);
                }
            }
        }
    }
    assert!(!nv4_tiles_fit(130, 8) && !nv4_tiles_fit(32, 4));
}

/// Element `e` of a sub-block, read where the file keeps it (byte `e %
/// 16`, high nibble from 16), is the nibble `e` of the sequential
/// layout (byte `e / 2`, high nibble if odd); the scales do not move.
#[test]
fn iq4xs_sequential_puts_each_index_at_its_element() {
    use super::{IQ4_XS_BYTES, iq4xs_sequential};
    let src: Vec<u8> = (0..3 * IQ4_XS_BYTES)
        .map(|i| (i * 97 + i / 13) as u8)
        .collect();
    let mut dst = src.clone();
    iq4xs_sequential(&mut dst);
    for (a, b) in src.chunks(IQ4_XS_BYTES).zip(dst.chunks(IQ4_XS_BYTES)) {
        assert_eq!(a[..8], b[..8]);
        for s in 0..8 {
            let (fa, fb) = (&a[8 + 16 * s..][..16], &b[8 + 16 * s..][..16]);
            for e in 0..32 {
                let file = if e < 16 { fa[e] & 15 } else { fa[e - 16] >> 4 };
                let seq = (fb[e / 2] >> (4 * (e % 2))) & 15;
                assert_eq!(file, seq, "sub-block {s} element {e}");
            }
        }
    }
}
