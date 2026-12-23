//! Weights rearranged on the host into the order its tiles read them.

/// Tokens per block tile.
pub const HGEMM_BM: usize = 128;

/// Contraction elements per stage; also the Q8_0 block, so one scale a row.
pub const HGEMM_BK: usize = 32;

/// Whether this backend contracts [`HalfWeight::Q8Records`](super::weight::HalfWeight::Q8Records). Where it does,
/// a dense Q8_0 matrix is better held that way ([`q8_records`]).
pub const Q8_RECORDS: bool = crate::dev::Q8_RECORDS;

/// Rows of a tile of [`HalfWeight::Q8Records`](super::weight::HalfWeight::Q8Records).
pub const Q8_RECORD_ROWS: usize = 16;

/// Split Q8_0 (`q` int8 `[rows][k]`, `scales` `[rows][k / 32]`) as
/// records, for [`HalfWeight::Q8Records`](super::weight::HalfWeight::Q8Records): `[tiles][k / 32][16][32]` codes
/// and `[tiles][k / 32][16]` scales, `tiles` being `rows` over
/// [`Q8_RECORD_ROWS`] rounded up, the rows past the last zero. Within a
/// row's 32 codes the two middle groups of eight change places.
///
/// A tile's part of a contraction step is then one run of memory where
/// row-major it is sixteen, one a row; and a half-row's operands at the two
/// steps of a k-block are adjacent, which is the order the prefill GEMM's
/// lanes hold them in.
///
/// # Panics
///
/// If `k` is not whole blocks of 32 or a slice is shorter than the shape.
pub fn q8_records(q: &[i8], scales: &[u16], rows: usize, k: usize) -> (Vec<i8>, Vec<u16>) {
    assert!(k.is_multiple_of(HGEMM_BK), "{k} is not whole Q8_0 blocks");
    let kb = k / HGEMM_BK;
    let tiles = rows.div_ceil(Q8_RECORD_ROWS);
    let mut codes = vec![0i8; tiles * Q8_RECORD_ROWS * k];
    let mut steps = vec![0u16; tiles * Q8_RECORD_ROWS * kb];
    for (n, (row, row_scales)) in q[..rows * k]
        .chunks_exact(k)
        .zip(scales[..rows * kb].chunks_exact(kb))
        .enumerate()
    {
        let (tile, line) = (n / Q8_RECORD_ROWS, n % Q8_RECORD_ROWS);
        let blocks = row.as_chunks::<HGEMM_BK>().0;
        for (b, (src, &scale)) in blocks.iter().zip(row_scales).enumerate() {
            let record = tile * kb + b;
            let dst =
                &mut codes[record * Q8_RECORD_ROWS * HGEMM_BK + line * HGEMM_BK..][..HGEMM_BK];
            dst[..8].copy_from_slice(&src[..8]);
            dst[8..16].copy_from_slice(&src[16..24]);
            dst[16..24].copy_from_slice(&src[8..16]);
            dst[24..].copy_from_slice(&src[24..]);
            steps[record * Q8_RECORD_ROWS + line] = scale;
        }
    }
    (codes, steps)
}

/// Bytes of one IQ2_S superblock (256 elements).
pub const IQ2S_BLOCK_BYTES: usize = 82;

/// Bytes of one Q2_0 block (64 elements).
pub const Q2_0_BLOCK_BYTES: usize = 18;

/// The row of slot `(g, hb)` of tile `tile`: eight rows and, `partner` rows
/// on, their partners.
fn tile_row(tile: usize, g: usize, hb: usize, partner: usize) -> usize {
    if partner == 8 {
        tile * 16 + hb * 8 + g
    } else {
        tile * 8 + g + hb * partner
    }
}

/// One IQ2_S matrix `[rows][k]`, as ggml stores it, repacked tile-major
/// into `dst` (the same length), for the lanes of the tensor-core GEMMs.
///
/// A tile is sixteen rows, as in [`nv4_tile_major`], and a lane `g * 4 + t`
/// owns elements `[16 t, 16 t + 16)` of each 64-element chunk of row `g`
/// and of its partner. For each 256-element superblock of a tile, 1,312
/// bytes: per chunk, thirty-two 8-byte records — the lane's two index
/// bytes and two sign bytes for row `g`, then the same for the partner —
/// then per chunk thirty-two 2-byte records, one byte a row, holding the
/// lane's 4-bit sub-block scale low and its two groups' index high bits
/// above it; then the sixteen superblock scales, `g * 2 + hb`.
pub fn iq2s_tile_major(src: &[u8], dst: &mut [u8], rows: usize, k: usize, partner: usize) {
    let blocks = k / 256;
    assert!(k.is_multiple_of(256) && nv4_tiles_fit(rows, partner));
    assert_eq!(src.len(), rows * blocks * IQ2S_BLOCK_BYTES);
    assert_eq!(dst.len(), src.len());
    for (tile, out) in dst.chunks_exact_mut(blocks * 1312).enumerate() {
        for (b, out) in out.as_chunks_mut::<1312>().0.iter_mut().enumerate() {
            for g in 0..8 {
                for hb in 0..2 {
                    let row = tile_row(tile, g, hb, partner);
                    let blk = &src[(row * blocks + b) * IQ2S_BLOCK_BYTES..][..IQ2S_BLOCK_BYTES];
                    let (qs, signs) = blk[2..66].split_at(32);
                    let (qh, scales) = blk[66..].split_at(8);
                    out[1280 + (g * 2 + hb) * 2..][..2].copy_from_slice(&blk[..2]);
                    for c in 0..4 {
                        for t in 0..4 {
                            let lane = g * 4 + t;
                            let ib32 = c * 2 + t / 2;
                            let l = (t & 1) * 2;
                            let group = ib32 * 4 + l;
                            out[c * 256 + lane * 8 + hb * 4..][..4].copy_from_slice(&[
                                qs[group],
                                qs[group + 1],
                                signs[group],
                                signs[group + 1],
                            ]);
                            let nibble = (scales[ib32] >> (4 * (t & 1))) & 0xF;
                            let high = (qh[ib32] >> (2 * l)) & 0xF;
                            out[1024 + c * 64 + lane * 2 + hb] = nibble | high << 4;
                        }
                    }
                }
            }
        }
    }
}

/// One Q2_0 matrix `[rows][k]`, as ggml stores it, repacked tile-major into
/// `dst` (the same length). For each 64-element chunk of a tile, 288 bytes:
/// thirty-two 8-byte records, lane `g * 4 + t`'s four code bytes of row `g`
/// and then of its partner, and the sixteen block scales, `g * 2 + hb`.
pub fn q2_0_tile_major(src: &[u8], dst: &mut [u8], rows: usize, k: usize, partner: usize) {
    let chunks = k / 64;
    assert!(k.is_multiple_of(64) && nv4_tiles_fit(rows, partner));
    assert_eq!(src.len(), rows * chunks * Q2_0_BLOCK_BYTES);
    assert_eq!(dst.len(), src.len());
    for (tile, out) in dst.chunks_exact_mut(chunks * 288).enumerate() {
        for (c, out) in out.as_chunks_mut::<288>().0.iter_mut().enumerate() {
            for g in 0..8 {
                for hb in 0..2 {
                    let row = tile_row(tile, g, hb, partner);
                    let blk = &src[(row * chunks + c) * Q2_0_BLOCK_BYTES..][..Q2_0_BLOCK_BYTES];
                    out[256 + (g * 2 + hb) * 2..][..2].copy_from_slice(&blk[..2]);
                    for t in 0..4 {
                        out[(g * 4 + t) * 8 + hb * 4..][..4]
                            .copy_from_slice(&blk[2 + t * 4..][..4]);
                    }
                }
            }
        }
    }
}

/// Whether `rows` rows cut into whole sixteen-row tiles of partners
/// `partner` apart: `partner` is 8 (a tile is sixteen consecutive rows) or
/// half the rows (eight rows and the eight `rows / 2` after them).
pub fn nv4_tiles_fit(rows: usize, partner: usize) -> bool {
    rows.is_multiple_of(16) && (partner == 8 || partner * 2 == rows)
}

/// One NVFP4 matrix `[rows][k]`, as ggml stores it, repacked tile-major for
/// the decode GEMM, into `dst` (the same length).
///
/// A tile is sixteen rows: eight rows `g` and their partners `partner`
/// rows on. For each 64-element chunk of a tile, 576 bytes: thirty-two
/// 16-byte records, record `g * 4 + t` holding sub-block `t`'s eight data
/// bytes of row `g` and then of its partner, and after them thirty-two
/// 2-byte records of the two scale bytes. A decode lane's whole operand
/// for a chunk is one 16-byte load and one 2-byte load, and a warp walking
/// chunks reads one contiguous stream, where rows as stored are sixteen
/// streams of 36-byte blocks, three loads a row: measured 364 against 501
/// GB/s of gate/up weights (bench_inkling_dg).
pub fn nv4_tile_major(src: &[u8], dst: &mut [u8], rows: usize, k: usize, partner: usize) {
    let chunks = k / 64;
    assert!(k.is_multiple_of(64) && nv4_tiles_fit(rows, partner));
    assert_eq!(src.len(), rows * chunks * 36);
    assert_eq!(dst.len(), src.len());
    for (tile, out) in dst.chunks_exact_mut(chunks * 576).enumerate() {
        for (c, out) in out.as_chunks_mut::<576>().0.iter_mut().enumerate() {
            for g in 0..8 {
                for hb in 0..2 {
                    let row = if partner == 8 {
                        tile * 16 + hb * 8 + g
                    } else {
                        tile * 8 + g + hb * partner
                    };
                    let blk = &src[(row * chunks + c) * 36..][..36];
                    for t in 0..4 {
                        let rec = g * 4 + t;
                        out[rec * 16 + hb * 8..][..8].copy_from_slice(&blk[4 + t * 8..][..8]);
                        out[512 + rec * 2 + hb] = blk[t];
                    }
                }
            }
        }
    }
}

/// Bytes of an IQ4_XS superblock of 256 weights.
pub const IQ4_XS_BYTES: usize = 136;

/// IQ4_XS superblocks, as the file stores them, into the order the
/// kernels read (`iq4.cuh`), in place: within each sub-block's 16 index
/// bytes, byte `b` comes to hold elements `2 b` and `2 b + 1` (low nibble
/// first) where the file's holds `b` and `b + 16`. The scales are untouched
/// and the length is the same, so a matrix stays `[rows][k / 256]`
/// superblocks.
///
/// # Panics
///
/// If `bytes` is not whole superblocks.
pub fn iq4xs_sequential(bytes: &mut [u8]) {
    assert!(
        bytes.len().is_multiple_of(IQ4_XS_BYTES),
        "{} bytes are not whole IQ4_XS superblocks",
        bytes.len()
    );
    // Eight bytes each holding one index in its low nibble, packed in
    // order two to a byte.
    fn pack(v: u64) -> u32 {
        let t = (v | (v >> 4)) & 0x00FF_00FF_00FF_00FF;
        let t = (t | (t >> 8)) & 0x0000_FFFF_0000_FFFF;
        (t | (t >> 16)) as u32
    }
    const LOW: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    for block in bytes.as_chunks_mut::<IQ4_XS_BYTES>().0 {
        for sub in block[8..].as_chunks_mut::<16>().0 {
            let a = u64::from_le_bytes(sub[..8].try_into().expect("eight bytes"));
            let b = u64::from_le_bytes(sub[8..].try_into().expect("eight bytes"));
            // Elements 0..15 are the low nibbles, 16..31 the high.
            let words = [
                pack(a & LOW),
                pack(b & LOW),
                pack((a >> 4) & LOW),
                pack((b >> 4) & LOW),
            ];
            for (o, w) in sub.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                *o = w.to_le_bytes();
            }
        }
    }
}
