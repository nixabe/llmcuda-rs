//! What `moe_low` does on the host: its codebooks, and a stack's lay-out
//! and cut. No device.

use llmcuda_cuda::kernels::moe_low::{LowFormat, LowMatrix, LowShape, StackLayout, codebooks};
use llmcuda_kernels::iq_grids::{IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};
use llmcuda_kernels::iq2s_grid::IQ2S_GRID;
use llmcuda_kernels::rng::Xorshift64Star;

fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = Xorshift64Star::new(seed);
    (0..n).map(|_| (rng.next_u64() >> 40) as u8).collect()
}

#[test]
fn the_compact_codebooks_are_the_ported_ones() {
    let words = codebooks::device_words();
    assert_eq!(words.len(), codebooks::WORDS);
    let pairs = |at: usize, n: usize| -> Vec<u64> {
        words[at..at + 2 * n]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| u64::from(w[0]) | u64::from(w[1]) << 32)
            .collect()
    };
    assert_eq!(pairs(codebooks::IQ2_XXS_AT, 256), IQ2XXS_GRID);
    assert_eq!(pairs(codebooks::IQ2_S_AT, 1024), IQ2S_GRID);
    assert_eq!(words[codebooks::IQ3_XXS_AT..][..256], IQ3XXS_GRID);
    assert_eq!(words[codebooks::IQ3_S_AT..][..512], IQ3S_GRID);
}

/// A lay-out moves bits, and turns some of Q6_K's over, and does nothing
/// else: every bit of a tile has a place of its own, and what a tile packs to
/// differs from what zeros do by its bits' images together.
#[test]
fn a_packed_tile_is_the_files_bits_rearranged() {
    for format in LowFormat::ALL {
        let layout = StackLayout::whole(format, 32, 256);
        let bytes = layout.file_expert_bytes();
        let file = random_bytes(bytes, 7);
        let mut images = vec![0u8; bytes];
        let mut taken = vec![0u8; bytes];
        let (mut one, mut packed) = (vec![0u8; bytes], vec![0u8; bytes]);
        let zeros = layout.pack(&one).expect("a whole expert");
        assert!(
            format == LowFormat::Q6K || zeros.iter().all(|&b| b == 0),
            "{format:?}"
        );
        for bit in 0..8 * bytes {
            one[bit / 8] = 1 << (bit % 8);
            layout
                .pack_expert(&one, &mut packed)
                .expect("a whole expert");
            one[bit / 8] = 0;
            packed.iter_mut().zip(&zeros).for_each(|(p, z)| *p ^= z);
            let at = packed.iter().position(|&b| b != 0).expect("a place");
            assert_eq!(packed[at].count_ones(), 1, "{format:?}, bit {bit}");
            assert!(
                packed[at + 1..].iter().all(|&b| b == 0),
                "{format:?}, bit {bit}"
            );
            assert_eq!(
                taken[at] & packed[at],
                0,
                "{format:?}, bit {bit} on another"
            );
            taken[at] |= packed[at];
            if file[bit / 8] >> (bit % 8) & 1 == 1 {
                images[at] |= packed[at];
            }
        }
        images.iter_mut().zip(&zeros).for_each(|(i, z)| *i ^= z);
        assert_eq!(
            layout.pack(&file).expect("a whole expert"),
            images,
            "{format:?}"
        );
    }
}

/// Tiles, superblocks and experts keep the file's order.
#[test]
fn a_stack_packs_tile_by_tile() {
    for format in LowFormat::ALL {
        let layout = StackLayout::whole(format, 64, 512);
        let (sb, expert) = (format.superblock_bytes(), layout.file_expert_bytes());
        let file = random_bytes(3 * expert, 7);
        let packed = layout.pack(&file).expect("whole experts");
        assert_eq!(packed.len(), file.len(), "{format:?}");
        let one = StackLayout::whole(format, 32, 256);
        for (i, tile) in packed.chunks_exact(32 * sb).enumerate() {
            let (e, t, c) = (i / 4, i / 2 % 2, i % 2);
            let rows: Vec<u8> = (0..32)
                .flat_map(|r| &file[e * expert + ((32 * t + r) * 2 + c) * sb..][..sb])
                .copied()
                .collect();
            assert_eq!(
                one.pack(&rows).expect("a tile"),
                tile,
                "{format:?}, tile {i}"
            );
        }
    }
}

/// A share is what its own weights would pack to, were they the file.
#[test]
fn a_share_packs_as_a_file_of_its_weights_alone() {
    let (hidden, ff, output, experts) = (512, 1536, 256, 3);
    for (parts, share) in [(2usize, 768usize), (3, 512), (6, 256)] {
        let shape = LowShape {
            hidden,
            intermediate: share,
            output,
            num_experts: experts,
            top_k: 2,
        };
        for format in LowFormat::ALL {
            let sb = format.superblock_bytes();
            for part in 0..parts {
                // Rows of gate and up are whole runs of the file.
                let row = hidden / 256 * sb;
                let file = random_bytes(experts * ff * row, 11);
                let cut: Vec<u8> = file
                    .chunks_exact(ff * row)
                    .flat_map(|e| &e[part * share * row..(part + 1) * share * row])
                    .copied()
                    .collect();
                let got = shape
                    .layout(LowMatrix::Up, format, ff, part * share)
                    .pack(&file)
                    .expect("a cut of whole rows");
                let alone = StackLayout::whole(format, share, hidden).pack(&cut);
                assert_eq!(got, alone.expect("whole"), "{format:?} up {part}/{parts}");

                // Columns of down are superblocks out of every row.
                let row = ff / 256 * sb;
                let file = random_bytes(experts * output * row, 13);
                let at = part * share / 256 * sb..(part + 1) * share / 256 * sb;
                let cut: Vec<u8> = file
                    .chunks_exact(row)
                    .flat_map(|r| &r[at.clone()])
                    .copied()
                    .collect();
                let got = shape
                    .layout(LowMatrix::Down, format, ff, part * share)
                    .pack(&file)
                    .expect("a cut of whole superblocks");
                let alone = StackLayout::whole(format, output, share).pack(&cut);
                assert_eq!(got, alone.expect("whole"), "{format:?} down {part}/{parts}");
            }
        }
    }
}

#[test]
fn a_cut_through_a_superblock_or_past_the_matrix_is_refused() {
    let mut layout = StackLayout::whole(LowFormat::Iq3S, 256, 1536);
    let file = vec![0u8; layout.file_expert_bytes()];
    assert!(layout.pack(&file).is_ok());
    assert!(layout.pack(&file[1..]).is_err());
    layout.keep_cols = 0..700;
    assert!(layout.pack(&file).is_err());
    layout.keep_cols = 1024..1792;
    assert!(layout.pack(&file).is_err());
    layout.keep_cols = 0..256;
    layout.keep_rows = 0..20;
    assert!(layout.pack(&file).is_err());
}
