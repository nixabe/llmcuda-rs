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

/// No byte is dropped or made up: at one superblock a lay-out is a
/// rearrangement of nibbles, and the count of each nibble survives it.
#[test]
fn a_packed_stack_is_the_files_nibbles_rearranged() {
    for format in LowFormat::ALL {
        let layout = StackLayout::whole(format, 32, 512);
        let file = random_bytes(3 * layout.file_expert_bytes(), 7);
        let packed = layout.pack(&file).expect("whole experts");
        assert_eq!(packed.len(), file.len(), "{format:?}");
        let count = |bytes: &[u8]| {
            let mut n = [0usize; 16];
            for b in bytes {
                n[usize::from(b & 15)] += 1;
                n[usize::from(b >> 4)] += 1;
            }
            n
        };
        let expert = layout.file_expert_bytes();
        for e in 0..3 {
            let at = e * expert..(e + 1) * expert;
            assert_eq!(count(&packed[at.clone()]), count(&file[at]), "{format:?}");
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
