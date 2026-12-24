//! What a pass reads from host memory: the rows of the token embedding and
//! of the n-gram table, gathered before it and uploaded as the file stores
//! them.
//!
//! Neither is on a card. A pass reads one row of the first a position, and
//! sixty-four of the second, which is a third of the file.

use std::sync::Arc;

use llmcuda_cuda::kernels::hy4::{Pass, Segment};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::{EngramStore, Hy4Config, Hy4Engram, ModelConfig, hy4};
use memmap2::MmapMut;

use super::{Res, err};

/// Bytes a copy of the table takes at a time, its pages given back after.
const COPY_PIECE: usize = 256 << 20;

/// Positions from which a gather is divided over threads. A step's few
/// hundred rows are read in less time than threads take to start.
const PARALLEL_POSITIONS: usize = 64;

/// Threads a gather takes. The rows are scattered, so each waits for memory
/// and not for the processor.
const THREADS: usize = 8;

/// Where the n-gram table's rows are read from.
enum Table {
    /// Memory of the process, in large pages where the host has them.
    Copied(MmapMut),
    /// The file.
    Mapped,
}

/// Consecutive tokens of one sequence, for one pass.
#[derive(Clone, Copy)]
pub struct Piece<'a> {
    /// Its tokens up to the pass's last. Those before the pass are hashed
    /// with its first.
    pub tokens: &'a [i32],
    /// How many are before the pass.
    pub start: usize,
}

/// The host's part of the model.
pub struct HostRows {
    file: Arc<GgufFile>,
    /// Bytes of an embedded token's row.
    token_row: usize,
    engram: Option<(Hy4Engram, Table)>,
}

/// What the cards upload for one pass.
#[derive(Default)]
pub struct Input {
    /// Rows of the pass.
    pub rows: usize,
    /// The sequence of each segment, by its index in the pass's list, and
    /// where the rows are in it.
    pub pass: Option<Pass>,
    /// `[rows][3]`: every row's time, row and column.
    pub positions: Vec<i32>,
    /// `[rows]` rows of the token embedding.
    pub tokens: Vec<u8>,
    /// `[rows][heads]` rows of the table, for each hashing layer.
    pub engram: Vec<Vec<u8>>,
    /// Whether a row has an n-gram.
    pub live: Vec<i32>,
}

impl HostRows {
    pub fn new(file: &Arc<GgufFile>, config: &ModelConfig, hy: &Hy4Config) -> Res<Self> {
        let hidden = config.hidden_size as usize;
        let embedding = file.tensor("token_embd.weight");
        let want = [u64::from(config.hidden_size), u64::from(config.vocab_size)];
        if embedding.is_none_or(|t| t.ggml_type != GgmlType::Q8_0 || t.dims[..2] != want) {
            return Err(err("`token_embd.weight` must be Q8_0, a row a token"));
        }
        let engram = match &hy.engram {
            None => None,
            Some(engram) => Some((engram.clone(), Self::table(file, engram, hy.engram_store)?)),
        };
        Ok(Self {
            file: Arc::clone(file),
            token_row: hidden / 32 * 34,
            engram,
        })
    }

    fn table(file: &GgufFile, engram: &Hy4Engram, store: EngramStore) -> Res<Table> {
        let ty = file.tensor(hy4::ENGRAM_TABLE).map(|t| t.ggml_type);
        let bytes = file.tensor_bytes(hy4::ENGRAM_TABLE).unwrap_or(&[]);
        let expected = engram.table_rows * Self::table_row(engram) as u64;
        if ty != Some(GgmlType::Iq4Nl) || bytes.len() as u64 != expected {
            return Err(err("the n-gram table must be IQ4_NL"));
        }
        match store {
            EngramStore::Device => Err(err("the n-gram table is not kept on a card")),
            EngramStore::Mapped => Ok(Table::Mapped),
            EngramStore::MappedPreload => {
                file.preload(bytes);
                Ok(Table::Mapped)
            }
            EngramStore::Host => {
                let mut copy = MmapMut::map_anon(bytes.len()).map_err(err)?;
                // A row is a page of its own to the translation buffers
                // otherwise: a hint, and none the worse refused.
                #[cfg(target_os = "linux")]
                let _ = copy.advise(memmap2::Advice::HugePage);
                for (to, from) in copy.chunks_mut(COPY_PIECE).zip(bytes.chunks(COPY_PIECE)) {
                    file.preload(from);
                    let part = from.len().div_ceil(THREADS);
                    std::thread::scope(|scope| {
                        for (to, from) in to.chunks_mut(part).zip(from.chunks(part)) {
                            scope.spawn(move || to.copy_from_slice(from));
                        }
                    });
                    // The file's pages are not to pile up beside the copy.
                    file.release_range(from);
                }
                Ok(Table::Copied(copy))
            }
        }
    }

    /// Bytes of one row of the n-gram table.
    fn table_row(engram: &Hy4Engram) -> usize {
        engram.row_dim as usize / 32 * 18
    }

    /// Everything the pass of `pieces` reads from the host, into `input`,
    /// whose buffers are used again.
    pub fn gather(&self, pieces: &[Piece<'_>], input: &mut Input) {
        let segments: Vec<Segment> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| Segment {
                sequence: i as u32,
                start: p.start as u32,
                rows: (p.tokens.len() - p.start) as u32,
            })
            .collect();
        let pass = Pass::new(&segments);
        let rows = pass.rows();
        input.rows = rows;
        input.positions.clear();
        let at = pass
            .table()
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|row| [row[0]; 3]);
        input.positions.extend(at);
        input.pass = Some(pass);

        let embedding = self.file.tensor_bytes("token_embd.weight");
        let embedding = embedding.expect("checked at load");
        input.tokens.clear();
        for piece in pieces {
            for &token in &piece.tokens[piece.start..] {
                let at = token as usize * self.token_row;
                input
                    .tokens
                    .extend_from_slice(&embedding[at..at + self.token_row]);
            }
        }

        let Some((engram, table)) = &self.engram else {
            return;
        };
        let (table, mapped) = match table {
            Table::Copied(copy) => (&copy[..], false),
            Table::Mapped => {
                let bytes = self.file.tensor_bytes(hy4::ENGRAM_TABLE);
                (bytes.expect("checked at load"), true)
            }
        };
        // Which piece and which of its tokens each row of the pass is.
        let of_row: Vec<(usize, usize)> = pieces
            .iter()
            .enumerate()
            .flat_map(|(i, p)| (p.start..p.tokens.len()).map(move |at| (i, at)))
            .collect();
        let modules = engram.layers.len();
        let (heads, row_bytes) = (engram.heads(), Self::table_row(engram));
        input.live.clear();
        input.live.resize(rows, 0);
        input.engram.resize_with(modules, Vec::new);
        for (module, out) in input.engram.iter_mut().enumerate() {
            out.resize(rows * heads * row_bytes, 0);
            let part = match rows < PARALLEL_POSITIONS {
                true => rows.max(1),
                false => rows.div_ceil(THREADS),
            };
            let fill = |of_row: &[(usize, usize)], out: &mut [u8], live: &mut [i32]| {
                let mut window = [None; 8];
                let window = &mut window[..engram.ngram as usize];
                let mut ids = vec![0u32; heads * of_row.len()];
                for ((&(piece, at), ids), live) in
                    of_row.iter().zip(ids.chunks_mut(heads)).zip(live)
                {
                    let tokens = pieces[piece].tokens;
                    for (back, slot) in window.iter_mut().enumerate() {
                        *slot = at.checked_sub(back).map(|at| tokens[at] as u32);
                    }
                    *live = i32::from(engram.rows(module, window, ids));
                }
                let row = |&id: &u32| &table[id as usize * row_bytes..][..row_bytes];
                if mapped {
                    self.file.prefetch(ids.iter().map(row));
                }
                for (out, id) in out.chunks_exact_mut(row_bytes).zip(&ids) {
                    out.copy_from_slice(row(id));
                }
            };
            let parts = of_row
                .chunks(part)
                .zip(out.chunks_mut(part * heads * row_bytes))
                .zip(input.live.chunks_mut(part));
            if rows < PARALLEL_POSITIONS {
                parts.for_each(|((of_row, out), live)| fill(of_row, out, live));
            } else {
                std::thread::scope(|scope| {
                    for ((of_row, out), live) in parts {
                        scope.spawn(move || fill(of_row, out, live));
                    }
                });
            }
        }
    }
}
