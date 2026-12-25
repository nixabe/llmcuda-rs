//! What a pass reads from host memory: the rows of the token embedding and
//! of the n-gram table, gathered before it and uploaded as the file stores
//! them, and those of its images.
//!
//! None is on a card. A pass reads one row of the first a position, and
//! sixty-four of the second, which is a third of the file.

use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4::{Pass, Segment};
use llmcuda_gguf::{GgmlType, GgufFile, LockWhen};
use llmcuda_model::{EngramMapping, EngramStore, Hy4Config, Hy4Engram, ModelConfig, hy4};
use memmap2::MmapMut;
use parking_lot::{Mutex, MutexGuard};
use smallvec::SmallVec;

use super::images::HyImages;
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
    /// The sequence's images.
    pub images: &'a HyImages,
}

/// Consecutive rows of the images of an [`Input`], and where in the pass
/// they go in place of tokens'.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placed {
    pub from: usize,
    pub at: usize,
    pub count: usize,
}

/// The host's part of the model.
pub struct HostRows {
    file: Arc<GgufFile>,
    hidden: usize,
    /// Bytes of an embedded token's row.
    token_row: usize,
    engram: Option<(Hy4Engram, Table)>,
}

/// Page-locked host memory.
type Locked = <Cuda as Backend>::HostBuffer<u8>;

/// The n-gram rows of an [`Input`], held by who writes them.
pub type Ngrams<'a> = SmallVec<[MutexGuard<'a, Locked>; 4]>;

/// What the cards upload for one pass.
///
/// The rows of the two tables are megabytes, and in page-locked memory: from
/// any other a copy of that size waits for all its card was given before it.
/// A card reads them when it gets there, so they are not written over until
/// every card has.
///
/// The rows of the n-gram table come after the rest, while the cards are at
/// the layers before the first that hashes ([`HostRows::gather_ngrams`]).
pub struct Input {
    /// Rows of the pass.
    pub rows: usize,
    /// The sequence of each segment, by its index in the pass's list, and
    /// where the rows are in it.
    pub pass: Option<Pass>,
    /// `[rows][3]`: every row's time, row and column.
    pub positions: Vec<i32>,
    /// `[rows]` rows of the token embedding, of `token_row` bytes.
    pub tokens: Locked,
    pub token_row: usize,
    /// `[rows][heads]` rows of the table, for each hashing layer, and the
    /// bytes of a pass row's. One that is being gathered is held.
    pub engram: Vec<Mutex<Locked>>,
    pub engram_row: usize,
    /// Whether a row has an n-gram.
    pub live: Vec<i32>,
    /// `[rows][hidden]` for a model that reads images: the pass's rows of
    /// them, one after another, and where each run of them goes.
    images: Option<<Cuda as Backend>::HostBuffer<f32>>,
    pub placed: Vec<Placed>,
    /// Behind each card's uploads of these.
    uploaded: Vec<CudaEvent>,
}

impl Input {
    /// Card `rank`, whose stream is `stream`, was given its uploads.
    pub fn uploaded(&self, rank: usize, stream: &Arc<CudaStream>) -> Res<()> {
        Cuda::record_event(&self.uploaded[rank], stream).map_err(err)
    }

    /// Give a card, by its `stream`, the rows of hashing layer `module`, once
    /// they are gathered.
    pub fn upload_ngrams(
        &self,
        stream: &Arc<CudaStream>,
        module: usize,
        to: &mut [CudaSlice<u8>],
    ) -> Res<()> {
        let from = self.engram[module].lock();
        let bytes = self.rows * self.engram_row;
        Cuda::copy_from_pinned(stream, &from, 0, &mut to[module], 0, bytes).map_err(err)
    }

    /// Give a card, by its `stream`, the pass's rows of images, of `hidden`.
    pub fn upload_images(
        &self,
        stream: &Arc<CudaStream>,
        to: &mut CudaSlice<f32>,
        hidden: usize,
    ) -> Res<()> {
        let rows: usize = self.placed.iter().map(|p| p.count).sum();
        match &self.images {
            Some(from) if rows > 0 => {
                Cuda::copy_from_pinned(stream, from, 0, to, 0, rows * hidden).map_err(err)
            }
            _ => Ok(()),
        }
    }

    /// Hold every hashing layer's rows, to write them.
    pub fn hold(&self) -> Ngrams<'_> {
        self.engram.iter().map(Mutex::lock).collect()
    }

    /// Wait until every card has what it uploads.
    fn wait(&self) -> Res<()> {
        self.uploaded
            .iter()
            .try_for_each(|event| Cuda::synchronize_event(event).map_err(err))
    }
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
            hidden,
            token_row: hidden / 32 * 34,
            engram,
        })
    }

    /// Room for what the cards of `streams` upload for a pass of up to
    /// `rows`.
    pub fn input(&self, streams: &[Arc<CudaStream>], rows: usize) -> Res<Input> {
        let locked = |bytes: usize| {
            // SAFETY: any bits are a `u8`; a pass writes what it uploads.
            unsafe { Cuda::alloc_host::<u8>(streams[0].context(), bytes) }.map_err(err)
        };
        let engram = self.engram.as_ref().map(|(engram, _)| engram);
        let engram_row = engram.map_or(0, |e| e.heads() * Self::table_row(e));
        let modules = engram.map_or(0, |e| e.layers.len());
        let event = |stream: &Arc<CudaStream>| {
            Cuda::new_event(stream.context(), EventKind::Marker).map_err(err)
        };
        Ok(Input {
            rows: 0,
            pass: None,
            positions: Vec::with_capacity(rows * 3),
            tokens: locked(rows * self.token_row)?,
            token_row: self.token_row,
            engram: (0..modules)
                .map(|_| locked(rows * engram_row).map(Mutex::new))
                .collect::<Res<_>>()?,
            engram_row,
            live: Vec::with_capacity(rows),
            images: None,
            placed: Vec::new(),
            uploaded: streams.iter().map(event).collect::<Res<_>>()?,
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
            EngramStore::Mapped(EngramMapping { preload, lock }) => {
                if preload {
                    file.preload(bytes);
                }
                if lock {
                    let when = match preload {
                        true => LockWhen::Now,
                        false => LockWhen::AsRead,
                    };
                    file.lock(bytes, when).map_err(err)?;
                }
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

    /// What the pass of `pieces` reads from the host, but for the n-gram
    /// table's rows, into `input`, whose buffers are used again once the
    /// cards have what is there.
    pub fn gather(&self, pieces: &[Piece<'_>], input: &mut Input) -> Res<()> {
        input.wait()?;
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
        for p in pieces {
            p.images
                .turns(p.start..p.tokens.len(), &mut input.positions);
        }
        input.pass = Some(pass);
        self.gather_images(pieces, input)?;

        let embedding = self.file.tensor_bytes("token_embd.weight");
        let embedding = embedding.expect("checked at load");
        let tokens = pieces.iter().flat_map(|p| &p.tokens[p.start..]);
        let to = Cuda::host_slice_mut(&mut input.tokens).map_err(err)?;
        for (to, &token) in to.chunks_exact_mut(self.token_row).zip(tokens) {
            to.copy_from_slice(&embedding[token as usize * self.token_row..][..self.token_row]);
        }

        input.live.clear();
        if let Some((engram, _)) = &self.engram {
            let tokens = pieces.iter().flat_map(|p| &p.tokens[p.start..]);
            let live = tokens.map(|&token| i32::from(engram.hashes(token as u32)));
            input.live.extend(live);
        }
        Ok(())
    }

    /// Make room in `input` for the images' rows of a pass of up to `rows`.
    pub fn read_images(&self, stream: &Arc<CudaStream>, input: &mut Input, rows: usize) -> Res<()> {
        // SAFETY: any bits are an `f32`; a pass writes what it uploads.
        let room = unsafe { Cuda::alloc_host::<f32>(stream.context(), rows * self.hidden) };
        input.images = Some(room.map_err(err)?);
        Ok(())
    }

    /// The rows of images among the pass of `pieces`, where there are any.
    fn gather_images(&self, pieces: &[Piece<'_>], input: &mut Input) -> Res<()> {
        input.placed.clear();
        let (mut first, mut from) = (0, 0);
        for p in pieces {
            let positions = p.start..p.tokens.len();
            for overlap in p.images.overlaps(&positions, self.hidden) {
                let overlap = overlap.ok_or_else(|| err("an image whose rows are not here"))?;
                let Some(room) = &mut input.images else {
                    return Err(err("an image, and no projector was loaded"));
                };
                let room = Cuda::host_slice_mut(room).map_err(err)?;
                let to = &mut room[from * self.hidden..][..overlap.rows.len()];
                to.copy_from_slice(overlap.rows);
                let count = overlap.rows.len() / self.hidden;
                let at = first + overlap.at;
                input.placed.push(Placed { from, at, count });
                from += count;
            }
            first += positions.len();
        }
        Ok(())
    }

    /// The n-gram table's rows for the pass of `pieces` into `held`, each
    /// hashing layer's given up as soon as it is whole.
    pub fn gather_ngrams(&self, pieces: &[Piece<'_>], held: Ngrams<'_>) -> Res<()> {
        let Some((engram, table)) = &self.engram else {
            return Ok(());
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
        let rows = of_row.len();
        let (heads, row_bytes) = (engram.heads(), Self::table_row(engram));
        for (module, mut held) in held.into_iter().enumerate() {
            let out = Cuda::host_slice_mut(&mut held).map_err(err)?;
            let out = &mut out[..rows * heads * row_bytes];
            let part = match rows < PARALLEL_POSITIONS {
                true => rows.max(1),
                false => rows.div_ceil(THREADS),
            };
            let fill = |of_row: &[(usize, usize)], out: &mut [u8]| {
                let mut window = [None; 8];
                let window = &mut window[..engram.ngram as usize];
                let mut ids = vec![0u32; heads * of_row.len()];
                for (&(piece, at), ids) in of_row.iter().zip(ids.chunks_mut(heads)) {
                    let tokens = pieces[piece].tokens;
                    for (back, slot) in window.iter_mut().enumerate() {
                        *slot = at.checked_sub(back).map(|at| tokens[at] as u32);
                    }
                    engram.rows(module, window, ids);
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
                .zip(out.chunks_mut(part * heads * row_bytes));
            if rows < PARALLEL_POSITIONS {
                parts.for_each(|(of_row, out)| fill(of_row, out));
            } else {
                std::thread::scope(|scope| {
                    for (of_row, out) in parts {
                        scope.spawn(move || fill(of_row, out));
                    }
                });
            }
        }
        Ok(())
    }
}
