//! GGUF v3 container: header, metadata key-value store, and tensor
//! directory, backed by a memory map.
//!
//! Layout transcribed from the format comment at the top of
//! `ggml/src/gguf.cpp` (upstream llama.cpp, `/home/nixabe/llama.cpp`) and
//! cross-checked against the field-by-field reader in
//! `gguf_init_from_reader` in that same file:
//!
//! 1. Magic `"GGUF"` (4 bytes, no nul).
//! 2. Version (`u32`). Only `3` is accepted here — v1 is long dead upstream
//!    and there is no v2 in the wild for this model family.
//! 3. Tensor count, KV count (`i64` each — GGUF stores counts signed even
//!    though they can never legitimately be negative; a negative value here
//!    is itself a corruption signal, so it is rejected rather than cast).
//! 4. `n_kv` key-value pairs: `string` key, `i32` type tag, then either one
//!    value of that type or (if the tag is `ARRAY`) an element type tag, a
//!    `u64` count, then that many elements.
//! 5. `n_tensors` tensor info records: `string` name, `u32` dimension count
//!    (≤ 4), that many `i64` dimensions, `i32` ggml type, `u64` offset
//!    relative to the data section.
//! 6. The data section, starting at the metadata end padded up to
//!    `general.alignment` (a `u32` KV, default 32 — `GGUF_DEFAULT_ALIGNMENT`
//!    in `gguf.h`). Each tensor's absolute file offset is
//!    `data_section_start + info.offset`.

use std::collections::HashMap;
use std::path::Path;

use memmap2::Mmap;

use crate::error::GgufError;
use crate::reader::Cursor;
use crate::tensor::TensorInfo;
use crate::types::GgmlType;
use crate::value::{GgufArray, GgufValue};

/// Default alignment when `general.alignment` is absent, per
/// `GGUF_DEFAULT_ALIGNMENT` in `ggml/include/gguf.h`.
const DEFAULT_ALIGNMENT: u32 = 32;

const GGUF_VERSION: u32 = 3;

/// Bytes [`GgufFile::preload`] asks for and reads at once.
const PRELOAD_PIECE: usize = 64 << 20;

/// Step at which [`GgufFile::preload`] reads a piece: no page is smaller.
const PRELOAD_STRIDE: usize = 4096;

/// The byte source backing a parsed file: a memory map for real files, or an
/// owned buffer for in-memory round-trip tests. Parsing is identical either
/// way — only how the bytes got there differs.
enum Backing {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    /// Take a mapping's pages out of this process's resident set. See
    /// [`GgufFile::release_resident`].
    fn release_resident(&self) {
        if let Self::Mmap(m) = self {
            self.release_range(0, m.len());
        }
    }

    /// Take the pages of `len` bytes from `offset` (inside the mapping) out
    /// of the resident set: every page the range touches, so a neighbour's
    /// bytes on a shared page fault back in if read.
    fn release_range(&self, offset: usize, len: usize) {
        let Self::Mmap(m) = self else {
            return;
        };
        if len == 0 {
            return;
        }
        #[cfg(windows)]
        {
            unsafe extern "system" {
                fn VirtualUnlock(address: *const core::ffi::c_void, size: usize) -> i32;
            }
            // SAFETY: the range is inside this live mapping. On pages that
            // are not locked the call only removes them from the working
            // set, and fails with ERROR_NOT_LOCKED, which is expected and
            // ignored.
            unsafe { VirtualUnlock(m.as_ptr().add(offset).cast(), len) };
        }
        #[cfg(unix)]
        {
            // SAFETY: a read-only file mapping: MADV_DONTNEED drops the
            // resident pages, and a later read faults them back in from the
            // file, unchanged.
            let _ = unsafe {
                m.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, offset, len)
            };
        }
    }

    /// Where `range` starts in this backing's mapping, if it lies wholly
    /// inside it.
    fn offset_of(&self, range: &[u8]) -> Option<usize> {
        let Self::Mmap(m) = self else {
            return None;
        };
        let start = (range.as_ptr() as usize).checked_sub(m.as_ptr() as usize)?;
        (start + range.len() <= m.len()).then_some(start)
    }
}

/// Ranges one `PrefetchVirtualMemory` call takes from [`GgufFile::prefetch`].
#[cfg(windows)]
const PREFETCH_BATCH: usize = 256;

/// `WIN32_MEMORY_RANGE_ENTRY`.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct MemoryRange {
    address: *const core::ffi::c_void,
    bytes: usize,
}

#[cfg(windows)]
fn prefetch_ranges(ranges: &[MemoryRange]) {
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn PrefetchVirtualMemory(
            process: *mut core::ffi::c_void,
            entries: usize,
            ranges: *const MemoryRange,
            flags: u32,
        ) -> i32;
    }
    if ranges.is_empty() {
        return;
    }
    // SAFETY: every range lies inside a live read-only mapping of this
    // process (checked by the caller); the call only reads them in. A
    // failure leaves the pages to be faulted in on first touch, as without
    // it, so its result is ignored.
    unsafe { PrefetchVirtualMemory(GetCurrentProcess(), ranges.len(), ranges.as_ptr(), 0) };
}

impl std::ops::Deref for Backing {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(v) => v,
        }
    }
}

/// A parsed GGUF file: header, full metadata store, tensor directory, and
/// zero-copy access to each tensor's raw bytes.
///
/// Holds no owned copy of tensor data — [`Self::open`] memory-maps the file,
/// so loading a 32 GB checkpoint touches only the pages the OS needs for the
/// metadata scan plus whatever tensors are later read.
///
/// A split GGUF (`split.count` above one) is opened from its first shard and
/// presents one tensor directory over all of them.
pub struct GgufFile {
    /// One backing per shard, the primary first. A file that is not split
    /// has exactly one.
    shards: Vec<Backing>,
    version: u32,
    alignment: u32,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    /// Where each tensor's bytes are: its shard and its absolute offset in
    /// that shard (the shard's data-section start plus the tensor's own
    /// offset). Parallel to `tensors`.
    locations: Vec<(usize, u64)>,
}

/// The directory of one parsed shard, bounds-checked against its length.
struct Shard {
    backing: Backing,
    parsed: Parsed,
}

impl GgufFile {
    /// Ask the OS to take every mapped page of the file out of this
    /// process's resident set, once a loader has copied what it needed
    /// elsewhere. The bytes stay readable: a later read faults its page back
    /// in, from the OS's file cache while it still holds it, else from the
    /// disk.
    ///
    /// A file read once to upload its weights otherwise stays resident at
    /// its whole size, and crowds out of memory the pages a server still
    /// reads through the mapping (a table read a few rows at a time). On
    /// Windows this is `VirtualUnlock` on unlocked pages, which only trims
    /// them from the working set; on Unix `MADV_DONTNEED`. Does nothing for
    /// a file parsed from memory.
    pub fn release_resident(&self) {
        for backing in &self.shards {
            backing.release_resident();
        }
    }

    /// [`Self::release_resident`] for one range of the file's bytes, such as
    /// a tensor a loader has just copied elsewhere: released as the load
    /// goes, the file's pages never pile up in the working set, where on a
    /// host with less memory than the file and the copies together they
    /// push the copies themselves out to the page file. A range wholly
    /// inside none of the file's mappings is ignored.
    pub fn release_range(&self, range: &[u8]) {
        if let Some((backing, offset)) = self
            .shards
            .iter()
            .find_map(|b| b.offset_of(range).map(|at| (b, at)))
        {
            backing.release_range(offset, range.len());
        }
    }

    /// Ask the OS to start reading these ranges of the file into memory, all
    /// at once, ahead of the reads that will touch them.
    ///
    /// A table read a few scattered rows at a time through the mapping
    /// otherwise faults each row's page in on first touch, one after another:
    /// on a cold cache, one disk round trip per row. Asked for together, the
    /// reads are issued concurrently (Windows' `PrefetchVirtualMemory`, a
    /// batch of ranges per call; `madvise(MADV_WILLNEED)` on Unix). A range
    /// not wholly inside one of the file's mappings — a file parsed from
    /// memory, or bytes from elsewhere — is skipped. Only a hint: nothing is
    /// read that a later touch would not read anyway, and a failure is
    /// ignored. Allocates nothing.
    pub fn prefetch<'a>(&self, ranges: impl IntoIterator<Item = &'a [u8]>) {
        #[cfg(windows)]
        let (mut batch, mut queued) = (
            [MemoryRange {
                address: core::ptr::null(),
                bytes: 0,
            }; PREFETCH_BATCH],
            0usize,
        );
        for range in ranges {
            if range.is_empty() {
                continue;
            }
            let Some((_backing, _offset)) = self
                .shards
                .iter()
                .find_map(|b| b.offset_of(range).map(|at| (b, at)))
            else {
                continue;
            };
            #[cfg(windows)]
            {
                batch[queued] = MemoryRange {
                    address: range.as_ptr().cast(),
                    bytes: range.len(),
                };
                queued += 1;
                if queued == PREFETCH_BATCH {
                    prefetch_ranges(&batch);
                    queued = 0;
                }
            }
            #[cfg(unix)]
            if let Backing::Mmap(m) = _backing {
                let _ = m.advise_range(memmap2::Advice::WillNeed, _offset, range.len());
            }
        }
        #[cfg(windows)]
        prefetch_ranges(&batch[..queued]);
    }

    /// Read `range` of the file into the OS's file cache now, not at the
    /// first touch of each page, and leave it out of this process's resident
    /// set ([`Self::release_range`]).
    ///
    /// For a table a server reads a few scattered rows at a time through the
    /// mapping: read cold, the first requests to touch it wait on the disk a
    /// page at a time. Read here, those reads are soft faults on the file
    /// cache, which every process and every mapping of the same file shares
    /// — one copy however many map it. The cache is the OS's: under memory
    /// pressure it may drop the pages again, and a later read goes back to
    /// the disk. Read a piece at a time, each piece asked for whole first
    /// ([`Self::prefetch`]), so the reads are large and concurrent and the
    /// pages never pile up in the working set. A range not wholly inside one
    /// of the file's mappings is ignored. Allocates nothing.
    pub fn preload(&self, range: &[u8]) {
        if !self.shards.iter().any(|b| b.offset_of(range).is_some()) {
            return;
        }
        for piece in range.chunks(PRELOAD_PIECE) {
            self.prefetch([piece]);
            // One read a page: a step no larger than the smallest page
            // touches every page it crosses, and the last byte the page
            // the steps end short of.
            for at in (0..piece.len()).step_by(PRELOAD_STRIDE) {
                std::hint::black_box(piece[at]);
            }
            if let Some(last) = piece.last() {
                std::hint::black_box(*last);
            }
            self.release_range(piece);
        }
    }

    /// Memory-map and parse the GGUF file at `path`.
    ///
    /// # Safety of the underlying mmap
    ///
    /// `memmap2::Mmap::map` is unsafe because the OS cannot guarantee the
    /// file isn't truncated or mutated by another process while mapped; a
    /// concurrent truncation can raise `SIGBUS` on access. This is the
    /// standard tradeoff for loading multi-gigabyte model weights without
    /// copying them into process memory first, and matches how llama.cpp
    /// itself maps GGUF files.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref();
        let primary = Self::map_shard(path)?;
        let count = split_field(&primary.parsed.metadata, "split.count")?.unwrap_or(1);
        if count <= 1 {
            return Self::from_shards(vec![primary]);
        }
        // llama.cpp's `gguf-split` writes shard `i` of `n` as
        // `<prefix>-%05d-of-%05d.gguf` (`llama_split_path`,
        // `src/llama.cpp`), and loads the set from the first one alone.
        let no = split_field(&primary.parsed.metadata, "split.no")?.unwrap_or(0);
        if no != 0 {
            return Err(GgufError::Split(format!(
                "this is shard {} of {count}; open the first shard",
                no + 1
            )));
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| GgufError::Split("the path is not valid UTF-8".into()))?;
        let suffix = format!("-{:05}-of-{count:05}.gguf", 1);
        let prefix = name.strip_suffix(&suffix).ok_or_else(|| {
            GgufError::Split(format!(
                "the file declares {count} shards but is not named `*{suffix}`"
            ))
        })?;
        let mut shards = vec![primary];
        for i in 1..count {
            let sibling = path.with_file_name(format!("{prefix}-{:05}-of-{count:05}.gguf", i + 1));
            let shard = Self::map_shard(&sibling)
                .map_err(|e| GgufError::Split(format!("shard `{}`: {e}", sibling.display())))?;
            if split_field(&shard.parsed.metadata, "split.no")? != Some(i) {
                return Err(GgufError::Split(format!(
                    "`{}` does not declare itself shard {} of the set",
                    sibling.display(),
                    i + 1
                )));
            }
            shards.push(shard);
        }
        let declared = split_field(&shards[0].parsed.metadata, "split.tensors.count")?;
        let found: usize = shards.iter().map(|s| s.parsed.tensors.len()).sum();
        if let Some(declared) = declared
            && declared != found as u64
        {
            return Err(GgufError::Split(format!(
                "the shards hold {found} tensors, `split.tensors.count` says {declared}"
            )));
        }
        Self::from_shards(shards)
    }

    fn map_shard(path: &Path) -> Result<Shard, GgufError> {
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        Shard::new(Backing::Mmap(mmap))
    }

    /// Parse a GGUF file already fully in memory.
    ///
    /// Used by synthetic round-trip tests, which build a small buffer by
    /// hand rather than writing and mapping a temp file.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, GgufError> {
        Self::from_shards(vec![Shard::new(Backing::Owned(bytes))?])
    }

    /// One directory over every shard. Metadata, version and alignment are
    /// the primary's: a later shard carries only its `split.*` keys.
    fn from_shards(shards: Vec<Shard>) -> Result<Self, GgufError> {
        let mut backings = Vec::with_capacity(shards.len());
        let mut tensors = Vec::new();
        let mut locations = Vec::new();
        let mut tensor_index = HashMap::new();
        let mut head = None;
        for (index, shard) in shards.into_iter().enumerate() {
            let Parsed {
                version,
                alignment,
                metadata,
                tensors: shard_tensors,
                data_offset,
            } = shard.parsed;
            for t in shard_tensors {
                if tensor_index.insert(t.name.clone(), tensors.len()).is_some() {
                    return Err(GgufError::DuplicateTensor(t.name));
                }
                locations.push((index, data_offset + t.offset));
                tensors.push(t);
            }
            if index == 0 {
                head = Some((version, alignment, metadata));
            }
            backings.push(shard.backing);
        }
        let (version, alignment, metadata) = head.expect("at least one shard");
        Ok(Self {
            shards: backings,
            version,
            alignment,
            metadata,
            tensors,
            tensor_index,
            locations,
        })
    }

    /// How many files back this model: one unless it is a split GGUF.
    pub fn n_shards(&self) -> usize {
        self.shards.len()
    }

    /// GGUF format version. Always `3` — see `GGUF_VERSION`.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Data-section alignment in bytes (`general.alignment`, default 32).
    pub fn alignment(&self) -> u32 {
        self.alignment
    }

    /// Number of metadata key-value pairs.
    pub fn n_kv(&self) -> usize {
        self.metadata.len()
    }

    /// Number of tensors in the directory.
    pub fn n_tensors(&self) -> usize {
        self.tensors.len()
    }

    /// All tensor directory entries, in file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Look up a tensor's directory entry by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Zero-copy view of a tensor's raw (still-quantized) bytes.
    ///
    /// The returned slice borrows directly from the memory map (or owned
    /// buffer); no data is copied. Bounds were already validated at load
    /// time in `Self::from_backing`, so this indexing cannot panic.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let index = *self.tensor_index.get(name)?;
        let (shard, start) = self.locations[index];
        let start = start as usize;
        let end = start + self.tensors[index].n_bytes as usize;
        Some(&self.shards[shard][start..end])
    }

    /// Iterate all metadata keys.
    pub fn metadata_keys(&self) -> impl Iterator<Item = &str> {
        self.metadata.keys().map(String::as_str)
    }

    /// Fetch a metadata value without asserting its type.
    ///
    /// The typed accessors below are the ergonomic path when the caller
    /// knows the GGUF key schema. This one exists for callers that must
    /// handle whatever type the file actually carries — model loaders
    /// tolerating `u32`/`u64` drift across converter versions, and
    /// diagnostics that dump keys they have no schema for.
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    /// Fetch a `u32`-typed metadata value.
    ///
    /// Returns `None` both when the key is absent and when it is present
    /// with a different type — this is a convenience accessor for callers
    /// who know the expected type from the GGUF key schema, not a general
    /// coercion.
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        match self.metadata.get(key)? {
            GgufValue::U32(v) => Some(*v),
            _ => None,
        }
    }

    /// Fetch a `u64`-typed metadata value.
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        match self.metadata.get(key)? {
            GgufValue::U64(v) => Some(*v),
            _ => None,
        }
    }

    /// Fetch an `f32`-typed metadata value.
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key)? {
            GgufValue::F32(v) => Some(*v),
            _ => None,
        }
    }

    /// Fetch a `string`-typed metadata value.
    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key)? {
            GgufValue::String(v) => Some(v.as_str()),
            _ => None,
        }
    }

    /// Fetch a `string[]`-typed metadata value.
    pub fn get_string_array(&self, key: &str) -> Option<&[String]> {
        match self.metadata.get(key)? {
            GgufValue::Array(GgufArray::String(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Fetch a `bool[]`-typed metadata value.
    pub fn get_bool_array(&self, key: &str) -> Option<&[bool]> {
        match self.metadata.get(key)? {
            GgufValue::Array(GgufArray::Bool(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Fetch an integer array of any width as `u64`.
    ///
    /// `None` when the key is absent, is not an integer array, or holds a
    /// negative element. Converters differ in the width they write a list of
    /// counts or offsets at, so a reader that wants the numbers asks here
    /// rather than for one width.
    pub fn get_uint_array(&self, key: &str) -> Option<Vec<u64>> {
        fn widen<T: Copy + TryInto<u64>>(v: &[T]) -> Option<Vec<u64>> {
            v.iter().map(|&x| x.try_into().ok()).collect()
        }
        match self.metadata.get(key)? {
            GgufValue::Array(a) => match a {
                GgufArray::U8(v) => widen(v),
                GgufArray::I8(v) => widen(v),
                GgufArray::U16(v) => widen(v),
                GgufArray::I16(v) => widen(v),
                GgufArray::U32(v) => widen(v),
                GgufArray::I32(v) => widen(v),
                GgufArray::U64(v) => widen(v),
                GgufArray::I64(v) => widen(v),
                _ => None,
            },
            _ => None,
        }
    }

    /// Fetch an `i32[]`-typed metadata value.
    pub fn get_i32_array(&self, key: &str) -> Option<&[i32]> {
        match self.metadata.get(key)? {
            GgufValue::Array(GgufArray::I32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }
}

impl Shard {
    fn new(backing: Backing) -> Result<Self, GgufError> {
        let parsed = parse(&backing)?;
        let file_len = backing.len() as u64;
        for t in &parsed.tensors {
            let start = parsed
                .data_offset
                .checked_add(t.offset)
                .ok_or_else(|| GgufError::OffsetOverflow(t.name.clone()))?;
            let end = start
                .checked_add(t.n_bytes)
                .ok_or_else(|| GgufError::OffsetOverflow(t.name.clone()))?;
            if end > file_len {
                return Err(GgufError::TensorOutOfBounds {
                    name: t.name.clone(),
                    start,
                    end,
                    file_len,
                });
            }
        }
        Ok(Self { backing, parsed })
    }
}

/// A `split.*` count, which `gguf-split` writes as `u16` or `i32`.
fn split_field(metadata: &HashMap<String, GgufValue>, key: &str) -> Result<Option<u64>, GgufError> {
    let bad = || GgufError::Split(format!("`{key}` is not a non-negative integer"));
    Ok(Some(match metadata.get(key) {
        None => return Ok(None),
        Some(GgufValue::U16(v)) => u64::from(*v),
        Some(GgufValue::U32(v)) => u64::from(*v),
        Some(GgufValue::U64(v)) => *v,
        Some(GgufValue::I32(v)) => u64::try_from(*v).map_err(|_| bad())?,
        Some(GgufValue::I64(v)) => u64::try_from(*v).map_err(|_| bad())?,
        Some(_) => return Err(bad()),
    }))
}

struct Parsed {
    version: u32,
    alignment: u32,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<TensorInfo>,
    data_offset: u64,
}

fn parse(bytes: &[u8]) -> Result<Parsed, GgufError> {
    let mut cur = Cursor::new(bytes);

    let magic = cur.bytes4("magic")?;
    if &magic != b"GGUF" {
        return Err(GgufError::BadMagic(magic));
    }

    let version = cur.u32()?;
    if version != GGUF_VERSION {
        return Err(GgufError::UnsupportedVersion(version));
    }

    let n_tensors = cur.i64()?;
    if n_tensors < 0 {
        return Err(GgufError::NegativeCount {
            field: "tensor",
            value: n_tensors,
        });
    }
    let n_kv = cur.i64()?;
    if n_kv < 0 {
        return Err(GgufError::NegativeCount {
            field: "kv",
            value: n_kv,
        });
    }

    let mut metadata = HashMap::with_capacity(cur.safe_capacity_hint(n_kv as u64));
    for _ in 0..n_kv {
        let key = cur.string()?;
        let value = read_value(&mut cur)?;
        if metadata.insert(key.clone(), value).is_some() {
            return Err(GgufError::DuplicateKey(key));
        }
    }

    let alignment = match metadata.get("general.alignment") {
        Some(GgufValue::U32(a)) => *a,
        Some(_) => return Err(GgufError::BadAlignmentType),
        None => DEFAULT_ALIGNMENT,
    };
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(GgufError::BadAlignment(alignment));
    }

    let mut tensors = Vec::with_capacity(cur.safe_capacity_hint(n_tensors as u64));
    let mut seen_names = HashMap::with_capacity(tensors.capacity());
    for _ in 0..n_tensors {
        let name = cur.string()?;
        if seen_names.insert(name.clone(), ()).is_some() {
            return Err(GgufError::DuplicateTensor(name));
        }

        let n_dims = cur.u32()?;
        if n_dims > 4 {
            return Err(GgufError::TooManyDimensions { name, n_dims });
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            let d = cur.i64()?;
            if d <= 0 {
                return Err(GgufError::ZeroDimension { name });
            }
            dims.push(d as u64);
        }

        let raw_type = cur.i32()?;
        let ggml_type = GgmlType::try_from(raw_type)?;

        let offset = cur.u64()?;

        let n_elements: u64 = dims.iter().product();
        let n_bytes = ggml_type.bytes_for_elements(n_elements).map_err(|_| {
            GgufError::UnalignedElementCount {
                name: name.clone(),
                ty: ggml_type,
                elements: n_elements,
                block_size: ggml_type.block_size(),
            }
        })?;

        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
            n_elements,
            n_bytes,
        });
    }

    let meta_end = cur.pos();
    let data_offset = align_up(meta_end, u64::from(alignment));

    Ok(Parsed {
        version,
        alignment,
        metadata,
        tensors,
        data_offset,
    })
}

fn align_up(value: u64, alignment: u64) -> u64 {
    debug_assert!(alignment.is_power_of_two());
    (value + alignment - 1) & !(alignment - 1)
}

fn read_value(cur: &mut Cursor) -> Result<GgufValue, GgufError> {
    let type_tag = cur.i32()?;
    read_typed_value(cur, type_tag)
}

fn read_typed_value(cur: &mut Cursor, type_tag: i32) -> Result<GgufValue, GgufError> {
    Ok(match type_tag {
        0 => GgufValue::U8(cur.u8()?),
        1 => GgufValue::I8(cur.i8()?),
        2 => GgufValue::U16(cur.u16()?),
        3 => GgufValue::I16(cur.i16()?),
        4 => GgufValue::U32(cur.u32()?),
        5 => GgufValue::I32(cur.i32()?),
        6 => GgufValue::F32(cur.f32()?),
        7 => GgufValue::Bool(cur.bool_()?),
        8 => GgufValue::String(cur.string()?),
        9 => {
            let elem_tag = cur.i32()?;
            let n = cur.u64()?;
            read_array(cur, elem_tag, n)?
        }
        10 => GgufValue::U64(cur.u64()?),
        11 => GgufValue::I64(cur.i64()?),
        12 => GgufValue::F64(cur.f64()?),
        other => return Err(GgufError::UnknownValueType(other)),
    })
}

macro_rules! read_array_of {
    ($cur:expr, $n:expr, $read:ident, $variant:path) => {{
        let cap = $cur.safe_capacity_hint($n);
        let mut v = Vec::with_capacity(cap);
        for _ in 0..$n {
            v.push($cur.$read()?);
        }
        $variant(v)
    }};
}

fn read_array(cur: &mut Cursor, elem_tag: i32, n: u64) -> Result<GgufValue, GgufError> {
    let arr = match elem_tag {
        0 => read_array_of!(cur, n, u8, GgufArray::U8),
        1 => read_array_of!(cur, n, i8, GgufArray::I8),
        2 => read_array_of!(cur, n, u16, GgufArray::U16),
        3 => read_array_of!(cur, n, i16, GgufArray::I16),
        4 => read_array_of!(cur, n, u32, GgufArray::U32),
        5 => read_array_of!(cur, n, i32, GgufArray::I32),
        6 => read_array_of!(cur, n, f32, GgufArray::F32),
        7 => read_array_of!(cur, n, bool_, GgufArray::Bool),
        8 => read_array_of!(cur, n, string, GgufArray::String),
        9 => return Err(GgufError::NestedArray),
        10 => read_array_of!(cur, n, u64, GgufArray::U64),
        11 => read_array_of!(cur, n, i64, GgufArray::I64),
        12 => read_array_of!(cur, n, f64, GgufArray::F64),
        other => return Err(GgufError::UnknownValueType(other)),
    };
    Ok(GgufValue::Array(arr))
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- Synthetic GGUF byte-buffer builder -------------------------------
    //
    // Builds a minimal but structurally real GGUF v3 buffer by hand, per the
    // layout documented at the top of this file, so parsing can be
    // round-tripped without needing a file on disk.

    struct Builder {
        buf: Vec<u8>,
        n_kv: u64,
        n_tensors: u64,
        kv: Vec<u8>,
        tensor_info: Vec<u8>,
        tensor_data: Vec<u8>,
        alignment: u32,
    }

    impl Builder {
        fn new() -> Self {
            Self {
                buf: Vec::new(),
                n_kv: 0,
                n_tensors: 0,
                kv: Vec::new(),
                tensor_info: Vec::new(),
                tensor_data: Vec::new(),
                alignment: DEFAULT_ALIGNMENT,
            }
        }

        fn push_string(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }

        fn kv_u32(mut self, key: &str, val: u32) -> Self {
            Self::push_string(&mut self.kv, key);
            self.kv.extend_from_slice(&4i32.to_le_bytes());
            self.kv.extend_from_slice(&val.to_le_bytes());
            self.n_kv += 1;
            self
        }

        fn kv_f32(mut self, key: &str, val: f32) -> Self {
            Self::push_string(&mut self.kv, key);
            self.kv.extend_from_slice(&6i32.to_le_bytes());
            self.kv.extend_from_slice(&val.to_le_bytes());
            self.n_kv += 1;
            self
        }

        fn kv_str(mut self, key: &str, val: &str) -> Self {
            Self::push_string(&mut self.kv, key);
            self.kv.extend_from_slice(&8i32.to_le_bytes());
            Self::push_string(&mut self.kv, val);
            self.n_kv += 1;
            self
        }

        fn kv_string_array(mut self, key: &str, vals: &[&str]) -> Self {
            Self::push_string(&mut self.kv, key);
            self.kv.extend_from_slice(&9i32.to_le_bytes()); // ARRAY
            self.kv.extend_from_slice(&8i32.to_le_bytes()); // elem type: STRING
            self.kv
                .extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                Self::push_string(&mut self.kv, v);
            }
            self.n_kv += 1;
            self
        }

        fn kv_u32_array(mut self, key: &str, vals: &[u32]) -> Self {
            Self::push_string(&mut self.kv, key);
            self.kv.extend_from_slice(&9i32.to_le_bytes());
            self.kv.extend_from_slice(&4i32.to_le_bytes());
            self.kv
                .extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                self.kv.extend_from_slice(&v.to_le_bytes());
            }
            self.n_kv += 1;
            self
        }

        /// Add a tensor with `n_elements` of `ty`, filled with zero bytes,
        /// aligned per `self.alignment`.
        fn tensor(mut self, name: &str, dims: &[u64], ty: GgmlType) -> Self {
            Self::push_string(&mut self.tensor_info, name);
            self.tensor_info
                .extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                self.tensor_info
                    .extend_from_slice(&(d as i64).to_le_bytes());
            }
            self.tensor_info
                .extend_from_slice(&(ty as i32).to_le_bytes());

            let n_elements: u64 = dims.iter().product();
            // Some negative tests deliberately pass an element count that
            // isn't a whole number of blocks; the parser is what's supposed
            // to reject that; the builder just needs *some* number of bytes
            // to write so the file has a well-formed data section.
            let n_bytes = ty.bytes_for_elements(n_elements).unwrap_or(0);

            // pad tensor_data up to alignment before recording this offset
            let pad = (self.alignment as u64
                - (self.tensor_data.len() as u64 % self.alignment as u64))
                % self.alignment as u64;
            self.tensor_data
                .extend(std::iter::repeat_n(0u8, pad as usize));

            let offset = self.tensor_data.len() as u64;
            self.tensor_info.extend_from_slice(&offset.to_le_bytes());
            self.tensor_data
                .extend(std::iter::repeat_n(0xABu8, n_bytes as usize));

            self.n_tensors += 1;
            self
        }

        fn build(mut self) -> Vec<u8> {
            self.buf.extend_from_slice(b"GGUF");
            self.buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
            self.buf
                .extend_from_slice(&(self.n_tensors as i64).to_le_bytes());
            self.buf
                .extend_from_slice(&(self.n_kv as i64).to_le_bytes());
            self.buf.extend_from_slice(&self.kv);
            self.buf.extend_from_slice(&self.tensor_info);

            let meta_end = self.buf.len() as u64;
            let padded = align_up(meta_end, self.alignment as u64);
            self.buf
                .extend(std::iter::repeat_n(0u8, (padded - meta_end) as usize));
            self.buf.extend_from_slice(&self.tensor_data);
            self.buf
        }
    }

    #[test]
    fn round_trips_header_metadata_and_tensors() {
        let bytes = Builder::new()
            .kv_u32("general.alignment", 32)
            .kv_str("general.architecture", "qwen35moe")
            .kv_u32("qwen35moe.block_count", 40)
            .kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6)
            .kv_string_array("tokenizer.ggml.tokens", &["a", "b", "c"])
            .kv_u32_array("some.array", &[1, 2, 3, 4])
            .tensor("blk.0.attn_norm.weight", &[2048], GgmlType::F32)
            .tensor(
                "blk.0.ffn_gate_exps.weight",
                &[2048, 512, 256],
                GgmlType::Q6K,
            )
            .build();

        let f = GgufFile::from_bytes(bytes).expect("parses");
        assert_eq!(f.version(), 3);
        assert_eq!(f.alignment(), 32);
        assert_eq!(f.n_kv(), 6);
        assert_eq!(f.n_tensors(), 2);

        assert_eq!(f.get_u32("general.alignment"), Some(32));
        assert_eq!(f.get_str("general.architecture"), Some("qwen35moe"));
        assert_eq!(f.get_u32("qwen35moe.block_count"), Some(40));
        assert!(
            (f.get_f32("qwen35moe.attention.layer_norm_rms_epsilon")
                .unwrap()
                - 1e-6)
                .abs()
                < 1e-12
        );
        assert_eq!(
            f.get_string_array("tokenizer.ggml.tokens"),
            Some(["a".to_string(), "b".to_string(), "c".to_string()].as_slice())
        );
        // type mismatch -> None, not a panic or a coerced value
        assert_eq!(f.get_u64("general.alignment"), None);
        assert_eq!(f.get_str("nonexistent.key"), None);

        let t0 = f.tensor("blk.0.attn_norm.weight").unwrap();
        assert_eq!(t0.dims, vec![2048]);
        assert_eq!(t0.ggml_type, GgmlType::F32);
        assert_eq!(t0.n_bytes, 2048 * 4);

        let t1 = f.tensor("blk.0.ffn_gate_exps.weight").unwrap();
        assert_eq!(t1.n_elements, 2048 * 512 * 256);
        assert_eq!(
            t1.n_bytes,
            (2048u64 * 512 * 256 / 256) * 210 // Q6_K: 256-elem blocks, 210 B/block
        );

        assert_eq!(
            f.tensor_bytes("blk.0.attn_norm.weight").unwrap().len(),
            t0.n_bytes as usize
        );
        assert_eq!(f.tensor("does.not.exist"), None);
        assert_eq!(f.tensor_bytes("does.not.exist"), None);
    }

    /// `GgufFile` deliberately doesn't derive `Debug` (its `Mmap` field
    /// doesn't either), so tests assert on the error via a match instead of
    /// `Result::unwrap_err`, which requires `T: Debug`.
    fn expect_err(bytes: Vec<u8>) -> GgufError {
        match GgufFile::from_bytes(bytes) {
            Ok(_) => panic!("expected parsing to fail, but it succeeded"),
            Err(e) => e,
        }
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = Builder::new().build();
        bytes[0] = b'X';
        assert!(matches!(expect_err(bytes), GgufError::BadMagic(_)));
    }

    #[test]
    fn rejects_unsupported_version() {
        let mut bytes = Builder::new().build();
        bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            expect_err(bytes),
            GgufError::UnsupportedVersion(2)
        ));
    }

    #[test]
    fn rejects_truncated_file() {
        let bytes = Builder::new()
            .kv_u32("general.alignment", 32)
            .tensor("t", &[32], GgmlType::F32)
            .build();
        // cut off partway through the tensor data blob
        let truncated = bytes[..bytes.len() - 16].to_vec();
        assert!(matches!(
            expect_err(truncated),
            GgufError::TensorOutOfBounds { .. }
        ));
    }

    #[test]
    fn rejects_truncated_header() {
        // not even a full header present
        let bytes = b"GGUF".to_vec();
        assert!(matches!(expect_err(bytes), GgufError::UnexpectedEof { .. }));
    }

    #[test]
    fn rejects_tensor_extending_past_eof() {
        // Build a valid file, then truncate the data section far short of
        // what the tensor directory promises, so the recorded offset
        // resolves past EOF.
        let mut bytes = Builder::new().tensor("t", &[32], GgmlType::F32).build();
        let cut = bytes.len() - 4;
        bytes.truncate(cut);
        assert!(matches!(
            expect_err(bytes),
            GgufError::TensorOutOfBounds { .. }
        ));
    }

    #[test]
    fn rejects_unaligned_element_count() {
        // Q6_K has a 256-element block; 100 elements is not a whole block.
        let bytes = Builder::new().tensor("t", &[100], GgmlType::Q6K).build();
        assert!(matches!(
            expect_err(bytes),
            GgufError::UnalignedElementCount { .. }
        ));
    }

    #[test]
    fn rejects_zero_dimension() {
        let bytes = Builder::new()
            .tensor("t", &[2048, 0], GgmlType::F32)
            .build();
        assert!(matches!(expect_err(bytes), GgufError::ZeroDimension { .. }));
    }

    #[test]
    fn rejects_duplicate_tensor_names() {
        let bytes = Builder::new()
            .tensor("t", &[32], GgmlType::F32)
            .tensor("t", &[32], GgmlType::F32)
            .build();
        assert!(matches!(expect_err(bytes), GgufError::DuplicateTensor(_)));
    }

    #[test]
    fn rejects_duplicate_metadata_keys() {
        let bytes = Builder::new().kv_u32("dup", 1).kv_u32("dup", 2).build();
        assert!(matches!(expect_err(bytes), GgufError::DuplicateKey(_)));
    }

    #[test]
    fn rejects_non_power_of_two_alignment() {
        let bytes = Builder::new().kv_u32("general.alignment", 3).build();
        assert!(matches!(expect_err(bytes), GgufError::BadAlignment(3)));
    }

    #[test]
    fn default_alignment_is_32_when_key_absent() {
        let bytes = Builder::new().tensor("t", &[32], GgmlType::F32).build();
        let f = GgufFile::from_bytes(bytes).unwrap();
        assert_eq!(f.alignment(), 32);
    }

    /// A directory holding a two-shard set named as `gguf-split` names it.
    fn split_dir(tag: &str, second_no: u32) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("llmcuda-gguf-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let first = Builder::new()
            .kv_str("general.architecture", "qwen4exp")
            .kv_u32("split.no", 0)
            .kv_u32("split.count", 2)
            .kv_u32("split.tensors.count", 2)
            .tensor("a", &[32], GgmlType::F32)
            .build();
        let second = Builder::new()
            .kv_u32("split.no", second_no)
            .kv_u32("split.count", 2)
            .tensor("per_layer_token_embd.weight", &[32, 4], GgmlType::Iq4Nl)
            .build();
        std::fs::write(dir.join("m-00001-of-00002.gguf"), first).unwrap();
        std::fs::write(dir.join("m-00002-of-00002.gguf"), second).unwrap();
        dir
    }

    #[test]
    fn a_split_file_opens_from_its_first_shard_as_one_directory() {
        let dir = split_dir("ok", 1);
        let f = GgufFile::open(dir.join("m-00001-of-00002.gguf")).expect("opens");
        assert_eq!(f.n_shards(), 2);
        assert_eq!(f.n_tensors(), 2);
        assert_eq!(f.get_str("general.architecture"), Some("qwen4exp"));
        assert_eq!(f.tensor_bytes("a").unwrap().len(), 128);
        let table = f.tensor_bytes("per_layer_token_embd.weight").unwrap();
        assert_eq!(table.len(), 4 * 18);
        assert!(table.iter().all(|&b| b == 0xAB));
        let later = GgufFile::open(dir.join("m-00002-of-00002.gguf"));
        assert!(matches!(later, Err(GgufError::Split(_))));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn prefetch_and_release_find_their_shard_and_keep_the_bytes() {
        let dir = split_dir("prefetch", 1);
        let f = GgufFile::open(dir.join("m-00001-of-00002.gguf")).expect("opens");
        let table = f.tensor_bytes("per_layer_token_embd.weight").unwrap();
        let row = &table[18..36];
        // A row of the second shard is found there and nowhere else; bytes
        // outside every mapping are in none.
        let found: Vec<bool> = f
            .shards
            .iter()
            .map(|b| b.offset_of(row).is_some())
            .collect();
        assert_eq!(found, [false, true]);
        let elsewhere = vec![0u8; 18];
        assert!(f.shards.iter().all(|b| b.offset_of(&elsewhere).is_none()));
        let past_end = &table[table.len() - 1..];
        assert!(f.shards[1].offset_of(past_end).is_some());
        // Hints only: the bytes read the same after either.
        f.prefetch([row, &elsewhere[..], &[][..], f.tensor_bytes("a").unwrap()]);
        f.release_range(row);
        f.release_range(&elsewhere);
        f.release_resident();
        assert!(table.iter().all(|&b| b == 0xAB));
        // A preload reads the range in and leaves the bytes as they were; a
        // range in no mapping, or empty, is ignored.
        f.preload(table);
        f.preload(row);
        f.preload(&elsewhere);
        f.preload(&[]);
        assert!(table.iter().all(|&b| b == 0xAB));
        drop(f);
        std::fs::remove_dir_all(dir).unwrap();
        // A file parsed from memory has no mapping to hint at.
        let bytes = Builder::new().tensor("t", &[32], GgmlType::F32).build();
        let memory = GgufFile::from_bytes(bytes).unwrap();
        let t = memory.tensor_bytes("t").unwrap();
        assert!(memory.shards[0].offset_of(t).is_none());
        memory.prefetch([t]);
        memory.preload(t);
        memory.release_range(t);
        memory.release_resident();
    }

    #[test]
    fn a_split_set_whose_shards_disagree_is_refused() {
        let dir = split_dir("bad", 0);
        let f = GgufFile::open(dir.join("m-00001-of-00002.gguf"));
        assert!(matches!(f, Err(GgufError::Split(_))));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
