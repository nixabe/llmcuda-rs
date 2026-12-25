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
        let pad = (self.alignment as u64 - (self.tensor_data.len() as u64 % self.alignment as u64))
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

/// What the OS says is locked of the mapping that `at` lies in, in KiB.
#[cfg(target_os = "linux")]
fn locked(at: usize) -> usize {
    let maps = std::fs::read_to_string("/proc/self/smaps").unwrap();
    let mut inside = false;
    for line in maps.lines() {
        let word = line.split(' ').next().unwrap();
        if let Some((from, to)) = word.split_once('-') {
            let of = |s| usize::from_str_radix(s, 16);
            if let (Ok(from), Ok(to)) = (of(from), of(to)) {
                inside = (from..to).contains(&at);
            }
        } else if inside && word == "Locked:" {
            return line.split_whitespace().nth(1).unwrap().parse().unwrap();
        }
    }
    0
}

#[test]
#[cfg(target_os = "linux")]
fn a_range_locked_as_it_is_read_holds_what_was_read() {
    const KIB: usize = 4 * 1024;
    let rows = KIB * 1024 / 18;
    let bytes = Builder::new()
        .tensor("table", &[32, rows as u64], GgmlType::Iq4Nl)
        .build();
    let path = std::env::temp_dir().join(format!("llmcuda-gguf-as-read-{}", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let f = GgufFile::open(&path).expect("opens");
    let table = f.tensor_bytes("table").unwrap();
    if may_lock(table.len() as u64).is_err() {
        println!("SKIPPED: this process may not lock {KIB} KiB");
        return;
    }
    f.lock(table, LockWhen::AsRead).unwrap();
    // Opening the file read its header, and the OS maps what it caches in one
    // piece with that: some pages, or with large folios up to 2 MiB.
    let few = locked(table.as_ptr() as usize);
    assert!(few <= KIB / 2, "{few} KiB of a table nobody read");
    let sum: usize = table.iter().step_by(4096).map(|&b| b as usize).sum();
    assert!(sum > 0);
    let all = locked(table.as_ptr() as usize);
    assert!(all >= KIB - 4, "{all} KiB of {KIB}");
    drop(f);
    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(target_os = "linux")]
fn a_locked_range_is_held_until_its_file_is_dropped() {
    let dir = split_dir("lock", 1);
    let f = GgufFile::open(dir.join("m-00001-of-00002.gguf")).expect("opens");
    let table = f.tensor_bytes("per_layer_token_embd.weight").unwrap();
    let at = table.as_ptr() as usize;
    assert_eq!(locked(at), 0);
    f.lock(table, LockWhen::Now)
        .expect("a page or two may be locked");
    assert!(locked(at) > 0);
    // Letting go of the pages does not: they are read as they were.
    f.release_range(table);
    assert!(locked(at) > 0);
    assert!(table.iter().all(|&b| b == 0xAB));
    // Nothing to hold, and nothing wrong with it.
    f.lock(&[], LockWhen::Now).unwrap();
    f.lock(&[0u8; 18], LockWhen::AsRead).unwrap();
    drop(f);
    assert_eq!(locked(at), 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[cfg(target_os = "linux")]
fn whether_memory_may_be_locked_is_asked_without_using_any() {
    may_lock(0).unwrap();
    may_lock(4096).expect("a page may be locked");
    // More than an address space holds is refused by any limit.
    let refused = may_lock(1 << 60).unwrap_err().to_string();
    assert!(refused.contains("memlock"), "{refused}");
}

#[test]
fn a_split_set_whose_shards_disagree_is_refused() {
    let dir = split_dir("bad", 0);
    let f = GgufFile::open(dir.join("m-00001-of-00002.gguf"));
    assert!(matches!(f, Err(GgufError::Split(_))));
    std::fs::remove_dir_all(dir).unwrap();
}
