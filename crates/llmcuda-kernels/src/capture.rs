//! Reads what the tools in `tools/oracle` capture of llama.cpp: named
//! tensors in one file (`LLMCGOLD`, version 1; `capture.cpp` has the layout).

use std::collections::HashMap;
use std::path::Path;

/// One capture's tensors by name.
#[derive(Debug, Default)]
pub struct Capture {
    records: HashMap<String, Record>,
}

/// One tensor, in ggml's order: `ne[0]` varies fastest.
#[derive(Debug)]
pub struct Record {
    pub ne: [usize; 4],
    words: Vec<[u8; 4]>,
}

impl Record {
    pub fn f32(&self) -> Vec<f32> {
        self.words.iter().map(|w| f32::from_le_bytes(*w)).collect()
    }

    pub fn i32(&self) -> Vec<i32> {
        self.words.iter().map(|w| i32::from_le_bytes(*w)).collect()
    }
}

impl Capture {
    pub fn read(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&bytes).ok_or_else(|| format!("{} is no capture", path.display()))
    }

    fn parse(bytes: &[u8]) -> Option<Self> {
        let mut rest = bytes.strip_prefix(b"LLMCGOLD")?;
        let mut take = |n: usize| -> Option<&[u8]> {
            let (taken, left) = rest.split_at_checked(n)?;
            rest = left;
            Some(taken)
        };
        let word = |b: &[u8]| Some(u32::from_le_bytes(b.try_into().ok()?) as usize);
        let long = |b: &[u8]| usize::try_from(u64::from_le_bytes(b.try_into().ok()?)).ok();
        if word(take(4)?)? != 1 {
            return None;
        }
        let mut records = HashMap::new();
        for _ in 0..word(take(4)?)? {
            let length = word(take(4)?)?;
            let name = std::str::from_utf8(take(length)?).ok()?.to_owned();
            // Its type: who asks for it knows.
            take(4)?;
            let mut ne = [0; 4];
            for n in &mut ne {
                *n = long(take(8)?)?;
            }
            let elements = long(take(8)?)?;
            let words = take(elements.checked_mul(4)?)?.as_chunks::<4>().0.to_vec();
            records.insert(name, Record { ne, words });
        }
        Some(Self { records })
    }

    pub fn get(&self, name: &str) -> Option<&Record> {
        self.records.get(name)
    }
}

/// The captures `*.bin` in the directory that the variable `var` names, by
/// the name of the file they are of, in order. None without the variable.
pub fn captures_in(var: &str) -> Vec<(String, Capture)> {
    let Some(directory) = std::env::var_os(var) else {
        println!("SKIPPED: {var} is not set");
        return Vec::new();
    };
    let entries = std::fs::read_dir(&directory).expect("the captures' directory");
    let mut found: Vec<(String, Capture)> = entries
        .filter_map(|entry| {
            let path = entry.expect("an entry").path();
            let name = path.file_name()?.to_str()?.strip_suffix(".bin")?.to_owned();
            Some((name, Capture::read(&path).unwrap_or_else(|e| panic!("{e}"))))
        })
        .collect();
    assert!(!found.is_empty(), "no captures in {directory:?}");
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_capture_reads_back() {
        let mut file = b"LLMCGOLD\x01\0\0\0\x02\0\0\0".to_vec();
        for (name, dtype, words) in [
            ("a", 0u32, vec![1.5f32.to_bits(), (-2.0f32).to_bits()]),
            ("bc", 1, vec![7]),
        ] {
            file.extend((name.len() as u32).to_le_bytes());
            file.extend(name.as_bytes());
            file.extend(dtype.to_le_bytes());
            for n in [words.len() as u64, 1, 1, 1, words.len() as u64] {
                file.extend(n.to_le_bytes());
            }
            file.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        }
        let capture = Capture::parse(&file).expect("reads");
        assert_eq!(capture.get("a").unwrap().f32(), [1.5, -2.0]);
        assert_eq!(capture.get("a").unwrap().ne, [2, 1, 1, 1]);
        assert_eq!(capture.get("bc").unwrap().i32(), [7]);
        assert!(capture.get("b").is_none());
        assert!(Capture::parse(&file[..file.len() - 1]).is_none());
        assert!(Capture::parse(b"LLMCGOLT").is_none());
    }
}
