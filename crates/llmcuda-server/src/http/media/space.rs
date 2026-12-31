//! Where media lies that is too large to hold in memory, or that a tool has
//! to read from a file: a directory of this process's own under the
//! temporary directory.
//!
//! A file is gone when the last holder of its [`Staged`] is, and the
//! directory with the process. One that was killed cannot see to that, so
//! each directory holds a file its process keeps locked, and a server that
//! starts removes those whose lock nobody has.

use std::fs::{DirBuilder, File, OpenOptions};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime};

use axum::body::Bytes;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tracing::{info, warn};

const PREFIX: &str = "llmcuda-media-";
const LOCK: &str = "lock";

/// A directory this young may be one whose process is about to lock it.
const SETTLED: Duration = Duration::from_secs(60);

/// What a file is counted in: the least it takes on a disk.
const BLOCK: u64 = 4096;

/// Why something was not taken in.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// Over the most one file may hold.
    TooLarge { most: u64 },
    /// The space has no room left.
    Full { limit: u64 },
    /// What it came from failed, or the disk did.
    Failed(String),
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLarge { most } => write!(f, "it is over the limit of {}", megabytes(*most)),
            Self::Full { limit: 0 } => write!(
                f,
                "this server gives uploaded and fetched media no disk (--media-disk 0)"
            ),
            Self::Full { limit } => write!(
                f,
                "this server has no room for it: what was uploaded and fetched may take {} of \
                 its disk (--media-disk); delete files that are not needed",
                megabytes(*limit)
            ),
            Self::Failed(why) => f.write_str(why),
        }
    }
}

/// `bytes` as a limit is told.
pub(crate) fn megabytes(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.1} GiB", bytes as f64 / f64::from(1 << 30))
    } else {
        format!("{} MB", bytes / 1_000_000)
    }
}

/// Text nobody can guess, for names.
pub(crate) fn unguessable() -> String {
    // Each state's keys are the system's random ones.
    let part = || RandomState::new().build_hasher().finish();
    format!("{:016x}{:016x}", part(), part())
}

/// The directory, and how much of the disk is given out.
pub(crate) struct Space {
    /// Why there is none, where it could not be made: said to who needs it.
    root: Result<Arc<Root>, String>,
    used: Arc<Used>,
    limit: u64,
}

/// Bytes of the space that are taken.
#[derive(Default)]
struct Used(Mutex<u64>);

impl Used {
    fn get(&self) -> MutexGuard<'_, u64> {
        self.0.lock().expect("no holder panics")
    }

    /// Take `more`, if all together is then within `limit`.
    fn take(&self, more: u64, limit: u64) -> bool {
        let mut used = self.get();
        let all = used.checked_add(more).filter(|&all| all <= limit);
        if let Some(all) = all {
            *used = all;
        }
        all.is_some()
    }
}

struct Root {
    path: PathBuf,
    /// Locked as long as the process lives.
    _lock: File,
}

impl Drop for Root {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

impl Space {
    /// A space under `parent` whose files that are uploaded or fetched take
    /// at most `limit` bytes together.
    pub(crate) fn new(parent: &Path, limit: u64) -> Self {
        sweep(parent, SETTLED);
        let root = make_root(parent).map(Arc::new).map_err(|why| {
            let why = format!(
                "media cannot be staged: a directory in {} could not be made: {why}",
                parent.display()
            );
            warn!("{why}");
            why
        });
        Self {
            root,
            used: Arc::default(),
            limit,
        }
    }

    pub(crate) fn limit(&self) -> u64 {
        self.limit
    }

    /// Whether `bytes` more would fit now.
    pub(crate) fn has_room_for(&self, bytes: u64) -> bool {
        let all = self.used.get().checked_add(bytes);
        all.is_some_and(|all| all <= self.limit)
    }

    /// A clip that came inside a request. What bounds it is the request's
    /// own limit, so it does not count against the space's.
    pub(crate) fn hold(&self, bytes: &[u8]) -> Result<Staged, Refused> {
        let mut writer = self.writer(u64::MAX, false)?;
        writer.write(bytes)?;
        Ok(writer.staged)
    }

    fn writer(&self, most: u64, counted: bool) -> Result<Writer, Refused> {
        let root = self.root.as_ref().map_err(|e| Refused::Failed(e.clone()))?;
        let path = root.path.join(unguessable());
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let file = options.open(&path).map_err(|e| disk_failed(&e))?;
        Ok(Writer {
            file,
            staged: Staged {
                path,
                bytes: 0,
                counted: 0,
                used: Arc::clone(&self.used),
                _root: Arc::clone(root),
            },
            most,
            limit: counted.then_some(self.limit),
        })
    }

    /// A file of at most `most` bytes that arrives in pieces.
    pub(crate) fn incoming(&self, most: u64) -> Result<Incoming, Refused> {
        let mut writer = self.writer(most, true)?;
        let (pieces, mut waiting) = mpsc::channel::<Bytes>(4);
        let written = tokio::task::spawn_blocking(move || {
            while let Some(piece) = waiting.blocking_recv() {
                writer.write(&piece)?;
            }
            Ok(writer.staged)
        });
        Ok(Incoming { pieces, written })
    }
}

/// A file on its way, written on a thread that may wait for the disk.
/// Dropped before it is [finished](Self::finish), nothing of it stays.
pub(crate) struct Incoming {
    pieces: mpsc::Sender<Bytes>,
    written: JoinHandle<Result<Staged, Refused>>,
}

impl Incoming {
    pub(crate) async fn push(&mut self, piece: Bytes) -> Result<(), Refused> {
        if self.pieces.send(piece).await.is_ok() {
            return Ok(());
        }
        // The writer stopped, and says why.
        match (&mut self.written).await {
            Ok(Err(why)) => Err(why),
            _ => Err(Refused::Failed("staging stopped".to_owned())),
        }
    }

    pub(crate) async fn finish(self) -> Result<Staged, Refused> {
        drop(self.pieces);
        let written = self.written.await;
        written.unwrap_or_else(|why| Err(Refused::Failed(format!("staging failed: {why}"))))
    }
}

struct Writer {
    file: File,
    staged: Staged,
    most: u64,
    /// What all counted files may take together; `None` for one that is not.
    limit: Option<u64>,
}

impl Writer {
    fn write(&mut self, piece: &[u8]) -> Result<(), Refused> {
        let staged = &mut self.staged;
        let bytes = staged.bytes + piece.len() as u64;
        if bytes > self.most {
            return Err(Refused::TooLarge { most: self.most });
        }
        if let Some(limit) = self.limit {
            let more = bytes.next_multiple_of(BLOCK) - staged.counted;
            if !staged.used.take(more, limit) {
                return Err(Refused::Full { limit });
            }
            staged.counted += more;
        }
        staged.bytes = bytes;
        self.file.write_all(piece).map_err(|e| disk_failed(&e))
    }
}

fn disk_failed(why: &std::io::Error) -> Refused {
    Refused::Failed(format!("it could not be staged on the disk: {why}"))
}

/// A file of the space, there as long as this is.
pub(crate) struct Staged {
    path: PathBuf,
    bytes: u64,
    /// What of the space's limit is this file's.
    counted: u64,
    used: Arc<Used>,
    _root: Arc<Root>,
}

impl Staged {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl std::fmt::Debug for Staged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Staged({} bytes)", self.bytes)
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        *self.used.get() -= self.counted;
    }
}

fn make_root(parent: &Path) -> std::io::Result<Root> {
    let path = parent.join(format!("{PREFIX}{}", unguessable()));
    let mut builder = DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(&path)?;
    let lock = File::create(path.join(LOCK))?;
    lock.lock()?;
    Ok(Root { path, _lock: lock })
}

/// Remove what servers that were killed left in `parent`: directories of the
/// name and with the lock file [`make_root`] gives them, `settled` or older,
/// whose lock nobody holds.
fn sweep(parent: &Path, settled: Duration) {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let ours = entry.file_name().to_string_lossy().starts_with(PREFIX)
            && entry.file_type().is_ok_and(|kind| kind.is_dir());
        if !ours {
            continue;
        }
        let Ok(lock) = File::open(entry.path().join(LOCK)) else {
            continue;
        };
        let age = lock
            .metadata()
            .and_then(|about| about.modified())
            .ok()
            .and_then(|made| SystemTime::now().duration_since(made).ok());
        if age.is_none_or(|age| age < settled) || lock.try_lock().is_err() {
            continue;
        }
        match std::fs::remove_dir_all(entry.path()) {
            Ok(()) => info!(
                "removed {}, left by a server that is gone",
                entry.path().display()
            ),
            Err(why) => warn!("{} could not be removed: {why}", entry.path().display()),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A directory of a test's own.
    pub(crate) struct Scratch(pub(crate) PathBuf);

    impl Scratch {
        pub(crate) fn new() -> Self {
            let path = std::env::temp_dir().join(format!("llmcuda-test-{}", unguessable()));
            std::fs::create_dir(&path).expect("a directory");
            Self(path)
        }

        fn directories(&self) -> usize {
            std::fs::read_dir(&self.0).expect("reads").count()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    async fn receive(space: &Space, most: u64, pieces: &[usize]) -> Result<Staged, Refused> {
        let mut incoming = space.incoming(most)?;
        for &n in pieces {
            incoming.push(Bytes::from(vec![7; n])).await?;
        }
        incoming.finish().await
    }

    #[tokio::test]
    async fn a_file_is_there_as_long_as_somebody_holds_it() {
        let scratch = Scratch::new();
        let space = Space::new(&scratch.0, 1 << 20);
        let staged = receive(&space, 1 << 20, &[5000, 3000]).await.expect("fits");
        let path = staged.path().to_owned();
        assert_eq!(staged.bytes(), 8000);
        assert_eq!(std::fs::read(&path).expect("reads"), vec![7; 8000]);
        // In blocks of a disk.
        assert_eq!(*space.used.get(), 8192);
        drop(staged);
        assert!(!path.exists());
        assert_eq!(*space.used.get(), 0);
        drop(space);
        assert_eq!(scratch.directories(), 0, "the directory goes with it");
    }

    #[tokio::test]
    async fn neither_a_file_nor_all_together_exceed_their_limits() {
        let scratch = Scratch::new();
        let space = Space::new(&scratch.0, 10 * BLOCK);
        let refused = receive(&space, 6000, &[4000, 4000]).await.expect_err("one");
        assert_eq!(refused, Refused::TooLarge { most: 6000 });
        let held = receive(&space, 1 << 20, &[1, 1]).await.expect("fits");
        assert_eq!(*space.used.get(), BLOCK);
        assert!(space.has_room_for(9 * BLOCK) && !space.has_room_for(9 * BLOCK + 1));
        let refused = receive(&space, 1 << 20, &[30_000, 9_000]).await;
        assert_eq!(
            refused.expect_err("all"),
            Refused::Full { limit: 10 * BLOCK }
        );
        // What was refused took nothing, and what a request itself carried
        // is not counted.
        assert_eq!(*space.used.get(), BLOCK);
        let inline = space.hold(&[1; 100_000]).expect("is not counted");
        assert_eq!(*space.used.get(), BLOCK);
        drop((held, inline));
        let root = &space.root.as_ref().expect("made").path;
        assert_eq!(std::fs::read_dir(root).expect("reads").count(), 1, "lock");
    }

    #[tokio::test]
    async fn a_transfer_that_breaks_off_leaves_nothing() {
        let scratch = Scratch::new();
        let space = Space::new(&scratch.0, 1 << 20);
        let mut incoming = space.incoming(1 << 20).expect("begins");
        let half = Bytes::from_static(b"half");
        incoming.push(half).await.expect("written");
        drop(incoming);
        // The writing thread lets go of it on its own time.
        let root = space.root.as_ref().expect("made").path.clone();
        for _ in 0..500 {
            if std::fs::read_dir(&root).expect("reads").count() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(std::fs::read_dir(&root).expect("reads").count(), 1, "lock");
        assert_eq!(*space.used.get(), 0);
    }

    #[test]
    fn only_what_a_dead_server_left_is_swept() {
        let scratch = Scratch::new();
        let alive = make_root(&scratch.0).expect("made");
        // As a killed one leaves it: there, and not locked.
        let dead = scratch.0.join(format!("{PREFIX}dead"));
        std::fs::create_dir(&dead).expect("made");
        std::fs::write(dead.join(LOCK), "").expect("written");
        std::fs::write(dead.join("clip"), "x").expect("written");
        // Somebody else's: no lock file, or another name.
        let other = scratch.0.join(format!("{PREFIX}other"));
        std::fs::create_dir(&other).expect("made");
        let named = scratch.0.join("llmcuda-notes");
        std::fs::create_dir(&named).expect("made");
        std::fs::write(named.join(LOCK), "").expect("written");
        sweep(&scratch.0, SETTLED);
        assert!(dead.exists(), "it may be one that is starting");
        sweep(&scratch.0, Duration::ZERO);
        assert!(!dead.exists());
        assert!(alive.path.exists() && other.exists() && named.exists());
    }
}
