//! Lines that a thread of their own writes.
//!
//! A write waits for what it goes to, and a file on a busy disk has been seen
//! to keep a line of 60 bytes for seconds. A server logs from the threads
//! that drive its cards, with tokens in hand that a client waits for.

use std::io::{self, Write};
use std::sync::mpsc::{self, Sender};
use std::sync::{PoisonError, RwLock};
use std::thread::{Builder, JoinHandle};

/// What an event was written as, and where it goes.
type Line = (Console, Vec<u8>);

/// Where the lines go now, if not straight to the console.
static BEHIND: RwLock<Option<Sender<Line>>> = RwLock::new(None);

/// Which of the console's two a line is for.
#[derive(Clone, Copy)]
pub(crate) enum Console {
    Out,
    Err,
}

impl Console {
    fn write_now(self, line: &[u8]) -> io::Result<()> {
        match self {
            Self::Out => io::stdout().write_all(line),
            Self::Err => io::stderr().write_all(line),
        }
    }
}

/// The subscriber writes an event with one call.
impl Write for Console {
    fn write(&mut self, line: &[u8]) -> io::Result<usize> {
        let behind = BEHIND.read().unwrap_or_else(PoisonError::into_inner);
        let sent = (behind.as_ref()).is_some_and(|to| to.send((*self, line.to_vec())).is_ok());
        drop(behind);
        if !sent {
            self.write_now(line)?;
        }
        Ok(line.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        io::stdout().flush()
    }
}

/// While it lives, whoever logs does not wait for the line to be written.
/// Dropped, it has written them all, and lines are written where they are
/// logged again. A process that is killed loses what was not written yet.
#[must_use = "lines are written behind for as long as this lives"]
pub struct Behind(Option<JoinHandle<()>>);

/// Have a thread of its own write what is logged from here on.
pub fn behind() -> Behind {
    let (to, lines) = mpsc::channel::<Line>();
    let write = move || {
        for (console, line) in lines {
            // Nobody is left to tell that the console is gone.
            let _ = console.write_now(&line);
        }
    };
    let thread = Builder::new().name("llmcuda-log".into()).spawn(write).ok();
    if thread.is_some() {
        *BEHIND.write().unwrap_or_else(PoisonError::into_inner) = Some(to);
    }
    Behind(thread)
}

impl Drop for Behind {
    fn drop(&mut self) {
        if let Some(thread) = self.0.take() {
            // The thread ends with the channel, once it is empty.
            *BEHIND.write().unwrap_or_else(PoisonError::into_inner) = None;
            let _ = thread.join();
        }
    }
}
