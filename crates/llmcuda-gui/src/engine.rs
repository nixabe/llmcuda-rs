//! The server as a child process: launch, stop, and its console.
//!
//! The GUI never links the engine. It runs the `llmcuda` (or `llmcuda-hip`)
//! binary with the arguments the form produced, reads both of its streams
//! line by line, and watches for it to exit. A preflight failure, a driver
//! fault or a panic ends that process, not this one, and its log stays on
//! screen; stopping it returns every byte of VRAM and pinned host memory to
//! the system, which the engine has no in-process shutdown to do.
//!
//! The child is tied to the GUI's lifetime: on Windows it is put in a job
//! object that kills it when the GUI's handle closes, on Linux it asks for
//! `SIGTERM` when its parent dies. Without that a crashed GUI would leave an
//! engine holding three cards that nothing shows.

use gpui::{Context, SharedString, Task};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Lines kept for the console; older ones are dropped.
const MAX_LINES: usize = 100_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Info,
    Debug,
    Warn,
    Error,
    /// Written by the GUI itself: the command line, an exit status.
    Gui,
}

#[derive(Debug, Clone)]
pub struct LogLine {
    pub text: SharedString,
    pub level: Level,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    Stopped,
    /// Running, before the HTTP surface is up: preflight and weight loading.
    Starting,
    Serving,
    Stopping,
    Exited {
        code: Option<i32>,
    },
    Failed(String),
}

impl Status {
    pub fn is_running(&self) -> bool {
        matches!(self, Status::Starting | Status::Serving | Status::Stopping)
    }

    pub fn label(&self) -> String {
        match self {
            Status::Stopped => "Stopped".into(),
            Status::Starting => "Starting".into(),
            Status::Serving => "Serving".into(),
            Status::Stopping => "Stopping".into(),
            Status::Exited { code: Some(0) } => "Exited".into(),
            Status::Exited { code: Some(code) } => format!("Exited ({code})"),
            Status::Exited { code: None } => "Killed".into(),
            Status::Failed(_) => "Failed to start".into(),
        }
    }
}

/// Everything one launch needs.
#[derive(Debug, Clone)]
pub struct Launch {
    pub binary: PathBuf,
    pub args: Vec<String>,
    /// Variables set for the child: the secret fields.
    pub env: Vec<(String, String)>,
    pub working_dir: Option<PathBuf>,
    /// Where the server will listen, for the health probe.
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
}

impl Launch {
    /// The command as a shell would take it, with secrets left out.
    pub fn display(&self) -> String {
        let mut out = quote(&self.binary.to_string_lossy());
        for arg in &self.args {
            out.push(' ');
            out.push_str(&quote(arg));
        }
        out
    }
}

fn quote(arg: &str) -> String {
    if !arg.is_empty()
        && arg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./:=,@+\\".contains(c))
    {
        arg.to_owned()
    } else {
        format!("\"{}\"", arg.replace('"', "\\\""))
    }
}

enum Event {
    Line(u64, Level, String),
    Exited(u64, Option<i32>),
}

struct Run {
    generation: u64,
    pid: u32,
    child: Arc<Mutex<Child>>,
    started: Instant,
    stop_requested: bool,
    launch: Launch,
}

pub struct Engine {
    status: Status,
    run: Option<Run>,
    lines: VecDeque<LogLine>,
    /// Lines evicted from the front, so a line's absolute number is stable.
    evicted: usize,
    generation: u64,
    /// Start this once the current process has exited.
    restart: Option<Launch>,
    last_launch: Option<Launch>,
    events: async_channel::Sender<Event>,
    _pump: Task<()>,
}

impl Engine {
    pub fn new(cx: &mut Context<Self>) -> Self {
        let (events, receiver) = async_channel::unbounded::<Event>();
        let pump = cx.spawn(async move |this, cx| {
            while let Ok(first) = receiver.recv().await {
                let mut batch = vec![first];
                while batch.len() < 4096 {
                    match receiver.try_recv() {
                        Ok(event) => batch.push(event),
                        Err(_) => break,
                    }
                }
                let delivered = this.update(cx, |engine, cx| {
                    for event in batch {
                        engine.handle(event, cx);
                    }
                    cx.notify();
                });
                if delivered.is_err() {
                    break;
                }
            }
        });
        Self {
            status: Status::Stopped,
            run: None,
            lines: VecDeque::new(),
            evicted: 0,
            generation: 0,
            restart: None,
            last_launch: None,
            events,
            _pump: pump,
        }
    }

    pub fn status(&self) -> &Status {
        &self.status
    }

    pub fn pid(&self) -> Option<u32> {
        self.run.as_ref().map(|run| run.pid)
    }

    pub fn uptime(&self) -> Option<Duration> {
        self.run.as_ref().map(|run| run.started.elapsed())
    }

    /// The launch that is running, or ran last.
    pub fn launch(&self) -> Option<&Launch> {
        self.run
            .as_ref()
            .map(|run| &run.launch)
            .or(self.last_launch.as_ref())
    }

    pub fn lines(&self) -> &VecDeque<LogLine> {
        &self.lines
    }

    pub fn evicted(&self) -> usize {
        self.evicted
    }

    pub fn clear_log(&mut self, cx: &mut Context<Self>) {
        self.evicted += self.lines.len();
        self.lines.clear();
        cx.notify();
    }

    pub fn log_text(&self) -> String {
        let mut out = String::new();
        for line in &self.lines {
            out.push_str(&line.text);
            out.push('\n');
        }
        out
    }

    fn push(&mut self, level: Level, text: impl Into<SharedString>) {
        if self.lines.len() == MAX_LINES {
            self.lines.pop_front();
            self.evicted += 1;
        }
        self.lines.push_back(LogLine {
            text: text.into(),
            level,
        });
    }

    pub fn start(&mut self, launch: Launch, cx: &mut Context<Self>) {
        if self.status.is_running() {
            return;
        }
        self.generation += 1;
        let generation = self.generation;
        self.push(Level::Gui, format!("$ {}", launch.display()));

        // One pipe for both streams, as a terminal has one: with two, a
        // warning on stderr and the table on stdout around it arrive in
        // whichever order the reader threads happen to run.
        let (reader, writer) = match std::io::pipe().and_then(|(r, w)| Ok((r, w.try_clone()?, w))) {
            Ok((reader, err_writer, out_writer)) => (reader, (out_writer, err_writer)),
            Err(error) => {
                let message = format!("could not create the console pipe: {error}");
                self.push(Level::Error, message.clone());
                self.status = Status::Failed(message);
                self.last_launch = Some(launch);
                cx.notify();
                return;
            }
        };
        let mut command = Command::new(&launch.binary);
        command
            .args(&launch.args)
            .stdin(Stdio::null())
            .stdout(Stdio::from(writer.0))
            .stderr(Stdio::from(writer.1));
        // The form is the whole configuration: a stray `LLMCUDA_*` in the
        // GUI's environment would otherwise change the launch invisibly.
        for (name, _) in std::env::vars_os() {
            if name.to_string_lossy().starts_with("LLMCUDA_") {
                command.env_remove(&name);
            }
        }
        command.env_remove("RUST_LOG");
        for (name, value) in &launch.env {
            command.env(name, value);
        }
        if let Some(dir) = &launch.working_dir {
            command.current_dir(dir);
        }
        platform::configure(&mut command);

        let spawned = command.spawn();
        // The command holds the pipe's write ends; drop them, or the reader
        // never sees the end of the stream.
        drop(command);
        let child = match spawned {
            Ok(child) => child,
            Err(error) => {
                let message = format!("could not start {}: {error}", launch.binary.display());
                self.push(Level::Error, message.clone());
                self.status = Status::Failed(message);
                self.last_launch = Some(launch);
                cx.notify();
                return;
            }
        };
        platform::adopt(&child);

        let pid = child.id();
        spawn_reader(reader, generation, self.events.clone());
        let child = Arc::new(Mutex::new(child));
        spawn_waiter(child.clone(), generation, self.events.clone());

        self.status = Status::Starting;
        self.run = Some(Run {
            generation,
            pid,
            child,
            started: Instant::now(),
            stop_requested: false,
            launch: launch.clone(),
        });
        self.last_launch = Some(launch);
        cx.notify();
    }

    pub fn stop(&mut self, cx: &mut Context<Self>) {
        self.restart = None;
        self.kill();
        cx.notify();
    }

    /// Stop the running server, if any, and start `launch` once it is gone.
    pub fn restart(&mut self, launch: Launch, cx: &mut Context<Self>) {
        if self.run.is_some() {
            self.restart = Some(launch);
            self.kill();
            cx.notify();
        } else {
            self.start(launch, cx);
        }
    }

    fn kill(&mut self) {
        if let Some(run) = self.run.as_mut() {
            run.stop_requested = true;
            self.status = Status::Stopping;
            if let Ok(mut child) = run.child.lock() {
                let _ = child.kill();
            }
        }
    }

    /// Kill the child now, for the GUI's own exit.
    pub fn shutdown(&mut self) {
        self.restart = None;
        if let Some(run) = self.run.take()
            && let Ok(mut child) = run.child.lock()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn handle(&mut self, event: Event, cx: &mut Context<Self>) {
        match event {
            Event::Line(generation, level, text) => {
                if generation == self.generation
                    && self.status == Status::Starting
                    && is_ready_line(&text)
                {
                    self.status = Status::Serving;
                }
                self.push(level, text);
            }
            Event::Exited(generation, code) => {
                let Some(run) = self.run.take_if(|run| run.generation == generation) else {
                    return;
                };
                let elapsed = run.started.elapsed();
                if run.stop_requested {
                    self.push(
                        Level::Gui,
                        format!("stopped after {}", format_duration(elapsed)),
                    );
                    self.status = Status::Stopped;
                } else {
                    let how = match code {
                        Some(code) => format!("exited with status {code}"),
                        None => "was killed by a signal".to_owned(),
                    };
                    self.push(
                        if code == Some(0) {
                            Level::Gui
                        } else {
                            Level::Error
                        },
                        format!("server {how} after {}", format_duration(elapsed)),
                    );
                    self.status = Status::Exited { code };
                }
                if let Some(launch) = self.restart.take() {
                    self.start(launch, cx);
                }
            }
        }
    }
}

/// The line the server logs once its HTTP surface is listening.
fn is_ready_line(text: &str) -> bool {
    text.contains("serving OpenAI and Anthropic endpoints at http://")
        || text.contains("serving decisions at http://")
}

pub fn format_duration(duration: Duration) -> String {
    let seconds = duration.as_secs();
    let (h, m, s) = (seconds / 3600, seconds / 60 % 60, seconds % 60);
    if h > 0 {
        format!("{h}h {m:02}m {s:02}s")
    } else if m > 0 {
        format!("{m}m {s:02}s")
    } else {
        format!("{s}s")
    }
}

fn spawn_reader(
    stream: impl Read + Send + 'static,
    generation: u64,
    events: async_channel::Sender<Event>,
) {
    std::thread::Builder::new()
        .name("engine-console".into())
        .spawn(move || {
            let mut reader = BufReader::new(stream);
            let mut bytes = Vec::new();
            loop {
                bytes.clear();
                match reader.read_until(b'\n', &mut bytes) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let text = strip_ansi(
                            String::from_utf8_lossy(&bytes).trim_end_matches(['\r', '\n']),
                        );
                        let level = classify(&text);
                        if events
                            .send_blocking(Event::Line(generation, level, text))
                            .is_err()
                        {
                            break;
                        }
                    }
                }
            }
        })
        .expect("spawn a console reader thread");
}

fn spawn_waiter(child: Arc<Mutex<Child>>, generation: u64, events: async_channel::Sender<Event>) {
    std::thread::Builder::new()
        .name("engine-waiter".into())
        .spawn(move || {
            loop {
                let status = match child.lock() {
                    Ok(mut child) => child.try_wait(),
                    Err(_) => return,
                };
                match status {
                    Ok(Some(status)) => {
                        let _ = events.send_blocking(Event::Exited(generation, status.code()));
                        return;
                    }
                    Ok(None) => std::thread::sleep(Duration::from_millis(100)),
                    Err(_) => {
                        let _ = events.send_blocking(Event::Exited(generation, None));
                        return;
                    }
                }
            }
        })
        .expect("spawn the engine waiter thread");
}

/// The level `llmcuda_log` wrote a line at. At `info` only warnings and
/// errors carry a prefix; at `debug` and `trace` every line does.
fn classify(text: &str) -> Level {
    let head = text.trim_start();
    if head.starts_with("ERROR") || head.contains("panicked at") {
        Level::Error
    } else if head.starts_with("WARN") {
        Level::Warn
    } else if head.starts_with("DEBUG") || head.starts_with("TRACE") {
        Level::Debug
    } else {
        Level::Info
    }
}

/// Remove terminal escape sequences, which nothing here renders.
fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for c in chars.by_ref() {
                    if c.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(windows)]
mod platform {
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command};
    use std::sync::OnceLock;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };
    use windows::core::PCWSTR;

    /// `CREATE_NO_WINDOW`: the server is a console program, and without this
    /// a GUI-subsystem parent gives it a console window of its own.
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    pub fn configure(command: &mut Command) {
        command.creation_flags(CREATE_NO_WINDOW);
    }

    /// One job for every child, never closed: the kernel closes it when the
    /// GUI exits, however it exits, and kills what is in it.
    fn job() -> Option<isize> {
        static JOB: OnceLock<Option<isize>> = OnceLock::new();
        *JOB.get_or_init(|| unsafe {
            let job = CreateJobObjectW(None, PCWSTR::null()).ok()?;
            let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const core::ffi::c_void,
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
            .ok()?;
            Some(job.0 as isize)
        })
    }

    pub fn adopt(child: &Child) {
        if let Some(job) = job() {
            unsafe {
                let _ = AssignProcessToJobObject(
                    HANDLE(job as *mut core::ffi::c_void),
                    HANDLE(child.as_raw_handle()),
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command};

    pub fn configure(command: &mut Command) {
        // SAFETY: `prctl` is async-signal-safe, which is all `pre_exec`
        // requires of the closure.
        unsafe {
            command.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                Ok(())
            });
        }
    }

    pub fn adopt(_child: &Child) {}
}

#[cfg(not(any(windows, target_os = "linux")))]
mod platform {
    use std::process::{Child, Command};

    pub fn configure(_command: &mut Command) {}

    pub fn adopt(_child: &Child) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_follow_the_log_format() {
        assert_eq!(classify("WARN: below full coverage"), Level::Warn);
        assert_eq!(classify("ERROR: model FAIL"), Level::Error);
        assert_eq!(classify("  INFO llmcuda: loading"), Level::Info);
        assert_eq!(classify("DEBUG llmcuda_engine: step"), Level::Debug);
        assert_eq!(
            classify("thread 'main' panicked at src/main.rs"),
            Level::Error
        );
        assert_eq!(classify("cache            attention block"), Level::Info);
    }

    #[test]
    fn escape_sequences_are_removed() {
        assert_eq!(strip_ansi("\u{1b}[33mWARN\u{1b}[0m: x"), "WARN: x");
    }

    #[test]
    fn readiness_is_the_servers_listening_line() {
        assert!(is_ready_line(
            "serving OpenAI and Anthropic endpoints at http://127.0.0.1:8000"
        ));
        assert!(!is_ready_line("loading           model.gguf"));
    }

    #[test]
    fn a_command_line_quotes_what_needs_it() {
        let launch = Launch {
            binary: PathBuf::from("llmcuda"),
            args: vec![
                "--model".into(),
                "my model.gguf".into(),
                "--port".into(),
                "8000".into(),
            ],
            env: vec![("LLMCUDA_API_KEY".into(), "secret".into())],
            working_dir: None,
            host: "127.0.0.1".into(),
            port: 8000,
            api_key: Some("secret".into()),
        };
        let shown = launch.display();
        assert_eq!(shown, "llmcuda --model \"my model.gguf\" --port 8000");
        assert!(!shown.contains("secret"));
    }
}
