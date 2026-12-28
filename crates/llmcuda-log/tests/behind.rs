//! Logging with a thread behind it, into a pipe that nobody reads: this
//! program runs itself as the one that logs.

use std::io::{BufRead, BufReader, Read};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

const CHILD: &str = "LLMCUDA_LOG_TEST_CHILD";
/// Some 270 KB, four times what a pipe holds.
const LINES: usize = 4000;

fn line(i: usize) -> String {
    format!("line {i:>5} of a log that is longer than what a pipe holds of it")
}

#[test]
fn who_logs_does_not_wait_for_the_console_and_no_line_is_lost() {
    if std::env::var_os(CHILD).is_some() {
        // Behind the name of the test, which has no end of line.
        println!();
        assert!(llmcuda_log::init(llmcuda_log::LogLevel::Info, true));
        let behind = llmcuda_log::behind();
        (0..LINES).for_each(|i| tracing::info!("{}", line(i)));
        eprintln!("all are logged");
        drop(behind);
        tracing::info!("line and one at once");
        return;
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stderr = BufReader::new(child.stderr.take().unwrap()).lines();
    let (said, hear) = mpsc::channel();
    std::thread::spawn(move || {
        let all = stderr.any(|l| l.is_ok_and(|l| l == "all are logged"));
        let _ = said.send(all);
    });
    // Nothing has been read of the child's stdout up to here.
    let logged = hear.recv_timeout(Duration::from_secs(30));
    if logged != Ok(true) {
        let _ = child.kill();
    }
    let mut out = String::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut out)
        .unwrap();
    child.wait().unwrap();
    assert_eq!(logged, Ok(true), "whoever logs waits for the pipe");
    let got: Vec<&str> = out.lines().filter(|l| l.starts_with("line ")).collect();
    let mut want: Vec<String> = (0..LINES).map(line).collect();
    want.push("line and one at once".into());
    assert_eq!(got, want);
}
