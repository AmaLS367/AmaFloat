//! Progress on stderr: a bar for downloads, a spinner for work without a count.
use std::{
    io::{IsTerminal, Write},
    path::{Path, PathBuf},
    sync::mpsc::{RecvTimeoutError, Sender, channel},
    thread::JoinHandle,
    time::{Duration, Instant},
};

const WIDTH: usize = 28;
const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub fn enabled() -> bool {
    std::io::stderr().is_terminal() && std::env::var_os("TERM").is_none_or(|t| t != "dumb") && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
}

fn show(row: &str) {
    eprint!("\r{row}\x1b[K");
    let _ = std::io::stderr().flush();
}

/// A file growing to `size` bytes. The row is erased when dropped.
pub struct Bar {
    size: u64,
    file: PathBuf,
    begin: (Instant, u64),
}

impl Bar {
    pub fn new(size: u64, file: &Path) -> Self {
        let mut bar = Self { size, file: file.into(), begin: (Instant::now(), 0) };
        bar.begin.1 = bar.done();
        bar
    }

    fn done(&self) -> u64 {
        self.file.metadata().map_or(0, |m| m.len())
    }

    pub fn draw(&mut self) {
        show(&render(self.done(), self.size, self.begin.1, self.begin.0.elapsed().as_secs_f64()));
    }
}

impl Drop for Bar {
    fn drop(&mut self) {
        show("");
    }
}

fn render(done: u64, size: u64, resumed: u64, secs: f64) -> String {
    let part = (done as f64 / size.max(1) as f64).min(1.0);
    let full = (part * WIDTH as f64) as usize;
    let speed = done.saturating_sub(resumed) as f64 / secs.max(0.1);
    // The first moments say little about the speed.
    let left = if speed > 1e3 && secs >= 2.0 { format!(" · {} left", time((size.saturating_sub(done) as f64 / speed) as u64)) } else { String::new() };
    format!(
        "  \x1b[38;5;141m{}\x1b[0;2m{}\x1b[0m {:3.0}% \x1b[2m{:.0} / {:.0} MB · {:.1} MB/s{left}\x1b[0m",
        "━".repeat(full),
        "━".repeat(WIDTH - full),
        part * 100.0,
        done as f64 / 1e6,
        size as f64 / 1e6,
        speed / 1e6
    )
}

fn time(s: u64) -> String {
    if s < 60 { format!("{s}s") } else { format!("{}m {:02}s", s / 60, s % 60) }
}

/// Spins until dropped, then erases its row. Does nothing without a terminal.
pub struct Spinner(Option<(Sender<()>, JoinHandle<()>)>);

impl Spinner {
    pub fn start(label: &'static str) -> Self {
        if !enabled() {
            return Self(None);
        }
        let (stop, rx) = channel();
        let thread = std::thread::spawn(move || {
            let t = Instant::now();
            for frame in SPINNER.iter().cycle() {
                show(&format!("  \x1b[38;5;141m{frame}\x1b[0m {label} \x1b[2m{}\x1b[0m", time(t.elapsed().as_secs())));
                if rx.recv_timeout(Duration::from_millis(80)) != Err(RecvTimeoutError::Timeout) {
                    break;
                }
            }
            show("");
        });
        Self(Some((stop, thread)))
    }
}

impl Drop for Spinner {
    fn drop(&mut self) {
        if let Some((stop, thread)) = self.0.take() {
            let _ = stop.send(());
            let _ = thread.join();
        }
    }
}

#[test]
fn bar_shows_share_speed_and_time() {
    let row = render(300_000_000, 600_000_000, 100_000_000, 2.0);
    assert!(row.contains(" 50% ") && row.contains("300 / 600 MB · 100.0 MB/s · 3s left"), "{row}");
    assert!(render(0, 0, 0, 0.0).contains("  0%"));
    assert_eq!(time(125), "2m 05s");
}
