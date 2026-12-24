//! The terminal chat of `amafloat run`: an input field, markdown answers as they stream and a
//! status line. It draws in the normal screen, so the conversation stays in the terminal's
//! scrollback; only the bottom rows ([`Screen`]'s live region) are ever repainted.

mod editor;
mod markdown;

use std::io::{self, IsTerminal, Write};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::time::{Duration, Instant};

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::{execute, terminal};
use unicode_width::UnicodeWidthChar;

use editor::Editor;
use markdown::Markdown;

/// SGR parameters of the accent color.
const ACCENT: &str = ";38;5;141";
const DIM: &str = "\x1b[0;2m";
const RED: &str = "\x1b[0;31m";
const OFF: &str = "\x1b[0m";
const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const TICK: Duration = Duration::from_millis(80);
const COMMANDS: [(&str, &str); 3] = [("/clear", "start a new conversation"), ("/help", "commands and keys"), ("/exit", "unload the model and quit")];

fn accent(s: &str) -> String {
    format!("\x1b[0;1{ACCENT}m{s}{OFF}")
}

fn dim(s: &str) -> String {
    format!("{DIM}{s}{OFF}")
}

fn spinner(t: Instant) -> String {
    accent(SPINNER[(t.elapsed().as_millis() / TICK.as_millis()) as usize % SPINNER.len()])
}

/// The text without its color sequences.
fn strip_sgr(s: &str) -> String {
    let mut out = String::new();
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c == '\x1b' {
            it.by_ref().find(|c| *c == 'm');
        } else {
            out.push(c);
        }
    }
    out
}

fn width(s: &str) -> usize {
    strip_sgr(s).chars().map(|c| c.width().unwrap_or(0)).sum()
}

/// Cut plain text to `max` columns.
fn cut(s: &str, max: usize) -> String {
    if width(s) <= max {
        return s.to_string();
    }
    let mut w = 1;
    let mut out: String = s
        .chars()
        .take_while(|c| {
            w += c.width().unwrap_or(0);
            w <= max
        })
        .collect();
    out.push('…');
    out
}

fn no_color() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()))
}

/// Whether both ends are a terminal that can show the interface.
pub fn available() -> bool {
    let ok = io::stdin().is_terminal() && io::stdout().is_terminal() && std::env::var_os("TERM").is_none_or(|t| t != "dumb");
    #[cfg(windows)]
    let ok = ok && crossterm::ansi_support::supports_ansi();
    ok
}

/// Columns and rows; the last column stays free, terminals wrap there.
fn size() -> (usize, usize) {
    let (w, h) = terminal::size().unwrap_or((80, 24));
    ((w as usize).clamp(21, 400) - 1, (h as usize).max(6))
}

/// A spinner for work without a progress count, until dropped.
pub struct Loading {
    stop: Sender<()>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Loading {
    pub fn start(label: &str) -> Self {
        let (stop, rx) = channel();
        let label = label.to_string();
        let thread = std::thread::spawn(move || {
            let t = Instant::now();
            while rx.recv_timeout(TICK) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                let row = format!("{} {} {}", spinner(t), cut(&label, size().0.saturating_sub(8)), dim(&format!("{}s", t.elapsed().as_secs())));
                print!("\r{}\x1b[K", if no_color() { strip_sgr(&row) } else { row });
                let _ = io::stdout().flush();
            }
            print!("\r\x1b[K");
            let _ = io::stdout().flush();
        });
        Self { stop, thread: Some(thread) }
    }
}

impl Drop for Loading {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The rows at the bottom that can still change.
#[derive(Default)]
struct Screen {
    rows: Vec<String>,
    /// Rows of the live region that no longer fit the window: in the scrollback, final.
    frozen: usize,
    /// Where the terminal's cursor is, in the live region.
    cursor: (usize, usize),
    out: String,
}

impl Screen {
    /// Repaint the rows that changed. `cursor`: where to show it (hidden otherwise).
    fn draw(&mut self, rows: Vec<String>, cursor: Option<(usize, usize)>, height: usize) {
        let same = self.rows.iter().zip(&rows).take_while(|(a, b)| a == b).count();
        let from = same.max(self.frozen);
        self.out.push_str("\x1b[?25l");
        if from < rows.len() || rows.len() < self.rows.len() {
            // Start at the end of the last kept row, or at the region's first row.
            let start = from.min(rows.len()).max(self.frozen);
            let anchor = start.saturating_sub(1).max(self.frozen);
            self.go(anchor);
            for (i, r) in rows.iter().enumerate().skip(anchor) {
                if i > anchor {
                    self.out.push_str("\r\n");
                }
                self.out.push_str("\x1b[2K");
                self.out.push_str(r);
            }
            self.out.push_str("\x1b[J");
            self.cursor.0 = rows.len().saturating_sub(1).max(anchor);
            self.frozen = self.frozen.max(rows.len().saturating_sub(height - 1));
            self.rows = rows;
        }
        if let Some((y, x)) = cursor {
            self.go(y);
            if x > 0 {
                self.out.push_str(&format!("\x1b[{x}C"));
            }
            self.cursor.1 = x;
            self.out.push_str("\x1b[?25h");
        }
    }

    /// Move to the start of a live row.
    fn go(&mut self, y: usize) {
        self.out.push('\r');
        match (self.cursor.0, y) {
            (a, b) if a > b => self.out.push_str(&format!("\x1b[{}A", a - b)),
            (a, b) if a < b => self.out.push_str(&format!("\x1b[{}B", b - a)),
            _ => {}
        }
        self.cursor = (y, 0);
    }

    /// Make `rows` permanent in place of the live region, and start a new one below.
    fn commit(&mut self, rows: Vec<String>, height: usize) {
        if rows.is_empty() {
            return;
        }
        let last = rows.len() - 1;
        self.draw(rows, None, height);
        self.go(last.max(self.frozen));
        self.out.push_str("\r\n");
        (self.rows, self.frozen, self.cursor) = (Vec::new(), 0, (0, 0));
    }

    /// The window changed: terminals rewrap long rows, so count again how far up the region starts.
    fn resized(&mut self, cols: usize) {
        let up: usize =
            self.rows[self.frozen.min(self.cursor.0)..self.cursor.0].iter().map(|r| width(r).max(1).div_ceil(cols)).sum::<usize>() + self.cursor.1 / cols;
        if up > 0 {
            self.out.push_str(&format!("\x1b[{up}A"));
        }
        self.out.push_str("\r\x1b[J");
        (self.rows, self.frozen, self.cursor) = (Vec::new(), 0, (0, 0));
    }

    fn flush(&mut self) {
        if self.out.is_empty() {
            return;
        }
        let out = std::mem::take(&mut self.out);
        let out = if no_color() { drop_colors(&out) } else { out };
        // Synchronized update: terminals that know it show the frame at once.
        let mut o = io::stdout().lock();
        let _ = write!(o, "\x1b[?2026h{out}\x1b[?2026l");
        let _ = o.flush();
    }
}

/// Remove color sequences, keep cursor movement.
fn drop_colors(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find("\x1b[") {
        out.push_str(&rest[..i]);
        let end = rest[i + 2..].find(|c: char| c.is_ascii_alphabetic()).map_or(rest.len(), |e| i + 3 + e);
        if !rest[..end].ends_with('m') {
            out.push_str(&rest[i..end]);
        }
        rest = &rest[end..];
    }
    out + rest
}

/// Raw mode for as long as the interface runs.
struct Raw;

impl Raw {
    fn new() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        let _ = execute!(io::stdout(), event::EnableBracketedPaste);
        Ok(Raw)
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), event::DisableBracketedPaste);
        print!("\x1b[?25h");
        let _ = io::stdout().flush();
        let _ = terminal::disable_raw_mode();
    }
}

pub enum Input {
    Message(String),
    Clear,
    Exit,
}

/// Why an answer ended.
#[derive(Clone, Copy, PartialEq)]
pub enum End {
    Done,
    Stopped,
    Limit,
}

/// Receives an answer while it is generated.
pub struct Sink<'a> {
    tx: Sender<Msg>,
    stop: &'a AtomicBool,
}

enum Msg {
    Token(Instant),
    /// Text, and whether it is the model's reasoning.
    Text(String, bool),
}

impl Sink<'_> {
    /// One token was generated; `false` when the user stopped the answer.
    pub fn token(&self) -> bool {
        let _ = self.tx.send(Msg::Token(Instant::now()));
        !self.stop.load(Relaxed)
    }

    pub fn text(&self, text: String, reasoning: bool) {
        let _ = self.tx.send(Msg::Text(text, reasoning));
    }
}

pub struct Ui {
    _raw: Raw,
    screen: Screen,
    editor: Editor,
    title: String,
    info: Vec<(&'static str, String)>,
    /// Context length and how much of it the conversation takes.
    context: usize,
    pub used: usize,
}

impl Ui {
    /// `info`: the rows of the header.
    pub fn new(title: &str, info: Vec<(&'static str, String)>, context: usize) -> io::Result<Self> {
        let mut ui = Ui { _raw: Raw::new()?, screen: Screen::default(), editor: Editor::default(), title: title.into(), info, context, used: 0 };
        ui.header();
        Ok(ui)
    }

    fn print(&mut self, rows: Vec<String>) {
        self.screen.commit(rows, size().1);
        self.screen.flush();
    }

    fn header(&mut self) {
        let max = size().0.saturating_sub(6);
        let mut body = vec![(format!("✦ AmaFloat {}", env!("CARGO_PKG_VERSION")), String::new()), (String::new(), String::new())];
        body.extend(self.info.iter().map(|(k, v)| (format!("{k:<9}"), cut(v, max.saturating_sub(9)))));
        let w = body.iter().map(|(k, v)| width(k) + width(v)).max().unwrap_or(0);
        let mut rows = vec![dim(&format!("╭{}╮", "─".repeat(w + 4)))];
        for (i, (k, v)) in body.iter().enumerate() {
            let pad = " ".repeat(w - width(k) - width(v));
            let k = if i == 0 { accent(k) } else { dim(k) };
            rows.push(format!("{}  {k}{v}{pad}  {}", dim("│"), dim("│")));
        }
        rows.push(dim(&format!("╰{}╯", "─".repeat(w + 4))));
        rows.push(String::new());
        self.print(rows);
    }

    /// Forget what is on the screen and show the header again.
    pub fn clear(&mut self) {
        self.used = 0;
        self.screen = Screen::default();
        self.screen.out.push_str("\x1b[2J\x1b[H");
        self.header();
    }

    pub fn error(&mut self, text: &str) {
        self.print(vec![format!("{RED}  {}{OFF}", cut(text, size().0.saturating_sub(2))), String::new()]);
    }

    fn help(&mut self) {
        let mut rows: Vec<String> = COMMANDS.iter().map(|(c, d)| format!("  {}{}", accent(&format!("{c:<13}")), dim(d))).collect();
        rows.push(String::new());
        for (k, d) in [
            ("Enter", "send"),
            ("Alt+Enter", "new line (also Ctrl+J, or \\ then Enter)"),
            ("Up / Down", "earlier messages"),
            ("Esc", "stop the answer"),
            ("Ctrl+C", "stop the answer, clear the input, twice to quit"),
        ] {
            rows.push(format!("  {k:<13}{}", dim(d)));
        }
        rows.push(String::new());
        self.print(rows);
    }

    /// Commands that match what is typed.
    fn matches(&self) -> Vec<(&'static str, &'static str)> {
        let t = self.editor.text();
        if t.starts_with('/') { COMMANDS.into_iter().filter(|(c, _)| c.starts_with(&t)).collect() } else { Vec::new() }
    }

    fn draw_input(&mut self, selected: usize, quitting: bool) {
        let (w, h) = size();
        let (mut text, (mut y, x)) = self.editor.layout(w - 3);
        let max = h.saturating_sub(4 + COMMANDS.len()).max(1);
        if text.len() > max {
            let from = y.saturating_sub(max - 1);
            text = text[from..(from + max).min(text.len())].to_vec();
            y -= from;
        }
        let rule = dim(&"─".repeat(w));
        let mut rows = vec![rule.clone()];
        for (i, t) in text.iter().enumerate() {
            rows.push(format!("{}{t}", if i == 0 { accent("› ") } else { "  ".into() }));
        }
        if self.editor.is_empty() {
            rows[1].push_str(&dim(&cut("Ask anything, or / for commands", w - 3)));
        }
        rows.push(rule);
        let matches = self.matches();
        if quitting {
            rows.push(dim("  Press Ctrl+C again to quit"));
        } else if matches.is_empty() {
            rows.push(dim(&format!("  {}", cut(&format!("{} · context {} / {}", self.title, self.used, self.context), w - 2))));
        }
        for (i, (c, d)) in matches.iter().enumerate() {
            let c = format!("{c:<10}");
            rows.push(format!("{} {}", if i == selected { accent(&format!("› {c}")) } else { format!("  {c}") }, dim(&cut(d, w.saturating_sub(13)))));
        }
        self.screen.draw(rows, Some((1 + y, 2 + x)), h);
        self.screen.flush();
    }

    /// Wait for a message or a command.
    pub fn read(&mut self) -> io::Result<Input> {
        let (mut selected, mut quitting) = (0, false);
        loop {
            self.draw_input(selected, quitting);
            let key = match event::read()? {
                Event::Paste(s) => {
                    self.editor.insert(&s);
                    (selected, quitting) = (0, false);
                    continue;
                }
                Event::Resize(w, _) => {
                    self.screen.resized((w as usize).max(1));
                    continue;
                }
                Event::Key(k) if k.kind != KeyEventKind::Release => k,
                _ => continue,
            };
            let ctrl = key.modifiers.contains(KeyModifiers::CONTROL) && !key.modifiers.contains(KeyModifiers::ALT);
            let matches = self.matches();
            let again = std::mem::take(&mut quitting);
            match key.code {
                KeyCode::Char('c') if ctrl => {
                    if again {
                        return self.leave();
                    }
                    quitting = self.editor.is_empty();
                    self.editor.set("");
                }
                KeyCode::Char('d') if ctrl && self.editor.is_empty() => return self.leave(),
                KeyCode::Up if matches.len() > 1 => selected = selected.saturating_sub(1),
                KeyCode::Down if matches.len() > 1 => selected = (selected + 1).min(matches.len() - 1),
                KeyCode::Tab => {
                    if let Some((c, _)) = matches.get(selected) {
                        self.editor.set(c);
                    }
                }
                KeyCode::Enter if key.modifiers.is_empty() && !pasting()? => {
                    if let Some((c, _)) = matches.get(selected) {
                        self.editor.set(c);
                    } else if self.editor.text().ends_with('\\') {
                        self.editor.set(self.editor.text().trim_end_matches('\\'));
                        self.editor.insert("\n");
                        continue;
                    }
                    if self.editor.text().trim().is_empty() {
                        continue;
                    }
                    let text = self.editor.submit();
                    match text.trim() {
                        "/exit" | "/quit" => return self.leave(),
                        "/clear" => return Ok(Input::Clear),
                        "/help" => self.help(),
                        _ => {
                            self.echo(&text);
                            return Ok(Input::Message(text.trim().to_string()));
                        }
                    }
                    selected = 0;
                }
                _ => {
                    self.edit(key);
                    selected = 0;
                }
            }
        }
    }

    fn leave(&mut self) -> io::Result<Input> {
        self.screen.draw(Vec::new(), None, size().1);
        self.screen.flush();
        Ok(Input::Exit)
    }

    fn edit(&mut self, key: KeyEvent) {
        let e = &mut self.editor;
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Enter => e.insert("\n"),
            KeyCode::Backspace if ctrl || alt => e.kill(Editor::word_left),
            KeyCode::Backspace => e.backspace(),
            KeyCode::Delete => e.delete(),
            KeyCode::Left if ctrl || alt => e.word_left(),
            KeyCode::Right if ctrl || alt => e.word_right(),
            KeyCode::Left => e.left(),
            KeyCode::Right => e.right(),
            KeyCode::Home => e.home(),
            KeyCode::End => e.end(),
            KeyCode::Up => e.vertical(true, size().0 - 3),
            KeyCode::Down => e.vertical(false, size().0 - 3),
            // AltGr arrives as Ctrl+Alt on Windows.
            KeyCode::Char(c) if !ctrl && !alt || ctrl && alt => e.insert(c.encode_utf8(&mut [0; 4])),
            KeyCode::Char('b') if alt => e.word_left(),
            KeyCode::Char('f') if alt => e.word_right(),
            KeyCode::Char('j') if ctrl => e.insert("\n"),
            KeyCode::Char('a') if ctrl => e.home(),
            KeyCode::Char('e') if ctrl => e.end(),
            KeyCode::Char('w') if ctrl => e.kill(Editor::word_left),
            KeyCode::Char('u') if ctrl => e.kill(Editor::home),
            KeyCode::Char('k') if ctrl => e.kill(Editor::end),
            KeyCode::Char('d') if ctrl => e.delete(),
            _ => {}
        }
    }

    /// The sent message, above the answer.
    fn echo(&mut self, text: &str) {
        let text = markdown::wrap_text(text.trim(), size().0 - 3);
        let mut rows: Vec<String> =
            text.iter().enumerate().map(|(i, r)| format!("{}\x1b[0;1m{r}{OFF}", if i == 0 { accent("› ") } else { "  ".into() })).collect();
        rows.push(String::new());
        self.print(rows);
    }

    /// Run `generate` on this thread and show the answer it feeds to the sink.
    pub fn answer<T>(&mut self, generate: impl FnOnce(&Sink) -> anyhow::Result<(T, End)>) -> anyhow::Result<T> {
        let (tx, rx) = channel();
        let stop = AtomicBool::new(false);
        let end = std::sync::Mutex::new(None);
        std::thread::scope(|s| {
            let shown = s.spawn(|| self.show(rx, &stop, &end));
            let sink = Sink { tx, stop: &stop };
            let r = generate(&sink);
            *end.lock().unwrap() = r.as_ref().ok().map(|(_, e)| *e);
            drop(sink);
            shown.join().map_err(|_| anyhow::anyhow!("the terminal interface failed"))?;
            r.map(|(v, _)| v)
        })
    }

    fn show(&mut self, rx: Receiver<Msg>, stop: &AtomicBool, end: &std::sync::Mutex<Option<End>>) {
        let start = Instant::now();
        let mut md = Markdown::new(size().0 - 2);
        // The first and the latest token.
        let mut times: Option<(Instant, Instant)> = None;
        let (mut tokens, mut lead, mut reasoning, mut finished) = (0usize, true, false, false);
        while !finished {
            let mut done = Vec::new();
            loop {
                match rx.try_recv() {
                    Ok(Msg::Token(t)) => {
                        tokens += 1;
                        times = Some((times.map_or(t, |(a, _)| a), t));
                    }
                    Ok(Msg::Text(text, r)) => {
                        if r != reasoning {
                            margin(md.finish(), &mut lead, reasoning, &mut done);
                            if !lead {
                                done.push(String::new());
                            }
                            reasoning = r;
                        }
                        margin(md.push(&text), &mut lead, reasoning, &mut done);
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        finished = true;
                        margin(md.finish(), &mut lead, reasoning, &mut done);
                        break;
                    }
                }
            }
            let (w, h) = size();
            self.screen.commit(done, h);
            let speed = times.filter(|(a, b)| b > a).map(|(a, b)| (tokens - 1) as f64 / (b - a).as_secs_f64());
            let count = format!("{tokens} token{}", if tokens == 1 { "" } else { "s" });
            let speed = speed.map(|s| format!(" · {s:.1} tok/s")).unwrap_or_default();
            if finished {
                let first = times.map(|(a, _)| format!(" · first token {:.2} s", (a - start).as_secs_f64())).unwrap_or_default();
                let why = match *end.lock().unwrap() {
                    Some(End::Stopped) => " · stopped",
                    Some(End::Limit) => " · length limit reached",
                    _ => "",
                };
                let row = dim(&format!("  {}", cut(&format!("{count}{speed}{first}{why}"), w - 2)));
                let rows = if lead { vec![row, String::new()] } else { vec![String::new(), row, String::new()] };
                self.screen.commit(rows, h);
                self.screen.flush();
                return;
            }
            let mut rows = Vec::new();
            margin(md.live(), &mut { lead }, reasoning, &mut rows);
            if !lead || !rows.is_empty() {
                rows.push(String::new());
            }
            let state = if tokens == 0 { format!("Thinking… {}s", start.elapsed().as_secs()) } else { format!("{count}{speed}") };
            rows.push(format!("{} {}", spinner(start), dim(&cut(&format!("{state} · Esc to stop"), w - 2))));
            self.screen.draw(rows, None, h);
            self.screen.flush();
            // Keys, for up to one frame.
            let frame = Instant::now();
            while let Ok(true) = event::poll(Duration::from_millis(33).saturating_sub(frame.elapsed())) {
                match event::read() {
                    Ok(Event::Key(k)) if k.kind != KeyEventKind::Release => match k.code {
                        KeyCode::Esc => stop.store(true, Relaxed),
                        KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => stop.store(true, Relaxed),
                        // Typing ahead: it shows up in the input field after the answer.
                        KeyCode::Char(_) | KeyCode::Backspace => self.edit(k),
                        _ => {}
                    },
                    Ok(Event::Paste(s)) => self.editor.insert(&s),
                    Ok(Event::Resize(w, _)) => {
                        self.screen.resized((w as usize).max(1));
                        md.set_width(size().0 - 2);
                    }
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
        }
    }
}

/// Indent rows of an answer, with a mark on its first one. Leading blank rows are dropped.
fn margin(rows: Vec<String>, lead: &mut bool, reasoning: bool, out: &mut Vec<String>) {
    for r in rows {
        if *lead && r.is_empty() {
            continue;
        }
        let r = if reasoning { dim(&strip_sgr(&r)) } else { r };
        out.push(format!("{}{r}", if std::mem::take(lead) { accent("✦ ") } else { "  ".into() }));
    }
}

/// Windows has no bracketed paste: an Enter with more input right behind it is a pasted newline.
fn pasting() -> io::Result<bool> {
    Ok(cfg!(windows) && event::poll(Duration::ZERO)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Just enough of a terminal: rows with a scrollback, cursor movement and erasing.
    struct Term {
        rows: Vec<Vec<char>>,
        top: usize,
        y: usize,
        x: usize,
        height: usize,
    }

    impl Term {
        fn new(height: usize) -> Self {
            Term { rows: vec![Vec::new(); height], top: 0, y: 0, x: 0, height }
        }

        fn feed(&mut self, s: &str) {
            let mut it = s.chars();
            while let Some(c) = it.next() {
                match c {
                    '\r' => self.x = 0,
                    '\n' if self.y + 1 == self.height => {
                        self.top += 1;
                        self.rows.push(Vec::new());
                    }
                    '\n' => self.y += 1,
                    '\x1b' => {
                        assert_eq!(it.next(), Some('['));
                        let mut arg = String::new();
                        let cmd = loop {
                            let c = it.next().unwrap();
                            if c.is_ascii_alphabetic() {
                                break c;
                            }
                            arg.push(c);
                        };
                        let n = arg.parse().unwrap_or(1);
                        let row = self.top + self.y;
                        match cmd {
                            'A' => self.y = self.y.saturating_sub(n),
                            'B' => self.y = (self.y + n).min(self.height - 1),
                            'C' => self.x += n,
                            'K' => self.rows[row].clear(),
                            'J' => {
                                self.rows[row].truncate(self.x);
                                self.rows[row + 1..].iter_mut().for_each(Vec::clear);
                            }
                            _ => {}
                        }
                    }
                    c => {
                        let row = &mut self.rows[self.top + self.y];
                        row.resize(row.len().max(self.x + 1), ' ');
                        row[self.x] = c;
                        self.x += 1;
                    }
                }
            }
        }

        fn text(&self) -> String {
            self.rows.iter().map(|r| r.iter().collect::<String>()).collect::<Vec<_>>().join("\n").trim_end().to_string()
        }
    }

    fn rows(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn repaints_only_the_live_region() {
        let (mut t, mut s) = (Term::new(5), Screen::default());
        let mut step = |f: &mut dyn FnMut(&mut Screen), want: &str| {
            f(&mut s);
            t.feed(&std::mem::take(&mut s.out));
            assert_eq!(t.text(), rows(want).join("\n"));
        };
        step(&mut |s| s.draw(rows("a b"), None, 5), "a b");
        step(&mut |s| s.draw(rows("a c d"), Some((1, 1)), 5), "a c d");
        step(&mut |s| s.draw(rows("x"), None, 5), "x");
        step(&mut |s| s.commit(rows("h1 h2"), 5), "h1 h2");
        step(&mut |s| s.draw(rows("1 2 3"), Some((0, 0)), 5), "h1 h2 1 2 3");
        step(&mut |s| s.draw(rows("1 2 4 5 6 7"), None, 5), "h1 h2 1 2 4 5 6 7");
        // Rows 1 and 2 are in the scrollback now.
        step(&mut |s| s.draw(rows("1 2 4 5 8"), None, 5), "h1 h2 1 2 4 5 8");
        step(&mut |s| s.commit(rows("1 2 4 5 8 9"), 5), "h1 h2 1 2 4 5 8 9");
        step(&mut |s| s.draw(rows("z"), None, 5), "h1 h2 1 2 4 5 8 9 z");
        step(&mut |s| s.draw(Vec::new(), None, 5), "h1 h2 1 2 4 5 8 9");
    }

    #[test]
    fn colors_can_be_dropped() {
        assert_eq!(drop_colors(&format!("\x1b[2K{}\x1b[3A", accent("x"))), "\x1b[2Kx\x1b[3A");
        assert_eq!(cut("漢字漢字", 5), "漢字…");
    }
}
