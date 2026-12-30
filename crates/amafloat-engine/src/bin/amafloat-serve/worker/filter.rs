//! Streaming UTF-8 detokenizer and `<think>` / stop-string output filter.
use super::*;

/// Incremental detokenization: decodes a window of recent tokens and returns the new
/// text once it is complete UTF-8.
#[derive(Default)]
pub struct Detok {
    pub(super) prefix: usize,
    pub(super) read: usize,
    pub keep_special: bool,
}

impl Detok {
    pub fn push(&mut self, tok: &Tokenizer, ids: &[u32]) -> Result<String> {
        let dec = |s: &[u32]| tok.decode(s, !self.keep_special).map_err(anyhow::Error::msg);
        let before = dec(&ids[self.prefix..self.read])?;
        let now = dec(&ids[self.prefix..])?;
        if now.len() > before.len() && !now.ends_with('\u{FFFD}') {
            let piece = now.get(before.len()..).map_or_else(|| now.clone(), str::to_string);
            self.prefix = self.read;
            self.read = ids.len();
            return Ok(piece);
        }
        Ok(String::new())
    }
}

/// Splits the output into reasoning and content and cuts it at stop strings, holding
/// back text that could be the start of a tag or a stop string.
pub struct Filter {
    buf: String,
    stop: Vec<String>,
    split_think: bool,
    in_think: bool,
    /// Nothing emitted yet (a leading <think> is still possible).
    at_start: bool,
    pub stopped: bool,
    /// The text that opens a tool call; from there on the output is collected in `tool`.
    pub tool_open: Option<&'static str>,
    pub tool: Option<String>,
}

pub const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

impl Filter {
    pub fn new(stop: Vec<String>, split_think: bool, think_open: bool) -> Self {
        let stop = stop.into_iter().filter(|s| !s.is_empty()).collect();
        Filter { buf: String::new(), stop, split_think, in_think: split_think && think_open, at_start: true, stopped: false, tool_open: None, tool: None }
    }

    /// Length of the longest suffix of `s` that is a proper prefix of one of `pats`.
    fn held(s: &str, pats: &[&str]) -> usize {
        let mut best = 0;
        for p in pats {
            for n in (1..p.len().min(s.len() + 1)).rev() {
                if n > best && s.is_char_boundary(s.len() - n) && p.as_bytes().starts_with(&s.as_bytes()[s.len() - n..]) {
                    best = n;
                    break;
                }
            }
        }
        best
    }

    pub fn push(&mut self, piece: &str, last: bool) -> (String, String) {
        let (mut content, mut reasoning) = (String::new(), String::new());
        if self.stopped {
            return (content, reasoning);
        }
        if let Some(t) = &mut self.tool {
            t.push_str(piece);
            return (content, reasoning);
        }
        self.buf.push_str(piece);
        loop {
            if self.in_think {
                if let Some(i) = self.buf.find(THINK_CLOSE) {
                    reasoning.push_str(&self.buf[..i]);
                    self.buf.drain(..i + THINK_CLOSE.len());
                    self.in_think = false;
                    // The content starts after the "\n\n" separator (trimmed below).
                    self.at_start = true;
                    continue;
                }
                let keep = if last { 0 } else { Self::held(&self.buf, &[THINK_CLOSE]) };
                let cut = self.buf.len() - keep;
                reasoning.push_str(&self.buf[..cut]);
                self.buf.drain(..cut);
                break;
            }
            if self.split_think && self.at_start {
                let t = self.buf.trim_start();
                if t.starts_with(THINK_OPEN) {
                    let skip = self.buf.len() - t.len() + THINK_OPEN.len();
                    self.buf.drain(..skip);
                    self.in_think = true;
                    continue;
                }
                if !last && THINK_OPEN.starts_with(t) {
                    break; // could still become <think>
                }
            }
            let stop_at = self.stop.iter().filter_map(|s| self.buf.find(s.as_str())).min();
            let tool_at = self.tool_open.and_then(|t| self.buf.find(t));
            if let Some(i) = tool_at.filter(|&i| stop_at.is_none_or(|s| i < s)) {
                let before = if self.at_start && self.split_think { self.buf[..i].trim_start_matches('\n') } else { &self.buf[..i] };
                content.push_str(before.trim_end());
                self.tool = Some(self.buf[i..].to_string());
                self.buf.clear();
                break;
            }
            if let Some(i) = stop_at {
                let before = if self.at_start && self.split_think { self.buf[..i].trim_start_matches('\n') } else { &self.buf[..i] };
                content.push_str(before);
                self.buf.clear();
                self.stopped = true;
                break;
            }
            let mut pats: Vec<&str> = self.stop.iter().map(String::as_str).collect();
            pats.extend(self.tool_open);
            let mut keep = if last { 0 } else { Self::held(&self.buf, &pats) };
            if self.tool_open.is_some() && !last {
                // Whitespace that may precede a call is not part of the content.
                let b = &self.buf[..self.buf.len() - keep];
                keep += b.len() - b.trim_end().len();
            }
            let cut = self.buf.len() - keep;
            if self.at_start && self.split_think {
                // Text after </think> starts without the blank lines.
                let t = self.buf[..cut].trim_start_matches('\n');
                let off = cut - t.len();
                if t.is_empty() && !last {
                    self.buf.drain(..off);
                    break;
                }
                self.buf.drain(..off);
                let cut = cut - off;
                content.push_str(&self.buf[..cut]);
                self.buf.drain(..cut);
                self.at_start = false;
                break;
            }
            content.push_str(&self.buf[..cut]);
            self.buf.drain(..cut);
            break;
        }
        (content, reasoning)
    }
}

