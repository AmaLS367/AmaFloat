//! Streaming markdown to terminal rows. Text comes in arbitrary chunks; finished lines are
//! returned once, the unfinished one (or table) can be drawn again and again with [`Markdown::live`].

use unicode_width::UnicodeWidthChar;

const BOLD: u16 = 1;
const ITALIC: u16 = 2;
const DIM: u16 = 4;
const STRIKE: u16 = 8;
const UNDERLINE: u16 = 16;
const ACCENT: u16 = 32;
const CODE: u16 = 64;
const STRING: u16 = 128;
const NUMBER: u16 = 256;

/// A character and its style flags.
type Cell = (char, u16);

fn sgr(s: u16) -> String {
    let mut out = String::from("\x1b[0");
    for (flag, code) in
        [(BOLD, ";1"), (DIM, ";2"), (ITALIC, ";3"), (UNDERLINE, ";4"), (STRIKE, ";9"), (ACCENT, super::ACCENT), (CODE, ";36"), (STRING, ";32"), (NUMBER, ";33")]
    {
        if s & flag != 0 {
            out.push_str(code);
        }
    }
    out.push('m');
    out
}

fn cells(text: &str, style: u16) -> Vec<Cell> {
    text.chars().map(|c| (c, style)).collect()
}

fn width(c: &[Cell]) -> usize {
    c.iter().map(|(c, _)| c.width().unwrap_or(0)).sum()
}

fn paint(row: &[Cell]) -> String {
    let mut out = String::new();
    let mut now = 0;
    for &(c, s) in row {
        if s != now {
            out.push_str(&sgr(s));
            now = s;
        }
        out.push(c);
    }
    if now != 0 {
        out.push_str("\x1b[0m");
    }
    out
}

/// Greedy word wrap; words longer than a row are cut.
fn wrap(text: &[Cell], first: &[Cell], rest: &[Cell], max: usize) -> Vec<Vec<Cell>> {
    let mut rows = Vec::new();
    let mut row = first.to_vec();
    let (mut start, mut w) = (row.len(), width(first));
    // Index in `row` just after the last space.
    let mut brk = None;
    for &(c, s) in text {
        let cw = c.width().unwrap_or(0);
        if w + cw > max && row.len() > start {
            if c == ' ' {
                rows.push(std::mem::replace(&mut row, rest.to_vec()));
                (start, w, brk) = (row.len(), width(rest), None);
                continue;
            }
            let tail = row.split_off(brk.unwrap_or(row.len()));
            while row.len() > start && row.last().is_some_and(|c| c.0 == ' ') {
                row.pop();
            }
            rows.push(std::mem::replace(&mut row, rest.to_vec()));
            start = row.len();
            row.extend(tail);
            w = width(&row);
            brk = None;
        }
        row.push((c, s));
        w += cw;
        if c == ' ' {
            brk = Some(row.len());
        }
    }
    rows.push(row);
    rows
}

/// Plain text wrapped at words.
pub fn wrap_text(text: &str, max: usize) -> Vec<String> {
    text.lines().flat_map(|l| wrap(&cells(l, 0), &[], &[], max)).map(|r| paint(&r)).collect()
}

/// Bold, italic, strikethrough, code and links. `live`: the line is still being written, so a
/// marker without its closing one already applies.
fn inline(text: &str, base: u16, live: bool) -> Vec<Cell> {
    let t: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    let find = |from: usize, pat: &[char]| (from..(t.len() + 1).saturating_sub(pat.len())).find(|&j| t[j..].starts_with(pat));
    while i < t.len() {
        let c = t[i];
        if c == '\\' && t.get(i + 1).is_some_and(char::is_ascii_punctuation) {
            out.push((t[i + 1], base));
            i += 2;
            continue;
        }
        if c == '`' {
            let n = t[i..].iter().take_while(|&&c| c == '`').count();
            let end = find(i + n, &vec!['`'; n]);
            if let Some(e) = end.or(live.then_some(t.len())) {
                out.extend(t[i + n..e].iter().map(|&c| (c, base | CODE)));
                i = (e + n).min(t.len());
                continue;
            }
            out.extend(t[i..i + n].iter().map(|&c| (c, base)));
            i += n;
            continue;
        }
        if matches!(c, '*' | '_' | '~') {
            let run = t[i..].iter().take_while(|&&x| x == c).count();
            let (n, style) = match (c, run) {
                ('~', 2) => (2, STRIKE),
                ('~', _) => (0, 0),
                (_, 1) => (1, ITALIC),
                (_, 2) => (2, BOLD),
                (_, 3) => (3, BOLD | ITALIC),
                _ => (0, 0),
            };
            let word = |j: usize| t.get(j).is_some_and(|c| c.is_alphanumeric());
            let opens = n > 0 && t.get(i + n).is_some_and(|c| !c.is_whitespace()) && !(c == '_' && i > 0 && word(i - 1));
            if opens {
                let pat = vec![c; n];
                let mut end = None;
                let mut j = i + n + 1;
                while let Some(e) = find(j, &pat) {
                    // For `*`, skip the `**` of bold text inside.
                    let whole = t[e..].iter().take_while(|&&x| x == c).count() == n || n > 1;
                    if whole && !t[e - 1].is_whitespace() && t[e - 1] != '\\' && !(c == '_' && word(e + n)) {
                        end = Some(e);
                        break;
                    }
                    j = e + t[e..].iter().take_while(|&&x| x == c).count();
                }
                if let Some(e) = end.or(live.then_some(t.len())) {
                    let inner: String = t[i + n..e].iter().collect();
                    out.extend(inline(&inner, base | style, live));
                    i = (e + n).min(t.len());
                    continue;
                }
            }
            out.extend(t[i..i + run].iter().map(|&c| (c, base)));
            i += run;
            continue;
        }
        if c == '['
            && let Some(m) = find(i + 1, &[']', '('])
            && let Some(e) = find(m + 2, &[')'])
            && !t[i + 1..m].contains(&'[')
        {
            let (label, url): (String, String) = (t[i + 1..m].iter().collect(), t[m + 2..e].iter().collect());
            out.extend(inline(&label, base | UNDERLINE, live));
            if label != url {
                out.extend(cells(&format!(" ({url})"), base | DIM));
            }
            i = e + 1;
            continue;
        }
        out.push((c, base));
        i += 1;
    }
    out
}

const KEYWORDS: &str = " as async await break case catch class const continue def default do elif else enum except export extends false False finally fn for from func function if impl import in interface is let loop match mod mut namespace new None nil not null or and package pass private protected pub public raise return self Self static struct super switch then this throw trait true True try type typeof union unsafe use using var void where while with yield fi done esac echo SELECT FROM WHERE JOIN ON GROUP ORDER BY INSERT INTO VALUES UPDATE SET CREATE TABLE AND OR NOT NULL LIMIT ";

/// A line of code, lightly highlighted: comments, strings, numbers and common keywords.
fn code(line: &str, lang: &str) -> Vec<Cell> {
    if matches!(lang, "" | "text" | "txt" | "plain" | "console" | "output" | "markdown" | "md") {
        return cells(line, 0);
    }
    let hash =
        matches!(lang, "python" | "py" | "bash" | "sh" | "shell" | "zsh" | "fish" | "yaml" | "yml" | "toml" | "ruby" | "rb" | "r" | "dockerfile" | "make");
    let t: Vec<char> = line.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < t.len() {
        let c = t[i];
        let comment = if hash {
            c == '#' && (i == 0 || t[i - 1].is_whitespace())
        } else {
            t[i..].starts_with(&['/', '/']) || (lang == "sql" && t[i..].starts_with(&['-', '-']))
        };
        let (end, style) = if comment {
            (t.len(), DIM | ITALIC)
        } else if matches!(c, '"' | '\'' | '`') {
            let mut j = i + 1;
            while j < t.len() && t[j] != c {
                j += if t[j] == '\\' { 2 } else { 1 };
            }
            // An unpaired quote is a lifetime or an apostrophe.
            if j < t.len() { (j + 1, STRING) } else { (i + 1, 0) }
        } else if c.is_alphanumeric() || c == '_' {
            let j = i + t[i..].iter().take_while(|c| c.is_alphanumeric() || **c == '_').count();
            let word: String = t[i..j].iter().collect();
            let style = if c.is_ascii_digit() {
                NUMBER
            } else if KEYWORDS.contains(&format!(" {word} ")) {
                ACCENT
            } else {
                0
            };
            (j, style)
        } else {
            (i + 1, 0)
        };
        out.extend(t[i..end].iter().map(|&c| (c, style)));
        i = end;
    }
    out
}

fn table_cells(line: &str) -> Vec<String> {
    let line = line.trim();
    let line = line.strip_prefix('|').unwrap_or(line);
    let line = line.strip_suffix('|').unwrap_or(line);
    let mut out = vec![String::new()];
    let mut esc = false;
    for c in line.chars() {
        match c {
            '|' if !esc => out.push(String::new()),
            _ => {
                if c == '|' {
                    out.last_mut().unwrap().pop();
                }
                out.last_mut().unwrap().push(c);
            }
        }
        esc = c == '\\';
    }
    out.iter().map(|s| s.trim().to_string()).collect()
}

fn table(lines: &[String], max: usize, live: bool) -> Vec<Vec<Cell>> {
    let is_rule = |r: &[String]| r.iter().all(|c| c.contains('-') && c.chars().all(|c| matches!(c, '-' | ':')));
    let raw: Vec<Vec<String>> = lines.iter().map(|l| table_cells(l)).collect();
    let head = raw.get(1).is_some_and(|r| is_rule(r));
    let rows: Vec<Vec<Vec<Cell>>> = raw
        .iter()
        .enumerate()
        .filter(|(i, r)| !(*i == 1 && is_rule(r)))
        .map(|(i, r)| r.iter().map(|c| inline(c, if i == 0 && head { BOLD } else { 0 }, live)).collect())
        .collect();
    let n = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut w: Vec<usize> = (0..n).map(|k| rows.iter().filter_map(|r| r.get(k)).map(|c| width(c)).max().unwrap_or(0).max(1)).collect();
    // Take from the widest column until the table fits.
    while w.iter().sum::<usize>() + 3 * n.saturating_sub(1) > max {
        let k = (0..n).max_by_key(|&k| w[k]).unwrap();
        if w[k] <= 2 {
            break;
        }
        w[k] -= 1;
    }
    let mut out = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        let parts: Vec<Vec<Vec<Cell>>> = (0..n).map(|k| wrap(r.get(k).map_or(&[][..], |c| c), &[], &[], w[k])).collect();
        for y in 0..parts.iter().map(Vec::len).max().unwrap_or(0) {
            let mut row = Vec::new();
            for (k, p) in parts.iter().enumerate() {
                if k > 0 {
                    row.extend(cells(" │ ", DIM));
                }
                let cell = p.get(y).map_or(&[][..], |c| c);
                row.extend_from_slice(cell);
                if k + 1 < n {
                    row.extend(std::iter::repeat_n((' ', 0), w[k].saturating_sub(width(cell))));
                }
            }
            out.push(row);
        }
        if i == 0 && head {
            out.push(cells(&w.iter().map(|&w| "─".repeat(w)).collect::<Vec<_>>().join("─┼─"), DIM));
        }
    }
    // Too many columns for the window: cut them off.
    for row in &mut out {
        while width(row) > max {
            row.pop();
        }
    }
    out
}

pub struct Markdown {
    width: usize,
    /// The unfinished line.
    line: String,
    /// Language of the open code block and its fence.
    fence: Option<(String, String)>,
    table: Vec<String>,
}

impl Markdown {
    pub fn new(width: usize) -> Self {
        Self { width: width.max(10), line: String::new(), fence: None, table: Vec::new() }
    }

    pub fn set_width(&mut self, width: usize) {
        self.width = width.max(10);
    }

    /// Feed text; returns the rows that are final.
    pub fn push(&mut self, text: &str) -> Vec<String> {
        let mut rows = Vec::new();
        for c in text.chars() {
            match c {
                '\n' => {
                    let line = std::mem::take(&mut self.line);
                    self.finish_line(&line, &mut rows);
                }
                '\t' => self.line.push_str("    "),
                // The model must not send escape sequences to the terminal.
                c if c.is_control() => {}
                c => self.line.push(c),
            }
        }
        rows.iter().map(|r| paint(r)).collect()
    }

    /// The rows of the unfinished line or table.
    pub fn live(&self) -> Vec<String> {
        let mut rows = Vec::new();
        let is_table = self.fence.is_none() && self.line.trim_start().starts_with('|');
        if !self.table.is_empty() || is_table {
            let mut lines = self.table.clone();
            if is_table {
                lines.push(self.line.clone());
            }
            rows.extend(table(&lines, self.width, true));
        }
        // Not yet: it may become a fence.
        let fence_start = !self.line.is_empty() && self.line.trim().chars().all(|c| c == '`');
        if !is_table && !self.line.is_empty() && !fence_start && !(self.fence.is_none() && self.line.trim_start().starts_with("```")) {
            rows.extend(self.block(&self.line, true));
        }
        rows.iter().map(|r| paint(r)).collect()
    }

    /// The rest, at the end of the text.
    pub fn finish(&mut self) -> Vec<String> {
        let mut rows = Vec::new();
        let line = std::mem::take(&mut self.line);
        if !line.is_empty() {
            self.finish_line(&line, &mut rows);
        }
        self.end_table(&mut rows);
        self.fence = None;
        rows.iter().map(|r| paint(r)).collect()
    }

    fn end_table(&mut self, rows: &mut Vec<Vec<Cell>>) {
        if !self.table.is_empty() {
            rows.extend(table(&std::mem::take(&mut self.table), self.width, false));
        }
    }

    fn finish_line(&mut self, line: &str, rows: &mut Vec<Vec<Cell>>) {
        let t = line.trim();
        if let Some((_, fence)) = &self.fence {
            if t.starts_with(fence.as_str()) && t.chars().all(|c| fence.starts_with(c)) {
                self.fence = None;
            } else {
                rows.extend(self.block(line, false));
            }
            return;
        }
        if t.starts_with('|') {
            self.table.push(line.to_string());
            return;
        }
        self.end_table(rows);
        for f in ['`', '~'] {
            let n = t.chars().take_while(|&c| c == f).count();
            if n >= 3 && !t[n..].contains(f) {
                let lang = t[n..].split_whitespace().next().unwrap_or("").to_lowercase();
                if !lang.is_empty() {
                    rows.push(cells(&format!("  {lang}"), DIM));
                }
                self.fence = Some((lang, f.to_string().repeat(n)));
                return;
            }
        }
        rows.extend(self.block(line, false));
    }

    /// One line outside tables.
    fn block(&self, line: &str, live: bool) -> Vec<Vec<Cell>> {
        if let Some((lang, _)) = &self.fence {
            let pad = cells("  ", 0);
            let text = code(line, lang);
            // Cut at the edge instead of at words: the indentation matters.
            let mut rows = vec![pad.clone()];
            let mut w = 2;
            for c in text {
                let cw = c.0.width().unwrap_or(0);
                if w + cw > self.width {
                    rows.push(pad.clone());
                    w = 2;
                }
                rows.last_mut().unwrap().push(c);
                w += cw;
            }
            return rows;
        }
        let t = line.trim_start();
        let indent = cells(&" ".repeat((line.len() - t.len()).min(self.width / 3)), 0);
        let hashes = t.chars().take_while(|&c| c == '#').count();
        if (1..=6).contains(&hashes) && t[hashes..].starts_with(' ') {
            let text = t[hashes..].trim().trim_end_matches('#').trim_end();
            return wrap(&inline(text, BOLD | if hashes < 3 { ACCENT } else { 0 }, live), &[], &[], self.width);
        }
        let solid: String = t.chars().filter(|c| !c.is_whitespace()).collect();
        if !live && solid.len() >= 3 && ["-", "*", "_"].iter().any(|c| solid.replace(c, "").is_empty()) {
            return vec![cells(&"─".repeat(self.width.min(40)), DIM)];
        }
        if let Some(q) = t.strip_prefix('>') {
            let bar = cells("▌ ", DIM);
            return wrap(&inline(q.trim_start(), ITALIC, live), &bar, &bar, self.width);
        }
        let digits = t.chars().take_while(char::is_ascii_digit).count();
        let marker = if ["- ", "* ", "+ "].iter().any(|m| t.starts_with(m)) {
            Some((1, "• ".to_string()))
        } else if (1..=4).contains(&digits) && (t[digits..].starts_with(". ") || t[digits..].starts_with(") ")) {
            Some((digits + 1, format!("{} ", &t[..=digits])))
        } else {
            None
        };
        if let Some((n, mut mark)) = marker {
            let mut body = t[n..].trim_start();
            for (from, to) in [("[ ] ", "☐ "), ("[x] ", "☑ "), ("[X] ", "☑ ")] {
                if let Some(b) = body.strip_prefix(from) {
                    (body, mark) = (b, to.into());
                }
            }
            let mut first = indent.clone();
            first.extend(cells(&mark, ACCENT));
            let rest = cells(&" ".repeat(width(&first)), 0);
            return wrap(&inline(body, 0, live), &first, &rest, self.width);
        }
        wrap(&inline(t, 0, live), &indent, &indent, self.width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::strip_sgr;

    fn render(text: &str, width: usize) -> Vec<String> {
        let mut m = Markdown::new(width);
        let mut rows = m.push(text);
        rows.extend(m.finish());
        rows
    }

    fn plain(text: &str, width: usize) -> Vec<String> {
        render(text, width).iter().map(|r| strip_sgr(r)).collect()
    }

    const DOC: &str = "# Title\n\nSome **bold**, *it*, `a*b*c` and [x](http://y).\n- one two three four five\n  1. in\n- [x] ok\n\n```py\n# hi\nx = \"a**b\"\n```\n| a | b |\n|---|:-:|\n| 1 | long **cell** |\nend 2 * 3 * 4 snake_case_name";

    #[test]
    fn blocks_and_inline() {
        assert_eq!(
            plain(DOC, 24),
            [
                "Title",
                "",
                "Some bold, it, a*b*c and",
                "x (http://y).",
                "• one two three four",
                "  five",
                "  1. in",
                "☑ ok",
                "",
                "  py",
                "  # hi",
                "  x = \"a**b\"",
                "a │ b",
                "──┼──────────",
                "1 │ long cell",
                "end 2 * 3 * 4",
                "snake_case_name",
            ]
        );
        assert_eq!(render("**b**", 20), ["\x1b[0;1mb\x1b[0m"]);
    }

    #[test]
    fn chunks_do_not_change_the_result() {
        let want = render(DOC, 24);
        for n in 1..7 {
            let mut m = Markdown::new(24);
            let mut rows = Vec::new();
            for c in DOC.chars().collect::<Vec<_>>().chunks(n) {
                rows.extend(m.push(&c.iter().collect::<String>()));
                m.live();
            }
            rows.extend(m.finish());
            assert_eq!(rows, want);
        }
    }

    #[test]
    fn rows_fit_and_escapes_are_dropped() {
        let text = format!("{DOC}\n{}\n漢字漢字漢字漢字漢字漢字\n| {} | {} |\n|-|-|\n\x1b[2Jx", "w".repeat(50), "many words ".repeat(9), "z".repeat(40));
        for w in 10..40 {
            for r in plain(&text, w) {
                assert!(width(&cells(&r, 0)) <= w, "{w}: {r}");
                assert!(!r.contains('\x1b'));
            }
        }
    }

    #[test]
    fn unfinished_markers_apply_while_streaming() {
        let mut m = Markdown::new(40);
        m.push("a **bo");
        assert_eq!(m.live().iter().map(|r| strip_sgr(r)).collect::<Vec<_>>(), ["a bo"]);
        assert_eq!(m.finish(), ["a **bo"]);
    }
}
