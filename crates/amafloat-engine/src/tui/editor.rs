//! The input field: a small multi-line editor with history.

use unicode_width::UnicodeWidthChar;

#[derive(Default)]
pub struct Editor {
    text: Vec<char>,
    cur: usize,
    history: Vec<String>,
    /// Position in `history` while browsing it, and the draft left behind.
    at: Option<usize>,
    draft: String,
}

impl Editor {
    pub fn text(&self) -> String {
        self.text.iter().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn set(&mut self, s: &str) {
        self.text = s.chars().collect();
        self.cur = self.text.len();
    }

    /// Take the text and remember it in the history.
    pub fn submit(&mut self) -> String {
        let s = self.text();
        self.set("");
        self.at = None;
        if self.history.last() != Some(&s) {
            self.history.push(s.clone());
        }
        s
    }

    pub fn insert(&mut self, s: &str) {
        let s: Vec<char> = s.replace("\r\n", "\n").replace('\r', "\n").replace('\t', "    ").chars().filter(|c| *c == '\n' || !c.is_control()).collect();
        let n = s.len();
        self.text.splice(self.cur..self.cur, s);
        self.cur += n;
    }

    pub fn backspace(&mut self) {
        if self.cur > 0 {
            self.cur -= 1;
            self.text.remove(self.cur);
        }
    }

    pub fn delete(&mut self) {
        if self.cur < self.text.len() {
            self.text.remove(self.cur);
        }
    }

    pub fn left(&mut self) {
        self.cur = self.cur.saturating_sub(1);
    }

    pub fn right(&mut self) {
        self.cur = (self.cur + 1).min(self.text.len());
    }

    pub fn word_left(&mut self) {
        while self.cur > 0 && self.text[self.cur - 1].is_whitespace() {
            self.cur -= 1;
        }
        while self.cur > 0 && !self.text[self.cur - 1].is_whitespace() {
            self.cur -= 1;
        }
    }

    pub fn word_right(&mut self) {
        while self.cur < self.text.len() && self.text[self.cur].is_whitespace() {
            self.cur += 1;
        }
        while self.cur < self.text.len() && !self.text[self.cur].is_whitespace() {
            self.cur += 1;
        }
    }

    pub fn home(&mut self) {
        while self.cur > 0 && self.text[self.cur - 1] != '\n' {
            self.cur -= 1;
        }
    }

    pub fn end(&mut self) {
        while self.cur < self.text.len() && self.text[self.cur] != '\n' {
            self.cur += 1;
        }
    }

    /// Delete from the cursor to where `to` moves it.
    pub fn kill(&mut self, to: fn(&mut Self)) {
        let a = self.cur;
        to(self);
        let (a, b) = (a.min(self.cur), a.max(self.cur));
        self.text.drain(a..b);
        self.cur = a;
    }

    /// The rows of the text and the cursor's (row, column).
    pub fn layout(&self, width: usize) -> (Vec<String>, (usize, usize)) {
        let mut rows = vec![String::new()];
        let (mut w, mut cursor) = (0, (0, 0));
        for i in 0..=self.text.len() {
            let c = self.text.get(i).copied();
            let cw = c.and_then(UnicodeWidthChar::width).unwrap_or(0);
            if w + cw > width || (w == width && c.is_none()) {
                rows.push(String::new());
                w = 0;
            }
            if i == self.cur {
                cursor = (rows.len() - 1, w);
            }
            match c {
                Some('\n') => {
                    rows.push(String::new());
                    w = 0;
                }
                Some(c) => {
                    rows.last_mut().unwrap().push(c);
                    w += cw;
                }
                None => {}
            }
        }
        (rows, cursor)
    }

    /// Up or down one row, or through the history at the first or last row.
    pub fn vertical(&mut self, up: bool, width: usize) {
        let (rows, (y, x)) = self.layout(width);
        if (up && y > 0) || (!up && y + 1 < rows.len()) {
            let want = (if up { y - 1 } else { y + 1 }, x);
            // The last position at or before the wanted one, in reading order.
            let mut best = 0;
            for i in 0..=self.text.len() {
                self.cur = i;
                if self.layout(width).1 <= want {
                    best = i;
                }
            }
            self.cur = best;
            return;
        }
        let next = match (self.at, up) {
            (None, true) if !self.history.is_empty() => {
                self.draft = self.text();
                Some(self.history.len() - 1)
            }
            (Some(i), true) => Some(i.saturating_sub(1)),
            (Some(i), false) if i + 1 < self.history.len() => Some(i + 1),
            (Some(_), false) => {
                let d = std::mem::take(&mut self.draft);
                self.set(&d);
                self.at = None;
                return;
            }
            _ => return,
        };
        self.at = next;
        let s = self.history[next.unwrap()].clone();
        self.set(&s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_and_wraps() {
        let mut e = Editor::default();
        e.insert("hello big\r\nworld\x1b");
        assert_eq!(e.text(), "hello big\nworld");
        assert_eq!(e.layout(5), (vec!["hello".into(), " big".into(), "world".into(), String::new()], (3, 0)));
        e.vertical(true, 20);
        assert_eq!(e.layout(20).1, (0, 5));
        e.kill(Editor::word_left);
        assert_eq!(e.text(), " big\nworld");
        e.end();
        e.backspace();
        assert_eq!(e.text(), " bi\nworld");
    }

    #[test]
    fn history_keeps_the_draft() {
        let mut e = Editor::default();
        for s in ["one", "two"] {
            e.insert(s);
            e.submit();
        }
        e.insert("dra");
        for (up, want) in [(true, "two"), (true, "one"), (true, "one"), (false, "two"), (false, "dra"), (false, "dra")] {
            e.vertical(up, 20);
            assert_eq!(e.text(), want);
        }
    }
}
