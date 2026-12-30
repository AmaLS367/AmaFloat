//! Unit tests for `Filter`, `Detok`, prefix cache, parallel lanes, and echo scoring.
use super::*;

use super::Filter;

/// Feed `pieces` one by one; return (content, reasoning, stopped).
fn run(f: &mut Filter, pieces: &[&str]) -> (String, String, bool) {
    let (mut c, mut r) = (String::new(), String::new());
    for p in pieces {
        let (a, b) = f.push(p, false);
        c += &a;
        r += &b;
    }
    let (a, b) = f.push("", true);
    (c + &a, r + &b, f.stopped)
}

#[test]
fn think_split() {
    let mut f = Filter::new(vec![], true, true);
    assert_eq!(run(&mut f, &["Let me", " think.\n</th", "ink>\n\n", "Hello", "!"]), ("Hello!".into(), "Let me think.\n".into(), false));
    let mut f = Filter::new(vec![], true, false);
    assert_eq!(run(&mut f, &["<thi", "nk>\nhmm</think>", "\n\nYes"]), ("Yes".into(), "\nhmm".into(), false));
    // No thinking at all.
    let mut f = Filter::new(vec![], true, false);
    assert_eq!(run(&mut f, &["<", "b>bold</b>"]), ("<b>bold</b>".into(), String::new(), false));
    // Split off: everything is content.
    let mut f = Filter::new(vec![], false, false);
    assert_eq!(run(&mut f, &["<think>x</think>y"]), ("<think>x</think>y".into(), String::new(), false));
    // Raw completions keep leading newlines.
    let mut f = Filter::new(vec![], false, false);
    assert_eq!(run(&mut f, &["\n\nx"]), ("\n\nx".into(), String::new(), false));
}

#[test]
fn stop_strings_preserve_split_think_spacing() {
    let pieces: &[&[&str]] = &[&["thought</think>\n\nanswerSTOP"], &["thought</think>", "\n\nanswer", "STOP"], &["thought</think>\n\nanswerST", "OP"]];
    for p in pieces {
        let mut f = Filter::new(vec!["STOP".into()], true, true);
        assert_eq!(run(&mut f, p), ("answer".into(), "thought".into(), true));
    }
    let mut f = Filter::new(vec!["STOP".into()], true, true);
    f.tool_open = Some("<tool_call>");
    assert_eq!(run(&mut f, &["thought</think>\n\nanswerSTOP<tool_call>"]), ("answer".into(), "thought".into(), true));
    assert!(f.tool.is_none(), "a later tool marker must not override a stop");
    let mut f = Filter::new(vec!["STOP".into()], true, false);
    assert_eq!(run(&mut f, &["\n\nanswerSTOP"]), ("answer".into(), String::new(), true));
    let mut f = Filter::new(vec!["STOP".into()], false, false);
    assert_eq!(run(&mut f, &["\n\nanswerSTOP"]), ("\n\nanswer".into(), String::new(), true));
    let mut f = Filter::new(vec!["STOP".into()], true, true);
    assert_eq!(run(&mut f, &["thought</think>", "\n\nanswer", "\nmoreSTOP"]), ("answer\nmore".into(), "thought".into(), true));
}

/// Muse Glimmer's addressed messages, as the worker feeds them to the filter.
#[test]
fn muse_channels() {
    let pieces = [" to=", "self<|mess", "age|>Rayleigh.<|eom|><|start|>assistant to=user<|message|>", "Scattering.", "<|eot|>"];
    for split in [true, false] {
        let mut c = amafloat_engine::chat::Channels::default();
        let mut f = Filter::new(vec![], split, false);
        let (mut content, mut reasoning) = (String::new(), String::new());
        for p in pieces {
            let (a, b) = f.push(&c.push_think(p, false), false);
            content += &a;
            reasoning += &b;
        }
        let (a, b) = f.push(&c.push_think("", true), true);
        content += &a;
        reasoning += &b;
        if split {
            assert_eq!((content.as_str(), reasoning.as_str()), ("Scattering.", "Rayleigh."));
        } else {
            assert_eq!((content.as_str(), reasoning.as_str()), ("<think>Rayleigh.</think>\n\nScattering.", ""));
        }
    }
}

#[test]
fn tool_capture() {
    let mut f = Filter::new(vec![], true, true);
    f.tool_open = Some("<tool_call>");
    assert_eq!(run(&mut f, &["hm</think>\n\nLet me check.\n\n<tool", "_call>\n{\"name\"", ": \"f\"}"]), ("Let me check.".into(), "hm".into(), false));
    assert_eq!(f.tool.as_deref(), Some("<tool_call>\n{\"name\": \"f\"}"));
    // A held prefix that is not a call is released.
    let mut f = Filter::new(vec![], false, false);
    f.tool_open = Some("<tool_call>");
    assert_eq!(run(&mut f, &["a <tool", "s>"]), ("a <tools>".into(), String::new(), false));
    assert!(f.tool.is_none());
}

#[test]
fn stop_strings() {
    let mut f = Filter::new(vec!["STOP".into(), "\n\n".into()], false, false);
    assert_eq!(run(&mut f, &["one ST", "OP two"]), ("one ".into(), String::new(), true));
    let mut f = Filter::new(vec!["STOP".into()], false, false);
    assert_eq!(run(&mut f, &["one ST", "ART"]), ("one START".into(), String::new(), false));
    let mut f = Filter::new(vec!["\n\n".into()], false, false);
    assert_eq!(run(&mut f, &["a\n", "\nb"]), ("a".into(), String::new(), true));
    // Multi-byte text before a held prefix.
    let mut f = Filter::new(vec!["éé".into()], false, false);
    assert_eq!(run(&mut f, &["ab é", "x"]), ("ab éx".into(), String::new(), false));
}

/// The conversation cache (`prepare` / `stash`) and incremental detokenization, on the
/// mock engine: its state is the tokens fed, so a wrong restore or rewind shows directly.
#[cfg(test)]
mod cache_tests {
    use super::*;
    use amafloat_engine::mock::{MockModel, byte_tokenizer};

    const EOS: u32 = 256;

    fn worker(max_slots: usize) -> Worker {
        let tok = byte_tokenizer(&["<|im_end|>"]);
        let r = Runner::Mock(Box::new(MockModel::new(tok.clone(), EOS, 1 << 16)));
        Worker::new(r, tok, vec![EOS], None, max_slots, 1 << 30, Arc::new(Metrics::default()))
    }

    /// A prompt of `n` bytes, distinct per `seed`.
    fn prompt(seed: u8, n: usize) -> Vec<u32> {
        (0..n).map(|i| (b'a' + (seed + i as u8 % 7) % 26) as u32).collect()
    }

    /// What `generate` does before sampling: reuse a prefix, prefill the rest. Returns
    /// the reused length and checks the model state is exactly the prompt.
    fn prefill(w: &mut Worker, p: &[u32]) -> usize {
        let n = w.prepare(p).unwrap();
        assert_eq!(&w.fed[..], &p[..n], "kept state is a prefix of the prompt");
        w.r.feed(&p[n..]).unwrap();
        w.fed.extend_from_slice(&p[n..]);
        let Runner::Mock(m) = &w.r else { unreachable!() };
        assert_eq!(m.tokens(), p, "model state after prefill");
        n
    }

    #[test]
    fn usable_prefix() {
        assert_eq!(Worker::usable(&[1, 2, 3], &[1, 2, 3, 4], None), 3);
        assert_eq!(Worker::usable(&[1, 2, 3], &[1, 2, 3], Some(0)), 2, "one prompt token is always fed");
        assert_eq!(Worker::usable(&[1, 2, 3], &[1, 2, 3], None), 0, "... which needs a rewind");
        assert_eq!(Worker::usable(&[1, 2, 9], &[1, 2, 3], Some(2)), 2, "rewind to the common prefix");
        assert_eq!(Worker::usable(&[1, 2, 9], &[1, 2, 3], Some(3)), 0, "too far back");
        assert_eq!(Worker::usable(&[1, 2, 3], &[1, 2, 3, 4], Some(9)), 3, "no rewind needed");
        assert_eq!(Worker::usable(&[1, 2, 9], &[1, 2, 3], None), 0, "no rewind: all or nothing");
        assert_eq!(Worker::usable(&[], &[1], Some(0)), 0);
    }

    #[test]
    fn next_turn_reuses_the_live_state() {
        let mut w = worker(8);
        let a = prompt(0, 300);
        assert_eq!(prefill(&mut w, &a), 0);
        let mut a2 = a.clone();
        a2.extend(prompt(1, 50));
        assert_eq!(prefill(&mut w, &a2), 300);
        // Regenerate the same prompt: everything but the last token.
        assert_eq!(prefill(&mut w, &a2), 349);
        assert!(w.cache.tokens().is_empty(), "nothing evicted, nothing saved");
    }

    #[test]
    fn switching_chats_restores_a_saved_one() {
        let mut w = worker(8);
        let a = prompt(0, 300);
        let b = prompt(5, 400);
        prefill(&mut w, &a);
        assert_eq!(prefill(&mut w, &b), 0, "other chat: from scratch");
        assert_eq!(w.cache.tokens().len(), 1, "chat A saved");
        let mut a2 = a.clone();
        a2.extend(prompt(2, 40));
        assert_eq!(prefill(&mut w, &a2), 300, "back to chat A from the saved state");
        assert_eq!(w.cache.tokens().len(), 2, "chat B saved on the way");
        // A shared system prompt: only that part is reused, by rewinding.
        let mut c = a[..200].to_vec();
        c.extend(prompt(9, 30));
        assert_eq!(prefill(&mut w, &c), 200);
    }

    #[test]
    fn short_states_are_not_saved() {
        let mut w = worker(8);
        prefill(&mut w, &prompt(0, MIN_SAVE - 1));
        prefill(&mut w, &prompt(3, 100));
        assert!(w.cache.tokens().is_empty());
    }

    #[test]
    fn oldest_slot_is_evicted() {
        let mut w = worker(1);
        let (a, b, c) = (prompt(0, 200), prompt(4, 200), prompt(8, 200));
        prefill(&mut w, &a);
        prefill(&mut w, &b);
        prefill(&mut w, &c);
        assert_eq!(w.cache.tokens().len(), 1);
        assert_eq!(w.cache.tokens()[0], b, "A evicted for B");
        let mut a2 = a.clone();
        a2.push(b'!' as u32);
        assert_eq!(prefill(&mut w, &a2), 0);
        let mut b2 = b.clone();
        b2.push(b'!' as u32);
        assert_eq!(prefill(&mut w, &b2), 0, "B was evicted when A's state was saved");
        assert_eq!(w.cache.tokens()[0], a2);
        assert!(w.metrics.slots.load(Ordering::Relaxed) == 1 && w.metrics.slot_bytes.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn variants_do_not_share_cached_states() {
        let mut w = worker(8);
        let p = prompt(1, 200);
        let run = |w: &mut Worker, variant| {
            let (mut j, _rx) = job(p.clone(), 1, None, false);
            j.variant = variant;
            let before = w.metrics.cached_tokens.load(Ordering::Relaxed);
            serve(w, vec![j]);
            w.metrics.cached_tokens.load(Ordering::Relaxed) - before
        };
        run(&mut w, None);
        assert_eq!(run(&mut w, Some(0)), 0, "another model's state");
        assert!(run(&mut w, None) > 150, "the base's state was kept");
        assert!(run(&mut w, Some(0)) > 150);
    }

    /// Serve jobs together until all are done.
    fn serve(w: &mut Worker, jobs: Vec<Job>) {
        let mut act = Vec::new();
        for j in jobs {
            w.admit(j, &mut act);
        }
        while !act.is_empty() {
            w.turn(&mut act);
        }
    }

    fn job(prompt: Vec<u32>, max_tokens: usize, logprobs: Option<usize>, echo: bool) -> (Job, mpsc::UnboundedReceiver<Event>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let job = Job {
            variant: None,
            prompt,
            sampling: SamplingParams { temperature: 0.0, ..SamplingParams::default() },
            max_tokens,
            stop: Vec::new(),
            split_think: false,
            think_open: false,
            chat: false,
            tools: None,
            grammar: None,
            save_at: None,
            logprobs,
            echo,
            logit_bias: Vec::new(),
            n: 1,
            tx,
        };
        (job, rx)
    }

    #[test]
    fn echo_scores_every_prompt_token() {
        let mut w = worker(8);
        let p = prompt(3, 200);
        // A cached state must not hide prompt tokens from the scorer.
        prefill(&mut w, &p);
        let (j, mut rx) = job(p.clone(), 0, Some(2), true);
        serve(&mut w, vec![j]);
        let Ok(Event::Prompt { logprobs }) = rx.try_recv() else { panic!("Prompt first") };
        assert_eq!(logprobs.len(), p.len());
        assert!(logprobs[0].logprob.is_nan() && logprobs[0].top.is_empty());
        // Reference: the same model fed one token at a time, as amafloat-run --ppl does.
        let tok = byte_tokenizer(&["<|im_end|>"]);
        let mut m = MockModel::new(tok, EOS, 1 << 16);
        m.feed(&p[..1]).unwrap();
        for (k, &t) in p.iter().enumerate().skip(1) {
            let l = m.logits();
            let want = l[t as usize] - log_softmax_norm(&l);
            assert_eq!(logprobs[k].logprob, want, "token {k}");
            assert_eq!(logprobs[k].top.len(), 2);
            m.feed(&[t]).unwrap();
        }
        assert!(matches!(rx.try_recv(), Ok(Event::End { finish: "length", tokens: 0, .. })), "max_tokens 0: no generation");
        assert!(matches!(rx.try_recv(), Ok(Event::Done { prompt_tokens: 200, completion_tokens: 0, .. })));
        assert_eq!(w.fed, p, "the live state is the whole prompt");
    }

    #[test]
    fn echo_without_logprobs_keeps_the_cache() {
        let mut w = worker(8);
        let p = prompt(1, 100);
        prefill(&mut w, &p);
        let (j, mut rx) = job(p.clone(), 3, None, true);
        serve(&mut w, vec![j]);
        assert!(matches!(rx.try_recv(), Ok(Event::Prompt { logprobs }) if logprobs.is_empty()));
        assert_eq!(w.metrics.cached_tokens.load(Ordering::Relaxed), 99);
        let mut out = 0;
        while let Ok(ev) = rx.try_recv() {
            if let Event::End { tokens, .. } = ev {
                out = tokens;
            }
        }
        assert!(out > 0, "generates as usual");
    }

    fn scripted(reply: &str) -> Vec<u32> {
        byte_tokenizer(&["<|im_end|>"]).encode(format!("<<reply>>{reply}<</reply>>"), false).unwrap().get_ids().to_vec()
    }

    fn text(rx: &mut mpsc::UnboundedReceiver<Event>) -> (String, bool) {
        let (mut s, mut done) = (String::new(), false);
        while let Ok(ev) = rx.try_recv() {
            match ev {
                Event::Delta { content, .. } => s.push_str(&content),
                Event::Done { .. } => done = true,
                _ => {}
            }
        }
        (s, done)
    }

    fn parallel(n: usize) -> Worker {
        let mut w = worker(8);
        w.r.enable_lanes(n).unwrap();
        w.set_lanes(n);
        w
    }

    #[test]
    fn parallel_requests_keep_their_own_state() {
        let mut w = parallel(3);
        let replies = ["short", "a much longer reply", "the third one"];
        let (mut jobs, mut rxs) = (Vec::new(), Vec::new());
        for (k, r) in replies.iter().enumerate() {
            // Sampled requests read their lane's logits; the prompts take 1 to 3 chunks.
            let mut p = prompt(k as u8, 600 * k + 10);
            p.extend(scripted(r));
            let (mut j, rx) = job(p, 100, None, false);
            j.logit_bias = if k == 1 { vec![(0, -1.0)] } else { Vec::new() };
            j.n = k + 1;
            jobs.push(j);
            rxs.push(rx);
        }
        serve(&mut w, jobs);
        for (k, rx) in rxs.iter_mut().enumerate() {
            assert_eq!(text(rx), (replies[k].repeat(k + 1), true), "request {k}");
        }
        assert_eq!(w.metrics.processing.load(Ordering::Relaxed), 0);
        // Every lane's record is what the model holds.
        for l in 0..3 {
            w.use_lane(l).unwrap();
            let Runner::Mock(m) = &w.r else { unreachable!() };
            assert_eq!(m.tokens(), w.fed, "lane {l}");
        }
    }

    #[test]
    fn a_request_goes_to_the_lane_with_its_conversation() {
        let mut w = parallel(2);
        let (a, b) = (prompt(0, 300), prompt(5, 300));
        let (ja, _ra) = job(a.clone(), 1, None, false);
        let (jb, _rb) = job(b.clone(), 1, None, false);
        serve(&mut w, vec![ja, jb]);
        assert_eq!((w.pick_lane(&a, &[]), w.pick_lane(&b, &[])), (0, 1));
        let (jb, _rb) = job(b, 1, None, false);
        serve(&mut w, vec![jb]);
        assert_eq!(w.metrics.cached_tokens.load(Ordering::Relaxed), 299);
        assert_eq!(w.pick_lane(&prompt(9, 300), &[]), 0, "a new conversation takes the lane unused for longest");
        assert!(w.cache.tokens().is_empty(), "no lane was evicted");
    }

    #[test]
    fn a_client_that_leaves_frees_its_lane() {
        let mut w = parallel(2);
        let (ja, ra) = job(scripted("gone before it is read"), 100, None, false);
        let (jb, mut rb) = job(scripted("still here"), 100, None, false);
        drop(ra);
        serve(&mut w, vec![ja, jb]);
        assert_eq!(text(&mut rb), ("still here".into(), true));
        assert_eq!(w.metrics.processing.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn detok_holds_partial_utf8() {
        let tok = byte_tokenizer(&["<|im_end|>"]);
        let all: Vec<u32> = tok.encode("a🦀b", false).unwrap().get_ids().iter().copied().chain([EOS]).collect();
        let mut d = Detok::default();
        let pieces: Vec<String> = (1..=all.len()).map(|n| d.push(&tok, &all[..n]).unwrap()).collect();
        assert_eq!(pieces, ["a", "", "", "", "🦀", "b", ""], "the crab only once all 4 bytes are in; EOS is skipped");
        let mut d = Detok { keep_special: true, ..Detok::default() };
        let text: String = (1..=all.len()).map(|n| d.push(&tok, &all[..n]).unwrap()).collect();
        assert_eq!(text, "a🦀b<|im_end|>");
    }
}
