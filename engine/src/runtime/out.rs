use super::*;

#[allow(dead_code)]
pub(super) struct Out<'a> {
    pub(super) id: &'a str,
    pub(super) tok: &'a tokenizer::Tokenizer,
    pub(super) dec: StreamDecoder,
    pub(super) pending: String,
    pub(super) pending_n: usize,
    pub(super) n: usize,
    pub(super) thinking: bool,
    pub(super) think_end: Option<u32>,
    pub(super) think_start: Option<u32>,
    pub(super) skip_line: bool,
    pub(super) call_sent: usize,
    pub(super) told: usize,
    pub(super) harmony: Option<[u32; 4]>,
    pub(super) hmode: u8,
    pub(super) hchan: String,
    pub(super) last_flush: Instant,
    pub(super) raw: String,
    pub(super) reasoning: String,
    pub(super) think_n: usize,
    pub(super) quiet: bool,
    pub(super) tools: bool,
    pub(super) mute: bool,
    pub(super) spots: Vec<(usize, usize)>,
    pub(super) said: Vec<u32>,
    pub(super) call: Option<String>,
    pub(super) calls: Vec<tokenizer::ToolCall>,
    pub(super) tc: (Option<u32>, Option<u32>),
    pub(super) lfm: bool,
    pub(super) drafting: bool,
    pub(super) client: Option<Vec<(String, Vec<String>)>>,
    pub(super) blocks: Vec<(String, bool)>,
}

#[allow(dead_code)]
impl<'a> Out<'a> {
    pub(super) fn new(id: &'a str, tok: &'a tokenizer::Tokenizer, params: &GenParams, ids: &[u32]) -> Out<'a> {
        let marks = tok.think_marks();
        Out {
            id,
            tok,
            dec: StreamDecoder::default(),
            pending: String::new(),
            pending_n: 0,
            n: 0,
            thinking: tok.opens_think(ids),
            think_end: marks.map(|m| m.1),
            think_start: marks.map(|m| m.0),
            skip_line: false,
            call_sent: 0,
            told: 0,
            harmony: if tok.style == tokenizer::ChatStyle::Harmony { ["<|channel|>", "<|message|>", "<|end|>", "<|start|>"].iter().map(|s| tok.special(s)).collect::<Option<Vec<u32>>>().map(|v| [v[0], v[1], v[2], v[3]]) } else { None },
            hmode: if ids.last().copied() == tok.special("<|message|>") { 0 } else { 1 },
            hchan: String::new(),
            last_flush: Instant::now(),
            raw: String::new(),
            reasoning: String::new(),
            think_n: 0,
            quiet: params.effort == Effort::Off,
            tools: params.tools,
            mute: false,
            spots: Vec::new(),
            said: Vec::new(),
            call: None,
            calls: Vec::new(),
            tc: if tok.lfm_tools { (tok.special("<|tool_call_start|>"), tok.special("<|tool_call_end|>")) } else { (tok.special("<tool_call>"), tok.special("</tool_call>")) },
            lfm: tok.lfm_tools,
            drafting: false,
            client: params.client_tools.as_deref().map(client_order),
            blocks: Vec::new(),
        }
    }

    pub(super) fn again(&self) {
        if let Some(c) = self.call.as_deref().filter(|_| self.drafting) {
            ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "progress").set("chars", c.len()).set("delta", c).set("redo", true).set("count", 0usize));
        }
    }

    pub(super) fn prep(&mut self, state: &str) {
        if self.mute {
            return;
        }
        ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", state).set("count", self.n - self.told));
        self.told = self.n;
        self.last_flush = Instant::now();
    }

    pub(super) fn lead(&self) -> Option<u32> {
        self.said.iter().copied().find(|t| Some(*t) != self.think_start && Some(*t) != self.think_end && !self.tok.decode(&[*t]).trim().is_empty())
    }

    pub(super) fn strays(&self, plain: bool) -> bool {
        if self.n > 72 || self.call.is_some() || self.thinking {
            return false;
        }
        let s = self.raw.trim_start().to_lowercase().replace('’', "'");
        if plain && ["<tool_call", "<|tool_call", "<function="].iter().any(|p| s.starts_with(p)) {
            return true;
        }
        if !self.quiet {
            return false;
        }
        if ["let me break this down", "let me think", "let me consider", "let me recall", "first, i should", "first, i need", "i should clarify", "i need to figure"].iter().any(|p| s.contains(p)) {
            return true;
        }
        let s = s.lines().next().unwrap_or("").trim_start_matches(['*', '#', ' ', '1', '.']);
        ["the user is ", "the user wants", "the user ask", "the user's ", "the user just", "the user has", "the user need", "the user would", "this user ", "用户"].iter().any(|p| s.contains(p)) || ["thinking process", "okay, i need to", "okay, let me", "okay, so i", "we need to answer", "we are asked", "let me think", "analyze the request"].iter().any(|p| s.starts_with(p))
    }

    pub(super) fn hush(&mut self) -> bool {
        let on = self.quiet && self.thinking;
        if on {
            self.pending.clear();
            self.pending_n = 0;
        }
        on
    }

    pub(super) fn was_thinking(&mut self) {
        let text = std::mem::take(&mut self.raw);
        self.pending.clear();
        self.pending_n = 0;
        if text.trim().is_empty() {
            return;
        }
        redo(self.id);
        if !self.quiet {
            self.reasoning.push_str(&text);
            ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", text).set("count", 0usize).set("think", true).set("think_done", true));
        }
        self.last_flush = Instant::now();
    }

    pub(super) fn think_over(&mut self) {
        if self.hush() {
            self.thinking = false;
            return;
        }
        ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n + 1).set("think", true).set("think_done", true));
        self.pending_n = 0;
        self.thinking = false;
        self.last_flush = Instant::now();
    }

    pub(super) fn open_block(&mut self, start: &str) {
        if self.client.is_some() {
            self.blocks.push((start.to_string(), false));
        }
    }

    pub(super) fn client_calls(&self) -> Option<(Vec<tokenizer::ToolCall>, bool)> {
        let order = self.client.as_ref()?;
        let mut calls = Vec::new();
        for (text, shut) in &self.blocks {
            let got = if !shut { None } else if self.lfm { strict_lfm(text, order) } else { strict_calls(text) };
            let cut = got.is_none();
            calls.extend(got.unwrap_or_default());
            if cut {
                return Some((calls, true));
            }
        }
        Some((calls, false))
    }

    pub(super) fn end(&mut self) -> Option<(Vec<tokenizer::ToolCall>, bool)> {
        let client = self.client_calls();
        if let Some(buf) = self.call.take() {
            if self.lfm {
                self.calls.extend(parse_lfm_calls(&buf));
            } else if let Some(c) = parse_call(&buf) {
                self.calls.push(c);
            }
        }
        client
    }

    pub(super) fn finish(&mut self) {
        self.flush();
        if !self.pending.is_empty() {
            self.pending_n = 1;
            self.flush();
        }
    }

    pub(super) fn push(&mut self, t: u32) {
        self.n += 1;
        crate::telemetry::token(self.thinking);
        self.said.push(t);
        if self.tc.0.is_some() && Some(t) == self.tc.0 {
            self.flush();
            self.call = Some(String::new());
            self.open_block("");
            self.call_sent = 0;
            self.told = self.n;
            self.last_flush = Instant::now();
            ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "start").set("count", 1usize));
            return;
        }
        if let Some(buf) = self.call.as_mut() {
            if Some(t) == self.tc.1 {
                let s = std::mem::take(buf);
                self.call = None;
                if let Some(b) = self.blocks.last_mut() {
                    b.1 = true;
                }
                if self.lfm {
                    self.calls.extend(parse_lfm_calls(&s));
                } else if let Some(c) = parse_call(&s) {
                    self.calls.push(c);
                }
                ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "end").set("count", self.n - self.told));
                return;
            }
            let piece = self.dec.push(self.tok, t);
            buf.push_str(&piece);
            if let Some(b) = self.blocks.last_mut() {
                b.0.push_str(&piece);
            }
            if self.last_flush.elapsed().as_millis() >= 50 {
                let name = if self.lfm {
                    let b = buf.trim_start().trim_start_matches('[').trim_start();
                    b.find('(').map(|e| b[..e].trim().to_string()).filter(|n| !n.is_empty())
                } else {
                    buf.find("<function=").and_then(|i| buf[i + 10..].find('>').map(|e| buf[i + 10..i + 10 + e].to_string()))
                };
                let mut from = self.call_sent.min(buf.len());
                while !buf.is_char_boundary(from) {
                    from -= 1;
                }
                let delta = buf[from..].to_string();
                self.call_sent = buf.len();
                self.last_flush = Instant::now();
                ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "progress").set("chars", buf.len()).set("name", name).set("delta", delta).set("count", self.n - self.told));
                self.told = self.n;
            }
            return;
        }
        if let Some([chan, msg, end, start]) = self.harmony {
            if t == chan {
                self.hmode = 2;
                self.hchan.clear();
                return;
            }
            if t == msg {
                self.hmode = 0;
                let analysis = self.hchan.trim().starts_with("analysis");
                if analysis != self.thinking {
                    self.flush();
                }
                self.thinking = analysis;
                return;
            }
            if t == end {
                if self.hush() {
                    self.thinking = false;
                } else if self.thinking {
                    ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n + 1).set("think", true).set("think_done", true));
                    self.pending_n = 0;
                    self.thinking = false;
                    self.last_flush = Instant::now();
                } else {
                    self.flush();
                }
                self.hmode = 1;
                return;
            }
            if t == start {
                self.hmode = 1;
                return;
            }
            if self.hmode == 2 {
                let piece = self.dec.push(self.tok, t);
                self.hchan.push_str(&piece);
                return;
            }
            if self.hmode == 1 {
                let _ = self.dec.push(self.tok, t);
                return;
            }
        }
        if !self.thinking && Some(t) == self.think_start && self.think_end.is_some() && self.raw.trim().is_empty() {
            self.thinking = true;
            self.skip_line = self.tok.style == tokenizer::ChatStyle::Gemma;
            return;
        }
        if self.skip_line {
            let piece = self.dec.push(self.tok, t);
            if piece.contains('\n') {
                self.skip_line = false;
            }
            return;
        }
        if self.thinking && Some(t) == self.think_end {
            self.think_over();
            return;
        }
        if !self.thinking && Some(t) == self.think_end && self.think_end.is_some() && !self.raw.contains("think>") && !self.raw.contains('`') {
            self.was_thinking();
            return;
        }
        let piece = self.dec.push(self.tok, t);
        if self.thinking {
            self.reasoning.push_str(&piece);
            self.think_n += 1;
        } else {
            self.spots.push((self.said.len() - 1, self.raw.len()));
            self.raw.push_str(&piece);
        }
        self.pending.push_str(&piece);
        self.pending_n += 1;
        if self.last_flush.elapsed().as_millis() >= 16 || self.n == 1 {
            self.flush();
        }
    }

    pub(super) fn flush(&mut self) {
        if self.mute {
            self.pending.clear();
            self.pending_n = 0;
        }
        if self.pending_n > 0 && !self.hush() {
            ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n).set("think", self.thinking));
            self.pending_n = 0;
            self.last_flush = Instant::now();
        }
    }
}
