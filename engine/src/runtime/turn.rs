use super::*;

pub(super) fn copy_win() -> usize {
    pub(super) static WIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *WIN.get_or_init(|| std::env::var("LMX_COPY_WIN").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0))
}

pub(super) fn seen_before(all: &[u32], most: usize) -> Vec<u32> {
    seen_before_win(all, most, copy_win())
}

pub(super) fn seen_before_win(all: &[u32], most: usize, win: usize) -> Vec<u32> {
    let n = all.len();
    let lo = if win == 0 { 0 } else { n.saturating_sub(win) };
    for len in [4usize, 3, 2] {
        if n <= len {
            continue;
        }
        let tail = &all[n - len..];
        if let Some(j) = (lo..n - len).rev().find(|&j| &all[j..j + len] == tail) {
            return all[j + len..(j + len + most).min(n)].to_vec();
        }
    }
    Vec::new()
}

/// Acceptance on argmax-only verify output: `t` holds the argmax of each of the
/// k+1 verify rows and `d` holds the k drafted tokens. Counts the longest
/// matching prefix (at most k) and takes the next token from row `acc`.
pub(super) fn greedy_accept(t: &[u32], d: &[u32], k: usize) -> (usize, u32) {
    let mut acc = 0;
    while acc < k && t[acc] == d[acc] {
        acc += 1;
    }
    (acc, t[acc])
}

pub(super) fn argmax_but(lg: &[f32], bans: &[u32]) -> Option<u32> {
    let mut best = f32::NEG_INFINITY;
    let mut bi = None;
    for (i, &v) in lg.iter().enumerate() {
        if v > best && !bans.contains(&(i as u32)) {
            best = v;
            bi = Some(i as u32);
        }
    }
    bi
}

/// One exact draw from the model restricted to `bans` — what `pick` does on the
/// plain path, so the speculative paths can never emit a token the plain path
/// would refuse.
pub(super) fn draw_but(lg: &[f32], bans: &[u32], temp: f32, top_k: usize, top_p: f32, rng: &mut u64) -> u32 {
    if bans.iter().all(|&b| b as usize >= lg.len()) {
        model::sample(lg, temp, top_k, top_p, rng)
    } else {
        model::sample_but(lg, bans, temp, top_k, top_p, rng)
    }
}

/// The distribution `draw_but` draws from, as a list of (token, probability).
/// The rejection step in `spec_once` needs the probabilities themselves, not a
/// single draw. Banned tokens are moved to `-inf` before the top-k cut, which
/// selects exactly the same set in the same order as `sample_but`'s
/// "top-k + bans, retain, truncate" and therefore the same distribution.
pub(super) fn dist_but(lg: &[f32], bans: &[u32], temp: f32, top_k: usize, top_p: f32) -> Vec<(u32, f32)> {
    if bans.iter().all(|&b| b as usize >= lg.len()) {
        return model::sample_dist(lg, temp, top_k, top_p);
    }
    let mut m = lg.to_vec();
    for &b in bans {
        if (b as usize) < m.len() {
            m[b as usize] = f32::NEG_INFINITY;
        }
    }
    model::sample_dist(&m, temp, top_k, top_p)
}

pub(super) fn spare(limit: usize, params: &GenParams) -> usize {
    if params.fold { (limit / 6).min(1800) } else { 0 }
}

pub(super) fn least(limit: usize, params: &GenParams) -> usize {
    if params.fold { (limit / 16).clamp(16, 500) } else { 16 }
}

pub(super) fn filled(id: &str, n: usize) -> Turn {
    ipc::send(&Json::obj().set("type", "gen_start").set("id", id).set("prompt_tokens", n).set("prefilled_tokens", n));
    Turn { text: String::new(), reasoning: String::new(), calls: Vec::new(), client: None, n: 0, cancelled: false, full: true, prompt: n, reused: n, ttft_ms: 0.0, secs: 0.0 }
}

pub(super) fn too_long(n: usize, limit: usize) -> String {
    format!("This chat is {n} tokens long, which is more than the context length of {limit} tokens. Compact the chat, raise the context length, or start a new chat.")
}

pub(super) fn seed(start: &Instant) -> u64 {
    (start.elapsed().as_nanos() as u64) ^ 0x9E37_79B9_7F4A_7C15 ^ (std::process::id() as u64) << 32
}

pub(super) fn about_users(tok: &tokenizer::Tokenizer, ids: &[u32]) -> bool {
    let tail = tok.decode(&ids[ids.len().saturating_sub(1500)..]);
    let from = ["<｜User｜>", "<|im_start|>user\n", "<|user|>", "<|turn>user\n", "<|start|>user"].iter().filter_map(|m| tail.rfind(m).map(|i| i + m.len())).max().unwrap_or(0);
    let ask = tail[from..].rsplit("</tool_result>").next().unwrap_or("").to_lowercase();
    ask.split_whitespace().filter(|w| !w.contains(['/', '\\'])).any(|w| w.contains("user")) || ask.contains("用户")
}

pub(super) fn weary(lg: &[f32], heard: &[bool]) -> Vec<f32> {
    lg.iter().enumerate().map(|(i, x)| if !heard.get(i).copied().unwrap_or(false) { *x } else if *x > 0.0 { x / 1.05 } else { x * 1.05 }).collect()
}

pub(super) fn redo(id: &str) {
    ipc::send(&Json::obj().set("type", "tokens").set("id", id).set("text", "").set("count", 0usize).set("think", false).set("redo", true));
}

pub(super) fn run_turn(engine: &Engine, id: &str, ids: &[u32], params: &GenParams, cancel: &Arc<AtomicBool>, base_len: usize) -> Result<Turn, String> {
    let mut leads = Vec::new();
    loop {
        match turn_once(engine, id, ids, params, cancel, base_len, &leads)? {
            Ok(t) => return Ok(t),
            Err(lead) => {
                redo(id);
                leads.push(lead);
            }
        }
    }
}

struct Cooldown {
    cool: usize,
    rate_s: f64,
    rate_p: f64,
    tries: usize,
    probe: bool,
    probe_in: usize,
    margin: f64,
    coolmax: usize,
    cool_on: bool,
    cool_rest: usize,
    rest: usize,
    cool_trig: u32,
    probes: u32,
    probe_ok: u32,
}

impl Cooldown {
    fn from_env(initial_cool: usize) -> Self {
        let cool_rest = envi("LMX_COOL_REST", 8, 96).max(1);
        Self {
            cool: initial_cool,
            rate_s: 0.0,
            rate_p: 0.0,
            tries: 0,
            probe: false,
            probe_in: 0,
            margin: envf("LMX_RATE_MARGIN", 0.0, 0.0, 0.95) as f64,
            coolmax: envi("LMX_COOLMAX", 96, 96),
            cool_on: crate::config::env_bool("LMX_COOL", true),
            cool_rest,
            rest: cool_rest,
            cool_trig: 0,
            probes: 0,
            probe_ok: 0,
        }
    }

    fn record_spec(&mut self, r: f64, was_probe: bool) {
        self.rate_s = if self.tries == 0 { 0.5 * r + 0.6 * self.rate_p } else { 0.8 * self.rate_s + 0.2 * r };
        self.tries += 1;
        if was_probe {
            self.probes += 1;
            if self.rate_p == 0.0 || r >= self.rate_p * (1.0 - self.margin) {
                self.probe_ok += 1;
                self.cool = 0;
                self.rest = self.cool_rest;
                self.tries = 0;
            }
        } else if self.cool_on && self.tries >= 3 && self.rate_p > 0.0 && self.rate_s < self.rate_p * (1.0 - self.margin) {
            self.cool_trig += 1;
            self.cool = self.rest;
            self.probe_in = self.rest / 2;
            self.rest = (self.rest * 2).min(self.coolmax);
            self.tries = 0;
        } else if self.tries >= 6 {
            self.rest = self.cool_rest;
        }
    }
}

pub(super) fn turn_once(engine: &Engine, id: &str, ids: &[u32], params: &GenParams, cancel: &Arc<AtomicBool>, base_len: usize, leads: &[u32]) -> Result<Result<Turn, u32>, String> {
    let own;
    let params = if engine.tok.lfm_tools {
        own = GenParams { temp: 0.2, top_k: 80, top_p: 1.0, ..params.clone() };
        &own
    } else {
        params
    };
    let tok = &engine.tok;
    let cpu = engine.model.as_deref().ok_or("no model is loaded")?;
    let mtp0 = if mtp_stats_on() { Some(MTP_STATS.snapshot()) } else { None };
    let start = Instant::now();
    let mut gpu_guard = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(st) = gpu_guard.as_ref() {
        crate::telemetry::cache_base(st.model.hits, st.model.misses, st.model.swaps);
    }
    let mut max_tokens = params.max_tokens;
    if let Some(limit) = gpu_guard.as_ref().map(|st| st.model.max_t) {
        let keep = spare(limit, params);
        if ids.len() + least(limit, params) + keep > limit {
            return if params.fold { Ok(Ok(filled(id, ids.len()))) } else { Err(too_long(ids.len(), limit)) };
        }
        max_tokens = max_tokens.min(limit - ids.len() - 8 - keep);
    }
    let mut s = cpu.session();
    let reused = match gpu_guard.as_mut() {
        Some(st) => {
            st.mtp_broken = false;
            match st.prepare(ids) {
                Ok(n) => n,
                Err(e) => {
                    ipc::log("error", format!("GPU session failed: {e}"));
                    return Err(format!("GPU session failed: {e}"));
                }
            }
        }
        None => 0,
    };
    ipc::send(&Json::obj().set("type", "gen_start").set("id", id).set("prompt_tokens", ids.len()).set("prefilled_tokens", reused));
    crate::telemetry::request_started(ids.len(), reused, params.effort.as_str());
    let mut logits = None;
    let mut cancelled = false;
    let chunk = gpu_guard.as_ref().map(|st| st.model.prefill_chunk()).unwrap_or(1);
    let end = ids.len() - 1;
    let split = if base_len > reused && base_len <= end && gpu_guard.as_ref().map(|st| !st.has_base(&ids[..base_len])).unwrap_or(false) { base_len } else { reused };
    let hold = tok.reply_at(ids).filter(|h| *h > split && ids.len() - h <= chunk).unwrap_or(end);
    let near = reused > 0 && hold - reused <= 300;
    let save = |g: &mut Option<GpuState>| {
        if let Some(Err(e)) = g.as_mut().map(|st| st.mark()) {
            ipc::log("error", format!("GPU snapshot failed: {e}"));
        }
    };
    if near {
        save(&mut gpu_guard);
    }
    let mut done = reused;
    let long = ids.len() - reused > 32;
    for (a, b) in [(reused, split), (split, hold)] {
        for ch in ids[a..b].chunks(chunk) {
            if long {
                ipc::send(&Json::obj().set("type", "gen_progress").set("id", id).set("read", done).set("total", ids.len()));
            }
            done += ch.len();
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            run(&mut gpu_guard, cpu, &mut s, ch, false, prefill_swaps(ch.len()));
            crate::telemetry::prefill_progress(done.min(ids.len()));
        }
        if a == reused && split > reused && !cancelled {
            if let Some(st) = gpu_guard.as_mut() {
                if let Err(e) = st.mark_base() {
                    ipc::log("error", format!("GPU base snapshot failed: {e}"));
                }
            }
        }
    }
    if !cancelled {
        if !near {
            save(&mut gpu_guard);
        }
        let hold_ch = &ids[hold..];
        logits = run(&mut gpu_guard, cpu, &mut s, hold_ch, true, 3);
        crate::telemetry::prefill_progress(ids.len());
    }
    let ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
    if let Some(st) = gpu_guard.as_mut() {
        if std::env::var("LMX_PROF").is_ok() {
            if let Some(r) = st.model.g.prof_report() {
                ipc::log("info", format!("prefill profile:\n{r}"));
            }
        }
        st.model.reset_timers();
    }
    let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<|return|>", "<|call|>", "<|user|>", "<|observation|>", "<turn|>"].iter().filter_map(|t| tok.special(t)).chain(Some(tok.eos)).collect();
    if let Some(st) = gpu_guard.as_mut() {
        st.pool.set_stops(&stops);
    }
    let mut rng = seed(&start);
    let first = Instant::now();
    crate::telemetry::decode_started(ttft_ms);
    let mut out = Out::new(id, tok, params, ids);
    if !out.thinking {
        out.said.extend(out.think_end);
    }
    let has_df = gpu_guard.as_ref().map(|st| st.model.drafter.is_some()).unwrap_or(false);
    let has_mtp = gpu_guard.as_ref().map(|st| st.model.mtp).unwrap_or(false);
    let mut ema = 3.0f32;
    let mut cd = Cooldown::from_env(if has_df || (has_mtp && params.temp > 0.0) { cool0() } else { 0 });
    let mut skip_n = 0u32;
    let mut warm_n = 0u32;
    let gate = envf("LMX_GATE", 0.0, 0.0, 1.0);
    if let Some(st) = gpu_guard.as_mut() {
        st.model.writing = true;
        st.trail = None;
        st.stop = Some(Arc::clone(cancel));
    }
    let mut bans: Vec<u32> = Vec::new();
    if out.quiet {
        bans.extend(out.think_start);
    }
    if params.no_tools {
        bans.extend(tok.special("<tool_call>"));
        bans.extend(tok.special("<|tool_call_start|>"));
    }
    let early: Vec<u32> = bans.iter().chain(leads).copied().collect();
    let pick = |lg: &[f32], rng: &mut u64, first: bool| -> u32 {
        if first && !leads.is_empty() {
            return draw_but(lg, &early, params.temp, params.top_k, params.top_p, rng);
        }
        draw_but(lg, &bans, params.temp, params.top_k, params.top_p, rng)
    };
    let has_df = has_df && (!params.no_tools || turbo_notools());
    let think_limit = params.think_limit;
    let think_cut = if out.harmony.is_none() && think_limit > 0 { out.think_end } else { None };
    let mut heard: Vec<bool> = Vec::new();
    if tok.lfm_tools {
        heard.resize(tok.vocab_size(), false);
        ids.iter().for_each(|t| heard[*t as usize] = true);
        logits = logits.map(|l| weary(&l, &heard));
    }
    let mut next = logits.as_ref().map(|lg| pick(lg, &mut rng, true));
    let watch = leads.len() < 3 && !params.summary && !params.act_first && !about_users(tok, ids);
    let mut strayed = None;
    if let (true, true, Some(tc)) = (params.act_first, next.is_some(), out.tc.0) {
        let mut lead = vec![tc];
        if !out.lfm {
            lead.extend(tok.encode("\n<function=computer>\n<parameter=action>\n"));
        }
        let end = lead.pop();
        if !lead.is_empty() {
            for &t in &lead {
                out.push(t);
            }
            run(&mut gpu_guard, cpu, &mut s, &lead, false, 3);
        }
        next = end;
    }
    let mut written: Vec<u32> = if params.copy_ahead && has_df { ids.to_vec() } else { Vec::new() };
    let (mut spec_n, mut spec_tok, mut copy_n, mut copy_tok) = (0u32, 0u32, 0u32, 0u32);
    let mut ng_stats = (0u64, 0u64, 0usize);
    if let (false, Some(tc)) = (written.is_empty(), out.call.as_ref().and(out.tc.0)) {
        written.push(tc);
        if !out.lfm {
            written.extend(tok.encode("\n<function=computer>\n<parameter=action>\n"));
            written.pop();
        }
    }
    'gen: while !cancelled && out.n < max_tokens {
        if watch && out.strays(params.plain) {
            break;
        }
        let Some(mut t) = next else { break };
        if let Some(te) = think_cut {
            if out.thinking && out.think_n >= think_limit {
                t = te;
            }
        }
        if stops.contains(&t) {
            break;
        }
        out.push(t);
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let left = max_tokens - out.n;
        if left == 0 {
            break;
        }
        if let Some(st) = gpu_guard.as_mut() {
            st.tread();
        }
        if !written.is_empty() {
            written.push(t);
            let guess_max = gpu_guard.as_ref().map(|st| if has_mtp { st.model.ck_cap } else { st.model.df_ck }).unwrap_or(crate::gmodel::DF_CK_DEFAULT);
            let guess = if out.call.is_some() { seen_before(&written, left.min(guess_max)) } else { Vec::new() };
            if guess.len() >= 2 {
                match gpu_guard.as_mut().unwrap().check(t, &guess, params, &mut rng, &bans) {
                    Ok((acc, nt)) => {
                        copy_n += 1;
                        copy_tok += acc.len() as u32 + 1;
                        for &a in &acc {
                            if stops.contains(&a) {
                                break 'gen;
                            }
                            out.push(a);
                            written.push(a);
                        }
                        next = Some(nt);
                    }
                    Err(e) => {
                        ipc::log("error", format!("GPU forward failed: {e}"));
                        next = None;
                    }
                }
                continue;
            }
        }
        if has_mtp && written.is_empty() && (params.temp <= 0.0 || cd.cool == 0 || cd.probe) {
            let st = gpu_guard.as_mut().unwrap();
            if !st.mtp_broken {
                let k = left.min(st.model.ck_cap);
                let was_probe = cd.probe;
                cd.probe = false;
                let ts = Instant::now();
                let done = st.spec_mtp(t, k, params, &stops, &bans, &mut rng);
                let dt = ts.elapsed().as_secs_f64();
                match done {
                    Ok(Some((acc, nt))) => {
                        spec_n += 1;
                        spec_tok += acc.len() as u32 + 1;
                        crate::telemetry::spec_progress(spec_n, spec_tok);
                        if params.temp > 0.0 {
                            let r = (acc.len() + 1) as f64 / dt.max(1e-6);
                            cd.record_spec(r, was_probe);
                        }
                        for &a in &acc {
                            if stops.contains(&a) {
                                break 'gen;
                            }
                            out.push(a);
                        }
                        next = Some(nt);
                        continue;
                    }
                    Ok(None) => {
                        if was_probe {
                            cd.probe = true;
                        }
                    }
                    Err(e) => {
                        ipc::log("error", format!("MTP spec failed: {e}"));
                        st.mtp_broken = true;
                        next = None;
                        continue;
                    }
                }
            }
        }
        if has_df && (cd.cool == 0 || cd.probe) {
            let st = gpu_guard.as_mut().unwrap();
            static DFK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let k = left.min(*DFK.get_or_init(|| std::env::var("LMX_DFK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(7).clamp(1, 7))).min(st.model.df_ck);
            let was_probe = cd.probe;
            cd.probe = false;
            let ts = Instant::now();
            let done = st.spec(t, k, params, &mut rng, &bans, gate);
            let dt = ts.elapsed().as_secs_f64();
            match done {
                Ok(Some((acc, nt))) => {
                    spec_n += 1;
                    spec_tok += acc.len() as u32 + 1;
                    crate::telemetry::spec_progress(spec_n, spec_tok);
                    ema = 0.7 * ema + 0.3 * acc.len() as f32;
                    let r = (acc.len() + 1) as f64 / dt.max(1e-6);
                    cd.record_spec(r, was_probe);
                    for &a in &acc {
                        if stops.contains(&a) {
                            break 'gen;
                        }
                        out.push(a);
                        if !written.is_empty() {
                            written.push(a);
                        }
                    }
                    next = Some(nt);
                }
                // The confidence gate (or cheap pre-gate): no verify worth
                // paying for, the plain step below produces the exact token
                // instead. Without LMX_DGRATE the paid drafter head is missing
                // from `rate_s`, making spec look faster than it is.
                Ok(None) => {
                    skip_n += 1;
                    if env_dgrate() {
                        let r = 1.0 / dt.max(1e-6);
                        cd.rate_s = if cd.tries == 0 { 0.5 * r + 0.6 * cd.rate_p } else { 0.8 * cd.rate_s + 0.2 * r };
                        cd.tries += 1;
                    }
                }
                Err(e) => {
                    ipc::log("error", format!("GPU forward failed: {e}"));
                    next = None;
                    continue;
                }
            }
            continue;
        }
        let ts = Instant::now();
        let mut lg = run(&mut gpu_guard, cpu, &mut s, &[t], true, 3);
        if !heard.is_empty() {
            heard[t as usize] = true;
            lg = lg.map(|l| weary(&l, &heard));
        }
        let dt = ts.elapsed().as_secs_f64();
        cd.rate_p = if cd.rate_p == 0.0 { 1.0 / dt.max(1e-6) } else { 0.8 * cd.rate_p + 0.2 / dt.max(1e-6) };
        next = lg.as_ref().map(|lg| pick(lg, &mut rng, out.raw.trim().is_empty()));
        if cd.cool > 0 {
            cd.cool -= 1;
            warm_n += 1;
            if cd.cool == 0 {
                ema = ema.max(1.5);
                cd.probe = false;
                cd.probe_in = 0;
            } else if cd.probe_in > 0 {
                cd.probe_in -= 1;
                if cd.probe_in == 0 {
                    cd.probe = true;
                }
            }
        }
    }
    cancelled |= cancel.load(Ordering::Relaxed);
    if watch && !cancelled && out.strays(params.plain) {
        strayed = out.lead();
    }
    if let Some(st) = gpu_guard.as_mut() {
        st.model.writing = false;
        st.trail = None;
        st.stop = None;
        if st.model.mtp && st.mtp_broken {
            st.live = None;
            st.snap = None;
            st.base = None;
            st.mtp_broken = false;
        }
        let (su, stt) = st.model.cached_experts();
        crate::telemetry::cache_end(st.model.hits, st.model.misses, st.model.swaps, su, stt);
        if let Some(r) = st.model.g.prof_report() {
            ipc::log("info", r);
        }
        if std::env::var("LMX_DECSTATS").is_ok() {
            ipc::log("info", format!("decode stats: {}", st.model.take_stats(out.n as usize)));
        }
        let ps = st.pool.stats();
        ng_stats = (ps.used, ps.acc, ps.len);
        if st.pool.stats_enabled() {
            ipc::log("info", format!("ngram stats: {}/{} pool={} ema={:.2} off={}", ps.used, ps.acc, ps.len, ps.ema, ps.off_left));
        }
    }
    drop(gpu_guard);
    if let Some(lead) = strayed {
        return Ok(Err(lead));
    }
    engine.save_usage();
    out.flush();
    if tok.style == tokenizer::ChatStyle::Qwen4 && !out.thinking && out.call.is_none() {
        tok.remember(&out.reasoning, &out.raw, &out.calls, &out.said);
    }
    let client = out.end();
    let n = out.n;
    if let Some(a) = mtp0 {
        let b = MTP_STATS.snapshot();
        let d: Vec<u64> = (0..a.len()).map(|i| b[i].saturating_sub(a[i])).collect();
        let v = d[8];
        if v > 0 {
            let per_v = |ns: u64| ns as f64 / (v as f64 * 1e6);
            let tok_v = (d[10] + v) as f64 / v as f64;
            let dpp = d[1] as f64 / v as f64;
            let per_draft = if d[1] > 0 { d[0] as f64 / (d[1] as f64 * 1e6) } else { 0.0 };
            ipc::log("info", format!(
                "mtp stats: {v} verifies, {:.2} tok/verify ({} accepted / {} drafted); per verify: draft {:.2} ms ({:.1} drafts, {:.2} ms/draft), verify {:.2} ms, rollback {:.2} ms, restore_ik {:.2} ms, catchup {:.2} ms, save_hprev {:.2} ms, maintain_n {:.2} ms; per token: draft {:.2} ms",
                tok_v, d[10], d[9], per_v(d[0]), dpp, per_draft, per_v(d[2]), per_v(d[3]), per_v(d[4]), per_v(d[5]), per_v(d[6]), per_v(d[7]), per_v(d[0]) / tok_v
            ));
        }
    }
    if std::env::var("LMX_SPEC_STATS").is_ok() {
        let per = |t: u32, k: u32| if k > 0 { t as f64 / k as f64 } else { 0.0 };
        ipc::log("info", format!("spec stats: {spec_n} verifies, {spec_tok} tokens ({:.2}/verify); copy {copy_n} checks, {copy_tok} tokens ({:.2}/check); gate skipped {skip_n}, warm plain {warm_n}; cooldown {} probes {}/{}; total {n} tokens; ng {}/{} pool={}", per(spec_tok, spec_n), per(copy_tok, copy_n), cd.cool_trig, cd.probes, cd.probe_ok, ng_stats.0, ng_stats.1, ng_stats.2));
    }
    Ok(Ok(Turn { text: out.raw, reasoning: out.reasoning, calls: out.calls, client, n, cancelled, full: !cancelled && n >= max_tokens && max_tokens < params.max_tokens, prompt: ids.len(), reused, ttft_ms, secs: first.elapsed().as_secs_f64() }))
}

