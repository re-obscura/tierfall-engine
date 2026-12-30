use super::*;

impl GpuModel {
    pub(super) fn pick_head(&mut self) -> Result<(), String> {
        use std::sync::atomic::Ordering::Relaxed;
        match std::env::var("LMX_MVX").as_deref() {
            Ok("0") => return Ok(gpu::MVX.store(false, Relaxed)),
            Ok("1") => return Ok(gpu::MVX.store(true, Relaxed)),
            _ => {}
        }
        let Some(head) = self.w.get("output.weight") else { return Ok(()) };
        let (rows, cols) = (head.rows, head.cols);
        if head.kind != "mv_q8" || rows < 2048 || cols > 4096 {
            return Ok(());
        }
        let xb: Vec<u8> = (0..cols).flat_map(|i| (((i % 11) as f32 - 5.0) * 0.03).to_le_bytes()).collect();
        let (xa, xbuf) = self.g.buffer((cols * 4) as u64)?;
        self.g.upload(xbuf, 0, &xb)?;
        let (ya, _) = self.g.buffer((rows * 4) as u64)?;
        let mut best = [f64::MAX; 2];
        for trial in 0..4 {
            for (i, on) in [false, true].into_iter().enumerate() {
                gpu::MVX.store(on, Relaxed);
                let t = Instant::now();
                for _ in 0..4 {
                    gpu::mv(&mut self.g, &self.w["output.weight"], xa, ya, 0, rows, false, 1.0);
                    self.g.barrier();
                }
                self.g.submit_wait()?;
                if trial > 0 {
                    best[i] = best[i].min(t.elapsed().as_secs_f64() / 4.0);
                }
            }
        }
        let on = best[1] < best[0];
        gpu::MVX.store(on, Relaxed);
        eprintln!("dense kernels: {} ({:.3} ms new, {:.3} ms old for the output head)", if on { "new" } else { "old" }, best[1] * 1e3, best[0] * 1e3);
        Ok(())
    }

    pub(super) fn pick_moe(&mut self) -> Result<(), String> {
        let (h, ff, nu) = (self.dm.h, self.dm.ff, self.dm.nu.clamp(1, 8));
        let forced = std::env::var("LMX_MOEK").ok();
        let mut pick: HashMap<[u32; 2], bool> = HashMap::new();
        for l in 0..self.exp_kind.len() {
            let k = self.exp_kind[l];
            if k == [0, 0] || pick.contains_key(&k) {
                continue;
            }
            let x = h <= 3072 && match forced.as_deref() {
                Some("old") => false,
                Some("new") => true,
                _ => {
                    let (to, tx) = self.time_moe(l, h, ff, nu)?;
                    eprintln!("expert kernels for types {k:?}: {} ({:.3} ms new, {:.3} ms old per layer)", if tx < to { "new" } else { "old" }, tx * 1e3, to * 1e3);
                    tx < to
                }
            };
            pick.insert(k, x);
        }
        self.moe_x = self.exp_kind.iter().map(|k| *pick.get(k).unwrap_or(&false)).collect();
        Ok(())
    }

    pub(super) fn time_moe(&mut self, l: usize, h: usize, ff: usize, nu: usize) -> Result<(f64, f64), String> {
        let [gs, us, _] = self.exp_sizes[l];
        let [kg, kd] = self.exp_kind[l];
        let cls = self.layer_class[l];
        let pool: Vec<u64> = self.slots.iter().zip(&self.slot_class).filter(|(_, c)| **c == cls).map(|(s, _)| s.0).take(64).collect();
        if pool.is_empty() {
            return Ok((0.0, 0.0));
        }
        let batches = 8usize;
        let mut tab: Vec<u32> = Vec::with_capacity(batches * nu * 8);
        for i in 0..batches * nu {
            let base = pool[i % pool.len()];
            let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
            tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, 0, 0.125f32.to_bits()]);
        }
        let tb: Vec<u8> = tab.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (ta, tbuf) = self.g.buffer(tb.len() as u64)?;
        self.g.upload(tbuf, 0, &tb)?;
        let xb: Vec<u8> = (0..h).flat_map(|i| (((i % 13) as f32 - 6.0) * 0.05).to_le_bytes()).collect();
        let (xa, xbuf) = self.g.buffer((h * 4) as u64)?;
        self.g.upload(xbuf, 0, &xb)?;
        let (ha, _) = self.g.buffer((nu * ff * 4) as u64)?;
        let (ya, _) = self.g.buffer((h * 4) as u64)?;
        let (grid, eb, act, lne) = (self.grid, self.ebias, self.act_mode(), (l * self.dm.ne) as u32);
        let run = |g: &mut Gpu, x: bool, reps: usize| -> Result<f64, String> {
            let t = Instant::now();
            for r in 0..reps {
                let tr = ta + ((r % batches) * nu * 32) as u64;
                let p = Push::new().addr(tr).addr(xa).addr(ha).addr(tr).u32(h as u32).u32(ff as u32).u32(0).addr(grid).u32(kg).addr(eb).u32(act).u32(lne);
                if x {
                    g.dispatch2(expert_pipe("moe1_gux", kg), &p, ff.div_ceil(8) as u32, nu as u32);
                } else {
                    g.dispatch2(expert_pipe("moe1_gu", kg), &p, ff as u32, nu as u32);
                }
                g.barrier();
                let p = Push::new().addr(tr).addr(ha).addr(ya).addr(tr).u32(ff as u32).u32(h as u32).u32(nu as u32).u32(0).addr(grid).u32(kd).addr(eb).u32(act).u32(lne);
                g.dispatch(expert_pipe(if x { "moe1_dnx" } else { "moe1_down" }, kd), &p, h.div_ceil(16) as u32);
                g.barrier();
            }
            g.submit_wait()?;
            Ok(t.elapsed().as_secs_f64() / reps as f64)
        };
        run(&mut self.g, false, 4)?;
        run(&mut self.g, true, 4)?;
        let (mut to, mut tx) = (f64::MAX, f64::MAX);
        for _ in 0..3 {
            to = to.min(run(&mut self.g, false, 24)?);
            tx = tx.min(run(&mut self.g, true, 24)?);
        }
        Ok((to, tx))
    }


    pub(super) fn experts_gpu(&mut self, l: usize, hits: &[(usize, f32)], m: u64, yh: B) {
        let (h, ff) = (self.dm.h, self.dm.ff);
        let (hh, meta) = (self.s("hh"), self.s("meta"));
        let [gs, us, _] = self.exp_sizes[l];
        let [kg, kd] = self.exp_kind[l];
        let mut tab: Vec<u32> = Vec::with_capacity(hits.len() * 8);
        for &(slot, w) in hits {
            let base = self.slots[slot].0;
            let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
            let ex = self.owner[slot].map(|k| k % self.dm.ne).unwrap_or(0) as u32;
            tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, ex, w.to_bits()]);
        }
        let ext = (self.ebias, self.act_mode(), (l * self.dm.ne) as u32);
        self.g.update_u32(meta.b, 0, &tab);
        self.g.barrier();
        let x = self.moe_x.get(l).copied().unwrap_or(false);
        let p = Push::new().addr(meta.a).addr(m).addr(hh.a).addr(meta.a).u32(h as u32).u32(ff as u32).u32(0).addr(self.grid).u32(kg).addr(ext.0).u32(ext.1).u32(ext.2);
        if x {
            self.g.dispatch2(expert_pipe("moe1_gux", kg), &p, ff.div_ceil(8) as u32, hits.len() as u32);
        } else {
            self.g.dispatch2(expert_pipe("moe1_gu", kg), &p, ff as u32, hits.len() as u32);
        }
        self.g.barrier();
        let p = Push::new().addr(meta.a).addr(hh.a).addr(yh.a).addr(meta.a).u32(ff as u32).u32(h as u32).u32(hits.len() as u32).u32(0).addr(self.grid).u32(kd).addr(ext.0).u32(ext.1).u32(ext.2);
        self.g.dispatch(expert_pipe(if x { "moe1_dnx" } else { "moe1_down" }, kd), &p, h.div_ceil(16) as u32);
        self.g.barrier();
    }


    pub(super) fn run_experts(&mut self, l: usize, n: usize, both: Option<B>) {
        let dm = self.dm;
        let (m, bh, yx) = (self.s("m"), self.s("bh"), self.s("yexp"));
        let [kg, kd] = self.exp_kind[l];
        let grid = self.grid;
        let x = self.moe_x.get(l).copied().unwrap_or(false);
        let ts = 8 + 8 * dm.nu;
        let tab = self.zs.as_ref().unwrap().tab;
        if let Some(o) = both {
            let dp4a_on = self.g.moe_dp4a && crate::config::moe_dp4a();
            let use_dp4a_gu = dp4a_on && kg == 8 && n <= 8 && dm.h % 256 == 0 && dm.h <= 16384;
            let use_dp4a_dn = dp4a_on && kd == 8 && n <= 8 && dm.ff % 256 == 0 && dm.ff <= 512;
            let p = Push::new().addr(tab.a).addr(o.a).u32(n as u32).u32(dm.nu as u32).u32(ts as u32);
            self.g.dispatch("share1", &p, 1);
            if use_dp4a_gu {
                let (mq, md, ms) = (self.s("mq"), self.s("md"), self.s("ms"));
                let total = n * dm.h / 32;
                let pq = Push::new().addr(m.a).addr(mq.a).addr(md.a).addr(ms.a).u32(dm.h as u32).u32(total as u32).u32(dm.h as u32);
                self.g.dispatch("q8rows", &pq, groups(total, 32));
            }
            self.g.barrier();
            if use_dp4a_gu {
                let (mq, md) = (self.s("mq"), self.s("md"));
                let p = Push::new().addr(o.a).addr(mq.a).addr(md.a).addr(o.at(512)).addr(bh.a).addr(grid).addr(self.ebias).u32(dm.h as u32).u32(dm.ff as u32).u32(self.act_mode()).u32((l * dm.ne) as u32);
                self.g.dispatch2(dp4a_pipe("moen_gu", kg, n), &p, groups(dm.ff, 8), (n * dm.nu) as u32);
            } else {
                let p = Push::new().addr(o.a).addr(m.a).addr(o.at(512)).addr(bh.a).u32(dm.h as u32).u32(dm.ff as u32).addr(grid).u32(kg).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
                self.g.dispatch2(expert_pipe_n("moen_gu", kg, n), &p, groups(dm.ff, 8), (n * dm.nu) as u32);
            }
            self.g.barrier();
            let p = Push::new().addr(o.a).addr(bh.a).addr(yx.a).addr(o.at(576)).u32(dm.ff as u32).u32(dm.h as u32).addr(grid).u32(kd).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
            let dn_pipe = if use_dp4a_dn { dp4a_pipe("moen_down", kd, n) } else { expert_pipe_n("moen_down", kd, n) };
            self.g.dispatch2(dn_pipe, &p, groups(dm.h, 16), (n * dm.nu) as u32);
        }
        let alone = if both.is_some() { 0 } else { n };
        for t in 0..alone {
            let tb = tab.a + (t * ts * 4) as u64;
            let p = Push::new().addr(tb + 32).addr(m.at(t * dm.h)).addr(bh.at(t * dm.nu * dm.ff)).addr(tb).u32(dm.h as u32).u32(dm.ff as u32).u32(1).addr(grid).u32(kg).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
            if x {
                self.g.dispatch2(expert_pipe("moe1_gux", kg), &p, dm.ff.div_ceil(8) as u32, dm.nu as u32);
            } else {
                self.g.dispatch2(expert_pipe("moe1_gu", kg), &p, dm.ff as u32, dm.nu as u32);
            }
        }
        if alone > 0 {
            self.g.barrier();
        }
        for t in 0..alone {
            let tb = tab.a + (t * ts * 4) as u64;
            let p = Push::new().addr(tb + 32).addr(bh.at(t * dm.nu * dm.ff)).addr(yx.at(t * dm.h)).addr(tb).u32(dm.ff as u32).u32(dm.h as u32).u32(0).u32(1).addr(grid).u32(kd).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
            self.g.dispatch(expert_pipe(if x { "moe1_dnx" } else { "moe1_down" }, kd), &p, dm.h.div_ceil(16) as u32);
        }
    }

    /// Attention for host-resident KV: gather the sparse selection of up to ZT tokens into a
    /// VRAM scratch buffer (coalesced PCIe reads), then run the scratch-reading kernels.

    pub(super) fn route_all(&self, l: usize, n: usize, lv: &[f32]) -> Vec<(Vec<usize>, Vec<f32>)> {
        let (ne, cpu) = (self.dm.ne, &self.cpu);
        let here: Vec<bool> = (0..ne).map(|e| self.slot_of.contains_key(&(l * ne + e))).collect();
        let out: Vec<Mutex<(Vec<usize>, Vec<f32>)>> = (0..n).map(|_| Mutex::default()).collect();
        let (lam, prot) = (self.lam, self.prot);
        crate::pool::get().run(n.div_ceil(8), |k| {
            for t in k * 8..(k * 8 + 8).min(n) {
                *out[t].lock().unwrap() = cpu.route_biased(l, &lv[t * ne..(t + 1) * ne], lam, prot, |e| here[e]);
            }
        });
        out.into_iter().map(|m| m.into_inner().unwrap()).collect()
    }

    pub(super) fn moe_batch(&mut self, l: usize, n: usize, mv: &[f32], lv: &[f32]) -> Result<(), String> {
        if self.dense[l] {
            self.dense_out(n);
            return Ok(());
        }
        let dm = self.dm;
        let ho = self.ho;
        let cpu = Arc::clone(&self.cpu);
        let mut ways = if cfg!(target_os = "macos") { self.route_all(l, n, lv) } else { Vec::new() };
        {
            let by_e = &mut self.moe_by_e;
            for v in by_e.iter_mut() {
                v.clear();
            }
            for t in 0..n {
                let (idx, wts) = match ways.get_mut(t) {
                    Some(w) => std::mem::take(w),
                    None => cpu.route_biased(l, &lv[t * dm.ne..(t + 1) * dm.ne], self.lam, self.prot, |e| self.slot_of.contains_key(&(l * dm.ne + e))),
                };
                for (k, &e) in idx.iter().enumerate() {
                    by_e[e].push((t, wts[k]));
                    self.counts[l * dm.ne + e] += 1.0;
                }
            }
        }
        // One LCNU observation per layer visit from distinct routed experts (by_e also covers route_all).
        if self.lcnu {
            let by_e = &self.moe_by_e;
            let ne = dm.ne;
            let GpuModel { lcnu_ema, lcnu_freq, lcnu_visits, lcnu_once, .. } = self;
            lcnu_observe(lcnu_ema, lcnu_freq, lcnu_visits, lcnu_once, l, ne,
                by_e.iter().enumerate().filter(|(_, v)| !v.is_empty()).map(|(e, _)| e));
        }
        self.moe_tab.clear();
        self.moe_pairs.clear();
        self.moe_pw.clear();
        self.moe_tp.clear();
        self.moe_tp.resize(n * dm.nu, u32::MAX);
        self.moe_fill.clear();
        self.moe_fill.resize(n, 0);
        self.moe_miss.clear();
        let [gs, us, _] = self.exp_sizes[l];
        let [kg, kd] = self.exp_kind[l];
        let has_stream = self.stream.is_some();
        if has_stream {
            self.moe_streamed.clear();
            self.moe_heavy.clear();
            let (saddr, _, sptr) = self.stream.unwrap();
            let slot_bytes = self.exp_sizes[l].iter().sum::<usize>().next_multiple_of(256);
            let room = if slot_bytes > 0 { self.stream_cap / slot_bytes } else { 0 };
            let heavy = &mut self.moe_heavy;
            heavy.extend(self.moe_by_e.iter().enumerate().filter(|(e, list)| list.len() >= 3 && !self.slot_of.contains_key(&(l * dm.ne + *e))).map(|(e, list)| (list.len(), e)));
            heavy.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            heavy.truncate(room);
            if !heavy.is_empty() {
                let t0 = Instant::now();
                if self.cold > 0 {
                    let bytes: Vec<&[u8]> = heavy.iter().flat_map(|&(_, e)| cpu.expert_bytes(l, e)).collect();
                    crate::os::prefetch(&bytes);
                }
                let dst = RawPtr(sptr);
                let cpu2 = Arc::clone(&cpu);
                crate::pool::get().run(heavy.len(), |k| {
                    let e = heavy[k].1;
                    let mut off = k * slot_bytes;
                    for part in cpu2.expert_bytes(l, e) {
                        unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), dst.at(off), part.len()) };
                        off += part.len();
                    }
                });
                for (k, &(_, e)) in heavy.iter().enumerate() {
                    self.moe_streamed.insert(e, saddr + (k * slot_bytes) as u64);
                }
                self.t_host += t0.elapsed().as_secs_f64();
            }
        }
        {
            let by_e = &mut self.moe_by_e;
            let tab = &mut self.moe_tab;
            let pairs = &mut self.moe_pairs;
            let pw = &mut self.moe_pw;
            let tp = &mut self.moe_tp;
            let fill = &mut self.moe_fill;
            let miss = &mut self.moe_miss;
            let streamed = &self.moe_streamed;
            let slot_of = &self.slot_of;
            let slots = &self.slots;
            for e in 0..dm.ne {
                let list = &mut by_e[e];
                if list.is_empty() {
                    continue;
                }
                let in_stream = if has_stream { streamed.get(&e).copied() } else { None };
                if let Some(base) = in_stream {
                    self.streamed += list.len() as u64;
                    let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
                    for chunk in list.chunks(64) {
                        tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, pairs.len() as u32, chunk.len() as u32 | ((e as u32) << 16)]);
                        for &(t, w) in chunk {
                            tp[t * dm.nu + fill[t]] = pairs.len() as u32;
                            fill[t] += 1;
                            pairs.push(t as u32);
                            pw.push(w);
                        }
                    }
                    list.clear();
                    continue;
                }
                match slot_of.get(&(l * dm.ne + e)) {
                    Some(&slot) => {
                        self.hits += list.len() as u64;
                        let base = slots[slot].0;
                        let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
                        for chunk in list.chunks(64) {
                            tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, pairs.len() as u32, chunk.len() as u32 | ((e as u32) << 16)]);
                            for &(t, w) in chunk {
                                tp[t * dm.nu + fill[t]] = pairs.len() as u32;
                                fill[t] += 1;
                                pairs.push(t as u32);
                                pw.push(w);
                            }
                        }
                        list.clear();
                    }
                    None => {
                        self.misses += list.len() as u64;
                        miss.push((e, std::mem::take(list)));
                    }
                }
            }
        }
        if self.cold > 0 && !self.moe_miss.is_empty() {
            let bytes: Vec<&[u8]> = self.moe_miss.iter().flat_map(|(e, _)| cpu.expert_bytes(l, *e)).collect();
            crate::os::prefetch(&bytes);
        }
        let items = self.moe_tab.len() / 8;
        if self.moe_stats {
            use std::sync::atomic::Ordering::Relaxed;
            let mut pcs = 0u64;
            let mut one = 0u64;
            for ch in self.moe_tab.chunks_exact(8) {
                let c = (ch[7] & 0xFFFF) as u64;
                pcs += c;
                if c == 1 { one += 1; }
                let k = ((c.saturating_sub(1)) / 8).min(7) as usize;
                DBG_B[k].fetch_add(1, Relaxed);
                DBG_BP[k].fetch_add(c, Relaxed);
            }
            DBG_CALLS.fetch_add(1, Relaxed);
            DBG_ITEMS.fetch_add(items as u64, Relaxed);
            DBG_PAIRS.fetch_add(pcs, Relaxed);
            DBG_ONE.fetch_add(one, Relaxed);
        }
        let (m, meta, bh, yexp) = (self.s("m"), self.s("meta"), self.s("bh"), self.s("yexp"));
        if items > 0 {
            let int8 = self.g.dot8 && crate::config::dot8() && n > 8 && kg == 3 && kd == 3 && dm.h % 256 == 0 && dm.ff % 256 == 0 && self.act_mode() != 1;
            let dp4a_on = !int8 && self.g.moe_dp4a && crate::config::moe_dp4a();
            let use_dp4a_gu = dp4a_on && kg == 8 && n <= 8 && dm.h % 256 == 0 && dm.h <= 16384;
            let use_dp4a_dn = dp4a_on && kd == 8 && n <= 8 && dm.ff % 256 == 0 && dm.ff <= 512;
            self.g.update_u32(meta.b, 0, &self.moe_tab);
            self.g.update_u32(meta.b, (ho.pairs * 4) as u64, &self.moe_pairs);
            let pw_bytes: &[u8] = unsafe { std::slice::from_raw_parts(self.moe_pw.as_ptr() as *const u8, self.moe_pw.len() * 4) };
            self.g.update_bytes(meta.b, (ho.pw * 4) as u64, pw_bytes);
            self.g.update_u32(meta.b, (ho.tp * 4) as u64, &self.moe_tp);
            if use_dp4a_gu {
                let (mq, md, ms) = (self.s("mq"), self.s("md"), self.s("ms"));
                let total = n * dm.h / 32;
                let pq = Push::new().addr(m.a).addr(mq.a).addr(md.a).addr(ms.a).u32(dm.h as u32).u32(total as u32).u32(dm.h as u32);
                self.g.dispatch("q8rows", &pq, groups(total, 32));
            }
            self.g.barrier();
            if int8 {
                let (mq, md, ms, hq, hd, hs) = (self.s("mq"), self.s("md"), self.s("ms"), self.s("hq"), self.s("hd"), self.s("hs"));
                let total = n * dm.h / 32;
                let p = Push::new().addr(m.a).addr(mq.a).addr(md.a).addr(ms.a).u32(dm.h as u32).u32(total as u32).u32(dm.h as u32);
                self.g.dispatch("q8rows", &p, groups(total, 32));
                self.g.barrier();
                let p = Push::new().addr(meta.a).addr(mq.a).addr(md.a).addr(ms.a).addr(meta.at(ho.pairs)).addr(bh.a).addr(meta.at(ho.pw)).u32(dm.h as u32).u32(dm.ff as u32).u32(1).u32(self.act_mode());
                self.g.dispatch2("moe_q8", &p, groups(dm.ff, 64), items as u32);
                self.g.barrier();
                let total = self.moe_pairs.len() * dm.ff / 32;
                let p = Push::new().addr(bh.a).addr(hq.a).addr(hd.a).addr(hs.a).u32(dm.ff as u32).u32(total as u32).u32(dm.ff as u32);
                self.g.dispatch("q8rows", &p, groups(total, 32));
                self.g.barrier();
                let p = Push::new().addr(meta.a).addr(hq.a).addr(hd.a).addr(hs.a).addr(meta.at(ho.pairs)).addr(yexp.a).addr(meta.at(ho.pw)).u32(dm.ff as u32).u32(dm.h as u32).u32(0).u32(0);
                self.g.dispatch2("moe_q8", &p, groups(dm.h, 64), items as u32);
                if !self.pipe {
                    self.g.submit()?;
                }
            }
            if !int8 {
                if use_dp4a_gu {
                    let (mq, md) = (self.s("mq"), self.s("md"));
                    let p = Push::new().addr(meta.a).addr(mq.a).addr(md.a).addr(meta.at(ho.pairs)).addr(bh.a).addr(self.grid).addr(self.ebias).u32(dm.h as u32).u32(dm.ff as u32).u32(self.act_mode()).u32((l * dm.ne) as u32);
                    self.g.dispatch2(dp4a_pipe("moen_gu", kg, n), &p, groups(dm.ff, 8), items as u32);
                } else {
                    let p = Push::new().addr(meta.a).addr(m.a).addr(meta.at(ho.pairs)).addr(bh.a).u32(dm.h as u32).u32(dm.ff as u32).addr(self.grid).u32(kg).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
                    if n <= 8 {
                        self.g.dispatch2(expert_pipe_n("moen_gu", kg, n), &p, groups(dm.ff, 8), items as u32);
                    } else {
                        self.g.dispatch2(expert_pipe("moe_gu", kg), &p, groups(dm.ff, 64), items as u32);
                    }
                }
                self.g.barrier();
                let p = Push::new().addr(meta.a).addr(bh.a).addr(yexp.a).addr(meta.at(ho.pw)).u32(dm.ff as u32).u32(dm.h as u32).addr(self.grid).u32(kd).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
                if use_dp4a_dn {
                    self.g.dispatch2(dp4a_pipe("moen_down", kd, n), &p, groups(dm.h, 16), items as u32);
                } else if n <= 8 {
                    self.g.dispatch2(expert_pipe_n("moen_down", kd, n), &p, groups(dm.h, 16), items as u32);
                } else {
                    self.g.dispatch2(expert_pipe("moe_down", kd), &p, groups(dm.h, 64), items as u32);
                }
                if !self.pipe {
                    self.g.submit()?;
                }
            }
        }
        let t1 = Instant::now();
        let routed = cpu.experts_batch(l, mv, n, &self.moe_miss);
        let dt = t1.elapsed().as_secs_f64();
        self.t_experts += dt;
        self.mark_cold(dt, self.moe_miss.len());
        for (e, list) in self.moe_miss.drain(..) {
            self.moe_by_e[e] = list;
        }
        let (rt, sg, sh, y) = (self.s("routed"), self.s("sg"), self.s("sh"), self.s("y"));
        let routed_bytes: &[u8] = unsafe { std::slice::from_raw_parts(routed.as_ptr() as *const u8, routed.len() * 4) };
        self.g.update_bytes(rt.b, 0, routed_bytes);
        self.g.barrier();
        self.ew(rt.a, sg.a, sh.a, y.a, n * dm.h, 8, dm.h, 1.0);
        if items > 0 {
            let p = Push::new().addr(yexp.a).addr(meta.at(ho.tp)).addr(y.a).u32(dm.h as u32).u32(dm.nu as u32).u32(n as u32);
            self.g.dispatch("moe_combine", &p, groups(n * dm.h, 256));
            self.g.barrier();
        }
        Ok(())
    }

    pub(super) fn mark_cold(&mut self, dt: f64, experts: usize) {
        if experts == 0 {
            return;
        }
        if dt > 0.0004 * experts as f64 {
            self.cold = 16;
        } else {
            self.cold = self.cold.saturating_sub(1);
        }
    }

    pub(super) fn moe_single(&mut self, l: usize, mv: &[f32], lv: &[f32]) -> Result<(), String> {
        if self.dense[l] {
            self.dense_out(1);
            return Ok(());
        }
        let dm = self.dm;
        let cpu = Arc::clone(&self.cpu);
        let (idx, wts) = cpu.route_biased(l, lv, self.lam, self.prot, |e| self.slot_of.contains_key(&(l * dm.ne + e)));
        self.moe_hit_list.clear();
        self.moe_miss_idx.clear();
        self.moe_miss_w.clear();
        for (k, &e) in idx.iter().enumerate() {
            let key = l * dm.ne + e;
            self.counts[key] += 1.0;
            match self.slot_of.get(&key) {
                Some(&slot) => self.moe_hit_list.push((slot, wts[k])),
                None => {
                    self.moe_miss_idx.push(e);
                    self.moe_miss_w.push(wts[k]);
                }
            }
        }
        self.lcnu_visit(l, idx.iter().copied());
        self.hits += self.moe_hit_list.len() as u64;
        self.misses += self.moe_miss_idx.len() as u64;
        if self.cold > 0 && !self.moe_miss_idx.is_empty() {
            let bytes: Vec<&[u8]> = self.moe_miss_idx.iter().flat_map(|&e| cpu.expert_bytes(l, e)).collect();
            crate::os::prefetch(&bytes);
        }
        let (m, yh) = (self.s("m"), self.s("yh"));
        if !self.moe_hit_list.is_empty() {
            let hit_list = std::mem::take(&mut self.moe_hit_list);
            self.experts_gpu(l, &hit_list, m.a, yh);
            self.moe_hit_list = hit_list;
            self.g.submit()?;
        }
        let t1 = Instant::now();
        let owned = if self.moe_miss_idx.is_empty() { Vec::new() } else { cpu.experts_weighted(l, mv, &self.moe_miss_idx, &self.moe_miss_w) };
        let n_miss = self.moe_miss_idx.len();
        let dt = t1.elapsed().as_secs_f64();
        self.t_experts += dt;
        self.mark_cold(dt, n_miss);
        if dt > 0.002 {
            self.slow_calls += 1;
            self.t_slow += dt;
        }
        let (rt, sg, sh, y) = (self.s("routed"), self.s("sg"), self.s("sh"), self.s("y"));
        let routed: &[f32] = if owned.is_empty() {
            self.moe_zero.clear();
            self.moe_zero.resize(dm.h, 0.0);
            &self.moe_zero
        } else {
            &owned
        };
        let routed_bytes: &[u8] = unsafe { std::slice::from_raw_parts(routed.as_ptr() as *const u8, routed.len() * 4) };
        self.g.update_bytes(rt.b, 0, routed_bytes);
        self.g.barrier();
        self.ew(rt.a, sg.a, sh.a, y.a, dm.h, 8, dm.h, 1.0);
        if !self.moe_hit_list.is_empty() {
            self.ew(yh.a, yh.a, yh.a, y.a, dm.h, 4, 1, 1.0);
        }
        Ok(())
    }

}
