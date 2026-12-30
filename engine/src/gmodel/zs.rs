use super::*;

pub(super) fn zs_use_batch(force: bool, share: usize, n: usize, uq: f32, share_max: f32, nu: usize) -> bool {
    if force {
        n >= 2 && nu <= 8 && n * nu <= 64
    } else {
        share > 0 && n >= share && nu <= 8 && uq < share_max
    }
}


impl GpuModel {
    pub(super) fn race(&mut self, what: &str, old: &dyn Fn(&mut GpuModel), new: &dyn Fn(&mut GpuModel)) -> Result<(f64, f64), String> {
        let mut best = [f64::MAX; 2];
        for trial in 0..4 {
            for (i, f) in [old, new].into_iter().enumerate() {
                let t = Instant::now();
                for _ in 0..8 {
                    f(self);
                    self.g.barrier();
                }
                self.g.submit_wait()?;
                if trial > 0 {
                    best[i] = best[i].min(t.elapsed().as_secs_f64() / 8.0);
                }
            }
        }
        eprintln!("{what}: {:.3} ms new, {:.3} ms old", best[1] * 1e3, best[0] * 1e3);
        Ok((best[0], best[1]))
    }

    pub(super) fn pick_turbo(&mut self) -> Result<(), String> {
        let dm = self.dm;
        let warm = 0.03f32.to_bits();
        for name in ["m", "q", "gate"] {
            let b = self.s(name);
            let n = if name == "m" { ZT * dm.h } else { ZT * dm.nh * dm.hd };
            self.g.fill_u32(b.b, (n * 4) as u64, warm);
        }
        self.g.submit_wait()?;
        let (both, tab) = self.zs.as_ref().map(|z| (z.both, z.tab)).unwrap();
        if let (true, Some(l)) = (self.share > 0 && dm.nu <= 8, self.exp_kind.iter().position(|k| *k != [0, 0])) {
            let [gs, us, _] = self.exp_sizes[l];
            let cls = self.layer_class[l];
            let pool: Vec<u64> = self.slots.iter().zip(&self.slot_class).filter(|(_, c)| **c == cls).map(|(s, _)| s.0).take(ZT / 2 * dm.nu).collect();
            if !pool.is_empty() {
                let mut rows = Vec::with_capacity(ZT * (8 + 8 * dm.nu));
                for t in 0..ZT {
                    rows.extend_from_slice(&[dm.nu as u32, 0, 0, 0, 0, 0, 0, 0]);
                    for k in 0..dm.nu {
                        let e = t / 2 * dm.nu + k;
                        let ga = pool[e % pool.len()];
                        let (ua, da) = (ga + gs as u64, ga + (gs + us) as u64);
                        rows.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, e as u32, 0.125f32.to_bits()]);
                    }
                }
                let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.g.upload(tab.b, 0, &bytes)?;
                let (old, new) = self.race("shared experts", &|g| g.run_experts(l, ZT, None), &|g| g.run_experts(l, ZT, Some(both)))?;
                self.share_max = (0.5 * old / new.max(1e-9)) as f32;
            }
        }
        let fits = self.idx.is_some() && self.kv_q8 && dm.hd == 256 && dm.nh / dm.nkv <= 8 && !self.cpu.cfg.gemma && self.s("q").a % 16 == 0 && (self.kv_pt * self.kv_row) % 16 == 0 && self.slots.iter().all(|s| s.0 % 16 == 0);
        if fits && !self.slots.is_empty() && !self.kv_host {
            let pages = MAX_KEYS.div_ceil(self.kv_pt) + 1;
            let far = (self.kv_pt * self.kv_row) as u64;
            let mut both = Vec::new();
            for add in [0, far] {
                let list: Vec<u8> = (0..pages).map(|i| self.slots[i % self.slots.len()].0 + add).flat_map(|a| a.to_le_bytes()).collect();
                let (a, b) = self.g.buffer(list.len() as u64)?;
                self.g.upload(b, 0, &list)?;
                both.push(a);
            }
            let (kc, vc, pt) = (both[0], both[1], self.kv_pt);
            let (q, gate, sel, o) = (self.s("q").a, self.s("gate").a, self.s("sel").a, self.s("y2").a);
            let scale = 1.0 / (dm.hd as f32).sqrt();
            let pos0 = NSEL * 4 - ZT;
            let (old, new) = self.race("split attention", &move |g| {
                let p = Push::new().addr(q).addr(gate).addr(kc).addr(vc).addr(sel).addr(o).u32((pos0 + 1) as u32).u32(dm.nkv as u32).u32(dm.hd as u32).u32((dm.nh / dm.nkv) as u32).u32(NSEL as u32).f32(scale).u32(dm.nh as u32).u32(pt as u32).u32(1).u32(0).addr(q).u32(0);
                g.g.dispatch("attn_gqa", &p, (ZT * dm.nkv) as u32);
            }, &move |g| g.split_attn(kc, vc, pos0, ZT, 0, scale))?;
            self.split = new < old;
        }
        Ok(())
    }

    pub(super) fn record_zs_moe(&mut self, l: usize, n: usize, al: usize, fuse_fin: bool) -> Result<(), String> {
        let dm = self.dm;
        let (m, lg, sg, sh, yx, y, sa) = (self.s("m"), self.s("logits"), self.s("sg"), self.s("sh"), self.s("yexp"), self.s("y"), self.s("slot_addr"));
        let [gs, us, _] = self.exp_sizes[l];
        let z = self.zs.as_ref().unwrap();
        let ts = 8 + 8 * dm.nu;
        let (mail_l, slot_dev, tab, seq, stride, zsm_stride, iters, total, doom) = (z.mail.0 + (l * ZT * z.stride * 4) as u64, z.slot_dev, z.tab, z.seq, z.stride, z.zsm_stride, z.iters, z.total, z.mail.0 + (ZS_DOOM * 4) as u64);
        let zsm_l = z.zsm.0 + (l * ZT * zsm_stride * 4) as u64;
        let sg_w = if fuse_fin && self.w.contains_key(&format!("blk.{l}.ffn_gate_shexp.weight")) {
            self.w.get(&format!("blk.{l}.ffn_gate_inp_shexp.weight")).copied().filter(|w| w.kind == "mv_f32" && w.rows == 1)
        } else {
            None
        };
        let p = Push::new()
            .addr(lg.a)
            .addr(m.a)
            .addr(slot_dev.a)
            .addr(sa.a)
            .addr(tab.a)
            .addr(sg_w.map(|w| w.qs).unwrap_or(lg.a))
            .u32(dm.ne as u32)
            .u32(dm.nu as u32)
            .u32(l as u32)
            .u32(dm.h as u32)
            .u32(seq)
            .u32(gs as u32)
            .u32((gs + us) as u32)
            .u32(ts as u32)
            .u32(zsm_stride as u32)
            .f32(self.lam)
            .u32(self.prots)
            .addr(self.rbias)
            .u32(self.route_mode | if sg_w.is_some() { 32 } else { 0 })
            .f32(self.cpu.cfg.expert_scale)
            .f32(if self.late_ok(l) { self.late_share } else { 0.0 })
            .f32(self.late_cap)
            .addr(zsm_l);
        self.g.dispatch("route1", &p, n as u32);
        self.g.barrier();
        let both = if zs_use_batch(zs_force_batch(), self.share, n, self.uq, self.share_max, dm.nu) { self.zs.as_ref().map(|z| z.both) } else { None };
        self.run_experts(l, n, both);
        if !self.marks.is_empty() {
            self.marks[l] = self.g.hand_over()?;
        }
        if crate::config::zs_extra_barrier() {
            self.g.barrier();
        }
        let from = l.checked_sub(self.lag).filter(|&f| self.late_ok(f));
        let z = self.zs.as_ref().unwrap();
        let late = z.late.0 + (from.unwrap_or(0) * (LATE_HEAD + ZT * dm.h) * 4) as u64;
        let p = Push::new().addr(mail_l).addr(tab.a).addr(doom).addr(late).u32(seq).u32(iters).u32(n as u32).u32(ts as u32).u32(total).u32(from.is_some() as u32);
        self.g.dispatch("wait2", &p, 1);
        self.g.barrier();
        let routed = mail_l + (128 * 4) as u64;
        if fuse_fin {
            let (x, c, keep) = (self.s("x").a, self.s("a_ffn").a, z.keep.a);
            let cell = |l: usize| (l * ZT * dm.s) as u32;
            let put = if self.late_run && self.late_ok(l) { cell(l) } else { u32::MAX };
            let got = if self.late_run { from.map(cell).unwrap_or(u32::MAX) } else { u32::MAX };
            let p = Push::new()
                .addr(routed)
                .addr(sh.a)
                .addr(yx.a)
                .addr(tab.a)
                .addr(both.unwrap_or(tab).at(640))
                .addr(x)
                .addr(c)
                .addr(keep)
                .addr(late)
                .u32(dm.h as u32)
                .u32(n as u32)
                .u32(ts as u32)
                .u32(stride as u32)
                .u32(if both.is_some() { dm.nu as u32 } else { 0 })
                .u32(dm.s as u32)
                .u32(dm.rank as u32)
                .f32(dm.s as f32)
                .u32(al as u32)
                .u32(put)
                .u32(got);
            self.g.dispatch("moe_fin_late", &p, groups(n * dm.h, 256));
        } else {
            let p = Push::new().addr(routed).addr(sg.a).addr(sh.a).addr(yx.a).addr(tab.a).addr(y.a).u32(dm.h as u32).u32(n as u32).u32(ts as u32).u32(stride as u32).u32(if both.is_some() { dm.nu as u32 } else { 0 }).addr(both.unwrap_or(tab).at(640));
            self.g.dispatch("moe_fin", &p, groups(n * dm.h, 256));
        }
        self.g.barrier();
        Ok(())
    }

    pub(super) fn relayed(&self) -> bool {
        self.g.relays() && self.slot_of.len() < self.dense.iter().filter(|d| !**d).count() * self.dm.ne
    }

    pub(super) fn may_defer(&self) -> bool {
        !self.g.relays() || self.relayed() && self.cpu.cfg.ple_layer > self.dense.iter().position(|d| !d)
    }

    pub(super) fn late_ok(&self, l: usize) -> bool {
        self.late_run && l + self.lag < self.cpu.cfg.n_layer
    }

    pub(super) fn write_late(&mut self, l: usize, al: usize, n: usize) {
        let dm = self.dm;
        let (x, y, c) = (self.s("x").a, self.s("y").a, self.s("a_ffn").a);
        let cell = |l: usize| (l * ZT * dm.s) as u32;
        let put = if self.late_ok(l) { cell(l) } else { u32::MAX };
        let from = l.checked_sub(self.lag).filter(|&f| self.late_ok(f));
        let z = self.zs.as_ref().unwrap();
        let late = z.late.0 + (from.unwrap_or(0) * (LATE_HEAD + ZT * dm.h) * 4) as u64;
        let p = Push::new()
            .addr(x)
            .addr(c)
            .addr(y)
            .addr(z.keep.a)
            .addr(late)
            .u32(dm.h as u32)
            .u32(dm.s as u32)
            .u32(dm.rank as u32)
            .f32(dm.s as f32)
            .u32(n as u32)
            .u32(al as u32)
            .u32(put)
            .u32(from.map(cell).unwrap_or(u32::MAX));
        self.g.dispatch("hc_late", &p, groups(n * dm.h, 256));
        self.g.barrier();
    }

    pub(super) fn work_out(&mut self, l: usize, ms: &[f32], n: usize, groups: &[(usize, Vec<(usize, f32)>)]) -> Vec<f32> {
        let cpu = Arc::clone(&self.cpu);
        let t = Instant::now();
        if self.cold > 0 {
            let bytes: Vec<&[u8]> = groups.iter().flat_map(|g| cpu.expert_bytes(l, g.0)).collect();
            crate::os::prefetch(&bytes);
        }
        let y = cpu.experts_batch(l, ms, n, groups);
        let dt = t.elapsed().as_secs_f64();
        self.t_experts += dt;
        self.mark_cold(dt, groups.len());
        y
    }

    #[inline]
    pub(super) fn host_release() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_sfence();
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }

    pub(super) fn serve_zs(&mut self, n: usize) -> Result<(), String> {
        let cpu = Arc::clone(&self.cpu);
        let (h, ne, nl, nu) = (self.dm.h, self.dm.ne, cpu.cfg.n_layer, self.dm.nu);
        let (base, stride, seq, land, zsm_ptr, zsm_stride) = {
            let z = self.zs.as_ref().unwrap();
            (z.mail.2 as *mut u32, z.stride, z.seq, z.late.2 as *mut u32, z.zsm.2 as *mut u32, z.zsm_stride)
        };
        if self.defer_ple {
            self.defer_ple = false;
            let th = Instant::now();
            let (t, h1, h2) = self.ple_req;
            let e = cpu.ple_embed_batch(&[t], h1, h2);
            let pb = unsafe { base.add(nl * ZT * stride) };
            for (i, v) in e.iter().enumerate() {
                unsafe { std::ptr::write_volatile(pb.add(64 + i), v.to_bits()) };
            }
            Self::host_release();
            unsafe { std::ptr::write_volatile(pb, seq) };
            Self::host_release();
            self.t_host += th.elapsed().as_secs_f64();
        }
        let post = |l: usize, mask: u32, y: &[f32]| {
            let p = unsafe { land.add(l * (LATE_HEAD + ZT * h)) };
            for t in (0..n).filter(|t| mask >> t & 1 != 0) {
                unsafe { std::ptr::copy_nonoverlapping(y[t * h..].as_ptr() as *const u32, p.add(LATE_HEAD + t * h), h) };
            }
            unsafe { std::ptr::write_volatile(p.add(1), mask) };
            Self::host_release();
            unsafe { std::ptr::write_volatile(p, seq) };
            Self::host_release();
        };
        let mut later: std::collections::VecDeque<Later> = std::collections::VecDeque::new();
        let dbg = crate::config::zs_debug();
        let (dbg_t0, mut dbg_wait, mut dbg_parse, mut dbg_ms, mut dbg_y, mut dbg_work, mut dbg_flags) = (Instant::now(), 0f64, 0f64, 0f64, 0f64, 0f64, 0u32);
        let mut l = 0;
        let mut idle = Instant::now();
        let mut spins = 0u32;
        while l < nl || !later.is_empty() {
            if l < nl && self.dense[l] {
                l += 1;
                continue;
            }
            if unsafe { std::ptr::read_volatile(base.add(ZS_DOOM)) } == seq {
                return Ok(());
            }
            let ready = l < nl && self.marks.get(l).map(|m| self.g.told(*m)).unwrap_or(true) && (0..n).all(|t| unsafe { std::ptr::read_volatile(zsm_ptr.add((l * ZT + t) * zsm_stride)) } == seq);
            if !ready {
                let Some(mut job) = later.pop_front() else {
                    spins = spins.wrapping_add(1);
                    if spins % 4096 == 0 && idle.elapsed().as_secs_f64() > if cfg!(target_os = "macos") { 45.0 } else { 10.0 } {
                        return Err("the GPU stopped responding".into());
                    }
                    std::hint::spin_loop();
                    continue;
                };
                self.t_gpu += idle.elapsed().as_secs_f64();
                let to = (job.at + 4).min(job.groups.len());
                let y = self.work_out(job.l, &job.ms, n, &job.groups[job.at..to]);
                if job.y.is_empty() {
                    job.y = y;
                } else {
                    job.y.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
                }
                job.at = to;
                if job.at == job.groups.len() {
                    post(job.l, job.mask, &job.y);
                } else {
                    later.push_front(job);
                }
                idle = Instant::now();
                continue;
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            let wait_d = idle.elapsed().as_secs_f64();
            if dbg { dbg_wait += wait_d; }
            self.t_gpu += wait_d;
            let ts0 = Instant::now();
            let lp = unsafe { base.add(l * ZT * stride) };
            let zp = unsafe { zsm_ptr.add(l * ZT * zsm_stride) };
            let rd = |t: usize, i: usize| unsafe { std::ptr::read_volatile(zp.add(t * zsm_stride + i)) };
            let mut kinds: [Vec<(usize, Vec<(usize, f32)>)>; 2] = [Vec::new(), Vec::new()];
            let mut mask = 0u32;
            let mut tok_miss = 0u32;
            let mut picked: Vec<usize> = Vec::with_capacity(n * nu);
            for t in 0..n {
                for k in 0..nu {
                    let e = rd(t, 18 + k) as usize;
                    if e < ne {
                        self.counts[l * ne + e] += 1.0;
                        if self.writing {
                            self.life[l * ne + e] += 1.0;
                        }
                        picked.push(e);
                    }
                }
                let nm = rd(t, 1) as usize;
                if nm > 0 {
                    tok_miss |= 1u32 << t;
                }
                let slow = rd(t, 27);
                self.hits += rd(t, 26) as u64;
                self.misses += nm as u64;
                for k in 0..nm {
                    let e = rd(t, 2 + k) as usize;
                    let w = f32::from_bits(rd(t, 10 + k));
                    let late = (slow >> k & 1) as usize;
                    if late == 1 {
                        mask |= 1 << t;
                        self.n_late += 1;
                    }
                    match kinds[late].iter_mut().find(|g| g.0 == e) {
                        Some(g) => g.1.push((t, w)),
                        None => kinds[late].push((e, vec![(t, w)])),
                    }
                }
            }
            let all = picked.len();
            self.n_pick += all as u64;
            picked.sort_unstable();
            picked.dedup();
            self.lcnu_visit(l, picked.iter().copied());
            self.n_uniq += picked.len() as u64;
            if n > 1 && all > 0 {
                self.uq += 0.02 * (picked.len() as f32 / all as f32 - self.uq);
            }
            if dbg { dbg_parse += ts0.elapsed().as_secs_f64(); }
            let [mut now, mut slow] = kinds;
            let mut ms = Vec::new();
            if !now.is_empty() || !slow.is_empty() {
                let tm0 = Instant::now();
                ms = vec![0f32; n * h];
                for t in 0..n {
                    if (tok_miss >> t) & 1 != 0 {
                        unsafe {
                            std::ptr::copy_nonoverlapping(zp.add(t * zsm_stride + 32) as *const f32, ms.as_mut_ptr().add(t * h), h);
                        }
                    }
                }
                if dbg { dbg_ms += tm0.elapsed().as_secs_f64(); }
            }
            if slow.is_empty() {
                if self.late_ok(l) {
                    post(l, 0, &[]);
                }
            } else {
                slow.sort_by_key(|g| g.0);
                if self.cold > 0 {
                    let bytes: Vec<&[u8]> = slow.iter().flat_map(|g| cpu.expert_bytes(l, g.0)).collect();
                    crate::os::prefetch(&bytes);
                }
            }
            if !now.is_empty() {
                now.sort_by_key(|g| g.0);
                let tw0 = Instant::now();
                let y = self.work_out(l, &ms, n, &now);
                if dbg { dbg_work += tw0.elapsed().as_secs_f64(); }
                let ty0 = Instant::now();
                for t in 0..n {
                    unsafe { std::ptr::copy_nonoverlapping(y[t * h..].as_ptr() as *const u32, lp.add(t * stride + 128), h) };
                }
                if dbg { dbg_y += ty0.elapsed().as_secs_f64(); dbg_flags += 1; }
                Self::host_release();
                unsafe { std::ptr::write_volatile(lp.add(64), seq) };
                Self::host_release();
            }
            if let Some(m) = self.marks.get(l) {
                self.g.reply(*m);
            }
            if !slow.is_empty() {
                later.push_back(Later { l, ms, groups: slow, at: 0, y: Vec::new(), mask });
            }
            l += 1;
            spins = 0;
            idle = Instant::now();
        }
        if dbg {
            crate::ipc::log("info", format!("zsdbg serve_ms={:.2} wait={:.2} parse={:.2} ms={:.2} work={:.2} y={:.2} flags={} seq={}", dbg_t0.elapsed().as_secs_f64()*1e3, dbg_wait*1e3, dbg_parse*1e3, dbg_ms*1e3, dbg_work*1e3, dbg_y*1e3, dbg_flags, seq));
        }
        Ok(())
    }


    pub(super) fn zs_live(&self) -> bool {
        !self.careful && self.zs.as_ref().map(|z| z.cool == 0).unwrap_or(false)
    }

    pub(super) fn zs_doomed(&self) -> bool {
        self.zs.as_ref().map(|z| unsafe { std::ptr::read_volatile((z.mail.2 as *const u32).add(ZS_DOOM)) } == z.seq).unwrap_or(false)
    }

    pub(super) fn zs_recover(&mut self, sess: &mut GSession, before: (usize, u32, u32), guarded: bool) -> Result<bool, String> {
        let Some(z) = self.zs.as_mut() else {
            return Ok(false);
        };
        z.cool = zs_cool();
        z.redo += 1;
        if z.redo <= 3 {
            crate::ipc::log("info", format!("cpu experts were late for the gpu, redoing the step safely ({})", z.redo));
        }
        if !guarded {
            return Err(LATE.into());
        }
        self.g.barrier();
        if z.guard.len() >= self.state_bytes.len() {
            self.copy_states(8, 0)?;
        } else {
            for i in 0..self.state_bytes.len().min(z.guard.len()) {
                let (dst, size) = self.state_bytes[i];
                self.g.copy(z.guard[i], 0, dst, 0, size);
            }
        }
        self.g.submit_wait()?;
        sess.pos = before.0;
        sess.h1 = before.1;
        sess.h2 = before.2;
        Ok(true)
    }

}
