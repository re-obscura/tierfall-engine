use super::*;

impl GpuModel {
    pub fn mtp_fill(&mut self, src_tok: Option<usize>, tok: u32, pos: usize) -> Result<(), String> {
        self.mtp_step(src_tok, tok, pos, false).map(|_| ())
    }

    pub fn mtp_save_ik(&mut self) {
        if let (Some(ck), Some(part)) = (self.mtp_ik, self.ikpart.get(self.cpu.cfg.n_layer).copied().flatten()) {
            self.g.copy(part.b, 0, ck.b, 0, self.mtp_ik_bytes);
            self.g.barrier();
        }
    }

    pub fn mtp_draft(&mut self, src_tok: Option<usize>, tok: u32, pos: usize) -> Result<Vec<f32>, String> {
        let r = self.mtp_step(src_tok, tok, pos, true)?;
        self.mtp_save_ik();
        Ok(r)
    }

    /// Draft from the last processed token's hidden row (hprev), saving MTP ik state.
    pub fn mtp_draft_prev(&mut self, tok: u32, pos: usize) -> Result<Vec<f32>, String> {
        let a = self.s("hprev").a;
        let r = self.mtp_step_src(MtpSrc::Addr(a), tok, pos, true)?;
        self.mtp_save_ik();
        Ok(r)
    }

    pub fn mtp_save_hprev_from_x(&mut self, row: usize) {
        let r4 = (self.dm.r * 4) as u64;
        let x = self.s("x");
        let hp = self.s("hprev");
        self.g.copy(x.b, row as u64 * r4, hp.b, 0, r4);
    }

    /// Keep MTP layer-KV in sync after a plain single-token target forward:
    /// fill KV at pos0 from old hprev, then remember this token's target hidden row.
    pub fn mtp_sync_plain(&mut self, tok: u32, pos0: usize) -> Result<(), String> {
        self.mtp_fill_prev(tok, pos0)?;
        self.mtp_save_hprev_from_x(0);
        self.g.barrier();
        Ok(())
    }

    /// Restore layer-KV/MTP partial indexer block state saved after the first draft step.
    pub fn mtp_restore_ik(&mut self) {
        if let (Some(ck), Some(part)) = (self.mtp_ik, self.ikpart.get(self.cpu.cfg.n_layer).copied().flatten()) {
            self.g.copy(ck.b, 0, part.b, 0, self.mtp_ik_bytes);
            self.g.barrier();
        }
    }

    /// Fill MTP draft-KV cells for accepted drafts at `pos0..pos0+toks.len()`,
    /// pairing each with target hidden row `toks[i]` from the verify batch x rows.
    pub fn mtp_fill_catchup(&mut self, toks: &[u32], pos0: usize) -> Result<(), String> {
        if !self.mtp || toks.is_empty() {
            return Ok(());
        }
        let dm = self.dm;
        let r4 = (dm.r * 4) as u64;
        let xa = self.s("x").a;
        let mut start = 0usize;
        while start < toks.len() {
            let len = (toks.len() - start).min(8);
            let mut srcs = Vec::with_capacity(len);
            for j in 0..len {
                srcs.push(xa + (start + j) as u64 * r4);
            }
            self.mtp_fill_batch_addrs(&toks[start..start + len], pos0 + start, &srcs)?;
            start += len;
        }
        Ok(())
    }

    /// Chain one draft step from the previous MTP step's widened h_nextn output.
    pub fn mtp_draft_chain(&mut self, tok: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.mtp_step_src(MtpSrc::Prev, tok, pos, true)
    }

    pub(super) fn mtp_step(&mut self, src_tok: Option<usize>, tok: u32, pos: usize, want: bool) -> Result<Vec<f32>, String> {
        let src = match src_tok {
            Some(t) => MtpSrc::Target(t),
            None => MtpSrc::Xm,
        };
        self.mtp_step_src(src, tok, pos, want)
    }

    pub(super) fn mtp_step_src(&mut self, src: MtpSrc, tok: u32, pos: usize, want: bool) -> Result<Vec<f32>, String> {
        self.ensure_kv(pos + 1)?;
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let ho = self.ho;
        let ml = c.n_layer;
        let emb = cpu.embed(tok);
        self.put_host(ho.emb, &emb);
        let half = dm.rd / 2;
        let mut rope = vec![0f32; dm.rd];
        for i in 0..half {
            let freq = c.rope_freqs[i];
            let (sn, cs) = (pos as f64 * freq).sin_cos();
            rope[i] = cs as f32 * c.rope_scale;
            rope[half + i] = sn as f32 * c.rope_scale;
        }
        self.put_host(ho.rope, &rope);
        let bdone = pos % 4 == 3;
        if bdone {
            let mut br = vec![0f32; dm.rd];
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((4 * (pos / 4)) as f64 * freq).sin_cos();
                br[i] = cs as f32;
                br[half + i] = sn as f32;
            }
            self.put_host(ho.brope, &br);
        }
        let hb = self.hin.1;
        let (eraw, en, hn, cat, xm, x, rp, srcm) = (self.s("eraw"), self.s("en"), self.s("hn"), self.s("cat"), self.s("xm"), self.s("x"), self.s("rope"), self.s("srcm"));
        let src_addr = match src {
            MtpSrc::Target(t) => x.at(t * dm.r),
            MtpSrc::Addr(a) => a,
            MtpSrc::Xm => xm.a,
            MtpSrc::Prev => srcm.a,
        };
        self.g.copy(hb, (ho.emb * 4) as u64, eraw.b, 0, (dm.h * 4) as u64);
        self.g.copy(hb, (ho.rope * 4) as u64, rp.b, 0, (dm.rd * 4) as u64);
        if bdone {
            let brd = self.s("brope_dev");
            self.g.copy(hb, (ho.brope * 4) as u64, brd.b, 0, (dm.rd * 4) as u64);
        }
        self.g.barrier();
        self.rms(eraw.a, &format!("blk.{ml}.nextn.enorm.weight"), en.a, dm.h, dm.h);
        self.rms(src_addr, &format!("blk.{ml}.nextn.hnorm.weight"), hn.a, dm.r, dm.h);
        let h_first = crate::config::mtp_hfirst();
        let hb4 = (dm.h * 4) as u64;
        for s in 0..dm.s {
            let base = (s * 2 * dm.h * 4) as u64;
            let (eo, ho2) = if h_first { (base + hb4, base) } else { (base, base + hb4) };
            self.g.copy(en.b, 0, cat.b, eo, hb4);
            self.g.copy(hn.b, (s * dm.h * 4) as u64, cat.b, ho2, hb4);
        }
        self.g.barrier();
        self.mm(&format!("blk.{ml}.nextn.eh_proj.weight"), cat.a, xm.a, dm.s, 2 * dm.h, true);
        let (a_att, a_ffn) = (self.s("a_att"), self.s("a_ffn"));
        let al = self.hc(&format!("blk.{ml}.hc_attn"), a_att, xm.a, 1);
        self.attention(ml, pos, 1);
        if !want {
            self.g.submit_wait()?;
            return Ok(Vec::new());
        }
        self.write_back_to(xm.a, a_att, al, 1);
        let al = self.hc(&format!("blk.{ml}.hc_ffn"), a_ffn, xm.a, 1);
        let (m, lg, gsh, ush, hm, sg, sh, rt, y) = (self.s("m"), self.s("logits"), self.s("gsh"), self.s("ush"), self.s("hmid"), self.s("sg"), self.s("sh"), self.s("routed"), self.s("y"));
        self.mm(&format!("blk.{ml}.ffn_gate_inp.weight"), m.a, lg.a, 1, 0, false);
        self.mm(&format!("blk.{ml}.ffn_gate_inp_shexp.weight"), m.a, sg.a, 1, 0, false);
        self.mm(&format!("blk.{ml}.ffn_gate_shexp.weight"), m.a, gsh.a, 1, 0, false);
        self.mm(&format!("blk.{ml}.ffn_up_shexp.weight"), m.a, ush.a, 1, 0, true);
        self.ew(gsh.a, ush.a, ush.a, hm.a, dm.ff, 3, 1, 1.0);
        self.mm(&format!("blk.{ml}.ffn_down_shexp.weight"), hm.a, sh.a, 1, 0, true);
        let hout_b = self.hout.1;
        self.g.copy(m.b, 0, hout_b, 0, (dm.h * 4) as u64);
        self.g.copy(lg.b, 0, hout_b, (NB * dm.h * 4) as u64, (dm.ne * 4) as u64);
        self.g.submit_wait()?;
        let (mv, lv) = unsafe {
            let p = self.hout.2 as *const f32;
            (std::slice::from_raw_parts(p, dm.h).to_vec(), std::slice::from_raw_parts(p.add(NB * dm.h), dm.ne).to_vec())
        };
        let (idx, wts) = cpu.route(ml, &lv);
        let routed = cpu.experts_weighted(ml, &mv, &idx, &wts);
        self.put_host(ho.routed, &routed);
        self.g.copy(hb, (ho.routed * 4) as u64, rt.b, 0, (dm.h * 4) as u64);
        self.g.barrier();
        self.ew(rt.a, sg.a, sh.a, y.a, dm.h, 8, dm.h, 1.0);
        self.write_back_to(xm.a, a_ffn, al, 1);
        // Save the widened pre-mixer residual as h_nextn for a chained draft step.
        self.g.copy(xm.b, 0, srcm.b, 0, (dm.r * 4) as u64);
        let (nb, a2, u, out) = (self.s("n"), self.s("a2"), self.s("u"), self.s("out"));
        self.rms(xm.a, &format!("blk.{ml}.nextn.hc_head_norm.weight"), nb.a, dm.r, dm.h);
        let dn = format!("blk.{ml}.nextn.hc_head_down.weight");
        let al = self.w[&dn].rows;
        self.mm(&dn, nb.a, a_att.a, 1, 0, true);
        self.ew(a_att.a, a_att.a, a_att.a, a2.a, al, 0, 1, 1.0 / dm.s as f32);
        self.mm(&format!("blk.{ml}.nextn.hc_head_up.weight"), a2.a, u.a, 1, 0, true);
        let p = Push::new().addr(u.a).addr(nb.a).addr(m.a).u32(dm.h as u32).u32(dm.s as u32).u32(1);
        self.g.dispatch("hc_combine", &p, groups(dm.h, 256));
        self.g.barrier();
        let dv = self.draft_vocab.min(c.vocab);
        let head = &self.w["output.weight"];
        gpu::mv(&mut self.g, head, m.a, out.a, 0, dv, false, 1.0);
        self.g.barrier();
        let off = (NB * (dm.h + dm.ne) * 4) as u64;
        self.g.copy(out.b, 0, hout_b, off, (dv * 4) as u64);
        self.g.submit_wait()?;
        Ok(unsafe { std::slice::from_raw_parts((self.hout.2 as *const f32).add(NB * (dm.h + dm.ne)), dv).to_vec() })
    }


    /// Fill one draft-KV cell from the last target hidden row (hprev).
    pub fn mtp_fill_prev(&mut self, tok: u32, pos: usize) -> Result<(), String> {
        let a = self.s("hprev").a;
        self.mtp_step_src(MtpSrc::Addr(a), tok, pos, false).map(|_| ())
    }

    /// Batched MTP layer-KV fill for prompt tokens (no FFN/output head needed):
    /// `srcs[t]` is the widened target hidden row paired with token t (u64::MAX = zero).
    pub(super) fn mtp_fill_batch_addrs(&mut self, toks: &[u32], pos0: usize, srcs: &[u64]) -> Result<(), String> {
        let n = toks.len();
        if n == 0 || n > 8 || srcs.len() != n {
            return Err(format!("mtp_fill_batch: bad n={n} srcs={}", srcs.len()));
        }
        self.ensure_kv(pos0 + n)?;
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let ho = self.ho;
        let ml = c.n_layer;
        for (t, &tok) in toks.iter().enumerate() {
            let emb = cpu.embed(tok);
            self.put_host(ho.emb + t * dm.h, &emb);
        }
        let half = c.rope_freqs.len();
        let mut rope = vec![0f32; n * dm.rd];
        for t in 0..n {
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((pos0 + t) as f64 * freq).sin_cos();
                rope[t * dm.rd + i] = cs as f32 * c.rope_scale;
                rope[t * dm.rd + half + i] = sn as f32 * c.rope_scale;
            }
        }
        self.put_host(ho.rope, &rope);
        let (b0, b1) = (pos0 / 4, (pos0 + n) / 4);
        let mut brope = vec![0f32; (b1 - b0) * dm.rd];
        for (k, b) in (b0..b1).enumerate() {
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((4 * b) as f64 * freq).sin_cos();
                brope[k * dm.rd + i] = cs as f32;
                brope[k * dm.rd + half + i] = sn as f32;
            }
        }
        self.put_host(ho.brope, &brope);
        let hb = self.hin.1;
        let (eraw, en, hn, cat, xm, rp, brd) = (self.s("eraw"), self.s("en"), self.s("hn"), self.s("cat"), self.s("xm"), self.s("rope"), self.s("brope_dev"));
        self.g.copy(hb, (ho.emb * 4) as u64, eraw.b, 0, (n * dm.h * 4) as u64);
        self.g.copy(hb, (ho.rope * 4) as u64, rp.b, 0, (n * dm.rd * 4) as u64);
        if b1 > b0 {
            self.g.copy(hb, (ho.brope * 4) as u64, brd.b, 0, ((b1 - b0) * dm.rd * 4) as u64);
        }
        self.g.barrier();
        self.g.fill_zero(hn.b, (n * dm.r * 4) as u64);
        self.g.barrier();
        self.rms(eraw.a, &format!("blk.{ml}.nextn.enorm.weight"), en.a, n * dm.h, dm.h);
        for t in 0..n {
            if srcs[t] != u64::MAX {
                self.rms(srcs[t], &format!("blk.{ml}.nextn.hnorm.weight"), hn.at(t * dm.r), dm.r, dm.h);
            }
        }
        let p = Push::new().addr(en.a).addr(hn.a).addr(cat.a).u32(dm.h as u32).u32(dm.s as u32).u32(n as u32);
        self.g.dispatch("mtp_cat", &p, groups(n * dm.s * dm.h, 256));
        self.g.barrier();
        let eh = format!("blk.{ml}.nextn.eh_proj.weight");
        if crate::config::mtp_batch_eh() {
            self.mm(&eh, cat.a, xm.a, n * dm.s, 2 * dm.h, false);
        } else {
            for t in 0..n {
                self.mm(&eh, cat.at(t * 2 * dm.r), xm.at(t * dm.r), dm.s, 2 * dm.h, false);
            }
        }
        self.g.barrier();
        let a_att = self.s("a_att");
        self.hc(&format!("blk.{ml}.hc_attn"), a_att, xm.a, n);
        self.fill_only = true;
        self.attention(ml, pos0, n);
        self.fill_only = false;
        Ok(())
    }

    /// Fill MTP draft KV for a prompt chunk just processed by `forward_batch`.
    /// `last_pipe` selects the split-bank x layout of `forward_pipe`.
    pub fn mtp_fill_chunk(&mut self, toks: &[u32], pos0: usize) -> Result<(), String> {
        if !self.mtp || toks.is_empty() {
            return Ok(());
        }
        let n = toks.len();
        let dm = self.dm;
        let r4 = (dm.r * 4) as u64;
        let pipe = self.last_pipe;
        let na = if pipe { n / 2 } else { n };
        let hprev = self.s("hprev").a;
        let (x1_a, x1_b) = (self.s("x").a, self.s("x").b);
        let (x2_a, x2_b) = if pipe {
            let b = self.bank.as_ref().ok_or("mtp_fill_chunk: no second bank")?;
            (b.sc["x"].a, b.sc["x"].b)
        } else {
            (x1_a, x1_b)
        };
        let mut start = 0usize;
        while start < n {
            let len = (n - start).min(8);
            let mut srcs = Vec::with_capacity(len);
            for u in 0..len {
                let i = start + u;
                if i == 0 {
                    srcs.push(if pos0 == 0 { u64::MAX } else { hprev });
                } else {
                    let prev = i - 1;
                    if pipe && prev >= na {
                        srcs.push(x2_a + (prev - na) as u64 * r4);
                    } else {
                        srcs.push(x1_a + prev as u64 * r4);
                    }
                }
            }
            self.mtp_fill_batch_addrs(&toks[start..start + len], pos0 + start, &srcs)?;
            start += len;
        }
        // Remember the chunk's last hidden row for the next chunk / first decode token.
        let last = n - 1;
        let (sb, so) = if pipe && last >= na {
            (x2_b, (last - na) as u64 * r4)
        } else {
            (x1_b, last as u64 * r4)
        };
        self.g.copy(sb, so, self.s("hprev").b, 0, r4);
        self.g.barrier();
        Ok(())
    }

    pub fn rollback_to_first(&mut self, sess: &mut GSession, before: &GSession, first: u32) -> Result<(), String> {
        self.g.barrier();
        if !self.ck.is_empty() { self.copy_states(1, 0)?; } else {
            let list: Vec<(vk::Buffer, vk::Buffer, u64)> = self.ck.values().map(|(ck, dst, size)| (ck.b, *dst, *size)).collect();
            for (src, dst, size) in list {
                self.g.copy(src, 0, dst, 0, size);
            }
        }
        self.g.submit_wait()?;
        sess.pos = before.pos + 1;
        sess.h2 = before.h1;
        sess.h1 = first;
        Ok(())
    }

    pub(super) fn ck_stride(&self, state: u64) -> u32 {
        self.ck.get(&state).map(|c| (c.2 / 4) as u32).unwrap_or(0)
    }

    pub fn forward_verify_argmax(&mut self, sess: &mut GSession, toks: &[u32]) -> Result<Vec<u32>, String> {
        Ok(self.forward_verify(sess, toks, true)?.iter().map(|v| *v as u32).collect())
    }

    pub fn forward_verify(&mut self, sess: &mut GSession, toks: &[u32], argmax: bool) -> Result<Vec<f32>, String> {
        if toks.len() > 1 + self.ck_cap {
            return Err("too many tokens to verify".into());
        }
        self.ck_t = 0;
        self.ck_n = (toks.len() - 1).max(1) as u32;
        self.want_all = true;
        self.want_argmax = argmax;
        let r = self.forward_batch(sess, toks, true);
        self.ck_t = u32::MAX;
        self.ck_n = 1;
        self.want_all = false;
        self.want_argmax = false;
        r?.ok_or_else(|| "no logits".to_string())
    }

    pub fn verify(&mut self, sess: &mut GSession, toks: &[u32]) -> Result<Rows, String> {
        self.view = self.cpu.cfg.softcap <= 0.0;
        let r = self.forward_verify(sess, toks, false);
        self.view = false;
        Ok(Rows { own: r?, vocab: self.cpu.cfg.vocab, at: unsafe { (self.hout.2 as *const f32).add(NB * (self.dm.h + self.dm.ne)) } })
    }

    pub fn rollback_to(&mut self, sess: &mut GSession, before: &GSession, toks: &[u32], k: usize) -> Result<(), String> {
        self.g.barrier();
        if !self.ck.is_empty() { self.copy_states(1, k as u32)?; } else {
            let list: Vec<(vk::Buffer, vk::Buffer, u64)> = self.ck.values().map(|(ck, dst, size)| (ck.b, *dst, *size)).collect();
            for (src, dst, size) in list {
                self.g.copy(src, size * k as u64, dst, 0, size);
            }
        }
        self.g.barrier();
        sess.pos = before.pos + k + 1;
        let (mut h1, mut h2) = (before.h1, before.h2);
        for &t in &toks[..=k] {
            h2 = h1;
            h1 = t;
        }
        sess.h1 = h1;
        sess.h2 = h2;
        Ok(())
    }

    pub(super) fn ck_of(&self, state: u64) -> u64 {
        self.ck.get(&state).map(|c| c.0.a).unwrap_or(state)
    }

}
