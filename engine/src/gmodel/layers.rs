use super::*;

impl GpuModel {
    pub(super) fn s(&self, name: &str) -> B {
        *self.sc.get(name).unwrap_or_else(|| panic!("no scratch {name}"))
    }

    pub(super) fn put_host(&mut self, at: usize, v: &[f32]) {
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (self.hin.2 as *mut f32).add(at), v.len()) };
    }

    pub(super) fn put_host_u32(&mut self, at: usize, v: &[u32]) {
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (self.hin.2 as *mut u32).add(at), v.len()) };
    }

    pub(super) fn mm(&mut self, name: &str, x: u64, y: u64, n: usize, x_stride: usize, bar: bool) {
        let wt = self.w.get(name).unwrap_or_else(|| panic!("missing GPU weight {name}"));
        let xs = if x_stride == 0 { wt.cols } else { x_stride };
        gpu::mm(&mut self.g, wt, x, y, n, xs);
        if bar {
            self.g.barrier();
        }
    }

    pub(super) fn ew(&mut self, a: u64, b: u64, c: u64, y: u64, n: usize, op: u32, h: usize, alpha: f32) {
        let p = Push::new().addr(a).addr(b).addr(c).addr(y).u32(n as u32).u32(op).u32(h.max(1) as u32).f32(alpha);
        self.g.dispatch("ew", &p, groups(n, 256));
        self.g.barrier();
    }

    pub(super) fn rms(&mut self, x: u64, w: &str, y: u64, total: usize, group: usize) {
        let wt = self.w.get(w).unwrap_or_else(|| panic!("missing {w}"));
        let wlen = (wt.rows * wt.cols) as u32;
        let p = Push::new().addr(x).addr(wt.qs).addr(y).u32(group as u32).u32(wlen).f32(self.cpu.cfg.eps);
        self.g.dispatch("rmsnorm", &p, (total / group) as u32);
        self.g.barrier();
    }

    pub(super) fn plain(&self) -> bool {
        self.cpu.cfg.hc <= 1 && !self.w.contains_key("output_hc_norm.weight")
    }

    pub(super) fn hc(&mut self, prefix: &str, a: B, x: u64, n: usize) -> usize {
        let dm = self.dm;
        if self.plain() {
            let norm = if prefix.ends_with("hc_attn") { prefix.replace("hc_attn", "attn_norm.weight") } else { let pa = prefix.replace("hc_ffn", "post_attention_norm.weight"); if self.w.contains_key(&pa) { pa } else { prefix.replace("hc_ffn", "ffn_norm.weight") } };
            let m = self.s("m");
            self.rms(x, &norm, m.a, n * dm.h, dm.h);
            let _ = a;
            return 0;
        }
        let (nb, a2, u, m) = (self.s("n"), self.s("a2"), self.s("u"), self.s("m"));
        self.rms(x, &format!("{prefix}_norm.weight"), nb.a, n * dm.r, dm.h);
        let fused = format!("{prefix}_down_inject.weight");
        let down = if self.w.contains_key(&fused) { fused } else { format!("{prefix}_down.weight") };
        let al = self.w[&down].rows;
        self.mm(&down, nb.a, a.a, n, 0, true);
        self.ew(a.a, a.a, a.a, a2.a, n * al, 0, 1, 1.0 / dm.s as f32);
        self.mm(&format!("{prefix}_up.weight"), a2.a, u.a, n, al, true);
        let p = Push::new().addr(u.a).addr(nb.a).addr(m.a).u32(dm.h as u32).u32(dm.s as u32).u32(n as u32);
        self.g.dispatch("hc_combine", &p, groups(n * dm.h, 256));
        self.g.barrier();
        al
    }

    pub(super) fn write_back(&mut self, a: B, al: usize, n: usize) {
        let x = self.s("x").a;
        self.write_back_to(x, a, al, n);
    }

    pub(super) fn write_back_to(&mut self, x: u64, a: B, al: usize, n: usize) {
        let dm = self.dm;
        let y = self.s("y");
        if self.plain() {
            self.ew(y.a, y.a, y.a, x, n * dm.h, 4, 1, 1.0);
            return;
        }
        let p = Push::new().addr(x).addr(a.a).addr(y.a).u32(dm.h as u32).u32(dm.s as u32).u32(dm.rank as u32).f32(dm.s as f32).u32(n as u32).u32(al as u32);
        self.g.dispatch("hc_write", &p, groups(n * dm.r, 256));
        self.g.barrier();
    }

    pub(super) fn deltanet(&mut self, l: usize, n: usize) {
        let dm = self.dm;
        let eps = self.cpu.cfg.eps;
        let conv_k = self.cpu.cfg.conv_k;
        let (m, qkvz, ba, mixed, o, y2, y) = (self.s("m"), self.s("qkvz"), self.s("ba"), self.s("mixed"), self.s("o"), self.s("y2"), self.s("y"));
        self.mm(&format!("blk.{l}.attn_qkv_gate.weight"), m.a, qkvz.a, n, 0, false);
        self.mm(&format!("blk.{l}.ssm_beta_alpha.weight"), m.a, ba.a, n, 0, true);
        let cw = self.w[&format!("blk.{l}.ssm_conv1d.weight")].qs;
        let cs = self.conv[l].unwrap();
        let ckc = self.ck_of(cs.a);
        let p = Push::new().addr(cw).addr(cs.a).addr(qkvz.a).addr(mixed.a).u32(dm.ch as u32).u32(conv_k as u32).u32(n as u32).u32(dm.qkvz as u32).u32(dm.ch as u32).addr(ckc).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(cs.a)).u32(1);
        self.g.dispatch("conv_silu", &p, groups(dm.ch, 256));
        self.g.barrier();
        let p = Push::new().addr(mixed.a).u32(dm.d as u32).u32(dm.kh as u32).f32(1.0 / (dm.d as f32).sqrt()).u32((2 * dm.kh) as u32).u32(dm.ch as u32);
        self.g.dispatch("l2norm_heads", &p, (n * 2 * dm.kh) as u32);
        self.g.barrier();
        let ss = self.ssm[l].unwrap();
        let a_neg = self.w[&format!("blk.{l}.ssm_a")].qs;
        let dt = self.w[&format!("blk.{l}.ssm_dt.bias")].qs;
        let p = Push::new()
            .addr(ss.a)
            .addr(mixed.a)
            .addr(ba.a)
            .addr(a_neg)
            .addr(dt)
            .addr(o.a)
            .u32(dm.d as u32)
            .u32(dm.kh as u32)
            .u32(dm.vh as u32)
            .u32(n as u32)
            .u32(dm.ch as u32)
            .u32((2 * dm.vh) as u32)
            .u32((dm.vh * dm.d) as u32)
            .addr(self.ck_of(ss.a))
            .u32(self.ck_t)
            .u32(self.ck_n)
            .u32(self.ck_stride(ss.a));
        self.g.dispatch("gdn_step", &p, (dm.vh * dm.d / 32) as u32);
        self.g.barrier();
        let nw = self.w[&format!("blk.{l}.ssm_norm.weight")].qs;
        let p = Push::new().addr(o.a).addr(nw).addr(qkvz.at(dm.ch)).addr(y2.a).u32(dm.d as u32).f32(eps).u32(dm.vh as u32).u32((dm.vh * dm.d) as u32).u32(dm.qkvz as u32).u32(self.cpu.cfg.gate_silu as u32);
        self.g.dispatch("gated_norm", &p, (n * dm.vh) as u32);
        self.g.barrier();
        self.mm(&format!("blk.{l}.ssm_out.weight"), y2.a, y.a, n, 0, true);
    }

    pub(super) fn shortconv(&mut self, l: usize, n: usize) {
        let dm = self.dm;
        let (m, bcx, bx, cv, y) = (self.s("m"), self.s("bcx"), self.s("bx"), self.s("cv"), self.s("y"));
        self.mm(&format!("blk.{l}.shortconv.in_proj.weight"), m.a, bcx.a, n, 0, true);
        self.ew(bcx.a, bcx.a, bcx.a, bx.a, n * dm.h, 11, dm.h, 1.0);
        let cwt = self.w[&format!("blk.{l}.shortconv.conv.weight")];
        let cs = self.conv[l].unwrap();
        let ckc = self.ck_of(cs.a);
        let p = Push::new().addr(cwt.qs).addr(cs.a).addr(bx.a).addr(cv.a).u32(dm.h as u32).u32(cwt.cols as u32).u32(n as u32).u32(dm.h as u32).u32(dm.h as u32).addr(ckc).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(cs.a)).u32(0);
        self.g.dispatch("conv_silu", &p, groups(dm.h, 256));
        self.g.barrier();
        self.ew(bcx.a, cv.a, cv.a, cv.a, n * dm.h, 12, dm.h, 1.0);
        self.mm(&format!("blk.{l}.shortconv.out_proj.weight"), cv.a, y.a, n, 0, true);
    }

    pub(super) fn headmv(&mut self, name: &str, x: u64, y: u64, n: usize, nh: usize, x_tok: usize, x_head: usize, x_off: usize, y_tok: usize, y_head: usize, y_off: usize) {
        let wt = self.w[name];
        let rph = wt.rows / nh;
        let p = Push::new()
            .addr(wt.qs)
            .addr(wt.sc)
            .addr(x)
            .addr(y)
            .u32(wt.cols as u32)
            .u32(rph as u32)
            .u32(nh as u32)
            .u32(x_tok as u32)
            .u32(x_head as u32)
            .u32(x_off as u32)
            .u32(y_tok as u32)
            .u32(y_head as u32)
            .u32(y_off as u32);
        self.g.dispatch("headmv", &p, (n * nh * rph.div_ceil(64)) as u32);
        self.g.barrier();
    }

    pub(super) fn mla(&mut self, l: usize, pos0: usize, n: usize) {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let (kvr, nope, vd) = c.mla.unwrap();
        let (rd, nh) = (c.rope_dims, c.n_head);
        let qh = nope + rd;
        let row = kvr + rd;
        let (m, qa, qb, kva, qm, mctx, mo, rope, y) = (self.s("m"), self.s("qa"), self.s("qb"), self.s("kva"), self.s("qm"), self.s("mctx"), self.s("mo"), self.s("rope"), self.s("y"));
        let ql = self.w[&format!("blk.{l}.attn_q_a.weight")].rows;
        self.mm(&format!("blk.{l}.attn_q_a.weight"), m.a, qa.a, n, 0, false);
        self.mm(&format!("blk.{l}.attn_kv_a_mqa.weight"), m.a, kva.a, n, 0, true);
        self.rms(qa.a, &format!("blk.{l}.attn_q_a_norm.weight"), qa.a, n * ql, ql);
        self.mm(&format!("blk.{l}.attn_q_b.weight"), qa.a, qb.a, n, 0, true);
        let cache = self.mla_cache[l].unwrap();
        let nw = self.w[&format!("blk.{l}.attn_kv_a_norm.weight")].qs;
        let p = Push::new().addr(kva.a).addr(nw).addr(rope.a).addr(cache.a).addr(qb.a).addr(qm.a).u32(kvr as u32).u32(rd as u32).u32(pos0 as u32).u32(nh as u32).u32(qh as u32).u32(nope as u32).f32(c.eps);
        self.g.dispatch("mla_prep", &p, n as u32);
        self.g.barrier();
        self.headmv(&format!("blk.{l}.attn_k_b.weight"), qb.a, qm.a, n, nh, nh * qh, qh, 0, nh * row, row, 0);
        let p = Push::new().addr(qm.a).addr(cache.a).addr(mctx.a).u32(kvr as u32).u32(rd as u32).u32(pos0 as u32).u32(nh as u32).f32(1.0 / (qh as f32).sqrt());
        self.g.dispatch("attn_mla", &p, (n * nh) as u32);
        self.g.barrier();
        self.headmv(&format!("blk.{l}.attn_v_b.weight"), mctx.a, mo.a, n, nh, nh * kvr, kvr, 0, nh * vd, vd, 0);
        self.mm(&format!("blk.{l}.attn_output.weight"), mo.a, y.a, n, 0, true);
    }

    pub(super) fn act_mode(&self) -> u32 {
        if self.cpu.cfg.oai { 1 } else if self.cpu.cfg.gemma { 2 } else { 0 }
    }

    pub(super) fn ffn_back(&mut self, l: usize, al: usize, n: usize) {
        let a_ffn = self.s("a_ffn");
        if !self.cpu.cfg.gemma {
            self.write_back(a_ffn, al, n);
            return;
        }
        let h = self.dm.h;
        let (y, sh, x) = (self.s("y"), self.s("sh"), self.s("x"));
        self.rms(y.a, &format!("blk.{l}.post_ffw_norm_2.weight"), y.a, n * h, h);
        self.ew(sh.a, sh.a, sh.a, y.a, n * h, 4, 1, 1.0);
        self.rms(y.a, &format!("blk.{l}.post_ffw_norm.weight"), y.a, n * h, h);
        self.write_back(a_ffn, al, n);
        let s = self.lscale[l];
        if s != 1.0 {
            self.ew(x.a, x.a, x.a, x.a, n * h, 15, 1, s);
        }
    }

    pub(super) fn dense_ffn(&mut self, l: usize, n: usize) {
        let (m, dg, du, dmid, sh) = (self.s("m"), self.s("dg"), self.s("du"), self.s("dmid"), self.s("sh"));
        let dff = self.w[&format!("blk.{l}.ffn_gate.weight")].rows;
        self.mm(&format!("blk.{l}.ffn_gate.weight"), m.a, dg.a, n, 0, false);
        self.mm(&format!("blk.{l}.ffn_up.weight"), m.a, du.a, n, 0, true);
        self.ew(dg.a, du.a, du.a, dmid.a, n * dff, if self.cpu.cfg.gemma { 16 } else { 3 }, 1, 1.0);
        self.mm(&format!("blk.{l}.ffn_down.weight"), dmid.a, sh.a, n, 0, true);
    }

    pub(super) fn dense_out(&mut self, n: usize) {
        let (sh, y) = (self.s("sh"), self.s("y"));
        self.ew(sh.a, sh.a, sh.a, y.a, n * self.dm.h, 6, 1, 1.0);
    }

    // Split count for the 3-pass radix top-k; hist holds 64 rows of 4096 u32 (m_n * p <= 64).

    pub(super) fn attention(&mut self, l: usize, pos0: usize, n: usize) {
        let mut dm = self.dm;
        let eps = self.cpu.cfg.eps;
        let gemma = self.cpu.cfg.gemma;
        let (m, qg, kq, vq, q, gate, rope, sel, o, y) = (self.s("m"), self.s("qg"), self.s("kq"), self.s("vq"), self.s("q"), self.s("gate"), self.s("rope"), self.s("sel"), self.s("y2"), self.s("y"));
        let mut rope_a = rope.a;
        if gemma {
            dm.hd = self.cpu.cfg.head_dims[l];
            dm.nkv = self.cpu.cfg.kv_heads[l].max(1);
            let g = self.cpu.cfg.rope_freqs.len();
            if self.cpu.cfg.swa[l] && !self.cpu.cfg.rope_freqs_swa.is_empty() {
                dm.rd = 2 * self.cpu.cfg.rope_freqs_swa.len();
                rope_a = rope.a + (2 * g * 4) as u64;
            } else {
                dm.rd = 2 * g;
            }
        }
        let scale = if gemma { 1.0 } else { 1.0 / (dm.hd as f32).sqrt() };
        let has_v = self.w.contains_key(&format!("blk.{l}.attn_v.weight"));
        let vsrc = if has_v { vq.a } else { kq.a };
        self.mm(&format!("blk.{l}.attn_q.weight"), m.a, qg.a, n, 0, false);
        self.mm(&format!("blk.{l}.attn_k.weight"), m.a, kq.a, n, 0, false);
        let sparse = (pos0 + n - 1) / 4 > NSEL;
        if let Some((ih, ihd)) = self.idx {
            let (iq, ik) = (self.s("iq"), self.s("ik"));
            let iq8 = self.s("iq8");
            self.mm(&format!("blk.{l}.indexer.k_proj.weight"), m.a, ik.a, n, 0, false);
            if sparse && !self.fill_only {
                self.mm(&format!("blk.{l}.indexer.q_proj.weight"), m.a, iq.a, n, 0, false);
            }
            self.mm(&format!("blk.{l}.attn_v.weight"), m.a, vq.a, n, 0, true);
            let (pooled, part, kb) = (self.s("pooled"), self.ikpart[l].unwrap(), self.kblk[l].unwrap());
            let p = Push::new().addr(ik.a).addr(part.a).addr(pooled.a).u32(pos0 as u32).u32(n as u32).u32(ihd as u32).addr(self.ck_of(part.a)).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(part.a));
            self.g.dispatch("idx_pool", &p, 1);
            self.g.barrier();
            let (b0, b1) = (pos0 / 4, (pos0 + n) / 4);
            if b1 > b0 {
                let knw = self.w[&format!("blk.{l}.indexer.k_norm.weight")].qs;
                let br = self.s("brope_dev");
                let (blkver_a, ver_on, klid) = if self.kv_cache {
                    let lid = self.kvc_lid.get(l).copied().unwrap_or(u32::MAX);
                    if lid != u32::MAX {
                        (self.kvc_blkver.map(|b| b.a).unwrap_or(kb.a), 1u32, lid)
                    } else {
                        (kb.a, 0u32, 0u32)
                    }
                } else {
                    (kb.a, 0u32, 0u32)
                };
                let p = Push::new().addr(pooled.a).addr(knw).addr(br.a).addr(kb.a).addr(blkver_a).u32(b0 as u32).u32(ihd as u32).u32(dm.rd as u32).f32(eps).u32(ver_on).u32(klid).u32(self.idx_nblk as u32);
                let blk_pipe = if self.kblk_soa {
                    if self.kblk_q8 { "idx_blk_q8_soa" } else { "idx_blk_soa" }
                } else if self.kblk_q8 {
                    "idx_blk_q8"
                } else {
                    "idx_blk"
                };
                self.g.dispatch(blk_pipe, &p, (b1 - b0) as u32);
            }
            if sparse && !self.fill_only {
                let qnw = self.w[&format!("blk.{l}.indexer.q_norm.weight")].qs;
                let iq8_stride = ih * (ihd / 4 + ihd / 32);
                let p = Push::new().addr(iq.a).addr(qnw).addr(rope.a).u32(ihd as u32).u32(ih as u32).u32((ih * ihd) as u32).u32(dm.rd as u32).f32(eps).addr(iq8.a);
                self.g.dispatch(if self.idx_dp4a { "idx_prep_dp" } else { "idx_prep" }, &p, (n * ih) as u32);
                self.g.barrier();
                let isc = self.s("isc");
                let stride = self.idx_nblk;
                let sp = if self.kblk_soa {
                    if self.idx_dp4a {
                        ("idx_score_q8dp_soa", "idx_score2_q8dp_soa", "idx_score4_q8dp_soa", "idx_score8_q8dp_soa")
                    } else if self.kblk_q8 {
                        ("idx_score_q8_soa", "idx_score2_q8_soa", "idx_score4_q8_soa", "idx_score8_q8_soa")
                    } else {
                        ("idx_score_soa", "idx_score2_soa", "idx_score4_soa", "idx_score8_soa")
                    }
                } else if self.idx_dp4a {
                    ("idx_score_q8dp", "idx_score2_q8dp", "idx_score4_q8dp", "idx_score8_q8dp")
                } else if self.kblk_q8 {
                    ("idx_score_q8", "idx_score2_q8", "idx_score4_q8", "idx_score8_q8")
                } else {
                    ("idx_score", "idx_score2", "idx_score4", "idx_score8")
                };
                let mut t0 = 0;
                while t0 < n {
                    let m_n = (n - t0).min(NBI);
                    let max_cb = (pos0 + t0 + m_n - 1) / 4;
                    let p = Push::new().addr(iq.at(t0 * ih * ihd)).addr(kb.a).addr(isc.a).u32((pos0 + t0) as u32).u32(NSEL as u32).u32(stride as u32).u32(ih as u32).u32(ihd as u32).u32((ih * ihd) as u32).u32(m_n as u32).addr(iq8.at(t0 * iq8_stride));
                    let gx = groups(max_cb, 256);
                    if m_n == 1 {
                        self.g.dispatch2(sp.0, &p, gx, 1);
                    } else {
                        let (pipe, tok) = if m_n <= 2 { (sp.1, 2) } else if m_n <= 4 { (sp.2, 4) } else { (sp.3, 8) };
                        self.g.dispatch2(pipe, &p, gx, ((m_n + tok - 1) / tok) as u32);
                    }
                    self.g.barrier();
                    let nb = self.idx_nblk;
                    self.idx_topk_run(isc.a, sel.at(t0 * NSEL), pos0 + t0, m_n, stride, nb);
                    t0 += m_n;
                }
            }
            if !sparse {
                self.g.barrier();
            }
        } else if has_v {
            self.mm(&format!("blk.{l}.attn_v.weight"), m.a, vq.a, n, 0, true);
        } else {
            self.g.barrier();
        }
        for (bn, buf, len) in [("attn_q.bias", qg, self.w[&format!("blk.{l}.attn_q.weight")].rows), ("attn_k.bias", kq, dm.nkv * dm.hd), ("attn_v.bias", vq, dm.nkv * dm.hd)] {
            if let Some(b) = self.w.get(&format!("blk.{l}.{bn}")).map(|w| w.qs) {
                self.ew(buf.a, b, b, buf.a, n * len, 13, len, 1.0);
            }
        }
        let (kc, vc) = (self.kc[l].unwrap(), self.vc[l].unwrap());
        let donorm = self.w.contains_key(&format!("blk.{l}.attn_q_norm.weight"));
        let qn = self.w.get(&format!("blk.{l}.attn_q_norm.weight")).map(|w| w.qs).unwrap_or(qg.a);
        let kn = self.w.get(&format!("blk.{l}.attn_k_norm.weight")).map(|w| w.qs).unwrap_or(kq.a);
        let win = if self.cpu.cfg.swa.get(l).copied().unwrap_or(false) { self.cpu.cfg.window } else { 0 };
        let sinks = self.w.get(&format!("blk.{l}.attn_sinks.weight")).map(|w| w.qs);
        let p = Push::new()
            .addr(qg.a)
            .addr(kq.a)
            .addr(vsrc)
            .addr(q.a)
            .addr(gate.a)
            .addr(kc.a)
            .addr(vc.a)
            .addr(qn)
            .addr(kn)
            .addr(rope_a)
            .u32(pos0 as u32)
            .u32(dm.nh as u32)
            .u32(dm.nkv as u32)
            .u32(dm.hd as u32)
            .u32(dm.rd as u32)
            .f32(eps)
            .u32(self.kv_pt as u32)
            .u32(self.kv_q8 as u32)
            .u32((self.w[&format!("blk.{l}.attn_q.weight")].rows == 2 * dm.nh * dm.hd) as u32)
            .u32(donorm as u32)
            .u32(gemma as u32)
            .u32(self.dm.rd as u32);
        self.g.dispatch("qk_rope", &p, (n * (dm.nh + dm.nkv)) as u32);
        self.g.barrier();
        if self.fill_only {
            return;
        }
        let nsel = if self.idx.is_some() { NSEL } else { (u32::MAX / 8) as usize };
        let p = Push::new()
            .addr(q.a)
            .addr(gate.a)
            .addr(kc.a)
            .addr(vc.a)
            .addr(sel.a)
            .addr(o.a)
            .u32((pos0 + 1) as u32)
            .u32(dm.nkv as u32)
            .u32(dm.hd as u32)
            .u32((dm.nh / dm.nkv) as u32)
            .u32(nsel as u32)
            .f32(scale)
            .u32(dm.nh as u32)
            .u32(self.kv_pt as u32)
            .u32(self.kv_q8 as u32)
            .u32(win as u32)
            .addr(sinks.unwrap_or(q.a))
            .u32(sinks.is_some() as u32);
        if self.kv_host {
            self.host_attn(l, kc.a, vc.a, pos0, n, win, scale, sinks);
        } else if n == 1 {
            let part = self.s("part");
            let t_len = pos0 + 1;
            let sparse1 = pos0 / 4 > nsel;
            let mut nk = if sparse1 { nsel * 4 + (pos0 % 4) + 1 } else { t_len };
            let wk0 = if !sparse1 && win > 0 && t_len > win { t_len - win } else { 0 };
            nk -= wk0;
            let ns = nk.div_ceil(ATTN_SPLIT);
            let p = Push::new()
                .addr(q.a)
                .addr(kc.a)
                .addr(vc.a)
                .addr(part.a)
                .addr(sel.a)
                .u32(t_len as u32)
                .u32(dm.nkv as u32)
                .u32(dm.hd as u32)
                .u32((dm.nh / dm.nkv) as u32)
                .u32(ATTN_SPLIT as u32)
                .f32(scale)
                .u32(nsel as u32)
                .u32(self.kv_pt as u32)
                .u32(self.kv_q8 as u32)
                .u32(wk0 as u32);
            self.g.dispatch2("attn_dec", &p, dm.nh as u32, ns as u32);
            self.g.barrier();
            let p = Push::new().addr(part.a).addr(gate.a).addr(o.a).u32(dm.hd as u32).u32(ns as u32).addr(sinks.unwrap_or(part.a)).u32(sinks.is_some() as u32).u32(0).u32(0);
            self.g.dispatch("attn_comb", &p, dm.nh as u32);
        } else if self.split && n <= ZT && sinks.is_none() {
            self.split_attn(kc.a, vc.a, pos0, n, win, scale);
        } else if dm.nh / dm.nkv <= 8 && dm.hd <= 512 && !crate::config::old_attn() {
            self.g.dispatch("attn_gqa", &p, (n * dm.nkv) as u32);
        } else {
            self.g.dispatch("attn", &p, (n * dm.nh) as u32);
        }
        self.g.barrier();
        self.mm(&format!("blk.{l}.attn_output.weight"), o.a, y.a, n, 0, true);
        if let Some(b) = self.w.get(&format!("blk.{l}.attn_output.bias")).map(|w| w.qs) {
            self.ew(y.a, b, b, y.a, n * dm.h, 13, dm.h, 1.0);
        }
    }

    pub(super) fn ple(&mut self, l: usize, n: usize) {
        let dm = self.dm;
        let taps = self.cpu.cfg.conv_k;
        let (e, kp, kn, vp, qn, gp, gn, x) = (self.s("e"), self.s("kp"), self.s("kn"), self.s("vp"), self.s("qn"), self.s("gp"), self.s("gn"), self.s("x"));
        self.mm(&format!("blk.{l}.ple_key.weight"), e.a, kp.a, n, 0, false);
        self.mm(&format!("blk.{l}.ple_value.weight"), e.a, vp.a, n, 0, true);
        self.rms(kp.a, &format!("blk.{l}.ple_norm_key.weight"), kn.a, n * dm.r, dm.h);
        self.rms(x.a, &format!("blk.{l}.ple_norm_query.weight"), qn.a, n * dm.r, dm.h);
        let p = Push::new().addr(kn.a).addr(qn.a).addr(vp.a).addr(gp.a).u32(dm.h as u32).u32(dm.s as u32);
        self.g.dispatch("ple_gate", &p, (n * dm.s) as u32);
        self.g.barrier();
        self.rms(gp.a, &format!("blk.{l}.ple_norm_conv.weight"), gn.a, n * dm.r, dm.h);
        let cw = self.w[&format!("blk.{l}.ple_conv1d.weight")].qs;
        let p = Push::new().addr(gn.a).addr(self.ple_hist.a).addr(cw).addr(gp.a).addr(x.a).u32(dm.r as u32).u32(taps as u32).u32(3).u32(n as u32).addr(self.ck_of(self.ple_hist.a)).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(self.ple_hist.a));
        self.g.dispatch("ple_conv", &p, groups(dm.r, 256));
        self.g.barrier();
    }


    pub fn forward_batch(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let t0 = Instant::now();
        if self.kv_cache {
            let (step, reset_lru) = kvc_step_next(self.kvc_step);
            self.kvc_step = step;
            if reset_lru {
                // Cannot wrap the packed epoch: small new steps would sort older than
                // resident timestamps. Zero only the lru array (tag/ver/pin and pin
                // dedup untouched) so all existing ways read as oldest in the new epoch.
                let meta = self.kvc_meta.expect("kvc meta");
                let zeros = vec![0u32; self.kvc_p];
                self.g.update_u32(meta.b, (2 * self.kvc_p) as u64 * 4, &zeros);
                self.g.barrier();
            }
        }
        let r = self.forward_inner(sess, toks, want_logits);
        self.t_fwd += t0.elapsed().as_secs_f64();
        r
    }

    pub(super) fn forward_inner(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let n = toks.len();
        let cap = if self.bank.is_some() { 2 * NB } else { NB };
        if n == 0 || n > cap {
            return Err(format!("batch of {n} tokens is out of range"));
        }
        let pos0 = sess.pos;
        let lim = self.max_t.min((self.idx_nblk - 1) * 4);
        if pos0 + n > lim {
            return Err(format!("context limit of {} tokens reached", lim));
        }
        self.ensure_kv(pos0 + n)?;
        if n > NB || (n >= PIPE_MIN && self.bank.is_some() && !crate::config::no_pipe()) {
            return self.forward_pipe(sess, toks, want_logits);
        }
        let defer = n == 1 && self.zs_live() && self.cpu.cfg.ple_layer.is_some() && self.may_defer() && !crate::config::no_defer();
        self.last_pipe = false;
        self.prologue_ex(toks, pos0, sess.h1, sess.h2, defer);
        self.defer_ple = defer;
        self.ple_req = (toks[0], sess.h1, sess.h2);
        let x = self.s("x");
        self.forward_layers(sess, toks, want_logits, x)
    }

    pub(super) fn prologue(&mut self, toks: &[u32], pos0: usize, h1: u32, h2: u32) {
        self.prologue_ex(toks, pos0, h1, h2, false);
    }

    pub(super) fn prologue_ex(&mut self, toks: &[u32], pos0: usize, h1: u32, h2: u32, defer_ple: bool) {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let ho = self.ho;
        let n = toks.len();
        let th = Instant::now();
        cpu.prefetch_embed(toks);
        for (t, &tok) in toks.iter().enumerate() {
            let emb = cpu.embed(tok);
            for k in 0..dm.s {
                self.put_host(ho.emb + t * dm.r + k * dm.h, &emb);
            }
        }
        let half = c.rope_freqs.len();
        let hs = c.rope_freqs_swa.len();
        let mut rope = vec![0f32; n * dm.rd];
        for t in 0..n {
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((pos0 + t) as f64 * freq).sin_cos();
                rope[t * dm.rd + i] = cs as f32 * c.rope_scale;
                rope[t * dm.rd + half + i] = sn as f32 * c.rope_scale;
            }
            for i in 0..hs {
                let (sn, cs) = ((pos0 + t) as f64 * c.rope_freqs_swa[i]).sin_cos();
                rope[t * dm.rd + 2 * half + i] = cs as f32;
                rope[t * dm.rd + 2 * half + hs + i] = sn as f32;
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
        if c.ple_layer.is_some() && !defer_ple {
            let e = cpu.ple_embed_batch(toks, h1, h2);
            self.put_host(ho.e, &e);
        }
        self.t_host += th.elapsed().as_secs_f64();
        let hb = self.hin.1;
        let (x, rp, eb) = (self.s("x"), self.s("rope"), self.s("e"));
        self.g.copy(hb, (ho.emb * 4) as u64, x.b, 0, (n * dm.r * 4) as u64);
        self.g.copy(hb, (ho.rope * 4) as u64, rp.b, 0, (n * dm.rd * 4) as u64);
        if b1 > b0 {
            let brd = self.s("brope_dev");
            self.g.copy(hb, (ho.brope * 4) as u64, brd.b, 0, ((b1 - b0) * dm.rd * 4) as u64);
        }
        if c.ple_layer.is_some() && !defer_ple {
            self.g.copy(hb, (ho.e * 4) as u64, eb.b, 0, (n * dm.pe * 4) as u64);
        }
        self.g.barrier();
    }

    pub(super) fn sg_fusable(&self, l: usize) -> bool {
        if !self.w.contains_key(&format!("blk.{l}.ffn_gate_shexp.weight")) {
            return true;
        }
        match self.w.get(&format!("blk.{l}.ffn_gate_inp_shexp.weight")) {
            Some(w) => w.kind == "mv_f32" && w.rows == 1,
            None => true,
        }
    }

    pub(super) fn layer_pre(&mut self, l: usize, pos0: usize, n: usize, fuse_sg: bool) -> usize {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let x = self.s("x");
        let (a_att, a_ffn) = (self.s("a_att"), self.s("a_ffn"));
        if Some(l) == c.ple_layer {
            if self.defer_ple {
                let z = self.zs.as_ref().unwrap();
                let off = (c.n_layer * ZT * z.stride * 4) as u64;
                let (mail_a, mail_b, seq) = (z.mail.0 + off, z.mail.1, z.seq);
                let p = Push::new().addr(mail_a).u32(seq).u32(z.iters).addr(z.mail.0 + (ZS_DOOM * 4) as u64).u32(z.total);
                self.g.dispatch("waitf", &p, 1);
                self.g.barrier();
                let eb = self.s("e");
                self.g.copy(mail_b, off + 256, eb.b, 0, (n * dm.pe * 4) as u64);
                self.g.barrier();
            }
            self.ple(l, n);
        }
        self.tap(l, n, false);
        let al = self.hc(&format!("blk.{l}.hc_attn"), a_att, x.a, n);
        self.tap(l, n, true);
        if c.mla.is_some() {
            self.mla(l, pos0, n);
        } else if c.shortconv[l] {
            self.shortconv(l, n);
        } else if c.full_attn[l] {
            self.attention(l, pos0, n);
        } else {
            self.deltanet(l, n);
        }
        if c.gemma {
            let y = self.s("y");
            self.rms(y.a, &format!("blk.{l}.post_attention_norm.weight"), y.a, n * dm.h, dm.h);
            self.write_back(a_att, al, n);
            let (m, lg, sg) = (self.s("m"), self.s("logits"), self.s("sg"));
            self.rms(x.a, &format!("blk.{l}.ffn_norm.weight"), m.a, n * dm.h, dm.h);
            self.dense_ffn(l, n);
            let sh = self.s("sh");
            self.rms(sh.a, &format!("blk.{l}.post_ffw_norm_1.weight"), sh.a, n * dm.h, dm.h);
            self.rms(x.a, &format!("blk.{l}.router_norm"), m.a, n * dm.h, dm.h);
            self.mm(&format!("blk.{l}.ffn_gate_inp.weight"), m.a, lg.a, n, 0, true);
            self.ew(sg.a, sg.a, sg.a, sg.a, n, 14, 1, -30.0);
            self.rms(x.a, &format!("blk.{l}.pre_ffw_norm_2.weight"), m.a, n * dm.h, dm.h);
            return al;
        }
        self.write_back(a_att, al, n);
        let al = self.hc(&format!("blk.{l}.hc_ffn"), a_ffn, x.a, n);
        if self.dense[l] {
            self.dense_ffn(l, n);
            return al;
        }
        let (m, lg, gsh, ush, hm, sg, sh) = (self.s("m"), self.s("logits"), self.s("gsh"), self.s("ush"), self.s("hmid"), self.s("sg"), self.s("sh"));
        if !self.w.contains_key(&format!("blk.{l}.ffn_gate_shexp.weight")) {
            self.mm(&format!("blk.{l}.ffn_gate_inp.weight"), m.a, lg.a, n, 0, true);
            self.ew(sh.a, sh.a, sh.a, sh.a, n * dm.h, 10, 1, 0.0);
            if !fuse_sg {
                self.ew(sg.a, sg.a, sg.a, sg.a, n, 10, 1, 0.0);
            }
            let _ = (gsh, ush, hm);
            return al;
        }
        self.mm(&format!("blk.{l}.ffn_gate_inp.weight"), m.a, lg.a, n, 0, false);
        if !fuse_sg {
            if self.w.contains_key(&format!("blk.{l}.ffn_gate_inp_shexp.weight")) {
                self.mm(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), m.a, sg.a, n, 0, false);
            } else {
                self.ew(sg.a, sg.a, sg.a, sg.a, n, 14, 1, 30.0);
            }
        }
        self.mm(&format!("blk.{l}.ffn_gate_shexp.weight"), m.a, gsh.a, n, 0, false);
        self.mm(&format!("blk.{l}.ffn_up_shexp.weight"), m.a, ush.a, n, 0, true);
        self.ew(gsh.a, ush.a, ush.a, hm.a, n * dm.ff, 3, 1, 1.0);
        self.mm(&format!("blk.{l}.ffn_down_shexp.weight"), hm.a, sh.a, n, 0, true);
        al
    }

    pub(super) fn layer_readout(&mut self, n: usize) {
        let dm = self.dm;
        let (m, lg) = (self.s("m"), self.s("logits"));
        self.g.copy2(m.a, lg.a, self.hout.0, (NB * dm.h) as u32, (n * dm.h) as u32, (n * dm.ne) as u32);
    }

    pub(super) fn read_hout_into(&mut self, n: usize) {
        let dm = self.dm;
        unsafe {
            let p = self.hout.2 as *const f32;
            let nm = n * dm.h;
            let nl = n * dm.ne;
            if self.hout_mv.capacity() < nm {
                self.hout_mv.reserve(nm);
            }
            self.hout_mv.set_len(nm);
            std::ptr::copy_nonoverlapping(p, self.hout_mv.as_mut_ptr(), nm);
            if self.hout_lv.capacity() < nl {
                self.hout_lv.reserve(nl);
            }
            self.hout_lv.set_len(nl);
            std::ptr::copy_nonoverlapping(p.add(NB * dm.h), self.hout_lv.as_mut_ptr(), nl);
        }
    }

    pub(super) fn moe_from_hout(&mut self, l: usize, n: usize) -> Result<(), String> {
        let mv = std::mem::take(&mut self.hout_mv);
        let lv = std::mem::take(&mut self.hout_lv);
        let r = if n == 1 {
            self.moe_single(l, &mv, &lv)
        } else {
            self.moe_batch(l, n, &mv, &lv)
        };
        self.hout_mv = mv;
        self.hout_lv = lv;
        r
    }

    pub(super) fn swap_bank(&mut self) {
        if let Some(b) = self.bank.as_mut() {
            std::mem::swap(&mut self.sc, &mut b.sc);
            std::mem::swap(&mut self.hin, &mut b.hin);
            std::mem::swap(&mut self.hout, &mut b.hout);
            if b.stream.is_some() {
                std::mem::swap(&mut self.stream, &mut b.stream);
            }
        }
    }

    pub(super) fn forward_pipe(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        self.last_pipe = true;
        let cpu = Arc::clone(&self.cpu);
        let nl = cpu.cfg.n_layer;
        let n = toks.len();
        let na = n / 2;
        let (ta, tb) = (&toks[..na], &toks[na..]);
        let pos0 = sess.pos;
        let (h1a, h2a) = (sess.h1, sess.h2);
        let (mut h1b, mut h2b) = (h1a, h2a);
        for &t in ta {
            h2b = h1b;
            h1b = t;
        }
        self.pipe = true;
        if let Some(z) = self.zs.as_mut() {
            if z.dirty {
                let (b, data) = (z.slot_dev.b, z.host_slot.clone());
                z.dirty = false;
                self.g.update_u32(b, 0, &data);
                self.g.barrier();
            }
        }
        self.prologue(ta, pos0, h1a, h2a);
        self.tap_row = 0;
        let mut al_a = self.layer_pre(0, pos0, na, false);
        self.layer_readout(na);
        let mut sa = self.g.submit_flip()?;
        self.swap_bank();
        self.g.barrier();
        self.prologue(tb, pos0 + na, h1b, h2b);
        self.tap_row = na;
        let mut al_b = self.layer_pre(0, pos0 + na, tb.len(), false);
        self.layer_readout(tb.len());
        let mut sb = self.g.submit_flip()?;
        self.swap_bank();
        let result = (|| -> Result<(), String> {
            for l in 0..nl {
                let t0 = Instant::now();
                self.g.wait_slot(sa)?;
                self.t_gpu += t0.elapsed().as_secs_f64();
                self.read_hout_into(na);
                self.g.barrier();
                self.moe_from_hout(l, na)?;
                self.ffn_back(l, al_a, na);
                if l + 1 < nl {
                    self.tap_row = 0;
                    al_a = self.layer_pre(l + 1, pos0, na, false);
                    self.layer_readout(na);
                }
                sa = self.g.submit_flip()?;
                self.swap_bank();
                let t0 = Instant::now();
                self.g.wait_slot(sb)?;
                self.t_gpu += t0.elapsed().as_secs_f64();
                let nb = tb.len();
                self.read_hout_into(nb);
                self.g.barrier();
                self.moe_from_hout(l, nb)?;
                self.ffn_back(l, al_b, nb);
                if l + 1 < nl {
                    self.tap_row = na;
                    al_b = self.layer_pre(l + 1, pos0 + na, nb, false);
                    self.layer_readout(nb);
                }
                sb = self.g.submit_flip()?;
                self.swap_bank();
            }
            Ok(())
        })();
        self.pipe = false;
        self.g.wait_all()?;
        result?;
        if self.drafter.is_some() {
            self.draft_ctx(pos0, n);
            self.g.submit_wait()?;
        }
        for &tok in toks {
            sess.h2 = sess.h1;
            sess.h1 = tok;
        }
        sess.pos += n;
        if !want_logits {
            return Ok(None);
        }
        if self.head_all {
            let mut la = self.output_head(na)?;
            self.swap_bank();
            let lb = self.output_head(tb.len());
            self.swap_bank();
            la.extend(lb?);
            return Ok(Some(la));
        }
        self.swap_bank();
        let logits = self.output_head(tb.len());
        self.swap_bank();
        logits.map(Some)
    }

    pub(super) fn forward_layers(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool, x: B) -> Result<Option<Vec<f32>>, String> {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let n = toks.len();
        let pos0 = sess.pos;
        let before = (sess.pos, sess.h1, sess.h2);
        let zs = n <= ZT && self.zs_live() && (n == 1 || !crate::config::no_zsn());
        let mut guarded = false;
        let relayed = zs && self.relayed();
        self.marks = if relayed { vec![0; c.n_layer] } else { Vec::new() };
        self.late_run = zs && !relayed && self.writing && self.late_share > 0.0 && !self.plain() && !c.gemma && self.dense.iter().all(|d| !d);
        if let Some(z) = self.zs.as_mut() {
            if n <= ZT && z.cool > 0 {
                z.cool -= 1;
            }
            if z.dirty {
                let (b, data) = (z.slot_dev.b, z.host_slot.clone());
                z.dirty = false;
                self.g.update_u32(b, 0, &data);
                self.g.barrier();
            }
            if zs {
                z.seq = z.seq.wrapping_add(1).max(1);
                guarded = !z.guard.is_empty() && !self.g.relays();
            }
        }
        if guarded {
            self.copy_states(0, 0)?;
        }
        let plain_or_gemma = self.plain() || c.gemma;
        for l in 0..c.n_layer {
            let fuse_fin = zs && !plain_or_gemma && self.sg_fusable(l);
            let al = self.layer_pre(l, pos0, n, fuse_fin);
            if zs && self.dense[l] {
                self.dense_out(n);
                self.ffn_back(l, al, n);
                continue;
            }
            if zs {
                self.record_zs_moe(l, n, al, fuse_fin)?;
                if !fuse_fin {
                    if self.late_run {
                        self.write_late(l, al, n);
                    } else {
                        self.ffn_back(l, al, n);
                    }
                }
                continue;
            }
            self.layer_readout(n);
            let t0 = Instant::now();
            self.g.submit_wait()?;
            self.t_gpu += t0.elapsed().as_secs_f64();
            self.read_hout_into(n);
            self.moe_from_hout(l, n)?;
            self.ffn_back(l, al, n);
        }
        let _ = (dm, x);
        if self.drafter.is_some() {
            self.tap_row = 0;
            self.draft_ctx(pos0, n);
        }
        for &tok in toks {
            sess.h2 = sess.h1;
            sess.h1 = tok;
        }
        sess.pos += n;
        if !want_logits {
            if zs {
                self.g.submit()?;
                let served = self.serve_zs(n);
                self.g.reply_all();
                served?;
            }
            let t0 = Instant::now();
            self.g.submit_wait()?;
            self.t_gpu += t0.elapsed().as_secs_f64();
            self.g.stage_done();
            if zs && self.zs_doomed() && self.zs_recover(sess, before, guarded)? {
                return self.forward_inner(sess, toks, want_logits);
            }
            return Ok(None);
        }
        let k = self.record_head(n);
        if zs {
            self.g.submit()?;
            let served = self.serve_zs(n);
            self.g.reply_all();
            served?;
        }
        let t0 = Instant::now();
        self.g.submit_wait()?;
        self.t_gpu += t0.elapsed().as_secs_f64();
        self.g.stage_done();
        if zs && self.zs_doomed() && self.zs_recover(sess, before, guarded)? {
            return self.forward_inner(sess, toks, want_logits);
        }
        Ok(Some(self.read_logits(k)))
    }


    pub(super) fn record_head(&mut self, n: usize) -> usize {
        let dm = self.dm;
        let vocab = self.cpu.cfg.vocab;
        let k = if self.head_all { n } else if self.want_all { n.min(8) } else { 1 };
        let (x, a_att) = (self.s("x"), self.s("a_att"));
        let xo = x.at((n - k) * dm.r);
        let (nb, a2, u, m, out) = (self.s("n"), self.s("a2"), self.s("u"), self.s("m"), self.s("out"));
        if self.plain() {
            self.rms(xo, "output_norm.weight", m.a, k * dm.h, dm.h);
        } else {
            self.rms(xo, "output_hc_norm.weight", nb.a, k * dm.r, dm.h);
            let al = self.w["output_hc_down.weight"].rows;
            self.mm("output_hc_down.weight", nb.a, a_att.a, k, 0, true);
            self.ew(a_att.a, a_att.a, a_att.a, a2.a, k * al, 0, 1, 1.0 / dm.s as f32);
            self.mm("output_hc_up.weight", a2.a, u.a, k, al, true);
            let p = Push::new().addr(u.a).addr(nb.a).addr(m.a).u32(dm.h as u32).u32(dm.s as u32).u32(k as u32);
            self.g.dispatch("hc_combine", &p, groups(k * dm.h, 256));
            self.g.barrier();
        }
        let off = (NB * (dm.h + dm.ne) * 4) as u64;
        let hout_b = self.hout.1;
        if self.head_all {
            let am = self.s("amax");
            let head = self.w["output.weight"];
            let mut c = 0;
            while c < k {
                let r = (k - c).min(8);
                gpu::mm(&mut self.g, &head, m.at(c * dm.h), out.a, r, dm.h);
                self.g.barrier();
                let p = Push::new().addr(out.a).addr(am.at(c)).u32(vocab as u32);
                self.g.dispatch("dmax", &p, r as u32);
                self.g.barrier();
                c += r;
            }
            self.g.copy(am.b, 0, hout_b, off, (k * 4) as u64);
            return k;
        }
        self.mm("output.weight", m.a, out.a, k, 0, true);
        if self.want_argmax {
            let am = self.s("amax");
            let p = Push::new().addr(out.a).addr(am.a).u32(vocab as u32);
            self.g.dispatch("dmax", &p, k as u32);
            self.g.barrier();
            self.g.copy(am.b, 0, hout_b, off, (k * 4) as u64);
        } else {
            self.g.copy(out.b, 0, hout_b, off, (k * vocab * 4) as u64);
        }
        k
    }

    pub(super) fn read_logits(&self, k: usize) -> Vec<f32> {
        let dm = self.dm;
        let vocab = self.cpu.cfg.vocab;
        if self.want_argmax {
            return unsafe { std::slice::from_raw_parts((self.hout.2 as *const u32).add(NB * (dm.h + dm.ne)), k) }.iter().map(|v| *v as f32).collect();
        }
        if self.view {
            return Vec::new();
        }
        let mut v = unsafe { std::slice::from_raw_parts((self.hout.2 as *const f32).add(NB * (dm.h + dm.ne)), k * vocab).to_vec() };
        self.cpu.softcap(&mut v);
        v
    }

    pub(super) fn output_head(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let k = self.record_head(n);
        let t0 = Instant::now();
        self.g.submit_wait()?;
        self.t_gpu += t0.elapsed().as_secs_f64();
        Ok(self.read_logits(k))
    }
}
