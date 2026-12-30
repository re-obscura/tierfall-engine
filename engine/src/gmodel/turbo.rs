use super::*;

impl GpuModel {
    pub(super) fn draft_attn(&mut self, a: [u64; 4], pos: usize, nb: usize, dims: [usize; 4], split: bool) {
        let [nh, nkv, hd, window] = dims;
        let scale = 1.0 / (hd as f32).sqrt();
        let mask = (crate::turbo::RING - 1) as u32;
        if !split {
            let p = Push::new().addr(a[0]).addr(a[1]).addr(a[2]).addr(a[3]).u32(pos as u32).u32(nh as u32).u32(nkv as u32).u32(hd as u32).u32(window as u32).u32(mask).f32(scale);
            self.g.dispatch(if nh / nkv == 4 { "dattn4" } else { "dattn" }, &p, (nb * nkv) as u32);
            return;
        }
        let part = self.s("part");
        let ns = (pos + nb).min(window).div_ceil(ATTN_SPLIT);
        let p = Push::new().addr(a[0]).addr(a[1]).addr(a[2]).addr(part.a).u32(pos as u32).u32(nh as u32).u32(nkv as u32).u32((nh / nkv) as u32).u32(window as u32).u32(mask).f32(scale).u32(ns as u32);
        self.g.dispatch2("dattn_part", &p, (nb * nkv) as u32, ns as u32);
        self.g.barrier();
        let p = Push::new().addr(part.a).addr(part.a).addr(a[3]).u32(hd as u32).u32(ns as u32).u32(0);
        self.g.dispatch("attn_join", &p, (nb * nh) as u32);
    }


    pub fn attach_drafter(&mut self, dir: &std::path::Path) -> Result<(), String> {
        let vocab = self.cpu.cfg.vocab;
        let dv = std::env::var("LMX_DVOCAB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(vocab).min(vocab);
        let d = crate::turbo::Drafter::load(&mut self.g, dir, dv)?;
        self.tap_layers = d.cfg.taps.clone();
        self.tap_buf = Some(B { a: d.s["taps"].a, b: d.s["taps"].b });
        let (nb, dims) = (d.cfg.block, [d.cfg.nh, d.cfg.nkv, d.cfg.hd, d.cfg.window]);
        let a = [d.s["qn"].a, d.ring_k[0], d.ring_v[0], d.s["att"].a];
        self.drafter = Some(d);
        let need = nb * dims[0] * dims[3].div_ceil(ATTN_SPLIT) * (dims[2] + 2);
        if dims[2] == 128 && dims[0] / dims[1] <= 8 && need <= self.part_n && a.iter().all(|v| v % 16 == 0) {
            let (old, new) = self.race("split guesser attention", &move |g| g.draft_attn(a, dims[3], nb, dims, false), &move |g| g.draft_attn(a, dims[3], nb, dims, true))?;
            self.dsplit = new < old;
        }
        Ok(())
    }

    pub fn datagen_mode(&mut self, on: bool) {
        self.head_all = on;
        self.want_argmax = on;
    }

    pub fn enable_taps(&mut self, layers: &[usize]) -> Result<(), String> {
        let bytes = (2 * NB * layers.len() * self.dm.h * 4) as u64;
        let (a, b) = self.g.buffer(bytes)?;
        self.tap_buf = Some(B { a, b });
        self.tap_rb = Some(self.g.readback_buffer(bytes)?);
        self.tap_layers = layers.to_vec();
        Ok(())
    }

    pub fn read_taps(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let (tb, rb) = (self.tap_buf.ok_or("taps are off")?, self.tap_rb.ok_or("taps are off")?);
        let len = n * self.tap_layers.len() * self.dm.h;
        self.g.barrier();
        self.g.copy(tb.b, 0, rb.1, 0, (len * 4) as u64);
        self.g.submit_wait()?;
        Ok(unsafe { std::slice::from_raw_parts(rb.2 as *const f32, len) }.to_vec())
    }

    pub(super) fn tap(&mut self, l: usize, n: usize, after_mix: bool) {
        let Some(tb) = self.tap_buf else { return };
        if l == 0 || (self.tap_mode == 0) != after_mix {
            return;
        }
        let Some(idx) = self.tap_layers.iter().position(|&t| t + 1 == l) else { return };
        let (taps, nt) = (tb.a, self.tap_layers.len());
        let (x, m) = (self.s("x"), self.s("m"));
        let p = Push::new().addr(x.a).addr(m.a).addr(taps).u32(n as u32).u32(self.dm.h as u32).u32(self.dm.s as u32).u32(idx as u32).u32(nt as u32).u32(self.tap_mode).u32(self.tap_row as u32);
        self.g.dispatch("tap_cap", &p, groups(n * self.dm.h, 256));
        self.g.barrier();
    }

    pub(super) fn rmsv(&mut self, x: u64, w: u64, wlen: usize, y: u64, total: usize, group: usize, eps: f32) {
        let p = Push::new().addr(x).addr(w).addr(y).u32(group as u32).u32(wlen as u32).f32(eps);
        self.g.dispatch("rmsnorm", &p, (total / group) as u32);
        self.g.barrier();
    }

    pub(super) fn dmm(&mut self, name: &str, x: u64, y: u64, n: usize) {
        let w = self.drafter.as_ref().unwrap().w[name];
        gpu::mm(&mut self.g, &w, x, y, n, w.cols);
    }

    pub(super) fn drope(&mut self, src: u64, vsrc: u64, rk: u64, rv: u64, heads: usize, pos0: usize, n: usize, write: bool, src_stride: usize) {
        let d = self.drafter.as_ref().unwrap();
        let (hd, rope) = (d.cfg.hd, d.s["rope"].a);
        let p = Push::new()
            .addr(src)
            .addr(vsrc)
            .addr(rk)
            .addr(rv)
            .addr(rope)
            .u32(heads as u32)
            .u32(hd as u32)
            .u32(pos0 as u32)
            .u32((crate::turbo::RING - 1) as u32)
            .u32(write as u32)
            .u32(src_stride as u32)
            .u32(src_stride as u32);
        self.g.dispatch("drope", &p, (n * heads) as u32);
        self.g.barrier();
    }

    pub(super) fn dconv(&mut self, x: u64, proj: u64, base: u64, y: u64, n: usize, side: u32) {
        let d = self.drafter.as_ref().unwrap();
        let (h, gs, taps, block) = (d.cfg.hidden, d.cfg.gsize, d.cfg.ctaps, d.cfg.block);
        let ps = 2 * taps * (h / gs);
        let p = Push::new().addr(x).addr(proj).addr(base).addr(y).u32(n as u32).u32(h as u32).u32(side).u32(gs as u32).u32(taps as u32).u32(block as u32).u32(ps as u32);
        self.g.dispatch("dconv", &p, groups(n * h, 256));
        self.g.barrier();
    }

    pub(super) fn put_rope(&mut self, pos0: usize, n: usize) {
        let d = self.drafter.as_ref().unwrap();
        let rope = d.rope_rows(pos0, n);
        let off = 8 * d.cfg.hidden;
        let (hb, hp, rb) = (d.host.1, d.host.2, d.s["rope"].b);
        unsafe { std::ptr::copy_nonoverlapping(rope.as_ptr(), (hp as *mut f32).add(off), rope.len()) };
        self.g.copy(hb, (off * 4) as u64, rb, 0, (rope.len() * 4) as u64);
        self.g.barrier();
    }

    pub(super) fn draft_ctx(&mut self, pos0: usize, n: usize) {
        let d = self.drafter.as_ref().unwrap();
        let (h, nkv, hd, nl, eps, nt) = (d.cfg.hidden, d.cfg.nkv, d.cfg.hd, d.cfg.layers, d.cfg.eps, d.cfg.taps.len());
        let (taps, ctx, ctxn, kc, vc, kn) = (d.s["taps"].a, d.s["ctx"].a, d.s["ctxn"].a, d.s["kc"].a, d.s["vc"].a, d.s["kn"].a);
        let hn = d.v["hidden_norm.weight"];
        let (rk, rv) = (d.ring_k.clone(), d.ring_v.clone());
        let kns: Vec<u64> = (0..nl).map(|i| d.v[&format!("layers.{i}.self_attn.k_norm.weight")]).collect();
        let _ = nt;
        self.put_rope(pos0, n);
        self.dmm("fc.weight", taps, ctx, n);
        self.g.barrier();
        self.rmsv(ctx, hn, h, ctxn, n * h, h, eps);
        for i in 0..nl {
            self.dmm(&format!("layers.{i}.self_attn.k_proj.weight"), ctxn, kc, n);
            self.dmm(&format!("layers.{i}.self_attn.v_proj.weight"), ctxn, vc, n);
            self.g.barrier();
            self.rmsv(kc, kns[i], hd, kn, n * nkv * hd, hd, eps);
            self.drope(kn, vc, rk[i], rv[i], nkv, pos0, n, true, nkv * hd);
        }
    }

    pub fn draft_block(&mut self, anchor: u32, pos: usize, use_sel: bool) -> Result<Vec<u32>, String> {
        let (cands, hpv) = self.draft_cands(anchor, pos)?;
        Ok(self.drafter.as_ref().unwrap().walk(anchor, &cands, &hpv, use_sel))
    }

    pub fn draft_cands(&mut self, anchor: u32, pos: usize) -> Result<(Vec<Vec<(u32, f32)>>, Vec<f32>), String> {
        let cpu = Arc::clone(&self.cpu);
        let d = self.drafter.as_ref().ok_or("no drafter attached")?;
        let (h, nh, nkv, hd, nl, eps, block, mask, rank, topk, window, dv) = (d.cfg.hidden, d.cfg.nh, d.cfg.nkv, d.cfg.hd, d.cfg.layers, d.cfg.eps, d.cfg.block, d.cfg.mask, d.cfg.rank, d.cfg.topk, d.cfg.window, d.dv);
        let nb_run = self.dnb.nb_run(block, self.df_ck);
        let b = |k: &str| d.s[k].a;
        let (x, res, hn, hc, proj, q, qn, k, v, att, o, gate, up, act, hout, hf, logits, hp, kn) = (b("x"), b("res"), b("hn"), b("hc"), b("proj"), b("q"), b("qn"), b("k"), b("v"), b("att"), b("o"), b("gate"), b("up"), b("act"), b("hout"), b("hf"), b("logits"), b("hp"), b("kn"));
        let (xb, logits_b, hp_b) = (d.s["x"].b, d.s["logits"].b, d.s["hp"].b);
        let (hostb, hostp, rbb, rbp) = (d.host.1, d.host.2, d.rb.1, d.rb.2);
        let (rk, rv) = (d.ring_k.clone(), d.ring_v.clone());
        let vv = d.v.clone();
        let mut emb = cpu.embed(anchor);
        let me = match &d.mask_emb {
            Some(v) => v.clone(),
            None => cpu.embed(mask),
        };
        let (conv, sel) = (d.conv, d.sel);
        for _ in 1..nb_run {
            emb.extend_from_slice(&me);
        }
        unsafe { std::ptr::copy_nonoverlapping(emb.as_ptr(), hostp as *mut f32, emb.len()) };
        self.g.copy(hostb, 0, xb, 0, (emb.len() * 4) as u64);
        self.put_rope(pos, nb_run);
        for i in 0..nl {
            let pre = format!("layers.{i}.");
            if i == 0 {
                self.ew(x, x, x, res, nb_run * h, 6, 1, 1.0);
            } else {
                self.ew(hout, hout, hout, res, nb_run * h, 4, 1, 1.0);
            }
            self.rmsv(res, vv[&format!("{pre}input_layernorm.weight")], h, hn, nb_run * h, h, eps);
            let ain = if conv {
                self.dmm(&format!("{pre}attention_conv.kernel_projection.weight"), hn, proj, nb_run);
                self.g.barrier();
                self.dconv(hn, proj, vv[&format!("{pre}attention_conv.base_kernel")], hc, nb_run, 0);
                hc
            } else {
                hn
            };
            self.dmm(&format!("{pre}self_attn.q_proj.weight"), ain, q, nb_run);
            self.dmm(&format!("{pre}self_attn.k_proj.weight"), ain, k, nb_run);
            self.dmm(&format!("{pre}self_attn.v_proj.weight"), ain, v, nb_run);
            self.g.barrier();
            self.rmsv(q, vv[&format!("{pre}self_attn.q_norm.weight")], hd, qn, nb_run * nh * hd, hd, eps);
            self.rmsv(k, vv[&format!("{pre}self_attn.k_norm.weight")], hd, kn, nb_run * nkv * hd, hd, eps);
            self.drope(qn, qn, qn, qn, nh, pos, nb_run, false, nh * hd);
            self.drope(kn, v, rk[i], rv[i], nkv, pos, nb_run, true, nkv * hd);
            let split = self.dsplit;
            self.draft_attn([qn, rk[i], rv[i], att], pos, nb_run, [nh, nkv, hd, window], split);
            self.g.barrier();
            self.dmm(&format!("{pre}self_attn.o_proj.weight"), att, o, nb_run);
            self.g.barrier();
            if conv {
                self.dconv(o, proj, vv[&format!("{pre}attention_conv.base_kernel")], hc, nb_run, 1);
                self.ew(hc, hc, hc, res, nb_run * h, 4, 1, 1.0);
            } else {
                self.ew(o, o, o, res, nb_run * h, 4, 1, 1.0);
            }
            self.rmsv(res, vv[&format!("{pre}post_attention_layernorm.weight")], h, hn, nb_run * h, h, eps);
            let min = if conv {
                self.dmm(&format!("{pre}mlp_conv.kernel_projection.weight"), hn, proj, nb_run);
                self.g.barrier();
                self.dconv(hn, proj, vv[&format!("{pre}mlp_conv.base_kernel")], hc, nb_run, 0);
                hc
            } else {
                hn
            };
            self.dmm(&format!("{pre}mlp.gate_proj.weight"), min, gate, nb_run);
            self.dmm(&format!("{pre}mlp.up_proj.weight"), min, up, nb_run);
            self.g.barrier();
            let ffn = self.drafter.as_ref().unwrap().cfg.ff;
            self.ew(gate, up, up, act, nb_run * ffn, 3, 1, 1.0);
            if conv {
                self.dmm(&format!("{pre}mlp.down_proj.weight"), act, o, nb_run);
                self.g.barrier();
                self.dconv(o, proj, vv[&format!("{pre}mlp_conv.base_kernel")], hout, nb_run, 1);
            } else {
                self.dmm(&format!("{pre}mlp.down_proj.weight"), act, hout, nb_run);
                self.g.barrier();
            }
        }
        self.ew(hout, hout, hout, res, nb_run * h, 4, 1, 1.0);
        self.rmsv(res, vv["norm.weight"], h, hf, nb_run * h, h, eps);
        let head = GpuWeight { rows: dv, ..self.w["output.weight"] };
        gpu::mm(&mut self.g, &head, hf + (h * 4) as u64, logits, nb_run - 1, h);
        let rank = if sel { rank } else { 0 };
        if sel {
            self.dmm("candidate_selector.hidden_projection.weight", hf + (h * 4) as u64, hp, nb_run - 1);
        }
        self.g.barrier();
        self.g.copy(logits_b, 0, rbb, 0, ((nb_run - 1) * dv * 4) as u64);
        if sel {
            self.g.copy(hp_b, 0, rbb, ((nb_run - 1) * dv * 4) as u64, ((nb_run - 1) * rank * 4) as u64);
        }
        self.g.submit_wait()?;
        let lg = unsafe { std::slice::from_raw_parts(rbp as *const f32, (nb_run - 1) * dv) };
        let hpv = unsafe { std::slice::from_raw_parts((rbp as *const f32).add((nb_run - 1) * dv), (nb_run - 1) * rank) }.to_vec();
        let mut cands = Vec::with_capacity(nb_run - 1);
        for e in 0..nb_run - 1 {
            let row = &lg[e * dv..(e + 1) * dv];
            cands.push(crate::model::top_of(row, topk));
        }
        Ok((cands, hpv))
    }
}
