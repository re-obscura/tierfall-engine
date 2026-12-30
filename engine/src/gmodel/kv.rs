use super::*;

impl GpuModel {
    pub(super) fn host_attn(&mut self, l: usize, kc: u64, vc: u64, pos0: usize, n: usize, win: usize, scale: f32, sinks: Option<u64>) {
        let dm = self.dm;
        let (q, gate, sel, o, part) = (self.s("q"), self.s("gate"), self.s("sel"), self.s("y2"), self.s("part"));
        let (kg, vg) = (self.kv_kg.expect("host kv scratch"), self.kv_vg.expect("host kv scratch"));
        let hw = kv_words_h(dm.hd, self.kv_q8) as u32;
        let nkmax = (NSEL * 4 + 4) as u32;
        let group = (dm.nh / dm.nkv.max(1)) as u32;
        // With the persistent block cache on, slots [0,P) hold cached blocks and [P,P+S)
        // are scratch/overflow. The non-dedup gather (token-major) path writes only to the
        // scratch region; dedup attention indexes absolute slots relative to the pool base.
        let block_words = 4u64 * dm.nkv.max(1) as u64 * hw as u64;
        let scratch_off = if self.kv_cache { (self.kvc_p as u64) * block_words * 4 } else { 0 };
        let kg_scr = kg.a + scratch_off;
        let vg_scr = vg.a + scratch_off;
        let lid = if self.kv_cache { self.kvc_lid.get(l).copied().unwrap_or(u32::MAX) } else { u32::MAX };
        let mut t0 = 0usize;
        while t0 < n {
            let sub = (n - t0).min(ZT);
            let tlen = (pos0 + t0 + 1) as u32;
            let sel_a = sel.a + (t0 * NSEL * 4) as u64;
            let sparse_sub = (pos0 + t0) / 4 > NSEL;
            // Persistent block cache covers sparse sub-chunks of every indexed layer,
            // including single-token decode (sub == 1).
            let use_kvc = self.kv_cache && sparse_sub && lid != u32::MAX;
            // Old per-call block dedup remains the fallback when LMX_KV_CACHE=0.
            let dedup_old = self.kv_dedup && !self.kv_cache && sub > 1 && sparse_sub;
            let (remap_a, kg_a, vg_a, dedup) = if use_kvc {
                let remap = self.kv_remap.expect("host kv dedup remap");
                let meta = self.kvc_meta.expect("kvc meta");
                let blkver = self.kvc_blkver.expect("kvc blkver");
                let tasks = self.kvc_tasks.expect("kvc tasks");
                let cnt = self.kvc_cnt.expect("kvc cnt");
                let slots = sub * (NSEL + 1);
                self.g.fill_zero(cnt.b, 3 * 4);
                self.g.barrier();
                self.kvc_pin = self.kvc_pin.wrapping_add(1).max(1);
                let pin = self.kvc_pin;
                // Unique, chronologically ordered timestamp for this layer/sub-chunk
                // within the forward batch, shared by all three lookup phases.
                let step = kvc_step_for(self.kvc_step, lid, (t0 / ZT) as u32);
                for phase in 0..3u32 {
                    let ip = Push::new()
                        .addr(sel_a).addr(meta.a).addr(blkver.a).addr(tasks.a).addr(cnt.a).addr(remap.a)
                        .u32(slots as u32).u32(NSEL as u32).u32(tlen).u32(self.idx_nblk as u32).u32(lid)
                        .u32(self.kvc_p as u32).u32(KV_DEDUP_SLOTS as u32).u32(pin).u32(step).u32(phase);
                    self.g.dispatch("kvc_lookup", &ip, groups(slots, 256));
                    self.g.barrier();
                }
                let cp = Push::new()
                    .addr(kc).addr(vc).addr(kg.a).addr(vg.a).addr(tasks.a).addr(cnt.a)
                    .u32(self.kv_pt as u32).u32(dm.nkv as u32).u32(hw);
                let (kvc_old, kvc_wgs, kvc_tpg) = kvc_copy_cfg();
                if kvc_old {
                    self.g.dispatch("kvc_copy", &cp, (KV_DEDUP_SLOTS as u32).min(512));
                } else {
                    let pipe = if kvc_tpg == 32 { "kvc_copy_t32" } else { "kvc_copy_t64" };
                    self.g.dispatch(pipe, &cp, kvc_wgs);
                }
                self.g.barrier();
                (remap.a, kg.a, vg.a, 1u32)
            } else if dedup_old {
                let entries = self.kv_entries.expect("host kv dedup entries");
                let uniq = self.kv_uniq.expect("host kv dedup uniq");
                let remap = self.kv_remap.expect("host kv dedup remap");
                let slots = sub * (NSEL + 1);
                let mut ep = self.kv_epoch.wrapping_add(1);
                if ep == 0 || ep > KV_DEDUP_EPOCH_MAX {
                    let nblk = self.idx_nblk;
                    self.g.fill_zero(entries.b, (nblk * 4) as u64);
                    self.g.barrier();
                    ep = 1;
                }
                self.kv_epoch = ep;
                // Pass 0: one atomicMax per request (winner = max request idx per block).
                let ip = Push::new()
                    .addr(sel_a).addr(entries.a).addr(uniq.a).addr(remap.a)
                    .u32(slots as u32).u32(NSEL as u32).u32(tlen).u32(ep).u32(0);
                self.g.dispatch("kv_dedup_index", &ip, groups(slots, 256));
                self.g.barrier();
                // Pass 1: plain load, write remap and uniq (INVALID for losers); no fills needed.
                let ip = Push::new()
                    .addr(sel_a).addr(entries.a).addr(uniq.a).addr(remap.a)
                    .u32(slots as u32).u32(NSEL as u32).u32(tlen).u32(ep).u32(1);
                self.g.dispatch("kv_dedup_map", &ip, groups(slots, 256));
                self.g.barrier();
                let cp = Push::new()
                    .addr(kc).addr(vc).addr(kg.a).addr(vg.a).addr(uniq.a)
                    .u32(slots as u32).u32(self.kv_pt as u32).u32(dm.nkv as u32).u32(hw);
                self.g.dispatch("kv_dedup_copy", &cp, (slots as u32).min(512));
                self.g.barrier();
                (remap.a, kg.a, vg.a, 1u32)
            } else {
                let gp = Push::new()
                    .addr(kc).addr(vc).addr(sel_a).addr(kg_scr).addr(vg_scr)
                    .u32(tlen).u32(NSEL as u32).u32(self.kv_pt as u32).u32(dm.nkv as u32).u32(hw).u32(win as u32).u32(nkmax);
                self.g.dispatch2("kv_gather", &gp, sub as u32, nkmax.div_ceil(16));
                self.g.barrier();
                (kg_scr, kg_scr, vg_scr, 0u32)
            };
            let gq = q.a + (t0 * dm.nh * dm.hd * 4) as u64;
            let ggate = gate.a + (t0 * dm.nh * dm.hd * 4) as u64;
            let go = o.a + (t0 * dm.nh * dm.hd * 4) as u64;
            if sub == 1 {
                let pos = pos0 + t0;
                let sparse = pos / 4 > NSEL;
                let wk0 = if !sparse && win > 0 && pos + 1 > win { pos + 1 - win } else { 0 };
                let nk = if sparse { NSEL * 4 + (pos & 3) + 1 } else { pos + 1 - wk0 };
                let ns = nk.div_ceil(ATTN_SPLIT);
                let p = Push::new()
                    .addr(gq).addr(part.a).addr(kg_a).addr(vg_a)
                    .u32(nk as u32).u32(dm.nkv as u32).u32(dm.hd as u32).u32(group)
                    .u32(ATTN_SPLIT as u32).f32(scale).u32(self.kv_q8 as u32)
                    .addr(remap_a).u32(dedup).u32(NSEL as u32);
                self.g.dispatch2("attn_dec_g", &p, dm.nh as u32, ns as u32);
                self.g.barrier();
                let p = Push::new().addr(part.a).addr(ggate).addr(go).u32(dm.hd as u32).u32(ns as u32).addr(sinks.unwrap_or(part.a)).u32(sinks.is_some() as u32).u32(0).u32(0);
                self.g.dispatch("attn_comb", &p, dm.nh as u32);
            } else if use_kvc && crate::config::attn_batch() && self.kv_q8 && dm.hd <= 256 && group <= 8 && sparse_sub {
                let ns = (NSEL * 4 + 4).div_ceil(ATTN_SPLIT);
                let p = Push::new().addr(gq).addr(part.a).addr(kg_a).addr(vg_a).addr(remap_a)
                    .u32((pos0 + t0) as u32).u32(dm.nkv as u32).u32(dm.hd as u32).u32(group).u32(NSEL as u32)
                    .f32(scale).u32(self.kv_q8 as u32).u32(ATTN_SPLIT as u32).u32(ns as u32).u32(dm.nh as u32);
                self.g.dispatch2("attn_batch_part", &p, (dm.nkv * ns) as u32, sub as u32);
                self.g.barrier();
                let toff = dm.nh * dm.hd * 4;
                let poff = dm.nh * ns * (dm.hd + 2) * 4;
                let q = Push::new().addr(part.a).addr(ggate).addr(go).u32(dm.hd as u32).u32(ns as u32).addr(sinks.unwrap_or(part.a)).u32(sinks.is_some() as u32).u32((poff / 4) as u32).u32((toff / 4) as u32);
                self.g.dispatch2("attn_comb", &q, dm.nh as u32, sub as u32);
            } else {
                let p = Push::new()
                    .addr(gq).addr(ggate).addr(kg_a).addr(vg_a).addr(go).addr(sinks.unwrap_or(go))
                    .u32(tlen).u32(dm.nkv as u32).u32(dm.hd as u32).u32(group).u32(NSEL as u32)
                    .f32(scale).u32(dm.nh as u32).u32(self.kv_q8 as u32).u32(win as u32).u32(sinks.is_some() as u32).u32(nkmax)
                    .addr(remap_a).u32(dedup);
                let fast = crate::config::attn_fast();
                self.g.dispatch(if dm.hd <= 256 { if fast { "attn_gqa_g256f" } else { "attn_gqa_g256" } } else { "attn_gqa_g" }, &p, (sub * dm.nkv) as u32);
            }
            t0 += sub;
            if t0 < n {
                self.g.barrier();
            }
        }
    }

    pub(super) fn split_attn(&mut self, kc: u64, vc: u64, pos0: usize, n: usize, win: usize, scale: f32) {
        let dm = self.dm;
        let (q, gate, sel, o, part) = (self.s("q"), self.s("gate"), self.s("sel"), self.s("y2"), self.s("part"));
        let ns = (pos0 + n).min(MAX_KEYS).div_ceil(ATTN_SPLIT);
        let p = Push::new().addr(q.a).addr(kc).addr(vc).addr(sel.a).addr(part.a).u32((pos0 + 1) as u32).u32(dm.nkv as u32).u32((dm.nh / dm.nkv) as u32).u32(NSEL as u32).f32(scale).u32(dm.nh as u32).u32(self.kv_pt as u32).u32(win as u32).u32(ns as u32);
        self.g.dispatch2("attn_part", &p, (n * dm.nkv) as u32, ns as u32);
        self.g.barrier();
        let p = Push::new().addr(part.a).addr(gate.a).addr(o.a).u32(dm.hd as u32).u32(ns as u32).u32(1);
        self.g.dispatch("attn_join", &p, (n * dm.nh) as u32);
    }


    pub(super) fn ensure_kv(&mut self, end: usize) -> Result<(), String> {
        let need = end.div_ceil(self.kv_pt);
        if need <= self.kv_pages {
            return Ok(());
        }
        let layers: Vec<usize> = (0..self.kc.len()).filter(|&l| self.kc[l].is_some()).collect();
        while self.kv_pages < need {
            let p = self.kv_pages;
            if self.kv_host {
                for &l in &layers {
                    let base = self.kv_host_page()?;
                    let vbase = base + (self.kv_pt * self.kv_row) as u64;
                    let (kt, vt) = (self.kc[l].unwrap(), self.vc[l].unwrap());
                    self.g.update_u32(kt.b, (p * 8) as u64, &[base as u32, (base >> 32) as u32]);
                    self.g.update_u32(vt.b, (p * 8) as u64, &[vbase as u32, (vbase >> 32) as u32]);
                }
                self.kv_pages += 1;
                continue;
            }
            let mut row = Vec::with_capacity(layers.len());
            for &l in &layers {
                let s = self.kv_take_slot()?;
                let base = self.slots[s].0;
                let vbase = base + (self.kv_pt * self.kv_row) as u64;
                let (kt, vt) = (self.kc[l].unwrap(), self.vc[l].unwrap());
                self.g.update_u32(kt.b, (p * 8) as u64, &[base as u32, (base >> 32) as u32]);
                self.g.update_u32(vt.b, (p * 8) as u64, &[vbase as u32, (vbase >> 32) as u32]);
                row.push(s);
            }
            self.kv_slot.push(row);
            self.kv_pages += 1;
        }
        Ok(())
    }

    /// Allocates one KV page in host RAM (chunked bump allocator; chunks are reused after release_kv).
    pub(super) fn kv_host_page(&mut self) -> Result<u64, String> {
        let idx = self.kv_host_pages.len();
        let per = self.kv_host_chunk_pages.max(1);
        let chunk = idx / per;
        let within = idx % per;
        if chunk >= self.kv_host_chunks.len() {
            let bytes = (per as u64) * self.kv_page_bytes;
            let (addr, buf, _) = self.g.host_buffer(bytes)?;
            self.kv_host_chunks.push((addr, buf, bytes));
        }
        let off = (within as u64) * self.kv_page_bytes;
        self.kv_host_pages.push((chunk, off));
        Ok(self.kv_host_chunks[chunk].0 + off)
    }

    pub(super) fn kv_take_slot(&mut self) -> Result<usize, String> {
        let pb = self.kv_page_bytes;
        let fits = |m: &GpuModel, s: usize| m.class_size[m.slot_class[s]] >= pb;
        if let Some(s) = (0..self.owner.len()).find(|&s| self.owner[s].is_none() && fits(self, s)) {
            self.owner[s] = Some(KV_OWN);
            return Ok(s);
        }
        let victim = if nested_on() {
            density_victim_nested_w(&self.owner, &|k| self.counts[k], &self.slot_class, &self.class_size, |s, _| fits(self, s)).map(|(s, _)| s)
        } else {
            density_victim(&self.owner, &self.counts, &self.exp_sizes, self.dm.ne, |s, _| fits(self, s)).map(|(s, _)| s)
        };
        match victim {
            Some(s) => {
                let old = self.owner[s].unwrap();
                self.set_slot(old, None);
                self.owner[s] = Some(KV_OWN);
                Ok(s)
            }
            None => Err("this much context does not fit in GPU memory".into()),
        }
    }

    pub(super) fn release_kv(&mut self) {
        for row in std::mem::take(&mut self.kv_slot) {
            for s in row {
                self.owner[s] = None;
            }
        }
        self.kv_pages = 0;
        self.kv_host_pages.clear();
    }

}
