use super::*;

impl GpuModel {
    pub(super) fn pieces(&self, pos: usize) -> Vec<(vk::Buffer, u64, u64)> {
        let mut v: Vec<(vk::Buffer, u64, u64)> = self.state_bytes.iter().map(|&(b, n)| (b, 0, n)).collect();
        if self.kv_host {
            let layers = self.kc.iter().filter(|k| k.is_some()).count().max(1);
            let pages = (pos.div_ceil(self.kv_pt) * layers).min(self.kv_host_pages.len());
            for &(chunk, off) in self.kv_host_pages.iter().take(pages) {
                v.push((self.kv_host_chunks[chunk].1, off, self.kv_page_bytes));
            }
        } else {
            for &s in self.kv_slot.iter().take(pos.div_ceil(self.kv_pt)).flatten() {
                v.push((self.slots[s].1, self.slots[s].2, self.kv_page_bytes));
            }
        }
        if let Some((_, ihd)) = self.idx {
            for b in self.kblk.iter().flatten() {
                v.push((b.b, 0, ((pos / 4 + 1) * ihd * 2) as u64));
            }
        }
        if let Some(d) = &self.drafter {
            let n = (pos.min(crate::turbo::RING) * d.cfg.nkv * d.cfg.hd * 4) as u64;
            v.extend(d.ring_b.iter().map(|&b| (b, 0, n)));
        }
        if self.mtp {
            let hp = self.s("hprev");
            v.push((hp.b, 0, (self.dm.r * 4) as u64));
        }
        v
    }

    pub fn shape(&self, pos: usize) -> Vec<u64> {
        let mut v = vec![self.kv_pt as u64, self.kv_row as u64, self.kv_q8 as u64, self.drafter.is_some() as u64, self.tap_mode as u64, pos as u64];
        v.extend(self.state_bytes.iter().map(|s| s.1));
        if self.mtp {
            v.push(0x4d54_5041);
        }
        v
    }

    pub fn pack(&mut self, sess: &GSession) -> Result<Vec<u8>, String> {
        if self.cpu.cfg.mla.is_some() {
            return Err("this model keeps no saved start".into());
        }
        let cap = (NB * (self.dm.h + self.dm.ne) * 4) as u64;
        let mut out: Vec<u8> = [sess.pos as u32, sess.h1, sess.h2].iter().flat_map(|v| v.to_le_bytes()).collect();
        for (b, off, n) in self.pieces(sess.pos) {
            let mut at = 0;
            while at < n {
                let m = (n - at).min(cap);
                self.g.barrier();
                self.g.copy(b, off + at, self.hout.1, 0, m);
                self.g.submit_wait()?;
                out.extend_from_slice(unsafe { std::slice::from_raw_parts(self.hout.2, m as usize) });
                at += m;
            }
        }
        Ok(out)
    }

    pub fn unpack(&mut self, data: &[u8]) -> Result<GSession, String> {
        if data.len() < 12 {
            return Err("the saved start is too short".into());
        }
        let w = |i: usize| u32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap());
        let mut s = self.session()?;
        let pos = w(0) as usize;
        self.ensure_kv(pos)?;
        let list = self.pieces(pos);
        if list.iter().map(|p| p.2 as usize).sum::<usize>() + 12 != data.len() {
            return Err("the saved start has another size".into());
        }
        let mut at = 12;
        for (b, off, n) in list {
            self.g.upload(b, off, &data[at..at + n as usize])?;
            at += n as usize;
        }
        self.g.barrier();
        self.g.submit_wait()?;
        s.pos = pos;
        s.h1 = w(1);
        s.h2 = w(2);
        Ok(s)
    }

    pub fn prefill_chunk(&self) -> usize {
        if self.bank.is_some() { 2 * NB } else { NB }
    }

    pub fn session(&mut self) -> Result<GSession, String> {
        self.release_kv();
        self.reset()?;
        let e = self.cpu.cfg.ple_eos;
        Ok(GSession { pos: 0, h1: e, h2: e })
    }

    pub(super) fn reset(&mut self) -> Result<(), String> {
        let list = self.state_bytes.clone();
        for (b, n) in list {
            self.g.fill_zero(b, n);
        }
        if self.mtp {
            let hp = self.s("hprev");
            self.g.fill_zero(hp.b, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()?;
        if self.kv_host {
            // Testing aid: preallocate the host KV pages up to N tokens (LMX_KV_PREALLOC).
            if let Ok(v) = std::env::var("LMX_KV_PREALLOC") {
                if let Ok(n) = v.parse::<usize>() {
                    self.ensure_kv(n.min(self.max_t).min((self.idx_nblk - 1) * 4))?;
                    self.g.barrier();
                    self.g.submit_wait()?;
                }
            }
        }
        Ok(())
    }

    pub fn snapshot(&mut self) -> Result<(), String> {
        self.g.barrier();
        for i in 0..self.state_bytes.len() {
            let (src, n) = self.state_bytes[i];
            self.g.copy(src, 0, self.snap_bufs[i], 0, n);
        }
        if let Some(s) = self.snap_hprev {
            let hp = self.s("hprev");
            self.g.copy(hp.b, 0, s, 0, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()
    }

    pub(super) fn build_copy_plan(&mut self) -> Result<(), String> {
        let n = self.state_bytes.len();
        let mut bytes: Vec<u32> = Vec::with_capacity(n * 16);
        let push_addr = |v: &mut Vec<u32>, a: u64| {
            v.push(a as u32);
            v.push((a >> 32) as u32);
        };
        for i in 0..n {
            let (buf, size) = self.state_bytes[i];
            let sa = self.g.addr_of(buf);
            let ga = self.zs.as_ref().and_then(|z| z.guard.get(i)).map(|b| self.g.addr_of(*b)).unwrap_or(0);
            let na = self.snap_bufs.get(i).map(|b| self.g.addr_of(*b)).unwrap_or(0);
            let ba = self.base_bufs.get(i).map(|b| self.g.addr_of(*b)).unwrap_or(0);
            let ca = self.ck.get(&sa).map(|c| c.0.a).unwrap_or(0);
            let ta = self.trail_bufs.get(i).map(|b| self.g.addr_of(*b)).unwrap_or(0);
            push_addr(&mut bytes, sa);
            push_addr(&mut bytes, ga);
            push_addr(&mut bytes, na);
            push_addr(&mut bytes, ba);
            push_addr(&mut bytes, ca);
            push_addr(&mut bytes, ta);
            bytes.push(size as u32);
            bytes.extend_from_slice(&[0, 0, 0]);
        }
        let raw: Vec<u8> = bytes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (a, b) = self.g.buffer(raw.len().max(16) as u64)?;
        self.g.upload(b, 0, &raw)?;
        self.copy_plan = a;
        self.copy_n = n as u32;
        Ok(())
    }

    pub(super) fn copy_states(&mut self, mode: u32, k: u32) -> Result<(), String> {
        if self.copy_n == 0 || self.copy_plan == 0 {
            return Err("no state copy plan".into());
        }
        self.g.copy_plan(self.copy_plan, mode, k, self.copy_n);
        Ok(())
    }

    pub fn snapshot_base(&mut self) -> Result<(), String> {
        self.g.barrier();
        self.copy_states(4, 0)?;
        if let Some(s) = self.base_hprev {
            let hp = self.s("hprev");
            self.g.copy(hp.b, 0, s, 0, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()
    }

    pub fn restore_base(&mut self) -> Result<(), String> {
        self.g.barrier();
        self.copy_states(5, 0)?;
        if let Some(s) = self.base_hprev {
            let hp = self.s("hprev");
            self.g.copy(s, 0, hp.b, 0, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()
    }

    pub fn restore(&mut self) -> Result<(), String> {
        self.g.barrier();
        self.copy_states(3, 0)?;
        if let Some(s) = self.snap_hprev {
            let hp = self.s("hprev");
            self.g.copy(s, 0, hp.b, 0, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()
    }

    pub fn leave_trail(&mut self) -> bool {
        if self.trail_bufs.is_empty() {
            return false;
        }
        self.g.barrier();
        let _ = self.copy_states(6, 0);
        if let Some(s) = self.trail_hprev {
            let hp = self.s("hprev");
            self.g.copy(hp.b, 0, s, 0, (self.dm.r * 4) as u64);
        }
        self.g.barrier();
        true
    }

    pub fn follow_trail(&mut self) -> Result<(), String> {
        self.g.barrier();
        self.copy_states(7, 0)?;
        if let Some(s) = self.trail_hprev {
            let hp = self.s("hprev");
            self.g.copy(s, 0, hp.b, 0, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()
    }

}
