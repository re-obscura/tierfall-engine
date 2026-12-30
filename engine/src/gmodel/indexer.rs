use super::*;

impl GpuModel {
    pub(super) fn topk_pcount(cb: usize, m_n: usize, override_p: Option<usize>) -> usize {
        let max_p = (64 / m_n.max(1)).max(1);
        let def = if cb < 4096 { 4 } else if cb < 16384 { 8 } else { 16 };
        override_p.unwrap_or(def).clamp(1, max_p)
    }

    pub(super) fn idx_topk_run(&mut self, sc: u64, sel: u64, pos0: usize, m_n: usize, stride: usize, nblk: usize) {
        debug_assert_eq!(stride, nblk);
        let _ = nblk;
        let split = if self.topk_split && m_n <= 8 {
            match (self.itopk_hist, self.itopk_state) {
                (Some(h), Some(s)) => Some((h.a, s.a)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((hist_a, state_a)) = split {
            let override_p = std::env::var("LMX_TOPK_P").ok().and_then(|v| v.parse::<usize>().ok());
            let max_cb = (pos0 + m_n.saturating_sub(1)) >> 2;
            let pcount = Self::topk_pcount(max_cb, m_n, override_p);
            debug_assert!(m_n * pcount <= 64);
            let (pos, ns, st, pc) = (pos0 as u32, NSEL as u32, stride as u32, pcount as u32);
            let compact = self.topk_compact
                && m_n * pcount <= 64
                && max_cb <= stride
                && self.itopk_cand.is_some();
            if compact {
                let cand_a = self.itopk_cand.unwrap().a;
                // Round 0: exact legacy split radix to obtain prefix12/want.
                let p = Push::new().addr(sc).addr(hist_a).addr(state_a).u32(pos).u32(ns).u32(st).u32(pc).u32(20).u32(12).u32(0);
                self.g.dispatch2("itopk_hist", &p, pc, m_n as u32);
                self.g.barrier();
                let p = Push::new().addr(hist_a).addr(state_a).u32(pos).u32(ns).u32(pc).u32(20).u32(12).u32(0);
                self.g.dispatch("itopk_merge", &p, m_n as u32);
                self.g.barrier();
                // Compact (u >> 20) >= prefix12 in ascending b order; state[4]=cnt, state[5]=ovf.
                let p = Push::new().addr(sc).addr(sc).addr(state_a).addr(cand_a).u32(pos).u32(ns).u32(st);
                self.g.dispatch("itopk_compact", &p, m_n as u32);
                self.g.barrier();
                // Rounds 1-2 over cand only, with full-cb fallback on overflow.
                let p = Push::new().addr(sc).addr(state_a).addr(cand_a).u32(pos).u32(ns).u32(st);
                self.g.dispatch("itopk_refine", &p, m_n as u32);
                self.g.barrier();
                let p = Push::new().addr(sc).addr(cand_a).addr(sel).addr(state_a).u32(pos).u32(ns).u32(st);
                self.g.dispatch("itopk_select_compact", &p, m_n as u32);
                self.g.barrier();
            } else {
                for &(round, shift, bits) in &[(0u32, 20u32, 12u32), (1, 8, 12), (2, 0, 8)] {
                    let p = Push::new().addr(sc).addr(hist_a).addr(state_a).u32(pos).u32(ns).u32(st).u32(pc).u32(shift).u32(bits).u32(round);
                    self.g.dispatch2("itopk_hist", &p, pc, m_n as u32);
                    self.g.barrier();
                    let p = Push::new().addr(hist_a).addr(state_a).u32(pos).u32(ns).u32(pc).u32(shift).u32(bits).u32(round);
                    self.g.dispatch("itopk_merge", &p, m_n as u32);
                    self.g.barrier();
                }
                let p = Push::new().addr(sc).addr(sel).addr(state_a).u32(pos).u32(ns).u32(st);
                self.g.dispatch("itopk_select", &p, m_n as u32);
                self.g.barrier();
            }
        } else {
            let p = Push::new().addr(sc).addr(sel).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
            self.g.dispatch("idx_topk", &p, m_n as u32);
            self.g.barrier();
        }
    }

}
