use super::*;

mod kv_dedup_tests {
    use super::*;

    #[test]
    fn host_kv_block_cache_layout_and_remap() {
        assert_eq!(KV_DEDUP_SLOTS * 4, ZT * (NSEL * 4 + 4));
        assert!(KV_DEDUP_SLOTS < (1usize << 13));
        assert_eq!((KV_DEDUP_EPOCH_MAX << 13) | ((1u32 << 13) - 1), u32::MAX);
        let sub = ZT;
        let slots = sub * (NSEL + 1);
        let pos0 = 100_000usize;
        let sels: Vec<Vec<u32>> = (0..sub)
            .map(|tk| (0..NSEL).map(|j| (((pos0 + tk) >> 2) - 1 - ((j * 7 + tk * 3) % 600)) as u32).collect())
            .collect();
        let epoch = 7u32;
        let mut entries: HashMap<u32, u32> = HashMap::new();
        let mut uniq = vec![u32::MAX; KV_DEDUP_SLOTS];
        let mut remap = vec![0u32; KV_DEDUP_SLOTS];
        let mut block_of = vec![0u32; slots];
        for tk in 0..sub {
            for j in 0..=NSEL {
                let idx = tk * (NSEL + 1) + j;
                block_of[idx] = if j < NSEL { sels[tk][j] } else { ((pos0 + tk) >> 2) as u32 };
            }
        }
        // Pass 0: atomicMax per request; later (larger) request idx wins each block.
        for idx in 0..slots {
            let b = block_of[idx];
            let want = (epoch << 13) | idx as u32;
            let e = entries.entry(b).or_insert(0);
            *e = (*e).max(want);
        }
        // Pass 1: plain load after barrier; write remap and uniq for every idx.
        let mut winners = 0usize;
        for idx in 0..slots {
            let b = block_of[idx];
            let slot = (entries[&b] & 0x1fff) as usize;
            assert_eq!((entries[&b] >> 13), epoch);
            remap[idx] = slot as u32;
            uniq[idx] = if slot == idx {
                winners += 1;
                b
            } else {
                u32::MAX
            };
        }
        assert!(winners <= slots);
        assert_eq!(uniq.iter().filter(|&&v| v != u32::MAX).count(), winners);
        for idx in 0..slots {
            assert_eq!(uniq[remap[idx] as usize], block_of[idx]);
        }
        for tk in 0..sub {
            let pos = pos0 + tk;
            let cb = (pos >> 2) as u32;
            let rb = tk * (NSEL + 1);
            for jx in 0..(NSEL * 4 + (pos & 3) + 1) {
                let (slot, r) = if jx < NSEL * 4 {
                    (remap[rb + (jx >> 2)], (jx & 3) as u32)
                } else {
                    (remap[rb + NSEL], (jx - NSEL * 4) as u32)
                };
                let orig = if jx < NSEL * 4 {
                    sels[tk][jx >> 2] * 4 + (jx & 3) as u32
                } else {
                    cb * 4 + (jx - NSEL * 4) as u32
                };
                assert_eq!(uniq[slot as usize] * 4 + r, orig);
            }
        }
    }
}


#[cfg(test)]
mod expert_cache_tests {
    use super::*;

    const NE: usize = 4;
    const NL: usize = 8;

    /// Four light (~876 KiB) and four heavy (~1350 KiB) layers, 1.54x spread.
    fn sizes() -> Vec<[usize; 3]> {
        (0..NL)
            .map(|l| {
                let total = if l < 4 { 876 * 1024 } else { 1350 * 1024 };
                [total / 2, total / 4, total / 4]
            })
            .collect()
    }

    fn layout(sizes: &[[usize; 3]]) -> (Vec<u64>, Vec<usize>) {
        let ls: Vec<u64> = sizes.iter().map(|s| (s.iter().sum::<usize>() as u64 + 255) & !255).collect();
        let mut cs = ls.clone();
        cs.sort_unstable();
        cs.dedup();
        let lc = ls.iter().map(|s| cs.iter().position(|x| x == s).unwrap()).collect();
        (cs, lc)
    }

    #[test]
    fn density_ranks_hits_per_mib_not_raw_counts() {
        let sz = sizes();
        let heavy = 4 * NE;
        let light = 1;
        let mut counts = vec![0.0; NL * NE];
        counts[heavy] = 30.0;
        counts[light] = 20.0;
        let heavy_mib = expert_slot_bytes(&sz, heavy / NE) as f32 / ((1u64 << 20) as f32);
        assert!((heavy_mib - 1350.0 / 1024.0).abs() < 1e-6);
        assert!((expert_density(&counts, &sz, NE, heavy) - 30.0 / heavy_mib).abs() < 1e-4);
        assert!(counts[heavy] > counts[light]);
        assert!(expert_density(&counts, &sz, NE, light) > expert_density(&counts, &sz, NE, heavy));
    }

    #[test]
    fn warm_picks_prefer_higher_density_across_slot_classes() {
        let sz = sizes();
        let (cs, lc) = layout(&sz);
        assert_eq!(cs.len(), 2);
        let heavy = 4 * NE;
        let light = 1;
        let mut counts = vec![0.0; NL * NE];
        counts[heavy] = 30.0;
        counts[light] = 20.0;
        let dense = vec![false; NL];
        let slot_of = HashMap::new();
        // One free slot of each class; a single pick must go to the denser expert.
        let free = vec![vec![0], vec![4]];
        let (picks, ahead) = warm_picks(&counts, &sz, NE, &dense, &lc, &slot_of, 1, free.clone());
        assert_eq!(picks, vec![(light, 0)]);
        assert_eq!(ahead, vec![heavy]);
        assert_eq!(picks, warm_picks(&counts, &sz, NE, &dense, &lc, &slot_of, 1, free).0);
        // Slot class invariant: each pick sits in its layer's class.
        for &(k, s) in &picks {
            assert_eq!(lc[k / NE], cs.iter().position(|&x| x == expert_slot_bytes(&sz, k / NE)).unwrap());
            assert_eq!(cs[lc[k / NE]] as usize, expert_slot_bytes(&sz, k / NE) as usize);
            assert_eq!(s / 4, lc[k / NE]);
        }
    }

    #[test]
    fn eviction_picks_lowest_hits_per_mib() {
        let sz = sizes();
        let slot_class = vec![0, 1, 1];
        let light = 1;
        let heavy = 4 * NE;
        let mut counts = vec![0.0; NL * NE];
        counts[light] = 25.0;
        counts[heavy] = 30.0;
        let owner = vec![Some(light), Some(heavy), Some(KV_OWN)];
        let victim = density_victim(&owner, &counts, &sz, NE, |s, _| slot_class[s] == 0 || slot_class[s] == 1);
        let want_d = expert_density(&counts, &sz, NE, heavy);
        assert_eq!(victim, Some((1, want_d)));
        // Raw-count minimum would have evicted the light slot (25 < 30).
        assert!(counts[light] < counts[heavy]);
        assert!(want_d < expert_density(&counts, &sz, NE, light));
        // KV_OWN is never evicted, and equal densities break by lowest slot index.
        let mut tied = vec![0.0; NL * NE];
        tied[light] = 25.0;
        tied[heavy] = 25.0 * (expert_slot_bytes(&sz, heavy / NE) as f32) / (expert_slot_bytes(&sz, light / NE) as f32);
        assert_eq!(density_victim(&owner, &tied, &sz, NE, |_, _| true), Some((0, expert_density(&tied, &sz, NE, light))));
    }

    #[test]
    fn trade_margin_matches_counts_hysteresis_within_class() {
        let sz = sizes();
        let mut counts = vec![0.0; NL * NE];
        counts[4 * NE] = 30.0;
        counts[4 * NE + 1] = 20.0;
        let mib = expert_slot_bytes(&sz, 4) as f32 / ((1u64 << 20) as f32);
        let vc = expert_density(&counts, &sz, NE, 4 * NE);
        let cnt = expert_density(&counts, &sz, NE, 4 * NE + 1);
        let (times, plus) = (1.5, 0.5);
        assert_eq!(vc * times + plus / mib >= cnt, counts[4 * NE] * times + plus >= counts[4 * NE + 1]);
    }

    #[test]
    fn lmx_decay_parsing_and_clamping() {
        assert_eq!(decay_parse(None), 0.995);
        assert_eq!(decay_parse(Some(" 0.999 ")), 0.999);
        assert_eq!(decay_parse(Some("0.9")), 0.9);
        assert_eq!(decay_parse(Some("1.0")), 1.0);
        assert_eq!(decay_parse(Some("0.5")), 0.9);
        assert_eq!(decay_parse(Some("2.0")), 1.0);
        for v in ["", "nan", "inf", "-inf", "junk"] {
            assert_eq!(decay_parse(Some(v)), 0.995, "expected default decay for {v:?}");
        }
    }

    #[test]
    fn lmx_nested_switch_parsing() {
        assert!(!nested_parse(None));
        for v in ["", "0", "false", "OFF", " no "] {
            assert!(!nested_parse(Some(v)), "expected off for {v:?}");
        }
        for v in ["1", "true", "on", " TRUE ", "On"] {
            assert!(nested_parse(Some(v)), "expected on for {v:?}");
        }
    }

    #[test]
    fn nested_warm_picks_place_smaller_expert_in_larger_free_slot() {
        let sz = sizes();
        let (cs, lc) = layout(&sz);
        let dense = vec![false; NL];
        let slot_of = HashMap::new();
        let mut counts = vec![0.0; NL * NE];
        counts[1] = 20.0;
        counts[4 * NE] = 5.0;

        // Only a big free slot: exact classes cannot place the hot light expert
        // and fall back to the cold heavy expert; nested picks the light one.
        let free = vec![vec![], vec![4]];
        assert_eq!(warm_picks_w(&|k| counts[k], &sz, NE, &dense, &lc, &slot_of, 1, free.clone()).0, vec![(4 * NE, 4)]);
        let (picks, _) = warm_picks_nested_w(&|k| counts[k], NE, &dense, &lc, &slot_of, 1, free);
        assert_eq!(picks, vec![(1, 4)]);
        assert!(cs[1] >= expert_slot_bytes(&sz, 1));
        assert_eq!(slot_density_w(&|k| counts[k], 1, cs[1]), counts[1] / (cs[1] as f32 / ((1u64 << 20) as f32)));

        // Both slots free: smallest class upward keeps slot 0 for the light expert.
        counts[4 * NE] = 30.0;
        let (picks, ahead) = warm_picks_nested_w(&|k| counts[k], NE, &dense, &lc, &slot_of, 2, vec![vec![0], vec![4]]);
        assert_eq!(picks, vec![(1, 0), (4 * NE, 4)]);
        assert!(ahead.iter().all(|&k| k != 1 && k != 4 * NE));
    }

    #[test]
    fn nested_victim_density_uses_occupied_slot_bytes() {
        let sz = sizes();
        let (cs, _) = layout(&sz);
        let light = 1;
        let heavy = 4 * NE;
        let mut counts = vec![0.0; NL * NE];
        counts[light] = 25.0;
        counts[heavy] = 30.0;
        let slot_class = vec![0, 1, 1];
        // Light expert nested in a big slot (1), heavy expert in a big slot (2).
        let owner = vec![None, Some(light), Some(heavy)];
        let victim = density_victim_nested_w(&owner, &|k| counts[k], &slot_class, &cs, |_, _| true);
        assert_eq!(victim, Some((1, slot_density_w(&|k| counts[k], light, cs[1]))));
        // Candidate size would have ranked heavy (30/1.32 < 25/0.86) as the victim.
        assert!(victim.unwrap().1 < slot_density_w(&|k| counts[k], heavy, cs[1]));
        // KV_OWN is never evicted.
        let owner = vec![Some(KV_OWN), Some(light), Some(heavy)];
        assert_eq!(density_victim_nested_w(&owner, &|k| counts[k], &slot_class, &cs, |_, _| true), victim);
    }

    #[test]
    fn nested_hysteresis_compares_occupied_slot_density() {
        let sz = sizes();
        let (cs, _) = layout(&sz);
        let bytes = cs[1];
        let mib = bytes as f32 / ((1u64 << 20) as f32);
        let w = |k| if k == 0 { 20.0 } else { 10.0 };
        let vc = slot_density_w(&w, 1, bytes);
        let cnt = slot_density_w(&w, 0, bytes);
        let margin = 4.0 / mib;
        assert!(vc * 1.5 + margin < cnt);
        assert_eq!(vc * 1.5 + margin >= cnt, w(1) * 1.5 + 4.0 >= w(0));
    }

    #[test]
    fn lcnu_env_parsing_defaults_off() {
        assert!(!lcnu_parse(None));
        for v in ["", "0", "false", "OFF", " no "] {
            assert!(!lcnu_parse(Some(v)), "expected off for {v:?}");
        }
        for v in ["1", "true", "on", " TRUE ", "On"] {
            assert!(lcnu_parse(Some(v)), "expected on for {v:?}");
        }
        assert_eq!(lcnu_scale_parse(None), 64.0);
        assert_eq!(lcnu_scale_parse(Some(" 128 ")), 128.0);
        for v in ["", "0", "-1", "nan", "inf", "junk"] {
            assert_eq!(lcnu_scale_parse(Some(v)), 64.0, "expected default scale for {v:?}");
        }
    }

    #[test]
    fn lcnu_observation_counts_distinct_experts_once_per_visit() {
        let mut ema = vec![0.0; NL * NE];
        let mut freq = vec![0.0; NL * NE];
        let mut visits = vec![0.0; NL];
        let mut once = vec![false; NE];
        // Duplicate routed ids within one layer visit (e.g. wide verify rows) count once.
        for _ in 0..10 {
            lcnu_observe(&mut ema, &mut freq, &mut visits, &mut once, 0, NE, [0, 0, 0, 0]);
        }
        assert_eq!(visits[0], 10.0);
        assert_eq!(freq[0], 10.0);
        assert!((ema[0] - (1.0 - 0.7f32.powi(10))).abs() < 1e-4);
        assert_eq!(freq[1], 0.0);
        assert_eq!(ema[1], 0.0);
        assert_eq!(visits[1], 0.0);
        // Unrouted experts decay by (1 - alpha) on every visit.
        for _ in 0..10 {
            lcnu_observe(&mut ema, &mut freq, &mut visits, &mut once, 0, NE, [1]);
        }
        assert!((ema[0] - 0.7f32.powi(10) * (1.0 - 0.7f32.powi(10))).abs() < 1e-4);
        assert!(ema[1] > ema[0]);
        assert_eq!(freq[1], 10.0);
        assert_eq!(visits[0], 20.0);
    }

    #[test]
    fn lcnu_prob_favors_frequent_recent_expert_over_rare_cold() {
        let mut ema = vec![0.0; NL * NE];
        let mut freq = vec![0.0; NL * NE];
        let mut visits = vec![0.0; NL];
        let mut once = vec![false; NE];
        let prior = 1.0 / NE as f32;
        let scale = lcnu_scale_parse(None);
        for i in 0..40 {
            if i >= 30 {
                lcnu_observe(&mut ema, &mut freq, &mut visits, &mut once, 2, NE, [0, 3]);
            } else {
                lcnu_observe(&mut ema, &mut freq, &mut visits, &mut once, 2, NE, [1, 0]);
            }
        }
        let hot = lcnu_prob(ema[2 * NE], freq[2 * NE], visits[2], prior);
        let cold = lcnu_prob(ema[2 * NE + 2], freq[2 * NE + 2], visits[2], prior);
        assert!(hot > cold);
        assert!(hot * scale > 0.5);
        // An expert that was hot long ago but is now cold has lower EMA than the recent one.
        assert!(ema[2 * NE] > ema[2 * NE + 2]);
        assert!(freq[2 * NE] > freq[2 * NE + 2]);
    }

    #[test]
    fn lcnu_victim_warm_picks_and_hysteresis_use_probability_per_mib() {
        let sz = sizes();
        let (_, lc) = layout(&sz);
        let prior = 1.0 / NE as f32;
        let scale = lcnu_scale_parse(None);
        let (mut ema, mut freq, mut visits, mut once) = (vec![0.0; NL * NE], vec![0.0; NL * NE], vec![0.0; NL], vec![false; NE]);
        for _ in 0..30 {
            lcnu_observe(&mut ema, &mut freq, &mut visits, &mut once, 0, NE, [1, 2]);
            lcnu_observe(&mut ema, &mut freq, &mut visits, &mut once, 4, NE, [1]);
        }
        let w = |k| lcnu_prob(ema[k], freq[k], visits[k / NE], prior) * scale;
        // Resident heavy slots: cold 4*NE vs hot 4*NE+1, plus a light hot slot.
        let owner = vec![Some(1), Some(4 * NE), Some(4 * NE + 1)];
        let victim = density_victim_w(&owner, &w, &sz, NE, |s, _| s > 0);
        assert_eq!(victim.map(|(s, _)| s), Some(1));
        let heavy_mib = expert_slot_bytes(&sz, 4) as f32 / ((1u64 << 20) as f32);
        let vc = expert_density_w(&w, &sz, NE, 4 * NE);
        let cnt = expert_density_w(&w, &sz, NE, 4 * NE + 1);
        assert!(vc < cnt);
        // Hysteresis in weight units: times=1.5, plus=0.5 (same class ⇒ same MiB).
        assert_eq!(vc * 1.5 + 0.5 / heavy_mib >= cnt, w(4 * NE) * 1.5 + 0.5 >= w(4 * NE + 1));
        // Warm picks put the high-p/MiB expert first, respecting slot class.
        let dense = vec![false; NL];
        let slot_of = HashMap::new();
        let free = vec![vec![0], vec![4]];
        let (picks, ahead) = warm_picks_w(&w, &sz, NE, &dense, &lc, &slot_of, 1, free);
        assert_eq!(picks, vec![(1, 0)]);
        assert!(!ahead.is_empty());
        let (_, order) = warm_picks_w(&w, &sz, NE, &dense, &lc, &slot_of, NL * NE, vec![Vec::new(), Vec::new()]);
        let hot_pos = order.iter().position(|&k| k == 4 * NE + 1).unwrap();
        let cold_pos = order.iter().position(|&k| k == 4 * NE).unwrap();
        assert!(hot_pos < cold_pos, "hot heavy expert must precede cold heavy expert");
    }

    #[test]
    fn lcnu_set_usage_seeds_ema_freq_and_visits() {
        let mut v = vec![0.0; NL * NE];
        v[1] = 30.0;
        v[2] = 10.0;
        let (mut ema, mut freq, mut visits) = (vec![0.0; NL * NE], vec![0.0; NL * NE], vec![0.0; NL]);
        lcnu_seed(&v, &mut ema, &mut freq, &mut visits, NL, NE);
        assert_eq!(visits[0], 40.0);
        assert_eq!(freq[1], 30.0);
        assert_eq!(freq[2], 10.0);
        assert!((ema[1] - 0.75).abs() < 1e-6);
        assert!((ema[2] - 0.25).abs() < 1e-6);
        assert_eq!(visits[4], 1.0);
        let prior = 1.0 / NE as f32;
        assert!(lcnu_prob(ema[1], freq[1], visits[0], prior) > lcnu_prob(ema[3], freq[3], visits[0], prior));
        // Zero-usage layer still gets a positive prior-backed probability.
        assert!(lcnu_prob(ema[4 * NE], freq[4 * NE], visits[4], prior) > 0.0);
    }
}

#[cfg(test)]
mod topk_tests {
    use super::*;

    const OLD_PASSES: [(u32, u32); 4] = [(24, 8), (16, 8), (8, 8), (0, 8)];
    const NEW_PASSES: [(u32, u32); 3] = [(20, 12), (8, 12), (0, 8)];

    fn radix_select(keys: &[u32], nsel: usize, passes: &[(u32, u32)]) -> (u32, u32) {
        let mut prefix = 0u32;
        let mut mask = 0u32;
        let mut want = nsel as u32;
        for &(shift, bits) in passes {
            let nbins = 1usize << bits;
            let bmask = nbins as u32 - 1;
            let mut hist = vec![0u32; nbins];
            for &u in keys {
                if (u & mask) == prefix {
                    hist[((u >> shift) & bmask) as usize] += 1;
                }
            }
            let mut cum = 0u32;
            let mut found = false;
            for bin in (0..nbins).rev() {
                let c = hist[bin];
                if cum + c >= want {
                    want -= cum;
                    prefix |= (bin as u32) << shift;
                    mask |= bmask << shift;
                    found = true;
                    break;
                }
                cum += c;
            }
            assert!(found, "no bin chosen");
        }
        (prefix, want)
    }

    fn select_seq(keys: &[u32], nsel: usize, thr: u32, keep_eq: u32) -> Vec<u32> {
        let gt_total = nsel - keep_eq as usize;
        let mut sel = vec![0u32; nsel];
        let (mut ngt, mut neq) = (0u32, 0u32);
        for (b, &u) in keys.iter().enumerate() {
            if u > thr {
                sel[ngt as usize] = b as u32;
                ngt += 1;
            } else if u == thr {
                let e = neq;
                neq += 1;
                if e < keep_eq {
                    sel[gt_total + e as usize] = b as u32;
                }
            }
        }
        assert_eq!(ngt as usize, gt_total);
        assert!(neq >= keep_eq);
        sel
    }

    fn check(name: &str, scores: &[f32]) {
        let keys: Vec<u32> = scores.iter().map(|&s| s.max(0.0).to_bits()).collect();
        let (ot, ok) = radix_select(&keys, NSEL, &OLD_PASSES);
        let (nt, nk) = radix_select(&keys, NSEL, &NEW_PASSES);
        assert_eq!((ot, ok), (nt, nk), "{name}: thr/keep_eq mismatch");
        let os = select_seq(&keys, NSEL, ot, ok);
        let ns = select_seq(&keys, NSEL, nt, nk);
        assert_eq!(os, ns, "{name}: selected indices/order mismatch");
        // Selected set must be the top-NSEL keys (count of strictly greater == NSEL - keep_eq).
        let sel_keys: Vec<u32> = os.iter().map(|&i| keys[i as usize]).collect();
        let mut sorted = sel_keys.clone();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let mut all = keys.clone();
        all.sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(sorted, all[..NSEL], "{name}: not top-NSEL");
        assert_eq!(sorted.iter().filter(|&&u| u > ot).count(), NSEL - ok as usize);
    }

    fn lcg(state: &mut u64) -> u32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    #[test]
    fn split_radix_matches_old_4x8() {
        assert_eq!(NSEL, 512);
        // Early-exit condition: pos>>2 <= NSEL leaves sel untouched in both variants.
        for pos in 0..=(NSEL * 4 + 3) {
            assert_eq!((pos >> 2) <= NSEL, (pos / 4) <= NSEL);
        }
        // Basic varying lengths, including ties, zeros and negative scores.
        for &cb in &[NSEL + 1, NSEL + 2, 700, 1000, 4096, 12500] {
            let mut s = 0x1234_5678_9abc_def0u64 ^ cb as u64;
            let scores: Vec<f32> = (0..cb).map(|_| {
                let r = lcg(&mut s);
                match r % 7 {
                    0 => 0.0,
                    1 => -((r % 1000) as f32) * 0.01,
                    2 => (r % 5) as f32 * 0.25,
                    _ => f32::from_bits(0x3f00_0000 | (r & 0x007f_ffff)),
                }
            }).collect();
            check(&format!("mixed cb={cb}"), &scores);
        }
        // All equal / all zero / all negative (clamped to zero).
        for &(name, val) in &[("all_zero", 0.0f32), ("all_neg", -1.5f32), ("all_pos", 0.125f32)] {
            let scores = vec![val; 3000];
            check(name, &scores);
        }
        // Tie-heavy: values from a tiny set so many ties straddle threshold.
        for &v in &[0.0f32, 0.5, 1.0, 2.0, 4.0] {
            let mut s = 0xdead_beef_0000_0000u64 ^ v.to_bits() as u64;
            let scores: Vec<f32> = (0..2500).map(|_| {
                let r = lcg(&mut s);
                v * ((r % 8) as f32) / 8.0
            }).collect();
            check(&format!("ties v={v}"), &scores);
        }
        // Higher-bit patterns exercising both 12-bit rounds.
        let mut s = 0x0123_4567_89ab_cdefu64;
        let scores: Vec<f32> = (0..50000).map(|_| {
            let r = lcg(&mut s);
            let exp = 100 + (r % 40);
            f32::from_bits((exp << 23) | (lcg(&mut s) & 0x007f_ffff))
        }).collect();
        check("wide exponents 50000", &scores);
    }

    #[test]
    fn topk_pcount_adaptive() {
        for m_n in 1..=8 {
            for cb in [512usize, 4095, 4096, 16383, 16384, 98_304, 131_072, 262_144] {
                let p = GpuModel::topk_pcount(cb, m_n, None);
                assert!(p >= 1 && m_n * p <= 64);
            }
        }
        assert_eq!(GpuModel::topk_pcount(1024, 1, None), 4);
        assert_eq!(GpuModel::topk_pcount(8192, 1, None), 8);
        assert_eq!(GpuModel::topk_pcount(98_304, 1, None), 16);
        assert_eq!(GpuModel::topk_pcount(98_304, 8, None), 8);
        assert_eq!(GpuModel::topk_pcount(98_304, 1, Some(32)), 32);
        assert_eq!(GpuModel::topk_pcount(98_304, 8, Some(32)), 8);
        assert_eq!(GpuModel::topk_pcount(98_304, 1, Some(0)), 1);
        assert_eq!(GpuModel::topk_pcount(1024, 1, Some(64)), 64);
    }

    fn radix_select_split(keys: &[u32], nsel: usize, passes: &[(u32, u32)], p: usize) -> (u32, u32) {
        assert!(p >= 1);
        let cb = keys.len();
        let mut prefix = 0u32;
        let mut mask = 0u32;
        let mut want = nsel as u32;
        for &(shift, bits) in passes {
            let nbins = 1usize << bits;
            let bmask = nbins as u32 - 1;
            let mut parts = vec![vec![0u32; nbins]; p];
            for s in 0..p {
                let begin = cb * s / p;
                let end = cb * (s + 1) / p;
                for &u in &keys[begin..end] {
                    if (u & mask) == prefix {
                        parts[s][((u >> shift) & bmask) as usize] += 1;
                    }
                }
            }
            let tot: Vec<u32> = (0..nbins).map(|b| (0..p).map(|s| parts[s][b]).sum()).collect();
            let chunk = nbins >> 8;
            let csum: Vec<u32> = (0..256).map(|c| tot[c * chunk..(c + 1) * chunk].iter().sum()).collect();
            let mut cum = 0u32;
            let mut found = false;
            for c in (0..256).rev() {
                if cum + csum[c] >= want {
                    for j in (0..chunk).rev() {
                        let bin = c * chunk + j;
                        let t = tot[bin];
                        if cum + t >= want {
                            want -= cum;
                            prefix |= (bin as u32) << shift;
                            mask |= bmask << shift;
                            found = true;
                            break;
                        }
                        cum += t;
                    }
                    break;
                }
                cum += csum[c];
            }
            assert!(found, "no bin chosen");
        }
        (prefix, want)
    }

    #[test]
    fn split_radix_merge_any_pcount() {
        for &cb in &[NSEL + 1, 700, 3000, 12500] {
            let mut s = 0x5eed_1234_5678_9abcu64 ^ cb as u64;
            let keys: Vec<u32> = (0..cb).map(|_| {
                let r = lcg(&mut s);
                match r % 6 {
                    0 => 0u32,
                    1 => f32::from_bits(0x3f00_0000 | (r & 0x0000_ffff)).max(0.0).to_bits(),
                    _ => f32::from_bits(0x3f80_0000 | (r & 0x007f_ffff)).max(0.0).to_bits(),
                }
            }).collect();
            let want = radix_select(&keys, NSEL, &NEW_PASSES);
            for p in [1usize, 2, 3, 4, 8, 16, 32] {
                assert_eq!(radix_select_split(&keys, NSEL, &NEW_PASSES, p), want, "cb={cb} p={p}");
            }
        }
    }

    fn radix_pass(keys: &[u32], want: u32, prefix: u32, mask: u32, shift: u32, bits: u32) -> (u32, u32) {
        let nbins = 1usize << bits;
        let bmask = nbins as u32 - 1;
        let mut hist = vec![0u32; nbins];
        for &u in keys {
            if (u & mask) == prefix {
                hist[((u >> shift) & bmask) as usize] += 1;
            }
        }
        let (mut cum, want) = (0u32, want);
        for b in (0..nbins).rev() {
            let c = hist[b];
            if cum + c >= want {
                return (prefix | ((b as u32) << shift), want - cum);
            }
            cum += c;
        }
        panic!("no bin chosen");
    }

    // CPU model of itopk_compact + itopk_refine + itopk_select_compact.
    fn compact_select(keys: &[u32], nsel: usize, cap: usize) -> (u32, u32, Vec<u32>, bool) {
        let (shift0, bits0) = NEW_PASSES[0];
        let (mut prefix, mut want, mut mask) = (0u32, nsel as u32, 0u32);
        (prefix, want) = radix_pass(keys, want, prefix, mask, shift0, bits0);
        mask |= ((1u32 << bits0) - 1) << shift0;
        let p12 = prefix >> 20;
        let cand: Vec<(u32, u32)> = keys.iter().enumerate()
            .filter(|&(_, &u)| (u >> 20) >= p12)
            .map(|(b, &u)| (u, b as u32))
            .collect();
        let ovf = cand.len() > cap;
        let work: Vec<u32> = if ovf { keys.to_vec() } else { cand.iter().map(|&(u, _)| u).collect() };
        for &(shift, bits) in &NEW_PASSES[1..] {
            (prefix, want) = radix_pass(&work, want, prefix, mask, shift, bits);
            mask |= ((1u32 << bits) - 1) << shift;
        }
        let (thr, keep_eq) = (prefix, want);
        let gt_total = nsel - keep_eq as usize;
        let mut sel = vec![0u32; nsel];
        let (mut ngt, mut neq) = (0usize, 0usize);
        let scan: Vec<(u32, u32)> = if ovf {
            keys.iter().enumerate().map(|(b, &u)| (u, b as u32)).collect()
        } else {
            cand
        };
        for (u, b) in scan {
            if u > thr {
                sel[ngt] = b;
                ngt += 1;
            } else if u == thr {
                if neq < keep_eq as usize {
                    sel[gt_total + neq] = b;
                }
                neq += 1;
            }
        }
        assert_eq!(ngt, gt_total);
        assert!(neq >= keep_eq as usize);
        (thr, keep_eq, sel, ovf)
    }

    #[test]
    fn compact_radix_and_overflow_match_legacy() {
        let mut saw_compact = false;
        let mut saw_overflow = false;
        for &cap in &[TOPK_CAP, 600, NSEL] {
            for &cb in &[NSEL + 1, 700, 1000, 4096, 12500, 20000] {
                let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ ((cb as u64) << 32) ^ (cap as u64);
                let keys: Vec<u32> = (0..cb).map(|_| {
                    let r = lcg(&mut s);
                    match r % 7 {
                        0 => 0.0f32,
                        1 => -((r % 1000) as f32) * 0.01,
                        2 => (r % 5) as f32 * 0.25,
                        3 => f32::from_bits(0x3f00_0000 | (r & 0x0000_ffff)),
                        _ => f32::from_bits(((100 + (r % 40)) << 23) | (lcg(&mut s) & 0x007f_ffff)),
                    }.max(0.0).to_bits()
                }).collect();
                let (ot, ok) = radix_select(&keys, NSEL, &NEW_PASSES);
                let expected = select_seq(&keys, NSEL, ot, ok);
                let (ct, ck, csel, ovf) = compact_select(&keys, NSEL, cap);
                let cand_count = keys.iter().filter(|&&u| (u >> 20) >= (ot >> 20)).count();
                assert_eq!(ovf, cand_count > cap, "cb={cb} cap={cap}");
                assert_eq!((ct, ck), (ot, ok), "thr/keep_eq cb={cb} cap={cap}");
                assert_eq!(csel, expected, "selected cb={cb} cap={cap} ovf={ovf}");
                saw_compact |= !ovf;
                saw_overflow |= ovf;
            }
        }
        // All-equal / all-zero: worst-case compaction overflow.
        let keys = vec![0.5f32.to_bits(); 8000];
        let (ot, ok) = radix_select(&keys, NSEL, &NEW_PASSES);
        let expected = select_seq(&keys, NSEL, ot, ok);
        let (ct, ck, csel, ovf) = compact_select(&keys, NSEL, TOPK_CAP);
        assert!(ovf);
        assert_eq!((ct, ck, csel), (ot, ok, expected));
        assert!(saw_compact && saw_overflow);
    }

    #[test]
    fn compact_aligned_scan_covers_every_block_once() {
        for stride in 1usize..=16 {
            for tk in 0..4usize {
                let base = tk * stride;
                for cb in 1..=40usize {
                    let first_w = (base + 3) & !3;
                    let pad = first_w - base;
                    let last_w = (base + cb) & !3;
                    let n4 = if last_w > first_w { (last_w - first_w) >> 2 } else { 0 };
                    let tail_b = if n4 > 0 { last_w - base } else { pad };
                    let mut seen = vec![0u32; cb];
                    for b in 0..pad.min(cb) {
                        seen[b] += 1;
                    }
                    for q in 0..n4 {
                        for j in 0..4 {
                            let b = pad + q * 4 + j;
                            if b < cb {
                                seen[b] += 1;
                            }
                        }
                    }
                    for b in tail_b..cb {
                        seen[b] += 1;
                    }
                    assert!(seen.iter().all(|&c| c == 1), "stride={stride} tk={tk} cb={cb}");
                }
            }
        }
    }
}


#[cfg(test)]
mod kvc_tests {
    use super::*;

    fn set_base(gid: u32, p: usize) -> usize {
        let mut h = gid.wrapping_mul(2654435761);
        h ^= h >> 16;
        (h as usize & (p / 4 - 1)) * 4
    }

    struct Cache {
        p: usize,
        tag: Vec<u32>,
        ver: Vec<u32>,
        lru: Vec<u32>,
        pin: Vec<u32>,
        tasks: Vec<[u32; 2]>,
        overflow: u32,
        hits: u32,
    }

    impl Cache {
        fn new(p: usize) -> Cache {
            Cache { p, tag: vec![0; p], ver: vec![0; p], lru: vec![0; p], pin: vec![0; p], tasks: Vec::new(), overflow: 0, hits: 0 }
        }
        /// CPU mirror of kvc_lookup for a single lookup call (all three phases, serialized).
        fn lookup(&mut self, lidx: u32, nblk: u32, blocks: &[u32], gen: &[u32], step: u32, pin: u32) -> Vec<u32> {
            let nsel = blocks.len();
            let mut remap = vec![u32::MAX; nsel];
            let mut pending: Vec<usize> = Vec::new();
            // phase 0: hit scan
            for (j, &b) in blocks.iter().enumerate() {
                let gid = lidx * nblk + b;
                let g = gen[gid as usize];
                let base = set_base(gid, self.p);
                let mut hit = false;
                for w in 0..4 {
                    if self.tag[base + w] == gid + 1 && self.ver[base + w] == g {
                        remap[j] = (base + w) as u32;
                        self.lru[base + w] = step;
                        self.pin[base + w] = pin;
                        self.hits += 1;
                        hit = true;
                        break;
                    }
                }
                if !hit {
                    pending.push(j);
                }
            }
            // phase 1: claim
            let mut still: Vec<usize> = Vec::new();
            for j in pending {
                let b = blocks[j];
                let gid = lidx * nblk + b;
                let g = gen[gid as usize];
                let base = set_base(gid, self.p);
                // reuse a claim already made in this call
                let mut done = false;
                for w in 0..4 {
                    if self.pin[base + w] == pin && self.tag[base + w] == gid + 1 {
                        remap[j] = (base + w) as u32;
                        done = true;
                        break;
                    }
                }
                if done {
                    continue;
                }
                let mut best = 4usize;
                let mut best_rank = 3u32;
                let mut best_lru = u32::MAX;
                for w in 0..4 {
                    let t = self.tag[base + w];
                    if t == 0xFFFFFFFF || self.pin[base + w] == pin {
                        continue;
                    }
                    let rank = if t == 0 {
                        0
                    } else if (t - 1) / nblk == lidx {
                        1
                    } else {
                        2
                    };
                    let lr = self.lru[base + w];
                    if rank < best_rank || (rank == best_rank && rank != 0 && lr < best_lru) {
                        best = w;
                        best_rank = rank;
                        best_lru = lr;
                    }
                }
                if best == 4 {
                    still.push(j);
                    continue;
                }
                let slot = base + best;
                self.tag[slot] = gid + 1;
                self.ver[slot] = g;
                self.lru[slot] = step;
                self.pin[slot] = pin;
                remap[j] = slot as u32;
                self.tasks.push([slot as u32, b]);
            }
            // phase 2: resolve
            for j in still {
                let b = blocks[j];
                let gid = lidx * nblk + b;
                let g = gen[gid as usize];
                let base = set_base(gid, self.p);
                let mut done = false;
                for w in 0..4 {
                    if self.tag[base + w] == gid + 1 && self.ver[base + w] == g {
                        remap[j] = (base + w) as u32;
                        self.lru[base + w] = step;
                        self.pin[base + w] = pin;
                        done = true;
                        break;
                    }
                }
                if done {
                    continue;
                }
                let slot = self.p as u32 + 8 + self.overflow;
                self.overflow += 1;
                remap[j] = slot;
                self.tasks.push([slot, b]);
            }
            remap
        }
    }

    #[test]
    fn kvc_geometry_and_capacity() {
        assert_eq!(kvc_blocks_spec(None), 8192);
        assert_eq!(kvc_blocks_spec(Some("4096")), 4096);
        assert_eq!(kvc_blocks_spec(Some("1024")), 1024);
        assert_eq!(kvc_blocks_spec(Some("1000")), 8192);
        assert_eq!(kvc_blocks_spec(Some("3000")), 8192);
        assert_eq!(kvc_blocks_spec(Some("bogus")), 8192);
        let p = 8192usize;
        // Partition: cache P + scratch/overflow S; partial slots [P,P+ZT), overflow [P+ZT,P+S).
        assert_eq!(KV_DEDUP_SLOTS, ZT * (NSEL + 1));
        assert_eq!(KV_DEDUP_SLOTS - ZT, ZT * NSEL);
        assert_eq!(KV_DEDUP_SLOTS - ZT, 4096);
        // Worst-case pending requests in one lookup call <= sub*NSEL <= ZT*NSEL.
        assert!(ZT * NSEL <= KV_DEDUP_SLOTS - ZT);
        // Max tasks in a call <= sub*(NSEL+1) = S; task buffer holds 2*S pairs.
        assert_eq!(4 * KV_DEDUP_SLOTS / 2, 2 * KV_DEDUP_SLOTS);
        assert!(KV_DEDUP_SLOTS <= 2 * KV_DEDUP_SLOTS);
        // Block offsets and scratch base in bytes.
        let (nkv, hw) = (4usize, 17usize);
        let block_bytes = 4 * nkv * hw * 4;
        let words = (p + KV_DEDUP_SLOTS) * 4 * nkv * hw;
        assert_eq!(words * 4, (p + KV_DEDUP_SLOTS) * block_bytes);
        assert_eq!(p * 4 * nkv * hw * 4, p * block_bytes);
        // Partial block slot spread within < ZT slots.
        for pos0 in 0..8usize {
            for tk in 0..ZT {
                let b0 = pos0 >> 2;
                let b = (pos0 + tk) >> 2;
                assert!(b - b0 < ZT);
            }
        }
    }

    #[test]
    fn kvc_step_monotonic_within_batch_and_no_wrap() {
        let nattn = 10u32;
        let subs = ((2 * NB) / ZT) as u32;
        // Unique, ordered timestamps across every lookup of one forward batch.
        let mut prev = 0u32;
        let mut seen = std::collections::HashSet::new();
        for lid in 0..nattn {
            for sub in 0..subs {
                let s = kvc_step_for(1, lid, sub);
                assert!(s > prev, "lid={lid} sub={sub}");
                assert!(seen.insert(s));
                prev = s;
            }
        }
        // Every lookup of the next batch is newer than every lookup of this one.
        assert!(kvc_step_for(2, 0, 0) > kvc_step_for(1, nattn - 1, subs - 1));
        // Max packed step stays below the shader's 0xFFFFFFFF best_lru sentinel.
        assert_eq!(kvc_step_for(KVC_LRU_EPOCH_MAX, 1023, (1 << KVC_LRU_SUB_BITS) - 1), 0xFFFE_FFFF);
        // Epoch advance signals an LRU clear instead of wrapping u32.
        assert_eq!(kvc_step_next(0), (1, false));
        assert_eq!(kvc_step_next(KVC_LRU_EPOCH_MAX - 1), (KVC_LRU_EPOCH_MAX, false));
        assert_eq!(kvc_step_next(KVC_LRU_EPOCH_MAX), (1, true));
        assert!(kvc_step_for(1, 0, 0) > 0);
    }

    #[test]
    fn kvc_hit_evict_pin_overflow_sim() {
        let p = 1024usize;
        let nblk = 4096u32;
        let mut c = Cache::new(p);
        let blocks: Vec<u32> = (100..120).collect();
        let gen = vec![1u32; nblk as usize * 2];
        // First call: all misses claimed into cache slots, one task per block.
        let r1 = c.lookup(0, nblk, &blocks, &gen, 1, 1);
        assert!(r1.iter().all(|&s| (s as usize) < p));
        assert_eq!(c.tasks.len(), blocks.len());
        // Second call (same gen, newer step): all hits, lru/pin updated, no new tasks.
        let r2 = c.lookup(0, nblk, &blocks, &gen, 2, 2);
        assert_eq!(r1, r2);
        assert_eq!(c.tasks.len(), blocks.len());
        assert_eq!(c.hits as usize, blocks.len());
        assert!(r1.iter().all(|&s| c.lru[s as usize] == 2 && c.pin[s as usize] == 2));
        // Version bump on one block invalidates only that block.
        let mut gen2 = gen.clone();
        gen2[blocks[3] as usize] += 1;
        let r3 = c.lookup(0, nblk, &blocks, &gen2, 3, 3);
        assert!(r3.iter().zip(&r1).enumerate().all(|(i, (&a, &b))| if i == 3 { a != b || c.ver[a as usize] == 2 } else { a == b }));
        assert_eq!(c.tasks.len(), blocks.len() + 1);
        // Duplicate gids in one call map to a single slot and a single task.
        let dup = vec![500u32, 500, 501, 500, 501];
        let before = c.tasks.len();
        let r4 = c.lookup(1, nblk, &dup, &gen, 4, 4);
        assert_eq!(r4[0], r4[1]);
        assert_eq!(r4[0], r4[3]);
        assert_eq!(r4[2], r4[4]);
        assert_eq!(c.tasks.len() - before, 2);
        // Same-call pin protection: pin every way of the target set, miss must overflow.
        let target = 777u32;
        let gid = 0 * nblk + target;
        let base = set_base(gid, p);
        for w in 0..4 {
            c.pin[base + w] = 5;
        }
        let r5 = c.lookup(0, nblk, &[target], &gen, 5, 5);
        assert_eq!(r5[0] as usize, p + 8);
        assert_eq!(c.overflow, 1);
        assert_eq!(c.tasks.last().unwrap(), &[r5[0], target]);
        // Worst-case overflow still fits in the scratch region: slots P+ZT..P+S-1.
        for i in 0..((ZT * NSEL) as u32 - 1) {
            let s = p as u32 + ZT as u32 + i;
            assert!((s as usize) < p + KV_DEDUP_SLOTS);
        }
        assert_eq!(p + ZT + ZT * NSEL - 1, p + KV_DEDUP_SLOTS - 1);
    }

    #[test]
    fn kvc_layer_preference_and_invalid_first() {
        let p = 1024usize;
        let nblk = 4096u32;
        // Find 4 blocks per layer hashing to the same set (gid = lidx*nblk + b).
        let want = set_base(0, p) / 4;
        let mut l0 = Vec::new();
        let mut l1 = Vec::new();
        for b in 0..200000u32 {
            if l0.len() < 4 && set_base(b, p) / 4 == want {
                l0.push(b);
            }
            if l1.len() < 4 && set_base(nblk + b, p) / 4 == want {
                l1.push(b);
            }
            if l0.len() == 4 && l1.len() == 4 {
                break;
            }
        }
        assert_eq!(l0.len(), 4);
        assert_eq!(l1.len(), 4);
        let mut c = Cache::new(p);
        let gen = vec![0u32; nblk as usize * 2];
        let base = set_base(l0[0], p);
        // Fill set with layer 1 blocks (4 ways).
        c.lookup(1, nblk, &l1, &gen, 1, 1);
        assert!(c.tag[base..base + 4].iter().all(|&t| t > 0 && (t - 1) / nblk == 1));
        // Evicting from layer 0 with only layer-1 ways present takes min lru (oldest).
        c.lookup(0, nblk, &l0, &gen, 2, 2);
        assert!(c.tag[base..base + 4].iter().all(|&t| t > 0 && (t - 1) / nblk == 0));
        // Now add a layer-1 miss: no layer-1 ways remain, evicts min lru layer-0 way.
        c.lookup(1, nblk, &[l1[0]], &gen, 3, 3);
        let l1cnt = c.tag[base..base + 4].iter().filter(|&&t| (t - 1) / nblk == 1).count();
        assert_eq!(l1cnt, 1);
        // With an invalid way present, it is chosen before any valid way.
        let base2 = set_base(l0[0], p);
        assert_eq!(base, base2);
        for w in 0..4 {
            if c.tag[base + w] != 0 && (c.tag[base + w] - 1) / nblk == 0 {
                c.tag[base + w] = 0;
                break;
            }
        }
        let invalids_before = c.tag[base..base + 4].iter().filter(|&&t| t == 0).count();
        assert!(invalids_before >= 1);
        c.lookup(0, nblk, &[l0[0]], &gen, 4, 4);
        let invalids_after = c.tag[base..base + 4].iter().filter(|&&t| t == 0).count();
        assert_eq!(invalids_after, invalids_before - 1);
    }

    /// CPU mirror of the index sequence produced by kvc_copy_new.comp for one
    /// task of `len` uvec4 (or uint) elements with `tpg` threads per task.
    fn kvc_copy_indices(tpg: u32, len: u32) -> Vec<u32> {
        let mut out = Vec::new();
        for lane in 0..tpg {
            let mut i = lane;
            while i + tpg < len {
                out.push(i);
                out.push(i + tpg);
                i += 2u32 * tpg;
            }
            while i < len {
                out.push(i);
                i += tpg;
            }
        }
        out
    }

    #[test]
    fn kvc_copy_new_indexing_and_bit_exact() {
        for tpg in [32u32, 64] {
            assert_eq!(256u32 % tpg, 0);
            let groups = 256u32 / tpg;
            // Every element of a task is visited exactly once, in ascending order
            // within each thread; the concatenation is a permutation of 0..len.
            for len in [1u32, 7, 8, 31, 32, 33, 64, 68, 127, 128, 136, 256, 544, 1088, 4096] {
                let mut idx = kvc_copy_indices(tpg, len);
                idx.sort_unstable();
                assert_eq!(idx, (0..len).collect::<Vec<u32>>(), "tpg={tpg} len={len}");
            }
            // Workgroup/task mapping visits every task exactly once (including MAX_TASKS).
            for n in [1u32, 7, 63, 512, 4104, 2 * KV_DEDUP_SLOTS as u32] {
                for wgs in [1u32, 8, 64, 128, 256] {
                    let mut seen = vec![0u32; n as usize];
                    for wg in 0..wgs {
                        for gi in 0..groups {
                            let mut t = wg * groups + gi;
                            while t < n {
                                seen[t as usize] += 1;
                                t += wgs * groups;
                            }
                        }
                    }
                    assert!(seen.iter().all(|&c| c == 1), "tpg={tpg} wgs={wgs} n={n}");
                }
            }
            // End-to-end CPU mirror: 4 rows * (K+V) * n_kv * hw words -> uvec4.
            let (n_kv, hw, pt) = (2u32, 68u32, 64u32);
            let rw = n_kv * hw;
            let total = 4u32 * rw;
            assert_eq!(rw % 4, 0);
            let nv = total >> 2;
            assert_eq!(nv, 136);
            let mut kc = vec![0u32; ((pt + 8) * rw) as usize];
            let mut vc = vec![0u32; ((pt + 8) * rw) as usize];
            for w in 0..kc.len() {
                kc[w] = (w as u32).wrapping_mul(747796405) ^ 0x1234_5678;
                vc[w] = (w as u32).wrapping_mul(2891336453) ^ 0x9abc_def0;
            }
            let mut kg_old = vec![0u32; (4 * total) as usize];
            let mut vg_old = vec![0u32; (4 * total) as usize];
            let mut kg_new = vec![0u32; (4 * total) as usize];
            let mut vg_new = vec![0u32; (4 * total) as usize];
            for (slot, b) in [(0u32, 5u32), (1, 13), (2, 1), (3, 9)] {
                let kpos = b * 4;
                let s = (kpos % pt) * rw;
                let d = slot * total;
                for ix in 0..total {
                    kg_old[d as usize + ix as usize] = kc[s as usize + ix as usize];
                    vg_old[d as usize + ix as usize] = vc[s as usize + ix as usize];
                }
                let s4 = s >> 2;
                let d4 = d >> 2;
                for ix in kvc_copy_indices(tpg, nv) {
                    let so = (s4 + ix) as usize * 4;
                    let doff = (d4 + ix) as usize * 4;
                    kg_new[doff..doff + 4].copy_from_slice(&kc[so..so + 4]);
                    vg_new[doff..doff + 4].copy_from_slice(&vc[so..so + 4]);
                }
            }
            assert_eq!(kg_new, kg_old);
            assert_eq!(vg_new, vg_old);
        }
    }
}

#[cfg(test)]
mod df_ck_tests {
    use super::*;

    #[test]
    fn lmx_dfck_parse_and_clamp() {
        assert_eq!(df_ck_parse(None), 7);
        assert_eq!(df_ck_parse(Some("0")), 7);
        assert_eq!(df_ck_parse(Some("1")), 1);
        assert_eq!(df_ck_parse(Some("5")), 5);
        assert_eq!(df_ck_parse(Some("7")), 7);
        assert_eq!(df_ck_parse(Some("8")), 7);
        assert_eq!(df_ck_parse(Some("bogus")), 7);
    }

    #[test]
    fn lmx_dnb_parse_and_clamp() {
        assert_eq!(dnb_parse(None), DnbMode::Off);
        assert_eq!(dnb_parse(Some("0")), DnbMode::Off);
        assert_eq!(dnb_parse(Some("off")), DnbMode::Off);
        assert_eq!(dnb_parse(Some("auto")), DnbMode::Auto);
        assert_eq!(dnb_parse(Some("1")), DnbMode::Auto);
        assert_eq!(dnb_parse(Some("2")), DnbMode::Fixed(2));
        assert_eq!(dnb_parse(Some("5")), DnbMode::Fixed(5));
        assert_eq!(dnb_parse(Some("8")), DnbMode::Fixed(8));
        assert_eq!(dnb_parse(Some("bogus")), DnbMode::Off);
        assert_eq!(DnbMode::Off.nb_run(8, 7), 8);
        assert_eq!(DnbMode::Auto.nb_run(8, 7), 8);
        assert_eq!(DnbMode::Auto.nb_run(8, 4), 5);
        assert_eq!(DnbMode::Auto.nb_run(8, 2), 3);
        assert_eq!(DnbMode::Auto.nb_run(8, 1), 2);
        assert_eq!(DnbMode::Fixed(4).nb_run(8, 7), 4);
        assert_eq!(DnbMode::Fixed(9).nb_run(8, 7), 8);
        assert_eq!(DnbMode::Fixed(1).nb_run(8, 7), 2);
    }

    /// Auto keeps the ring K/V coverage contiguous: a verify can consume at
    /// most df_ck+1 positions, so the next draft_cands call starts at or before
    /// the last ring position written by this call. Head and selector buffers
    /// are sized for 8 rows and never exceed `block`.
    #[test]
    fn dnb_auto_covers_ring_for_all_ck() {
        for block in [4usize, 8] {
            for ck in 1..=crate::gmodel::DF_CK_DEFAULT {
                let nb = DnbMode::Auto.nb_run(block, ck);
                assert!(nb <= block && nb >= 2, "block={block} ck={ck} nb={nb}");
                assert!(nb >= ck + 1 || nb == block, "ring gap for block={block} ck={ck} nb={nb}");
                assert!(nb - 1 <= crate::turbo::MAX_ROWS.min(8));
            }
        }
    }
}

#[cfg(test)]
mod expec_tests {
    use super::*;

    #[test]
    fn expert_pipe_for_specializes_only_the_four_main_kernels() {
        for k in [4u32, 5, 6, 7, 8, 17] {
            for name in ["moen_gu", "moe_gu"] {
                let generic = if k == 17 { format!("iq1_{name}") } else { name.to_string() };
                assert_eq!(expert_pipe_for(name, k, false), generic);
                assert_eq!(expert_pipe_for(name, k, true), format!("{name}_k{k}"));
            }
        }
        for k in [4u32, 5, 6, 7, 8] {
            assert_eq!(expert_pipe_for("moen_down", k, false), "moen_down");
            assert_eq!(expert_pipe_for("moen_down", k, true), format!("moen_down_k{k}"));
        }
        for k in [6u32, 7, 8] {
            assert_eq!(expert_pipe_for("moe_down", k, false), "moe_down");
            assert_eq!(expert_pipe_for("moe_down", k, true), format!("moe_down_k{k}"));
        }
        // Every specialized name must have a compiled SPIR-V pipeline.
        assert_eq!(gpu::SPEC.len(), 83);
        for &(name, k, want) in &[
            ("moen_gu", 4u32, "moen_gu_k4"),
            ("moe_gu", 17u32, "moe_gu_k17"),
            ("moen_down", 4u32, "moen_down_k4"),
            ("moen_down", 5u32, "moen_down_k5"),
            ("moe_down", 8u32, "moe_down_k8"),
        ] {
            assert_eq!(expert_pipe_for(name, k, true), want);
            assert!(gpu::SPEC.iter().any(|&(p, _)| p == want));
        }
        for (name, k, want) in [
            ("moen_gu", 3u32, "moen_gu"),
            ("moen_gu", 9, "moen_gu"),
            ("moen_gu", 15, "iq1_moen_gu"),
            ("moen_down", 3, "moen_down_k3"),
            ("moen_down", 17, "iq1_moen_down"),
            ("moe_down", 3, "moe_down"),
            ("moe_down", 15, "iq1_moe_down"),
            ("moe1_gu", 4, "moe1_gu"),
            ("moe1_gu", 17, "iq1_moe1_gu"),
            ("moe1_gux", 8, "moe1_gux"),
            ("moe1_down", 6, "moe1_down"),
            ("moe1_dnx", 17, "iq1_moe1_dnx"),
        ] {
            assert_eq!(expert_pipe_for(name, k, true), want, "{name} kind {k}");
            assert_eq!(expert_pipe_for(name, k, false), want, "{name} kind {k} generic");
        }
    }

    #[test]
    fn lmx_expec_switch_parsing() {
        assert!(expec_parse(None));
        assert!(expec_parse(Some("1")));
        assert!(expec_parse(Some("true")));
        assert!(!expec_parse(Some("0")));
        assert!(!expec_parse(Some("false")));
        assert!(!expec_parse(Some("OFF")));
    }

    #[test]
    fn lmx_moe_m4_switch_parsing() {
        assert!(!m4_parse(None));
        assert!(m4_parse(Some("1")));
        assert!(m4_parse(Some("true")));
        assert!(m4_parse(Some("ON")));
        assert!(!m4_parse(Some("0")));
        assert!(!m4_parse(Some("false")));
        assert!(!m4_parse(Some("off")));
    }

    #[test]
    fn lmx_moe_m5_switch_parsing() {
        assert!(m5_parse(None));
        assert!(m5_parse(Some("1")));
        assert!(m5_parse(Some("true")));
        assert!(m5_parse(Some("ON")));
        assert!(!m5_parse(Some("0")));
        assert!(!m5_parse(Some("false")));
        assert!(!m5_parse(Some("off")));
    }

    #[test]
    fn expert_pipe_n_uses_m4_only_when_enabled_and_n_le_4() {
        for k in [4u32, 5, 6, 7, 8, 17] {
            if k != 17 {
                assert!(gpu::SPEC.iter().any(|&(p, _)| p == format!("moen_down_k{k}_m4")));
            }
            assert!(gpu::SPEC.iter().any(|&(p, _)| p == format!("moen_gu_k{k}_m4")));
            let base_gu = expert_pipe("moen_gu", k);
            let base_down = expert_pipe("moen_down", k);
            let want_gu = if m4_on() && expec_on() { format!("{base_gu}_m4") } else { base_gu.to_string() };
            let want_down = if m4_on() && expec_on() && k != 17 { format!("moen_down_k{k}_m4") } else { base_down.to_string() };
            assert_eq!(expert_pipe_n("moen_gu", k, 4), want_gu);
            assert_eq!(expert_pipe_n("moen_gu", k, 8), base_gu);
            assert_eq!(expert_pipe_n("moen_down", k, 3), want_down);
            assert_eq!(expert_pipe_n("moen_down", k, 8), base_down);
        }
        assert_eq!(expert_pipe_n("moe_gu", 8, 3), expert_pipe("moe_gu", 8));
        assert_eq!(expert_pipe_n("moen_gu", 3, 3), expert_pipe("moen_gu", 3));
    }

    #[test]
    fn every_m4_pipe_has_an_m5_counterpart_in_spec() {
        let mut n = 0usize;
        for &(p, _) in gpu::SPEC {
            if p.ends_with("_m4") {
                let m5 = format!("{}_m5", &p[..p.len() - 3]);
                assert!(gpu::SPEC.iter().any(|&(q, _)| q == m5), "{m5} missing from SPEC");
                n += 1;
            }
        }
        assert_eq!(n, 24);
    }

    #[test]
    fn expert_pipe_n_uses_m5_for_n_eq_5() {
        for k in [4u32, 5, 6, 7, 8, 17] {
            let base_gu = expert_pipe("moen_gu", k);
            let want_gu = if m5_on() && expec_on() { format!("{base_gu}_m5") } else { base_gu.to_string() };
            assert_eq!(expert_pipe_n("moen_gu", k, 5), want_gu);
            assert_eq!(expert_pipe_n("moen_gu", k, 6), base_gu);
            if k != 17 {
                let base_down = expert_pipe("moen_down", k);
                let want_down = if m5_on() && expec_on() { format!("{base_down}_m5") } else { base_down.to_string() };
                assert_eq!(expert_pipe_n("moen_down", k, 5), want_down);
                assert_eq!(expert_pipe_n("moen_down", k, 6), base_down);
            }
        }
        assert_eq!(expert_pipe_n("moe_gu", 8, 5), expert_pipe("moe_gu", 8));
        assert_eq!(expert_pipe_n("moen_gu", 3, 5), expert_pipe("moen_gu", 3));
    }

    #[test]
    fn lmx_moe_cb8_switch_parsing() {
        assert!(!cb8_parse(None));
        assert!(cb8_parse(Some("1")));
        assert!(cb8_parse(Some("true")));
        assert!(cb8_parse(Some("ON")));
        assert!(!cb8_parse(Some("0")));
        assert!(!cb8_parse(Some("false")));
        assert!(!cb8_parse(Some("off")));
    }

    #[test]
    fn cb8_pipe_names_exist_in_spec() {
        for p in [
            "moen_gu_k8_cb8", "moen_gu_k8_cb8_m4", "moen_gu_k8_cb8_m5",
            "moen_down_k8_cb8", "moen_down_k8_cb8_m4", "moen_down_k8_cb8_m5",
        ] {
            assert!(gpu::SPEC.iter().any(|&(n, _)| n == p), "{p} missing from SPEC");
        }
        assert_eq!(cb8_pipe("moen_gu", 8, 4, true, true), "moen_gu_k8_cb8_m4");
        assert_eq!(cb8_pipe("moen_gu", 8, 4, false, true), "moen_gu_k8_cb8");
        assert_eq!(cb8_pipe("moen_gu", 8, 5, false, true), "moen_gu_k8_cb8_m5");
        assert_eq!(cb8_pipe("moen_gu", 8, 5, false, false), "moen_gu_k8_cb8");
        assert_eq!(cb8_pipe("moen_gu", 8, 8, true, true), "moen_gu_k8_cb8");
        assert_eq!(cb8_pipe("moen_down", 8, 3, true, true), "moen_down_k8_cb8_m4");
        assert_eq!(cb8_pipe("moen_down", 8, 5, true, true), "moen_down_k8_cb8_m5");
        assert_eq!(cb8_pipe("moe_gu", 8, 4, true, true), "");
        assert_eq!(cb8_pipe("moen_gu", 9, 4, true, true), "");
        assert_eq!(cb8_pipe("moen_gu", 8, 9, true, true), "");
    }

    #[test]
    fn lmx_moe_cbk_switch_parsing() {
        assert!(!cbk_parse(None));
        assert!(cbk_parse(Some("1")));
        assert!(cbk_parse(Some("true")));
        assert!(cbk_parse(Some("ON")));
        assert!(!cbk_parse(Some("0")));
        assert!(!cbk_parse(Some("false")));
        assert!(!cbk_parse(Some("off")));
    }

    #[test]
    fn cbk_pipe_names_exist_in_spec() {
        for &(k, name, cb, cbm4, cbm5) in CBK_PIPES {
            assert!(gpu::SPEC.iter().any(|&(n, _)| n == cb), "{cb} missing from SPEC");
            assert!(gpu::SPEC.iter().any(|&(n, _)| n == cbm4), "{cbm4} missing from SPEC");
            assert!(gpu::SPEC.iter().any(|&(n, _)| n == cbm5), "{cbm5} missing from SPEC");
            assert_eq!(cbk_pipe(name, k, 4, true, true), cbm4);
            assert_eq!(cbk_pipe(name, k, 4, false, true), cb);
            assert_eq!(cbk_pipe(name, k, 5, false, true), cbm5);
            assert_eq!(cbk_pipe(name, k, 5, false, false), cb);
            assert_eq!(cbk_pipe(name, k, 8, true, true), cb);
            assert_eq!(cbk_pipe(name, k, 9, true, true), "");
        }
        for p in [
            "moen_gu_k8_cbh", "moen_gu_k8_cbh_m4", "moen_gu_k8_cbh_m5",
            "moen_down_k8_cbh", "moen_down_k8_cbh_m4", "moen_down_k8_cbh_m5",
        ] {
            assert!(gpu::SPEC.iter().any(|&(n, _)| n == p), "{p} missing from SPEC");
        }
        assert_eq!(cbk_pipe("moe_gu", 8, 4, true, true), "");
        assert_eq!(cbk_pipe("moen_down", 17, 4, true, true), "");
        assert_eq!(cbk_pipe("moen_gu", 8, 4, true, true), "");
    }
}

#[cfg(test)]
mod kblk_q8_tests {
    use super::*;

    /// GLSL round() is round-to-nearest-even (SPIR-V RoundEven).
    fn round_even(x: f32) -> i32 {
        let f = x.floor();
        let d = x - f;
        let r = if d > 0.5 { f + 1.0 } else if d < 0.5 { f } else if (f as i32) % 2 == 0 { f } else { f + 1.0 };
        r as i32
    }

    fn pack_group(v: &[f32; 32]) -> ([u32; 8], f32) {
        let amax = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let dd = amax / 127.0;
        let inv = if dd > 0.0 { 1.0 / dd } else { 0.0 };
        let mut words = [0u32; 8];
        for j in 0..8 {
            let mut w = 0u32;
            for c in 0..4 {
                let q = round_even(v[j * 4 + c] * inv).clamp(-127, 127);
                w |= ((q as i8 as u8 as u32) & 255u32) << (8 * c);
            }
            words[j] = w;
        }
        (words, dd)
    }

    fn q_at(words: &[u32], d: usize) -> i32 {
        (words[d >> 2] << (24 - 8 * (d & 3))) as i32 >> 24
    }

    /// Mirrors kvpage.glsl / idx_scorek.glsl scalar u32 + f32 scale decode.
    fn unpack(words: &[u32], scales: &[f32], d: usize) -> f32 {
        q_at(words, d) as f32 * scales[d >> 5]
    }

    fn check_group(v: &[f32; 32]) {
        let (words, dd) = pack_group(v);
        let scales = [dd];
        let amax = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        for d in 0..32 {
            let q = q_at(&words, d);
            assert!((-127..=127).contains(&q), "int8 range: {q}");
            let recon = unpack(&words, &scales, d);
            let err = (v[d] - recon).abs();
            // Quantization step dd/2 plus f32 scale/div roundoff; clamp never binds
            // because amax/dd = 127 by construction.
            assert!(err <= dd * 0.5 + amax * 1e-5 + 1e-6, "d={d} x={} recon={recon} err={err} dd={dd}", v[d]);
        }
    }

    #[test]
    fn lmx_kblk_q8_env_parsing() {
        for off in [None, Some("0"), Some("false"), Some("OFF"), Some(""), Some("bogus")] {
            assert!(!kblk_q8_parse(off), "off={off:?}");
        }
        for on in [Some("1"), Some("true"), Some("ON"), Some(" TRUE ")] {
            assert!(kblk_q8_parse(on), "on={on:?}");
        }
    }

    #[test]
    fn lmx_kblk_soa_env_parsing() {
        for off in [None, Some("0"), Some("false"), Some("OFF"), Some(""), Some("bogus")] {
            assert!(!kblk_soa_parse(off), "off={off:?}");
        }
        for on in [Some("1"), Some("true"), Some("ON"), Some(" TRUE ")] {
            assert!(kblk_soa_parse(on), "on={on:?}");
        }
    }

    #[test]
    fn kblk_stride_words_matches_layout() {
        assert_eq!(kblk_words_h(128, false), 64); // 256 B fp16
        assert_eq!(kblk_words_h(128, true), 36);  // 32 int8 words + 4 f32 scales = 144 B
        assert_eq!(kblk_words_h(32, true), 9);    // 8 + 1 = 36 B
        assert_eq!(kblk_words_h(512, true), 144); // 128 + 16 = 576 B
    }

    #[test]
    fn q8_pack_unpack_roundtrip_and_error() {
        check_group(&[0.0; 32]);
        check_group(&[1.0; 32]);
        check_group(&[-1.0; 32]);
        let mut spike = [0.0f32; 32];
        spike[17] = 3.5;
        check_group(&spike);
        let mut alt = [0.0f32; 32];
        for d in 0..32 {
            alt[d] = if d & 1 == 0 { 0.75 } else { -0.75 };
        }
        check_group(&alt);

        let mut st = 0x12345678u32;
        for _ in 0..64 {
            let mut v = [0.0f32; 32];
            for d in 0..32 {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = (st >> 8) as f32 / (1u32 << 24) as f32;
                v[d] = (u * 2.0 - 1.0) * (((st & 7) + 1) as f32);
            }
            check_group(&v);
        }
        // Exact extreme: full-scale ±amax maps to ±127 and round-trips to amax.
        let mut full = [0.0f32; 32];
        full[3] = -2.0;
        full[9] = 2.0;
        let (words, dd) = pack_group(&full);
        assert_eq!(dd, 2.0 / 127.0);
        assert_eq!(q_at(&words, 0), 0);
        assert_eq!(q_at(&words, 3), -127);
        assert_eq!(q_at(&words, 9), 127);
        assert!((unpack(&words, &[dd], 9) - 2.0).abs() < 1e-6);
    }
}

#[cfg(test)]
mod hostopt_tests {
    use super::*;

    // Mirrors Gpu::copy2 word-region addressing vs the two sequential self.g.copy calls.
    #[test]
    fn copy2_regions_match_two_sequential_copies() {
        let (nb, h, ne) = (NB, 256usize, 64usize);
        for n in [1usize, 2, 4, 8] {
            let n0 = (n * h) as u32;
            let n1 = (n * ne) as u32;
            let dst1_off = (nb * h) as u32;
            assert_eq!(n0 % 4, 0);
            assert_eq!(n1 % 4, 0);
            assert_eq!(dst1_off % 4, 0);
            assert!(n0 <= dst1_off);
            let m: Vec<u32> = (0..n0).map(|i| 0x5a00_0000u32 ^ i).collect();
            let lg: Vec<u32> = (0..n1).map(|i| 0xa500_0000u32 ^ i).collect();
            let mut want = vec![0u32; dst1_off as usize + n1 as usize];
            want[..n0 as usize].copy_from_slice(&m);
            want[dst1_off as usize..].copy_from_slice(&lg);

            // One dispatch: invocation i writes either src0[i] or src1[i - n0] at dst[off1 + j].
            let mut got = vec![0u32; want.len()];
            for i in 0..(n0 + n1) as usize {
                if i < n0 as usize {
                    got[i] = m[i];
                } else {
                    let j = i - n0 as usize;
                    got[dst1_off as usize + j] = lg[j];
                }
            }
            assert_eq!(got, want);
        }
    }

    // Mirrors the reusable moe_by_e / moe_miss scratch discipline across calls.
    #[test]
    fn scratch_by_e_reuse_matches_fresh_allocations() {
        let (ne, nu, n) = (16usize, 4usize, 5usize);
        let mut by_e: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        for round in 0..5usize {
            let mut fresh: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
            for v in by_e.iter_mut() {
                v.clear();
            }
            for t in 0..n {
                for k in 0..nu {
                    let e = (t * 3 + k * 5 + round * 7) % ne;
                    let w = ((t * 17 + k * 11 + round) as f32) * 0.01;
                    by_e[e].push((t, w));
                    fresh[e].push((t, w));
                }
            }
            let build = |by_e: &[Vec<(usize, f32)>]| {
                let (mut tab, mut pairs, mut pw, mut tp, mut fill, mut miss) =
                    (Vec::new(), Vec::new(), Vec::new(), vec![u32::MAX; n * nu], vec![0usize; n], Vec::new());
                for (e, list) in by_e.iter().enumerate() {
                    if list.is_empty() {
                        continue;
                    }
                    if e % 3 == 0 {
                        miss.push((e, list.clone()));
                        continue;
                    }
                    let base = 0x1000u64 + (e as u64) * 64;
                    for chunk in list.chunks(64) {
                        tab.extend_from_slice(&[base as u32, (base >> 32) as u32, pairs.len() as u32, chunk.len() as u32 | ((e as u32) << 16)]);
                        for &(t, w) in chunk {
                            tp[t * nu + fill[t]] = pairs.len() as u32;
                            fill[t] += 1;
                            pairs.push(t as u32);
                            pw.push(w);
                        }
                    }
                }
                (tab, pairs, pw, tp, miss)
            };
            let want = build(&fresh);
            let got = build(&by_e);
            assert_eq!(got, want);
            for (e, _) in &want.4 {
                by_e[*e].clear();
            }
        }
    }

    #[test]
    fn zs_use_batch_force_and_share_gate() {
        assert!(!zs_use_batch(true, 0, 1, 0.0, 0.5, 4));
        assert!(zs_use_batch(true, 0, 2, 0.0, 0.5, 8));
        assert!(zs_use_batch(true, 0, 8, 0.9, 0.1, 8));
        assert!(!zs_use_batch(true, 0, 8, 0.0, 0.5, 9));
        assert!(!zs_use_batch(true, 0, 9, 0.0, 0.5, 8));
        assert!(zs_use_batch(false, 2, 2, 0.2, 0.5, 8));
        assert!(!zs_use_batch(false, 0, 2, 0.2, 0.5, 8));
        assert!(!zs_use_batch(false, 2, 2, 0.6, 0.5, 8));
    }
}
