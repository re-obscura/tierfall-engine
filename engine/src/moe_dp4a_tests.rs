// Config & GPU shader accuracy tests for IQ3_S INT8 DP4A MoE kernels (moen_gu_dp4a, moen_down_dp4a).
// Run GPU test under lock: cargo test --release moe_dp4a -- --ignored --nocapture
use crate::gmodel::{expert_grid, expert_pipe_n, dp4a_pipe};
use crate::gpu::{self, Gpu, Push};

#[test]
fn dp4a_pipe_names_exist_and_excluded_from_spec() {
    for &p in &[
        "moen_gu_dp4a", "moen_gu_dp4a_m3", "moen_gu_dp4a_m4", "moen_gu_dp4a_m5",
        "moen_down_dp4a", "moen_down_dp4a_m3", "moen_down_dp4a_m4", "moen_down_dp4a_m5",
    ] {
        assert!(gpu::MOE_DP4A.iter().any(|&(n, _)| n == p), "{p} missing from MOE_DP4A");
        assert!(!gpu::SPEC.iter().any(|&(n, _)| n == p), "{p} should not be in SPEC");
    }
    assert_eq!(dp4a_pipe("moen_gu", 7, 2), "");
    assert_eq!(dp4a_pipe("moen_gu", 8, 9), "");
    assert!(gpu::MOE_DP4A.iter().any(|&(n, _)| n == dp4a_pipe("moen_gu", 8, 2)));
    assert!(gpu::MOE_DP4A.iter().any(|&(n, _)| n == dp4a_pipe("moen_down", 8, 2)));
    let _ = expert_pipe_n("moen_gu", 8, 2);
}

fn rnd(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed >> 8
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

fn make_iq3s_matrix(rows: usize, cols: usize, seed: &mut u32, idx_counter: &mut usize) -> Vec<u8> {
    let nb = cols / 256;
    let mut out = vec![0u8; rows * nb * 110];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * 110;
            let d = 0.01 + (rnd(seed) % 200) as f32 * 0.0005;
            let db = f32_to_f16_bits(d);
            out[off] = (db & 0xFF) as u8;
            out[off + 1] = (db >> 8) as u8;
            for i in 0..64 {
                let gi = *idx_counter & 511;
                *idx_counter += 1;
                out[off + 2 + i] = (gi & 0xFF) as u8;
                if gi >= 256 {
                    out[off + 66 + (i / 8)] |= 1u8 << (i % 8);
                }
            }
            for i in 0..32 {
                // Cycle through all 16 sign nibbles cleanly.
                let lo = ((*idx_counter + i) & 0xF) as u8;
                let hi = ((*idx_counter + i * 3 + 7) & 0xF) as u8;
                out[off + 74 + i] = lo | (hi << 4);
            }
            for i in 0..4 {
                let sc0 = (rnd(seed) & 0xF) as u8;
                let sc1 = (rnd(seed) & 0xF) as u8;
                out[off + 106 + i] = sc0 | (sc1 << 4);
            }
        }
    }
    out
}

fn iq3s_dot_q8_cpu(w: &[u8], cols: usize, row: usize, xq: &[u32], xd: &[f32]) -> f32 {
    let nb = cols / 256;
    let mut sum = 0.0f32;
    for b in 0..nb {
        let off = (row * nb + b) * 110;
        let dh = u16::from_le_bytes([w[off], w[off + 1]]);
        let d = crate::quant::f16_to_f32(dh);
        for ib in 0..8 {
            let scb = w[off + 106 + (ib >> 1)];
            let sc = if ib & 1 == 0 { scb & 0xF } else { scb >> 4 };
            let db = d * (1 + 2 * sc as i32) as f32;
            let h = w[off + 66 + ib] as usize;
            let mut acc = 0i32;
            for l in 0..4 {
                let qi0 = w[off + 2 + 8 * ib + 2 * l] as usize | (((h >> (2 * l)) & 1) << 8);
                let qi1 = w[off + 3 + 8 * ib + 2 * l] as usize | (((h >> (2 * l + 1)) & 1) << 8);
                let g0 = crate::iqgrid::IQ3S_GRID[qi0];
                let g1 = crate::iqgrid::IQ3S_GRID[qi1];
                let s = w[off + 74 + 4 * ib + l];
                let x0 = xq[(b * 8 + ib) * 8 + 2 * l];
                let x1 = xq[(b * 8 + ib) * 8 + 2 * l + 1];
                for c in 0..4 {
                    let gv0 = ((g0 >> (8 * c)) & 0xFF) as i32;
                    let wv0 = if (s >> c) & 1 != 0 { -gv0 } else { gv0 };
                    let xv0 = ((x0 >> (8 * c)) & 0xFF) as u8 as i8 as i32;
                    acc += wv0 * xv0;
                    let gv1 = ((g1 >> (8 * c)) & 0xFF) as i32;
                    let wv1 = if (s >> (4 + c)) & 1 != 0 { -gv1 } else { gv1 };
                    let xv1 = ((x1 >> (8 * c)) & 0xFF) as u8 as i8 as i32;
                    acc += wv1 * xv1;
                }
            }
            sum += (acc as f32 * xd[b * 8 + ib]) * db;
        }
    }
    sum
}

fn act_fn(g: f32, u: f32, oai: u32, eb_g: f32, eb_u: f32) -> f32 {
    match oai {
        1 => {
            let gg = (g + eb_g).min(7.0);
            let uu = (u + eb_u).clamp(-7.0, 7.0);
            gg / (1.0 + (-1.702 * gg).exp()) * (uu + 1.0)
        }
        2 => 0.5 * g * (1.0 + (0.7978846 * (g + 0.044715 * g * g * g)).tanh()) * u,
        _ => g / (1.0 + (-g).exp()) * u,
    }
}

fn q8_quant_cpu(x: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let nsub = x.len() / 32;
    let mut xq = vec![0u32; nsub * 8];
    let mut xd = vec![0.0f32; nsub];
    for sb in 0..nsub {
        let g = &x[sb * 32..(sb + 1) * 32];
        let am = g.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let dd = am / 127.0;
        let inv = if dd > 0.0 { 1.0 / dd } else { 0.0 };
        xd[sb] = dd;
        for w in 0..8 {
            let mut pk = 0u32;
            for c in 0..4 {
                let q = (g[w * 4 + c] * inv).round_ties_even().clamp(-127.0, 127.0) as i32 as i8 as u8 as u32;
                pk |= q << (8 * c);
            }
            xq[sb * 8 + w] = pk;
        }
    }
    (xq, xd)
}

fn rel_l2_and_cos(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite output: {x} vs {y}");
        let d = (x - y) as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let rel = (num / den.max(1e-24)).sqrt() as f32;
    let cos = (dot / (na.sqrt() * nb.sqrt()).max(1e-24)) as f32;
    (rel, cos)
}

fn upload(g: &mut Gpu, bytes: &[u8]) -> (u64, ash::vk::Buffer) {
    let b = g.buffer(bytes.len().max(4) as u64).unwrap();
    g.upload(b.1, 0, bytes).unwrap();
    b
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/opencode/gpu.lock"]
fn moe_dp4a_iq3s_matches_fp32_and_cpu_q8() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    if !g.moe_dp4a {
        eprintln!("GPU lacks moe_dp4a support, skipped");
        return;
    }
    let gt = expert_grid();
    let gbytes: Vec<u8> = gt.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (grid_a, _grid_b) = upload(&mut g, &gbytes);

    let mut seed = 42u32;
    let mut gidx = 0usize;
    for (cols, rows, dn_cols, dn_rows) in [(256usize, 256usize, 256usize, 256usize), (2048, 512, 512, 2048)] {
        let gw_b = make_iq3s_matrix(rows, cols, &mut seed, &mut gidx);
        let uw_b = make_iq3s_matrix(rows, cols, &mut seed, &mut gidx);
        let dw_b = make_iq3s_matrix(dn_rows, dn_cols, &mut seed, &mut gidx);
        let (gw_a, _) = upload(&mut g, &gw_b);
        let (uw_a, _) = upload(&mut g, &uw_b);
        let (dw_a, _) = upload(&mut g, &dw_b);

        let max_n = 8usize;
        let mut x = vec![0.0f32; max_n * cols];
        for t in 0..max_n {
            for i in 0..cols {
                // Sub-block 0 of token 0 stays all-zero to test amax == 0.
                if t == 0 && i < 32 {
                    x[t * cols + i] = 0.0;
                } else {
                    let mut v = ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.001;
                if i % 97 == 0 {
                    v *= 3.0;
                }
                    x[t * cols + i] = v;
                }
            }
        }
        let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (x_a, _) = upload(&mut g, &xbytes);
        let (mq_a, mq_b) = g.buffer((max_n * cols) as u64).unwrap();
        let (md_a, md_b) = g.buffer((max_n * (cols / 32) * 4) as u64).unwrap();
        let (ms_a, _) = g.buffer((max_n * (cols / 32) * 4) as u64).unwrap();
        let total = max_n * cols / 32;
        let pq = Push::new().addr(x_a).addr(mq_a).addr(md_a).addr(ms_a).u32(cols as u32).u32(total as u32).u32(cols as u32);
        g.dispatch("q8rows", &pq, total.div_ceil(32) as u32);
        g.submit_wait().unwrap();
        let mq_cpu: Vec<u32> = g.download_f32(mq_b, 0, max_n * cols / 4).unwrap().into_iter().map(|f| f.to_bits()).collect();
        let md_cpu = g.download_f32(md_b, 0, max_n * cols / 32).unwrap();

        let pairs: Vec<u32> = (0..max_n as u32).collect();
        let pbytes: Vec<u8> = pairs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (pairs_a, _) = upload(&mut g, &pbytes);
        let pw: Vec<f32> = (0..max_n).map(|i| 0.05 + 0.03 * i as f32).collect();
        let pwbytes: Vec<u8> = pw.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (pw_a, _) = upload(&mut g, &pwbytes);
        let eb_len = 2 * rows + cols;
        let eb: Vec<f32> = (0..eb_len).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
        let ebbytes: Vec<u8> = eb.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (eb_a, _) = upload(&mut g, &ebbytes);

        let (hh_ref_a, hh_ref_b) = g.buffer((max_n * rows * 4) as u64).unwrap();
        let (hh_dp_a, hh_dp_b) = g.buffer((max_n * rows * 4) as u64).unwrap();
        let (o_ref_a, o_ref_b) = g.buffer((max_n * dn_rows * 4) as u64).unwrap();
        let (o_dp_a, o_dp_b) = g.buffer((max_n * dn_rows * 4) as u64).unwrap();

        for (pc, gu_suf, dn_suf) in [
            (3usize, "_m3", "_m3"),
            (4, "_m4", "_m4"),
            (5, "_m5", "_m5"),
            (8, "", ""),
        ] {
            // Item 0 has pc tokens, item 1 is empty trailing item (pc = 0).
            let tab = [
                gw_a as u32, (gw_a >> 32) as u32, uw_a as u32, (uw_a >> 32) as u32, dw_a as u32, (dw_a >> 32) as u32, 0, pc as u32,
                gw_a as u32, (gw_a >> 32) as u32, uw_a as u32, (uw_a >> 32) as u32, dw_a as u32, (dw_a >> 32) as u32, pc as u32, 0,
            ];
            let tbytes: Vec<u8> = tab.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (tab_a, _) = upload(&mut g, &tbytes);

            for oai in [0u32, 1, 2] {
                let p_ref = Push::new().addr(tab_a).addr(x_a).addr(pairs_a).addr(hh_ref_a).u32(cols as u32).u32(rows as u32).addr(grid_a).u32(8).addr(eb_a).u32(oai).u32(0);
                let p_dp = Push::new().addr(tab_a).addr(mq_a).addr(md_a).addr(pairs_a).addr(hh_dp_a).addr(grid_a).addr(eb_a).u32(cols as u32).u32(rows as u32).u32(oai).u32(0);
                let ref_gu_suf = if gu_suf == "_m3" { "" } else { gu_suf };
                let ref_dn_suf = if dn_suf == "_m3" { "" } else { dn_suf };
                g.dispatch2(&format!("moen_gu_k8_cb8{ref_gu_suf}"), &p_ref, rows.div_ceil(8) as u32, 2);
                g.dispatch2(&format!("moen_gu_dp4a{gu_suf}"), &p_dp, rows.div_ceil(8) as u32, 2);
                g.barrier();
                let pd_ref = Push::new().addr(tab_a).addr(hh_dp_a).addr(o_ref_a).addr(pw_a).u32(dn_cols as u32).u32(dn_rows as u32).addr(grid_a).u32(8).addr(eb_a).u32(oai).u32(0);
                let pd_dp = Push::new().addr(tab_a).addr(hh_dp_a).addr(o_dp_a).addr(pw_a).u32(dn_cols as u32).u32(dn_rows as u32).addr(grid_a).u32(8).addr(eb_a).u32(oai).u32(0);
                g.dispatch2(&format!("moen_down_k8_cb8{ref_dn_suf}"), &pd_ref, dn_rows.div_ceil(16) as u32, 2);
                g.dispatch2(&format!("moen_down_dp4a{dn_suf}"), &pd_dp, dn_rows.div_ceil(16) as u32, 2);
                g.submit_wait().unwrap();

                let hh_dp = g.download_f32(hh_dp_b, 0, pc * rows).unwrap();
                // Exact CPU Q8_0 comparison for token 0 row 0..min(rows,32)
                if pc == 3 && cols == 256 {
                    let mut max_rel = 0.0f32;
                    let max_abs = hh_dp[..rows].iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
                    for r in 0..rows.min(32) {
                        let gg = iq3s_dot_q8_cpu(&gw_b, cols, r, &mq_cpu[0..cols / 4], &md_cpu[0..cols / 32]);
                        let uu = iq3s_dot_q8_cpu(&uw_b, cols, r, &mq_cpu[0..cols / 4], &md_cpu[0..cols / 32]);
                        let want = act_fn(gg, uu, oai, eb[r], eb[rows + r]);
                        let rel_e = (hh_dp[r] - want).abs() / max_abs;
                        max_rel = max_rel.max(rel_e);
                    }
                    assert!(max_rel < 1e-5, "gu CPU Q8 exact mismatch oai={oai}: max_rel={max_rel:.3e}");
                }

                let hh_ref = g.download_f32(hh_ref_b, 0, pc * rows).unwrap();
                let (rel, cos) = rel_l2_and_cos(&hh_dp, &hh_ref);
                let (max_rel_l2, min_cos) = if oai == 1 { (3.0e-2, 0.9995) } else { (1.5e-2, 0.9999) };
                assert!(rel < max_rel_l2 && cos > min_cos, "gu {cols}x{rows} pc={pc} oai={oai}: rel={rel:.4e} cos={cos:.6}");

                let o_ref = g.download_f32(o_ref_b, 0, pc * dn_rows).unwrap();
                let o_dp = g.download_f32(o_dp_b, 0, pc * dn_rows).unwrap();
                // Exact CPU Q8_0 verification for down across all tokens t in 0..pc.
                for t in 0..pc {
                    let (hq_cpu, hd_cpu) = q8_quant_cpu(&hh_dp[t * dn_cols..(t + 1) * dn_cols]);
                    let mut max_rel = 0.0f32;
                    let max_abs = o_dp[t * dn_rows..(t + 1) * dn_rows].iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
                    for r in 0..dn_rows.min(32) {
                        let s = iq3s_dot_q8_cpu(&dw_b, dn_cols, r, &hq_cpu, &hd_cpu);
                        let want = pw[t] * (s + if oai == 1 { eb[2 * dn_cols + r] } else { 0.0 });
                        let rel_e = (o_dp[t * dn_rows + r] - want).abs() / max_abs;
                        max_rel = max_rel.max(rel_e);
                    }
                    assert!(max_rel < 2e-4, "down CPU Q8 exact mismatch {dn_cols}x{dn_rows} pc={pc} t={t} oai={oai}: max_rel={max_rel:.3e}");
                }
                let (rel_d, cos_d) = rel_l2_and_cos(&o_dp, &o_ref);
                assert!(rel_d < 3.0e-2 && cos_d > 0.9995, "down {dn_cols}x{dn_rows} pc={pc} oai={oai}: rel={rel_d:.4e} cos={cos_d:.6}");
            }
        }
    }
    eprintln!("moe_dp4a: all IQ3_S shapes/pc/oai passed FP32 + CPU Q8_0 verification!");
}
