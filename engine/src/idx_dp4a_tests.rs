// GPU shader parity for LMX_IDX_DP4A indexer (idx_prep_dp + idx_score*_q8dp).
// Run under the GPU lock: cargo test --release idx_dp4a -- --ignored --nocapture
use crate::gpu::{Gpu, Push};

fn rnd(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed >> 8
}

fn upload(g: &mut Gpu, data: &[u8]) -> (u64, ash::vk::Buffer) {
    let b = g.buffer(data.len() as u64).unwrap();
    g.upload(b.1, 0, data).unwrap();
    b
}

fn download_u32(g: &mut Gpu, buf: ash::vk::Buffer, n: usize) -> Vec<u32> {
    g.download_f32(buf, 0, n).unwrap().into_iter().map(|f| f.to_bits()).collect()
}

fn upload_u32(g: &mut Gpu, v: &[u32]) -> (u64, ash::vk::Buffer) {
    let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
    upload(g, &bytes)
}

fn upload_f32(g: &mut Gpu, v: &[f32]) -> (u64, ash::vk::Buffer) {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload(g, &bytes)
}

fn pack_f32_to_i8(vals: &[f32]) -> (Vec<u32>, Vec<u32>) {
    // per 32 dims: amax/127, round-to-nearest-even, clamp -127..127, pack 4 bytes LE
    let nsc = vals.len() / 32;
    let mut words = vec![0u32; nsc * 8];
    let mut scales = vec![0u32; nsc];
    for g in 0..nsc {
        let grp = &vals[g * 32..(g + 1) * 32];
        let amax = grp.iter().fold(0f32, |m, x| m.max(x.abs()));
        let dd = amax / 127.0;
        let inv = if dd > 0.0 { 1.0 / dd } else { 0.0 };
        scales[g] = dd.to_bits();
        for j in 0..8 {
            let mut w = 0u32;
            for c in 0..4 {
                let x = grp[j * 4 + c] * inv;
                let f = x.floor();
                let d = x - f;
                let r = if d > 0.5 {
                    f + 1.0
                } else if d < 0.5 {
                    f
                } else if (f as i32) % 2 == 0 {
                    f
                } else {
                    f + 1.0
                };
                let q = (r as i32).clamp(-127, 127) as i8 as u8 as u32;
                w |= q << (8 * c);
            }
            words[g * 8 + j] = w;
        }
    }
    (words, scales)
}

fn ref_score(q8: &[u32], kblk: &[u32], heads: usize, hd: usize, tok: usize, nblk: usize, nsel: usize, pos0: usize) -> Vec<f32> {
    let qw = hd / 4;
    let nsc = hd / 32;
    let nw = qw + nsc;
    let nqs = heads * nw;
    let inv = 1.0f32 / (hd as f32).sqrt();
    let mut out = vec![0f32; nblk];
    let pos = pos0 + tok;
    let cb = pos >> 2;
    if cb <= nsel {
        return out;
    }
    for b in 0..nblk.min(cb) {
        let mut s = 0f32;
        for h in 0..heads {
            let qb = tok * nqs + h * nw;
            let kb = b * nw;
            let mut d = 0f32;
            for si in 0..nsc {
                let scq = f32::from_bits(q8[qb + qw + si]);
                let sck = f32::from_bits(kblk[kb + qw + si]);
                let mut acc = 0i32;
                for j in 0..8 {
                    let qword = q8[qb + si * 8 + j];
                    let kword = kblk[kb + si * 8 + j];
                    for c in 0..4 {
                        let qv = ((qword >> (8 * c)) & 255) as u8 as i8 as i32;
                        let kv = ((kword >> (8 * c)) & 255) as u8 as i8 as i32;
                        acc += qv * kv;
                    }
                }
                d += acc as f32 * (sck * scq);
            }
            s += d.max(0.0);
        }
        out[b] = s * inv;
    }
    out
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/opencode/gpu.lock"]
fn idx_dp4a_prep_and_score_match_cpu_reference() {
    let Ok(mut g) = Gpu::new(crate::gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let (heads, hd) = (4usize, 128usize);
    let (qw, nsc) = (hd / 4, hd / 32);
    let nw = qw + nsc;
    let nqs = heads * nw;
    let ntok = 8usize;
    let rd = hd;
    let eps = 1e-5f32;
    let mut seed = 7u32;
    let x: Vec<f32> = (0..ntok * heads * hd).map(|_| (rnd(&mut seed) % 4001) as f32 * 0.0005 - 1.0).collect();
    let w: Vec<f32> = (0..hd).map(|_| 0.5 + (rnd(&mut seed) % 1000) as f32 * 0.001).collect();
    let mut rope = vec![0f32; ntok * rd];
    for t in 0..ntok {
        for i in 0..rd / 2 {
            let a = 0.1 * ((t + i) as f32);
            let (c, s) = (a.cos(), a.sin());
            rope[t * rd + i] = c;
            rope[t * rd + rd / 2 + i] = s;
        }
    }
    // CPU mirror of idx_prep (RMS per head, scale by w, rope rotation)
    let mut want_iq = vec![0f32; x.len()];
    for t in 0..ntok {
        for h in 0..heads {
            let base = (t * heads + h) * hd;
            let mut ss = 0f32;
            for i in 0..hd {
                ss += x[base + i] * x[base + i];
            }
            let r = 1.0 / (ss / hd as f32 + eps).sqrt();
            let mut b = vec![0f32; hd];
            for i in 0..hd {
                b[i] = x[base + i] * r * w[i];
            }
            let mut nb = b.clone();
            for i in 0..hd / 2 {
                let c = rope[t * rd + i];
                let s = rope[t * rd + hd / 2 + i];
                nb[i] = b[i] * c - b[i + hd / 2] * s;
                nb[i + hd / 2] = b[i + hd / 2] * c + b[i] * s;
            }
            want_iq[base..base + hd].copy_from_slice(&nb);
        }
    }
    let mut want_q8: Vec<u32> = Vec::with_capacity(ntok * nqs);
    for t in 0..ntok {
        for h in 0..heads {
            let base = (t * heads + h) * hd;
            let (words, scales) = pack_f32_to_i8(&want_iq[base..base + hd]);
            want_q8.extend_from_slice(&words);
            want_q8.extend_from_slice(&scales);
        }
    }
    let (x_a, x_b) = upload_f32(&mut g, &x);
    let (w_a, _w_b) = upload_f32(&mut g, &w);
    let (rope_a, _r_b) = upload_f32(&mut g, &rope);
    let (q8_a, q8_b) = upload_u32(&mut g, &vec![0u32; ntok * nqs]);
    let p = Push::new().addr(x_a).addr(w_a).addr(rope_a).u32(hd as u32).u32(heads as u32).u32((heads * hd) as u32).u32(rd as u32).f32(eps).addr(q8_a);
    g.dispatch2("idx_prep_dp", &p, (ntok * heads) as u32, 1);
    g.submit_wait().unwrap();
    let got_iq = g.download_f32(x_b, 0, x.len()).unwrap();
    for i in 0..x.len() {
        assert!((got_iq[i] - want_iq[i]).abs() < 2e-4, "iq[{i}] = {} want {}", got_iq[i], want_iq[i]);
    }
    let got_q8 = download_u32(&mut g, q8_b, ntok * nqs);
    // GPU reciprocal/division may differ by 1 ulp from Rust; check the dequantized
    // value is within one quantization step (and scales close) rather than exact bits.
    let mut max_qdiff = 0i32;
    for t in 0..ntok {
        for h in 0..heads {
            let base = (t * heads + h) * hd;
            let wb = (t * heads + h) * nw;
            for si in 0..nsc {
                let gs = f32::from_bits(got_q8[wb + qw + si]);
                let ws = f32::from_bits(want_q8[wb + qw + si]);
                assert!((gs - ws).abs() <= 1e-6 * ws.abs().max(1e-9) + 1e-9, "scale {t}/{h}/{si}: {gs} vs {ws}");
                for j in 0..8 {
                    let gw = got_q8[wb + si * 8 + j];
                    let ww = want_q8[wb + si * 8 + j];
                    for c in 0..4 {
                        let dim = si * 32 + j * 4 + c;
                        let gv = ((gw >> (8 * c)) & 255) as u8 as i8 as i32;
                        let wv = ((ww >> (8 * c)) & 255) as u8 as i8 as i32;
                        max_qdiff = max_qdiff.max((gv - wv).abs());
                        let recon = gv as f32 * gs;
                        let target = want_iq[base + dim];
                        assert!((recon - target).abs() <= gs.abs() * 0.6 + 2e-5, "pack {t}/{h}/{dim}: recon {recon} target {target} gv {gv}");
                    }
                }
            }
        }
    }
    assert!(max_qdiff <= 1, "max int8 diff {max_qdiff}");

    // score test: kblk q8 layout [block][qw words + nsc scales]
    let nblk = 2048usize;
    let nsel = 512usize;
    let pos0 = 4096usize;
    let mut kblk = vec![0u32; nblk * nw];
    for b in 0..nblk {
        for si in 0..nsc {
            let sc = 0.002 + (rnd(&mut seed) % 1000) as f32 * 0.00001;
            kblk[b * nw + qw + si] = sc.to_bits();
            for j in 0..8 {
                let mut kw = 0u32;
                for c in 0..4 {
                    let v = ((rnd(&mut seed) % 255) as i32 - 127) as i8 as u8 as u32;
                    kw |= v << (8 * c);
                }
                kblk[b * nw + si * 8 + j] = kw;
            }
        }
    }
    let (kb_a, _kb_b) = upload_u32(&mut g, &kblk);
    // q8 buffer in global layout is what shader consumes; use GPU-produced q8 to also cover prep->score path.

    // single-token idx_score_q8dp
    {
        let (sc_a, sc_b) = upload_f32(&mut g, &vec![0f32; nblk]);
        let p = Push::new()
            .addr(x_a)
            .addr(kb_a)
            .addr(sc_a)
            .u32(pos0 as u32)
            .u32(nsel as u32)
            .u32(nblk as u32)
            .u32(heads as u32)
            .u32(hd as u32)
            .u32((heads * hd) as u32)
            .u32(1)
            .addr(q8_a);
        g.dispatch2("idx_score_q8dp", &p, (pos0 + 256).div_ceil(4 * 256) as u32 + 1, 1);
        g.submit_wait().unwrap();
        let got = g.download_f32(sc_b, 0, nblk).unwrap();
        let want = ref_score(&got_q8, &kblk, heads, hd, 0, nblk, nsel, pos0);
        let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        for b in 0..nblk {
            assert!((got[b] - want[b]).abs() <= 1e-4 * top.max(1e-6), "single block {b}: got {} want {}", got[b], want[b]);
        }
    }

    // multi-token variants
    for (pipe, tok) in [("idx_score2_q8dp", 2usize), ("idx_score4_q8dp", 4), ("idx_score8_q8dp", 8)] {
        let out_len = tok * nblk;
        let (sc_a, sc_b) = upload_f32(&mut g, &vec![0f32; out_len]);
        let max_cb = (pos0 + tok - 1) >> 2;
        let nb_factor = if tok < 4 { 4 } else { 2 };
        let gx = max_cb.div_ceil(256) as u32;
        let p = Push::new()
            .addr(x_a)
            .addr(kb_a)
            .addr(sc_a)
            .u32(pos0 as u32)
            .u32(nsel as u32)
            .u32(nblk as u32)
            .u32(heads as u32)
            .u32(hd as u32)
            .u32((heads * hd) as u32)
            .u32(tok as u32)
            .addr(q8_a);
        let _ = nb_factor;
        g.dispatch2(pipe, &p, gx, 1);
        g.submit_wait().unwrap();
        let got = g.download_f32(sc_b, 0, out_len).unwrap();
        for t in 0..tok {
            let want = ref_score(&got_q8, &kblk, heads, hd, t, nblk, nsel, pos0);
            let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for b in 0..nblk {
                let gv = got[t * nblk + b];
                assert!((gv - want[b]).abs() <= 1e-4 * top.max(1e-6), "{pipe} tok {t} block {b}: got {gv} want {}", want[b]);
            }
        }
    }
}
