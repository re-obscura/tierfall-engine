// GPU parity for LMX_KBLK_SOA: AoS [block][kblk_words] vs SoA [word][nblk]
// (idx_blk* layout, idx_score* / idx_score*_q8 / idx_score*_q8dp scores).
// Run under the GPU lock: cargo test --release kblk_soa -- --ignored --nocapture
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

fn upload_u32(g: &mut Gpu, v: &[u32]) -> (u64, ash::vk::Buffer) {
    let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
    upload(g, &bytes)
}

fn upload_f32(g: &mut Gpu, v: &[f32]) -> (u64, ash::vk::Buffer) {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload(g, &bytes)
}

fn download_u32(g: &mut Gpu, buf: ash::vk::Buffer, n: usize) -> Vec<u32> {
    g.download_f32(buf, 0, n).unwrap().into_iter().map(|f| f.to_bits()).collect()
}

/// Transpose AoS [block][nw] to SoA [word][nblk].
fn transpose(aos: &[u32], nblk: usize, nw: usize) -> Vec<u32> {
    let mut soa = vec![0u32; nblk * nw];
    for b in 0..nblk {
        for j in 0..nw {
            soa[j * nblk + b] = aos[b * nw + j];
        }
    }
    soa
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/opencode/gpu.lock"]
fn idx_blk_soa_layout_matches_aos() {
    let Ok(mut g) = Gpu::new(crate::gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let (hd, rope_dims, eps) = (128usize, 128usize, 1e-5f32);
    let (b0, nblocks, nblk) = (16usize, 64usize, 256usize);
    let mut seed = 31u32;
    let pooled: Vec<f32> = (0..nblocks * hd).map(|_| (rnd(&mut seed) % 4001) as f32 * 0.0005 - 1.0).collect();
    let w: Vec<f32> = (0..hd).map(|_| 0.5 + (rnd(&mut seed) % 1000) as f32 * 0.001).collect();
    let mut brope = vec![0f32; nblocks * rope_dims];
    for k in 0..nblocks {
        for i in 0..rope_dims / 2 {
            let a = 0.1 * ((k + i) as f32);
            brope[k * rope_dims + i] = a.cos();
            brope[k * rope_dims + rope_dims / 2 + i] = a.sin();
        }
    }
    let (pooled_a, _) = upload_f32(&mut g, &pooled);
    let (w_a, _) = upload_f32(&mut g, &w);
    let (brope_a, _) = upload_f32(&mut g, &brope);
    let (blkver_a, _) = upload_u32(&mut g, &vec![0u32; nblk]);

    for (aos_pipe, soa_pipe, nw) in [("idx_blk_q8", "idx_blk_q8_soa", 36usize), ("idx_blk", "idx_blk_soa", 64)] {
        let (aos_a, aos_b) = upload_u32(&mut g, &vec![0u32; nblk * nw]);
        let (soa_a, soa_b) = upload_u32(&mut g, &vec![0u32; nblk * nw]);
        let p = Push::new()
            .addr(pooled_a)
            .addr(w_a)
            .addr(brope_a)
            .addr(aos_a)
            .addr(blkver_a)
            .u32(b0 as u32)
            .u32(hd as u32)
            .u32(rope_dims as u32)
            .f32(eps)
            .u32(0)
            .u32(0)
            .u32(nblk as u32);
        g.dispatch2(aos_pipe, &p, nblocks as u32, 1);
        g.submit_wait().unwrap();
        let aos = download_u32(&mut g, aos_b, nblk * nw);

        let p = Push::new()
            .addr(pooled_a)
            .addr(w_a)
            .addr(brope_a)
            .addr(soa_a)
            .addr(blkver_a)
            .u32(b0 as u32)
            .u32(hd as u32)
            .u32(rope_dims as u32)
            .f32(eps)
            .u32(0)
            .u32(0)
            .u32(nblk as u32);
        g.dispatch2(soa_pipe, &p, nblocks as u32, 1);
        g.submit_wait().unwrap();
        let soa = download_u32(&mut g, soa_b, nblk * nw);

        for b in 0..nblocks {
            let gb = b0 + b;
            for j in 0..nw {
                let want = aos[gb * nw + j];
                let got = soa[j * nblk + gb];
                assert_eq!(got, want, "{soa_pipe} block {gb} word {j}: {got:#x} vs {want:#x}");
            }
        }
    }
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/opencode/gpu.lock"]
fn idx_score_soa_matches_aos_bit_exact() {
    let Ok(mut g) = Gpu::new(crate::gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let (heads, hd) = (4usize, 128usize);
    let (qw, nsc) = (hd / 4, hd / 32);
    let nw = qw + nsc;
    let (nblk, nsel) = (2048usize, 64usize);
    let mut seed = 97u32;
    let nqs = heads * nw;
    let nq = heads * hd;
    let max_tok = 8usize;
    let mut q8 = vec![0u32; max_tok * nqs];
    for t in 0..max_tok {
        for h in 0..heads {
            let wb = (t * heads + h) * nw;
            for si in 0..nsc {
                q8[wb + qw + si] = (0.002 + (rnd(&mut seed) % 1000) as f32 * 0.00001).to_bits();
                for j in 0..8 {
                    q8[wb + si * 8 + j] = rnd(&mut seed);
                }
            }
        }
    }
    let iq: Vec<f32> = (0..max_tok * nq).map(|_| (rnd(&mut seed) % 4001) as f32 * 0.0005 - 1.0).collect();
    let (iq_a, _) = upload_f32(&mut g, &iq);
    let (q8_a, _) = upload_u32(&mut g, &q8);

    let mut kblk = vec![0u32; nblk * nw];
    for b in 0..nblk {
        for si in 0..nsc {
            kblk[b * nw + qw + si] = (0.002 + (rnd(&mut seed) % 1000) as f32 * 0.00001).to_bits();
            for j in 0..8 {
                kblk[b * nw + si * 8 + j] = rnd(&mut seed);
            }
        }
    }
    // fp16 K blocks: same buffer size, arbitrary half2 bit patterns.
    let kblk_fp16: Vec<u32> = (0..nblk * (hd / 2)).map(|_| rnd(&mut seed)).collect();

    let variants: Vec<(&str, Vec<u32>, Vec<(&str, &str)>)> = vec![
        ("q8", kblk.clone(), vec![
            ("idx_score_q8", "idx_score_q8_soa"),
            ("idx_score2_q8", "idx_score2_q8_soa"),
            ("idx_score4_q8", "idx_score4_q8_soa"),
            ("idx_score8_q8", "idx_score8_q8_soa"),
        ]),
        ("fp16", kblk_fp16, vec![
            ("idx_score", "idx_score_soa"),
            ("idx_score2", "idx_score2_soa"),
            ("idx_score4", "idx_score4_soa"),
            ("idx_score8", "idx_score8_soa"),
        ]),
    ];
    let mut variants = variants;
    if g.dot8 {
        variants.push(("q8dp", kblk, vec![
            ("idx_score_q8dp", "idx_score_q8dp_soa"),
            ("idx_score2_q8dp", "idx_score2_q8dp_soa"),
            ("idx_score4_q8dp", "idx_score4_q8dp_soa"),
            ("idx_score8_q8dp", "idx_score8_q8dp_soa"),
        ]));
    } else {
        eprintln!("no shader_integer_dot_product, skipping q8dp parity");
    }

    for (kind, words, pipes) in variants {
        let knw = words.len() / nblk;
        let aos_buf = upload_u32(&mut g, &words);
        let soa_buf = upload_u32(&mut g, &transpose(&words, nblk, knw));
        for pos0 in [512usize, 4096usize] {
            for (m_n, tok) in [(1usize, 1usize), (2, 2), (3, 4), (4, 4), (8, 8)] {
                let (aos_pipe, soa_pipe) = pipes[if m_n == 1 { 0 } else if m_n <= 2 { 1 } else if m_n <= 4 { 2 } else { 3 }];
                let out_len = tok * nblk;
                let (sc_aos_a, sc_aos_b) = upload_f32(&mut g, &vec![0f32; out_len]);
                let (sc_soa_a, sc_soa_b) = upload_f32(&mut g, &vec![0f32; out_len]);
                let max_cb = (pos0 + m_n - 1) >> 2;
                let gx = max_cb.div_ceil(256) as u32;
                let gy = if m_n == 1 { 1 } else { (m_n + tok - 1) / tok } as u32;
                for (kb, sc, pipe) in [(aos_buf.0, sc_aos_a, aos_pipe), (soa_buf.0, sc_soa_a, soa_pipe)] {
                    let p = Push::new()
                        .addr(iq_a)
                        .addr(kb)
                        .addr(sc)
                        .u32(pos0 as u32)
                        .u32(nsel as u32)
                        .u32(nblk as u32)
                        .u32(heads as u32)
                        .u32(hd as u32)
                        .u32(nq as u32)
                        .u32(m_n as u32)
                        .addr(q8_a);
                    g.dispatch2(pipe, &p, gx, gy);
                    g.submit_wait().unwrap();
                }
                let got_aos = download_u32(&mut g, sc_aos_b, out_len);
                let got_soa = download_u32(&mut g, sc_soa_b, out_len);
                for i in 0..out_len {
                    assert_eq!(got_soa[i], got_aos[i], "{kind} {aos_pipe} vs {soa_pipe} pos0={pos0} m_n={m_n} idx={i}: {:#x} vs {:#x}", got_soa[i], got_aos[i]);
                }
            }
        }
    }
}

#[test]
#[ignore = "Vulkan microbench; run under flock /tmp/opencode/gpu.lock -- --nocapture"]
fn bench_idx_score_soa_500k() {
    let Ok(mut g) = Gpu::new(crate::gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let (heads, hd) = (4usize, 128usize);
    let (qw, nsc) = (hd / 4, hd / 32);
    let nw = qw + nsc;
    let nblk = 131_073usize;
    let nq = heads * hd;
    let nqs = heads * nw;
    let mut seed = 77u32;
    let iq: Vec<f32> = (0..8 * nq).map(|_| (rnd(&mut seed) % 4001) as f32 * 0.0005 - 1.0).collect();
    let q8: Vec<u32> = (0..8 * nqs).map(|_| rnd(&mut seed)).collect();
    let mut aos = vec![0u32; nblk * nw];
    for b in 0..nblk {
        for si in 0..nsc {
            aos[b * nw + qw + si] = (0.002 + (rnd(&mut seed) % 1000) as f32 * 0.00001).to_bits();
            for j in 0..8 {
                aos[b * nw + si * 8 + j] = rnd(&mut seed);
            }
        }
    }
    let soa = transpose(&aos, nblk, nw);
    let (iq_a, _) = upload_f32(&mut g, &iq);
    let (q8_a, _) = upload_u32(&mut g, &q8);
    let (aos_a, _) = upload_u32(&mut g, &aos);
    let (soa_a, _) = upload_u32(&mut g, &soa);
    let (sc_a, _) = upload_f32(&mut g, &vec![0f32; 4 * nblk]);
    let pos0 = 524_000usize;
    let max_cb = pos0 >> 2;
    let gx = max_cb.div_ceil(256) as u32;
    eprintln!("nblk={nblk} gx={gx} wg={} q8dp={}", nblk * nw * 4 / 1024 / 1024, g.dot8);
    let mut cases: Vec<(usize, &str, &str)> = vec![
        (1, "idx_score_q8", "idx_score_q8_soa"),
        (2, "idx_score2_q8", "idx_score2_q8_soa"),
        (3, "idx_score4_q8", "idx_score4_q8_soa"),
        (4, "idx_score4_q8", "idx_score4_q8_soa"),
    ];
    if g.dot8 {
        cases.extend([
            (1, "idx_score_q8dp", "idx_score_q8dp_soa"),
            (2, "idx_score2_q8dp", "idx_score2_q8dp_soa"),
            (3, "idx_score4_q8dp", "idx_score4_q8dp_soa"),
            (4, "idx_score4_q8dp", "idx_score4_q8dp_soa"),
        ]);
    }
    for (m_n, aos_p, soa_p) in cases {
        for (tag, kb, pipe) in [("aos", aos_a, aos_p), ("soa", soa_a, soa_p)] {
            let p = Push::new()
                .addr(iq_a).addr(kb).addr(sc_a)
                .u32(pos0 as u32).u32(512).u32(nblk as u32)
                .u32(heads as u32).u32(hd as u32).u32(nq as u32)
                .u32(m_n as u32).addr(q8_a);
            g.dispatch2(pipe, &p, gx, 1);
            g.submit_wait().unwrap();
            let iters = 20;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                g.dispatch2(pipe, &p, gx, 1);
                g.submit_wait().unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            eprintln!("m_n={m_n} {tag} {pipe}: {ms:.3} ms/call");
        }
    }
}
