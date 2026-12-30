// GPU parity for LMX_TOPK_COMPACT: legacy split radix vs compact/refine/select.
// Run under the GPU lock: cargo test --release topk_gpu -- --ignored --nocapture
use crate::gpu::{Gpu, Push};

const NSEL: usize = 512;
const CAP: usize = 4096;

fn rnd(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed >> 8
}

fn upload_u32(g: &mut Gpu, v: &[u32]) -> (u64, ash::vk::Buffer) {
    let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
    let b = g.buffer(bytes.len() as u64).unwrap();
    g.upload(b.1, 0, &bytes).unwrap();
    b
}

fn download_u32(g: &mut Gpu, buf: ash::vk::Buffer, n: usize) -> Vec<u32> {
    g.download_f32(buf, 0, n).unwrap().into_iter().map(|f| f.to_bits()).collect()
}

fn legacy_run(g: &mut Gpu, sc: &[f32], pos0: usize, stride: usize, pcount: usize) -> (Vec<u32>, Vec<u32>) {
    let (sc_a, _) = upload_u32(g, &sc.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    let (ha, hb) = upload_u32(g, &vec![0u32; 64 * 4096]);
    let (sa, sb) = upload_u32(g, &vec![0u32; 64 * 8]);
    let (la, lb) = upload_u32(g, &vec![0u32; 64 * NSEL]);
    for &(round, shift, bits) in &[(0u32, 20u32, 12u32), (1, 8, 12), (2, 0, 8)] {
        let p = Push::new().addr(sc_a).addr(ha).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32).u32(pcount as u32).u32(shift).u32(bits).u32(round);
        g.dispatch2("itopk_hist", &p, pcount as u32, 1);
        g.barrier();
        let p = Push::new().addr(ha).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(pcount as u32).u32(shift).u32(bits).u32(round);
        g.dispatch("itopk_merge", &p, 1);
        g.barrier();
    }
    let p = Push::new().addr(sc_a).addr(la).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
    g.dispatch("itopk_select", &p, 1);
    g.barrier();
    g.submit_wait().unwrap();
    let _ = (hb, sb, lb);
    (download_u32(g, sb, 8), download_u32(g, lb, NSEL))
}

fn compact_run(g: &mut Gpu, sc: &[f32], pos0: usize, stride: usize, pcount: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (sc_a, _) = upload_u32(g, &sc.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    let (ha, _) = upload_u32(g, &vec![0u32; 64 * 4096]);
    let (sa, sb) = upload_u32(g, &vec![0u32; 64 * 8]);
    let (ca, _) = upload_u32(g, &vec![0u32; 64 * CAP * 2]);
    let (la, lb) = upload_u32(g, &vec![0u32; 64 * NSEL]);
    let p = Push::new().addr(sc_a).addr(ha).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32).u32(pcount as u32).u32(20).u32(12).u32(0);
    g.dispatch2("itopk_hist", &p, pcount as u32, 1);
    g.barrier();
    let p = Push::new().addr(ha).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(pcount as u32).u32(20).u32(12).u32(0);
    g.dispatch("itopk_merge", &p, 1);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(sc_a).addr(sa).addr(ca).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
    g.dispatch("itopk_compact", &p, 1);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(sa).addr(ca).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
    g.dispatch("itopk_refine", &p, 1);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(ca).addr(la).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
    g.dispatch("itopk_select_compact", &p, 1);
    g.barrier();
    g.submit_wait().unwrap();
    (download_u32(g, sb, 8), download_u32(g, lb, NSEL), vec![])
}

fn check_case(g: &mut Gpu, name: &str, sc: &[f32], cb: usize, stride: usize) {
    let pos0 = cb * 4;
    let (ls, lsel) = legacy_run(g, sc, pos0, stride, 8);
    let (cs, csel, _) = compact_run(g, sc, pos0, stride, 8);
    assert_eq!(&cs[0..3], &ls[0..3], "{name}: threshold/mask/want differ legacy={:?} compact={:?}", &ls[0..3], &cs[0..3]);
    assert_eq!(cs[3], 1, "{name}: ready flag");
    let mut a = lsel.clone();
    let mut b = csel.clone();
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b, "{name}: selected sets differ");
    eprintln!("{name}: thr={:#x} keep_eq={} cand={} ovf={}", cs[0], cs[2], cs[4], cs[5]);
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/opencode/gpu.lock"]
fn topk_compact_matches_legacy_on_gpu() {
    let Ok(mut g) = Gpu::new(crate::gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    // Normal distribution: random positive scores with varied exponents.
    let mut seed = 0x1234_5678u32;
    let cb = 2000usize;
    let stride = 2048usize;
    let mut sc: Vec<f32> = (0..stride).map(|_| {
        let r = rnd(&mut seed);
        let x = (r as f32 / u32::MAX as f32) * 8.0;
        if r & 3 == 0 { x * x * 0.25 } else { x }
    }).collect();
    for x in sc.iter_mut() { *x = x.max(0.0); }
    check_case(&mut g, "random", &sc, cb, stride);

    // Ties at the threshold (not enough for overflow): half distinct, many equal.
    let mut sc2 = vec![0f32; 4096];
    for (i, x) in sc2.iter_mut().enumerate().take(4096) {
        *x = if i < 600 { (i as f32) * 0.01 + 1.0 } else { 1.0 };
    }
    let _ = &mut sc2;
    check_case(&mut g, "ties-small", &sc2[..3000], 3000, 3000);

    // All-equal overflow: candidate bin > CAP triggers full-cb fallback.
    let oval = vec![0.5f32; 6000];
    check_case(&mut g, "overflow-all-equal", &oval, 6000, 6000);

    // All-zero scores.
    let zeros = vec![0f32; 3000];
    check_case(&mut g, "zeros", &zeros, 3000, 3000);
}
