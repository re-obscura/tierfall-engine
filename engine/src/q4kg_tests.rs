use crate::quant;

fn noise(n: usize, mut s: u32) -> Vec<u32> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s >> 8
        })
        .collect()
}

fn row_q4k(cols: usize, s: u32) -> Vec<u8> {
    let mut row = noise(cols / 256 * 144, s).into_iter().map(|v| v as u8).collect::<Vec<u8>>();
    for blk in row.chunks_mut(144) {
        blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        blk[2..4].copy_from_slice(&0xB800u16.to_le_bytes()); // dmin = -0.5
    }
    row
}

fn scale_min(sc: &[u8], s: usize) -> (u32, u32) {
    if s < 4 {
        (sc[s] as u32 & 63, sc[s + 4] as u32 & 63)
    } else {
        ((sc[s + 4] as u32 & 0xF) | ((sc[s - 4] as u32 >> 6) << 4), (sc[s + 4] as u32 >> 4) | ((sc[s] as u32 >> 6) << 4))
    }
}

fn q4kg_dot(row: &[u8], cols: usize, x: &[f32], xq: &[i8], dd: &[f32], n: usize) -> Vec<f32> {
    let nb = cols / 32;
    let mut out = vec![0f32; n];
    for b in 0..nb {
        let sup = b / 8;
        let s = b % 8;
        let h = &row[sup * 144..sup * 144 + 16];
        let d = quant::f16_to_f32(u16::from_le_bytes([h[0], h[1]]));
        let dmin = quant::f16_to_f32(u16::from_le_bytes([h[2], h[3]]));
        let (scv, mnv) = scale_min(&h[4..16], s);
        let dsc = d * scv as f32;
        let dmn = dmin * mnv as f32;
        let qchunk = &row[sup * 144 + 16 + (s / 2) * 32..sup * 144 + 16 + (s / 2) * 32 + 32];
        let sh = (s & 1) * 4;
        for t in 0..n {
            let mut dp = 0i32;
            let mut sx = 0f32;
            for l in 0..32 {
                let q = (qchunk[l] >> sh) & 0xF;
                dp += q as i32 * xq[t * cols + b * 32 + l] as i32;
                sx += x[t * cols + b * 32 + l];
            }
            out[t] += (dsc * dd[t * nb + b]) * dp as f32 - dmn * sx;
        }
    }
    out
}

#[test]
fn q4kg_unpack_matches_dequant_exactly() {
    let (cols, n) = (2048usize, 4usize);
    let nb = cols / 32;
    let row = row_q4k(cols, 17);
    let mut w = vec![0f32; cols];
    quant::dequantize(12, &row, cols, &mut w).unwrap();
    let mut x = vec![0f32; n * cols];
    let mut xq = vec![0i8; n * cols];
    let mut dd = vec![0f32; n * nb];
    for t in 0..n {
        for b in 0..nb {
            let sc = 0.01 + 0.02 * ((t * nb + b) % 7) as f32;
            dd[t * nb + b] = sc;
            for l in 0..32 {
                let q = ((t * 31 + b * 17 + l * 7) % 255) as i8 - 127;
                xq[t * cols + b * 32 + l] = q;
                x[t * cols + b * 32 + l] = q as f32 * sc;
            }
        }
    }
    let got = q4kg_dot(&row, cols, &x, &xq, &dd, n);
    for t in 0..n {
        let want: f32 = (0..cols).map(|i| w[i] * x[t * cols + i]).sum();
        assert!((got[t] - want).abs() <= 1e-4 * (1.0 + want.abs()), "token {t}: {} vs {}", got[t], want);
    }
}

#[test]
fn q4kg_int8_activation_stays_within_quant_error() {
    let (cols, n) = (2048usize, 4usize);
    let nb = cols / 32;
    let row = row_q4k(cols, 29);
    let mut w = vec![0f32; cols];
    quant::dequantize(12, &row, cols, &mut w).unwrap();
    let mut x = vec![0f32; n * cols];
    let mut xq = vec![0i8; n * cols];
    let mut dd = vec![0f32; n * nb];
    let rnd = noise(n * cols, 91);
    for t in 0..n {
        for b in 0..nb {
            let mut amax = 0f32;
            for l in 0..32 {
                amax = amax.max((rnd[t * cols + b * 32 + l] as f32 / 16777215.0 * 2.0 - 1.0).abs());
            }
            let sc = amax / 127.0;
            dd[t * nb + b] = sc;
            for l in 0..32 {
                let v = rnd[t * cols + b * 32 + l] as f32 / 16777215.0 * 2.0 - 1.0;
                let q = (v / sc.max(1e-30)).round().clamp(-127.0, 127.0) as i8;
                xq[t * cols + b * 32 + l] = q;
                x[t * cols + b * 32 + l] = v;
            }
        }
    }
    let got = q4kg_dot(&row, cols, &x, &xq, &dd, n);
    for t in 0..n {
        let want: f32 = (0..cols).map(|i| w[i] * x[t * cols + i]).sum();
        let l1: f32 = (0..cols).map(|i| w[i] * x[t * cols + i].abs()).sum();
        assert!((got[t] - want).abs() <= 0.01 * (1.0 + l1), "token {t}: {} vs {}", got[t], want);
    }
}
