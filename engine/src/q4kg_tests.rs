use crate::json::Json;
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
                let q = ((t * 31 + b * 17 + l * 7) % 255) as i16 - 127;
                let q = q as i8;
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

#[test]
fn q4k_quantizer_roundtrip_synthetic() {
    let n = 2048usize;
    let mut src = vec![0u8; n * 2]; // BF16
    let mut want = vec![0f32; n];
    let rnd = noise(n, 77);
    for i in 0..n {
        let v = (rnd[i] as f32 / 16777215.0 * 2.0 - 1.0) * (0.25 + 0.75 * ((i / 256) as f32 / 8.0));
        want[i] = v;
        let h = ((v.to_bits() >> 16) as u16).to_le_bytes();
        src[2 * i..2 * i + 2].copy_from_slice(&h);
    }
    let mut q = vec![0u8; n / 256 * 144];
    quant::quantize_q4k(30, &src, n, &mut q).unwrap();
    let mut got = vec![0f32; n];
    quant::dequantize(12, &q, n, &mut got).unwrap();
    let nmse: f64 = (0..n).map(|i| ((got[i] - want[i]) as f64).powi(2)).sum::<f64>()
        / (0..n).map(|i| (want[i] as f64).powi(2)).sum::<f64>();
    assert!(nmse.sqrt() < 0.08, "synthetic relative L2 error {}", nmse.sqrt());
    // q4kg_dot must agree with dequantize on the quantized block
    let xq = vec![1i8; n];
    let dd = vec![1f32; n / 32];
    let dot = q4kg_dot(&q[..144], 256, &vec![1f32; 256], &xq[..256], &dd[..8], 1);
    let exact: f32 = got[..256].iter().sum();
    assert!((dot[0] - exact).abs() <= 1e-3 * (1.0 + exact.abs()), "{} vs {}", dot[0], exact);
}

#[test]
fn q4k_quantizer_roundtrip_real_tensor() {
    let models = std::env::var("LMX_MODELS").map(std::path::PathBuf::from).unwrap_or_else(|_| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".local/share/tierfall/models"));
    let path = models.join("qwen4-35b-a3b/turbo-universal/model.safetensors");
    let Ok(bytes) = std::fs::read(&path) else { return };
    if bytes.len() < 8 { return }
    let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let Ok(header) = std::str::from_utf8(&bytes[8..8 + hlen]) else { return };
    let Ok(j) = crate::json::parse(header) else { return };
    let Json::Obj(entries) = j else { return };
    let Some((_, t)) = entries.iter().find(|(k, _)| k == "layers.0.mlp.gate_proj.weight") else { return };
    let shape: Vec<usize> = t.get("shape").and_then(|s| s.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f64()).map(|x| x as usize).collect()).unwrap_or_default();
    let offs: Vec<usize> = t.get("data_offsets").and_then(|s| s.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f64()).map(|x| x as usize).collect()).unwrap_or_default();
    let (n, base) = (shape.iter().product::<usize>(), 8 + hlen);
    if offs.len() != 2 || base + offs[1] > bytes.len() || n % 256 != 0 { return }
    let src = &bytes[base + offs[0]..base + offs[1]];
    let mut q = vec![0u8; n / 256 * 144];
    quant::quantize_q4k(30, src, n, &mut q).unwrap();
    let (mut want, mut got) = (vec![0f32; n], vec![0f32; n]);
    quant::dequantize(30, src, n, &mut want).unwrap();
    quant::dequantize(12, &q, n, &mut got).unwrap();
    let nmse: f64 = (0..n).map(|i| ((got[i] - want[i]) as f64).powi(2)).sum::<f64>()
        / (0..n).map(|i| (want[i] as f64).powi(2)).sum::<f64>();
    assert!(nmse.sqrt() < 0.08, "real tensor relative L2 error {}", nmse.sqrt());
}
