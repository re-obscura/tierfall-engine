// Native Q5_K (13) / IQ4_XS (23) unpacking helpers shared with the GLSL kernels.
// Each 256-weight GGUF block is split into eight 32-weight sub-blocks; within a
// sub-block every weight is w = scale * q + offset, with q packed as int8 for DP4A.

pub fn kq_native() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LMX_KQ_NATIVE").map(|v| v == "1").unwrap_or(false))
}

pub fn kind(ty: u32) -> Option<&'static str> {
    match ty {
        13 => Some("mv_q5k"),
        23 => Some("mv_iq4xs"),
        _ => None,
    }
}

pub fn is_native(kind: &str) -> bool {
    matches!(kind, "mv_q5k" | "mv_iq4xs")
}

pub fn format_id(kind: &str) -> u32 {
    if kind == "mv_q5k" { 13 } else { 23 }
}

pub fn block_bytes(ty: u32) -> usize {
    match ty {
        13 => 176,
        23 => 136,
        _ => 0,
    }
}

pub const KVALUES_IQ4NL: [i8; 16] = crate::quant::KVALUES_IQ4NL;

pub fn f16(b: &[u8], o: usize) -> f32 {
    crate::quant::f16_to_f32(u16::from_le_bytes([b[o], b[o + 1]]))
}

#[inline]
fn scale_min_k4(j: usize, sc: &[u8]) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
    }
}

/// Unpack 32-weight sub-block `bi` (0..8) of a 256-weight block.
/// Returns (q[32] as i8, scale, offset) such that w[i] = scale * q[i] + offset.
pub fn unpack32(ty: u32, blk: &[u8], bi: usize) -> ([i8; 32], f32, f32) {
    let mut q = [0i8; 32];
    match ty {
        13 => {
            let (d, dmin) = (f16(blk, 0), f16(blk, 2));
            let (sc, qh, qs) = (&blk[4..16], &blk[16..48], &blk[48..176]);
            let (s, m) = scale_min_k4(bi, sc);
            let (scale, off) = (d * s as f32, -(dmin * m as f32));
            let j = bi >> 1;
            let bit = 1u8 << (2 * j + (bi & 1));
            for l in 0..32 {
                let qb = qs[32 * j + l];
                let nib = if bi & 1 == 0 { qb & 0xF } else { qb >> 4 };
                let v = nib as u32 + if qh[l] & bit != 0 { 16 } else { 0 };
                q[l] = v as i8;
            }
            (q, scale, off)
        }
        23 => {
            let d = f16(blk, 0);
            let sh = u16::from_le_bytes([blk[2], blk[3]]);
            let sl = &blk[4..8];
            let qs = &blk[8..136];
            let ls = ((sl[bi / 2] >> (4 * (bi % 2))) & 0xF) as i32 | ((((sh >> (2 * bi)) & 3) as i32) << 4);
            let scale = d * (ls - 32) as f32;
            for l in 0..16 {
                let qb = qs[16 * bi + l];
                q[l] = KVALUES_IQ4NL[(qb & 0xF) as usize];
                q[l + 16] = KVALUES_IQ4NL[(qb >> 4) as usize];
            }
            (q, scale, 0.0)
        }
        _ => unreachable!("unpack32 only handles Q5_K and IQ4_XS"),
    }
}

/// Pack four consecutive i8 values into one little-endian u32 word (matches dotPacked4x8EXT layout).
pub fn pack4(q: &[i8; 4]) -> u32 {
    (q[0] as u8 as u32)
        | ((q[1] as u8 as u32) << 8)
        | ((q[2] as u8 as u32) << 16)
        | ((q[3] as u8 as u32) << 24)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(ty: u32, seed: u64) {
        let bsz = block_bytes(ty);
        let mut blk = vec![0u8; bsz];
        let mut s = seed;
        for v in &mut blk {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (s >> 33) as u8;
        }
        let mut y = [0f32; 256];
        crate::quant::dequantize(ty, &blk, 256, &mut y).unwrap();
        for bi in 0..8 {
            let (q, scale, off) = unpack32(ty, &blk, bi);
            for l in 0..32 {
                let got = scale * q[l] as f32 + off;
                let want = y[bi * 32 + l];
                if want.is_nan() {
                    assert!(got.is_nan(), "ty={ty} seed={seed} bi={bi} l={l}: got {got} want NaN");
                    continue;
                }
                assert!((got - want).abs() <= (want.abs() * 1e-6 + 1e-6), "ty={ty} seed={seed} bi={bi} l={l}: got {got} want {want}");
                assert!(q[l] >= -127 && q[l] <= 127, "q out of int8 range: {}", q[l]);
            }
        }
        // packed word dot with q8 x equals dot(q, x)
        let (q, _, _) = unpack32(ty, &blk, 0);
        let x: [i8; 32] = core::array::from_fn(|i| ((i as i32 * 7 - 11) % 31) as i8);
        let mut dot = 0i32;
        for k in 0..8 {
            let q4 = [q[4 * k], q[4 * k + 1], q[4 * k + 2], q[4 * k + 3]];
            let x4 = [x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]];
            let pw = pack4(&q4) as i32;
            let px = pack4(&x4) as i32;
            let mut d = 0i32;
            for i in 0..4 {
                d += ((pw >> (8 * i)) << 24 >> 24) * ((px >> (8 * i)) << 24 >> 24);
            }
            dot += d;
        }
        let want: i32 = q.iter().zip(x.iter()).map(|(a, b)| *a as i32 * *b as i32).sum();
        assert_eq!(dot, want);
    }

    #[test]
    fn q5k_unpack_matches_dequant() {
        for seed in 1..64 {
            check(13, seed * 0x9e37_79b9_7f4a_7c15);
        }
    }

    #[test]
    fn iq4xs_unpack_matches_dequant() {
        for seed in 1..64 {
            check(23, seed * 0xbf58_476d_1ce4_e5b9);
        }
    }
}
