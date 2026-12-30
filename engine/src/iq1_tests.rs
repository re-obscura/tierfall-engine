use crate::gmodel::{expert_grid, expert_pipe, gpu_kind};
use crate::gpu::{self, Gpu, Push};
use crate::{kernels, quant};

// Two IQ1_M blocks and what ggml's dequantize_row_iq1_m makes of them, in eighths of the block scale.
const SCALE: [f32; 2] = [1.0, -0.33325195];
const BLOCKS: [u8; 112] = [
    60, 94, 129, 180, 12, 94, 198, 142, 4, 163, 64, 108, 151, 214, 60, 251, 220, 83, 174, 136, 55, 26, 18, 81, 33, 181, 149, 97, 67, 192, 238, 45, 85,
    251, 99, 140, 119, 254, 224, 182, 245, 249, 39, 95, 175, 41, 126, 44, 151, 15, 84, 4, 243, 203, 212, 54, 98, 11, 88, 33, 207, 104, 37, 156, 203,
    238, 2, 7, 255, 205, 116, 100, 171, 247, 187, 125, 106, 37, 230, 191, 162, 148, 137, 13, 107, 144, 242, 86, 198, 70, 233, 240, 110, 110, 90, 5,
    169, 191, 113, 127, 215, 72, 0, 89, 169, 84, 75, 87, 62, 85, 128, 189,
];
const WANT: [i32; 512] = [
    135, 15, 135, -105, 135, 15, 135, 15, 135, 135, 15, 15, -105, 135, 135, 15, -5, -5, 35, -45, -5, -45, -5, -5, 35, -5, -5, -45, 35, -5, 35, 35,
    117, -91, 117, 13, 117, 13, -91, 13, 13, 117, 13, -91, -91, -91, 13, 117, 105, -15, 105, -15, -135, -135, 105, -15, 105, 105, 105, -135, -135,
    105, -135, -135, 81, 9, 81, 81, 81, 9, 9, 81, 9, -63, 9, 9, 9, 9, 81, 81, -5, -5, -45, 35, -5, 35, -45, 35, 35, 35, -5, -5, -5, -45, 35, 35, 3, 3,
    3, 27, -21, 27, -21, -21, -3, -27, 21, -3, -3, -3, -3, 21, 5, 5, 5, 5, 5, 45, -35, 45, 35, -45, -45, -5, -5, -5, -5, -5, 7, -49, -49, 7, -49, 7,
    -49, 63, -7, -63, -7, -7, -63, -63, 49, 49, 91, -117, -13, -13, 91, 91, -13, -117, -117, 91, 91, 91, 91, -117, 91, 91, 135, 135, 15, 135, 15, 135,
    15, 135, 15, 135, 15, 15, 15, 15, 135, -105, -11, -11, 77, -11, -99, 77, -11, 77, 99, 11, 11, 99, 99, 11, 99, 11, -9, -81, 63, -81, -9, 63, -9,
    63, -9, -81, -81, -81, -81, -9, -81, -9, -5, -45, -5, -5, -5, 35, -5, -45, -35, 45, -35, -35, 45, 45, 45, -35, -7, -7, 49, 49, -7, 49, -63, 49,
    63, -49, 63, 7, 63, 7, 63, 63, -63, -63, 49, -7, 49, -63, 49, -7, 7, -49, -49, 7, 63, 7, 63, -49,
    3, 27, -21, 3, -21, -21, 3, 27, -3, -27, 21, -3, -3, -3, -3, -3, -77, 99, 99, 99, 99, 99, -77, 99, 99, 11, 99, 99, 11, 11, 11, 11, -45, 35, 35,
    35, -45, -45, 35, -45, -5, -5, -45, 35, -45, -45, -5, 35, 5, 5, 5, 5, 5, -35, -35, -35, 35, -45, -5, -45, -5, -5, 35, 35, 49, -7, -63, -7, -7, -7,
    -7, 49, 7, 63, 7, -49, 63, 7, 7, 63, -27, 21, -3, 21, -3, -3, -27, 21, 3, 3, 27, -21, 27, 3, -21, 27, -11, -99, 77, -99, 77, -11, -99, -11, 11,
    -77, 11, 11, 99, -77, -77, 99, 7, 7, 7, 7, 7, 63, 63, 7, 7, 7, 7, 7, 7, 7, -49, -49, 91, -13, -117, -13, 91, 91, -13, -117, 91, 91, 91, 91, -13,
    -13, -117, -13, 105, -135, -15, -15, 105, -15, 105, 105, 105, -15, -15, -135, -15, -135, -15, -15, 9, 81, 9, 9, 81, 9, 9, -63, 81, -63, -63, 9, 9,
    81, 9, 81, 35, 35, -5, -5, -5, 35, 35, 35, -35, -35, 45, 5, 45, 5, 45, 45, 1, 1, -7, 1, 1, 1, 9, 9, -9, -9, -9, -9, -9, -9, -9, 7, 7, 7, -9, -9,
    -9, 7, -9, -9, 1, 1, 9, 1, 1, 1, 1, 1, 117, 117, 117, 13, 13, 13, -91, -91, 13, -91, 13, 13, -91, 117, -91, -91, -13, -13, 91, -13, 91, -117, 91,
    -117, 117, 13, 117, 117, 117, 13, 117, 13,
];

fn noise(n: usize, mut s: u32) -> Vec<u32> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s >> 8
        })
        .collect()
}

fn floats(n: usize, s: u32) -> Vec<f32> {
    noise(n, s).iter().map(|v| (v % 2001) as f32 * 0.001 - 1.0).collect()
}

fn rows(ty: u32, blocks: usize, s: u32) -> Vec<u8> {
    let bsz = crate::gguf::type_info(ty).unwrap().2 as usize;
    let mut b: Vec<u8> = noise(blocks * bsz, s).iter().map(|v| *v as u8).collect();
    for b in b.chunks_mut(bsz) {
        if ty == 29 {
            for (i, n) in [0x00u8, 0x00, 0xC0, 0x30].into_iter().enumerate() {
                b[49 + 2 * i] = b[49 + 2 * i] & 0x0F | n;
            }
        } else {
            b[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        }
    }
    b
}

fn plain(ty: u32, b: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    quant::dequantize(ty, b, n, &mut out).unwrap();
    out
}

#[test]
fn iq1_m_decodes_like_ggml() {
    let out = plain(29, &BLOCKS, 512);
    for (i, (v, w)) in out.iter().zip(WANT).enumerate() {
        let w = w as f32 * 0.125 * SCALE[i / 256];
        assert!((v - w).abs() < 1e-5, "weight {i}: {v} instead of {w}");
    }
}

#[test]
fn iq1_cpu_kernels_match_the_plain_decode() {
    let n = 2048;
    let xs: Vec<Vec<f32>> = (0..7).map(|t| floats(n, 100 + t)).collect();
    let qs: Vec<kernels::Q8K> = xs.iter().map(|x| kernels::quantize_k(x)).collect();
    for ty in [19, 29] {
        assert!(kernels::k_path(ty, n), "type {ty} has no fast kernel");
        let row = rows(ty, n / 256, 7);
        let w = plain(ty, &row, n);
        let want: Vec<f32> = qs.iter().map(|q| (0..n).map(|i| w[i] * q.d[i / 256] * q.q[i] as f32).sum()).collect();
        let mut out = vec![0f32; 7];
        kernels::dot_k_multi(ty, &row, &qs.iter().collect::<Vec<_>>(), &mut out);
        for (t, (a, b)) in out.iter().zip(&want).enumerate() {
            assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "type {ty}, vector {t}: {a} instead of {b}");
            assert!((kernels::dot_k(ty, &row, &qs[t]) - b).abs() < 1e-2 * (1.0 + b.abs()));
        }
    }
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

struct Lab(Gpu);

impl Lab {
    fn put(&mut self, d: &[u8]) -> (u64, ash::vk::Buffer) {
        let b = self.0.buffer(d.len() as u64).unwrap();
        self.0.upload(b.1, 0, d).unwrap();
        b
    }

    fn run(&mut self, pipe: &str, p: Push, gx: usize, gy: usize, out: ash::vk::Buffer, n: usize) -> Vec<f32> {
        self.0.dispatch2(pipe, &p, gx as u32, gy as u32);
        self.0.submit_wait().unwrap();
        self.0.download_f32(out, 0, n).unwrap()
    }
}

fn same(what: &str, got: &[f32], want: &[f32]) {
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() < 1e-4 * top, "{what}, value {i}: {a} instead of {b}");
    }
}

fn mat(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

// Every expert shader against the plain decode: two experts, three input rows. IQ2_S goes through the shared shaders as a control.
#[test]
fn iq1_gpu_shaders_match_the_plain_decode() {
    let Ok(g) = Gpu::new(crate::gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let mut lab = Lab(g);
    for (n, spv) in gpu::IQ1 {
        lab.0.add_pipeline(n, spv).unwrap();
    }
    let grid = lab.put(bytes(&expert_grid())).0;
    let (cols, rows_n, ne, nt) = (512usize, 256usize, 2usize, 3usize);
    let x = floats(nt * cols, 5);
    let hx = lab.put(bytes(&x));
    let pairs = lab.put(bytes(&[0u32, 1, 2]));
    let pw = [0.5f32, 0.25, -1.5];
    let hpw = lab.put(bytes(&pw));
    let words = |a: u64| [a as u32, (a >> 32) as u32];
    for ty in [22u32, 19, 29] {
        let kind = gpu_kind(ty).unwrap();
        let per = rows_n * cols / 256;
        let parts: Vec<(Vec<f32>, u64)> = (0..2 * ne)
            .map(|i| {
                let b = rows(ty, per, 11 + i as u32);
                (plain(ty, &b, rows_n * cols), lab.put(&b).0)
            })
            .collect();
        let act = |e: usize, x: &[f32]| -> Vec<f32> { mat(&parts[2 * e].0, x).iter().zip(mat(&parts[2 * e + 1].0, x)).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect() };
        let one: Vec<u32> = (0..ne).flat_map(|e| [words(parts[2 * e].1), words(parts[2 * e + 1].1), words(parts[2 * e].1), [e as u32, pw[e].to_bits()]].concat()).collect();
        let one = lab.put(bytes(&one)).0;
        let out = lab.0.buffer((nt * cols.max(rows_n) * ne * 4) as u64).unwrap();
        let want: Vec<f32> = (0..ne).flat_map(|e| act(e, &x[..cols])).collect();
        for (pipe, gx) in [("moe1_gu", rows_n), ("moe1_gux", rows_n / 8)] {
            let p = Push::new().addr(one).addr(hx.0).addr(out.0).addr(one).u32(cols as u32).u32(rows_n as u32).u32(0).addr(grid).u32(kind).addr(0).u32(0).u32(0);
            same(&format!("{pipe} type {ty}"), &lab.run(expert_pipe(pipe, kind), p, gx, ne, out.1, ne * rows_n), &want);
        }
        let want: Vec<f32> = (0..ne).map(|e| mat(&parts[2 * e].0, &x[e * cols..(e + 1) * cols])).enumerate().fold(vec![0f32; rows_n], |s, (e, y)| s.iter().zip(y).map(|(a, b)| a + pw[e] * b).collect());
        for pipe in ["moe1_down", "moe1_dnx"] {
            let p = Push::new().addr(one).addr(hx.0).addr(out.0).addr(one).u32(cols as u32).u32(rows_n as u32).u32(ne as u32).u32(0).addr(grid).u32(kind).addr(0).u32(0).u32(0);
            same(&format!("{pipe} type {ty}"), &lab.run(expert_pipe(pipe, kind), p, rows_n / 16, 1, out.1, rows_n), &want);
        }
        let many = [&words(parts[0].1)[..], &words(parts[1].1), &words(parts[0].1), &[0, nt as u32]].concat();
        let many = lab.put(bytes(&many)).0;
        let want: Vec<f32> = (0..nt).flat_map(|t| act(0, &x[t * cols..(t + 1) * cols])).collect();
        for (pipe, gx) in [("moen_gu", rows_n), ("moe_gu", rows_n / 64)] {
            let p = Push::new().addr(many).addr(hx.0).addr(pairs.0).addr(out.0).u32(cols as u32).u32(rows_n as u32).addr(grid).u32(kind).addr(0).u32(0).u32(0);
            same(&format!("{pipe} type {ty}"), &lab.run(expert_pipe(pipe, kind), p, gx, 1, out.1, nt * rows_n), &want);
        }
        let want: Vec<f32> = (0..nt).flat_map(|t| mat(&parts[0].0, &x[t * cols..(t + 1) * cols]).into_iter().map(|v| v * pw[t]).collect::<Vec<_>>()).collect();
        for (pipe, gx) in [("moen_down", rows_n / 4), ("moe_down", rows_n / 64)] {
            let p = Push::new().addr(many).addr(hx.0).addr(out.0).addr(hpw.0).u32(cols as u32).u32(rows_n as u32).addr(grid).u32(kind).addr(0).u32(0).u32(0);
            same(&format!("{pipe} type {ty}"), &lab.run(expert_pipe(pipe, kind), p, gx, 1, out.1, nt * rows_n), &want);
        }
    }
}
