#![allow(dead_code)]
use crate::gpu::{self, Gpu, GpuWeight, Push};
use crate::model::Model;
use ash::vk;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const NB: usize = 256;
mod cache;
mod config;
mod indexer;
mod kv;
mod layers;
mod moe;
mod mtp;
mod state;
mod turbo;
mod zs;
#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub use cache::{warm_report_at, warm_report_begin, warm_report_end};
#[allow(unused_imports)]
pub use config::{dp4a_pipe, expert_grid, expert_pipe, expert_pipe_for, expert_pipe_n, gpu_kind, moe_cb8, moe_cbk};
use config::*;
use cache::*;
#[cfg(test)]
use zs::*;

pub const DF_CK_DEFAULT: usize = 7;
const NBI: usize = 64;
const PIPE_MIN: usize = 32;
const ATTN_SPLIT: usize = 64;
const ZT: usize = 8;
const NSEL: usize = 512;
const TOPK_CAP: usize = 4096;
const MAX_KEYS: usize = NSEL * 4 + 4;
/// Slots in the block-major host-KV dedup cache: one request per selected block
/// plus one for the current partial block, for up to ZT tokens per chunk.
const KV_DEDUP_SLOTS: usize = ZT * (NSEL + 1);
const KV_DEDUP_EPOCH_MAX: u32 = u32::MAX >> 13;
const KV_OWN: usize = usize::MAX;
const LATE_HEAD: usize = 64;
pub const LATE: &str = "the processor was late for the graphics card";

pub struct Rows {
    at: *const f32,
    vocab: usize,
    own: Vec<f32>,
}

impl Rows {
    pub fn row(&self, i: usize) -> &[f32] {
        if self.own.is_empty() {
            return unsafe { std::slice::from_raw_parts(self.at.add(i * self.vocab), self.vocab) };
        }
        &self.own[i * self.vocab..(i + 1) * self.vocab]
    }
}

struct Later {
    l: usize,
    ms: Vec<f32>,
    groups: Vec<(usize, Vec<(usize, f32)>)>,
    at: usize,
    y: Vec<f32>,
    mask: u32,
}

#[derive(Clone, Copy)]
struct B {
    a: u64,
    b: vk::Buffer,
}

impl B {
    fn at(&self, floats: usize) -> u64 {
        self.a + (floats * 4) as u64
    }
}

#[derive(Clone)]
pub struct GSession {
    pub pos: usize,
    h1: u32,
    h2: u32,
}

#[derive(Clone, Copy)]
struct Dims {
    h: usize,
    r: usize,
    s: usize,
    rank: usize,
    qkvz: usize,
    ch: usize,
    d: usize,
    kh: usize,
    vh: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    rd: usize,
    ff: usize,
    ne: usize,
    nu: usize,
    pe: usize,
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Host {
    emb: usize,
    rope: usize,
    e: usize,
    routed: usize,
    meta: usize,
    meta_len: usize,
    pairs: usize,
    pw: usize,
    tp: usize,
    brope: usize,
}

#[derive(Clone, Copy)]
enum MtpSrc {
    Target(usize),
    Addr(u64),
    Xm,
    Prev,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MtpWant {
    None,
    Logits,
    Argmax,
}

struct MtpSlots {
    slots: Vec<(u64, vk::Buffer, u64)>,
    slot_of: Vec<Option<usize>>,
    owner: Vec<Option<usize>>,
    counts: Vec<f32>,
    exp_sizes: [usize; 3],
    exp_kind: [u32; 2],
    moe_x: bool,
    hits: u64,
    misses: u64,
    swaps: u64,
}

pub struct GpuModel {
    pub g: Gpu,
    pub cpu: Arc<Model>,
    w: HashMap<String, GpuWeight>,
    sc: HashMap<&'static str, B>,
    conv: Vec<Option<B>>,
    ssm: Vec<Option<B>>,
    kc: Vec<Option<B>>,
    vc: Vec<Option<B>>,
    kblk: Vec<Option<B>>,
    ikpart: Vec<Option<B>>,
    idx: Option<(usize, usize)>,
    itopk_hist: Option<B>,
    itopk_state: Option<B>,
    itopk_cand: Option<B>,
    topk_split: bool,
    topk_compact: bool,
    ple_hist: B,
    state_bytes: Vec<(vk::Buffer, u64)>,
    snap_bufs: Vec<vk::Buffer>,
    base_bufs: Vec<vk::Buffer>,
    trail_bufs: Vec<vk::Buffer>,
    hin: (u64, vk::Buffer, *mut u8),
    hout: (u64, vk::Buffer, *mut u8),
    dm: Dims,
    ho: Host,
    pub max_t: usize,
    pub df_ck: usize,
    pub ck_cap: usize,
    fill_only: bool,
    pub last_pipe: bool,
    mtp_ik: Option<B>,
    mtp_ik_bytes: u64,
    snap_hprev: Option<vk::Buffer>,
    base_hprev: Option<vk::Buffer>,
    trail_hprev: Option<vk::Buffer>,
    dnb: DnbMode,
    idx_nblk: usize,
    pub t_gpu: f64,
    pub t_experts: f64,
    pub t_host: f64,
    t_fwd: f64,
    t_maint: f64,
    slow_calls: u64,
    t_slow: f64,
    slots: Vec<(u64, vk::Buffer, u64)>,
    slot_of: HashMap<usize, usize>,
    owner: Vec<Option<usize>>,
    slot_class: Vec<usize>,
    class_size: Vec<u64>,
    exp_ok: bool,
    exp_cap: usize,
    dense: Vec<bool>,
    rbias: u64,
    route_mode: u32,
    ebias: u64,
    mla_cache: Vec<Option<B>>,
    lscale: Vec<f32>,
    stream: Option<(u64, vk::Buffer, *mut u8)>,
    copy_plan: u64,
    copy_n: u32,
    stream_cap: usize,
    streamed: u64,
    kv_pt: usize,
    kv_row: usize,
    kv_q8: bool,
    kblk_q8: bool,
    kblk_soa: bool,
    idx_dp4a: bool,
    kv_page_bytes: u64,
    kv_pages: usize,
    kv_slot: Vec<Vec<usize>>,
    kv_host: bool,
    kv_host_chunks: Vec<(u64, vk::Buffer, u64)>,
    kv_host_pages: Vec<(usize, u64)>,
    kv_host_chunk_pages: usize,
    kv_kg: Option<B>,
    kv_vg: Option<B>,
    kv_dedup: bool,
    kv_entries: Option<B>,
    kv_uniq: Option<B>,
    kv_remap: Option<B>,
    kv_epoch: u32,
    kv_cache: bool,
    kvc_meta: Option<B>,
    kvc_blkver: Option<B>,
    kvc_tasks: Option<B>,
    kvc_cnt: Option<B>,
    kvc_lid: Vec<u32>,
    kvc_p: usize,
    kvc_step: u32,
    kvc_pin: u32,
    layer_class: Vec<usize>,
    counts: Vec<f32>,
    // LCNU residency state: empty when LMX_LCNU is off.
    lcnu: bool,
    lcnu_scale: f32,
    lcnu_ema: Vec<f32>,
    lcnu_freq: Vec<f32>,
    lcnu_visits: Vec<f32>,
    lcnu_once: Vec<bool>,
    warm_stop: Arc<std::sync::atomic::AtomicBool>,
    cold: u32,
    exp_sizes: Vec<[usize; 3]>,
    exp_kind: Vec<[u32; 2]>,
    moe_x: Vec<bool>,
    grid: u64,
    pub hits: u64,
    pub misses: u64,
    pub swaps: u64,
    zs: Option<Zs>,
    defer_ple: bool,
    ple_req: (u32, u32, u32),
    bank: Option<Bank>,
    pipe: bool,
    pub mtp: bool,
    mtp_slots: Option<MtpSlots>,
    ck: HashMap<u64, (B, vk::Buffer, u64)>,
    ck_t: u32,
    ck_n: u32,
    want_argmax: bool,
    want_all: bool,
    pub lam: f32,
    pub prot: usize,
    pub draft_vocab: usize,
    pub drafter: Option<crate::turbo::Drafter>,
    pub tap_mode: u32,
    tap_row: usize,
    pub tap_layers: Vec<usize>,
    tap_buf: Option<B>,
    tap_rb: Option<(u64, vk::Buffer, *mut u8)>,
    pub head_all: bool,
    pub writing: bool,
    pub careful: bool,
    pub prots: u32,
    pub easy: usize,
    late_run: bool,
    marks: Vec<u64>,
    late_share: f32,
    late_cap: f32,
    lag: usize,
    swap_most: usize,
    share: usize,
    share_max: f32,
    uq: f32,
    split: bool,
    dsplit: bool,
    part_n: usize,
    view: bool,
    life: Vec<f32>,
    n_late: u64,
    n_pick: u64,
    n_uniq: u64,
    // Reusable scratch for the hot decode path (avoids per-layer allocations).
    moe_by_e: Vec<Vec<(usize, f32)>>,
    moe_heavy: Vec<(usize, usize)>,
    moe_streamed: HashMap<usize, u64>,
    moe_tab: Vec<u32>,
    moe_pairs: Vec<u32>,
    moe_pw: Vec<f32>,
    moe_tp: Vec<u32>,
    moe_fill: Vec<usize>,
    moe_miss: Vec<(usize, Vec<(usize, f32)>)>,
    moe_hit_list: Vec<(usize, f32)>,
    moe_miss_idx: Vec<usize>,
    moe_miss_w: Vec<f32>,
    moe_zero: Vec<f32>,
    hout_mv: Vec<f32>,
    hout_lv: Vec<f32>,
    moe_stats: bool,
}

struct RawPtr(*mut u8);
unsafe impl Send for RawPtr {}
unsafe impl Sync for RawPtr {}

impl RawPtr {
    fn at(&self, off: usize) -> *mut u8 {
        unsafe { self.0.add(off) }
    }
}

struct Bank {
    sc: HashMap<&'static str, B>,
    hin: (u64, vk::Buffer, *mut u8),
    hout: (u64, vk::Buffer, *mut u8),
    stream: Option<(u64, vk::Buffer, *mut u8)>,
}

struct Zs {
    mail: (u64, vk::Buffer, *mut u8),
    zsm: (u64, vk::Buffer, *mut u8),
    slot_dev: B,
    tab: B,
    host_slot: Vec<u32>,
    dirty: bool,
    seq: u32,
    stride: usize,
    zsm_stride: usize,
    iters: u32,
    total: u32,
    cool: usize,
    redo: u64,
    guard: Vec<vk::Buffer>,
    late: (u64, vk::Buffer, *mut u8),
    keep: B,
    both: B,
}


impl GpuModel {
    pub fn load(cpu: Arc<Model>, gpu_index: usize, max_t: usize, vram_budget: u64, draft: bool) -> Result<GpuModel, String> {
        let df_ck = df_ck_from_env();
        let dnb = dnb_from_env();
        let lcnu = lcnu_on();
        if cpu.cfg.gemma && std::env::var("LMX_GEMMA_GPU").is_err() {
            return Err("Gemma 4 runs on the CPU until its GPU path is fixed".into());
        }
        let dense: Vec<bool> = (0..cpu.cfg.n_layer).map(|l| l < cpu.cfg.leading_dense || !cpu.weights().any(|(n, _)| *n == format!("blk.{l}.ffn_gate_inp.weight"))).collect();
        let Some(first_moe) = (0..cpu.cfg.n_layer).find(|&l| !dense[l]) else { return Err("this model has no expert layers".into()) };
        let moe_l = |l: usize| if dense[l] { first_moe } else { l };
        if cpu.cfg.ssm_dim != 128 && cpu.cfg.full_attn.iter().enumerate().any(|(l, f)| !f && !cpu.cfg.shortconv[l]) {
            return Err(format!("DeltaNet state size {} is not supported on the GPU yet", cpu.cfg.ssm_dim));
        }
        let mut g = Gpu::new(gpu_index)?;
        let mut w = HashMap::new();
        let mut names: Vec<&String> = cpu.weights().map(|(n, _)| n).collect();
        names.sort();
        let side8: u32 = std::env::var("LMX_SIDE8").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        for name in names {
            if name.contains("_exps.") || name == "per_layer_token_embd.weight" || name == "token_embd.weight" {
                continue;
            }
            let wt = cpu.weights().find(|(n, _)| *n == name).unwrap().1;
            let is_vec = wt.rows == 1 || name.contains("norm") || name.contains("conv1d") || name.ends_with("ssm_a") || name.ends_with("ssm_dt.bias");
            let gw = if is_vec {
                let v = wt.to_vec();
                let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                let (addr, buf, off) = g.arena_alloc(bytes.len() as u64)?;
                g.upload(buf, off, &bytes)?;
                GpuWeight { kind: "mv_f32", qs: addr, sc: 0, rows: wt.rows, cols: wt.cols }
            } else if name.ends_with("attn_k_b.weight") || name.ends_with("attn_v_b.weight") {
                gpu::upload_weight_q8(&mut g, wt.ty, wt.rows, wt.cols, wt.row_bytes(), wt.bytes())?
            } else if wt.cols % 32 == 0 && ((wt.ty == 30 && side8 >= 1) || (wt.ty == 0 && side8 >= 2)) {
                gpu::upload_weight_q8(&mut g, wt.ty, wt.rows, wt.cols, wt.row_bytes(), wt.bytes())?
            } else if wt.ty == 14 && crate::kq::kq_native() {
                if name == "output.weight" {
                    gpu::upload_raw(&mut g, wt.rows, wt.cols, wt.row_bytes(), wt.bytes())?
                } else {
                    gpu::upload_weight_q8(&mut g, wt.ty, wt.rows, wt.cols, wt.row_bytes(), wt.bytes())?
                }
            } else {
                gpu::upload_weight(&mut g, wt.ty, wt.rows, wt.cols, wt.row_bytes(), wt.bytes())?
            };
            w.insert(name.clone(), gw);
            if !cfg!(windows) {
                cpu.release_mapped(wt);
            }
        }
        if !w.contains_key("output.weight") {
            let (_, wt) = cpu.weights().find(|(n, _)| *n == "token_embd.weight").ok_or("model has no output head")?;
            let gw = gpu::upload_weight(&mut g, wt.ty, wt.rows, wt.cols, wt.row_bytes(), wt.bytes())?;
            w.insert("output.weight".to_string(), gw);
        }
        if !w.contains_key("output_norm.weight") {
            if let Some(nw) = w.get("token_embd_norm.weight").copied() {
                w.insert("output_norm.weight".to_string(), nw);
            }
        }
        let c = &cpu.cfg;
        let dff = (0..c.n_layer).filter_map(|l| w.get(&format!("blk.{l}.ffn_gate.weight")).map(|g| g.rows)).max().unwrap_or(0);
        let sc_taps = (0..c.n_layer).filter_map(|l| w.get(&format!("blk.{l}.shortconv.conv.weight")).map(|g| g.cols)).max().unwrap_or(0);
        let bias_all: Vec<f32> = (0..c.n_layer)
            .flat_map(|l| cpu.weights().find(|(n, _)| **n == format!("blk.{l}.exp_probs_b.bias")).map(|(_, b)| b.to_vec()).unwrap_or_else(|| vec![0f32; c.n_expert]))
            .collect();
        let has_bias = (0..c.n_layer).any(|l| cpu.weights().any(|(n, _)| *n == format!("blk.{l}.exp_probs_b.bias")));
        let has_rbias = (0..c.n_layer).any(|l| cpu.weights().any(|(n, _)| *n == format!("blk.{l}.ffn_gate_inp.bias")));
        let has_escale = (0..c.n_layer).any(|l| cpu.weights().any(|(n, _)| *n == format!("blk.{l}.ffn_down_exps.scale")));
        let bias_all: Vec<f32> = if has_escale {
            (0..c.n_layer).flat_map(|l| cpu.weights().find(|(n, _)| **n == format!("blk.{l}.ffn_down_exps.scale")).map(|(_, b)| b.to_vec()).unwrap_or_else(|| vec![1f32; c.n_expert])).collect()
        } else {
            bias_all
        };
        if c.gemma {
            let inv = 1.0 / (c.hidden as f32).sqrt();
            for l in 0..c.n_layer {
                if let Some((_, sw)) = cpu.weights().find(|(n, _)| **n == format!("blk.{l}.ffn_gate_inp.scale")) {
                    let bytes: Vec<u8> = sw.to_vec().iter().flat_map(|v| (v * inv).to_le_bytes()).collect();
                    let (addr, buf, off) = g.arena_alloc(bytes.len() as u64)?;
                    g.upload(buf, off, &bytes)?;
                    w.insert(format!("blk.{l}.router_norm"), GpuWeight { kind: "mv_f32", qs: addr, sc: 0, rows: 1, cols: c.hidden });
                }
            }
        }
        let lscale: Vec<f32> = (0..c.n_layer).map(|l| cpu.weights().find(|(n, _)| **n == format!("blk.{l}.layer_output_scale.weight")).map(|(_, w)| w.to_vec()[0]).unwrap_or(1.0)).collect();
        let bias_all: Vec<f32> = if has_rbias && !has_bias {
            (0..c.n_layer).flat_map(|l| cpu.weights().find(|(n, _)| **n == format!("blk.{l}.ffn_gate_inp.bias")).map(|(_, b)| b.to_vec()).unwrap_or_else(|| vec![0f32; c.n_expert])).collect()
        } else {
            bias_all
        };
        let bias_bytes: Vec<u8> = bias_all.iter().flat_map(|f| f.to_le_bytes()).collect();
        let (rbias, rbuf, roff) = g.arena_alloc(bias_bytes.len().max(4) as u64)?;
        if !bias_bytes.is_empty() {
            g.upload(rbuf, roff, &bias_bytes)?;
        }
        let mut eb: Vec<u8> = Vec::new();
        if c.oai {
            for l in 0..c.n_layer {
                for e in 0..c.n_expert {
                    let b = cpu.bias3(l, e).unwrap_or_else(|| [vec![0f32; c.expert_ff], vec![0f32; c.expert_ff], vec![0f32; c.hidden]]);
                    for part in b.iter() {
                        eb.extend(part.iter().flat_map(|f| f.to_le_bytes()));
                    }
                }
            }
        }
        let (ebias, ebuf, eoff) = g.arena_alloc(eb.len().max(4) as u64)?;
        if !eb.is_empty() {
            g.upload(ebuf, eoff, &eb)?;
        }
        let route_mode = (c.sigmoid_gate as u32) | if has_bias { 2 } else { 0 } | if c.sigmoid_gate && !c.norm_topk { 4 } else { 0 } | if has_rbias && !has_bias && !has_escale { 8 } else { 0 } | if has_escale { 16 } else { 0 };
        let dm = Dims {
            h: c.hidden,
            r: c.hc * c.hidden,
            s: c.hc,
            rank: c.hc_rank,
            qkvz: 2 * c.k_heads * c.ssm_dim + 2 * c.v_heads * c.ssm_dim,
            ch: 2 * c.k_heads * c.ssm_dim + c.v_heads * c.ssm_dim,
            d: c.ssm_dim,
            kh: c.k_heads,
            vh: c.v_heads,
            nh: c.n_head,
            nkv: c.n_kv,
            hd: c.head_dim,
            rd: c.rope_freqs.len() * 2 + c.rope_freqs_swa.len() * 2,
            ff: c.expert_ff,
            ne: c.n_expert,
            nu: c.n_used,
            pe: c.ple_heads * c.ple_dim,
        };
        let al = w.iter().filter(|(n, _)| n.contains("hc_") && (n.ends_with("_down.weight") || n.ends_with("_down_inject.weight"))).map(|(_, g)| g.rows).max().unwrap_or(dm.rank).max(dm.rank);
        let sizes: Vec<(&'static str, usize)> = vec![
            ("x", dm.r),
            ("n", dm.r),
            ("a_att", al),
            ("a_ffn", al),
            ("a2", al),
            ("u", dm.r),
            ("m", dm.h),
            ("qkvz", dm.qkvz),
            ("ba", 2 * dm.vh),
            ("mixed", dm.ch),
            ("o", dm.vh * dm.d),
            ("y2", (dm.vh * dm.d).max(dm.nh * dm.hd)),
            ("y", dm.h),
            ("qg", 2 * dm.nh * dm.hd),
            ("kq", dm.nkv * dm.hd),
            ("vq", dm.nkv * dm.hd),
            ("q", dm.nh * dm.hd),
            ("gate", dm.nh * dm.hd),
            ("logits", dm.ne),
            ("gsh", dm.ff),
            ("ush", dm.ff),
            ("hmid", dm.ff),
            ("sg", 1),
            ("sh", dm.h),
            ("kp", dm.r),
            ("kn", dm.r),
            ("vp", dm.h),
            ("qn", dm.r),
            ("gp", dm.r),
            ("gn", dm.r),
            ("e", dm.pe),
            ("rope", dm.rd),
            ("routed", dm.h),
            ("bh", dm.nu * dm.ff),
            ("yexp", dm.nu * dm.h),
            ("amax", NB),
            ("mq", dm.h / 4),
            ("md", dm.h / 32),
            ("ms", dm.h / 32),
            ("hq", dm.nu * dm.ff / 4),
            ("hd", dm.nu * dm.ff / 32),
            ("hs", dm.nu * dm.ff / 32),
            ("dg", dff),
            ("du", dff),
            ("dmid", dff),
            ("qa", c.mla.map(|_| w.get("blk.0.attn_q_a.weight").map(|g| g.rows).unwrap_or(0)).unwrap_or(0)),
            ("qb", c.mla.map(|(_, nope, _)| c.n_head * (nope + c.rope_dims)).unwrap_or(0)),
            ("kva", c.mla.map(|(kvr, _, _)| kvr + c.rope_dims).unwrap_or(0)),
            ("qm", c.mla.map(|(kvr, _, _)| c.n_head * (kvr + c.rope_dims)).unwrap_or(0)),
            ("mctx", c.mla.map(|(kvr, _, _)| c.n_head * kvr).unwrap_or(0)),
            ("mo", c.mla.map(|(_, _, vd)| c.n_head * vd).unwrap_or(0)),
            ("bcx", if sc_taps > 0 { 3 * dm.h } else { 0 }),
            ("bx", if sc_taps > 0 { dm.h } else { 0 }),
            ("cv", if sc_taps > 0 { dm.h } else { 0 }),
        ];
        let mut sc = HashMap::new();
        for &(name, n) in &sizes {
            let (a, b) = g.buffer((NB * n.max(1) * 4) as u64)?;
            sc.insert(name, B { a, b });
        }
        let mut bank_sc: HashMap<&'static str, B> = HashMap::new();
        let bank_on = !crate::config::no_pipe();
        if bank_on {
            for &(name, n) in &sizes {
                let (a, b) = g.buffer((NB * n.max(1) * 4) as u64)?;
                bank_sc.insert(name, B { a, b });
            }
        }
        // MTP scratch: 8 tokens for batched prompt KV fill, one token for the chain source
        // and the last target hidden row (hprev).
        let mtp_sc: [(&'static str, usize); 7] = [
            ("eraw", 8 * dm.h),
            ("en", 8 * dm.h),
            ("hn", 8 * dm.r),
            ("cat", 16 * dm.r),
            ("xm", 8 * dm.r),
            ("srcm", dm.r),
            ("hprev", dm.r),
        ];
        for &(name, n) in &mtp_sc {
            let (a, b) = g.buffer((n * 4) as u64)?;
            sc.insert(name, B { a, b });
            if bank_on {
                let (a, b) = g.buffer((n * 4) as u64)?;
                bank_sc.insert(name, B { a, b });
            }
        }
        let (a, b) = g.buffer((c.vocab.max(1) * 4) as u64)?;
        sc.insert("out", B { a, b });
        let first_attn = (0..c.n_layer).find(|&l| c.full_attn[l]).unwrap_or(0);
        let idx = match (w.get(&format!("blk.{first_attn}.indexer.q_proj.weight")), w.get(&format!("blk.{first_attn}.indexer.k_proj.weight"))) {
            (Some(q), Some(k)) if k.rows > 0 && q.rows % k.rows == 0 && q.rows <= 512 => Some((q.rows / k.rows, k.rows)),
            _ => None,
        };
        let max_t = if idx.is_some() || c.mla.is_some() || (dm.nh / dm.nkv.max(1) <= 8 && dm.hd <= 512) { max_t } else { max_t.min(MAX_KEYS) };
        let (ih, ihd) = idx.unwrap_or((1, 128));
        // LMX_KBLK_Q8: pack indexer K blocks as q8 (32-dim groups) instead of fp16.
        // Falls back to fp16 when ihd is not a multiple of 32 or outside [32, 512].
        let kblk_q8 = kblk_q8_on() && idx.is_some() && ihd >= 32 && ihd <= 512 && ihd % 32 == 0;
        // LMX_KBLK_SOA: SoA [word][idx_nblk] K-block layout; applies to all layers (incl. MTP).
        let kblk_soa = kblk_soa_on() && idx.is_some();
        // LMX_IDX_DP4A: int8 dot (DP4A) indexer scoring, default off. Requires q8 K blocks,
        // device shader_integer_dot_product and ihd <= 256 (idx_prep shared buf limit).
        let idx_dp4a = kblk_q8
            && g.dot8
            && ihd <= 256
            && matches!(std::env::var("LMX_IDX_DP4A").unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on");
        let kblk_words = kblk_words_h(ihd, kblk_q8);
        // LMX_IDX_CTX caps the indexer/context scratch allocated at load (default: max_t).
        // At 100K (131072 cap) this saves ~277 MB VRAM vs 512K -> ~+216 expert slots on IQ3_S.
        let idx_max_t = std::env::var("LMX_IDX_CTX").ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v.max(4096)).unwrap_or(max_t).min(max_t);
        let nblk = idx_max_t / 4 + 1;
        let topk_split = std::env::var("LMX_TOPK_SPLIT").map(|v| !matches!(v.as_str(), "0" | "false" | "off")).unwrap_or(true);
        // LMX_TOPK_COMPACT: exact candidate compaction after round 0, default off.
        let topk_compact = topk_split
            && idx.is_some()
            && matches!(std::env::var("LMX_TOPK_COMPACT").unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on");
        let (itopk_hist, itopk_state, itopk_cand) = if idx.is_some() && topk_split {
            let (ha, hb) = g.buffer((64 * 4096 * 4) as u64)?;
            let (sa, sb) = g.buffer((NBI * 8 * 4) as u64)?;
            let cand = if topk_compact {
                let (ca, cb) = g.buffer((NBI * TOPK_CAP * 2 * 4) as u64)?;
                Some(B { a: ca, b: cb })
            } else {
                None
            };
            (Some(B { a: ha, b: hb }), Some(B { a: sa, b: sb }), cand)
        } else {
            (None, None, None)
        };
        let part_n = dm.nh * (if idx.is_some() { ZT * MAX_KEYS.div_ceil(ATTN_SPLIT) } else { max_t.div_ceil(ATTN_SPLIT) }) * (dm.hd + 2);
        for (name, n) in [
            ("hh", dm.nu * dm.ff),
            ("yh", dm.h),
            ("part", part_n),
            ("iq", NB * ih * ihd),
            ("iq8", NB * ih * (ihd / 4 + ihd / 32)),
            ("ik", NB * ihd),
            ("pooled", (NB / 4 + 2) * ihd),
            ("isc", NBI * nblk),
            ("sel", NB * NSEL),
            ("brope_dev", (NB / 4 + 2) * dm.rd),
        ] {
            let (a, b) = g.buffer((n.max(1) * 4) as u64)?;
            sc.insert(name, B { a, b });
        }
        let np = NB * dm.nu;
        let (pairs, pw, tp) = (np * 8, np * 9, np * 10);
        let meta_len = np * 11;
        let (a, b) = g.buffer((meta_len * 4) as u64)?;
        sc.insert("meta", B { a, b });
        if !bank_sc.is_empty() {
            let (a, b) = g.buffer((meta_len * 4) as u64)?;
            bank_sc.insert("meta", B { a, b });
            for name in ["iq", "iq8", "ik", "sel", "pooled", "brope_dev"] {
                if let Some(&B { b: _, .. }) = sc.get(name) {
                    let per = match name {
                        "iq" => NB * ih * ihd,
                        "iq8" => NB * ih * (ihd / 4 + ihd / 32),
                        "ik" => NB * ihd,
                        "sel" => NB * NSEL,
                        "pooled" => (NB / 4 + 2) * ihd,
                        _ => (NB / 4 + 2) * dm.rd,
                    };
                    let (a, b) = g.buffer((per * 4) as u64)?;
                    bank_sc.insert(name, B { a, b });
                }
            }
        }
        let ho = Host {
            emb: 0,
            rope: NB * dm.r,
            e: NB * (dm.r + dm.rd),
            routed: NB * (dm.r + dm.rd + dm.pe),
            meta: NB * (dm.r + dm.rd + dm.pe + dm.h),
            meta_len,
            pairs,
            pw,
            tp,
            brope: NB * (dm.r + dm.rd + dm.pe + dm.h) + meta_len,
        };
        let kv_q8 = dm.hd % 64 == 0 && std::env::var("LMX_KVF16").is_err();
        let kv_row = (0..c.n_layer).map(|l| { let (hd, nkv) = if c.gemma { (c.head_dims[l], c.kv_heads[l]) } else { (dm.hd, dm.nkv) }; if kv_q8 { nkv * (hd + hd / 16) } else { nkv * hd * 2 } }).max().unwrap_or(0);
        let min_slot = (0..c.n_layer).map(|l| cpu.expert_bytes(moe_l(l), 0).iter().map(|p| p.len()).sum::<usize>()).min().unwrap_or(0);
        let kv_pt = ((min_slot.next_multiple_of(256) / (2 * kv_row)) / 4 * 4).max(64);
        let kv_page_bytes = (kv_pt * 2 * kv_row) as u64;
        // LMX_KV_HOST: keep paged KV in host RAM (BDA-addressable host buffers) and gather the
        // selected rows into a small VRAM scratch before attention. Needs the sparse indexer path.
        let kv_host = std::env::var("LMX_KV_HOST").is_ok()
            && idx.is_some()
            && dm.nkv > 0
            && dm.nh / dm.nkv.max(1) <= 8
            && dm.nh / dm.nkv.max(1) > 0
            && dm.hd <= 512
            && kv_q8
            && c.swa.iter().all(|s| !*s)
            && !crate::config::old_attn();
        let kv_host_chunk_pages = ((64u64 << 20) / kv_page_bytes.max(1)).max(1) as usize;
        let kv_dedup_on = std::env::var("LMX_KV_DEDUP").map(|v| !matches!(v.as_str(), "0" | "false" | "off")).unwrap_or(true);
        // LMX_KV_CACHE: persistent 4-way set-associative KV block cache in VRAM on top of host KV.
        // Off with LMX_KV_CACHE=0/false/off (old per-call dedup / gather behavior, same VRAM).
        let kvc_on = std::env::var("LMX_KV_CACHE").map(|v| !matches!(v.as_str(), "0" | "false" | "off")).unwrap_or(true);
        let kvc_p = kvc_blocks_spec(std::env::var("LMX_KVC_BLOCKS").ok().as_deref());
        let kv_cache = kvc_on && kv_host && kv_dedup_on && idx.is_some() && kv_pt % 4 == 0;
        let pool_slots = if kv_cache { kvc_p + KV_DEDUP_SLOTS } else { KV_DEDUP_SLOTS };
        let (kv_kg, kv_vg) = if kv_host {
            let hw = kv_words_h(dm.hd, kv_q8);
            // Slot block = 4 token rows; when kv_cache is on slots [0,P) are cached blocks and
            // [P,P+S) are scratch/overflow, otherwise the same S-slot scratch as before.
            let words = (pool_slots * 4 * dm.nkv.max(1) * hw) as u64;
            let (a1, b1) = g.buffer(words * 4)?;
            let (a2, b2) = g.buffer(words * 4)?;
            (Some(B { a: a1, b: b1 }), Some(B { a: a2, b: b2 }))
        } else {
            (None, None)
        };
        let (kv_dedup, kv_entries, kv_uniq, kv_remap) = if kv_host && kv_dedup_on {
            let eb = nblk;
            let (ea, ebuf) = g.buffer((eb * 4) as u64)?;
            g.fill_zero(ebuf, (eb * 4) as u64);
            g.submit_wait()?;
            let (ua, ub) = g.buffer((KV_DEDUP_SLOTS * 4) as u64)?;
            let (ra, rb) = g.buffer((KV_DEDUP_SLOTS * 4) as u64)?;
            (true, Some(B { a: ea, b: ebuf }), Some(B { a: ua, b: ub }), Some(B { a: ra, b: rb }))
        } else {
            (false, None, None, None)
        };
        let max_pages = idx_max_t.div_ceil(kv_pt) + 1;
        let mut state_bytes = Vec::new();
        let mut conv = Vec::new();
        let mut ssm = Vec::new();
        let mut kc = Vec::new();
        let mut vc = Vec::new();
        let mut kblk = Vec::new();
        let mut ikpart = Vec::new();
        let mut mla_cache: Vec<Option<B>> = Vec::new();
        for l in 0..c.n_layer {
            if let Some((kvr, _, _)) = c.mla {
                let (a, b) = g.buffer((max_t * (kvr + c.rope_dims) * 2) as u64)?;
                mla_cache.push(Some(B { a, b }));
                conv.push(None);
                ssm.push(None);
                kc.push(None);
                vc.push(None);
                kblk.push(None);
                ikpart.push(None);
                continue;
            }
            mla_cache.push(None);
            if c.full_attn[l] {
                conv.push(None);
                ssm.push(None);
                let (ka, kb) = g.buffer((max_pages * 8) as u64)?;
                let (va, vb) = g.buffer((max_pages * 8) as u64)?;
                kc.push(Some(B { a: ka, b: kb }));
                vc.push(Some(B { a: va, b: vb }));
                let (ba, bb) = g.buffer((nblk * kblk_words * 4) as u64)?;
                kblk.push(Some(B { a: ba, b: bb }));
                let ps = (4 * ihd * 4) as u64;
                let (pa, pb) = g.buffer(ps)?;
                state_bytes.push((pb, ps));
                ikpart.push(Some(B { a: pa, b: pb }));
            } else {
                kblk.push(None);
                ikpart.push(None);
                let (cs, ss) = if c.shortconv[l] {
                    ((sc_taps.saturating_sub(1).max(1) * dm.h * 4) as u64, 4u64)
                } else {
                    ((c.conv_k.saturating_sub(1).max(1) * dm.ch * 4) as u64, (dm.vh * dm.d * dm.d * 4) as u64)
                };
                let (ca, cb) = g.buffer(cs)?;
                let (sa, sb) = g.buffer(ss)?;
                state_bytes.push((cb, cs));
                state_bytes.push((sb, ss));
                conv.push(Some(B { a: ca, b: cb }));
                ssm.push(Some(B { a: sa, b: sb }));
                kc.push(None);
                vc.push(None);
            }
        }
        let mtp = w.contains_key(&format!("blk.{}.nextn.eh_proj.weight", c.n_layer));
        let (mtp_ik, mtp_ik_bytes) = if mtp {
            let bytes = (4 * ihd * 4) as u64;
            let (a, b) = g.buffer(bytes)?;
            (Some(B { a, b }), bytes)
        } else {
            (None, 0)
        };
        if mtp {
            conv.push(None);
            ssm.push(None);
            let (ka, kb) = g.buffer((max_pages * 8) as u64)?;
            let (va, vb) = g.buffer((max_pages * 8) as u64)?;
            kc.push(Some(B { a: ka, b: kb }));
            vc.push(Some(B { a: va, b: vb }));
            let (ba, bb) = g.buffer((nblk * kblk_words * 4) as u64)?;
            kblk.push(Some(B { a: ba, b: bb }));
            let ps = (4 * ihd * 4) as u64;
            let (pa, pb) = g.buffer(ps)?;
            state_bytes.push((pb, ps));
            ikpart.push(Some(B { a: pa, b: pb }));
        }
        let mut kvc_lid: Vec<u32> = Vec::new();
        let mut kvc_meta = None;
        let mut kvc_blkver = None;
        let mut kvc_tasks = None;
        let mut kvc_cnt = None;
        if kv_cache {
            let mut ord = 0u32;
            for k in kc.iter() {
                if k.is_some() {
                    kvc_lid.push(ord);
                    ord += 1;
                } else {
                    kvc_lid.push(u32::MAX);
                }
            }
            let nattn = ord as usize;
            let meta_bytes = (4 * kvc_p * 4) as u64;
            let blkver_bytes = (nattn * nblk * 4).max(4) as u64;
            let tasks_bytes = (4 * KV_DEDUP_SLOTS * 4) as u64;
            let (ma, mbuf) = g.buffer(meta_bytes)?;
            let (ba, bbuf) = g.buffer(blkver_bytes)?;
            let (ta, tbuf) = g.buffer(tasks_bytes)?;
            let (ca, cbuf) = g.buffer(12)?;
            g.fill_zero(mbuf, meta_bytes);
            g.fill_zero(bbuf, blkver_bytes);
            g.fill_zero(cbuf, 12);
            g.submit_wait()?;
            kvc_meta = Some(B { a: ma, b: mbuf });
            kvc_blkver = Some(B { a: ba, b: bbuf });
            kvc_tasks = Some(B { a: ta, b: tbuf });
            kvc_cnt = Some(B { a: ca, b: cbuf });
        }
        let hl = (3 * c.conv_k.saturating_sub(1).max(1) * dm.r * 4) as u64;
        let (pa, pb) = g.buffer(hl)?;
        state_bytes.push((pb, hl));
        let mut snap_bufs = Vec::with_capacity(state_bytes.len());
        let mut base_bufs = Vec::with_capacity(state_bytes.len());
        let mut trail_bufs = Vec::new();
        for &(_, n) in &state_bytes {
            snap_bufs.push(g.buffer(n)?.1);
            base_bufs.push(g.buffer(n)?.1);
            if cfg!(windows) {
                trail_bufs.push(g.buffer(n)?.1);
            }
        }
        let (snap_hprev, base_hprev, trail_hprev) = if mtp {
            let hb = (dm.r * 4) as u64;
            (Some(g.buffer(hb)?.1), Some(g.buffer(hb)?.1), if cfg!(windows) { Some(g.buffer(hb)?.1) } else { None })
        } else {
            (None, None, None)
        };
        let hin = g.host_buffer(((ho.brope + (NB / 4 + 2) * dm.rd) * 4) as u64)?;
        let bank_host = if bank_sc.is_empty() { None } else { Some((g.host_buffer(((ho.brope + (NB / 4 + 2) * dm.rd) * 4) as u64)?, g.readback_buffer(((NB * (dm.h + dm.ne) + c.vocab) * 4) as u64)?)) };
        let hout = g.readback_buffer(((NB * (dm.h + dm.ne) + c.vocab) * 4) as u64)?;
        let mut exp_sizes = Vec::with_capacity(c.n_layer);
        let mut exp_kind = Vec::with_capacity(c.n_layer);
        let mut gpu_exp = true;
        for l in 0..c.n_layer {
            let ex = cpu.expert_bytes(moe_l(l), 0);
            exp_sizes.push([ex[0].len(), ex[1].len(), ex[2].len()]);
            let ty = cpu.expert_types(moe_l(l));
            match (gpu_kind(ty[0]), gpu_kind(ty[1]), gpu_kind(ty[2])) {
                (Some(a), Some(b), Some(d)) if a == b => exp_kind.push([a, d]),
                _ => {
                    gpu_exp = false;
                    exp_kind.push([0, 0]);
                }
            }
        }
        if exp_kind.iter().flatten().any(|k| matches!(k, 15 | 17)) {
            for (n, spv) in gpu::IQ1 {
                g.add_pipeline(n, spv)?;
            }
        }
        let gt = expert_grid();
        let gbytes: Vec<u8> = gt.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (grid, gbuf, goff) = g.arena_alloc(gbytes.len() as u64)?;
        g.upload(gbuf, goff, &gbytes)?;
        let layer_size: Vec<u64> = exp_sizes.iter().map(|s| (s.iter().sum::<usize>() as u64 + 255) & !255).collect();
        let mut class_size = layer_size.clone();
        class_size.sort_unstable();
        class_size.dedup();
        let layer_class: Vec<usize> = layer_size.iter().map(|s| class_size.iter().position(|x| x == s).unwrap_or(0)).collect();
        let margin = std::env::var("LMX_MARGIN_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(if cfg!(target_os = "macos") { (vram_budget / 5 >> 20).clamp(1200, 2500) } else if cfg!(target_os = "linux") { 800 } else { 400 }) << 20;
        let dfl_plan = draft;
        // MTP needs state checkpoints + argmax readback for multi-draft verify. Allocate
        // slots for the configured draft depth (LMX_MTP_N) so 7 slots do not steal expert cache.
        let ck_cap = if draft {
            df_ck
        } else if mtp {
            std::env::var("LMX_MTP_N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).clamp(1, df_ck)
        } else {
            df_ck
        };
        let mtp_plan = mtp || dfl_plan;
        let ck_slots = if mtp_plan { ck_cap as u64 } else { 1 };
        let mtp_extra = if mtp_plan { state_bytes.iter().map(|s| s.1).sum::<u64>() * ck_slots + (8 * c.vocab * 4) as u64 } else { 0 } + if dfl_plan { 420u64 << 20 } else { 0 };
        let mtp_slots_want = if mtp && gpu_exp { crate::config::mtp_slots() } else { 0 };
        let mtp_slots = if mtp_slots_want > 0 {
            let ml = c.n_layer;
            let has_all = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
                .iter()
                .all(|suf| cpu.weights().any(|(n, _)| *n == format!("blk.{ml}.{suf}")));
            if has_all {
                let ty = cpu.expert_types(ml);
                if let (Some(a), Some(b), Some(d)) = (gpu_kind(ty[0]), gpu_kind(ty[1]), gpu_kind(ty[2])) {
                    if a == b {
                        let ex = cpu.expert_bytes(ml, 0);
                        let sizes = [ex[0].len(), ex[1].len(), ex[2].len()];
                        let sbytes = (sizes.iter().sum::<usize>() as u64 + 255) & !255;
                        let mut ms_slots = Vec::with_capacity(mtp_slots_want);
                        for _ in 0..mtp_slots_want {
                            match g.arena_alloc(sbytes) {
                                Ok(s) => ms_slots.push(s),
                                Err(_) => break,
                            }
                        }
                        let got = ms_slots.len();
                        if got > 0 {
                            let ms_kind = [a, d];
                            let ms_moe_x = dm.h <= 3072;
                            crate::ipc::log("info", format!("MTP expert cache: {got} slots ({:.1} MiB, types {ms_kind:?})", (got as u64 * sbytes) as f64 / (1u64 << 20) as f64));
                            Some(MtpSlots {
                                slots: ms_slots,
                                slot_of: vec![None; c.n_expert],
                                owner: vec![None; got],
                                counts: vec![0.0; c.n_expert],
                                exp_sizes: sizes,
                                exp_kind: ms_kind,
                                moe_x: ms_moe_x,
                                hits: 0,
                                misses: 0,
                                swaps: 0,
                            })
                        } else {
                            None
                        }
                    } else { None }
                } else { None }
            } else { None }
        } else {
            None
        };
        let zs_on = gpu_exp && zs_requested();
        let zs_extra = if zs_on {
            let stride = (128 + dm.h + 63) & !63;
            let zsm_stride = (32 + dm.h + 31) & !31;
            let guard: u64 = if cfg!(windows) || crate::config::zs_noguard() { 0 } else { state_bytes.iter().map(|s| s.1).sum() };
            let mail = ((c.n_layer * ZT * stride + 64 + dm.pe) * 4) as u64;
            let late = (c.n_layer * (LATE_HEAD + ZT * dm.h) * 4) as u64;
            guard + mail + late + (c.n_layer * ZT * zsm_stride * 4) as u64 + (c.n_layer * ZT * dm.s * 4) as u64 + 704 * 4
        } else { 0 };
        let reserve = mtp_extra + zs_extra;
        let free = vram_budget.saturating_sub(g.vram_used + margin + reserve);
        let cap = std::env::var("LMX_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
        let n_attn = kc.iter().filter(|k| k.is_some()).count();
        let kv_need = n_attn * max_pages;
        let mut slots = Vec::new();
        let mut slot_class = Vec::new();
        if !gpu_exp || class_size.iter().all(|s| *s < kv_page_bytes) {
            class_size = vec![kv_page_bytes];
            for _ in 0..kv_need {
                slots.push(g.arena_alloc(kv_page_bytes)?);
                slot_class.push(0);
            }
        } else {
            let slot_limit = vram_budget.saturating_sub(margin + reserve);
            for (ci, &cs) in class_size.iter().enumerate() {
                let lc = layer_class.iter().filter(|&&x| x == ci).count();
                let share = free * lc as u64 / c.n_layer as u64;
                let want = ((share / cs.max(1)) as usize).min(lc * c.n_expert);
                for _ in 0..want {
                    if g.slack() < cs && g.vram_used + g.chunk.max(cs) > slot_limit {
                        break;
                    }
                    match g.arena_alloc(cs) {
                        Ok(s) => {
                            slots.push(s);
                            slot_class.push(ci);
                        }
                        Err(_) => break,
                    }
                }
            }
        }
        let n = slots.len();
        let stream_slot = layer_size.iter().copied().max().unwrap_or(0) as usize;
        let stream_n = std::env::var("LMX_STREAM").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let stream_cap = stream_slot * stream_n;
        let stream = if gpu_exp && stream_cap > 0 { Some(g.host_buffer(stream_cap as u64)?) } else { None };
        let mut gm = GpuModel {
            g,
            cpu: Arc::clone(&cpu),
            w,
            sc,
            conv,
            ssm,
            kc,
            vc,
            kblk,
            ikpart,
            idx,
            itopk_hist,
            itopk_state,
            itopk_cand,
            topk_split,
            topk_compact,
            ple_hist: B { a: pa, b: pb },
            state_bytes,
            snap_bufs,
            base_bufs,
            trail_bufs,
            hin,
            hout,
            dm,
            ho,
            max_t,
            df_ck,
            ck_cap,
            fill_only: false,
            last_pipe: false,
            mtp_ik,
            mtp_ik_bytes,
            snap_hprev,
            base_hprev,
            trail_hprev,
            dnb,
            idx_nblk: nblk,
            t_gpu: 0.0,
            t_experts: 0.0,
            t_host: 0.0,
            t_fwd: 0.0,
            t_maint: 0.0,
            slow_calls: 0,
            t_slow: 0.0,
            slots,
            slot_of: HashMap::new(),
            owner: vec![None; n],
            slot_class,
            layer_class,
            class_size,
            exp_ok: gpu_exp,
            exp_cap: cap,
            kv_pt,
            kv_row,
            kv_q8,
            kblk_q8,
            kblk_soa,
            idx_dp4a,
            kv_page_bytes,
            kv_pages: 0,
            kv_slot: Vec::new(),
            kv_host,
            kv_host_chunks: Vec::new(),
            kv_host_pages: Vec::new(),
            kv_host_chunk_pages,
            kv_kg,
            kv_vg,
            kv_dedup,
            kv_entries,
            kv_uniq,
            kv_remap,
            kv_epoch: 0,
            kv_cache,
            kvc_meta,
            kvc_blkver,
            kvc_tasks,
            kvc_cnt,
            kvc_lid,
            kvc_p,
            kvc_step: 0,
            kvc_pin: 0,
            counts: vec![0.0; c.n_layer * c.n_expert],
            lcnu,
            lcnu_scale: lcnu_scale(),
            lcnu_ema: if lcnu { vec![0.0; c.n_layer * c.n_expert] } else { Vec::new() },
            lcnu_freq: if lcnu { vec![0.0; c.n_layer * c.n_expert] } else { Vec::new() },
            lcnu_visits: if lcnu { vec![0.0; c.n_layer] } else { Vec::new() },
            lcnu_once: if lcnu { vec![false; c.n_expert] } else { Vec::new() },
            warm_stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            cold: 0,
            exp_sizes,
            exp_kind,
            moe_x: Vec::new(),
            grid,
            hits: 0,
            misses: 0,
            swaps: 0,
            zs: None,
            defer_ple: false,
            ple_req: (0, 0, 0),
            bank: None,
            pipe: false,
            mtp,
            mtp_slots,
            ck: HashMap::new(),
            ck_t: u32::MAX,
            ck_n: 1,
            want_argmax: false,
            want_all: false,
            lam: std::env::var("LMX_CBIAS").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.2),
            prot: std::env::var("LMX_CPROT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(5),
            draft_vocab: std::env::var("LMX_DRAFTV").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(65536),
            drafter: None,
            tap_mode: match std::env::var("LMX_TAP").as_deref() { Ok("mean") => 1, Ok("s0") => 2, Ok("s1") => 3, Ok("s2") => 4, Ok("s3") => 5, _ => if cpu.cfg.hc <= 1 { 1 } else { 0 } },
            tap_row: 0,
            tap_layers: Vec::new(),
            tap_buf: None,
            tap_rb: None,
            head_all: false,
            writing: false,
            careful: false,
            prots: 0,
            easy: 2,
            late_run: false,
            marks: Vec::new(),
            late_share: std::env::var("LMX_LATE_SHARE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.2),
            late_cap: std::env::var("LMX_LATE_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.35),
            lag: std::env::var("LMX_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(3),
            swap_most: std::env::var("LMX_SWAPMOST").ok().and_then(|v| v.parse().ok()).unwrap_or(12),
            share: std::env::var("LMX_SHARE").ok().and_then(|v| v.parse().ok()).unwrap_or(2),
            share_max: 0.0,
            uq: 1.0,
            split: false,
            dsplit: false,
            part_n,
            view: false,
            life: vec![0.0; c.n_layer * c.n_expert],
            n_late: 0,
            n_pick: 0,
            n_uniq: 0,
            moe_by_e: vec![Vec::new(); c.n_expert],
            moe_heavy: Vec::new(),
            moe_streamed: HashMap::new(),
            moe_tab: Vec::new(),
            moe_pairs: Vec::new(),
            moe_pw: Vec::new(),
            moe_tp: Vec::new(),
            moe_fill: Vec::new(),
            moe_miss: Vec::new(),
            moe_hit_list: Vec::new(),
            moe_miss_idx: Vec::new(),
            moe_miss_w: Vec::new(),
            moe_zero: Vec::new(),
            hout_mv: Vec::new(),
            hout_lv: Vec::new(),
            moe_stats: crate::config::moe_stats(),
            dense,
            rbias,
            route_mode,
            ebias,
            mla_cache,
            lscale,
            stream,
            copy_plan: 0,
            copy_n: 0,
            stream_cap,
            streamed: 0,
        };
        gm.prots = gm.prots_all(gm.prot);
        gm.pick_head()?;
        if gpu_exp && n > 0 {
            gm.pick_moe()?;
        }
        if gpu_exp && n > 0 && zs_requested() {
            let stride = (128 + dm.h + 63) & !63;
            let mail = gm.g.mailbox_buffer(((c.n_layer * ZT * stride + 64 + dm.pe) * 4) as u64)?;
            unsafe { std::ptr::write_bytes(mail.2, 0, (c.n_layer * ZT * stride + 64 + dm.pe) * 4) };
            let (sa, sb) = gm.g.buffer((c.n_layer * dm.ne * 4) as u64)?;
            let (aa, ab) = gm.g.buffer((n * 8) as u64)?;
            let (ta, tb) = gm.g.buffer((ZT * (8 + 8 * dm.nu) * 4) as u64)?;
            let addrs: Vec<u32> = gm.slots.iter().flat_map(|s| [s.0 as u32, (s.0 >> 32) as u32]).collect();
            gm.g.update_u32(ab, 0, &addrs);
            gm.g.fill_u32(sb, (c.n_layer * dm.ne * 4) as u64, u32::MAX);
            gm.g.submit_wait()?;
            gm.sc.insert("slot_addr", B { a: aa, b: ab });
            let mut iters = 1_000_000u32;
            let mut total = u32::MAX;
            let mut guard = Vec::new();
            if !cfg!(windows) {
                let probe = mail.0 + 400;
                let calib = 20_000u32;
                let p = Push::new().addr(probe).u32(u32::MAX).u32(calib).addr(probe + 8).u32(u32::MAX);
                let t0 = Instant::now();
                gm.g.dispatch("waitf", &p, 1);
                gm.g.submit_wait()?;
                let per = t0.elapsed().as_secs_f64() / calib as f64;
                iters = ((0.25 / per.max(1e-9)) as u64).clamp(20_000, 1_000_000) as u32;
                total = ((1.0 / per.max(1e-9)) as u64).clamp(80_000, 4_000_000) as u32;
                if let Some(v) = std::env::var("LMX_ZS_POLLS").ok().and_then(|v| v.parse::<u32>().ok()) {
                    iters = v.max(1);
                    total = iters.saturating_mul(4);
                }
                if !crate::config::zs_noguard() {
                    for i in 0..gm.state_bytes.len() {
                        let n = gm.state_bytes[i].1;
                        guard.push(gm.g.buffer(n)?.1);
                    }
                }
                crate::ipc::log("info", format!("gpu wait budget {iters} polls per wait, {total} per step ({:.2} us each){}", per * 1e6, if crate::config::zs_noguard() { " [noguard]" } else { "" }));
            }
            let late_n = c.n_layer * (LATE_HEAD + ZT * dm.h) * 4;
            let late = gm.g.mailbox_buffer(late_n as u64)?;
            unsafe { std::ptr::write_bytes(late.2, 0, late_n) };
            let zsm_stride = (32 + dm.h + 31) & !31;
            let zsm_bytes = c.n_layer * ZT * zsm_stride * 4;
            let zsm = gm.g.readback_buffer(zsm_bytes as u64)?;
            unsafe { std::ptr::write_bytes(zsm.2, 0, zsm_bytes) };
            let (ka, kb) = gm.g.buffer((c.n_layer * ZT * dm.s * 4) as u64)?;
            let (ba, bb) = gm.g.buffer(704 * 4)?;
            gm.zs = Some(Zs { late, zsm, keep: B { a: ka, b: kb }, both: B { a: ba, b: bb }, mail, slot_dev: B { a: sa, b: sb }, tab: B { a: ta, b: tb }, host_slot: vec![u32::MAX; c.n_layer * dm.ne], dirty: false, seq: 0, stride, zsm_stride, iters, total, cool: 0, redo: 0, guard });
            gm.pick_turbo()?;
        }
        let dfl = draft;
        if gm.mtp || dfl {
            let ksz = (4 * ihd * 4) as u64;
            let mut states: Vec<(B, u64)> = Vec::new();
            for l in 0..gm.conv.len() {
                if let Some(b) = gm.conv[l] {
                    states.push((b, (c.conv_k.saturating_sub(1).max(1) * dm.ch * 4) as u64));
                }
                if let Some(b) = gm.ssm[l] {
                    states.push((b, (dm.vh * dm.d * dm.d * 4) as u64));
                }
            }
            for b in gm.ikpart.iter().flatten() {
                states.push((*b, ksz));
            }
            states.push((gm.ple_hist, (3 * c.conv_k.saturating_sub(1).max(1) * dm.r * 4) as u64));
            for (b, size) in states {
                let (ca, cb) = gm.g.buffer(size * ck_slots)?;
                gm.ck.insert(b.a, (B { a: ca, b: cb }, b.b, size));
            }
            let (oa, ob) = gm.g.buffer((8 * c.vocab * 4) as u64)?;
            gm.sc.insert("out", B { a: oa, b: ob });
            gm.hout = gm.g.readback_buffer(((NB * (dm.h + dm.ne) + 8 * c.vocab) * 4) as u64)?;
        }
        if let Some((bh, bo)) = bank_host {
            let mut full = gm.sc.clone();
            for (k, v) in bank_sc {
                full.insert(k, v);
            }
            let stream = if gm.stream.is_some() { Some(gm.g.host_buffer(gm.stream_cap as u64)?) } else { None };
            gm.bank = Some(Bank { sc: full, hin: bh, hout: bo, stream });
        }
        gm.build_copy_plan()?;
        gm.reset()?;
        Ok(gm)
    }

    pub fn prots_all(&self, prot: usize) -> u32 {
        (0..ZT).map(|t| (prot.min(15) as u32) << (4 * t)).sum()
    }

}

impl Drop for GpuModel {
    fn drop(&mut self) {
        self.warm_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

