#![allow(dead_code)]
use crate::gpu::{self, Gpu, GpuWeight, Push};
use crate::model::Model;
use ash::vk;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const NB: usize = 256;
pub const DF_CK_DEFAULT: usize = 7;
fn df_ck_parse(v: Option<&str>) -> usize {
    v.and_then(|s| s.parse::<usize>().ok()).filter(|&n| (1..=DF_CK_DEFAULT).contains(&n)).unwrap_or(DF_CK_DEFAULT)
}
fn df_ck_from_env() -> usize {
    df_ck_parse(std::env::var("LMX_DFCK").ok().as_deref())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DnbMode {
    Off,
    Auto,
    Fixed(usize),
}
impl DnbMode {
    fn nb_run(self, block: usize, df_ck: usize) -> usize {
        match self {
            DnbMode::Off => block,
            DnbMode::Auto => block.min(df_ck + 1).max(2),
            DnbMode::Fixed(n) => block.min(n).max(2),
        }
    }
}
fn dnb_parse(v: Option<&str>) -> DnbMode {
    match v.map(str::trim) {
        None | Some("") | Some("0") | Some("off") => DnbMode::Off,
        Some("auto") | Some("1") => DnbMode::Auto,
        Some(s) => match s.parse::<usize>() {
            Ok(n) if n >= 2 => DnbMode::Fixed(n),
            _ => DnbMode::Off,
        },
    }
}
fn dnb_from_env() -> DnbMode {
    dnb_parse(std::env::var("LMX_DNB").ok().as_deref())
}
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

const ZS_DOOM: usize = 66;
/// Zero-stall CPU experts are strictly opt-in: only an explicit `LMX_NOZS=0`
/// (or `false`/`off`) enables the path; unset or `1` keeps the synchronous path.
fn zs_requested() -> bool {
    matches!(std::env::var("LMX_NOZS").map(|v| v.trim().to_ascii_lowercase()), Ok(v) if matches!(v.as_str(), "0" | "false" | "off"))
}

fn zs_cool() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("LMX_ZS_COOL").ok().and_then(|v| v.parse().ok()).unwrap_or(8).min(64))
}

static DBG_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DBG_ITEMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DBG_PAIRS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DBG_ONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DBG_B: [std::sync::atomic::AtomicU64; 8] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
static DBG_BP: [std::sync::atomic::AtomicU64; 8] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

unsafe impl Send for GpuModel {}
unsafe impl Sync for GpuModel {}

fn groups(n: usize, per: usize) -> u32 {
    n.div_ceil(per) as u32
}

/// Words per (token, kv head) row of the paged KV cache, mirroring kvpage.glsl.
fn kv_words_h(hd: usize, q8: bool) -> usize {
    if q8 { hd / 4 + hd / 64 } else { hd / 2 }
}

/// Words per indexer K block: fp16 pairs, or q8_0-style int8 + one f32 scale per 32 dims.
fn kblk_words_h(ihd: usize, q8: bool) -> usize {
    if q8 { ihd / 4 + ihd / 32 } else { ihd / 2 }
}

/// Cache capacity LMX_KVC_BLOCKS: power of two >= 1024, default 8192.
fn kvc_blocks_spec(v: Option<&str>) -> usize {
    v.and_then(|s| s.parse::<usize>().ok()).filter(|p| *p >= 1024 && p.is_power_of_two()).unwrap_or(8192)
}

// kvc_meta.lru holds one u32 timestamp per way. kvc_lookup.comp starts
// best_lru = 0xFFFFFFFF (PENDING) and evicts only when `lr < best_lru`, so
// 0xFFFFFFFF means "infinite recency" and a written step must stay below it.
// Low bits encode the (layer id, sub-chunk index) ordinal: without them, every
// layer of a forward batch shared one kvc_step, phase 1's `lr < best_lru` saw
// ties and fell back to lowest-way eviction across the attention layers. High
// bits hold the batch epoch, preserving recency order across batches.
const KVC_LRU_ORD_BITS: u32 = 16;
const KVC_LRU_SUB_BITS: u32 = 6; // 2*NB / ZT = 64 sub-chunks per layer
const KVC_LRU_EPOCH_MAX: u32 = (u32::MAX >> KVC_LRU_ORD_BITS) - 1; // 0xFFFE

/// Monotonic LRU timestamp for one kvc_lookup call (all three phases).
/// Earlier layers/sub-chunks in a batch get smaller values, so a way touched
/// earlier in the pass is evicted before one touched later.
fn kvc_step_for(kvc_step: u32, lid: u32, sub: u32) -> u32 {
    let ord = (lid << KVC_LRU_SUB_BITS) | sub;
    debug_assert!((1..=KVC_LRU_EPOCH_MAX).contains(&kvc_step));
    debug_assert!(sub < (1 << KVC_LRU_SUB_BITS) && ord <= (u32::MAX >> KVC_LRU_ORD_BITS));
    (kvc_step << KVC_LRU_ORD_BITS) | ord
}

/// Advance the per-batch epoch; signals when stored lru must be zeroed before
/// restarting at epoch 1, so packed timestamps never wrap back below old ones.
fn kvc_step_next(kvc_step: u32) -> (u32, bool) {
    if kvc_step >= KVC_LRU_EPOCH_MAX { (1, true) } else { (kvc_step + 1, false) }
}

static KVC_COPY_CFG: std::sync::OnceLock<(bool, u32, u32)> = std::sync::OnceLock::new();

/// kvc_copy dispatch tuning: LMX_KVC_OLD=1 restores the original 512-WG shader;
/// LMX_KVC_WGS sets the persistent grid (default 128); LMX_KVC_TPG picks 32 or 64
/// threads per task (default 64, 4 tasks per 256-thread workgroup).
fn kvc_copy_cfg() -> (bool, u32, u32) {
    *KVC_COPY_CFG.get_or_init(|| {
        let old = matches!(std::env::var("LMX_KVC_OLD").ok().as_deref().map(str::trim).map(str::to_ascii_lowercase).as_deref(), Some("1" | "true" | "on"));
        let wgs = std::env::var("LMX_KVC_WGS").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(128).clamp(1, 1024);
        let tpg = if std::env::var("LMX_KVC_TPG").ok().as_deref() == Some("32") { 32 } else { 64 };
        (old, wgs, tpg)
    })
}

pub fn gpu_kind(ty: u32) -> Option<u32> {
    match ty {
        12 => Some(3),
        16 => Some(4),
        17 => Some(5),
        22 => Some(6),
        18 => Some(7),
        21 => Some(8),
        23 => Some(9),
        14 => Some(10),
        13 => Some(11),
        8 => Some(12),
        39 => Some(13),
        2 => Some(14),
        19 => Some(15),
        29 => Some(17),
        _ => None,
    }
}

static KBLK_Q8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// LMX_KBLK_Q8: default off (0/false/off/unset = old fp16 K blocks).
fn kblk_q8_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

fn kblk_q8_on() -> bool {
    *KBLK_Q8.get_or_init(|| kblk_q8_parse(std::env::var("LMX_KBLK_Q8").ok().as_deref()))
}

static KBLK_SOA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// LMX_KBLK_SOA: transpose indexer K blocks to SoA [word][nblk], default off.
fn kblk_soa_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

fn kblk_soa_on() -> bool {
    *KBLK_SOA.get_or_init(|| kblk_soa_parse(std::env::var("LMX_KBLK_SOA").ok().as_deref()))
}

static EXPEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn expec_parse(v: Option<&str>) -> bool {
    !matches!(v.unwrap_or_default().to_ascii_lowercase().as_str(), "0" | "false" | "off")
}

fn expec_on() -> bool {
    *EXPEC.get_or_init(|| expec_parse(std::env::var("LMX_EXPEC").ok().as_deref()))
}

static M4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn m4_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

fn m4_on() -> bool {
    *M4.get_or_init(|| m4_parse(std::env::var("LMX_MOE_M4").ok().as_deref()))
}

static M5: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn m5_parse(v: Option<&str>) -> bool {
    !matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "0" | "false" | "off")
}

fn m5_on() -> bool {
    *M5.get_or_init(|| m5_parse(std::env::var("LMX_MOE_M5").ok().as_deref()))
}

static CB8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn cb8_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

pub fn moe_cb8() -> bool {
    *CB8.get_or_init(|| cb8_parse(std::env::var("LMX_MOE_CB8").ok().as_deref()))
}

static CBK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn cbk_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

pub fn moe_cbk() -> bool {
    *CBK.get_or_init(|| cbk_parse(std::env::var("LMX_MOE_CBK").ok().as_deref()))
}

static LCNU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// LMX_LCNU: default off (0/false/off/unset = old counts/MiB residency).
fn lcnu_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

fn lcnu_on() -> bool {
    *LCNU.get_or_init(|| lcnu_parse(std::env::var("LMX_LCNU").ok().as_deref()))
}

fn lcnu_scale_parse(v: Option<&str>) -> f32 {
    v.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(64.0)
}

static LCNU_SCALE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();

fn lcnu_scale() -> f32 {
    *LCNU_SCALE.get_or_init(|| lcnu_scale_parse(std::env::var("LMX_LCNU_SCALE").ok().as_deref()))
}

/// LMX_DECAY: per-token decay of residency counts, clamped to 0.9..=1.0 (default 0.995).
fn decay_parse(v: Option<&str>) -> f32 {
    v.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.9, 1.0))
        .unwrap_or(0.995)
}

static DECAY: std::sync::OnceLock<f32> = std::sync::OnceLock::new();

fn decay_value() -> f32 {
    *DECAY.get_or_init(|| decay_parse(std::env::var("LMX_DECAY").ok().as_deref()))
}

static NESTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// LMX_NESTED: default off (0/false/off/unset = exact slot classes only).
fn nested_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

fn nested_on() -> bool {
    *NESTED.get_or_init(|| nested_parse(std::env::var("LMX_NESTED").ok().as_deref()))
}

static ZS_BATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// LMX_ZS_BATCH: default off; any set value except 0/false/off (case-insensitive) enables it.
fn zs_force_batch() -> bool {
    *ZS_BATCH.get_or_init(|| matches!(std::env::var("LMX_ZS_BATCH").ok().as_deref().map(str::trim).map(str::to_ascii_lowercase).as_deref(), Some(v) if !matches!(v, "0" | "false" | "off")))
}

const CBK_PIPES: &[(u32, &str, &str, &str, &str)] = &[
    (4, "moen_gu", "moen_gu_k4_cb", "moen_gu_k4_cb_m4", "moen_gu_k4_cb_m5"),
    (5, "moen_gu", "moen_gu_k5_cb", "moen_gu_k5_cb_m4", "moen_gu_k5_cb_m5"),
    (6, "moen_gu", "moen_gu_k6_cb", "moen_gu_k6_cb_m4", "moen_gu_k6_cb_m5"),
    (7, "moen_gu", "moen_gu_k7_cb", "moen_gu_k7_cb_m4", "moen_gu_k7_cb_m5"),
    (17, "moen_gu", "moen_gu_k17_cb", "moen_gu_k17_cb_m4", "moen_gu_k17_cb_m5"),
    (4, "moen_down", "moen_down_k4_cb", "moen_down_k4_cb_m4", "moen_down_k4_cb_m5"),
    (5, "moen_down", "moen_down_k5_cb", "moen_down_k5_cb_m4", "moen_down_k5_cb_m5"),
    (6, "moen_down", "moen_down_k6_cb", "moen_down_k6_cb_m4", "moen_down_k6_cb_m5"),
    (7, "moen_down", "moen_down_k7_cb", "moen_down_k7_cb_m4", "moen_down_k7_cb_m5"),
];

pub fn expert_pipe_for(name: &'static str, kind: u32, spec_on: bool) -> &'static str {
    if name == "moen_down" && kind == 3 {
        return "moen_down_k3";
    }
    if spec_on {
        let s = match (name, kind) {
            ("moen_gu", 4) => "moen_gu_k4",
            ("moen_gu", 5) => "moen_gu_k5",
            ("moen_gu", 6) => "moen_gu_k6",
            ("moen_gu", 7) => "moen_gu_k7",
            ("moen_gu", 8) => "moen_gu_k8",
            ("moen_gu", 17) => "moen_gu_k17",
            ("moe_gu", 4) => "moe_gu_k4",
            ("moe_gu", 5) => "moe_gu_k5",
            ("moe_gu", 6) => "moe_gu_k6",
            ("moe_gu", 7) => "moe_gu_k7",
            ("moe_gu", 8) => "moe_gu_k8",
            ("moe_gu", 17) => "moe_gu_k17",
            ("moen_down", 4) => "moen_down_k4",
            ("moen_down", 5) => "moen_down_k5",
            ("moen_down", 6) => "moen_down_k6",
            ("moen_down", 7) => "moen_down_k7",
            ("moen_down", 8) => "moen_down_k8",
            ("moe_down", 6) => "moe_down_k6",
            ("moe_down", 7) => "moe_down_k7",
            ("moe_down", 8) => "moe_down_k8",
            _ => "",
        };
        if !s.is_empty() {
            return s;
        }
    }
    if !matches!(kind, 15 | 17) {
        return name;
    }
    gpu::IQ1.iter().map(|p| p.0).find(|n| n[4..] == *name).expect("expert shader without an IQ1 build")
}

pub fn expert_pipe(name: &'static str, kind: u32) -> &'static str {
    expert_pipe_for(name, kind, expec_on())
}

fn cb8_pipe(name: &'static str, kind: u32, n: usize, m4: bool, m5: bool) -> &'static str {
    if kind != 8u32 || n > 8 {
        return "";
    }
    match (name, m4 && n <= 4, m5 && n == 5) {
        ("moen_gu", true, _) => "moen_gu_k8_cb8_m4",
        ("moen_gu", false, true) => "moen_gu_k8_cb8_m5",
        ("moen_gu", false, false) => "moen_gu_k8_cb8",
        ("moen_down", true, _) => "moen_down_k8_cb8_m4",
        ("moen_down", false, true) => "moen_down_k8_cb8_m5",
        ("moen_down", false, false) => "moen_down_k8_cb8",
        _ => "",
    }
}

fn cbk_pipe(name: &'static str, kind: u32, n: usize, m4: bool, m5: bool) -> &'static str {
    if n > 8 {
        return "";
    }
    CBK_PIPES
        .iter()
        .find(|&&(k, nm, _, _, _)| k == kind && nm == name)
        .map(|&(_, _, cb, cbm4, cbm5)| if m4 && n <= 4 { cbm4 } else if m5 && n == 5 { cbm5 } else { cb })
        .unwrap_or("")
}

pub fn expert_pipe_n(name: &'static str, kind: u32, n: usize) -> &'static str {
    if moe_cb8() && expec_on() {
        let cb8 = cb8_pipe(name, kind, n, m4_on(), m5_on());
        if !cb8.is_empty() && gpu::SPEC.iter().any(|&(p, _)| p == cb8) {
            return cb8;
        }
    }
    if moe_cbk() && expec_on() {
        let cb = cbk_pipe(name, kind, n, m4_on(), m5_on());
        if !cb.is_empty() && gpu::SPEC.iter().any(|&(p, _)| p == cb) {
            return cb;
        }
    }
    if expec_on() && (m4_on() && n <= 4 || m5_on() && n == 5) {
        let (m4, m5) = match (name, kind) {
            ("moen_gu", 4) => ("moen_gu_k4_m4", "moen_gu_k4_m5"),
            ("moen_gu", 5) => ("moen_gu_k5_m4", "moen_gu_k5_m5"),
            ("moen_gu", 6) => ("moen_gu_k6_m4", "moen_gu_k6_m5"),
            ("moen_gu", 7) => ("moen_gu_k7_m4", "moen_gu_k7_m5"),
            ("moen_gu", 8) => ("moen_gu_k8_m4", "moen_gu_k8_m5"),
            ("moen_gu", 17) => ("moen_gu_k17_m4", "moen_gu_k17_m5"),
            ("moen_down", 4) => ("moen_down_k4_m4", "moen_down_k4_m5"),
            ("moen_down", 5) => ("moen_down_k5_m4", "moen_down_k5_m5"),
            ("moen_down", 6) => ("moen_down_k6_m4", "moen_down_k6_m5"),
            ("moen_down", 7) => ("moen_down_k7_m4", "moen_down_k7_m5"),
            ("moen_down", 8) => ("moen_down_k8_m4", "moen_down_k8_m5"),
            _ => ("", ""),
        };
        let p = if m4_on() && n <= 4 { m4 } else { m5 };
        if !p.is_empty() && gpu::SPEC.iter().any(|&(q, _)| q == p) {
            return p;
        }
    }
    expert_pipe(name, kind)
}

pub fn expert_grid() -> Vec<u32> {
    let mut gt = vec![0u32; 4356];
    for (i, v) in crate::iqgrid::IQ2XXS_GRID.iter().enumerate() {
        gt[2 * i] = *v as u32;
        gt[2 * i + 1] = (*v >> 32) as u32;
    }
    for (i, v) in crate::iqgrid::IQ2XS_GRID.iter().enumerate() {
        gt[512 + 2 * i] = *v as u32;
        gt[512 + 2 * i + 1] = (*v >> 32) as u32;
    }
    for (i, v) in crate::iqgrid::IQ2S_GRID.iter().enumerate() {
        gt[1536 + 2 * i] = *v as u32;
        gt[1536 + 2 * i + 1] = (*v >> 32) as u32;
    }
    gt[3584..3840].copy_from_slice(&crate::iqgrid::IQ3XXS_GRID);
    gt[3840..4352].copy_from_slice(&crate::iqgrid::IQ3S_GRID);
    for (i, k) in crate::quant::KVALUES_IQ4NL.iter().enumerate() {
        gt[4352 + i / 4] |= (*k as u8 as u32) << (8 * (i % 4));
    }
    gt.extend(crate::iq1grid::IQ1_PACKED.chunks(2).map(|c| c[0] as u32 | (c[1] as u32) << 16));
    gt
}

/// VRAM bytes of one expert slot for `layer` (matches `layer_size` in `load`).
fn expert_slot_bytes(exp_sizes: &[[usize; 3]], layer: usize) -> u64 {
    exp_sizes
        .get(layer)
        .map(|s| (s.iter().sum::<usize>() as u64 + 255) & !255)
        .unwrap_or(1)
        .max(1)
}

/// LCNU probability estimate for one (layer, expert): EMA of "routed on this
/// layer visit" blended with smoothed visit frequency and prior nu/ne
/// (α=0.3, β=0.5, prior weight 4).
fn lcnu_prob(ema: f32, freq: f32, visits: f32, prior: f32) -> f32 {
    0.5 * ema + 0.5 * (freq + 4.0 * prior) / (visits + 4.0)
}

/// One layer visit observation from the distinct routed experts (once per
/// expert per visit, not per token). Updates every expert's EMA and frequency.
fn lcnu_observe<I: IntoIterator<Item = usize>>(
    ema: &mut [f32],
    freq: &mut [f32],
    visits: &mut [f32],
    once: &mut [bool],
    l: usize,
    ne: usize,
    routed: I,
) {
    if ema.is_empty() || l >= visits.len() || once.len() < ne {
        return;
    }
    visits[l] += 1.0;
    for b in once.iter_mut() {
        *b = false;
    }
    for e in routed {
        if e < ne {
            once[e] = true;
        }
    }
    let base = l * ne;
    for e in 0..ne {
        let k = base + e;
        let hit = once[e];
        ema[k] = 0.7 * ema[k] + if hit { 0.3 } else { 0.0 };
        if hit {
            freq[k] += 1.0;
        }
    }
}

/// Seed LCNU state from saved usage counts so warm-start ranks match prior heat.
fn lcnu_seed(v: &[f32], ema: &mut [f32], freq: &mut [f32], visits: &mut [f32], nl: usize, ne: usize) {
    if v.len() < nl * ne || ema.len() < nl * ne || freq.len() < nl * ne || visits.len() < nl {
        return;
    }
    for l in 0..nl {
        let sum: f32 = v[l * ne..(l + 1) * ne].iter().sum();
        visits[l] = sum.max(1.0);
        for e in 0..ne {
            let k = l * ne + e;
            freq[k] = v[k];
            ema[k] = if sum > 0.0 { (v[k] / sum).clamp(0.0, 1.0) } else { 0.0 };
        }
    }
}

/// Expected hits per MiB of VRAM: a popular expert in a large slot must not
/// crowd out a cheaper expert with a higher hit density (GSQ-RCO mixed sizes).
fn expert_density_w<W: Fn(usize) -> f32>(w: &W, exp_sizes: &[[usize; 3]], ne: usize, key: usize) -> f32 {
    let mib = expert_slot_bytes(exp_sizes, key / ne) as f32 / ((1u64 << 20) as f32);
    w(key) / mib
}

#[cfg(test)]
fn expert_density(counts: &[f32], exp_sizes: &[[usize; 3]], ne: usize, key: usize) -> f32 {
    expert_density_w(&|k| counts[k], exp_sizes, ne, key)
}

/// Candidates for `warm_step` ordered by hits/MiB; picks respect slot class,
/// `ahead` keeps the prefetch order for the remaining dense candidates.
fn warm_picks_w<W: Fn(usize) -> f32>(
    w: &W,
    exp_sizes: &[[usize; 3]],
    ne: usize,
    dense: &[bool],
    layer_class: &[usize],
    slot_of: &HashMap<usize, usize>,
    max: usize,
    mut free: Vec<Vec<usize>>,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut cand: Vec<usize> = (0..dense.len() * ne).filter(|k| !slot_of.contains_key(k) && !dense[k / ne]).collect();
    cand.sort_by(|a, b| {
        expert_density_w(w, exp_sizes, ne, *b)
            .total_cmp(&expert_density_w(w, exp_sizes, ne, *a))
            .then((a % ne).cmp(&(b % ne)))
            .then(a.cmp(b))
    });
    let mut picks = Vec::new();
    let mut ahead = Vec::new();
    for key in cand {
        if picks.len() < max && !free.iter().all(|f| f.is_empty()) {
            if let Some(slot) = free[layer_class[key / ne]].pop() {
                picks.push((key, slot));
                continue;
            }
        }
        if ahead.len() >= max {
            break;
        }
        ahead.push(key);
    }
    (picks, ahead)
}

#[cfg(test)]
fn warm_picks(
    counts: &[f32],
    exp_sizes: &[[usize; 3]],
    ne: usize,
    dense: &[bool],
    layer_class: &[usize],
    slot_of: &HashMap<usize, usize>,
    max: usize,
    free: Vec<Vec<usize>>,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    warm_picks_w(&|k| counts[k], exp_sizes, ne, dense, layer_class, slot_of, max, free)
}

/// Resident expert slot with the lowest hits/MiB among slots accepted by `eligible`.
fn density_victim_w<W: Fn(usize) -> f32, F: Fn(usize, usize) -> bool>(
    owner: &[Option<usize>],
    w: &W,
    exp_sizes: &[[usize; 3]],
    ne: usize,
    eligible: F,
) -> Option<(usize, f32)> {
    owner
        .iter()
        .enumerate()
        .filter(|(s, o)| match o {
            Some(k) if *k != KV_OWN => eligible(*s, *k),
            _ => false,
        })
        .map(|(s, o)| (s, expert_density_w(w, exp_sizes, ne, o.unwrap())))
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
}

fn density_victim<F: Fn(usize, usize) -> bool>(
    owner: &[Option<usize>],
    counts: &[f32],
    exp_sizes: &[[usize; 3]],
    ne: usize,
    eligible: F,
) -> Option<(usize, f32)> {
    density_victim_w(owner, &|k| counts[k], exp_sizes, ne, eligible)
}

/// Hits/MiB of `key` over the physical bytes of the slot it occupies.
fn slot_density_w<W: Fn(usize) -> f32>(w: &W, key: usize, slot_bytes: u64) -> f32 {
    w(key) / (slot_bytes.max(1) as f32 / ((1u64 << 20) as f32))
}

/// Resident slot with the lowest hits/MiB counted against its physical slot bytes.
fn density_victim_nested_w<W: Fn(usize) -> f32, F: Fn(usize, usize) -> bool>(
    owner: &[Option<usize>],
    w: &W,
    slot_class: &[usize],
    class_size: &[u64],
    eligible: F,
) -> Option<(usize, f32)> {
    owner
        .iter()
        .enumerate()
        .filter(|(s, o)| match o {
            Some(k) if *k != KV_OWN => eligible(*s, *k),
            _ => false,
        })
        .map(|(s, o)| (s, slot_density_w(w, o.unwrap(), class_size[slot_class[s]])))
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
}

/// Nested-class warm picks: a free slot of class `c` can host any candidate with
/// `layer_class <= c`. Slots are filled from smallest class upward with the
/// highest-weight fitting candidate (density over the occupied slot's bytes),
/// so small slots stay reserved for small experts.
fn warm_picks_nested_w<W: Fn(usize) -> f32>(
    w: &W,
    ne: usize,
    dense: &[bool],
    layer_class: &[usize],
    slot_of: &HashMap<usize, usize>,
    max: usize,
    free: Vec<Vec<usize>>,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut cand: Vec<usize> = (0..dense.len() * ne).filter(|k| !slot_of.contains_key(k) && !dense[k / ne]).collect();
    cand.sort_by(|a, b| w(*b).total_cmp(&w(*a)).then(a.cmp(b)));
    let mut used = vec![false; cand.len()];
    let mut picks = Vec::new();
    for (c, mut slots) in free.into_iter().enumerate() {
        if picks.len() >= max {
            break;
        }
        while let Some(s) = slots.pop() {
            if picks.len() >= max {
                break;
            }
            let Some(i) = cand.iter().enumerate().position(|(i, &k)| !used[i] && layer_class[k / ne] <= c) else { break };
            used[i] = true;
            picks.push((cand[i], s));
        }
    }
    let mut ahead = Vec::new();
    for (i, &k) in cand.iter().enumerate() {
        if !used[i] {
            if ahead.len() >= max {
                break;
            }
            ahead.push(k);
        }
    }
    (picks, ahead)
}

fn zs_use_batch(force: bool, share: usize, n: usize, uq: f32, share_max: f32, nu: usize) -> bool {
    if force {
        n >= 2 && nu <= 8 && n * nu <= 64
    } else {
        share > 0 && n >= share && nu <= 8 && uq < share_max
    }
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
        let zs_on = gpu_exp && zs_requested();
        let zs_extra = if zs_on {
            let stride = (128 + dm.h + 63) & !63;
            let zsm_stride = (32 + dm.h + 31) & !31;
            let guard: u64 = if cfg!(windows) { 0 } else { state_bytes.iter().map(|s| s.1).sum() };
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
                for i in 0..gm.state_bytes.len() {
                    let n = gm.state_bytes[i].1;
                    guard.push(gm.g.buffer(n)?.1);
                }
                crate::ipc::log("info", format!("gpu wait budget {iters} polls per wait, {total} per step ({:.2} us each)", per * 1e6));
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

    fn pieces(&self, pos: usize) -> Vec<(vk::Buffer, u64, u64)> {
        let mut v: Vec<(vk::Buffer, u64, u64)> = self.state_bytes.iter().map(|&(b, n)| (b, 0, n)).collect();
        if self.kv_host {
            let layers = self.kc.iter().filter(|k| k.is_some()).count().max(1);
            let pages = (pos.div_ceil(self.kv_pt) * layers).min(self.kv_host_pages.len());
            for &(chunk, off) in self.kv_host_pages.iter().take(pages) {
                v.push((self.kv_host_chunks[chunk].1, off, self.kv_page_bytes));
            }
        } else {
            for &s in self.kv_slot.iter().take(pos.div_ceil(self.kv_pt)).flatten() {
                v.push((self.slots[s].1, self.slots[s].2, self.kv_page_bytes));
            }
        }
        if let Some((_, ihd)) = self.idx {
            for b in self.kblk.iter().flatten() {
                v.push((b.b, 0, ((pos / 4 + 1) * ihd * 2) as u64));
            }
        }
        if let Some(d) = &self.drafter {
            let n = (pos.min(crate::turbo::RING) * d.cfg.nkv * d.cfg.hd * 4) as u64;
            v.extend(d.ring_b.iter().map(|&b| (b, 0, n)));
        }
        if self.mtp {
            let hp = self.s("hprev");
            v.push((hp.b, 0, (self.dm.r * 4) as u64));
        }
        v
    }

    pub fn shape(&self, pos: usize) -> Vec<u64> {
        let mut v = vec![self.kv_pt as u64, self.kv_row as u64, self.kv_q8 as u64, self.drafter.is_some() as u64, self.tap_mode as u64, pos as u64];
        v.extend(self.state_bytes.iter().map(|s| s.1));
        if self.mtp {
            v.push(0x4d54_5041);
        }
        v
    }

    pub fn pack(&mut self, sess: &GSession) -> Result<Vec<u8>, String> {
        if self.cpu.cfg.mla.is_some() {
            return Err("this model keeps no saved start".into());
        }
        let cap = (NB * (self.dm.h + self.dm.ne) * 4) as u64;
        let mut out: Vec<u8> = [sess.pos as u32, sess.h1, sess.h2].iter().flat_map(|v| v.to_le_bytes()).collect();
        for (b, off, n) in self.pieces(sess.pos) {
            let mut at = 0;
            while at < n {
                let m = (n - at).min(cap);
                self.g.barrier();
                self.g.copy(b, off + at, self.hout.1, 0, m);
                self.g.submit_wait()?;
                out.extend_from_slice(unsafe { std::slice::from_raw_parts(self.hout.2, m as usize) });
                at += m;
            }
        }
        Ok(out)
    }

    pub fn unpack(&mut self, data: &[u8]) -> Result<GSession, String> {
        if data.len() < 12 {
            return Err("the saved start is too short".into());
        }
        let w = |i: usize| u32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap());
        let mut s = self.session()?;
        let pos = w(0) as usize;
        self.ensure_kv(pos)?;
        let list = self.pieces(pos);
        if list.iter().map(|p| p.2 as usize).sum::<usize>() + 12 != data.len() {
            return Err("the saved start has another size".into());
        }
        let mut at = 12;
        for (b, off, n) in list {
            self.g.upload(b, off, &data[at..at + n as usize])?;
            at += n as usize;
        }
        self.g.barrier();
        self.g.submit_wait()?;
        s.pos = pos;
        s.h1 = w(1);
        s.h2 = w(2);
        Ok(s)
    }

    pub fn prefill_chunk(&self) -> usize {
        if self.bank.is_some() { 2 * NB } else { NB }
    }

    pub fn session(&mut self) -> Result<GSession, String> {
        self.release_kv();
        self.reset()?;
        let e = self.cpu.cfg.ple_eos;
        Ok(GSession { pos: 0, h1: e, h2: e })
    }

    fn reset(&mut self) -> Result<(), String> {
        let list = self.state_bytes.clone();
        for (b, n) in list {
            self.g.fill_zero(b, n);
        }
        if self.mtp {
            let hp = self.s("hprev");
            self.g.fill_zero(hp.b, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()?;
        if self.kv_host {
            // Testing aid: preallocate the host KV pages up to N tokens (LMX_KV_PREALLOC).
            if let Ok(v) = std::env::var("LMX_KV_PREALLOC") {
                if let Ok(n) = v.parse::<usize>() {
                    self.ensure_kv(n.min(self.max_t).min((self.idx_nblk - 1) * 4))?;
                    self.g.barrier();
                    self.g.submit_wait()?;
                }
            }
        }
        Ok(())
    }

    pub fn snapshot(&mut self) -> Result<(), String> {
        self.g.barrier();
        for i in 0..self.state_bytes.len() {
            let (src, n) = self.state_bytes[i];
            self.g.copy(src, 0, self.snap_bufs[i], 0, n);
        }
        if let Some(s) = self.snap_hprev {
            let hp = self.s("hprev");
            self.g.copy(hp.b, 0, s, 0, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()
    }

    fn build_copy_plan(&mut self) -> Result<(), String> {
        let n = self.state_bytes.len();
        let mut bytes: Vec<u32> = Vec::with_capacity(n * 16);
        let push_addr = |v: &mut Vec<u32>, a: u64| {
            v.push(a as u32);
            v.push((a >> 32) as u32);
        };
        for i in 0..n {
            let (buf, size) = self.state_bytes[i];
            let sa = self.g.addr_of(buf);
            let ga = self.zs.as_ref().and_then(|z| z.guard.get(i)).map(|b| self.g.addr_of(*b)).unwrap_or(0);
            let na = self.snap_bufs.get(i).map(|b| self.g.addr_of(*b)).unwrap_or(0);
            let ba = self.base_bufs.get(i).map(|b| self.g.addr_of(*b)).unwrap_or(0);
            let ca = self.ck.get(&sa).map(|c| c.0.a).unwrap_or(0);
            let ta = self.trail_bufs.get(i).map(|b| self.g.addr_of(*b)).unwrap_or(0);
            push_addr(&mut bytes, sa);
            push_addr(&mut bytes, ga);
            push_addr(&mut bytes, na);
            push_addr(&mut bytes, ba);
            push_addr(&mut bytes, ca);
            push_addr(&mut bytes, ta);
            bytes.push(size as u32);
            bytes.extend_from_slice(&[0, 0, 0]);
        }
        let raw: Vec<u8> = bytes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (a, b) = self.g.buffer(raw.len().max(16) as u64)?;
        self.g.upload(b, 0, &raw)?;
        self.copy_plan = a;
        self.copy_n = n as u32;
        Ok(())
    }

    fn copy_states(&mut self, mode: u32, k: u32) -> Result<(), String> {
        if self.copy_n == 0 || self.copy_plan == 0 {
            return Err("no state copy plan".into());
        }
        self.g.copy_plan(self.copy_plan, mode, k, self.copy_n);
        Ok(())
    }

    pub fn snapshot_base(&mut self) -> Result<(), String> {
        self.g.barrier();
        self.copy_states(4, 0)?;
        if let Some(s) = self.base_hprev {
            let hp = self.s("hprev");
            self.g.copy(hp.b, 0, s, 0, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()
    }

    pub fn restore_base(&mut self) -> Result<(), String> {
        self.g.barrier();
        self.copy_states(5, 0)?;
        if let Some(s) = self.base_hprev {
            let hp = self.s("hprev");
            self.g.copy(s, 0, hp.b, 0, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()
    }

    pub fn restore(&mut self) -> Result<(), String> {
        self.g.barrier();
        self.copy_states(3, 0)?;
        if let Some(s) = self.snap_hprev {
            let hp = self.s("hprev");
            self.g.copy(s, 0, hp.b, 0, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()
    }

    pub fn leave_trail(&mut self) -> bool {
        if self.trail_bufs.is_empty() {
            return false;
        }
        self.g.barrier();
        let _ = self.copy_states(6, 0);
        if let Some(s) = self.trail_hprev {
            let hp = self.s("hprev");
            self.g.copy(hp.b, 0, s, 0, (self.dm.r * 4) as u64);
        }
        self.g.barrier();
        true
    }

    pub fn follow_trail(&mut self) -> Result<(), String> {
        self.g.barrier();
        self.copy_states(7, 0)?;
        if let Some(s) = self.trail_hprev {
            let hp = self.s("hprev");
            self.g.copy(s, 0, hp.b, 0, (self.dm.r * 4) as u64);
        }
        self.g.submit_wait()
    }

    fn pick_head(&mut self) -> Result<(), String> {
        use std::sync::atomic::Ordering::Relaxed;
        match std::env::var("LMX_MVX").as_deref() {
            Ok("0") => return Ok(gpu::MVX.store(false, Relaxed)),
            Ok("1") => return Ok(gpu::MVX.store(true, Relaxed)),
            _ => {}
        }
        let Some(head) = self.w.get("output.weight") else { return Ok(()) };
        let (rows, cols) = (head.rows, head.cols);
        if head.kind != "mv_q8" || rows < 2048 || cols > 4096 {
            return Ok(());
        }
        let xb: Vec<u8> = (0..cols).flat_map(|i| (((i % 11) as f32 - 5.0) * 0.03).to_le_bytes()).collect();
        let (xa, xbuf) = self.g.buffer((cols * 4) as u64)?;
        self.g.upload(xbuf, 0, &xb)?;
        let (ya, _) = self.g.buffer((rows * 4) as u64)?;
        let mut best = [f64::MAX; 2];
        for trial in 0..4 {
            for (i, on) in [false, true].into_iter().enumerate() {
                gpu::MVX.store(on, Relaxed);
                let t = Instant::now();
                for _ in 0..4 {
                    gpu::mv(&mut self.g, &self.w["output.weight"], xa, ya, 0, rows, false, 1.0);
                    self.g.barrier();
                }
                self.g.submit_wait()?;
                if trial > 0 {
                    best[i] = best[i].min(t.elapsed().as_secs_f64() / 4.0);
                }
            }
        }
        let on = best[1] < best[0];
        gpu::MVX.store(on, Relaxed);
        eprintln!("dense kernels: {} ({:.3} ms new, {:.3} ms old for the output head)", if on { "new" } else { "old" }, best[1] * 1e3, best[0] * 1e3);
        Ok(())
    }

    fn pick_moe(&mut self) -> Result<(), String> {
        let (h, ff, nu) = (self.dm.h, self.dm.ff, self.dm.nu.clamp(1, 8));
        let forced = std::env::var("LMX_MOEK").ok();
        let mut pick: HashMap<[u32; 2], bool> = HashMap::new();
        for l in 0..self.exp_kind.len() {
            let k = self.exp_kind[l];
            if k == [0, 0] || pick.contains_key(&k) {
                continue;
            }
            let x = h <= 3072 && match forced.as_deref() {
                Some("old") => false,
                Some("new") => true,
                _ => {
                    let (to, tx) = self.time_moe(l, h, ff, nu)?;
                    eprintln!("expert kernels for types {k:?}: {} ({:.3} ms new, {:.3} ms old per layer)", if tx < to { "new" } else { "old" }, tx * 1e3, to * 1e3);
                    tx < to
                }
            };
            pick.insert(k, x);
        }
        self.moe_x = self.exp_kind.iter().map(|k| *pick.get(k).unwrap_or(&false)).collect();
        Ok(())
    }

    fn time_moe(&mut self, l: usize, h: usize, ff: usize, nu: usize) -> Result<(f64, f64), String> {
        let [gs, us, _] = self.exp_sizes[l];
        let [kg, kd] = self.exp_kind[l];
        let cls = self.layer_class[l];
        let pool: Vec<u64> = self.slots.iter().zip(&self.slot_class).filter(|(_, c)| **c == cls).map(|(s, _)| s.0).take(64).collect();
        if pool.is_empty() {
            return Ok((0.0, 0.0));
        }
        let batches = 8usize;
        let mut tab: Vec<u32> = Vec::with_capacity(batches * nu * 8);
        for i in 0..batches * nu {
            let base = pool[i % pool.len()];
            let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
            tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, 0, 0.125f32.to_bits()]);
        }
        let tb: Vec<u8> = tab.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (ta, tbuf) = self.g.buffer(tb.len() as u64)?;
        self.g.upload(tbuf, 0, &tb)?;
        let xb: Vec<u8> = (0..h).flat_map(|i| (((i % 13) as f32 - 6.0) * 0.05).to_le_bytes()).collect();
        let (xa, xbuf) = self.g.buffer((h * 4) as u64)?;
        self.g.upload(xbuf, 0, &xb)?;
        let (ha, _) = self.g.buffer((nu * ff * 4) as u64)?;
        let (ya, _) = self.g.buffer((h * 4) as u64)?;
        let (grid, eb, act, lne) = (self.grid, self.ebias, self.act_mode(), (l * self.dm.ne) as u32);
        let run = |g: &mut Gpu, x: bool, reps: usize| -> Result<f64, String> {
            let t = Instant::now();
            for r in 0..reps {
                let tr = ta + ((r % batches) * nu * 32) as u64;
                let p = Push::new().addr(tr).addr(xa).addr(ha).addr(tr).u32(h as u32).u32(ff as u32).u32(0).addr(grid).u32(kg).addr(eb).u32(act).u32(lne);
                if x {
                    g.dispatch2(expert_pipe("moe1_gux", kg), &p, ff.div_ceil(8) as u32, nu as u32);
                } else {
                    g.dispatch2(expert_pipe("moe1_gu", kg), &p, ff as u32, nu as u32);
                }
                g.barrier();
                let p = Push::new().addr(tr).addr(ha).addr(ya).addr(tr).u32(ff as u32).u32(h as u32).u32(nu as u32).u32(0).addr(grid).u32(kd).addr(eb).u32(act).u32(lne);
                g.dispatch(expert_pipe(if x { "moe1_dnx" } else { "moe1_down" }, kd), &p, h.div_ceil(16) as u32);
                g.barrier();
            }
            g.submit_wait()?;
            Ok(t.elapsed().as_secs_f64() / reps as f64)
        };
        run(&mut self.g, false, 4)?;
        run(&mut self.g, true, 4)?;
        let (mut to, mut tx) = (f64::MAX, f64::MAX);
        for _ in 0..3 {
            to = to.min(run(&mut self.g, false, 24)?);
            tx = tx.min(run(&mut self.g, true, 24)?);
        }
        Ok((to, tx))
    }

    fn s(&self, name: &str) -> B {
        *self.sc.get(name).unwrap_or_else(|| panic!("no scratch {name}"))
    }

    fn put_host(&mut self, at: usize, v: &[f32]) {
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (self.hin.2 as *mut f32).add(at), v.len()) };
    }

    fn put_host_u32(&mut self, at: usize, v: &[u32]) {
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (self.hin.2 as *mut u32).add(at), v.len()) };
    }

    fn mm(&mut self, name: &str, x: u64, y: u64, n: usize, x_stride: usize, bar: bool) {
        let wt = self.w.get(name).unwrap_or_else(|| panic!("missing GPU weight {name}"));
        let xs = if x_stride == 0 { wt.cols } else { x_stride };
        gpu::mm(&mut self.g, wt, x, y, n, xs);
        if bar {
            self.g.barrier();
        }
    }

    fn ew(&mut self, a: u64, b: u64, c: u64, y: u64, n: usize, op: u32, h: usize, alpha: f32) {
        let p = Push::new().addr(a).addr(b).addr(c).addr(y).u32(n as u32).u32(op).u32(h.max(1) as u32).f32(alpha);
        self.g.dispatch("ew", &p, groups(n, 256));
        self.g.barrier();
    }

    fn rms(&mut self, x: u64, w: &str, y: u64, total: usize, group: usize) {
        let wt = self.w.get(w).unwrap_or_else(|| panic!("missing {w}"));
        let wlen = (wt.rows * wt.cols) as u32;
        let p = Push::new().addr(x).addr(wt.qs).addr(y).u32(group as u32).u32(wlen).f32(self.cpu.cfg.eps);
        self.g.dispatch("rmsnorm", &p, (total / group) as u32);
        self.g.barrier();
    }

    fn plain(&self) -> bool {
        self.cpu.cfg.hc <= 1 && !self.w.contains_key("output_hc_norm.weight")
    }

    fn hc(&mut self, prefix: &str, a: B, x: u64, n: usize) -> usize {
        let dm = self.dm;
        if self.plain() {
            let norm = if prefix.ends_with("hc_attn") { prefix.replace("hc_attn", "attn_norm.weight") } else { let pa = prefix.replace("hc_ffn", "post_attention_norm.weight"); if self.w.contains_key(&pa) { pa } else { prefix.replace("hc_ffn", "ffn_norm.weight") } };
            let m = self.s("m");
            self.rms(x, &norm, m.a, n * dm.h, dm.h);
            let _ = a;
            return 0;
        }
        let (nb, a2, u, m) = (self.s("n"), self.s("a2"), self.s("u"), self.s("m"));
        self.rms(x, &format!("{prefix}_norm.weight"), nb.a, n * dm.r, dm.h);
        let fused = format!("{prefix}_down_inject.weight");
        let down = if self.w.contains_key(&fused) { fused } else { format!("{prefix}_down.weight") };
        let al = self.w[&down].rows;
        self.mm(&down, nb.a, a.a, n, 0, true);
        self.ew(a.a, a.a, a.a, a2.a, n * al, 0, 1, 1.0 / dm.s as f32);
        self.mm(&format!("{prefix}_up.weight"), a2.a, u.a, n, al, true);
        let p = Push::new().addr(u.a).addr(nb.a).addr(m.a).u32(dm.h as u32).u32(dm.s as u32).u32(n as u32);
        self.g.dispatch("hc_combine", &p, groups(n * dm.h, 256));
        self.g.barrier();
        al
    }

    fn write_back(&mut self, a: B, al: usize, n: usize) {
        let x = self.s("x").a;
        self.write_back_to(x, a, al, n);
    }

    fn write_back_to(&mut self, x: u64, a: B, al: usize, n: usize) {
        let dm = self.dm;
        let y = self.s("y");
        if self.plain() {
            self.ew(y.a, y.a, y.a, x, n * dm.h, 4, 1, 1.0);
            return;
        }
        let p = Push::new().addr(x).addr(a.a).addr(y.a).u32(dm.h as u32).u32(dm.s as u32).u32(dm.rank as u32).f32(dm.s as f32).u32(n as u32).u32(al as u32);
        self.g.dispatch("hc_write", &p, groups(n * dm.r, 256));
        self.g.barrier();
    }

    fn deltanet(&mut self, l: usize, n: usize) {
        let dm = self.dm;
        let eps = self.cpu.cfg.eps;
        let conv_k = self.cpu.cfg.conv_k;
        let (m, qkvz, ba, mixed, o, y2, y) = (self.s("m"), self.s("qkvz"), self.s("ba"), self.s("mixed"), self.s("o"), self.s("y2"), self.s("y"));
        self.mm(&format!("blk.{l}.attn_qkv_gate.weight"), m.a, qkvz.a, n, 0, false);
        self.mm(&format!("blk.{l}.ssm_beta_alpha.weight"), m.a, ba.a, n, 0, true);
        let cw = self.w[&format!("blk.{l}.ssm_conv1d.weight")].qs;
        let cs = self.conv[l].unwrap();
        let ckc = self.ck_of(cs.a);
        let p = Push::new().addr(cw).addr(cs.a).addr(qkvz.a).addr(mixed.a).u32(dm.ch as u32).u32(conv_k as u32).u32(n as u32).u32(dm.qkvz as u32).u32(dm.ch as u32).addr(ckc).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(cs.a)).u32(1);
        self.g.dispatch("conv_silu", &p, groups(dm.ch, 256));
        self.g.barrier();
        let p = Push::new().addr(mixed.a).u32(dm.d as u32).u32(dm.kh as u32).f32(1.0 / (dm.d as f32).sqrt()).u32((2 * dm.kh) as u32).u32(dm.ch as u32);
        self.g.dispatch("l2norm_heads", &p, (n * 2 * dm.kh) as u32);
        self.g.barrier();
        let ss = self.ssm[l].unwrap();
        let a_neg = self.w[&format!("blk.{l}.ssm_a")].qs;
        let dt = self.w[&format!("blk.{l}.ssm_dt.bias")].qs;
        let p = Push::new()
            .addr(ss.a)
            .addr(mixed.a)
            .addr(ba.a)
            .addr(a_neg)
            .addr(dt)
            .addr(o.a)
            .u32(dm.d as u32)
            .u32(dm.kh as u32)
            .u32(dm.vh as u32)
            .u32(n as u32)
            .u32(dm.ch as u32)
            .u32((2 * dm.vh) as u32)
            .u32((dm.vh * dm.d) as u32)
            .addr(self.ck_of(ss.a))
            .u32(self.ck_t)
            .u32(self.ck_n)
            .u32(self.ck_stride(ss.a));
        self.g.dispatch("gdn_step", &p, (dm.vh * dm.d / 32) as u32);
        self.g.barrier();
        let nw = self.w[&format!("blk.{l}.ssm_norm.weight")].qs;
        let p = Push::new().addr(o.a).addr(nw).addr(qkvz.at(dm.ch)).addr(y2.a).u32(dm.d as u32).f32(eps).u32(dm.vh as u32).u32((dm.vh * dm.d) as u32).u32(dm.qkvz as u32).u32(self.cpu.cfg.gate_silu as u32);
        self.g.dispatch("gated_norm", &p, (n * dm.vh) as u32);
        self.g.barrier();
        self.mm(&format!("blk.{l}.ssm_out.weight"), y2.a, y.a, n, 0, true);
    }

    fn shortconv(&mut self, l: usize, n: usize) {
        let dm = self.dm;
        let (m, bcx, bx, cv, y) = (self.s("m"), self.s("bcx"), self.s("bx"), self.s("cv"), self.s("y"));
        self.mm(&format!("blk.{l}.shortconv.in_proj.weight"), m.a, bcx.a, n, 0, true);
        self.ew(bcx.a, bcx.a, bcx.a, bx.a, n * dm.h, 11, dm.h, 1.0);
        let cwt = self.w[&format!("blk.{l}.shortconv.conv.weight")];
        let cs = self.conv[l].unwrap();
        let ckc = self.ck_of(cs.a);
        let p = Push::new().addr(cwt.qs).addr(cs.a).addr(bx.a).addr(cv.a).u32(dm.h as u32).u32(cwt.cols as u32).u32(n as u32).u32(dm.h as u32).u32(dm.h as u32).addr(ckc).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(cs.a)).u32(0);
        self.g.dispatch("conv_silu", &p, groups(dm.h, 256));
        self.g.barrier();
        self.ew(bcx.a, cv.a, cv.a, cv.a, n * dm.h, 12, dm.h, 1.0);
        self.mm(&format!("blk.{l}.shortconv.out_proj.weight"), cv.a, y.a, n, 0, true);
    }

    fn headmv(&mut self, name: &str, x: u64, y: u64, n: usize, nh: usize, x_tok: usize, x_head: usize, x_off: usize, y_tok: usize, y_head: usize, y_off: usize) {
        let wt = self.w[name];
        let rph = wt.rows / nh;
        let p = Push::new()
            .addr(wt.qs)
            .addr(wt.sc)
            .addr(x)
            .addr(y)
            .u32(wt.cols as u32)
            .u32(rph as u32)
            .u32(nh as u32)
            .u32(x_tok as u32)
            .u32(x_head as u32)
            .u32(x_off as u32)
            .u32(y_tok as u32)
            .u32(y_head as u32)
            .u32(y_off as u32);
        self.g.dispatch("headmv", &p, (n * nh * rph.div_ceil(64)) as u32);
        self.g.barrier();
    }

    fn mla(&mut self, l: usize, pos0: usize, n: usize) {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let (kvr, nope, vd) = c.mla.unwrap();
        let (rd, nh) = (c.rope_dims, c.n_head);
        let qh = nope + rd;
        let row = kvr + rd;
        let (m, qa, qb, kva, qm, mctx, mo, rope, y) = (self.s("m"), self.s("qa"), self.s("qb"), self.s("kva"), self.s("qm"), self.s("mctx"), self.s("mo"), self.s("rope"), self.s("y"));
        let ql = self.w[&format!("blk.{l}.attn_q_a.weight")].rows;
        self.mm(&format!("blk.{l}.attn_q_a.weight"), m.a, qa.a, n, 0, false);
        self.mm(&format!("blk.{l}.attn_kv_a_mqa.weight"), m.a, kva.a, n, 0, true);
        self.rms(qa.a, &format!("blk.{l}.attn_q_a_norm.weight"), qa.a, n * ql, ql);
        self.mm(&format!("blk.{l}.attn_q_b.weight"), qa.a, qb.a, n, 0, true);
        let cache = self.mla_cache[l].unwrap();
        let nw = self.w[&format!("blk.{l}.attn_kv_a_norm.weight")].qs;
        let p = Push::new().addr(kva.a).addr(nw).addr(rope.a).addr(cache.a).addr(qb.a).addr(qm.a).u32(kvr as u32).u32(rd as u32).u32(pos0 as u32).u32(nh as u32).u32(qh as u32).u32(nope as u32).f32(c.eps);
        self.g.dispatch("mla_prep", &p, n as u32);
        self.g.barrier();
        self.headmv(&format!("blk.{l}.attn_k_b.weight"), qb.a, qm.a, n, nh, nh * qh, qh, 0, nh * row, row, 0);
        let p = Push::new().addr(qm.a).addr(cache.a).addr(mctx.a).u32(kvr as u32).u32(rd as u32).u32(pos0 as u32).u32(nh as u32).f32(1.0 / (qh as f32).sqrt());
        self.g.dispatch("attn_mla", &p, (n * nh) as u32);
        self.g.barrier();
        self.headmv(&format!("blk.{l}.attn_v_b.weight"), mctx.a, mo.a, n, nh, nh * kvr, kvr, 0, nh * vd, vd, 0);
        self.mm(&format!("blk.{l}.attn_output.weight"), mo.a, y.a, n, 0, true);
    }

    fn act_mode(&self) -> u32 {
        if self.cpu.cfg.oai { 1 } else if self.cpu.cfg.gemma { 2 } else { 0 }
    }

    fn ffn_back(&mut self, l: usize, al: usize, n: usize) {
        let a_ffn = self.s("a_ffn");
        if !self.cpu.cfg.gemma {
            self.write_back(a_ffn, al, n);
            return;
        }
        let h = self.dm.h;
        let (y, sh, x) = (self.s("y"), self.s("sh"), self.s("x"));
        self.rms(y.a, &format!("blk.{l}.post_ffw_norm_2.weight"), y.a, n * h, h);
        self.ew(sh.a, sh.a, sh.a, y.a, n * h, 4, 1, 1.0);
        self.rms(y.a, &format!("blk.{l}.post_ffw_norm.weight"), y.a, n * h, h);
        self.write_back(a_ffn, al, n);
        let s = self.lscale[l];
        if s != 1.0 {
            self.ew(x.a, x.a, x.a, x.a, n * h, 15, 1, s);
        }
    }

    fn dense_ffn(&mut self, l: usize, n: usize) {
        let (m, dg, du, dmid, sh) = (self.s("m"), self.s("dg"), self.s("du"), self.s("dmid"), self.s("sh"));
        let dff = self.w[&format!("blk.{l}.ffn_gate.weight")].rows;
        self.mm(&format!("blk.{l}.ffn_gate.weight"), m.a, dg.a, n, 0, false);
        self.mm(&format!("blk.{l}.ffn_up.weight"), m.a, du.a, n, 0, true);
        self.ew(dg.a, du.a, du.a, dmid.a, n * dff, if self.cpu.cfg.gemma { 16 } else { 3 }, 1, 1.0);
        self.mm(&format!("blk.{l}.ffn_down.weight"), dmid.a, sh.a, n, 0, true);
    }

    fn dense_out(&mut self, n: usize) {
        let (sh, y) = (self.s("sh"), self.s("y"));
        self.ew(sh.a, sh.a, sh.a, y.a, n * self.dm.h, 6, 1, 1.0);
    }

    // Split count for the 3-pass radix top-k; hist holds 64 rows of 4096 u32 (m_n * p <= 64).
    fn topk_pcount(cb: usize, m_n: usize, override_p: Option<usize>) -> usize {
        let max_p = (64 / m_n.max(1)).max(1);
        let def = if cb < 4096 { 4 } else if cb < 16384 { 8 } else { 16 };
        override_p.unwrap_or(def).clamp(1, max_p)
    }

    fn idx_topk_run(&mut self, sc: u64, sel: u64, pos0: usize, m_n: usize, stride: usize, nblk: usize) {
        debug_assert_eq!(stride, nblk);
        let _ = nblk;
        let split = if self.topk_split && m_n <= 8 {
            match (self.itopk_hist, self.itopk_state) {
                (Some(h), Some(s)) => Some((h.a, s.a)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((hist_a, state_a)) = split {
            let override_p = std::env::var("LMX_TOPK_P").ok().and_then(|v| v.parse::<usize>().ok());
            let max_cb = (pos0 + m_n.saturating_sub(1)) >> 2;
            let pcount = Self::topk_pcount(max_cb, m_n, override_p);
            debug_assert!(m_n * pcount <= 64);
            let (pos, ns, st, pc) = (pos0 as u32, NSEL as u32, stride as u32, pcount as u32);
            let compact = self.topk_compact
                && m_n * pcount <= 64
                && max_cb <= stride
                && self.itopk_cand.is_some();
            if compact {
                let cand_a = self.itopk_cand.unwrap().a;
                // Round 0: exact legacy split radix to obtain prefix12/want.
                let p = Push::new().addr(sc).addr(hist_a).addr(state_a).u32(pos).u32(ns).u32(st).u32(pc).u32(20).u32(12).u32(0);
                self.g.dispatch2("itopk_hist", &p, pc, m_n as u32);
                self.g.barrier();
                let p = Push::new().addr(hist_a).addr(state_a).u32(pos).u32(ns).u32(pc).u32(20).u32(12).u32(0);
                self.g.dispatch("itopk_merge", &p, m_n as u32);
                self.g.barrier();
                // Compact (u >> 20) >= prefix12 in ascending b order; state[4]=cnt, state[5]=ovf.
                let p = Push::new().addr(sc).addr(sc).addr(state_a).addr(cand_a).u32(pos).u32(ns).u32(st);
                self.g.dispatch("itopk_compact", &p, m_n as u32);
                self.g.barrier();
                // Rounds 1-2 over cand only, with full-cb fallback on overflow.
                let p = Push::new().addr(sc).addr(state_a).addr(cand_a).u32(pos).u32(ns).u32(st);
                self.g.dispatch("itopk_refine", &p, m_n as u32);
                self.g.barrier();
                let p = Push::new().addr(sc).addr(cand_a).addr(sel).addr(state_a).u32(pos).u32(ns).u32(st);
                self.g.dispatch("itopk_select_compact", &p, m_n as u32);
                self.g.barrier();
            } else {
                for &(round, shift, bits) in &[(0u32, 20u32, 12u32), (1, 8, 12), (2, 0, 8)] {
                    let p = Push::new().addr(sc).addr(hist_a).addr(state_a).u32(pos).u32(ns).u32(st).u32(pc).u32(shift).u32(bits).u32(round);
                    self.g.dispatch2("itopk_hist", &p, pc, m_n as u32);
                    self.g.barrier();
                    let p = Push::new().addr(hist_a).addr(state_a).u32(pos).u32(ns).u32(pc).u32(shift).u32(bits).u32(round);
                    self.g.dispatch("itopk_merge", &p, m_n as u32);
                    self.g.barrier();
                }
                let p = Push::new().addr(sc).addr(sel).addr(state_a).u32(pos).u32(ns).u32(st);
                self.g.dispatch("itopk_select", &p, m_n as u32);
                self.g.barrier();
            }
        } else {
            let p = Push::new().addr(sc).addr(sel).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
            self.g.dispatch("idx_topk", &p, m_n as u32);
            self.g.barrier();
        }
    }

    fn attention(&mut self, l: usize, pos0: usize, n: usize) {
        let mut dm = self.dm;
        let eps = self.cpu.cfg.eps;
        let gemma = self.cpu.cfg.gemma;
        let (m, qg, kq, vq, q, gate, rope, sel, o, y) = (self.s("m"), self.s("qg"), self.s("kq"), self.s("vq"), self.s("q"), self.s("gate"), self.s("rope"), self.s("sel"), self.s("y2"), self.s("y"));
        let mut rope_a = rope.a;
        if gemma {
            dm.hd = self.cpu.cfg.head_dims[l];
            dm.nkv = self.cpu.cfg.kv_heads[l].max(1);
            let g = self.cpu.cfg.rope_freqs.len();
            if self.cpu.cfg.swa[l] && !self.cpu.cfg.rope_freqs_swa.is_empty() {
                dm.rd = 2 * self.cpu.cfg.rope_freqs_swa.len();
                rope_a = rope.a + (2 * g * 4) as u64;
            } else {
                dm.rd = 2 * g;
            }
        }
        let scale = if gemma { 1.0 } else { 1.0 / (dm.hd as f32).sqrt() };
        let has_v = self.w.contains_key(&format!("blk.{l}.attn_v.weight"));
        let vsrc = if has_v { vq.a } else { kq.a };
        self.mm(&format!("blk.{l}.attn_q.weight"), m.a, qg.a, n, 0, false);
        self.mm(&format!("blk.{l}.attn_k.weight"), m.a, kq.a, n, 0, false);
        let sparse = (pos0 + n - 1) / 4 > NSEL;
        if let Some((ih, ihd)) = self.idx {
            let (iq, ik) = (self.s("iq"), self.s("ik"));
            let iq8 = self.s("iq8");
            self.mm(&format!("blk.{l}.indexer.k_proj.weight"), m.a, ik.a, n, 0, false);
            if sparse && !self.fill_only {
                self.mm(&format!("blk.{l}.indexer.q_proj.weight"), m.a, iq.a, n, 0, false);
            }
            self.mm(&format!("blk.{l}.attn_v.weight"), m.a, vq.a, n, 0, true);
            let (pooled, part, kb) = (self.s("pooled"), self.ikpart[l].unwrap(), self.kblk[l].unwrap());
            let p = Push::new().addr(ik.a).addr(part.a).addr(pooled.a).u32(pos0 as u32).u32(n as u32).u32(ihd as u32).addr(self.ck_of(part.a)).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(part.a));
            self.g.dispatch("idx_pool", &p, 1);
            self.g.barrier();
            let (b0, b1) = (pos0 / 4, (pos0 + n) / 4);
            if b1 > b0 {
                let knw = self.w[&format!("blk.{l}.indexer.k_norm.weight")].qs;
                let br = self.s("brope_dev");
                let (blkver_a, ver_on, klid) = if self.kv_cache {
                    let lid = self.kvc_lid.get(l).copied().unwrap_or(u32::MAX);
                    if lid != u32::MAX {
                        (self.kvc_blkver.map(|b| b.a).unwrap_or(kb.a), 1u32, lid)
                    } else {
                        (kb.a, 0u32, 0u32)
                    }
                } else {
                    (kb.a, 0u32, 0u32)
                };
                let p = Push::new().addr(pooled.a).addr(knw).addr(br.a).addr(kb.a).addr(blkver_a).u32(b0 as u32).u32(ihd as u32).u32(dm.rd as u32).f32(eps).u32(ver_on).u32(klid).u32(self.idx_nblk as u32);
                let blk_pipe = if self.kblk_soa {
                    if self.kblk_q8 { "idx_blk_q8_soa" } else { "idx_blk_soa" }
                } else if self.kblk_q8 {
                    "idx_blk_q8"
                } else {
                    "idx_blk"
                };
                self.g.dispatch(blk_pipe, &p, (b1 - b0) as u32);
            }
            if sparse && !self.fill_only {
                let qnw = self.w[&format!("blk.{l}.indexer.q_norm.weight")].qs;
                let iq8_stride = ih * (ihd / 4 + ihd / 32);
                let p = Push::new().addr(iq.a).addr(qnw).addr(rope.a).u32(ihd as u32).u32(ih as u32).u32((ih * ihd) as u32).u32(dm.rd as u32).f32(eps).addr(iq8.a);
                self.g.dispatch(if self.idx_dp4a { "idx_prep_dp" } else { "idx_prep" }, &p, (n * ih) as u32);
                self.g.barrier();
                let isc = self.s("isc");
                let stride = self.idx_nblk;
                let sp = if self.kblk_soa {
                    if self.idx_dp4a {
                        ("idx_score_q8dp_soa", "idx_score2_q8dp_soa", "idx_score4_q8dp_soa", "idx_score8_q8dp_soa")
                    } else if self.kblk_q8 {
                        ("idx_score_q8_soa", "idx_score2_q8_soa", "idx_score4_q8_soa", "idx_score8_q8_soa")
                    } else {
                        ("idx_score_soa", "idx_score2_soa", "idx_score4_soa", "idx_score8_soa")
                    }
                } else if self.idx_dp4a {
                    ("idx_score_q8dp", "idx_score2_q8dp", "idx_score4_q8dp", "idx_score8_q8dp")
                } else if self.kblk_q8 {
                    ("idx_score_q8", "idx_score2_q8", "idx_score4_q8", "idx_score8_q8")
                } else {
                    ("idx_score", "idx_score2", "idx_score4", "idx_score8")
                };
                let mut t0 = 0;
                while t0 < n {
                    let m_n = (n - t0).min(NBI);
                    let max_cb = (pos0 + t0 + m_n - 1) / 4;
                    let p = Push::new().addr(iq.at(t0 * ih * ihd)).addr(kb.a).addr(isc.a).u32((pos0 + t0) as u32).u32(NSEL as u32).u32(stride as u32).u32(ih as u32).u32(ihd as u32).u32((ih * ihd) as u32).u32(m_n as u32).addr(iq8.at(t0 * iq8_stride));
                    let gx = groups(max_cb, 256);
                    if m_n == 1 {
                        self.g.dispatch2(sp.0, &p, gx, 1);
                    } else {
                        let (pipe, tok) = if m_n <= 2 { (sp.1, 2) } else if m_n <= 4 { (sp.2, 4) } else { (sp.3, 8) };
                        self.g.dispatch2(pipe, &p, gx, ((m_n + tok - 1) / tok) as u32);
                    }
                    self.g.barrier();
                    let nb = self.idx_nblk;
                    self.idx_topk_run(isc.a, sel.at(t0 * NSEL), pos0 + t0, m_n, stride, nb);
                    t0 += m_n;
                }
            }
            if !sparse {
                self.g.barrier();
            }
        } else if has_v {
            self.mm(&format!("blk.{l}.attn_v.weight"), m.a, vq.a, n, 0, true);
        } else {
            self.g.barrier();
        }
        for (bn, buf, len) in [("attn_q.bias", qg, self.w[&format!("blk.{l}.attn_q.weight")].rows), ("attn_k.bias", kq, dm.nkv * dm.hd), ("attn_v.bias", vq, dm.nkv * dm.hd)] {
            if let Some(b) = self.w.get(&format!("blk.{l}.{bn}")).map(|w| w.qs) {
                self.ew(buf.a, b, b, buf.a, n * len, 13, len, 1.0);
            }
        }
        let (kc, vc) = (self.kc[l].unwrap(), self.vc[l].unwrap());
        let donorm = self.w.contains_key(&format!("blk.{l}.attn_q_norm.weight"));
        let qn = self.w.get(&format!("blk.{l}.attn_q_norm.weight")).map(|w| w.qs).unwrap_or(qg.a);
        let kn = self.w.get(&format!("blk.{l}.attn_k_norm.weight")).map(|w| w.qs).unwrap_or(kq.a);
        let win = if self.cpu.cfg.swa.get(l).copied().unwrap_or(false) { self.cpu.cfg.window } else { 0 };
        let sinks = self.w.get(&format!("blk.{l}.attn_sinks.weight")).map(|w| w.qs);
        let p = Push::new()
            .addr(qg.a)
            .addr(kq.a)
            .addr(vsrc)
            .addr(q.a)
            .addr(gate.a)
            .addr(kc.a)
            .addr(vc.a)
            .addr(qn)
            .addr(kn)
            .addr(rope_a)
            .u32(pos0 as u32)
            .u32(dm.nh as u32)
            .u32(dm.nkv as u32)
            .u32(dm.hd as u32)
            .u32(dm.rd as u32)
            .f32(eps)
            .u32(self.kv_pt as u32)
            .u32(self.kv_q8 as u32)
            .u32((self.w[&format!("blk.{l}.attn_q.weight")].rows == 2 * dm.nh * dm.hd) as u32)
            .u32(donorm as u32)
            .u32(gemma as u32)
            .u32(self.dm.rd as u32);
        self.g.dispatch("qk_rope", &p, (n * (dm.nh + dm.nkv)) as u32);
        self.g.barrier();
        if self.fill_only {
            return;
        }
        let nsel = if self.idx.is_some() { NSEL } else { (u32::MAX / 8) as usize };
        let p = Push::new()
            .addr(q.a)
            .addr(gate.a)
            .addr(kc.a)
            .addr(vc.a)
            .addr(sel.a)
            .addr(o.a)
            .u32((pos0 + 1) as u32)
            .u32(dm.nkv as u32)
            .u32(dm.hd as u32)
            .u32((dm.nh / dm.nkv) as u32)
            .u32(nsel as u32)
            .f32(scale)
            .u32(dm.nh as u32)
            .u32(self.kv_pt as u32)
            .u32(self.kv_q8 as u32)
            .u32(win as u32)
            .addr(sinks.unwrap_or(q.a))
            .u32(sinks.is_some() as u32);
        if self.kv_host {
            self.host_attn(l, kc.a, vc.a, pos0, n, win, scale, sinks);
        } else if n == 1 {
            let part = self.s("part");
            let t_len = pos0 + 1;
            let sparse1 = pos0 / 4 > nsel;
            let mut nk = if sparse1 { nsel * 4 + (pos0 % 4) + 1 } else { t_len };
            let wk0 = if !sparse1 && win > 0 && t_len > win { t_len - win } else { 0 };
            nk -= wk0;
            let ns = nk.div_ceil(ATTN_SPLIT);
            let p = Push::new()
                .addr(q.a)
                .addr(kc.a)
                .addr(vc.a)
                .addr(part.a)
                .addr(sel.a)
                .u32(t_len as u32)
                .u32(dm.nkv as u32)
                .u32(dm.hd as u32)
                .u32((dm.nh / dm.nkv) as u32)
                .u32(ATTN_SPLIT as u32)
                .f32(scale)
                .u32(nsel as u32)
                .u32(self.kv_pt as u32)
                .u32(self.kv_q8 as u32)
                .u32(wk0 as u32);
            self.g.dispatch2("attn_dec", &p, dm.nh as u32, ns as u32);
            self.g.barrier();
            let p = Push::new().addr(part.a).addr(gate.a).addr(o.a).u32(dm.hd as u32).u32(ns as u32).addr(sinks.unwrap_or(part.a)).u32(sinks.is_some() as u32).u32(0).u32(0);
            self.g.dispatch("attn_comb", &p, dm.nh as u32);
        } else if self.split && n <= ZT && sinks.is_none() {
            self.split_attn(kc.a, vc.a, pos0, n, win, scale);
        } else if dm.nh / dm.nkv <= 8 && dm.hd <= 512 && !crate::config::old_attn() {
            self.g.dispatch("attn_gqa", &p, (n * dm.nkv) as u32);
        } else {
            self.g.dispatch("attn", &p, (n * dm.nh) as u32);
        }
        self.g.barrier();
        self.mm(&format!("blk.{l}.attn_output.weight"), o.a, y.a, n, 0, true);
        if let Some(b) = self.w.get(&format!("blk.{l}.attn_output.bias")).map(|w| w.qs) {
            self.ew(y.a, b, b, y.a, n * dm.h, 13, dm.h, 1.0);
        }
    }

    fn ple(&mut self, l: usize, n: usize) {
        let dm = self.dm;
        let taps = self.cpu.cfg.conv_k;
        let (e, kp, kn, vp, qn, gp, gn, x) = (self.s("e"), self.s("kp"), self.s("kn"), self.s("vp"), self.s("qn"), self.s("gp"), self.s("gn"), self.s("x"));
        self.mm(&format!("blk.{l}.ple_key.weight"), e.a, kp.a, n, 0, false);
        self.mm(&format!("blk.{l}.ple_value.weight"), e.a, vp.a, n, 0, true);
        self.rms(kp.a, &format!("blk.{l}.ple_norm_key.weight"), kn.a, n * dm.r, dm.h);
        self.rms(x.a, &format!("blk.{l}.ple_norm_query.weight"), qn.a, n * dm.r, dm.h);
        let p = Push::new().addr(kn.a).addr(qn.a).addr(vp.a).addr(gp.a).u32(dm.h as u32).u32(dm.s as u32);
        self.g.dispatch("ple_gate", &p, (n * dm.s) as u32);
        self.g.barrier();
        self.rms(gp.a, &format!("blk.{l}.ple_norm_conv.weight"), gn.a, n * dm.r, dm.h);
        let cw = self.w[&format!("blk.{l}.ple_conv1d.weight")].qs;
        let p = Push::new().addr(gn.a).addr(self.ple_hist.a).addr(cw).addr(gp.a).addr(x.a).u32(dm.r as u32).u32(taps as u32).u32(3).u32(n as u32).addr(self.ck_of(self.ple_hist.a)).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(self.ple_hist.a));
        self.g.dispatch("ple_conv", &p, groups(dm.r, 256));
        self.g.barrier();
    }

    fn experts_gpu(&mut self, l: usize, hits: &[(usize, f32)], m: u64, yh: B) {
        let (h, ff) = (self.dm.h, self.dm.ff);
        let (hh, meta) = (self.s("hh"), self.s("meta"));
        let [gs, us, _] = self.exp_sizes[l];
        let [kg, kd] = self.exp_kind[l];
        let mut tab: Vec<u32> = Vec::with_capacity(hits.len() * 8);
        for &(slot, w) in hits {
            let base = self.slots[slot].0;
            let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
            let ex = self.owner[slot].map(|k| k % self.dm.ne).unwrap_or(0) as u32;
            tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, ex, w.to_bits()]);
        }
        let ext = (self.ebias, self.act_mode(), (l * self.dm.ne) as u32);
        self.g.update_u32(meta.b, 0, &tab);
        self.g.barrier();
        let x = self.moe_x.get(l).copied().unwrap_or(false);
        let p = Push::new().addr(meta.a).addr(m).addr(hh.a).addr(meta.a).u32(h as u32).u32(ff as u32).u32(0).addr(self.grid).u32(kg).addr(ext.0).u32(ext.1).u32(ext.2);
        if x {
            self.g.dispatch2(expert_pipe("moe1_gux", kg), &p, ff.div_ceil(8) as u32, hits.len() as u32);
        } else {
            self.g.dispatch2(expert_pipe("moe1_gu", kg), &p, ff as u32, hits.len() as u32);
        }
        self.g.barrier();
        let p = Push::new().addr(meta.a).addr(hh.a).addr(yh.a).addr(meta.a).u32(ff as u32).u32(h as u32).u32(hits.len() as u32).u32(0).addr(self.grid).u32(kd).addr(ext.0).u32(ext.1).u32(ext.2);
        self.g.dispatch(expert_pipe(if x { "moe1_dnx" } else { "moe1_down" }, kd), &p, h.div_ceil(16) as u32);
        self.g.barrier();
    }

    pub fn mtp_fill(&mut self, src_tok: Option<usize>, tok: u32, pos: usize) -> Result<(), String> {
        self.mtp_step(src_tok, tok, pos, false).map(|_| ())
    }

    pub fn mtp_save_ik(&mut self) {
        if let (Some(ck), Some(part)) = (self.mtp_ik, self.ikpart.get(self.cpu.cfg.n_layer).copied().flatten()) {
            self.g.copy(part.b, 0, ck.b, 0, self.mtp_ik_bytes);
            self.g.barrier();
        }
    }

    pub fn mtp_draft(&mut self, src_tok: Option<usize>, tok: u32, pos: usize) -> Result<Vec<f32>, String> {
        let r = self.mtp_step(src_tok, tok, pos, true)?;
        self.mtp_save_ik();
        Ok(r)
    }

    /// Draft from the last processed token's hidden row (hprev), saving MTP ik state.
    pub fn mtp_draft_prev(&mut self, tok: u32, pos: usize) -> Result<Vec<f32>, String> {
        let a = self.s("hprev").a;
        let r = self.mtp_step_src(MtpSrc::Addr(a), tok, pos, true)?;
        self.mtp_save_ik();
        Ok(r)
    }

    pub fn mtp_save_hprev_from_x(&mut self, row: usize) {
        let r4 = (self.dm.r * 4) as u64;
        let x = self.s("x");
        let hp = self.s("hprev");
        self.g.copy(x.b, row as u64 * r4, hp.b, 0, r4);
    }

    /// Keep MTP layer-KV in sync after a plain single-token target forward:
    /// fill KV at pos0 from old hprev, then remember this token's target hidden row.
    pub fn mtp_sync_plain(&mut self, tok: u32, pos0: usize) -> Result<(), String> {
        self.mtp_fill_prev(tok, pos0)?;
        self.mtp_save_hprev_from_x(0);
        self.g.barrier();
        Ok(())
    }

    /// Restore layer-KV/MTP partial indexer block state saved after the first draft step.
    pub fn mtp_restore_ik(&mut self) {
        if let (Some(ck), Some(part)) = (self.mtp_ik, self.ikpart.get(self.cpu.cfg.n_layer).copied().flatten()) {
            self.g.copy(ck.b, 0, part.b, 0, self.mtp_ik_bytes);
            self.g.barrier();
        }
    }

    /// Fill MTP draft-KV cells for accepted drafts at `pos0..pos0+toks.len()`,
    /// pairing each with target hidden row `toks[i]` from the verify batch x rows.
    pub fn mtp_fill_catchup(&mut self, toks: &[u32], pos0: usize) -> Result<(), String> {
        if !self.mtp || toks.is_empty() {
            return Ok(());
        }
        let dm = self.dm;
        let r4 = (dm.r * 4) as u64;
        let xa = self.s("x").a;
        let mut start = 0usize;
        while start < toks.len() {
            let len = (toks.len() - start).min(8);
            let mut srcs = Vec::with_capacity(len);
            for j in 0..len {
                srcs.push(xa + (start + j) as u64 * r4);
            }
            self.mtp_fill_batch_addrs(&toks[start..start + len], pos0 + start, &srcs)?;
            start += len;
        }
        Ok(())
    }

    /// Chain one draft step from the previous MTP step's widened h_nextn output.
    pub fn mtp_draft_chain(&mut self, tok: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.mtp_step_src(MtpSrc::Prev, tok, pos, true)
    }

    fn mtp_step(&mut self, src_tok: Option<usize>, tok: u32, pos: usize, want: bool) -> Result<Vec<f32>, String> {
        let src = match src_tok {
            Some(t) => MtpSrc::Target(t),
            None => MtpSrc::Xm,
        };
        self.mtp_step_src(src, tok, pos, want)
    }

    fn mtp_step_src(&mut self, src: MtpSrc, tok: u32, pos: usize, want: bool) -> Result<Vec<f32>, String> {
        self.ensure_kv(pos + 1)?;
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let ho = self.ho;
        let ml = c.n_layer;
        let emb = cpu.embed(tok);
        self.put_host(ho.emb, &emb);
        let half = dm.rd / 2;
        let mut rope = vec![0f32; dm.rd];
        for i in 0..half {
            let freq = c.rope_freqs[i];
            let (sn, cs) = (pos as f64 * freq).sin_cos();
            rope[i] = cs as f32 * c.rope_scale;
            rope[half + i] = sn as f32 * c.rope_scale;
        }
        self.put_host(ho.rope, &rope);
        let bdone = pos % 4 == 3;
        if bdone {
            let mut br = vec![0f32; dm.rd];
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((4 * (pos / 4)) as f64 * freq).sin_cos();
                br[i] = cs as f32;
                br[half + i] = sn as f32;
            }
            self.put_host(ho.brope, &br);
        }
        let hb = self.hin.1;
        let (eraw, en, hn, cat, xm, x, rp, srcm) = (self.s("eraw"), self.s("en"), self.s("hn"), self.s("cat"), self.s("xm"), self.s("x"), self.s("rope"), self.s("srcm"));
        let src_addr = match src {
            MtpSrc::Target(t) => x.at(t * dm.r),
            MtpSrc::Addr(a) => a,
            MtpSrc::Xm => xm.a,
            MtpSrc::Prev => srcm.a,
        };
        self.g.copy(hb, (ho.emb * 4) as u64, eraw.b, 0, (dm.h * 4) as u64);
        self.g.copy(hb, (ho.rope * 4) as u64, rp.b, 0, (dm.rd * 4) as u64);
        if bdone {
            let brd = self.s("brope_dev");
            self.g.copy(hb, (ho.brope * 4) as u64, brd.b, 0, (dm.rd * 4) as u64);
        }
        self.g.barrier();
        self.rms(eraw.a, &format!("blk.{ml}.nextn.enorm.weight"), en.a, dm.h, dm.h);
        self.rms(src_addr, &format!("blk.{ml}.nextn.hnorm.weight"), hn.a, dm.r, dm.h);
        let h_first = crate::config::mtp_hfirst();
        let hb4 = (dm.h * 4) as u64;
        for s in 0..dm.s {
            let base = (s * 2 * dm.h * 4) as u64;
            let (eo, ho2) = if h_first { (base + hb4, base) } else { (base, base + hb4) };
            self.g.copy(en.b, 0, cat.b, eo, hb4);
            self.g.copy(hn.b, (s * dm.h * 4) as u64, cat.b, ho2, hb4);
        }
        self.g.barrier();
        self.mm(&format!("blk.{ml}.nextn.eh_proj.weight"), cat.a, xm.a, dm.s, 2 * dm.h, true);
        let (a_att, a_ffn) = (self.s("a_att"), self.s("a_ffn"));
        let al = self.hc(&format!("blk.{ml}.hc_attn"), a_att, xm.a, 1);
        self.attention(ml, pos, 1);
        if !want {
            self.g.submit_wait()?;
            return Ok(Vec::new());
        }
        self.write_back_to(xm.a, a_att, al, 1);
        let al = self.hc(&format!("blk.{ml}.hc_ffn"), a_ffn, xm.a, 1);
        let (m, lg, gsh, ush, hm, sg, sh, rt, y) = (self.s("m"), self.s("logits"), self.s("gsh"), self.s("ush"), self.s("hmid"), self.s("sg"), self.s("sh"), self.s("routed"), self.s("y"));
        self.mm(&format!("blk.{ml}.ffn_gate_inp.weight"), m.a, lg.a, 1, 0, false);
        self.mm(&format!("blk.{ml}.ffn_gate_inp_shexp.weight"), m.a, sg.a, 1, 0, false);
        self.mm(&format!("blk.{ml}.ffn_gate_shexp.weight"), m.a, gsh.a, 1, 0, false);
        self.mm(&format!("blk.{ml}.ffn_up_shexp.weight"), m.a, ush.a, 1, 0, true);
        self.ew(gsh.a, ush.a, ush.a, hm.a, dm.ff, 3, 1, 1.0);
        self.mm(&format!("blk.{ml}.ffn_down_shexp.weight"), hm.a, sh.a, 1, 0, true);
        let hout_b = self.hout.1;
        self.g.copy(m.b, 0, hout_b, 0, (dm.h * 4) as u64);
        self.g.copy(lg.b, 0, hout_b, (NB * dm.h * 4) as u64, (dm.ne * 4) as u64);
        self.g.submit_wait()?;
        let (mv, lv) = unsafe {
            let p = self.hout.2 as *const f32;
            (std::slice::from_raw_parts(p, dm.h).to_vec(), std::slice::from_raw_parts(p.add(NB * dm.h), dm.ne).to_vec())
        };
        let (idx, wts) = cpu.route(ml, &lv);
        let routed = cpu.experts_weighted(ml, &mv, &idx, &wts);
        self.put_host(ho.routed, &routed);
        self.g.copy(hb, (ho.routed * 4) as u64, rt.b, 0, (dm.h * 4) as u64);
        self.g.barrier();
        self.ew(rt.a, sg.a, sh.a, y.a, dm.h, 8, dm.h, 1.0);
        self.write_back_to(xm.a, a_ffn, al, 1);
        // Save the widened pre-mixer residual as h_nextn for a chained draft step.
        self.g.copy(xm.b, 0, srcm.b, 0, (dm.r * 4) as u64);
        let (nb, a2, u, out) = (self.s("n"), self.s("a2"), self.s("u"), self.s("out"));
        self.rms(xm.a, &format!("blk.{ml}.nextn.hc_head_norm.weight"), nb.a, dm.r, dm.h);
        let dn = format!("blk.{ml}.nextn.hc_head_down.weight");
        let al = self.w[&dn].rows;
        self.mm(&dn, nb.a, a_att.a, 1, 0, true);
        self.ew(a_att.a, a_att.a, a_att.a, a2.a, al, 0, 1, 1.0 / dm.s as f32);
        self.mm(&format!("blk.{ml}.nextn.hc_head_up.weight"), a2.a, u.a, 1, 0, true);
        let p = Push::new().addr(u.a).addr(nb.a).addr(m.a).u32(dm.h as u32).u32(dm.s as u32).u32(1);
        self.g.dispatch("hc_combine", &p, groups(dm.h, 256));
        self.g.barrier();
        let dv = self.draft_vocab.min(c.vocab);
        let head = &self.w["output.weight"];
        gpu::mv(&mut self.g, head, m.a, out.a, 0, dv, false, 1.0);
        self.g.barrier();
        let off = (NB * (dm.h + dm.ne) * 4) as u64;
        self.g.copy(out.b, 0, hout_b, off, (dv * 4) as u64);
        self.g.submit_wait()?;
        Ok(unsafe { std::slice::from_raw_parts((self.hout.2 as *const f32).add(NB * (dm.h + dm.ne)), dv).to_vec() })
    }


    /// Fill one draft-KV cell from the last target hidden row (hprev).
    pub fn mtp_fill_prev(&mut self, tok: u32, pos: usize) -> Result<(), String> {
        let a = self.s("hprev").a;
        self.mtp_step_src(MtpSrc::Addr(a), tok, pos, false).map(|_| ())
    }

    /// Batched MTP layer-KV fill for prompt tokens (no FFN/output head needed):
    /// `srcs[t]` is the widened target hidden row paired with token t (u64::MAX = zero).
    fn mtp_fill_batch_addrs(&mut self, toks: &[u32], pos0: usize, srcs: &[u64]) -> Result<(), String> {
        let n = toks.len();
        if n == 0 || n > 8 || srcs.len() != n {
            return Err(format!("mtp_fill_batch: bad n={n} srcs={}", srcs.len()));
        }
        self.ensure_kv(pos0 + n)?;
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let ho = self.ho;
        let ml = c.n_layer;
        for (t, &tok) in toks.iter().enumerate() {
            let emb = cpu.embed(tok);
            self.put_host(ho.emb + t * dm.h, &emb);
        }
        let half = c.rope_freqs.len();
        let mut rope = vec![0f32; n * dm.rd];
        for t in 0..n {
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((pos0 + t) as f64 * freq).sin_cos();
                rope[t * dm.rd + i] = cs as f32 * c.rope_scale;
                rope[t * dm.rd + half + i] = sn as f32 * c.rope_scale;
            }
        }
        self.put_host(ho.rope, &rope);
        let (b0, b1) = (pos0 / 4, (pos0 + n) / 4);
        let mut brope = vec![0f32; (b1 - b0) * dm.rd];
        for (k, b) in (b0..b1).enumerate() {
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((4 * b) as f64 * freq).sin_cos();
                brope[k * dm.rd + i] = cs as f32;
                brope[k * dm.rd + half + i] = sn as f32;
            }
        }
        self.put_host(ho.brope, &brope);
        let hb = self.hin.1;
        let (eraw, en, hn, cat, xm, rp, brd) = (self.s("eraw"), self.s("en"), self.s("hn"), self.s("cat"), self.s("xm"), self.s("rope"), self.s("brope_dev"));
        self.g.copy(hb, (ho.emb * 4) as u64, eraw.b, 0, (n * dm.h * 4) as u64);
        self.g.copy(hb, (ho.rope * 4) as u64, rp.b, 0, (n * dm.rd * 4) as u64);
        if b1 > b0 {
            self.g.copy(hb, (ho.brope * 4) as u64, brd.b, 0, ((b1 - b0) * dm.rd * 4) as u64);
        }
        self.g.barrier();
        self.g.fill_zero(hn.b, (n * dm.r * 4) as u64);
        self.g.barrier();
        self.rms(eraw.a, &format!("blk.{ml}.nextn.enorm.weight"), en.a, n * dm.h, dm.h);
        for t in 0..n {
            if srcs[t] != u64::MAX {
                self.rms(srcs[t], &format!("blk.{ml}.nextn.hnorm.weight"), hn.at(t * dm.r), dm.r, dm.h);
            }
        }
        let p = Push::new().addr(en.a).addr(hn.a).addr(cat.a).u32(dm.h as u32).u32(dm.s as u32).u32(n as u32);
        self.g.dispatch("mtp_cat", &p, groups(n * dm.s * dm.h, 256));
        self.g.barrier();
        let eh = format!("blk.{ml}.nextn.eh_proj.weight");
        if crate::config::mtp_batch_eh() {
            self.mm(&eh, cat.a, xm.a, n * dm.s, 2 * dm.h, false);
        } else {
            for t in 0..n {
                self.mm(&eh, cat.at(t * 2 * dm.r), xm.at(t * dm.r), dm.s, 2 * dm.h, false);
            }
        }
        self.g.barrier();
        let a_att = self.s("a_att");
        self.hc(&format!("blk.{ml}.hc_attn"), a_att, xm.a, n);
        self.fill_only = true;
        self.attention(ml, pos0, n);
        self.fill_only = false;
        Ok(())
    }

    /// Fill MTP draft KV for a prompt chunk just processed by `forward_batch`.
    /// `last_pipe` selects the split-bank x layout of `forward_pipe`.
    pub fn mtp_fill_chunk(&mut self, toks: &[u32], pos0: usize) -> Result<(), String> {
        if !self.mtp || toks.is_empty() {
            return Ok(());
        }
        let n = toks.len();
        let dm = self.dm;
        let r4 = (dm.r * 4) as u64;
        let pipe = self.last_pipe;
        let na = if pipe { n / 2 } else { n };
        let hprev = self.s("hprev").a;
        let (x1_a, x1_b) = (self.s("x").a, self.s("x").b);
        let (x2_a, x2_b) = if pipe {
            let b = self.bank.as_ref().ok_or("mtp_fill_chunk: no second bank")?;
            (b.sc["x"].a, b.sc["x"].b)
        } else {
            (x1_a, x1_b)
        };
        let mut start = 0usize;
        while start < n {
            let len = (n - start).min(8);
            let mut srcs = Vec::with_capacity(len);
            for u in 0..len {
                let i = start + u;
                if i == 0 {
                    srcs.push(if pos0 == 0 { u64::MAX } else { hprev });
                } else {
                    let prev = i - 1;
                    if pipe && prev >= na {
                        srcs.push(x2_a + (prev - na) as u64 * r4);
                    } else {
                        srcs.push(x1_a + prev as u64 * r4);
                    }
                }
            }
            self.mtp_fill_batch_addrs(&toks[start..start + len], pos0 + start, &srcs)?;
            start += len;
        }
        // Remember the chunk's last hidden row for the next chunk / first decode token.
        let last = n - 1;
        let (sb, so) = if pipe && last >= na {
            (x2_b, (last - na) as u64 * r4)
        } else {
            (x1_b, last as u64 * r4)
        };
        self.g.copy(sb, so, self.s("hprev").b, 0, r4);
        self.g.barrier();
        Ok(())
    }

    pub fn rollback_to_first(&mut self, sess: &mut GSession, before: &GSession, first: u32) -> Result<(), String> {
        self.g.barrier();
        if !self.ck.is_empty() { self.copy_states(1, 0)?; } else {
            let list: Vec<(vk::Buffer, vk::Buffer, u64)> = self.ck.values().map(|(ck, dst, size)| (ck.b, *dst, *size)).collect();
            for (src, dst, size) in list {
                self.g.copy(src, 0, dst, 0, size);
            }
        }
        self.g.submit_wait()?;
        sess.pos = before.pos + 1;
        sess.h2 = before.h1;
        sess.h1 = first;
        Ok(())
    }

    fn ck_stride(&self, state: u64) -> u32 {
        self.ck.get(&state).map(|c| (c.2 / 4) as u32).unwrap_or(0)
    }

    pub fn forward_verify_argmax(&mut self, sess: &mut GSession, toks: &[u32]) -> Result<Vec<u32>, String> {
        Ok(self.forward_verify(sess, toks, true)?.iter().map(|v| *v as u32).collect())
    }

    pub fn forward_verify(&mut self, sess: &mut GSession, toks: &[u32], argmax: bool) -> Result<Vec<f32>, String> {
        if toks.len() > 1 + self.ck_cap {
            return Err("too many tokens to verify".into());
        }
        self.ck_t = 0;
        self.ck_n = (toks.len() - 1).max(1) as u32;
        self.want_all = true;
        self.want_argmax = argmax;
        let r = self.forward_batch(sess, toks, true);
        self.ck_t = u32::MAX;
        self.ck_n = 1;
        self.want_all = false;
        self.want_argmax = false;
        r?.ok_or_else(|| "no logits".to_string())
    }

    pub fn verify(&mut self, sess: &mut GSession, toks: &[u32]) -> Result<Rows, String> {
        self.view = self.cpu.cfg.softcap <= 0.0;
        let r = self.forward_verify(sess, toks, false);
        self.view = false;
        Ok(Rows { own: r?, vocab: self.cpu.cfg.vocab, at: unsafe { (self.hout.2 as *const f32).add(NB * (self.dm.h + self.dm.ne)) } })
    }

    pub fn rollback_to(&mut self, sess: &mut GSession, before: &GSession, toks: &[u32], k: usize) -> Result<(), String> {
        self.g.barrier();
        if !self.ck.is_empty() { self.copy_states(1, k as u32)?; } else {
            let list: Vec<(vk::Buffer, vk::Buffer, u64)> = self.ck.values().map(|(ck, dst, size)| (ck.b, *dst, *size)).collect();
            for (src, dst, size) in list {
                self.g.copy(src, size * k as u64, dst, 0, size);
            }
        }
        self.g.barrier();
        sess.pos = before.pos + k + 1;
        let (mut h1, mut h2) = (before.h1, before.h2);
        for &t in &toks[..=k] {
            h2 = h1;
            h1 = t;
        }
        sess.h1 = h1;
        sess.h2 = h2;
        Ok(())
    }

    fn ck_of(&self, state: u64) -> u64 {
        self.ck.get(&state).map(|c| c.0.a).unwrap_or(state)
    }

    fn run_experts(&mut self, l: usize, n: usize, both: Option<B>) {
        let dm = self.dm;
        let (m, bh, yx) = (self.s("m"), self.s("bh"), self.s("yexp"));
        let [kg, kd] = self.exp_kind[l];
        let grid = self.grid;
        let x = self.moe_x.get(l).copied().unwrap_or(false);
        let ts = 8 + 8 * dm.nu;
        let tab = self.zs.as_ref().unwrap().tab;
        if let Some(o) = both {
            let p = Push::new().addr(tab.a).addr(o.a).u32(n as u32).u32(dm.nu as u32).u32(ts as u32);
            self.g.dispatch("share1", &p, 1);
            self.g.barrier();
            let p = Push::new().addr(o.a).addr(m.a).addr(o.at(512)).addr(bh.a).u32(dm.h as u32).u32(dm.ff as u32).addr(grid).u32(kg).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
            self.g.dispatch2(expert_pipe_n("moen_gu", kg, n), &p, groups(dm.ff, 8), (n * dm.nu) as u32);
            self.g.barrier();
            let p = Push::new().addr(o.a).addr(bh.a).addr(yx.a).addr(o.at(576)).u32(dm.ff as u32).u32(dm.h as u32).addr(grid).u32(kd).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
            self.g.dispatch2(expert_pipe_n("moen_down", kd, n), &p, groups(dm.h, 16), (n * dm.nu) as u32);
        }
        let alone = if both.is_some() { 0 } else { n };
        for t in 0..alone {
            let tb = tab.a + (t * ts * 4) as u64;
            let p = Push::new().addr(tb + 32).addr(m.at(t * dm.h)).addr(bh.at(t * dm.nu * dm.ff)).addr(tb).u32(dm.h as u32).u32(dm.ff as u32).u32(1).addr(grid).u32(kg).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
            if x {
                self.g.dispatch2(expert_pipe("moe1_gux", kg), &p, dm.ff.div_ceil(8) as u32, dm.nu as u32);
            } else {
                self.g.dispatch2(expert_pipe("moe1_gu", kg), &p, dm.ff as u32, dm.nu as u32);
            }
        }
        if alone > 0 {
            self.g.barrier();
        }
        for t in 0..alone {
            let tb = tab.a + (t * ts * 4) as u64;
            let p = Push::new().addr(tb + 32).addr(bh.at(t * dm.nu * dm.ff)).addr(yx.at(t * dm.h)).addr(tb).u32(dm.ff as u32).u32(dm.h as u32).u32(0).u32(1).addr(grid).u32(kd).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
            self.g.dispatch(expert_pipe(if x { "moe1_dnx" } else { "moe1_down" }, kd), &p, dm.h.div_ceil(16) as u32);
        }
    }

    /// Attention for host-resident KV: gather the sparse selection of up to ZT tokens into a
    /// VRAM scratch buffer (coalesced PCIe reads), then run the scratch-reading kernels.
    fn host_attn(&mut self, l: usize, kc: u64, vc: u64, pos0: usize, n: usize, win: usize, scale: f32, sinks: Option<u64>) {
        let dm = self.dm;
        let (q, gate, sel, o, part) = (self.s("q"), self.s("gate"), self.s("sel"), self.s("y2"), self.s("part"));
        let (kg, vg) = (self.kv_kg.expect("host kv scratch"), self.kv_vg.expect("host kv scratch"));
        let hw = kv_words_h(dm.hd, self.kv_q8) as u32;
        let nkmax = (NSEL * 4 + 4) as u32;
        let group = (dm.nh / dm.nkv.max(1)) as u32;
        // With the persistent block cache on, slots [0,P) hold cached blocks and [P,P+S)
        // are scratch/overflow. The non-dedup gather (token-major) path writes only to the
        // scratch region; dedup attention indexes absolute slots relative to the pool base.
        let block_words = 4u64 * dm.nkv.max(1) as u64 * hw as u64;
        let scratch_off = if self.kv_cache { (self.kvc_p as u64) * block_words * 4 } else { 0 };
        let kg_scr = kg.a + scratch_off;
        let vg_scr = vg.a + scratch_off;
        let lid = if self.kv_cache { self.kvc_lid.get(l).copied().unwrap_or(u32::MAX) } else { u32::MAX };
        let mut t0 = 0usize;
        while t0 < n {
            let sub = (n - t0).min(ZT);
            let tlen = (pos0 + t0 + 1) as u32;
            let sel_a = sel.a + (t0 * NSEL * 4) as u64;
            let sparse_sub = (pos0 + t0) / 4 > NSEL;
            // Persistent block cache covers sparse sub-chunks of every indexed layer,
            // including single-token decode (sub == 1).
            let use_kvc = self.kv_cache && sparse_sub && lid != u32::MAX;
            // Old per-call block dedup remains the fallback when LMX_KV_CACHE=0.
            let dedup_old = self.kv_dedup && !self.kv_cache && sub > 1 && sparse_sub;
            let (remap_a, kg_a, vg_a, dedup) = if use_kvc {
                let remap = self.kv_remap.expect("host kv dedup remap");
                let meta = self.kvc_meta.expect("kvc meta");
                let blkver = self.kvc_blkver.expect("kvc blkver");
                let tasks = self.kvc_tasks.expect("kvc tasks");
                let cnt = self.kvc_cnt.expect("kvc cnt");
                let slots = sub * (NSEL + 1);
                self.g.fill_zero(cnt.b, 3 * 4);
                self.g.barrier();
                self.kvc_pin = self.kvc_pin.wrapping_add(1).max(1);
                let pin = self.kvc_pin;
                // Unique, chronologically ordered timestamp for this layer/sub-chunk
                // within the forward batch, shared by all three lookup phases.
                let step = kvc_step_for(self.kvc_step, lid, (t0 / ZT) as u32);
                for phase in 0..3u32 {
                    let ip = Push::new()
                        .addr(sel_a).addr(meta.a).addr(blkver.a).addr(tasks.a).addr(cnt.a).addr(remap.a)
                        .u32(slots as u32).u32(NSEL as u32).u32(tlen).u32(self.idx_nblk as u32).u32(lid)
                        .u32(self.kvc_p as u32).u32(KV_DEDUP_SLOTS as u32).u32(pin).u32(step).u32(phase);
                    self.g.dispatch("kvc_lookup", &ip, groups(slots, 256));
                    self.g.barrier();
                }
                let cp = Push::new()
                    .addr(kc).addr(vc).addr(kg.a).addr(vg.a).addr(tasks.a).addr(cnt.a)
                    .u32(self.kv_pt as u32).u32(dm.nkv as u32).u32(hw);
                let (kvc_old, kvc_wgs, kvc_tpg) = kvc_copy_cfg();
                if kvc_old {
                    self.g.dispatch("kvc_copy", &cp, (KV_DEDUP_SLOTS as u32).min(512));
                } else {
                    let pipe = if kvc_tpg == 32 { "kvc_copy_t32" } else { "kvc_copy_t64" };
                    self.g.dispatch(pipe, &cp, kvc_wgs);
                }
                self.g.barrier();
                (remap.a, kg.a, vg.a, 1u32)
            } else if dedup_old {
                let entries = self.kv_entries.expect("host kv dedup entries");
                let uniq = self.kv_uniq.expect("host kv dedup uniq");
                let remap = self.kv_remap.expect("host kv dedup remap");
                let slots = sub * (NSEL + 1);
                let mut ep = self.kv_epoch.wrapping_add(1);
                if ep == 0 || ep > KV_DEDUP_EPOCH_MAX {
                    let nblk = self.idx_nblk;
                    self.g.fill_zero(entries.b, (nblk * 4) as u64);
                    self.g.barrier();
                    ep = 1;
                }
                self.kv_epoch = ep;
                // Pass 0: one atomicMax per request (winner = max request idx per block).
                let ip = Push::new()
                    .addr(sel_a).addr(entries.a).addr(uniq.a).addr(remap.a)
                    .u32(slots as u32).u32(NSEL as u32).u32(tlen).u32(ep).u32(0);
                self.g.dispatch("kv_dedup_index", &ip, groups(slots, 256));
                self.g.barrier();
                // Pass 1: plain load, write remap and uniq (INVALID for losers); no fills needed.
                let ip = Push::new()
                    .addr(sel_a).addr(entries.a).addr(uniq.a).addr(remap.a)
                    .u32(slots as u32).u32(NSEL as u32).u32(tlen).u32(ep).u32(1);
                self.g.dispatch("kv_dedup_map", &ip, groups(slots, 256));
                self.g.barrier();
                let cp = Push::new()
                    .addr(kc).addr(vc).addr(kg.a).addr(vg.a).addr(uniq.a)
                    .u32(slots as u32).u32(self.kv_pt as u32).u32(dm.nkv as u32).u32(hw);
                self.g.dispatch("kv_dedup_copy", &cp, (slots as u32).min(512));
                self.g.barrier();
                (remap.a, kg.a, vg.a, 1u32)
            } else {
                let gp = Push::new()
                    .addr(kc).addr(vc).addr(sel_a).addr(kg_scr).addr(vg_scr)
                    .u32(tlen).u32(NSEL as u32).u32(self.kv_pt as u32).u32(dm.nkv as u32).u32(hw).u32(win as u32).u32(nkmax);
                self.g.dispatch2("kv_gather", &gp, sub as u32, nkmax.div_ceil(16));
                self.g.barrier();
                (kg_scr, kg_scr, vg_scr, 0u32)
            };
            let gq = q.a + (t0 * dm.nh * dm.hd * 4) as u64;
            let ggate = gate.a + (t0 * dm.nh * dm.hd * 4) as u64;
            let go = o.a + (t0 * dm.nh * dm.hd * 4) as u64;
            if sub == 1 {
                let pos = pos0 + t0;
                let sparse = pos / 4 > NSEL;
                let wk0 = if !sparse && win > 0 && pos + 1 > win { pos + 1 - win } else { 0 };
                let nk = if sparse { NSEL * 4 + (pos & 3) + 1 } else { pos + 1 - wk0 };
                let ns = nk.div_ceil(ATTN_SPLIT);
                let p = Push::new()
                    .addr(gq).addr(part.a).addr(kg_a).addr(vg_a)
                    .u32(nk as u32).u32(dm.nkv as u32).u32(dm.hd as u32).u32(group)
                    .u32(ATTN_SPLIT as u32).f32(scale).u32(self.kv_q8 as u32)
                    .addr(remap_a).u32(dedup).u32(NSEL as u32);
                self.g.dispatch2("attn_dec_g", &p, dm.nh as u32, ns as u32);
                self.g.barrier();
                let p = Push::new().addr(part.a).addr(ggate).addr(go).u32(dm.hd as u32).u32(ns as u32).addr(sinks.unwrap_or(part.a)).u32(sinks.is_some() as u32).u32(0).u32(0);
                self.g.dispatch("attn_comb", &p, dm.nh as u32);
            } else if use_kvc && crate::config::attn_batch() && self.kv_q8 && dm.hd <= 256 && group <= 8 && sparse_sub {
                let ns = (NSEL * 4 + 4).div_ceil(ATTN_SPLIT);
                let p = Push::new().addr(gq).addr(part.a).addr(kg_a).addr(vg_a).addr(remap_a)
                    .u32((pos0 + t0) as u32).u32(dm.nkv as u32).u32(dm.hd as u32).u32(group).u32(NSEL as u32)
                    .f32(scale).u32(self.kv_q8 as u32).u32(ATTN_SPLIT as u32).u32(ns as u32).u32(dm.nh as u32);
                self.g.dispatch2("attn_batch_part", &p, (dm.nkv * ns) as u32, sub as u32);
                self.g.barrier();
                let toff = dm.nh * dm.hd * 4;
                let poff = dm.nh * ns * (dm.hd + 2) * 4;
                let q = Push::new().addr(part.a).addr(ggate).addr(go).u32(dm.hd as u32).u32(ns as u32).addr(sinks.unwrap_or(part.a)).u32(sinks.is_some() as u32).u32((poff / 4) as u32).u32((toff / 4) as u32);
                self.g.dispatch2("attn_comb", &q, dm.nh as u32, sub as u32);
            } else {
                let p = Push::new()
                    .addr(gq).addr(ggate).addr(kg_a).addr(vg_a).addr(go).addr(sinks.unwrap_or(go))
                    .u32(tlen).u32(dm.nkv as u32).u32(dm.hd as u32).u32(group).u32(NSEL as u32)
                    .f32(scale).u32(dm.nh as u32).u32(self.kv_q8 as u32).u32(win as u32).u32(sinks.is_some() as u32).u32(nkmax)
                    .addr(remap_a).u32(dedup);
                let fast = crate::config::attn_fast();
                self.g.dispatch(if dm.hd <= 256 { if fast { "attn_gqa_g256f" } else { "attn_gqa_g256" } } else { "attn_gqa_g" }, &p, (sub * dm.nkv) as u32);
            }
            t0 += sub;
            if t0 < n {
                self.g.barrier();
            }
        }
    }

    fn split_attn(&mut self, kc: u64, vc: u64, pos0: usize, n: usize, win: usize, scale: f32) {
        let dm = self.dm;
        let (q, gate, sel, o, part) = (self.s("q"), self.s("gate"), self.s("sel"), self.s("y2"), self.s("part"));
        let ns = (pos0 + n).min(MAX_KEYS).div_ceil(ATTN_SPLIT);
        let p = Push::new().addr(q.a).addr(kc).addr(vc).addr(sel.a).addr(part.a).u32((pos0 + 1) as u32).u32(dm.nkv as u32).u32((dm.nh / dm.nkv) as u32).u32(NSEL as u32).f32(scale).u32(dm.nh as u32).u32(self.kv_pt as u32).u32(win as u32).u32(ns as u32);
        self.g.dispatch2("attn_part", &p, (n * dm.nkv) as u32, ns as u32);
        self.g.barrier();
        let p = Push::new().addr(part.a).addr(gate.a).addr(o.a).u32(dm.hd as u32).u32(ns as u32).u32(1);
        self.g.dispatch("attn_join", &p, (n * dm.nh) as u32);
    }

    fn draft_attn(&mut self, a: [u64; 4], pos: usize, nb: usize, dims: [usize; 4], split: bool) {
        let [nh, nkv, hd, window] = dims;
        let scale = 1.0 / (hd as f32).sqrt();
        let mask = (crate::turbo::RING - 1) as u32;
        if !split {
            let p = Push::new().addr(a[0]).addr(a[1]).addr(a[2]).addr(a[3]).u32(pos as u32).u32(nh as u32).u32(nkv as u32).u32(hd as u32).u32(window as u32).u32(mask).f32(scale);
            self.g.dispatch(if nh / nkv == 4 { "dattn4" } else { "dattn" }, &p, (nb * nkv) as u32);
            return;
        }
        let part = self.s("part");
        let ns = (pos + nb).min(window).div_ceil(ATTN_SPLIT);
        let p = Push::new().addr(a[0]).addr(a[1]).addr(a[2]).addr(part.a).u32(pos as u32).u32(nh as u32).u32(nkv as u32).u32((nh / nkv) as u32).u32(window as u32).u32(mask).f32(scale).u32(ns as u32);
        self.g.dispatch2("dattn_part", &p, (nb * nkv) as u32, ns as u32);
        self.g.barrier();
        let p = Push::new().addr(part.a).addr(part.a).addr(a[3]).u32(hd as u32).u32(ns as u32).u32(0);
        self.g.dispatch("attn_join", &p, (nb * nh) as u32);
    }

    fn race(&mut self, what: &str, old: &dyn Fn(&mut GpuModel), new: &dyn Fn(&mut GpuModel)) -> Result<(f64, f64), String> {
        let mut best = [f64::MAX; 2];
        for trial in 0..4 {
            for (i, f) in [old, new].into_iter().enumerate() {
                let t = Instant::now();
                for _ in 0..8 {
                    f(self);
                    self.g.barrier();
                }
                self.g.submit_wait()?;
                if trial > 0 {
                    best[i] = best[i].min(t.elapsed().as_secs_f64() / 8.0);
                }
            }
        }
        eprintln!("{what}: {:.3} ms new, {:.3} ms old", best[1] * 1e3, best[0] * 1e3);
        Ok((best[0], best[1]))
    }

    fn pick_turbo(&mut self) -> Result<(), String> {
        let dm = self.dm;
        let warm = 0.03f32.to_bits();
        for name in ["m", "q", "gate"] {
            let b = self.s(name);
            let n = if name == "m" { ZT * dm.h } else { ZT * dm.nh * dm.hd };
            self.g.fill_u32(b.b, (n * 4) as u64, warm);
        }
        self.g.submit_wait()?;
        let (both, tab) = self.zs.as_ref().map(|z| (z.both, z.tab)).unwrap();
        if let (true, Some(l)) = (self.share > 0 && dm.nu <= 8, self.exp_kind.iter().position(|k| *k != [0, 0])) {
            let [gs, us, _] = self.exp_sizes[l];
            let cls = self.layer_class[l];
            let pool: Vec<u64> = self.slots.iter().zip(&self.slot_class).filter(|(_, c)| **c == cls).map(|(s, _)| s.0).take(ZT / 2 * dm.nu).collect();
            if !pool.is_empty() {
                let mut rows = Vec::with_capacity(ZT * (8 + 8 * dm.nu));
                for t in 0..ZT {
                    rows.extend_from_slice(&[dm.nu as u32, 0, 0, 0, 0, 0, 0, 0]);
                    for k in 0..dm.nu {
                        let e = t / 2 * dm.nu + k;
                        let ga = pool[e % pool.len()];
                        let (ua, da) = (ga + gs as u64, ga + (gs + us) as u64);
                        rows.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, e as u32, 0.125f32.to_bits()]);
                    }
                }
                let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.g.upload(tab.b, 0, &bytes)?;
                let (old, new) = self.race("shared experts", &|g| g.run_experts(l, ZT, None), &|g| g.run_experts(l, ZT, Some(both)))?;
                self.share_max = (0.5 * old / new.max(1e-9)) as f32;
            }
        }
        let fits = self.idx.is_some() && self.kv_q8 && dm.hd == 256 && dm.nh / dm.nkv <= 8 && !self.cpu.cfg.gemma && self.s("q").a % 16 == 0 && (self.kv_pt * self.kv_row) % 16 == 0 && self.slots.iter().all(|s| s.0 % 16 == 0);
        if fits && !self.slots.is_empty() && !self.kv_host {
            let pages = MAX_KEYS.div_ceil(self.kv_pt) + 1;
            let far = (self.kv_pt * self.kv_row) as u64;
            let mut both = Vec::new();
            for add in [0, far] {
                let list: Vec<u8> = (0..pages).map(|i| self.slots[i % self.slots.len()].0 + add).flat_map(|a| a.to_le_bytes()).collect();
                let (a, b) = self.g.buffer(list.len() as u64)?;
                self.g.upload(b, 0, &list)?;
                both.push(a);
            }
            let (kc, vc, pt) = (both[0], both[1], self.kv_pt);
            let (q, gate, sel, o) = (self.s("q").a, self.s("gate").a, self.s("sel").a, self.s("y2").a);
            let scale = 1.0 / (dm.hd as f32).sqrt();
            let pos0 = NSEL * 4 - ZT;
            let (old, new) = self.race("split attention", &move |g| {
                let p = Push::new().addr(q).addr(gate).addr(kc).addr(vc).addr(sel).addr(o).u32((pos0 + 1) as u32).u32(dm.nkv as u32).u32(dm.hd as u32).u32((dm.nh / dm.nkv) as u32).u32(NSEL as u32).f32(scale).u32(dm.nh as u32).u32(pt as u32).u32(1).u32(0).addr(q).u32(0);
                g.g.dispatch("attn_gqa", &p, (ZT * dm.nkv) as u32);
            }, &move |g| g.split_attn(kc, vc, pos0, ZT, 0, scale))?;
            self.split = new < old;
        }
        Ok(())
    }

    fn record_zs_moe(&mut self, l: usize, n: usize) -> Result<(), String> {
        let dm = self.dm;
        let (m, lg, sg, sh, yx, y, sa) = (self.s("m"), self.s("logits"), self.s("sg"), self.s("sh"), self.s("yexp"), self.s("y"), self.s("slot_addr"));
        let [gs, us, _] = self.exp_sizes[l];
        let z = self.zs.as_ref().unwrap();
        let ts = 8 + 8 * dm.nu;
        let (mail_l, slot_dev, tab, seq, stride, zsm_stride, iters, total, doom) = (z.mail.0 + (l * ZT * z.stride * 4) as u64, z.slot_dev, z.tab, z.seq, z.stride, z.zsm_stride, z.iters, z.total, z.mail.0 + (ZS_DOOM * 4) as u64);
        let zsm_l = z.zsm.0 + (l * ZT * zsm_stride * 4) as u64;
        let p = Push::new()
            .addr(lg.a)
            .addr(m.a)
            .addr(slot_dev.a)
            .addr(sa.a)
            .addr(tab.a)
            .addr(mail_l)
            .u32(dm.ne as u32)
            .u32(dm.nu as u32)
            .u32(l as u32)
            .u32(dm.h as u32)
            .u32(seq)
            .u32(gs as u32)
            .u32((gs + us) as u32)
            .u32(ts as u32)
            .u32(zsm_stride as u32)
            .f32(self.lam)
            .u32(self.prots)
            .addr(self.rbias)
            .u32(self.route_mode)
            .f32(self.cpu.cfg.expert_scale)
            .f32(if self.late_ok(l) { self.late_share } else { 0.0 })
            .f32(self.late_cap)
            .addr(zsm_l);
        self.g.dispatch("route1", &p, n as u32);
        self.g.barrier();
        let both = if zs_use_batch(zs_force_batch(), self.share, n, self.uq, self.share_max, dm.nu) { self.zs.as_ref().map(|z| z.both) } else { None };
        self.run_experts(l, n, both);
        if !self.marks.is_empty() {
            self.marks[l] = self.g.hand_over()?;
        }
        if crate::config::zs_extra_barrier() {
            self.g.barrier();
        }
        let from = l.checked_sub(self.lag).filter(|&f| self.late_ok(f));
        let late = self.zs.as_ref().unwrap().late.0 + (from.unwrap_or(0) * (LATE_HEAD + ZT * dm.h) * 4) as u64;
        let p = Push::new().addr(mail_l).addr(tab.a).addr(doom).addr(late).u32(seq).u32(iters).u32(n as u32).u32(ts as u32).u32(total).u32(from.is_some() as u32);
        self.g.dispatch("wait2", &p, 1);
        self.g.barrier();
        let routed = mail_l + (128 * 4) as u64;
        let p = Push::new().addr(routed).addr(sg.a).addr(sh.a).addr(yx.a).addr(tab.a).addr(y.a).u32(dm.h as u32).u32(n as u32).u32(ts as u32).u32(stride as u32).u32(if both.is_some() { dm.nu as u32 } else { 0 }).addr(both.unwrap_or(tab).at(640));
        self.g.dispatch("moe_fin", &p, groups(n * dm.h, 256));
        self.g.barrier();
        Ok(())
    }

    fn relayed(&self) -> bool {
        self.g.relays() && self.slot_of.len() < self.dense.iter().filter(|d| !**d).count() * self.dm.ne
    }

    fn may_defer(&self) -> bool {
        !self.g.relays() || self.relayed() && self.cpu.cfg.ple_layer > self.dense.iter().position(|d| !d)
    }

    fn late_ok(&self, l: usize) -> bool {
        self.late_run && l + self.lag < self.cpu.cfg.n_layer
    }

    fn write_late(&mut self, l: usize, al: usize, n: usize) {
        let dm = self.dm;
        let (x, y, c) = (self.s("x").a, self.s("y").a, self.s("a_ffn").a);
        let cell = |l: usize| (l * ZT * dm.s) as u32;
        let put = if self.late_ok(l) { cell(l) } else { u32::MAX };
        let from = l.checked_sub(self.lag).filter(|&f| self.late_ok(f));
        let z = self.zs.as_ref().unwrap();
        let late = z.late.0 + (from.unwrap_or(0) * (LATE_HEAD + ZT * dm.h) * 4) as u64;
        let p = Push::new()
            .addr(x)
            .addr(c)
            .addr(y)
            .addr(z.keep.a)
            .addr(late)
            .u32(dm.h as u32)
            .u32(dm.s as u32)
            .u32(dm.rank as u32)
            .f32(dm.s as f32)
            .u32(n as u32)
            .u32(al as u32)
            .u32(put)
            .u32(from.map(cell).unwrap_or(u32::MAX));
        self.g.dispatch("hc_late", &p, groups(n * dm.h, 256));
        self.g.barrier();
    }

    fn work_out(&mut self, l: usize, ms: &[f32], n: usize, groups: &[(usize, Vec<(usize, f32)>)]) -> Vec<f32> {
        let cpu = Arc::clone(&self.cpu);
        let t = Instant::now();
        if self.cold > 0 {
            let bytes: Vec<&[u8]> = groups.iter().flat_map(|g| cpu.expert_bytes(l, g.0)).collect();
            crate::os::prefetch(&bytes);
        }
        let y = cpu.experts_batch(l, ms, n, groups);
        let dt = t.elapsed().as_secs_f64();
        self.t_experts += dt;
        self.mark_cold(dt, groups.len());
        y
    }

    #[inline]
    fn host_release() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_sfence();
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }

    fn serve_zs(&mut self, n: usize) -> Result<(), String> {
        let cpu = Arc::clone(&self.cpu);
        let (h, ne, nl, nu) = (self.dm.h, self.dm.ne, cpu.cfg.n_layer, self.dm.nu);
        let (base, stride, seq, land, zsm_ptr, zsm_stride) = {
            let z = self.zs.as_ref().unwrap();
            (z.mail.2 as *mut u32, z.stride, z.seq, z.late.2 as *mut u32, z.zsm.2 as *mut u32, z.zsm_stride)
        };
        if self.defer_ple {
            self.defer_ple = false;
            let th = Instant::now();
            let (t, h1, h2) = self.ple_req;
            let e = cpu.ple_embed_batch(&[t], h1, h2);
            let pb = unsafe { base.add(nl * ZT * stride) };
            for (i, v) in e.iter().enumerate() {
                unsafe { std::ptr::write_volatile(pb.add(64 + i), v.to_bits()) };
            }
            Self::host_release();
            unsafe { std::ptr::write_volatile(pb, seq) };
            Self::host_release();
            self.t_host += th.elapsed().as_secs_f64();
        }
        let post = |l: usize, mask: u32, y: &[f32]| {
            let p = unsafe { land.add(l * (LATE_HEAD + ZT * h)) };
            for t in (0..n).filter(|t| mask >> t & 1 != 0) {
                unsafe { std::ptr::copy_nonoverlapping(y[t * h..].as_ptr() as *const u32, p.add(LATE_HEAD + t * h), h) };
            }
            unsafe { std::ptr::write_volatile(p.add(1), mask) };
            Self::host_release();
            unsafe { std::ptr::write_volatile(p, seq) };
            Self::host_release();
        };
        let mut later: std::collections::VecDeque<Later> = std::collections::VecDeque::new();
        let dbg = crate::config::zs_debug();
        let (dbg_t0, mut dbg_wait, mut dbg_parse, mut dbg_ms, mut dbg_y, mut dbg_work, mut dbg_flags) = (Instant::now(), 0f64, 0f64, 0f64, 0f64, 0f64, 0u32);
        let mut l = 0;
        let mut idle = Instant::now();
        let mut spins = 0u32;
        while l < nl || !later.is_empty() {
            if l < nl && self.dense[l] {
                l += 1;
                continue;
            }
            if unsafe { std::ptr::read_volatile(base.add(ZS_DOOM)) } == seq {
                return Ok(());
            }
            let ready = l < nl && self.marks.get(l).map(|m| self.g.told(*m)).unwrap_or(true) && (0..n).all(|t| unsafe { std::ptr::read_volatile(zsm_ptr.add((l * ZT + t) * zsm_stride)) } == seq);
            if !ready {
                let Some(mut job) = later.pop_front() else {
                    spins = spins.wrapping_add(1);
                    if spins % 4096 == 0 && idle.elapsed().as_secs_f64() > if cfg!(target_os = "macos") { 45.0 } else { 10.0 } {
                        return Err("the GPU stopped responding".into());
                    }
                    std::hint::spin_loop();
                    continue;
                };
                self.t_gpu += idle.elapsed().as_secs_f64();
                let to = (job.at + 4).min(job.groups.len());
                let y = self.work_out(job.l, &job.ms, n, &job.groups[job.at..to]);
                if job.y.is_empty() {
                    job.y = y;
                } else {
                    job.y.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
                }
                job.at = to;
                if job.at == job.groups.len() {
                    post(job.l, job.mask, &job.y);
                } else {
                    later.push_front(job);
                }
                idle = Instant::now();
                continue;
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            let wait_d = idle.elapsed().as_secs_f64();
            if dbg { dbg_wait += wait_d; }
            self.t_gpu += wait_d;
            let ts0 = Instant::now();
            let lp = unsafe { base.add(l * ZT * stride) };
            let zp = unsafe { zsm_ptr.add(l * ZT * zsm_stride) };
            let rd = |t: usize, i: usize| unsafe { std::ptr::read_volatile(zp.add(t * zsm_stride + i)) };
            let mut kinds: [Vec<(usize, Vec<(usize, f32)>)>; 2] = [Vec::new(), Vec::new()];
            let mut mask = 0u32;
            let mut tok_miss = 0u32;
            let mut picked: Vec<usize> = Vec::with_capacity(n * nu);
            for t in 0..n {
                for k in 0..nu {
                    let e = rd(t, 18 + k) as usize;
                    if e < ne {
                        self.counts[l * ne + e] += 1.0;
                        if self.writing {
                            self.life[l * ne + e] += 1.0;
                        }
                        picked.push(e);
                    }
                }
                let nm = rd(t, 1) as usize;
                if nm > 0 {
                    tok_miss |= 1u32 << t;
                }
                let slow = rd(t, 27);
                self.hits += rd(t, 26) as u64;
                self.misses += nm as u64;
                for k in 0..nm {
                    let e = rd(t, 2 + k) as usize;
                    let w = f32::from_bits(rd(t, 10 + k));
                    let late = (slow >> k & 1) as usize;
                    if late == 1 {
                        mask |= 1 << t;
                        self.n_late += 1;
                    }
                    match kinds[late].iter_mut().find(|g| g.0 == e) {
                        Some(g) => g.1.push((t, w)),
                        None => kinds[late].push((e, vec![(t, w)])),
                    }
                }
            }
            let all = picked.len();
            self.n_pick += all as u64;
            picked.sort_unstable();
            picked.dedup();
            self.lcnu_visit(l, picked.iter().copied());
            self.n_uniq += picked.len() as u64;
            if n > 1 && all > 0 {
                self.uq += 0.02 * (picked.len() as f32 / all as f32 - self.uq);
            }
            if dbg { dbg_parse += ts0.elapsed().as_secs_f64(); }
            let [mut now, mut slow] = kinds;
            let mut ms = Vec::new();
            if !now.is_empty() || !slow.is_empty() {
                let tm0 = Instant::now();
                ms = vec![0f32; n * h];
                for t in 0..n {
                    if (tok_miss >> t) & 1 != 0 {
                        unsafe {
                            std::ptr::copy_nonoverlapping(zp.add(t * zsm_stride + 32) as *const f32, ms.as_mut_ptr().add(t * h), h);
                        }
                    }
                }
                if dbg { dbg_ms += tm0.elapsed().as_secs_f64(); }
            }
            if slow.is_empty() {
                if self.late_ok(l) {
                    post(l, 0, &[]);
                }
            } else {
                slow.sort_by_key(|g| g.0);
                if self.cold > 0 {
                    let bytes: Vec<&[u8]> = slow.iter().flat_map(|g| cpu.expert_bytes(l, g.0)).collect();
                    crate::os::prefetch(&bytes);
                }
            }
            if !now.is_empty() {
                now.sort_by_key(|g| g.0);
                let tw0 = Instant::now();
                let y = self.work_out(l, &ms, n, &now);
                if dbg { dbg_work += tw0.elapsed().as_secs_f64(); }
                let ty0 = Instant::now();
                for t in 0..n {
                    unsafe { std::ptr::copy_nonoverlapping(y[t * h..].as_ptr() as *const u32, lp.add(t * stride + 128), h) };
                }
                if dbg { dbg_y += ty0.elapsed().as_secs_f64(); dbg_flags += 1; }
                Self::host_release();
                unsafe { std::ptr::write_volatile(lp.add(64), seq) };
                Self::host_release();
            }
            if let Some(m) = self.marks.get(l) {
                self.g.reply(*m);
            }
            if !slow.is_empty() {
                later.push_back(Later { l, ms, groups: slow, at: 0, y: Vec::new(), mask });
            }
            l += 1;
            spins = 0;
            idle = Instant::now();
        }
        if dbg {
            crate::ipc::log("info", format!("zsdbg serve_ms={:.2} wait={:.2} parse={:.2} ms={:.2} work={:.2} y={:.2} flags={} seq={}", dbg_t0.elapsed().as_secs_f64()*1e3, dbg_wait*1e3, dbg_parse*1e3, dbg_ms*1e3, dbg_work*1e3, dbg_y*1e3, dbg_flags, seq));
        }
        Ok(())
    }

    fn ensure_kv(&mut self, end: usize) -> Result<(), String> {
        let need = end.div_ceil(self.kv_pt);
        if need <= self.kv_pages {
            return Ok(());
        }
        let layers: Vec<usize> = (0..self.kc.len()).filter(|&l| self.kc[l].is_some()).collect();
        while self.kv_pages < need {
            let p = self.kv_pages;
            if self.kv_host {
                for &l in &layers {
                    let base = self.kv_host_page()?;
                    let vbase = base + (self.kv_pt * self.kv_row) as u64;
                    let (kt, vt) = (self.kc[l].unwrap(), self.vc[l].unwrap());
                    self.g.update_u32(kt.b, (p * 8) as u64, &[base as u32, (base >> 32) as u32]);
                    self.g.update_u32(vt.b, (p * 8) as u64, &[vbase as u32, (vbase >> 32) as u32]);
                }
                self.kv_pages += 1;
                continue;
            }
            let mut row = Vec::with_capacity(layers.len());
            for &l in &layers {
                let s = self.kv_take_slot()?;
                let base = self.slots[s].0;
                let vbase = base + (self.kv_pt * self.kv_row) as u64;
                let (kt, vt) = (self.kc[l].unwrap(), self.vc[l].unwrap());
                self.g.update_u32(kt.b, (p * 8) as u64, &[base as u32, (base >> 32) as u32]);
                self.g.update_u32(vt.b, (p * 8) as u64, &[vbase as u32, (vbase >> 32) as u32]);
                row.push(s);
            }
            self.kv_slot.push(row);
            self.kv_pages += 1;
        }
        Ok(())
    }

    /// Allocates one KV page in host RAM (chunked bump allocator; chunks are reused after release_kv).
    fn kv_host_page(&mut self) -> Result<u64, String> {
        let idx = self.kv_host_pages.len();
        let per = self.kv_host_chunk_pages.max(1);
        let chunk = idx / per;
        let within = idx % per;
        if chunk >= self.kv_host_chunks.len() {
            let bytes = (per as u64) * self.kv_page_bytes;
            let (addr, buf, _) = self.g.host_buffer(bytes)?;
            self.kv_host_chunks.push((addr, buf, bytes));
        }
        let off = (within as u64) * self.kv_page_bytes;
        self.kv_host_pages.push((chunk, off));
        Ok(self.kv_host_chunks[chunk].0 + off)
    }

    fn kv_take_slot(&mut self) -> Result<usize, String> {
        let pb = self.kv_page_bytes;
        let fits = |m: &GpuModel, s: usize| m.class_size[m.slot_class[s]] >= pb;
        if let Some(s) = (0..self.owner.len()).find(|&s| self.owner[s].is_none() && fits(self, s)) {
            self.owner[s] = Some(KV_OWN);
            return Ok(s);
        }
        let victim = if nested_on() {
            density_victim_nested_w(&self.owner, &|k| self.counts[k], &self.slot_class, &self.class_size, |s, _| fits(self, s)).map(|(s, _)| s)
        } else {
            density_victim(&self.owner, &self.counts, &self.exp_sizes, self.dm.ne, |s, _| fits(self, s)).map(|(s, _)| s)
        };
        match victim {
            Some(s) => {
                let old = self.owner[s].unwrap();
                self.set_slot(old, None);
                self.owner[s] = Some(KV_OWN);
                Ok(s)
            }
            None => Err("this much context does not fit in GPU memory".into()),
        }
    }

    fn release_kv(&mut self) {
        for row in std::mem::take(&mut self.kv_slot) {
            for s in row {
                self.owner[s] = None;
            }
        }
        self.kv_pages = 0;
        self.kv_host_pages.clear();
    }

    fn set_slot(&mut self, key: usize, slot: Option<usize>) {
        match slot {
            Some(s) => {
                self.slot_of.insert(key, s);
            }
            None => {
                self.slot_of.remove(&key);
            }
        }
        if let Some(z) = self.zs.as_mut() {
            z.host_slot[key] = slot.map(|s| s as u32).unwrap_or(u32::MAX);
            z.dirty = true;
        }
    }

    pub fn cached_experts(&self) -> (usize, usize) {
        (self.slot_of.len(), self.slots.len())
    }

    pub fn usage(&self) -> (usize, usize, Vec<f32>) {
        let v = if self.life.iter().any(|x| *x > 0.0) { &self.life } else { &self.counts };
        (self.cpu.cfg.n_layer, self.dm.ne, v.clone())
    }

    pub fn settle_begin(&mut self) -> bool {
        let (a, b): (f32, f32) = (self.life.iter().sum(), self.counts.iter().sum());
        if a <= 0.0 || !self.exp_ok || self.slots.is_empty() {
            return false;
        }
        let mass = (200 * self.dm.nu * self.cpu.cfg.n_layer) as f32;
        let (wa, wb) = if b > 0.0 { (0.75 * mass / a, 0.25 * mass / b) } else { (mass / a, 0.0) };
        for (c, l) in self.counts.iter_mut().zip(&self.life) {
            *c = wa * l + wb * *c;
        }
        true
    }

    pub fn settle_step(&mut self, max: usize) -> Result<usize, String> {
        let n = self.trade(max, max, 1.1, 0.25, 0.25)?;
        self.g.flush_stage()?;
        Ok(n)
    }

    /// Residency priority key: raw counts when off, LCNU probability * scale when on.
    fn weight(&self, key: usize) -> f32 {
        if self.lcnu {
            let ne = self.dm.ne;
            let prior = self.dm.nu as f32 / ne as f32;
            lcnu_prob(self.lcnu_ema[key], self.lcnu_freq[key], self.lcnu_visits[key / ne], prior) * self.lcnu_scale
        } else {
            self.counts[key]
        }
    }

    fn weights(&self) -> Vec<f32> {
        if self.lcnu {
            let ne = self.dm.ne;
            let prior = self.dm.nu as f32 / ne as f32;
            (0..self.counts.len())
                .map(|k| lcnu_prob(self.lcnu_ema[k], self.lcnu_freq[k], self.lcnu_visits[k / ne], prior) * self.lcnu_scale)
                .collect()
        } else {
            self.counts.clone()
        }
    }

    fn lcnu_visit<I: IntoIterator<Item = usize>>(&mut self, l: usize, routed: I) {
        if !self.lcnu {
            return;
        }
        let ne = self.dm.ne;
        let GpuModel { lcnu_ema, lcnu_freq, lcnu_visits, lcnu_once, .. } = self;
        lcnu_observe(lcnu_ema, lcnu_freq, lcnu_visits, lcnu_once, l, ne, routed);
    }

    pub fn set_usage(&mut self, v: &[f32]) {
        if v.len() == self.counts.len() {
            self.counts.copy_from_slice(v);
            self.life.copy_from_slice(v);
            if self.lcnu {
                let (nl, ne) = (self.lcnu_visits.len(), self.dm.ne);
                lcnu_seed(v, &mut self.lcnu_ema, &mut self.lcnu_freq, &mut self.lcnu_visits, nl, ne);
            }
        }
    }

    pub fn warm_step(&mut self, max: usize) -> Result<usize, String> {
        if !self.exp_ok || self.slot_of.len() >= self.exp_cap {
            return Ok(0);
        }
        let max = max.min(self.exp_cap - self.slot_of.len());
        let mut free: Vec<Vec<usize>> = vec![Vec::new(); self.slot_class.iter().max().map(|m| m + 1).unwrap_or(0)];
        for (s, o) in self.owner.iter().enumerate().rev() {
            if o.is_none() {
                free[self.slot_class[s]].push(s);
            }
        }
        if free.iter().all(|f| f.is_empty()) {
            return Ok(0);
        }
        let ne = self.dm.ne;
        let (picks, ahead) = if nested_on() {
            warm_picks_nested_w(&|k| self.weight(k), ne, &self.dense, &self.layer_class, &self.slot_of, max, free)
        } else {
            warm_picks_w(&|k| self.weight(k), &self.exp_sizes, ne, &self.dense, &self.layer_class, &self.slot_of, max, free)
        };
        let cpu = Arc::clone(&self.cpu);
        let bytes: Vec<&[u8]> = picks.iter().map(|p| p.0).chain(ahead.iter().copied()).flat_map(|k| cpu.expert_bytes(k / ne, k % ne)).collect();
        crate::os::prefetch(&bytes);
        if cfg!(target_os = "macos") {
            let moves: Vec<(vk::Buffer, u64, Vec<&[u8]>)> = picks.iter().map(|&(key, slot)| (self.slots[slot].1, self.slots[slot].2, cpu.expert_bytes(key / ne, key % ne).to_vec())).collect();
            self.g.stage_all(&moves)?;
        }
        for &(key, slot) in &picks {
            let parts = cpu.expert_bytes(key / ne, key % ne);
            let (_, buf, off) = self.slots[slot];
            if !cfg!(target_os = "macos") {
                self.g.stage(buf, off, &parts)?;
            }
            self.owner[slot] = Some(key);
            self.set_slot(key, Some(slot));
        }
        self.g.flush_stage()?;
        for &(key, _) in &picks {
            crate::os::release(&cpu.expert_bytes(key / ne, key % ne));
        }
        Ok(picks.len())
    }

    /// Reset per-request timing counters (called between prefill and decode).
    pub fn reset_timers(&mut self) {
        self.t_gpu = 0.0;
        self.t_experts = 0.0;
        self.t_host = 0.0;
        self.t_fwd = 0.0;
        self.t_maint = 0.0;
        self.slow_calls = 0;
        self.t_slow = 0.0;
        self.g.t_submit = 0.0;
        self.g.t_fence = 0.0;
    }

    pub fn take_stats(&mut self, tokens: usize) -> String {
        let n = tokens.max(1) as f64;
        let s = format!(
            "forward {:.1} ms (submit {:.1} · fence {:.1} · GPU wait {:.1} · CPU experts {:.1} [{} slow calls, {:.0} ms] · host {:.1} · other {:.1}) · cache upkeep {:.1} ms per token · cache {}/{} · hit rate {:.0}% ({} hits, {} misses, {} streamed) · {} swaps · {} redone · {} answers late · {:.0}% of experts shared between words",
            self.t_fwd * 1000.0 / n,
            self.g.t_submit * 1000.0 / n,
            self.g.t_fence * 1000.0 / n,
            self.t_gpu * 1000.0 / n,
            self.t_experts * 1000.0 / n,
            self.slow_calls,
            self.t_slow * 1000.0,
            self.t_host * 1000.0 / n,
            (self.t_fwd - self.t_gpu - self.t_experts - self.t_host) * 1000.0 / n,
            self.t_maint * 1000.0 / n,
            self.slot_of.len(),
            self.slots.len(),
            100.0 * self.hits as f64 / (self.hits + self.misses).max(1) as f64,
            self.hits,
            self.misses,
            self.streamed,
            self.swaps,
            self.zs.as_ref().map(|z| z.redo).unwrap_or(0),
            self.n_late,
            100.0 - 100.0 * self.n_uniq as f64 / self.n_pick.max(1) as f64
        );
        let mut s = s;
        if self.moe_stats {
            use std::sync::atomic::Ordering::Relaxed;
            let c = DBG_CALLS.swap(0, Relaxed);
            let it = DBG_ITEMS.swap(0, Relaxed);
            let pr = DBG_PAIRS.swap(0, Relaxed);
            let on = DBG_ONE.swap(0, Relaxed);
            s.push_str(&format!(" · moe_batch {} calls, {} items ({:.1}/call), {} pairs ({:.1}/item), {} pc1", c, it, it as f64 / c.max(1) as f64, pr, pr as f64 / it.max(1) as f64, on));
            let mut h = String::new();
            for k in 0..8 {
                let a = DBG_B[k].swap(0, Relaxed);
                let b = DBG_BP[k].swap(0, Relaxed);
                if a > 0 { h.push_str(&format!(" [{}-{}]:{}i/{}p", k * 8 + 1, k * 8 + 8, a, b)); }
            }
            s.push_str(&format!(" · pc{}", h));
        }
        self.n_late = 0;
        self.n_pick = 0;
        self.n_uniq = 0;
        self.t_gpu = 0.0;
        self.t_experts = 0.0;
        self.t_host = 0.0;
        self.t_fwd = 0.0;
        self.t_maint = 0.0;
        self.slow_calls = 0;
        self.t_slow = 0.0;
        self.g.t_submit = 0.0;
        self.g.t_fence = 0.0;
        self.hits = 0;
        self.misses = 0;
        self.streamed = 0;
        self.swaps = 0;
        s
    }

    pub fn maintain_n(&mut self, n_tok: usize, max_swaps: usize) -> Result<(), String> {
        let t0 = Instant::now();
        let r = self.maintain_inner(n_tok, max_swaps);
        self.t_maint += t0.elapsed().as_secs_f64();
        r
    }

    fn maintain_inner(&mut self, n_tok: usize, max_swaps: usize) -> Result<(), String> {
        let decay = decay_value().powi(n_tok as i32);
        for c in self.counts.iter_mut() {
            *c *= decay;
        }
        // LCNU (ema, freq, visits) is cumulative; recency comes from the EMA on each layer visit.
        if self.writing {
            let slow = 0.9995f32.powi(n_tok as i32);
            for c in self.life.iter_mut() {
                *c *= slow;
            }
        }
        if self.slots.is_empty() || max_swaps == 0 || !self.exp_ok {
            return Ok(());
        }
        let most = if self.writing { self.swap_most.max(max_swaps) } else { max_swaps };
        self.trade(max_swaps, most, 1.5, 0.5, 4.0)?;
        if self.writing {
            self.g.barrier();
            return Ok(());
        }
        self.g.flush_stage()
    }

    fn trade(&mut self, sure: usize, most: usize, times: f32, plus: f32, extra: f32) -> Result<usize, String> {
        let ne = self.dm.ne;
        let weights = self.weights();
        let w = |k| weights[k];
        let nested = nested_on();
        let mut cand: Vec<(f32, usize)> = (0..self.counts.len())
            .filter(|k| w(*k) > 0.5 && !self.slot_of.contains_key(k))
            .map(|k| (if nested { w(k) } else { expert_density_w(&w, &self.exp_sizes, ne, k) }, k))
            .collect();
        cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        cand.truncate(most);
        let mut free: Vec<Vec<usize>> = Vec::new();
        if nested {
            free = vec![Vec::new(); self.class_size.len()];
            for (s, o) in self.owner.iter().enumerate().rev() {
                if o.is_none() {
                    free[self.slot_class[s]].push(s);
                }
            }
        }
        let cpu = Arc::clone(&self.cpu);
        let mut moves: Vec<(vk::Buffer, u64, Vec<&[u8]>)> = Vec::new();
        for (i, (cnt, key)) in cand.into_iter().enumerate() {
            let kc = self.layer_class[key / ne];
            let mib = expert_slot_bytes(&self.exp_sizes, key / ne) as f32 / ((1u64 << 20) as f32);
            let room = self.slot_of.len() < self.exp_cap;
            let slot = if nested {
                match (kc..free.len()).find(|&c| room && !free[c].is_empty()) {
                    Some(c) => {
                        let s = free[c].pop().unwrap();
                        Some(s)
                    }
                    None => {
                        let Some((vs, vc)) = density_victim_nested_w(&self.owner, &w, &self.slot_class, &self.class_size, |s, _| self.slot_class[s] >= kc) else {
                            continue;
                        };
                        let bytes = self.class_size[self.slot_class[vs]];
                        let slot_mib = bytes as f32 / ((1u64 << 20) as f32);
                        // Both densities use the victim's occupied slot bytes, so the
                        // hysteresis margin stays in weight units (counts when off).
                        if vc * times + (if i < sure { plus } else { extra }) / slot_mib >= slot_density_w(&w, key, bytes) {
                            continue;
                        }
                        let old = self.owner[vs].take().unwrap();
                        self.set_slot(old, None);
                        Some(vs)
                    }
                }
            } else {
                match (0..self.owner.len()).find(|&s| room && self.owner[s].is_none() && self.slot_class[s] == kc) {
                    Some(s) => Some(s),
                    None => {
                        let Some((vs, vc)) = density_victim_w(&self.owner, &w, &self.exp_sizes, ne, |s, _| self.slot_class[s] == kc) else {
                            continue;
                        };
                        // Victim and candidate share class kc, so multiplying by mib
                        // keeps the hysteresis margin in weight units (counts when off).
                        if vc * times + (if i < sure { plus } else { extra }) / mib >= cnt {
                            continue;
                        }
                        let old = self.owner[vs].take().unwrap();
                        self.set_slot(old, None);
                        Some(vs)
                    }
                }
            };
            let Some(slot) = slot else { continue; };
            let (_, buf, off) = self.slots[slot];
            moves.push((buf, off, cpu.expert_bytes(key / ne, key % ne).to_vec()));
            self.owner[slot] = Some(key);
            self.set_slot(key, Some(slot));
            self.swaps += 1;
        }
        self.g.stage_all(&moves)?;
        Ok(moves.len())
    }

    fn route_all(&self, l: usize, n: usize, lv: &[f32]) -> Vec<(Vec<usize>, Vec<f32>)> {
        let (ne, cpu) = (self.dm.ne, &self.cpu);
        let here: Vec<bool> = (0..ne).map(|e| self.slot_of.contains_key(&(l * ne + e))).collect();
        let out: Vec<Mutex<(Vec<usize>, Vec<f32>)>> = (0..n).map(|_| Mutex::default()).collect();
        let (lam, prot) = (self.lam, self.prot);
        crate::pool::get().run(n.div_ceil(8), |k| {
            for t in k * 8..(k * 8 + 8).min(n) {
                *out[t].lock().unwrap() = cpu.route_biased(l, &lv[t * ne..(t + 1) * ne], lam, prot, |e| here[e]);
            }
        });
        out.into_iter().map(|m| m.into_inner().unwrap()).collect()
    }

    fn moe_batch(&mut self, l: usize, n: usize, mv: &[f32], lv: &[f32]) -> Result<(), String> {
        if self.dense[l] {
            self.dense_out(n);
            return Ok(());
        }
        let dm = self.dm;
        let ho = self.ho;
        let cpu = Arc::clone(&self.cpu);
        let mut ways = if cfg!(target_os = "macos") { self.route_all(l, n, lv) } else { Vec::new() };
        {
            let by_e = &mut self.moe_by_e;
            for v in by_e.iter_mut() {
                v.clear();
            }
            for t in 0..n {
                let (idx, wts) = match ways.get_mut(t) {
                    Some(w) => std::mem::take(w),
                    None => cpu.route_biased(l, &lv[t * dm.ne..(t + 1) * dm.ne], self.lam, self.prot, |e| self.slot_of.contains_key(&(l * dm.ne + e))),
                };
                for (k, &e) in idx.iter().enumerate() {
                    by_e[e].push((t, wts[k]));
                    self.counts[l * dm.ne + e] += 1.0;
                }
            }
        }
        // One LCNU observation per layer visit from distinct routed experts (by_e also covers route_all).
        if self.lcnu {
            let by_e = &self.moe_by_e;
            let ne = dm.ne;
            let GpuModel { lcnu_ema, lcnu_freq, lcnu_visits, lcnu_once, .. } = self;
            lcnu_observe(lcnu_ema, lcnu_freq, lcnu_visits, lcnu_once, l, ne,
                by_e.iter().enumerate().filter(|(_, v)| !v.is_empty()).map(|(e, _)| e));
        }
        self.moe_tab.clear();
        self.moe_pairs.clear();
        self.moe_pw.clear();
        self.moe_tp.clear();
        self.moe_tp.resize(n * dm.nu, u32::MAX);
        self.moe_fill.clear();
        self.moe_fill.resize(n, 0);
        self.moe_miss.clear();
        let [gs, us, _] = self.exp_sizes[l];
        let [kg, kd] = self.exp_kind[l];
        let has_stream = self.stream.is_some();
        if has_stream {
            self.moe_streamed.clear();
            self.moe_heavy.clear();
            let (saddr, _, sptr) = self.stream.unwrap();
            let slot_bytes = self.exp_sizes[l].iter().sum::<usize>().next_multiple_of(256);
            let room = if slot_bytes > 0 { self.stream_cap / slot_bytes } else { 0 };
            let heavy = &mut self.moe_heavy;
            heavy.extend(self.moe_by_e.iter().enumerate().filter(|(e, list)| list.len() >= 3 && !self.slot_of.contains_key(&(l * dm.ne + *e))).map(|(e, list)| (list.len(), e)));
            heavy.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            heavy.truncate(room);
            if !heavy.is_empty() {
                let t0 = Instant::now();
                if self.cold > 0 {
                    let bytes: Vec<&[u8]> = heavy.iter().flat_map(|&(_, e)| cpu.expert_bytes(l, e)).collect();
                    crate::os::prefetch(&bytes);
                }
                let dst = RawPtr(sptr);
                let cpu2 = Arc::clone(&cpu);
                crate::pool::get().run(heavy.len(), |k| {
                    let e = heavy[k].1;
                    let mut off = k * slot_bytes;
                    for part in cpu2.expert_bytes(l, e) {
                        unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), dst.at(off), part.len()) };
                        off += part.len();
                    }
                });
                for (k, &(_, e)) in heavy.iter().enumerate() {
                    self.moe_streamed.insert(e, saddr + (k * slot_bytes) as u64);
                }
                self.t_host += t0.elapsed().as_secs_f64();
            }
        }
        {
            let by_e = &mut self.moe_by_e;
            let tab = &mut self.moe_tab;
            let pairs = &mut self.moe_pairs;
            let pw = &mut self.moe_pw;
            let tp = &mut self.moe_tp;
            let fill = &mut self.moe_fill;
            let miss = &mut self.moe_miss;
            let streamed = &self.moe_streamed;
            let slot_of = &self.slot_of;
            let slots = &self.slots;
            for e in 0..dm.ne {
                let list = &mut by_e[e];
                if list.is_empty() {
                    continue;
                }
                let in_stream = if has_stream { streamed.get(&e).copied() } else { None };
                if let Some(base) = in_stream {
                    self.streamed += list.len() as u64;
                    let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
                    for chunk in list.chunks(64) {
                        tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, pairs.len() as u32, chunk.len() as u32 | ((e as u32) << 16)]);
                        for &(t, w) in chunk {
                            tp[t * dm.nu + fill[t]] = pairs.len() as u32;
                            fill[t] += 1;
                            pairs.push(t as u32);
                            pw.push(w);
                        }
                    }
                    list.clear();
                    continue;
                }
                match slot_of.get(&(l * dm.ne + e)) {
                    Some(&slot) => {
                        self.hits += list.len() as u64;
                        let base = slots[slot].0;
                        let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
                        for chunk in list.chunks(64) {
                            tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, pairs.len() as u32, chunk.len() as u32 | ((e as u32) << 16)]);
                            for &(t, w) in chunk {
                                tp[t * dm.nu + fill[t]] = pairs.len() as u32;
                                fill[t] += 1;
                                pairs.push(t as u32);
                                pw.push(w);
                            }
                        }
                        list.clear();
                    }
                    None => {
                        self.misses += list.len() as u64;
                        miss.push((e, std::mem::take(list)));
                    }
                }
            }
        }
        if self.cold > 0 && !self.moe_miss.is_empty() {
            let bytes: Vec<&[u8]> = self.moe_miss.iter().flat_map(|(e, _)| cpu.expert_bytes(l, *e)).collect();
            crate::os::prefetch(&bytes);
        }
        let items = self.moe_tab.len() / 8;
        if self.moe_stats {
            use std::sync::atomic::Ordering::Relaxed;
            let mut pcs = 0u64;
            let mut one = 0u64;
            for ch in self.moe_tab.chunks_exact(8) {
                let c = (ch[7] & 0xFFFF) as u64;
                pcs += c;
                if c == 1 { one += 1; }
                let k = ((c.saturating_sub(1)) / 8).min(7) as usize;
                DBG_B[k].fetch_add(1, Relaxed);
                DBG_BP[k].fetch_add(c, Relaxed);
            }
            DBG_CALLS.fetch_add(1, Relaxed);
            DBG_ITEMS.fetch_add(items as u64, Relaxed);
            DBG_PAIRS.fetch_add(pcs, Relaxed);
            DBG_ONE.fetch_add(one, Relaxed);
        }
        let (m, meta, bh, yexp) = (self.s("m"), self.s("meta"), self.s("bh"), self.s("yexp"));
        if items > 0 {
            self.g.update_u32(meta.b, 0, &self.moe_tab);
            self.g.update_u32(meta.b, (ho.pairs * 4) as u64, &self.moe_pairs);
            let pw_bytes: &[u8] = unsafe { std::slice::from_raw_parts(self.moe_pw.as_ptr() as *const u8, self.moe_pw.len() * 4) };
            self.g.update_bytes(meta.b, (ho.pw * 4) as u64, pw_bytes);
            self.g.update_u32(meta.b, (ho.tp * 4) as u64, &self.moe_tp);
            self.g.barrier();
            let int8 = self.g.dot8 && crate::config::dot8() && n > 8 && kg == 3 && kd == 3 && dm.h % 256 == 0 && dm.ff % 256 == 0 && self.act_mode() != 1;
            if int8 {
                let (mq, md, ms, hq, hd, hs) = (self.s("mq"), self.s("md"), self.s("ms"), self.s("hq"), self.s("hd"), self.s("hs"));
                let total = n * dm.h / 32;
                let p = Push::new().addr(m.a).addr(mq.a).addr(md.a).addr(ms.a).u32(dm.h as u32).u32(total as u32).u32(dm.h as u32);
                self.g.dispatch("q8rows", &p, groups(total, 32));
                self.g.barrier();
                let p = Push::new().addr(meta.a).addr(mq.a).addr(md.a).addr(ms.a).addr(meta.at(ho.pairs)).addr(bh.a).addr(meta.at(ho.pw)).u32(dm.h as u32).u32(dm.ff as u32).u32(1).u32(self.act_mode());
                self.g.dispatch2("moe_q8", &p, groups(dm.ff, 64), items as u32);
                self.g.barrier();
                let total = self.moe_pairs.len() * dm.ff / 32;
                let p = Push::new().addr(bh.a).addr(hq.a).addr(hd.a).addr(hs.a).u32(dm.ff as u32).u32(total as u32).u32(dm.ff as u32);
                self.g.dispatch("q8rows", &p, groups(total, 32));
                self.g.barrier();
                let p = Push::new().addr(meta.a).addr(hq.a).addr(hd.a).addr(hs.a).addr(meta.at(ho.pairs)).addr(yexp.a).addr(meta.at(ho.pw)).u32(dm.ff as u32).u32(dm.h as u32).u32(0).u32(0);
                self.g.dispatch2("moe_q8", &p, groups(dm.h, 64), items as u32);
                if !self.pipe {
                    self.g.submit()?;
                }
            }
            if !int8 {
                let p = Push::new().addr(meta.a).addr(m.a).addr(meta.at(ho.pairs)).addr(bh.a).u32(dm.h as u32).u32(dm.ff as u32).addr(self.grid).u32(kg).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
                if n <= 8 {
                    self.g.dispatch2(expert_pipe_n("moen_gu", kg, n), &p, groups(dm.ff, 8), items as u32);
                } else {
                    self.g.dispatch2(expert_pipe("moe_gu", kg), &p, groups(dm.ff, 64), items as u32);
                }
                self.g.barrier();
                let p = Push::new().addr(meta.a).addr(bh.a).addr(yexp.a).addr(meta.at(ho.pw)).u32(dm.ff as u32).u32(dm.h as u32).addr(self.grid).u32(kd).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
                if n <= 8 {
                    self.g.dispatch2(expert_pipe_n("moen_down", kd, n), &p, groups(dm.h, 16), items as u32);
                } else {
                    self.g.dispatch2(expert_pipe("moe_down", kd), &p, groups(dm.h, 64), items as u32);
                }
                if !self.pipe {
                    self.g.submit()?;
                }
            }
        }
        let t1 = Instant::now();
        let routed = cpu.experts_batch(l, mv, n, &self.moe_miss);
        let dt = t1.elapsed().as_secs_f64();
        self.t_experts += dt;
        self.mark_cold(dt, self.moe_miss.len());
        for (e, list) in self.moe_miss.drain(..) {
            self.moe_by_e[e] = list;
        }
        let (rt, sg, sh, y) = (self.s("routed"), self.s("sg"), self.s("sh"), self.s("y"));
        let routed_bytes: &[u8] = unsafe { std::slice::from_raw_parts(routed.as_ptr() as *const u8, routed.len() * 4) };
        self.g.update_bytes(rt.b, 0, routed_bytes);
        self.g.barrier();
        self.ew(rt.a, sg.a, sh.a, y.a, n * dm.h, 8, dm.h, 1.0);
        if items > 0 {
            let p = Push::new().addr(yexp.a).addr(meta.at(ho.tp)).addr(y.a).u32(dm.h as u32).u32(dm.nu as u32).u32(n as u32);
            self.g.dispatch("moe_combine", &p, groups(n * dm.h, 256));
            self.g.barrier();
        }
        Ok(())
    }

    fn mark_cold(&mut self, dt: f64, experts: usize) {
        if experts == 0 {
            return;
        }
        if dt > 0.0004 * experts as f64 {
            self.cold = 16;
        } else {
            self.cold = self.cold.saturating_sub(1);
        }
    }

    fn moe_single(&mut self, l: usize, mv: &[f32], lv: &[f32]) -> Result<(), String> {
        if self.dense[l] {
            self.dense_out(1);
            return Ok(());
        }
        let dm = self.dm;
        let cpu = Arc::clone(&self.cpu);
        let (idx, wts) = cpu.route_biased(l, lv, self.lam, self.prot, |e| self.slot_of.contains_key(&(l * dm.ne + e)));
        self.moe_hit_list.clear();
        self.moe_miss_idx.clear();
        self.moe_miss_w.clear();
        for (k, &e) in idx.iter().enumerate() {
            let key = l * dm.ne + e;
            self.counts[key] += 1.0;
            match self.slot_of.get(&key) {
                Some(&slot) => self.moe_hit_list.push((slot, wts[k])),
                None => {
                    self.moe_miss_idx.push(e);
                    self.moe_miss_w.push(wts[k]);
                }
            }
        }
        self.lcnu_visit(l, idx.iter().copied());
        self.hits += self.moe_hit_list.len() as u64;
        self.misses += self.moe_miss_idx.len() as u64;
        if self.cold > 0 && !self.moe_miss_idx.is_empty() {
            let bytes: Vec<&[u8]> = self.moe_miss_idx.iter().flat_map(|&e| cpu.expert_bytes(l, e)).collect();
            crate::os::prefetch(&bytes);
        }
        let (m, yh) = (self.s("m"), self.s("yh"));
        if !self.moe_hit_list.is_empty() {
            let hit_list = std::mem::take(&mut self.moe_hit_list);
            self.experts_gpu(l, &hit_list, m.a, yh);
            self.moe_hit_list = hit_list;
            self.g.submit()?;
        }
        let t1 = Instant::now();
        let owned = if self.moe_miss_idx.is_empty() { Vec::new() } else { cpu.experts_weighted(l, mv, &self.moe_miss_idx, &self.moe_miss_w) };
        let n_miss = self.moe_miss_idx.len();
        let dt = t1.elapsed().as_secs_f64();
        self.t_experts += dt;
        self.mark_cold(dt, n_miss);
        if dt > 0.002 {
            self.slow_calls += 1;
            self.t_slow += dt;
        }
        let (rt, sg, sh, y) = (self.s("routed"), self.s("sg"), self.s("sh"), self.s("y"));
        let routed: &[f32] = if owned.is_empty() {
            self.moe_zero.clear();
            self.moe_zero.resize(dm.h, 0.0);
            &self.moe_zero
        } else {
            &owned
        };
        let routed_bytes: &[u8] = unsafe { std::slice::from_raw_parts(routed.as_ptr() as *const u8, routed.len() * 4) };
        self.g.update_bytes(rt.b, 0, routed_bytes);
        self.g.barrier();
        self.ew(rt.a, sg.a, sh.a, y.a, dm.h, 8, dm.h, 1.0);
        if !self.moe_hit_list.is_empty() {
            self.ew(yh.a, yh.a, yh.a, y.a, dm.h, 4, 1, 1.0);
        }
        Ok(())
    }

    pub fn forward_batch(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let t0 = Instant::now();
        if self.kv_cache {
            let (step, reset_lru) = kvc_step_next(self.kvc_step);
            self.kvc_step = step;
            if reset_lru {
                // Cannot wrap the packed epoch: small new steps would sort older than
                // resident timestamps. Zero only the lru array (tag/ver/pin and pin
                // dedup untouched) so all existing ways read as oldest in the new epoch.
                let meta = self.kvc_meta.expect("kvc meta");
                let zeros = vec![0u32; self.kvc_p];
                self.g.update_u32(meta.b, (2 * self.kvc_p) as u64 * 4, &zeros);
                self.g.barrier();
            }
        }
        let r = self.forward_inner(sess, toks, want_logits);
        self.t_fwd += t0.elapsed().as_secs_f64();
        r
    }

    fn forward_inner(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let n = toks.len();
        let cap = if self.bank.is_some() { 2 * NB } else { NB };
        if n == 0 || n > cap {
            return Err(format!("batch of {n} tokens is out of range"));
        }
        let pos0 = sess.pos;
        let lim = self.max_t.min((self.idx_nblk - 1) * 4);
        if pos0 + n > lim {
            return Err(format!("context limit of {} tokens reached", lim));
        }
        self.ensure_kv(pos0 + n)?;
        if n > NB || (n >= PIPE_MIN && self.bank.is_some() && !crate::config::no_pipe()) {
            return self.forward_pipe(sess, toks, want_logits);
        }
        let defer = n == 1 && self.zs_live() && self.cpu.cfg.ple_layer.is_some() && self.may_defer() && !crate::config::no_defer();
        self.last_pipe = false;
        self.prologue_ex(toks, pos0, sess.h1, sess.h2, defer);
        self.defer_ple = defer;
        self.ple_req = (toks[0], sess.h1, sess.h2);
        let x = self.s("x");
        self.forward_layers(sess, toks, want_logits, x)
    }

    fn prologue(&mut self, toks: &[u32], pos0: usize, h1: u32, h2: u32) {
        self.prologue_ex(toks, pos0, h1, h2, false);
    }

    fn prologue_ex(&mut self, toks: &[u32], pos0: usize, h1: u32, h2: u32, defer_ple: bool) {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let ho = self.ho;
        let n = toks.len();
        let th = Instant::now();
        cpu.prefetch_embed(toks);
        for (t, &tok) in toks.iter().enumerate() {
            let emb = cpu.embed(tok);
            for k in 0..dm.s {
                self.put_host(ho.emb + t * dm.r + k * dm.h, &emb);
            }
        }
        let half = c.rope_freqs.len();
        let hs = c.rope_freqs_swa.len();
        let mut rope = vec![0f32; n * dm.rd];
        for t in 0..n {
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((pos0 + t) as f64 * freq).sin_cos();
                rope[t * dm.rd + i] = cs as f32 * c.rope_scale;
                rope[t * dm.rd + half + i] = sn as f32 * c.rope_scale;
            }
            for i in 0..hs {
                let (sn, cs) = ((pos0 + t) as f64 * c.rope_freqs_swa[i]).sin_cos();
                rope[t * dm.rd + 2 * half + i] = cs as f32;
                rope[t * dm.rd + 2 * half + hs + i] = sn as f32;
            }
        }
        self.put_host(ho.rope, &rope);
        let (b0, b1) = (pos0 / 4, (pos0 + n) / 4);
        let mut brope = vec![0f32; (b1 - b0) * dm.rd];
        for (k, b) in (b0..b1).enumerate() {
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((4 * b) as f64 * freq).sin_cos();
                brope[k * dm.rd + i] = cs as f32;
                brope[k * dm.rd + half + i] = sn as f32;
            }
        }
        self.put_host(ho.brope, &brope);
        if c.ple_layer.is_some() && !defer_ple {
            let e = cpu.ple_embed_batch(toks, h1, h2);
            self.put_host(ho.e, &e);
        }
        self.t_host += th.elapsed().as_secs_f64();
        let hb = self.hin.1;
        let (x, rp, eb) = (self.s("x"), self.s("rope"), self.s("e"));
        self.g.copy(hb, (ho.emb * 4) as u64, x.b, 0, (n * dm.r * 4) as u64);
        self.g.copy(hb, (ho.rope * 4) as u64, rp.b, 0, (n * dm.rd * 4) as u64);
        if b1 > b0 {
            let brd = self.s("brope_dev");
            self.g.copy(hb, (ho.brope * 4) as u64, brd.b, 0, ((b1 - b0) * dm.rd * 4) as u64);
        }
        if c.ple_layer.is_some() && !defer_ple {
            self.g.copy(hb, (ho.e * 4) as u64, eb.b, 0, (n * dm.pe * 4) as u64);
        }
        self.g.barrier();
    }

    fn layer_pre(&mut self, l: usize, pos0: usize, n: usize) -> usize {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let x = self.s("x");
        let (a_att, a_ffn) = (self.s("a_att"), self.s("a_ffn"));
        if Some(l) == c.ple_layer {
            if self.defer_ple {
                let z = self.zs.as_ref().unwrap();
                let off = (c.n_layer * ZT * z.stride * 4) as u64;
                let (mail_a, mail_b, seq) = (z.mail.0 + off, z.mail.1, z.seq);
                let p = Push::new().addr(mail_a).u32(seq).u32(z.iters).addr(z.mail.0 + (ZS_DOOM * 4) as u64).u32(z.total);
                self.g.dispatch("waitf", &p, 1);
                self.g.barrier();
                let eb = self.s("e");
                self.g.copy(mail_b, off + 256, eb.b, 0, (n * dm.pe * 4) as u64);
                self.g.barrier();
            }
            self.ple(l, n);
        }
        self.tap(l, n, false);
        let al = self.hc(&format!("blk.{l}.hc_attn"), a_att, x.a, n);
        self.tap(l, n, true);
        if c.mla.is_some() {
            self.mla(l, pos0, n);
        } else if c.shortconv[l] {
            self.shortconv(l, n);
        } else if c.full_attn[l] {
            self.attention(l, pos0, n);
        } else {
            self.deltanet(l, n);
        }
        if c.gemma {
            let y = self.s("y");
            self.rms(y.a, &format!("blk.{l}.post_attention_norm.weight"), y.a, n * dm.h, dm.h);
            self.write_back(a_att, al, n);
            let (m, lg, sg) = (self.s("m"), self.s("logits"), self.s("sg"));
            self.rms(x.a, &format!("blk.{l}.ffn_norm.weight"), m.a, n * dm.h, dm.h);
            self.dense_ffn(l, n);
            let sh = self.s("sh");
            self.rms(sh.a, &format!("blk.{l}.post_ffw_norm_1.weight"), sh.a, n * dm.h, dm.h);
            self.rms(x.a, &format!("blk.{l}.router_norm"), m.a, n * dm.h, dm.h);
            self.mm(&format!("blk.{l}.ffn_gate_inp.weight"), m.a, lg.a, n, 0, true);
            self.ew(sg.a, sg.a, sg.a, sg.a, n, 14, 1, -30.0);
            self.rms(x.a, &format!("blk.{l}.pre_ffw_norm_2.weight"), m.a, n * dm.h, dm.h);
            return al;
        }
        self.write_back(a_att, al, n);
        let al = self.hc(&format!("blk.{l}.hc_ffn"), a_ffn, x.a, n);
        if self.dense[l] {
            self.dense_ffn(l, n);
            return al;
        }
        let (m, lg, gsh, ush, hm, sg, sh) = (self.s("m"), self.s("logits"), self.s("gsh"), self.s("ush"), self.s("hmid"), self.s("sg"), self.s("sh"));
        if !self.w.contains_key(&format!("blk.{l}.ffn_gate_shexp.weight")) {
            self.mm(&format!("blk.{l}.ffn_gate_inp.weight"), m.a, lg.a, n, 0, true);
            self.ew(sh.a, sh.a, sh.a, sh.a, n * dm.h, 10, 1, 0.0);
            self.ew(sg.a, sg.a, sg.a, sg.a, n, 10, 1, 0.0);
            let _ = (gsh, ush, hm);
            return al;
        }
        self.mm(&format!("blk.{l}.ffn_gate_inp.weight"), m.a, lg.a, n, 0, false);
        if self.w.contains_key(&format!("blk.{l}.ffn_gate_inp_shexp.weight")) {
            self.mm(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), m.a, sg.a, n, 0, false);
        } else {
            self.ew(sg.a, sg.a, sg.a, sg.a, n, 14, 1, 30.0);
        }
        self.mm(&format!("blk.{l}.ffn_gate_shexp.weight"), m.a, gsh.a, n, 0, false);
        self.mm(&format!("blk.{l}.ffn_up_shexp.weight"), m.a, ush.a, n, 0, true);
        self.ew(gsh.a, ush.a, ush.a, hm.a, n * dm.ff, 3, 1, 1.0);
        self.mm(&format!("blk.{l}.ffn_down_shexp.weight"), hm.a, sh.a, n, 0, true);
        al
    }

    fn layer_readout(&mut self, n: usize) {
        let dm = self.dm;
        let (m, lg) = (self.s("m"), self.s("logits"));
        self.g.copy2(m.a, lg.a, self.hout.0, (NB * dm.h) as u32, (n * dm.h) as u32, (n * dm.ne) as u32);
    }

    fn read_hout_into(&mut self, n: usize) {
        let dm = self.dm;
        unsafe {
            let p = self.hout.2 as *const f32;
            let nm = n * dm.h;
            let nl = n * dm.ne;
            if self.hout_mv.capacity() < nm {
                self.hout_mv.reserve(nm);
            }
            self.hout_mv.set_len(nm);
            std::ptr::copy_nonoverlapping(p, self.hout_mv.as_mut_ptr(), nm);
            if self.hout_lv.capacity() < nl {
                self.hout_lv.reserve(nl);
            }
            self.hout_lv.set_len(nl);
            std::ptr::copy_nonoverlapping(p.add(NB * dm.h), self.hout_lv.as_mut_ptr(), nl);
        }
    }

    fn moe_from_hout(&mut self, l: usize, n: usize) -> Result<(), String> {
        let mv = std::mem::take(&mut self.hout_mv);
        let lv = std::mem::take(&mut self.hout_lv);
        let r = if n == 1 {
            self.moe_single(l, &mv, &lv)
        } else {
            self.moe_batch(l, n, &mv, &lv)
        };
        self.hout_mv = mv;
        self.hout_lv = lv;
        r
    }

    fn swap_bank(&mut self) {
        if let Some(b) = self.bank.as_mut() {
            std::mem::swap(&mut self.sc, &mut b.sc);
            std::mem::swap(&mut self.hin, &mut b.hin);
            std::mem::swap(&mut self.hout, &mut b.hout);
            if b.stream.is_some() {
                std::mem::swap(&mut self.stream, &mut b.stream);
            }
        }
    }

    fn forward_pipe(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        self.last_pipe = true;
        let cpu = Arc::clone(&self.cpu);
        let nl = cpu.cfg.n_layer;
        let n = toks.len();
        let na = n / 2;
        let (ta, tb) = (&toks[..na], &toks[na..]);
        let pos0 = sess.pos;
        let (h1a, h2a) = (sess.h1, sess.h2);
        let (mut h1b, mut h2b) = (h1a, h2a);
        for &t in ta {
            h2b = h1b;
            h1b = t;
        }
        self.pipe = true;
        if let Some(z) = self.zs.as_mut() {
            if z.dirty {
                let (b, data) = (z.slot_dev.b, z.host_slot.clone());
                z.dirty = false;
                self.g.update_u32(b, 0, &data);
                self.g.barrier();
            }
        }
        self.prologue(ta, pos0, h1a, h2a);
        self.tap_row = 0;
        let mut al_a = self.layer_pre(0, pos0, na);
        self.layer_readout(na);
        let mut sa = self.g.submit_flip()?;
        self.swap_bank();
        self.g.barrier();
        self.prologue(tb, pos0 + na, h1b, h2b);
        self.tap_row = na;
        let mut al_b = self.layer_pre(0, pos0 + na, tb.len());
        self.layer_readout(tb.len());
        let mut sb = self.g.submit_flip()?;
        self.swap_bank();
        let result = (|| -> Result<(), String> {
            for l in 0..nl {
                let t0 = Instant::now();
                self.g.wait_slot(sa)?;
                self.t_gpu += t0.elapsed().as_secs_f64();
                self.read_hout_into(na);
                self.g.barrier();
                self.moe_from_hout(l, na)?;
                self.ffn_back(l, al_a, na);
                if l + 1 < nl {
                    self.tap_row = 0;
                    al_a = self.layer_pre(l + 1, pos0, na);
                    self.layer_readout(na);
                }
                sa = self.g.submit_flip()?;
                self.swap_bank();
                let t0 = Instant::now();
                self.g.wait_slot(sb)?;
                self.t_gpu += t0.elapsed().as_secs_f64();
                let nb = tb.len();
                self.read_hout_into(nb);
                self.g.barrier();
                self.moe_from_hout(l, nb)?;
                self.ffn_back(l, al_b, nb);
                if l + 1 < nl {
                    self.tap_row = na;
                    al_b = self.layer_pre(l + 1, pos0 + na, nb);
                    self.layer_readout(nb);
                }
                sb = self.g.submit_flip()?;
                self.swap_bank();
            }
            Ok(())
        })();
        self.pipe = false;
        self.g.wait_all()?;
        result?;
        if self.drafter.is_some() {
            self.draft_ctx(pos0, n);
            self.g.submit_wait()?;
        }
        for &tok in toks {
            sess.h2 = sess.h1;
            sess.h1 = tok;
        }
        sess.pos += n;
        if !want_logits {
            return Ok(None);
        }
        if self.head_all {
            let mut la = self.output_head(na)?;
            self.swap_bank();
            let lb = self.output_head(tb.len());
            self.swap_bank();
            la.extend(lb?);
            return Ok(Some(la));
        }
        self.swap_bank();
        let logits = self.output_head(tb.len());
        self.swap_bank();
        logits.map(Some)
    }

    fn forward_layers(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool, x: B) -> Result<Option<Vec<f32>>, String> {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let n = toks.len();
        let pos0 = sess.pos;
        let before = (sess.pos, sess.h1, sess.h2);
        let zs = n <= ZT && self.zs_live() && (n == 1 || !crate::config::no_zsn());
        let mut guarded = false;
        let relayed = zs && self.relayed();
        self.marks = if relayed { vec![0; c.n_layer] } else { Vec::new() };
        self.late_run = zs && !relayed && self.writing && self.late_share > 0.0 && !self.plain() && !c.gemma && self.dense.iter().all(|d| !d);
        if let Some(z) = self.zs.as_mut() {
            if n <= ZT && z.cool > 0 {
                z.cool -= 1;
            }
            if z.dirty {
                let (b, data) = (z.slot_dev.b, z.host_slot.clone());
                z.dirty = false;
                self.g.update_u32(b, 0, &data);
                self.g.barrier();
            }
            if zs {
                z.seq = z.seq.wrapping_add(1).max(1);
                guarded = !z.guard.is_empty() && !self.g.relays();
            }
        }
        if guarded {
            self.copy_states(0, 0)?;
        }
        for l in 0..c.n_layer {
            let al = self.layer_pre(l, pos0, n);
            if zs && self.dense[l] {
                self.dense_out(n);
                self.ffn_back(l, al, n);
                continue;
            }
            if zs {
                self.record_zs_moe(l, n)?;
                if self.late_run {
                    self.write_late(l, al, n);
                } else {
                    self.ffn_back(l, al, n);
                }
                continue;
            }
            self.layer_readout(n);
            let t0 = Instant::now();
            self.g.submit_wait()?;
            self.t_gpu += t0.elapsed().as_secs_f64();
            self.read_hout_into(n);
            self.moe_from_hout(l, n)?;
            self.ffn_back(l, al, n);
        }
        let _ = (dm, x);
        if self.drafter.is_some() {
            self.tap_row = 0;
            self.draft_ctx(pos0, n);
        }
        for &tok in toks {
            sess.h2 = sess.h1;
            sess.h1 = tok;
        }
        sess.pos += n;
        if !want_logits {
            if zs {
                self.g.submit()?;
                let served = self.serve_zs(n);
                self.g.reply_all();
                served?;
            }
            let t0 = Instant::now();
            self.g.submit_wait()?;
            self.t_gpu += t0.elapsed().as_secs_f64();
            self.g.stage_done();
            if zs && self.zs_doomed() && self.zs_recover(sess, before, guarded)? {
                return self.forward_inner(sess, toks, want_logits);
            }
            return Ok(None);
        }
        let k = self.record_head(n);
        if zs {
            self.g.submit()?;
            let served = self.serve_zs(n);
            self.g.reply_all();
            served?;
        }
        let t0 = Instant::now();
        self.g.submit_wait()?;
        self.t_gpu += t0.elapsed().as_secs_f64();
        self.g.stage_done();
        if zs && self.zs_doomed() && self.zs_recover(sess, before, guarded)? {
            return self.forward_inner(sess, toks, want_logits);
        }
        Ok(Some(self.read_logits(k)))
    }

    fn zs_live(&self) -> bool {
        !self.careful && self.zs.as_ref().map(|z| z.cool == 0).unwrap_or(false)
    }

    fn zs_doomed(&self) -> bool {
        self.zs.as_ref().map(|z| unsafe { std::ptr::read_volatile((z.mail.2 as *const u32).add(ZS_DOOM)) } == z.seq).unwrap_or(false)
    }

    fn zs_recover(&mut self, sess: &mut GSession, before: (usize, u32, u32), guarded: bool) -> Result<bool, String> {
        let Some(z) = self.zs.as_mut() else {
            return Ok(false);
        };
        z.cool = zs_cool();
        z.redo += 1;
        if z.redo <= 3 {
            crate::ipc::log("info", format!("cpu experts were late for the gpu, redoing the step safely ({})", z.redo));
        }
        if !guarded {
            return Err(LATE.into());
        }
        self.g.barrier();
        if z.guard.len() >= self.state_bytes.len() {
            self.copy_states(8, 0)?;
        } else {
            for i in 0..self.state_bytes.len().min(z.guard.len()) {
                let (dst, size) = self.state_bytes[i];
                self.g.copy(z.guard[i], 0, dst, 0, size);
            }
        }
        self.g.submit_wait()?;
        sess.pos = before.0;
        sess.h1 = before.1;
        sess.h2 = before.2;
        Ok(true)
    }

    fn record_head(&mut self, n: usize) -> usize {
        let dm = self.dm;
        let vocab = self.cpu.cfg.vocab;
        let k = if self.head_all { n } else if self.want_all { n.min(8) } else { 1 };
        let (x, a_att) = (self.s("x"), self.s("a_att"));
        let xo = x.at((n - k) * dm.r);
        let (nb, a2, u, m, out) = (self.s("n"), self.s("a2"), self.s("u"), self.s("m"), self.s("out"));
        if self.plain() {
            self.rms(xo, "output_norm.weight", m.a, k * dm.h, dm.h);
        } else {
            self.rms(xo, "output_hc_norm.weight", nb.a, k * dm.r, dm.h);
            let al = self.w["output_hc_down.weight"].rows;
            self.mm("output_hc_down.weight", nb.a, a_att.a, k, 0, true);
            self.ew(a_att.a, a_att.a, a_att.a, a2.a, k * al, 0, 1, 1.0 / dm.s as f32);
            self.mm("output_hc_up.weight", a2.a, u.a, k, al, true);
            let p = Push::new().addr(u.a).addr(nb.a).addr(m.a).u32(dm.h as u32).u32(dm.s as u32).u32(k as u32);
            self.g.dispatch("hc_combine", &p, groups(k * dm.h, 256));
            self.g.barrier();
        }
        let off = (NB * (dm.h + dm.ne) * 4) as u64;
        let hout_b = self.hout.1;
        if self.head_all {
            let am = self.s("amax");
            let head = self.w["output.weight"];
            let mut c = 0;
            while c < k {
                let r = (k - c).min(8);
                gpu::mm(&mut self.g, &head, m.at(c * dm.h), out.a, r, dm.h);
                self.g.barrier();
                let p = Push::new().addr(out.a).addr(am.at(c)).u32(vocab as u32);
                self.g.dispatch("dmax", &p, r as u32);
                self.g.barrier();
                c += r;
            }
            self.g.copy(am.b, 0, hout_b, off, (k * 4) as u64);
            return k;
        }
        self.mm("output.weight", m.a, out.a, k, 0, true);
        if self.want_argmax {
            let am = self.s("amax");
            let p = Push::new().addr(out.a).addr(am.a).u32(vocab as u32);
            self.g.dispatch("dmax", &p, k as u32);
            self.g.barrier();
            self.g.copy(am.b, 0, hout_b, off, (k * 4) as u64);
        } else {
            self.g.copy(out.b, 0, hout_b, off, (k * vocab * 4) as u64);
        }
        k
    }

    fn read_logits(&self, k: usize) -> Vec<f32> {
        let dm = self.dm;
        let vocab = self.cpu.cfg.vocab;
        if self.want_argmax {
            return unsafe { std::slice::from_raw_parts((self.hout.2 as *const u32).add(NB * (dm.h + dm.ne)), k) }.iter().map(|v| *v as f32).collect();
        }
        if self.view {
            return Vec::new();
        }
        let mut v = unsafe { std::slice::from_raw_parts((self.hout.2 as *const f32).add(NB * (dm.h + dm.ne)), k * vocab).to_vec() };
        self.cpu.softcap(&mut v);
        v
    }

    fn output_head(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let k = self.record_head(n);
        let t0 = Instant::now();
        self.g.submit_wait()?;
        self.t_gpu += t0.elapsed().as_secs_f64();
        Ok(self.read_logits(k))
    }
}

impl GpuModel {
    pub fn attach_drafter(&mut self, dir: &std::path::Path) -> Result<(), String> {
        let vocab = self.cpu.cfg.vocab;
        let dv = std::env::var("LMX_DVOCAB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(vocab).min(vocab);
        let d = crate::turbo::Drafter::load(&mut self.g, dir, dv)?;
        self.tap_layers = d.cfg.taps.clone();
        self.tap_buf = Some(B { a: d.s["taps"].a, b: d.s["taps"].b });
        let (nb, dims) = (d.cfg.block, [d.cfg.nh, d.cfg.nkv, d.cfg.hd, d.cfg.window]);
        let a = [d.s["qn"].a, d.ring_k[0], d.ring_v[0], d.s["att"].a];
        self.drafter = Some(d);
        let need = nb * dims[0] * dims[3].div_ceil(ATTN_SPLIT) * (dims[2] + 2);
        if dims[2] == 128 && dims[0] / dims[1] <= 8 && need <= self.part_n && a.iter().all(|v| v % 16 == 0) {
            let (old, new) = self.race("split guesser attention", &move |g| g.draft_attn(a, dims[3], nb, dims, false), &move |g| g.draft_attn(a, dims[3], nb, dims, true))?;
            self.dsplit = new < old;
        }
        Ok(())
    }

    pub fn datagen_mode(&mut self, on: bool) {
        self.head_all = on;
        self.want_argmax = on;
    }

    pub fn enable_taps(&mut self, layers: &[usize]) -> Result<(), String> {
        let bytes = (2 * NB * layers.len() * self.dm.h * 4) as u64;
        let (a, b) = self.g.buffer(bytes)?;
        self.tap_buf = Some(B { a, b });
        self.tap_rb = Some(self.g.readback_buffer(bytes)?);
        self.tap_layers = layers.to_vec();
        Ok(())
    }

    pub fn read_taps(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let (tb, rb) = (self.tap_buf.ok_or("taps are off")?, self.tap_rb.ok_or("taps are off")?);
        let len = n * self.tap_layers.len() * self.dm.h;
        self.g.barrier();
        self.g.copy(tb.b, 0, rb.1, 0, (len * 4) as u64);
        self.g.submit_wait()?;
        Ok(unsafe { std::slice::from_raw_parts(rb.2 as *const f32, len) }.to_vec())
    }

    fn tap(&mut self, l: usize, n: usize, after_mix: bool) {
        let Some(tb) = self.tap_buf else { return };
        if l == 0 || (self.tap_mode == 0) != after_mix {
            return;
        }
        let Some(idx) = self.tap_layers.iter().position(|&t| t + 1 == l) else { return };
        let (taps, nt) = (tb.a, self.tap_layers.len());
        let (x, m) = (self.s("x"), self.s("m"));
        let p = Push::new().addr(x.a).addr(m.a).addr(taps).u32(n as u32).u32(self.dm.h as u32).u32(self.dm.s as u32).u32(idx as u32).u32(nt as u32).u32(self.tap_mode).u32(self.tap_row as u32);
        self.g.dispatch("tap_cap", &p, groups(n * self.dm.h, 256));
        self.g.barrier();
    }

    fn rmsv(&mut self, x: u64, w: u64, wlen: usize, y: u64, total: usize, group: usize, eps: f32) {
        let p = Push::new().addr(x).addr(w).addr(y).u32(group as u32).u32(wlen as u32).f32(eps);
        self.g.dispatch("rmsnorm", &p, (total / group) as u32);
        self.g.barrier();
    }

    fn dmm(&mut self, name: &str, x: u64, y: u64, n: usize) {
        let w = self.drafter.as_ref().unwrap().w[name];
        gpu::mm(&mut self.g, &w, x, y, n, w.cols);
    }

    fn drope(&mut self, src: u64, vsrc: u64, rk: u64, rv: u64, heads: usize, pos0: usize, n: usize, write: bool, src_stride: usize) {
        let d = self.drafter.as_ref().unwrap();
        let (hd, rope) = (d.cfg.hd, d.s["rope"].a);
        let p = Push::new()
            .addr(src)
            .addr(vsrc)
            .addr(rk)
            .addr(rv)
            .addr(rope)
            .u32(heads as u32)
            .u32(hd as u32)
            .u32(pos0 as u32)
            .u32((crate::turbo::RING - 1) as u32)
            .u32(write as u32)
            .u32(src_stride as u32)
            .u32(src_stride as u32);
        self.g.dispatch("drope", &p, (n * heads) as u32);
        self.g.barrier();
    }

    fn dconv(&mut self, x: u64, proj: u64, base: u64, y: u64, n: usize, side: u32) {
        let d = self.drafter.as_ref().unwrap();
        let (h, gs, taps, block) = (d.cfg.hidden, d.cfg.gsize, d.cfg.ctaps, d.cfg.block);
        let ps = 2 * taps * (h / gs);
        let p = Push::new().addr(x).addr(proj).addr(base).addr(y).u32(n as u32).u32(h as u32).u32(side).u32(gs as u32).u32(taps as u32).u32(block as u32).u32(ps as u32);
        self.g.dispatch("dconv", &p, groups(n * h, 256));
        self.g.barrier();
    }

    fn put_rope(&mut self, pos0: usize, n: usize) {
        let d = self.drafter.as_ref().unwrap();
        let rope = d.rope_rows(pos0, n);
        let off = 8 * d.cfg.hidden;
        let (hb, hp, rb) = (d.host.1, d.host.2, d.s["rope"].b);
        unsafe { std::ptr::copy_nonoverlapping(rope.as_ptr(), (hp as *mut f32).add(off), rope.len()) };
        self.g.copy(hb, (off * 4) as u64, rb, 0, (rope.len() * 4) as u64);
        self.g.barrier();
    }

    fn draft_ctx(&mut self, pos0: usize, n: usize) {
        let d = self.drafter.as_ref().unwrap();
        let (h, nkv, hd, nl, eps, nt) = (d.cfg.hidden, d.cfg.nkv, d.cfg.hd, d.cfg.layers, d.cfg.eps, d.cfg.taps.len());
        let (taps, ctx, ctxn, kc, vc, kn) = (d.s["taps"].a, d.s["ctx"].a, d.s["ctxn"].a, d.s["kc"].a, d.s["vc"].a, d.s["kn"].a);
        let hn = d.v["hidden_norm.weight"];
        let (rk, rv) = (d.ring_k.clone(), d.ring_v.clone());
        let kns: Vec<u64> = (0..nl).map(|i| d.v[&format!("layers.{i}.self_attn.k_norm.weight")]).collect();
        let _ = nt;
        self.put_rope(pos0, n);
        self.dmm("fc.weight", taps, ctx, n);
        self.g.barrier();
        self.rmsv(ctx, hn, h, ctxn, n * h, h, eps);
        for i in 0..nl {
            self.dmm(&format!("layers.{i}.self_attn.k_proj.weight"), ctxn, kc, n);
            self.dmm(&format!("layers.{i}.self_attn.v_proj.weight"), ctxn, vc, n);
            self.g.barrier();
            self.rmsv(kc, kns[i], hd, kn, n * nkv * hd, hd, eps);
            self.drope(kn, vc, rk[i], rv[i], nkv, pos0, n, true, nkv * hd);
        }
    }

    pub fn draft_block(&mut self, anchor: u32, pos: usize, use_sel: bool) -> Result<Vec<u32>, String> {
        let (cands, hpv) = self.draft_cands(anchor, pos)?;
        Ok(self.drafter.as_ref().unwrap().walk(anchor, &cands, &hpv, use_sel))
    }

    pub fn draft_cands(&mut self, anchor: u32, pos: usize) -> Result<(Vec<Vec<(u32, f32)>>, Vec<f32>), String> {
        let cpu = Arc::clone(&self.cpu);
        let d = self.drafter.as_ref().ok_or("no drafter attached")?;
        let (h, nh, nkv, hd, nl, eps, block, mask, rank, topk, window, dv) = (d.cfg.hidden, d.cfg.nh, d.cfg.nkv, d.cfg.hd, d.cfg.layers, d.cfg.eps, d.cfg.block, d.cfg.mask, d.cfg.rank, d.cfg.topk, d.cfg.window, d.dv);
        let nb_run = self.dnb.nb_run(block, self.df_ck);
        let b = |k: &str| d.s[k].a;
        let (x, res, hn, hc, proj, q, qn, k, v, att, o, gate, up, act, hout, hf, logits, hp, kn) = (b("x"), b("res"), b("hn"), b("hc"), b("proj"), b("q"), b("qn"), b("k"), b("v"), b("att"), b("o"), b("gate"), b("up"), b("act"), b("hout"), b("hf"), b("logits"), b("hp"), b("kn"));
        let (xb, logits_b, hp_b) = (d.s["x"].b, d.s["logits"].b, d.s["hp"].b);
        let (hostb, hostp, rbb, rbp) = (d.host.1, d.host.2, d.rb.1, d.rb.2);
        let (rk, rv) = (d.ring_k.clone(), d.ring_v.clone());
        let vv = d.v.clone();
        let mut emb = cpu.embed(anchor);
        let me = match &d.mask_emb {
            Some(v) => v.clone(),
            None => cpu.embed(mask),
        };
        let (conv, sel) = (d.conv, d.sel);
        for _ in 1..nb_run {
            emb.extend_from_slice(&me);
        }
        unsafe { std::ptr::copy_nonoverlapping(emb.as_ptr(), hostp as *mut f32, emb.len()) };
        self.g.copy(hostb, 0, xb, 0, (emb.len() * 4) as u64);
        self.put_rope(pos, nb_run);
        for i in 0..nl {
            let pre = format!("layers.{i}.");
            if i == 0 {
                self.ew(x, x, x, res, nb_run * h, 6, 1, 1.0);
            } else {
                self.ew(hout, hout, hout, res, nb_run * h, 4, 1, 1.0);
            }
            self.rmsv(res, vv[&format!("{pre}input_layernorm.weight")], h, hn, nb_run * h, h, eps);
            let ain = if conv {
                self.dmm(&format!("{pre}attention_conv.kernel_projection.weight"), hn, proj, nb_run);
                self.g.barrier();
                self.dconv(hn, proj, vv[&format!("{pre}attention_conv.base_kernel")], hc, nb_run, 0);
                hc
            } else {
                hn
            };
            self.dmm(&format!("{pre}self_attn.q_proj.weight"), ain, q, nb_run);
            self.dmm(&format!("{pre}self_attn.k_proj.weight"), ain, k, nb_run);
            self.dmm(&format!("{pre}self_attn.v_proj.weight"), ain, v, nb_run);
            self.g.barrier();
            self.rmsv(q, vv[&format!("{pre}self_attn.q_norm.weight")], hd, qn, nb_run * nh * hd, hd, eps);
            self.rmsv(k, vv[&format!("{pre}self_attn.k_norm.weight")], hd, kn, nb_run * nkv * hd, hd, eps);
            self.drope(qn, qn, qn, qn, nh, pos, nb_run, false, nh * hd);
            self.drope(kn, v, rk[i], rv[i], nkv, pos, nb_run, true, nkv * hd);
            let split = self.dsplit;
            self.draft_attn([qn, rk[i], rv[i], att], pos, nb_run, [nh, nkv, hd, window], split);
            self.g.barrier();
            self.dmm(&format!("{pre}self_attn.o_proj.weight"), att, o, nb_run);
            self.g.barrier();
            if conv {
                self.dconv(o, proj, vv[&format!("{pre}attention_conv.base_kernel")], hc, nb_run, 1);
                self.ew(hc, hc, hc, res, nb_run * h, 4, 1, 1.0);
            } else {
                self.ew(o, o, o, res, nb_run * h, 4, 1, 1.0);
            }
            self.rmsv(res, vv[&format!("{pre}post_attention_layernorm.weight")], h, hn, nb_run * h, h, eps);
            let min = if conv {
                self.dmm(&format!("{pre}mlp_conv.kernel_projection.weight"), hn, proj, nb_run);
                self.g.barrier();
                self.dconv(hn, proj, vv[&format!("{pre}mlp_conv.base_kernel")], hc, nb_run, 0);
                hc
            } else {
                hn
            };
            self.dmm(&format!("{pre}mlp.gate_proj.weight"), min, gate, nb_run);
            self.dmm(&format!("{pre}mlp.up_proj.weight"), min, up, nb_run);
            self.g.barrier();
            let ffn = self.drafter.as_ref().unwrap().cfg.ff;
            self.ew(gate, up, up, act, nb_run * ffn, 3, 1, 1.0);
            if conv {
                self.dmm(&format!("{pre}mlp.down_proj.weight"), act, o, nb_run);
                self.g.barrier();
                self.dconv(o, proj, vv[&format!("{pre}mlp_conv.base_kernel")], hout, nb_run, 1);
            } else {
                self.dmm(&format!("{pre}mlp.down_proj.weight"), act, hout, nb_run);
                self.g.barrier();
            }
        }
        self.ew(hout, hout, hout, res, nb_run * h, 4, 1, 1.0);
        self.rmsv(res, vv["norm.weight"], h, hf, nb_run * h, h, eps);
        let head = GpuWeight { rows: dv, ..self.w["output.weight"] };
        gpu::mm(&mut self.g, &head, hf + (h * 4) as u64, logits, nb_run - 1, h);
        let rank = if sel { rank } else { 0 };
        if sel {
            self.dmm("candidate_selector.hidden_projection.weight", hf + (h * 4) as u64, hp, nb_run - 1);
        }
        self.g.barrier();
        self.g.copy(logits_b, 0, rbb, 0, ((nb_run - 1) * dv * 4) as u64);
        if sel {
            self.g.copy(hp_b, 0, rbb, ((nb_run - 1) * dv * 4) as u64, ((nb_run - 1) * rank * 4) as u64);
        }
        self.g.submit_wait()?;
        let lg = unsafe { std::slice::from_raw_parts(rbp as *const f32, (nb_run - 1) * dv) };
        let hpv = unsafe { std::slice::from_raw_parts((rbp as *const f32).add((nb_run - 1) * dv), (nb_run - 1) * rank) }.to_vec();
        let mut cands = Vec::with_capacity(nb_run - 1);
        for e in 0..nb_run - 1 {
            let row = &lg[e * dv..(e + 1) * dv];
            cands.push(crate::model::top_of(row, topk));
        }
        Ok((cands, hpv))
    }
}

static WARM_DONE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static WARM_TOTAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static WARM_GEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static WARM_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn warm_msg(done: usize, total: usize, finished: bool) -> crate::json::Json {
    crate::json::Json::obj().set("type", "warm_progress").set("done", done).set("total", total).set("finished", finished)
}

pub fn warm_report_at(done: usize) {
    WARM_DONE.fetch_max(done, std::sync::atomic::Ordering::Relaxed);
}

pub fn warm_report_begin(total: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    WARM_DONE.store(0, Relaxed);
    WARM_TOTAL.store(total, Relaxed);
    WARM_ON.store(true, Relaxed);
    let gen = WARM_GEN.fetch_add(1, Relaxed) + 1;
    std::thread::spawn(move || loop {
        if WARM_GEN.load(Relaxed) != gen {
            return;
        }
        let on = WARM_ON.load(Relaxed);
        crate::ipc::send(&warm_msg(WARM_DONE.load(Relaxed), WARM_TOTAL.load(Relaxed), !on));
        if !on {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1000));
    });
}

pub fn warm_report_end() {
    WARM_ON.store(false, std::sync::atomic::Ordering::Relaxed);
}

impl Drop for GpuModel {
    fn drop(&mut self) {
        self.warm_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

impl GpuModel {
    pub fn start_warm(&mut self, wait: bool) {
        self.start_warm_after(wait, 0, false);
    }

    pub fn start_warm_reported(&mut self) {
        self.start_warm_after(false, 0, true);
    }

    pub fn start_warm_after(&mut self, wait: bool, delay_secs: u64, report: bool) {
        if std::env::var("LMX_NOWARM").is_ok() {
            if report {
                warm_report_end();
            }
            return;
        }
        let cpu = Arc::clone(&self.cpu);
        let (nl, ne) = (cpu.cfg.n_layer, cpu.cfg.n_expert);
        let mut order: Vec<(f32, usize)> = (0..nl * ne).filter(|k| !self.slot_of.contains_key(k) && !self.dense[k / ne]).map(|k| (self.counts[k], k)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let order: Arc<Vec<usize>> = Arc::new(order.into_iter().map(|o| o.1).collect());
        if report {
            warm_report_begin(order.len());
        }
        self.warm_stop.store(false, std::sync::atomic::Ordering::Relaxed);
        let total = crate::os::memory_status().map(|m| m.total).unwrap_or(0);
        let reserve = if cfg!(target_os = "linux") { (total / 6).max(3 << 30) } else { (total / 4).max(4 << 30) };
        let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let workers = std::env::var("LMX_WARMT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
        let t0 = Instant::now();
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let (cpu, order, next, stop) = (Arc::clone(&cpu), Arc::clone(&order), Arc::clone(&next), Arc::clone(&self.warm_stop));
                std::thread::spawn(move || {
                    crate::os::background_priority();
                    let t0 = Instant::now();
                    while t0.elapsed().as_secs() < delay_secs {
                        if stop.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(250));
                    }
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= order.len() || stop.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        if i % 16 == 0 && crate::os::memory_status().map(|m| m.avail < reserve).unwrap_or(true) {
                            stop.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                        let k = order[i];
                        std::hint::black_box(crate::os::warm(&cpu.expert_bytes(k / ne, k % ne)));
                        if report {
                            WARM_DONE.fetch_max(i + 1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    if w == 0 {
                        let got = next.load(std::sync::atomic::Ordering::Relaxed).min(order.len());
                        if report {
                            WARM_DONE.store(got, std::sync::atomic::Ordering::Relaxed);
                            warm_report_end();
                        }
                        crate::ipc::log("info", format!("ram warm-up stopped at {} of {} experts after {:.1}s", got, order.len(), t0.elapsed().as_secs_f64()));
                    }
                })
            })
            .collect();
        if wait {
            for h in handles {
                let _ = h.join();
            }
            if std::env::var("LMX_WARMLOG").is_ok() {
                eprintln!("warmed {} experts in {:.1}s", next.load(std::sync::atomic::Ordering::Relaxed).min(order.len()), t0.elapsed().as_secs_f64());
            }
            self.warm_stop.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
}
#[cfg(test)]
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
