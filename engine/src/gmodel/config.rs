use super::*;

pub(super) fn df_ck_parse(v: Option<&str>) -> usize {
    v.and_then(|s| s.parse::<usize>().ok()).filter(|&n| (1..=DF_CK_DEFAULT).contains(&n)).unwrap_or(DF_CK_DEFAULT)
}
pub(super) fn df_ck_from_env() -> usize {
    df_ck_parse(std::env::var("LMX_DFCK").ok().as_deref())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DnbMode {
    Off,
    Auto,
    Fixed(usize),
}
impl DnbMode {
    pub(super) fn nb_run(self, block: usize, df_ck: usize) -> usize {
        match self {
            DnbMode::Off => block,
            DnbMode::Auto => block.min(df_ck + 1).max(2),
            DnbMode::Fixed(n) => block.min(n).max(2),
        }
    }
}
pub(super) fn dnb_parse(v: Option<&str>) -> DnbMode {
    match v.map(str::trim) {
        None | Some("") | Some("0") | Some("off") => DnbMode::Off,
        Some("auto") | Some("1") => DnbMode::Auto,
        Some(s) => match s.parse::<usize>() {
            Ok(n) if n >= 2 => DnbMode::Fixed(n),
            _ => DnbMode::Off,
        },
    }
}
pub(super) fn dnb_from_env() -> DnbMode {
    dnb_parse(std::env::var("LMX_DNB").ok().as_deref())
}

pub(super) const ZS_DOOM: usize = 66;
/// Zero-stall CPU experts are strictly opt-in: only an explicit `LMX_NOZS=0`
/// (or `false`/`off`) enables the path; unset or `1` keeps the synchronous path.
pub(super) fn zs_requested() -> bool {
    matches!(std::env::var("LMX_NOZS").map(|v| v.trim().to_ascii_lowercase()), Ok(v) if matches!(v.as_str(), "0" | "false" | "off"))
}

pub(super) fn zs_cool() -> usize {
    pub(super) static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("LMX_ZS_COOL").ok().and_then(|v| v.parse().ok()).unwrap_or(8).min(64))
}

pub(super) static DBG_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static DBG_ITEMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static DBG_PAIRS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static DBG_ONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static DBG_B: [std::sync::atomic::AtomicU64; 8] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
pub(super) static DBG_BP: [std::sync::atomic::AtomicU64; 8] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

unsafe impl Send for GpuModel {}
unsafe impl Sync for GpuModel {}

pub(super) fn groups(n: usize, per: usize) -> u32 {
    n.div_ceil(per) as u32
}

/// Words per (token, kv head) row of the paged KV cache, mirroring kvpage.glsl.
pub(super) fn kv_words_h(hd: usize, q8: bool) -> usize {
    if q8 { hd / 4 + hd / 64 } else { hd / 2 }
}

/// Words per indexer K block: fp16 pairs, or q8_0-style int8 + one f32 scale per 32 dims.
pub(super) fn kblk_words_h(ihd: usize, q8: bool) -> usize {
    if q8 { ihd / 4 + ihd / 32 } else { ihd / 2 }
}

/// Cache capacity LMX_KVC_BLOCKS: power of two >= 1024, default 8192.
pub(super) fn kvc_blocks_spec(v: Option<&str>) -> usize {
    v.and_then(|s| s.parse::<usize>().ok()).filter(|p| *p >= 1024 && p.is_power_of_two()).unwrap_or(8192)
}

// kvc_meta.lru holds one u32 timestamp per way. kvc_lookup.comp starts
// best_lru = 0xFFFFFFFF (PENDING) and evicts only when `lr < best_lru`, so
// 0xFFFFFFFF means "infinite recency" and a written step must stay below it.
// Low bits encode the (layer id, sub-chunk index) ordinal: without them, every
// layer of a forward batch shared one kvc_step, phase 1's `lr < best_lru` saw
// ties and fell back to lowest-way eviction across the attention layers. High
// bits hold the batch epoch, preserving recency order across batches.
pub(super) const KVC_LRU_ORD_BITS: u32 = 16;
pub(super) const KVC_LRU_SUB_BITS: u32 = 6; // 2*NB / ZT = 64 sub-chunks per layer
pub(super) const KVC_LRU_EPOCH_MAX: u32 = (u32::MAX >> KVC_LRU_ORD_BITS) - 1; // 0xFFFE

/// Monotonic LRU timestamp for one kvc_lookup call (all three phases).
/// Earlier layers/sub-chunks in a batch get smaller values, so a way touched
/// earlier in the pass is evicted before one touched later.
pub(super) fn kvc_step_for(kvc_step: u32, lid: u32, sub: u32) -> u32 {
    let ord = (lid << KVC_LRU_SUB_BITS) | sub;
    debug_assert!((1..=KVC_LRU_EPOCH_MAX).contains(&kvc_step));
    debug_assert!(sub < (1 << KVC_LRU_SUB_BITS) && ord <= (u32::MAX >> KVC_LRU_ORD_BITS));
    (kvc_step << KVC_LRU_ORD_BITS) | ord
}

/// Advance the per-batch epoch; signals when stored lru must be zeroed before
/// restarting at epoch 1, so packed timestamps never wrap back below old ones.
pub(super) fn kvc_step_next(kvc_step: u32) -> (u32, bool) {
    if kvc_step >= KVC_LRU_EPOCH_MAX { (1, true) } else { (kvc_step + 1, false) }
}

pub(super) static KVC_COPY_CFG: std::sync::OnceLock<(bool, u32, u32)> = std::sync::OnceLock::new();

/// kvc_copy dispatch tuning: LMX_KVC_OLD=1 restores the original 512-WG shader;
/// LMX_KVC_WGS sets the persistent grid (default 128); LMX_KVC_TPG picks 32 or 64
/// threads per task (default 64, 4 tasks per 256-thread workgroup).
pub(super) fn kvc_copy_cfg() -> (bool, u32, u32) {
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

pub(super) static KBLK_Q8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// LMX_KBLK_Q8: default off (0/false/off/unset = old fp16 K blocks).
pub(super) fn kblk_q8_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

pub(super) fn kblk_q8_on() -> bool {
    *KBLK_Q8.get_or_init(|| kblk_q8_parse(std::env::var("LMX_KBLK_Q8").ok().as_deref()))
}

pub(super) static KBLK_SOA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// LMX_KBLK_SOA: transpose indexer K blocks to SoA [word][nblk], default off.
pub(super) fn kblk_soa_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

pub(super) fn kblk_soa_on() -> bool {
    *KBLK_SOA.get_or_init(|| kblk_soa_parse(std::env::var("LMX_KBLK_SOA").ok().as_deref()))
}

pub(super) static EXPEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

pub(super) fn expec_parse(v: Option<&str>) -> bool {
    !matches!(v.unwrap_or_default().to_ascii_lowercase().as_str(), "0" | "false" | "off")
}

pub(super) fn expec_on() -> bool {
    *EXPEC.get_or_init(|| expec_parse(std::env::var("LMX_EXPEC").ok().as_deref()))
}

pub(super) static M4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

pub(super) fn m4_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

pub(super) fn m4_on() -> bool {
    *M4.get_or_init(|| m4_parse(std::env::var("LMX_MOE_M4").ok().as_deref()))
}

pub(super) static M5: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

pub(super) fn m5_parse(v: Option<&str>) -> bool {
    !matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "0" | "false" | "off")
}

pub(super) fn m5_on() -> bool {
    *M5.get_or_init(|| m5_parse(std::env::var("LMX_MOE_M5").ok().as_deref()))
}

pub(super) static CB8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

pub(super) fn cb8_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

pub fn moe_cb8() -> bool {
    *CB8.get_or_init(|| cb8_parse(std::env::var("LMX_MOE_CB8").ok().as_deref()))
}

pub(super) static CBK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

pub(super) fn cbk_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

pub fn moe_cbk() -> bool {
    *CBK.get_or_init(|| cbk_parse(std::env::var("LMX_MOE_CBK").ok().as_deref()))
}

pub(super) static LCNU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// LMX_LCNU: default off (0/false/off/unset = old counts/MiB residency).
pub(super) fn lcnu_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

pub(super) fn lcnu_on() -> bool {
    *LCNU.get_or_init(|| lcnu_parse(std::env::var("LMX_LCNU").ok().as_deref()))
}

pub(super) fn lcnu_scale_parse(v: Option<&str>) -> f32 {
    v.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(64.0)
}

pub(super) static LCNU_SCALE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();

pub(super) fn lcnu_scale() -> f32 {
    *LCNU_SCALE.get_or_init(|| lcnu_scale_parse(std::env::var("LMX_LCNU_SCALE").ok().as_deref()))
}

/// LMX_DECAY: per-token decay of residency counts, clamped to 0.9..=1.0 (default 0.995).
pub(super) fn decay_parse(v: Option<&str>) -> f32 {
    v.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.9, 1.0))
        .unwrap_or(0.995)
}

pub(super) static DECAY: std::sync::OnceLock<f32> = std::sync::OnceLock::new();

pub(super) fn decay_value() -> f32 {
    *DECAY.get_or_init(|| decay_parse(std::env::var("LMX_DECAY").ok().as_deref()))
}

pub(super) static NESTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// LMX_NESTED: default off (0/false/off/unset = exact slot classes only).
pub(super) fn nested_parse(v: Option<&str>) -> bool {
    matches!(v.unwrap_or_default().trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

pub(super) fn nested_on() -> bool {
    *NESTED.get_or_init(|| nested_parse(std::env::var("LMX_NESTED").ok().as_deref()))
}

pub(super) static ZS_BATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// LMX_ZS_BATCH: default off; any set value except 0/false/off (case-insensitive) enables it.
pub(super) fn zs_force_batch() -> bool {
    *ZS_BATCH.get_or_init(|| matches!(std::env::var("LMX_ZS_BATCH").ok().as_deref().map(str::trim).map(str::to_ascii_lowercase).as_deref(), Some(v) if !matches!(v, "0" | "false" | "off")))
}

pub(super) const CBK_PIPES: &[(u32, &str, &str, &str, &str)] = &[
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

pub(super) fn cb8_pipe(name: &'static str, kind: u32, n: usize, m4: bool, m5: bool) -> &'static str {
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

pub(super) fn cbk_pipe(name: &'static str, kind: u32, n: usize, m4: bool, m5: bool) -> &'static str {
    if n > 8 {
        return "";
    }
    CBK_PIPES
        .iter()
        .find(|&&(k, nm, _, _, _)| k == kind && nm == name)
        .map(|&(_, _, cb, cbm4, cbm5)| if m4 && n <= 4 { cbm4 } else if m5 && n == 5 { cbm5 } else { cb })
        .unwrap_or("")
}

pub fn dp4a_pipe(name: &'static str, kind: u32, n: usize) -> &'static str {
    if kind != 8u32 || n > 8 {
        return "";
    }
    match (name, m4_on() && n <= 4, m5_on() && n == 5) {
        ("moen_gu", true, _) => "moen_gu_dp4a_m4",
        ("moen_gu", false, true) => "moen_gu_dp4a_m5",
        ("moen_gu", false, false) => "moen_gu_dp4a",
        ("moen_down", true, _) => "moen_down_dp4a_m4",
        ("moen_down", false, true) => "moen_down_dp4a_m5",
        ("moen_down", false, false) => "moen_down_dp4a",
        _ => "",
    }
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
