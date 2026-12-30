// Centralized configuration, environment parsing, hot-loop flag caching,
// and named runtime profiles for Tierfall Engine.
//
// Resolution precedence: CLI flags > explicit LMX_* env var > --profile preset > default.

use std::sync::OnceLock;

/// Parse a boolean env var strictly (accepts 1/true/on/yes and 0/false/off/no).
/// Empty string returns `true` for legacy flag parity.
pub fn env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "true" | "on" | "yes" => true,
            "0" | "false" | "off" | "no" => false,
            _ => default,
        },
        Err(_) => default,
    }
}

/// Read an env var with optional legacy alias.
#[allow(dead_code)]
pub fn env_bool_alias(primary: &str, legacy_inverted: &str, default: bool) -> bool {
    if std::env::var_os(primary).is_some() {
        return env_bool(primary, default);
    }
    if std::env::var_os(legacy_inverted).is_some() {
        return !env_bool(legacy_inverted, !default);
    }
    default
}

pub fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(default)
}

#[allow(dead_code)]
pub fn env_f32(name: &str, default: f32, lo: f32, hi: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(default).clamp(lo, hi)
}

/// Set an env var only if it is not already explicitly provided by the user.
fn set_default(name: &str, value: &str) {
    if std::env::var_os(name).is_none() {
        unsafe { std::env::set_var(name, value) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Safe512k,
    Fast256k,
    Zs256k,
}

impl Profile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "512k" | "safe" | "default" => Ok(Profile::Safe512k),
            "256k" | "fast" => Ok(Profile::Fast256k),
            "256k-zs" | "zs" | "zs256k" => Ok(Profile::Zs256k),
            other => Err(format!("unknown profile '{other}' (expected: 512k | 256k | 256k-zs)")),
        }
    }

    #[allow(dead_code)]
    pub fn default_context(self) -> usize {
        match self {
            Profile::Safe512k => 524_288,
            Profile::Fast256k | Profile::Zs256k => 262_144,
        }
    }

    /// Apply preset defaults into the process environment for any variable that
    /// is not already explicitly set. Must be called single-threaded at startup
    /// before any worker threads or `OnceLock` accessors run.
    pub fn apply_env_defaults(self) {
        // Common production baseline (matches scripts/run-api.sh).
        set_default("LMX_KV_HOST", "1");
        set_default("LMX_STREAM", "0");
        set_default("LMX_DFCK", "4");
        set_default("LMX_ATTN_BATCH", "1");
        set_default("LMX_KBLK_Q8", "1");
        set_default("LMX_MOE_M4", "1");
        set_default("LMX_MOE_CB8", "1");
        set_default("LMX_MOE_CBK", "1");
        set_default("LMX_DNB", "auto");
        set_default("LMX_KQ_NATIVE", "1");
        set_default("LMX_KQ5_NATIVE", "1");

        match self {
            Profile::Safe512k => {
                set_default("LMX_IDX_CTX", "524288");
                set_default("LMX_MARGIN_MB", "200");
                set_default("LMX_KVC_BLOCKS", "32768");
                set_default("LMX_NOZS", "1");
            }
            Profile::Fast256k => {
                set_default("LMX_IDX_CTX", "262144");
                set_default("LMX_MARGIN_MB", "160");
                set_default("LMX_KVC_BLOCKS", "16384");
                set_default("LMX_PREFILL_SWAPS", "0.5");
                set_default("LMX_TOPK_COMPACT", "1");
                set_default("LMX_KBLK_SOA", "1");
                set_default("LMX_MTP_API", "1");
                set_default("LMX_MTP_N", "2");
                set_default("LMX_NOTURBO", "1");
                set_default("LMX_NOZS", "1");
            }
            Profile::Zs256k => {
                set_default("LMX_IDX_CTX", "262144");
                set_default("LMX_MARGIN_MB", "120");
                set_default("LMX_KVC_BLOCKS", "16384");
                set_default("LMX_PREFILL_SWAPS", "0.5");
                set_default("LMX_TOPK_COMPACT", "1");
                set_default("LMX_KBLK_SOA", "1");
                set_default("LMX_MTP_API", "1");
                set_default("LMX_MTP_N", "2");
                set_default("LMX_NOTURBO", "1");
                set_default("LMX_LCNU", "0");
                set_default("LMX_NOZS", "0");
                set_default("LMX_ZS_BAR", "1");
                set_default("LMX_ZS_NOGUARD", "1");
                set_default("LMX_IDX_DP4A", "1");
                set_default("LMX_MOE_DP4A", "1");
                set_default("LMX_LATE_SHARE", "0.2");
                set_default("LMX_ZS_BATCH", "1");
                set_default("LMX_DECAY", "0.98");
            }
        }
    }
}

// ---------- Cached hot-loop flag accessors ----------

pub fn no_q8c() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_NOQ8C", false))
}

#[allow(dead_code)]
pub fn zs_extra_barrier() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        if std::env::var_os("LMX_ZS_EXTRA_BARRIER").is_some() {
            env_bool("LMX_ZS_EXTRA_BARRIER", false)
        } else {
            env_bool("LMX_ZSBAR", false)
        }
    })
}

#[allow(dead_code)]
pub fn zs_zsm() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ZS_ZSM", true))
}

#[allow(dead_code)]
pub fn zs_debug() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ZS_DEBUG", false))
}

#[allow(dead_code)]
pub fn attn_batch() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ATTN_BATCH", false))
}

#[allow(dead_code)]
pub fn attn_fast() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ATTN_FAST", false))
}

#[allow(dead_code)]
pub fn mtp_batch_eh() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_MTP_BATCH_EH", true))
}

#[allow(dead_code)]
pub fn mtp_hfirst() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_MTP_HFIRST", false))
}

#[allow(dead_code)]
pub fn old_attn() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_OLDATTN", false))
}

#[allow(dead_code)]
pub fn no_zsn() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_NOZSN", false))
}

#[allow(dead_code)]
pub fn no_defer() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_NODEFER", false))
}

#[allow(dead_code)]
pub fn no_pipe() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_NOPIPE", false))
}

#[allow(dead_code)]
pub fn dot8() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_DOT8", false))
}

#[allow(dead_code)]
pub fn verify_argmax() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_VERIFY_ARGMAX", true))
}

#[allow(dead_code)]
pub fn mtp_n() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| env_usize("LMX_MTP_N", 2).clamp(1, 7))
}

#[allow(dead_code)]
pub fn moe_stats() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_MOE_STATS", false))
}

#[allow(dead_code)]
pub fn zs_noguard() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_ZS_NOGUARD", false))
}

#[allow(dead_code)]
pub fn mtp_slots() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| env_usize("LMX_MTP_SLOTS", 0))
}

#[allow(dead_code)]
pub fn moe_dp4a() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LMX_MOE_DP4A", false))
}

#[cfg(test)]
mod tests {
    use super::Profile;

    #[test]
    fn profile_parse_accepts_aliases() {
        assert_eq!(Profile::parse("512k").unwrap(), Profile::Safe512k);
        assert_eq!(Profile::parse("safe").unwrap(), Profile::Safe512k);
        assert_eq!(Profile::parse("256k").unwrap(), Profile::Fast256k);
        assert_eq!(Profile::parse("256k-zs").unwrap(), Profile::Zs256k);
        assert_eq!(Profile::parse("zs").unwrap(), Profile::Zs256k);
        assert!(Profile::parse("nope").is_err());
    }
}
