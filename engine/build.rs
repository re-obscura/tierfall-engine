use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

const IQ1: [&str; 8] = ["moe1_down", "moe1_dnx", "moe1_gu", "moe1_gux", "moe_down", "moe_gu", "moen_down", "moen_gu"];
const SPEC_GU: [u32; 6] = [4, 5, 6, 7, 8, 17];
const SPEC_DOWN: [u32; 5] = [4, 5, 6, 7, 8];

struct Job {
    src: PathBuf,
    dst: PathBuf,
    defs: Vec<String>,
}

fn mtime(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).ok()?.modified().ok()
}

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let shaders = manifest.join("shaders");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let glslang = std::env::var("TIERFALL_GLSLANG")
        .or_else(|_| std::env::var("LMX_GLSLANG"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let local = manifest.join("..").join("toolchain").join("glslang").join("bin").join("glslang");
            if local.is_file() {
                local
            } else if cfg!(windows) {
                PathBuf::from("glslang.exe")
            } else {
                PathBuf::from("glslang")
            }
        });
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=TIERFALL_GLSLANG");
    println!("cargo:rerun-if-env-changed=LMX_GLSLANG");
    let apple = std::env::var("CARGO_CFG_TARGET_OS").map(|v| v == "macos").unwrap_or(false);

    // Emit rerun-if-changed per header and find newest shared dependency mtime.
    let mut deps_mtime = mtime(&manifest.join("build.rs")).unwrap_or(SystemTime::UNIX_EPOCH);
    let mut headers: Vec<PathBuf> = std::fs::read_dir(&shaders)
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|e| e == "glsl").unwrap_or(false)).collect())
        .unwrap_or_default();
    headers.sort();
    for h in &headers {
        println!("cargo:rerun-if-changed={}", h.display());
        if let Some(m) = mtime(h) {
            deps_mtime = deps_mtime.max(m);
        }
    }

    let mut list = String::new();
    let mut iq1 = String::new();
    let mut spec = String::new();
    let mut kqv = String::new();
    let mut moe_dp4a = String::new();
    let mut jobs: Vec<Job> = Vec::new();

    let mut entries: Vec<PathBuf> = std::fs::read_dir(&shaders)
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|e| e == "comp").unwrap_or(false)).collect())
        .unwrap_or_default();
    entries.sort();

    for src in &entries {
        let stem = src.file_stem().unwrap().to_string_lossy().to_string();
        let own = shaders.join("apple").join(format!("{stem}.comp"));
        let active_src = if apple && own.exists() { own } else { src.clone() };
        println!("cargo:rerun-if-changed={}", active_src.display());

        // kqv_q5k and kqv_iq4xs are only used in parameterized LPR/NTOK variants below.
        // moen_*_dp4a require GL_EXT_integer_dot_product and are loaded conditionally inside `if g.dot8`.
        if stem == "kqv_q5k" || stem == "kqv_iq4xs" || stem == "moen_gu_dp4a" || stem == "moen_down_dp4a" {
            continue;
        }

        let dst = out.join(format!("{stem}.spv"));
        list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", stem.to_uppercase(), dst.display()));
        jobs.push(Job { src: active_src.clone(), dst, defs: Vec::new() });

        if IQ1.contains(&stem.as_str()) {
            let name = format!("iq1_{stem}");
            let dst = out.join(format!("{name}.spv"));
            list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", name.to_uppercase(), dst.display()));
            iq1.push_str(&format!("(\"{name}\", {}), ", name.to_uppercase()));
            jobs.push(Job { src: active_src, dst, defs: vec!["IQ1=1".to_string()] });
        }
    }

    let mut push_job = |name: String, src: PathBuf, defs: Vec<String>, target: Option<&mut String>| {
        let dst = out.join(format!("{name}.spv"));
        let cname = name.to_uppercase();
        list.push_str(&format!("pub const {cname}: &[u8] = include_bytes!(r\"{}\");\n", dst.display()));
        if let Some(t) = target {
            t.push_str(&format!("(\"{name}\", {cname}), "));
        }
        jobs.push(Job { src, dst, defs });
    };

    push_job("moen_down_k3".to_string(), shaders.join("moen_down.comp"), vec!["K3ONLY=1".to_string()], None);
    push_job("kvc_copy_t32".to_string(), shaders.join("kvc_copy_new.comp"), vec!["KVC_TPG=32u".to_string()], None);

    for base in ["kqv_q5k", "kqv_iq4xs"] {
        let src = shaders.join(format!("{base}.comp"));
        for lpr in [64u32, 128u32, 256u32] {
            for nt in 1u32..=8 {
                let name = format!("{base}_l{lpr}_n{nt}");
                push_job(name, src.clone(), vec![format!("LPR={lpr}u"), format!("NTOK={nt}u")], Some(&mut kqv));
            }
        }
    }

    for name in ["idx_blk", "idx_score", "idx_score2", "idx_score4", "idx_score8"] {
        let src = shaders.join(format!("{name}.comp"));
        push_job(format!("{name}_q8"), src.clone(), vec!["KBLK_Q8=1".to_string()], None);
        push_job(format!("{name}_soa"), src.clone(), vec!["KBLK_SOA=1".to_string()], None);
        push_job(format!("{name}_q8_soa"), src, vec!["KBLK_Q8=1".to_string(), "KBLK_SOA=1".to_string()], None);
    }

    for name in ["idx_score", "idx_score2", "idx_score4", "idx_score8"] {
        let src = shaders.join(format!("{name}.comp"));
        push_job(format!("{name}_q8dp"), src.clone(), vec!["KBLK_Q8=1".to_string(), "IDX_DP4A=1".to_string()], None);
        push_job(format!("{name}_q8dp_soa"), src, vec!["KBLK_Q8=1".to_string(), "IDX_DP4A=1".to_string(), "KBLK_SOA=1".to_string()], None);
    }

    push_job("idx_prep_dp".to_string(), shaders.join("idx_prep.comp"), vec!["IDX_DP4A=1".to_string()], None);

    for base in ["moen_gu_dp4a", "moen_down_dp4a"] {
        let src = shaders.join(format!("{base}.comp"));
        push_job(base.to_string(), src.clone(), Vec::new(), Some(&mut moe_dp4a));
        push_job(format!("{base}_m3"), src.clone(), vec!["MAXPC=3u".to_string(), "MAXPC_PP=3".to_string()], Some(&mut moe_dp4a));
        push_job(format!("{base}_m4"), src.clone(), vec!["MAXPC=4u".to_string()], Some(&mut moe_dp4a));
        push_job(format!("{base}_m5"), src, vec!["MAXPC=5u".to_string(), "MAXPC_PP=5".to_string()], Some(&mut moe_dp4a));
    }

    for (base, kinds) in [("moen_gu", &SPEC_GU[..]), ("moe_gu", &SPEC_GU[..]), ("moen_down", &SPEC_DOWN[..]), ("moe_down", &SPEC_DOWN[..])] {
        let own = shaders.join("apple").join(format!("{base}.comp"));
        let src = if apple && own.exists() { own } else { shaders.join(format!("{base}.comp")) };
        for &k in kinds {
            let name = format!("{base}_k{k}");
            let mut defs = vec![format!("KIND_FIXED={k}u")];
            if k == 17 {
                defs.push("IQ1=1".to_string());
            }
            push_job(name.clone(), src.clone(), defs.clone(), Some(&mut spec));
            if base == "moen_gu" || base == "moen_down" {
                let mut m4defs = defs.clone();
                m4defs.push("MAXPC=4u".to_string());
                push_job(format!("{name}_m4"), src.clone(), m4defs, Some(&mut spec));

                let mut m5defs = defs.clone();
                m5defs.push("MAXPC=5u".to_string());
                m5defs.push("MAXPC_PP=5".to_string());
                push_job(format!("{name}_m5"), src.clone(), m5defs, Some(&mut spec));

                if k == 8 {
                    push_job(format!("{name}_cb8"), src.clone(), vec!["KIND_FIXED=8u".to_string(), "CB8=1".to_string()], Some(&mut spec));
                    push_job(format!("{name}_cb8_m4"), src.clone(), vec!["KIND_FIXED=8u".to_string(), "CB8=1".to_string(), "MAXPC=4u".to_string()], Some(&mut spec));
                    push_job(format!("{name}_cb8_m5"), src.clone(), vec!["KIND_FIXED=8u".to_string(), "CB8=1".to_string(), "MAXPC=5u".to_string(), "MAXPC_PP=5".to_string()], Some(&mut spec));
                    let cbh = format!("{base}_k8_cbh");
                    push_job(cbh.clone(), src.clone(), vec!["KIND_FIXED=8u".to_string(), "CB8=1".to_string(), "CBH=1".to_string()], Some(&mut spec));
                    push_job(format!("{cbh}_m4"), src.clone(), vec!["KIND_FIXED=8u".to_string(), "CB8=1".to_string(), "CBH=1".to_string(), "MAXPC=4u".to_string()], Some(&mut spec));
                    push_job(format!("{cbh}_m5"), src.clone(), vec!["KIND_FIXED=8u".to_string(), "CB8=1".to_string(), "CBH=1".to_string(), "MAXPC=5u".to_string(), "MAXPC_PP=5".to_string()], Some(&mut spec));
                }
                if k != 8 && (base == "moen_gu" || k != 17) {
                    let mut cbdefs = defs.clone();
                    cbdefs.push("CBK=1".to_string());
                    push_job(format!("{name}_cb"), src.clone(), cbdefs.clone(), Some(&mut spec));

                    let mut cbm4defs = cbdefs.clone();
                    cbm4defs.push("MAXPC=4u".to_string());
                    push_job(format!("{name}_cb_m4"), src.clone(), cbm4defs, Some(&mut spec));

                    let mut cbm5defs = cbdefs;
                    cbm5defs.push("MAXPC=5u".to_string());
                    cbm5defs.push("MAXPC_PP=5".to_string());
                    push_job(format!("{name}_cb_m5"), src.clone(), cbm5defs, Some(&mut spec));
                }
            }
        }
    }

    // Parallel compilation with mtime skip cache.
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(jobs.len().max(1));
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= jobs.len() {
                    break;
                }
                let job = &jobs[idx];
                if let (Some(dm), Some(sm)) = (mtime(&job.dst), mtime(&job.src)) {
                    if dm >= sm && dm >= deps_mtime {
                        continue;
                    }
                }
                compile_job(&glslang, &shaders, job);
            });
        }
    });

    list.push_str(&format!("pub const KQV: &[(&str, &[u8])] = &[{kqv}];\n"));
    list.push_str(&format!("pub const MOE_DP4A: &[(&str, &[u8])] = &[{moe_dp4a}];\n"));
    list.push_str(&format!("pub const IQ1: &[(&str, &[u8])] = &[{iq1}];\n"));
    list.push_str(&format!("pub const SPEC: &[(&str, &[u8])] = &[{spec}];\n"));
    std::fs::write(out.join("shaders.rs"), list).unwrap();
}

fn compile_job(glslang: &Path, shaders: &Path, job: &Job) {
    let mut cmd = Command::new(glslang);
    cmd.args(["-V", "--target-env", "vulkan1.3", "-O"]);
    if job.src.parent() != Some(shaders) {
        cmd.arg(format!("-I{}", shaders.display()));
    }
    for d in &job.defs {
        cmd.arg(format!("-D{d}"));
    }
    match cmd.arg("-o").arg(&job.dst).arg(&job.src).status() {
        Ok(s) if s.success() => {}
        Ok(s) => panic!("shader compile failed ({s}) for {} [{:?}]", job.src.display(), job.defs),
        Err(e) => panic!("cannot run glslang at {}: {e}", glslang.display()),
    }
}
