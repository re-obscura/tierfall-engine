use std::path::{Path, PathBuf};
use std::process::Command;

const SHARED: [&str; 5] = ["mm", "moe1_gux", "moe1_dnx", "moen_gu", "moen_down"];
const IQ1: [&str; 8] = ["moe1_down", "moe1_dnx", "moe1_gu", "moe1_gux", "moe_down", "moe_gu", "moen_down", "moen_gu"];
const DEEP: [&str; 7] = ["e_dn", "e_gu", "pre8", "q8", "v4", "v4gu", "v8"];
const SPEC_GU: [u32; 6] = [4, 5, 6, 7, 8, 17];
const SPEC_DOWN: [u32; 5] = [4, 5, 6, 7, 8];

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let shaders = manifest.join("shaders");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let glslang = std::env::var("LMX_GLSLANG").map(PathBuf::from).unwrap_or_else(|_| manifest.join("..").join("toolchain").join("glslang-16.6.0").join("bin").join("glslang.exe"));
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=LMX_GLSLANG");
    let apple = std::env::var("CARGO_CFG_TARGET_OS").map(|v| v == "macos").unwrap_or(false);
    let mut list = String::new();
    let mut deep = String::new();
    let mut iq1 = String::new();
    let mut spec = String::new();
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&shaders).map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|e| e == "comp").unwrap_or(false)).collect()).unwrap_or_default();
    entries.sort();
    let mut add = |src: &Path, name: &str, with: &str, only: bool| {
        let dst = out.join(format!("{name}.spv"));
        let own = shaders.join("apple").join(format!("{}.comp", src.file_stem().unwrap().to_string_lossy()));
        let src = if apple && with != "DS" && own.exists() { own.as_path() } else { src };
        compile(&glslang, src, &shaders, &dst, with);
        list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", name.to_uppercase(), dst.display()));
        if with == "IQ1" {
            iq1.push_str(&format!("(\"{name}\", {}), ", name.to_uppercase()));
        }
        if only {
            deep.push_str(&format!("(\"{name}\", {}), ", name.to_uppercase()));
        }
    };
    for src in entries {
        let name = src.file_stem().unwrap().to_string_lossy().to_string();
        let only = name.starts_with("ds_") || name.starts_with("at_") || DEEP.contains(&name.as_str());
        add(&src, &name, "", only);
        if SHARED.contains(&name.as_str()) {
            add(&src, &format!("ds_{name}"), "DS", true);
        }
        if IQ1.contains(&name.as_str()) {
            add(&src, &format!("iq1_{name}"), "IQ1", false);
        }
    }
    {
        let dst = out.join("moen_down_k3.spv");
        let src = shaders.join("moen_down.comp");
        compile_defs(&glslang, &src, &shaders, &dst, &["K3ONLY"]);
        list.push_str(&format!("pub const MOEN_DOWN_K3: &[u8] = include_bytes!(r\"{}\");\n", dst.display()));
    }
    {
        // Alternate threads-per-task variant of the persistent kvc_copy shader.
        let dst = out.join("kvc_copy_t32.spv");
        let src = shaders.join("kvc_copy_new.comp");
        compile_defs(&glslang, &src, &shaders, &dst, &["KVC_TPG=32u"]);
        list.push_str(&format!("pub const KVC_COPY_T32: &[u8] = include_bytes!(r\"{}\");\n", dst.display()));
    }
    let mut kqv = String::new();
    for base in ["kqv_q5k", "kqv_iq4xs"] {
        for lpr in [64u32, 128u32, 256u32] {
            for nt in 1u32..=8 {
                let name = format!("{base}_l{lpr}_n{nt}");
                let dst = out.join(format!("{name}.spv"));
                let defs = [format!("LPR={lpr}u"), format!("NTOK={nt}u")];
                let drefs: Vec<&str> = defs.iter().map(|s| s.as_str()).collect();
                compile_defs(&glslang, &shaders.join(format!("{base}.comp")), &shaders, &dst, &drefs);
                list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", name.to_uppercase(), dst.display()));
                kqv.push_str(&format!("(\"{name}\", {}), ", name.to_uppercase()));
            }
        }
    }
    list.push_str(&format!("pub const KQV: &[(&str, &[u8])] = &[{kqv}];\n"));
    for name in ["idx_blk", "idx_score", "idx_score2", "idx_score4", "idx_score8"] {
        let dst = out.join(format!("{name}_q8.spv"));
        let src = shaders.join(format!("{name}.comp"));
        compile_defs(&glslang, &src, &shaders, &dst, &["KBLK_Q8=1"]);
        list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", format!("{name}_q8").to_uppercase(), dst.display()));
        // LMX_KBLK_SOA: SoA [word][nblk] transposed K-block variants (fp16 and q8).
        let dst = out.join(format!("{name}_soa.spv"));
        compile_defs(&glslang, &src, &shaders, &dst, &["KBLK_SOA=1"]);
        list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", format!("{name}_soa").to_uppercase(), dst.display()));
        let dst = out.join(format!("{name}_q8_soa.spv"));
        compile_defs(&glslang, &src, &shaders, &dst, &["KBLK_Q8=1", "KBLK_SOA=1"]);
        list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", format!("{name}_q8_soa").to_uppercase(), dst.display()));
    }
    for name in ["idx_score", "idx_score2", "idx_score4", "idx_score8"] {
        let dst = out.join(format!("{name}_q8dp.spv"));
        let src = shaders.join(format!("{name}.comp"));
        compile_defs(&glslang, &src, &shaders, &dst, &["KBLK_Q8=1", "IDX_DP4A=1"]);
        list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", format!("{name}_q8dp").to_uppercase(), dst.display()));
        let dst = out.join(format!("{name}_q8dp_soa.spv"));
        compile_defs(&glslang, &src, &shaders, &dst, &["KBLK_Q8=1", "IDX_DP4A=1", "KBLK_SOA=1"]);
        list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", format!("{name}_q8dp_soa").to_uppercase(), dst.display()));
    }
    {
        let dst = out.join("idx_prep_dp.spv");
        let src = shaders.join("idx_prep.comp");
        compile_defs(&glslang, &src, &shaders, &dst, &["IDX_DP4A=1"]);
        list.push_str(&format!("pub const IDX_PREP_DP: &[u8] = include_bytes!(r\"{}\");\n", dst.display()));
    }
    for (base, kinds) in [("moen_gu", &SPEC_GU[..]), ("moe_gu", &SPEC_GU[..]), ("moen_down", &SPEC_DOWN[..]), ("moe_down", &SPEC_DOWN[..])] {
        for &k in kinds {
            let name = format!("{base}_k{k}");
            let src = shaders.join(format!("{base}.comp"));
            let own = shaders.join("apple").join(format!("{base}.comp"));
            let src = if apple && own.exists() { own } else { src };
            let dst = out.join(format!("{name}.spv"));
            let mut defs = vec![format!("KIND_FIXED={k}u")];
            if k == 17 {
                defs.push("IQ1=1".to_string());
            }
            let drefs: Vec<&str> = defs.iter().map(|s| s.as_str()).collect();
            compile_defs(&glslang, &src, &shaders, &dst, &drefs);
            list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", name.to_uppercase(), dst.display()));
            spec.push_str(&format!("(\"{name}\", {}), ", name.to_uppercase()));
            if base == "moen_gu" || base == "moen_down" {
                let m4 = format!("{name}_m4");
                let dst = out.join(format!("{m4}.spv"));
                let mut m4defs = defs.clone();
                m4defs.push("MAXPC=4u".to_string());
                let m4refs: Vec<&str> = m4defs.iter().map(|s| s.as_str()).collect();
                compile_defs(&glslang, &src, &shaders, &dst, &m4refs);
                list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", m4.to_uppercase(), dst.display()));
                spec.push_str(&format!("(\"{m4}\", {}), ", m4.to_uppercase()));
                let m5 = format!("{name}_m5");
                let dst = out.join(format!("{m5}.spv"));
                let mut m5defs = defs.clone();
                m5defs.push("MAXPC=5u".to_string());
                m5defs.push("MAXPC_PP=5".to_string());
                let m5refs: Vec<&str> = m5defs.iter().map(|s| s.as_str()).collect();
                compile_defs(&glslang, &src, &shaders, &dst, &m5refs);
                list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", m5.to_uppercase(), dst.display()));
                spec.push_str(&format!("(\"{m5}\", {}), ", m5.to_uppercase()));
                if k == 8 {
                    let cb8 = format!("{name}_cb8");
                    let dst = out.join(format!("{cb8}.spv"));
                    let cb8defs = ["KIND_FIXED=8u", "CB8=1"];
                    compile_defs(&glslang, &src, &shaders, &dst, &cb8defs);
                    list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", cb8.to_uppercase(), dst.display()));
                    spec.push_str(&format!("(\"{cb8}\", {}), ", cb8.to_uppercase()));
                    let cb8m4 = format!("{cb8}_m4");
                    let dst = out.join(format!("{cb8m4}.spv"));
                    let cb8m4defs = ["KIND_FIXED=8u", "CB8=1", "MAXPC=4u"];
                    compile_defs(&glslang, &src, &shaders, &dst, &cb8m4defs);
                    list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", cb8m4.to_uppercase(), dst.display()));
                    spec.push_str(&format!("(\"{cb8m4}\", {}), ", cb8m4.to_uppercase()));
                    let cb8m5 = format!("{cb8}_m5");
                    let dst = out.join(format!("{cb8m5}.spv"));
                    let cb8m5defs = ["KIND_FIXED=8u", "CB8=1", "MAXPC=5u", "MAXPC_PP=5"];
                    compile_defs(&glslang, &src, &shaders, &dst, &cb8m5defs);
                    list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", cb8m5.to_uppercase(), dst.display()));
                    spec.push_str(&format!("(\"{cb8m5}\", {}), ", cb8m5.to_uppercase()));
                    let cbh = format!("{base}_k8_cbh");
                    let dst = out.join(format!("{cbh}.spv"));
                    let cbhdefs = ["KIND_FIXED=8u", "CB8=1", "CBH=1"];
                    compile_defs(&glslang, &src, &shaders, &dst, &cbhdefs);
                    list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", cbh.to_uppercase(), dst.display()));
                    spec.push_str(&format!("(\"{cbh}\", {}), ", cbh.to_uppercase()));
                    let cbhm4 = format!("{cbh}_m4");
                    let dst = out.join(format!("{cbhm4}.spv"));
                    let cbhm4defs = ["KIND_FIXED=8u", "CB8=1", "CBH=1", "MAXPC=4u"];
                    compile_defs(&glslang, &src, &shaders, &dst, &cbhm4defs);
                    list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", cbhm4.to_uppercase(), dst.display()));
                    spec.push_str(&format!("(\"{cbhm4}\", {}), ", cbhm4.to_uppercase()));
                    let cbhm5 = format!("{cbh}_m5");
                    let dst = out.join(format!("{cbhm5}.spv"));
                    let cbhm5defs = ["KIND_FIXED=8u", "CB8=1", "CBH=1", "MAXPC=5u", "MAXPC_PP=5"];
                    compile_defs(&glslang, &src, &shaders, &dst, &cbhm5defs);
                    list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", cbhm5.to_uppercase(), dst.display()));
                    spec.push_str(&format!("(\"{cbhm5}\", {}), ", cbhm5.to_uppercase()));
                }
                if k != 8 && (base == "moen_gu" || k != 17) {
                    let cb = format!("{name}_cb");
                    let dst = out.join(format!("{cb}.spv"));
                    let mut cbdefs = defs.clone();
                    cbdefs.push("CBK=1".to_string());
                    let cbrefs: Vec<&str> = cbdefs.iter().map(|s| s.as_str()).collect();
                    compile_defs(&glslang, &src, &shaders, &dst, &cbrefs);
                    list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", cb.to_uppercase(), dst.display()));
                    spec.push_str(&format!("(\"{cb}\", {}), ", cb.to_uppercase()));
                    let cbm4 = format!("{cb}_m4");
                    let dst = out.join(format!("{cbm4}.spv"));
                    let mut cbm4defs = cbdefs.clone();
                    cbm4defs.push("MAXPC=4u".to_string());
                    let cbm4refs: Vec<&str> = cbm4defs.iter().map(|s| s.as_str()).collect();
                    compile_defs(&glslang, &src, &shaders, &dst, &cbm4refs);
                    list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", cbm4.to_uppercase(), dst.display()));
                    spec.push_str(&format!("(\"{cbm4}\", {}), ", cbm4.to_uppercase()));
                    let cbm5 = format!("{cb}_m5");
                    let dst = out.join(format!("{cbm5}.spv"));
                    let mut cbm5defs = cbdefs;
                    cbm5defs.push("MAXPC=5u".to_string());
                    cbm5defs.push("MAXPC_PP=5".to_string());
                    let cbm5refs: Vec<&str> = cbm5defs.iter().map(|s| s.as_str()).collect();
                    compile_defs(&glslang, &src, &shaders, &dst, &cbm5refs);
                    list.push_str(&format!("pub const {}: &[u8] = include_bytes!(r\"{}\");\n", cbm5.to_uppercase(), dst.display()));
                    spec.push_str(&format!("(\"{cbm5}\", {}), ", cbm5.to_uppercase()));
                }
            }
        }
    }
    list.push_str(&format!("pub const DEEP: &[(&str, &[u8])] = &[{deep}];\n"));
    list.push_str(&format!("pub const IQ1: &[(&str, &[u8])] = &[{iq1}];\n"));
    list.push_str(&format!("pub const SPEC: &[(&str, &[u8])] = &[{spec}];\n"));
    std::fs::write(out.join("shaders.rs"), list).unwrap();
}

fn compile(glslang: &Path, src: &Path, shaders: &Path, dst: &Path, with: &str) {
    let mut cmd = Command::new(glslang);
    cmd.args(["-V", "--target-env", "vulkan1.3", "-O"]);
    if !with.is_empty() {
        cmd.arg(format!("-D{with}=1"));
    }
    if src.parent() != Some(shaders) {
        cmd.arg(format!("-I{}", shaders.display()));
    }
    match cmd.arg("-o").arg(dst).arg(src).status() {
        Ok(s) if s.success() => {}
        Ok(s) => panic!("shader compile failed ({s}) for {}", src.display()),
        Err(e) => panic!("cannot run glslang at {}: {e}", glslang.display()),
    }
}

fn compile_defs(glslang: &Path, src: &Path, shaders: &Path, dst: &Path, defs: &[&str]) {
    let mut cmd = Command::new(glslang);
    cmd.args(["-V", "--target-env", "vulkan1.3", "-O"]);
    if src.parent() != Some(shaders) {
        cmd.arg(format!("-I{}", shaders.display()));
    }
    for d in defs {
        if d.contains('=') {
            cmd.arg(format!("-D{d}"));
        } else {
            cmd.arg(format!("-D{d}=1"));
        }
    }
    match cmd.arg("-o").arg(dst).arg(src).status() {
        Ok(s) if s.success() => {}
        Ok(s) => panic!("shader compile failed ({s}) for {} [{defs:?}]", src.display()),
        Err(e) => panic!("cannot run glslang at {}: {e}", glslang.display()),
    }
}
