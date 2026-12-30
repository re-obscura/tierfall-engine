use crate::hw::gpu::Vk;
use ash::vk;
use std::collections::HashMap;

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

pub struct Buf {
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub addr: u64,
    pub ptr: *mut u8,
}

#[derive(Clone, Copy, PartialEq)]
enum Mem {
    Device,
    Upload,
    Readback,
    Mailbox,
    Post,
}

const ARENA_CHUNK: u64 = 64 << 20;
const STAGING: u64 = 64 << 20;
const RELAYS: u32 = 256;
const SHIPS: u32 = 64;
pub const MANY: usize = 6;

pub struct Gpu {
    pub dev: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    alt: (vk::CommandBuffer, vk::Fence, bool),
    slot: usize,
    mem: vk::PhysicalDeviceMemoryProperties,
    layout: vk::PipelineLayout,
    pipes: HashMap<&'static str, vk::Pipeline>,
    forms: HashMap<(&'static str, u32, u32), vk::Pipeline>,
    staging: Option<Buf>,
    owned: Vec<Buf>,
    arena: Vec<(u64, u64, u64)>,
    pub name: String,
    pub vram_used: u64,
    pub chunk: u64,
    held: Option<Buf>,
    recording: bool,
    pending: bool,
    stage_used: u64,
    pub t_submit: f64,
    pub t_fence: f64,
    sync_all: bool,
    pub coherent_amd: bool,
    pub dot8: bool,
    prof: Option<Prof>,
    pub mm_part: u64,
    pub mvi_q: u64,
    pub mvi_d: u64,
    pub mvi_s: u64,
    pub mvi_next: u64,
    mm8_q: u64,
    mm8_d: u64,
    mm8_q2: u64,
    mm8_d2: u64,
    mm8_cap: usize,
    mm8_s: u64,
    mm8_s_cap: usize,
    mm8_s_valid: bool,
    mvi_cache: Option<(u64, usize, usize, usize, u64, u64, u64)>,
    mm8_cache: Option<(u64, usize, usize, usize)>,
    tag: Option<&'static str>,
    wave: u32,
    porter: Option<Porter>,
    relay: Option<Relay>,
    share: Vec<u32>,
    _vkc: Vk,
}

struct Relay {
    told: vk::Semaphore,
    heard: vk::Semaphore,
    ring: Vec<vk::CommandBuffer>,
    turn: usize,
    count: u64,
    hold: u64,
}

struct Porter {
    queue: vk::Queue,
    pool: vk::CommandPool,
    ships: Vec<(vk::CommandBuffer, vk::Fence, bool)>,
    turn: usize,
}

struct Prof {
    pool: vk::QueryPool,
    cap: u32,
    period_ns: f64,
    names: Vec<&'static str>,
    totals: HashMap<&'static str, (f64, u64)>,
}

pub const PUSH_MAX: usize = 128;

pub struct Push {
    buf: [u8; PUSH_MAX],
    len: usize,
}

impl Default for Push {
    fn default() -> Push {
        Push::new()
    }
}

impl Push {
    pub fn new() -> Push {
        Push { buf: [0u8; PUSH_MAX], len: 0 }
    }
    #[inline]
    fn put(&mut self, b: &[u8]) {
        let n = self.len + b.len();
        assert!(n <= PUSH_MAX, "push constants exceed {PUSH_MAX} bytes");
        self.buf[self.len..n].copy_from_slice(b);
        self.len = n;
    }
    pub fn addr(mut self, a: u64) -> Push {
        while self.len % 8 != 0 {
            self.buf[self.len] = 0;
            self.len += 1;
        }
        self.put(&a.to_le_bytes());
        self
    }
    pub fn u32(mut self, v: u32) -> Push {
        self.put(&v.to_le_bytes());
        self
    }
    pub fn f32(mut self, v: f32) -> Push {
        self.put(&v.to_le_bytes());
        self
    }
    pub fn bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

fn find_type(mem: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags, avoid: vk::MemoryPropertyFlags) -> Option<u32> {
    let pick = |avoid: vk::MemoryPropertyFlags| {
        (0..mem.memory_type_count).find(|&i| {
            let f = mem.memory_types[i as usize].property_flags;
            bits & (1 << i) != 0 && f.contains(want) && !f.intersects(avoid)
        })
    };
    pick(avoid).or_else(|| pick(vk::MemoryPropertyFlags::empty()))
}

impl Gpu {
    pub fn new(index: usize) -> Result<Gpu, String> {
        Gpu::open(index, false)
    }

    pub fn open(index: usize, deep: bool) -> Result<Gpu, String> {
        let vkc = Vk::new()?;
        let pd = *vkc.devices().get(index).ok_or("no such GPU")?;
        let inst = &vkc.instance;
        let props = unsafe { inst.get_physical_device_properties(pd) };
        let name = props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let fams = unsafe { inst.get_physical_device_queue_family_properties(pd) };
        let qfam = fams
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| fams.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE)))
            .ok_or("no compute queue")? as u32;
        let prio = [1.0f32];
        let tfam = fams
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::TRANSFER) && !f.queue_flags.intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
            .map(|i| i as u32)
            .filter(|_| deep);
        let qci: Vec<vk::DeviceQueueCreateInfo> = std::iter::once(qfam).chain(tfam).map(|f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio)).collect();
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let core = vk::PhysicalDeviceFeatures::default();
        let exts = unsafe { inst.enumerate_device_extension_properties(pd) }.unwrap_or_default();
        let has_ext = |n: &std::ffi::CStr| exts.iter().any(|e| e.extension_name_as_c_str().map(|c| c == n).unwrap_or(false));
        let coherent_amd = has_ext(vk::AMD_DEVICE_COHERENT_MEMORY_NAME);
        let mut fcoh = vk::PhysicalDeviceCoherentMemoryFeaturesAMD::default().device_coherent_memory(true);
        let (dot8, sizes, loose) = {
            let mut q12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut q13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut qf = vk::PhysicalDeviceFeatures2::default().push_next(&mut q12).push_next(&mut q13);
            unsafe { inst.get_physical_device_features2(pd, &mut qf) };
            let _ = qf;
            let new = props.api_version >= vk::make_api_version(0, 1, 3, 0);
            (
                new && q13.shader_integer_dot_product == vk::TRUE && !cfg!(target_os = "macos") && std::env::var("LMX_NODOT8").is_err(),
                new && q13.subgroup_size_control == vk::TRUE && q13.compute_full_subgroups == vk::TRUE,
                q12.subgroup_broadcast_dynamic_id == vk::TRUE,
            )
        };
        if deep && !dot8 {
            return Err("DeepSeek needs a newer graphics driver with Vulkan 1.3. Update the driver of your graphics card, then try again.".into());
        }
        let wave = if deep && sizes && loose {
            let mut q = vk::PhysicalDeviceVulkan13Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut q);
            unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
            let _ = p2;
            let fits = q.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE) && q.min_subgroup_size <= 64 && q.max_subgroup_size >= 32;
            if fits { q.max_subgroup_size.min(64).max(q.min_subgroup_size) } else { 0 }
        } else {
            0
        };
        f12 = f12.subgroup_broadcast_dynamic_id(wave > 0);
        let relays = cfg!(target_os = "macos") && !deep;
        if relays {
            f12 = f12.timeline_semaphore(true);
        }
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().shader_integer_dot_product(true).subgroup_size_control(wave > 0).compute_full_subgroups(wave > 0);
        let mut f2 = vk::PhysicalDeviceFeatures2::default().features(core).push_next(&mut f11).push_next(&mut f12);
        if dot8 {
            f2 = f2.push_next(&mut f13);
        }
        if coherent_amd {
            f2 = f2.push_next(&mut fcoh);
        }
        let mut ext_names = Vec::new();
        if coherent_amd {
            ext_names.push(vk::AMD_DEVICE_COHERENT_MEMORY_NAME.as_ptr());
        }
        if has_ext(c"VK_KHR_portability_subset") {
            ext_names.push(c"VK_KHR_portability_subset".as_ptr());
        }
        let mut dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).push_next(&mut f2);
        if !ext_names.is_empty() {
            dci = dci.enabled_extension_names(&ext_names);
        }
        let dev = unsafe { inst.create_device(pd, &dci, None) }.map_err(|e| format!("vkCreateDevice: {e}"))?;
        let queue = unsafe { dev.get_device_queue(qfam, 0) };
        let mem = unsafe { inst.get_physical_device_memory_properties(pd) };
        let pool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qfam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }.map_err(|e| e.to_string())?;
        let cbs = unsafe { dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(2)) }.map_err(|e| e.to_string())?;
        let cmd = cbs[0];
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| e.to_string())?;
        let fence2 = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| e.to_string())?;
        let alt = (cbs[1], fence2, false);
        let porter = match tfam {
            Some(f) => unsafe {
                let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(f).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| e.to_string())?;
                let cmds = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(SHIPS)).map_err(|e| e.to_string())?;
                let mut ships = Vec::new();
                for c in cmds {
                    ships.push((c, dev.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?, false));
                }
                Some(Porter { queue: dev.get_device_queue(f, 0), pool, ships, turn: 0 })
            },
            None => None,
        };
        let relay = if relays {
            let line = || {
                let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
                unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) }.map_err(|e| e.to_string())
            };
            let ring = unsafe { dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(RELAYS)) }.map_err(|e| e.to_string())?;
            Some(Relay { told: line()?, heard: line()?, ring, turn: 0, count: 0, hold: 0 })
        } else {
            None
        };
        let share = std::iter::once(qfam).chain(tfam).collect();
        let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 128 }];
        let layout = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None) }.map_err(|e| e.to_string())?;
        let mut g = Gpu { dev, queue, pool, cmd, fence, alt, slot: 0, mem, layout, pipes: HashMap::new(), forms: HashMap::new(), staging: None, owned: Vec::new(), arena: Vec::new(), name, vram_used: 0, chunk: ARENA_CHUNK, held: None, recording: false, pending: false, stage_used: 0, t_submit: 0.0, t_fence: 0.0, sync_all: std::env::var("LMX_SYNC").is_ok(), coherent_amd, dot8, prof: None, mm_part: 0, mvi_q: 0, mvi_d: 0, mvi_s: 0, mvi_next: 0, mm8_q: 0, mm8_d: 0, mm8_q2: 0, mm8_d2: 0, mm8_cap: 0, mm8_s: 0, mm8_s_cap: 0, mm8_s_valid: false, mvi_cache: None, mm8_cache: None, tag: None, wave, porter, relay, share, _vkc: vkc };
        g.staging = Some(g.alloc_raw(STAGING, Mem::Upload)?);
        g.mm_part = g.buffer(MM_PART)?.0;
        if std::env::var("LMX_PROF").is_ok() && fams[qfam as usize].timestamp_valid_bits > 0 {
            let cap = 65536u32;
            let pool = unsafe { g.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(cap), None) }.map_err(|e| e.to_string())?;
            g.prof = Some(Prof { pool, cap, period_ns: props.limits.timestamp_period as f64, names: Vec::new(), totals: HashMap::new() });
        }
        for (n, spv) in [
            ("mv_q8", MV_Q8),
            ("mv_bf16", MV_BF16),
            ("mv_f32", MV_F32),
            ("rmsnorm", RMSNORM),
            ("ew", EW),
            ("hc_combine", HC_COMBINE),
            ("hc_write", HC_WRITE),
            ("conv_silu", CONV_SILU),
            ("l2norm_heads", L2NORM_HEADS),
            ("gdn_step", GDN_STEP),
            ("gated_norm", GATED_NORM),
            ("qk_rope", QK_ROPE),
            ("attn", ATTN),
            ("ple_gate", PLE_GATE),
            ("ple_conv", PLE_CONV),
            ("mv_q4k", MV_Q4K),
            ("mm", MM),
            ("moe_gu", MOE_GU),
            ("moe_down", MOE_DOWN),
            ("moe_combine", MOE_COMBINE),
            ("moe1_gu", MOE1_GU),
            ("moe1_down", MOE1_DOWN),
            ("moe1_gux", MOE1_GUX),
            ("moe1_dnx", MOE1_DNX),
            ("attn_dec", ATTN_DEC),
            ("attn_dec_g", ATTN_DEC_G),
            ("kv_gather", KV_GATHER),
            ("kv_dedup_index", KV_DEDUP_INDEX),
            ("kv_dedup_map", KV_DEDUP_INDEX),
            ("kv_dedup_copy", KV_DEDUP_COPY),
            ("kvc_lookup", KVC_LOOKUP),
            ("kvc_copy", KVC_COPY),
            ("kvc_copy_t64", KVC_COPY_NEW),
            ("kvc_copy_t32", KVC_COPY_T32),
            ("attn_comb", ATTN_COMB),
            ("idx_prep", IDX_PREP),
            ("idx_prep_dp", IDX_PREP_DP),
            ("idx_pool", IDX_POOL),
            ("idx_blk", IDX_BLK),
            ("idx_score", IDX_SCORE),
            ("idx_score2", IDX_SCORE2),
            ("idx_score4", IDX_SCORE4),
            ("idx_score8", IDX_SCORE8),
            ("idx_blk_q8", IDX_BLK_Q8),
            ("idx_score_q8", IDX_SCORE_Q8),
            ("idx_score2_q8", IDX_SCORE2_Q8),
            ("idx_score4_q8", IDX_SCORE4_Q8),
            ("idx_score8_q8", IDX_SCORE8_Q8),
            ("idx_score_q8dp", IDX_SCORE_Q8DP),
            ("idx_score2_q8dp", IDX_SCORE2_Q8DP),
            ("idx_score4_q8dp", IDX_SCORE4_Q8DP),
            ("idx_score8_q8dp", IDX_SCORE8_Q8DP),
            ("idx_blk_soa", IDX_BLK_SOA),
            ("idx_score_soa", IDX_SCORE_SOA),
            ("idx_score2_soa", IDX_SCORE2_SOA),
            ("idx_score4_soa", IDX_SCORE4_SOA),
            ("idx_score8_soa", IDX_SCORE8_SOA),
            ("idx_blk_q8_soa", IDX_BLK_Q8_SOA),
            ("idx_score_q8_soa", IDX_SCORE_Q8_SOA),
            ("idx_score2_q8_soa", IDX_SCORE2_Q8_SOA),
            ("idx_score4_q8_soa", IDX_SCORE4_Q8_SOA),
            ("idx_score8_q8_soa", IDX_SCORE8_Q8_SOA),
            ("idx_score_q8dp_soa", IDX_SCORE_Q8DP_SOA),
            ("idx_score2_q8dp_soa", IDX_SCORE2_Q8DP_SOA),
            ("idx_score4_q8dp_soa", IDX_SCORE4_Q8DP_SOA),
            ("idx_score8_q8dp_soa", IDX_SCORE8_Q8DP_SOA),
            ("idx_topk", IDX_TOPK),
            ("itopk_hist", ITOPK_HIST),
            ("itopk_merge", ITOPK_MERGE),
            ("itopk_select", ITOPK_SELECT),
            ("itopk_compact", ITOPK_COMPACT),
            ("itopk_refine", ITOPK_REFINE),
            ("itopk_select_compact", ITOPK_SELECT_COMPACT),
            ("route1", ROUTE1),
            ("headmv", HEADMV),
            ("mla_prep", MLA_PREP),
            ("attn_mla", ATTN_MLA),
            ("mvn", MVN),
            ("waitf", WAITF),
            ("mvr_q8", MVR_Q8),
            ("mvr_q8x", MVR_Q8X),
            ("mvr_q4k", MVR_Q4K),
            ("mvs_q8", MVS_Q8),
            ("mvs_q4k", MVS_Q4K),
            ("mvn4", MVN4),
            ("mvb_q8", MVB_Q8),
            ("t_gemm", T_GEMM),
            ("t_rms", T_RMS),
            ("t_colsum", T_COLSUM),
            ("t_attf", T_ATTF),
            ("t_attbq", T_ATTBQ),
            ("t_attbkv", T_ATTBKV),
            ("t_ew", T_EW),
            ("t_rope", T_ROPE),
            ("t_ce", T_CE),
            ("t_adam", T_ADAM),
            ("t_sumsq", T_SUMSQ),
            ("mvb_bf", MVB_BF),
            ("mvb_f32", MVB_F32),
            ("mvb_q4k", MVB_Q4K),
            ("mvb_q8_s", MVB_Q8_S),
            ("mvb_bf_s", MVB_BF_S),
            ("mvb_f32_s", MVB_F32_S),
            ("mvb_q4k_s", MVB_Q4K_S),
            ("mred", MRED),
            ("tap_cap", TAP_CAP),
            ("drope", DROPE),
            ("dattn", DATTN),
            ("dattn4", DATTN4),
            ("dconv", DCONV),
            ("dmax", DMAX),
            ("attn_gqa", ATTN_GQA),
            ("attn_gqa_g", ATTN_GQA_G),
            ("attn_gqa_g256", ATTN_GQA_G256),
            ("attn_gqa_g256f", ATTN_GQA_G256F),
            ("attn_batch_part", ATTN_BATCH_PART),
            ("copy_plan", COPY_PLAN),
            ("hout_copy", HOUT_COPY),
            ("moen_gu", MOEN_GU),
            ("moen_down", MOEN_DOWN),
            ("moen_down_k3", MOEN_DOWN_K3),
            ("wait1", WAIT1),
            ("wait2", WAIT2),
            ("share1", SHARE1),
            ("attn_part", ATTN_PART),
            ("dattn_part", DATTN_PART),
            ("attn_join", ATTN_JOIN),
            ("hc_late", HC_LATE),
            ("moe_fin", MOE_FIN),
            ("q8rows", Q8ROWS),
            ("q8rows2", Q8ROWS2),
            ("mm8s", MM8S),
            ("mm8t", MM8T),
            ("mm8s32", MM8S32),
            ("mtp_cat", MTP_CAT),
        ] {
            if cfg!(target_os = "macos") && matches!(n, "t_attf" | "t_attbq") {
                continue;
            }
            g.add_pipeline(n, spv)?;
        }
        for (n, spv) in SPEC.iter().copied() {
            g.add_pipeline(n, spv)?;
        }
        if g.dot8 && g.add_pipeline("mm8", MM8).is_err() {
            g.dot8 = false;
        }
        if g.dot8 && g.add_pipeline("moe_q8", MOE_Q8).is_err() {
            g.dot8 = false;
        }
        if g.dot8 && !nomvi() {
            for (n, spv) in [("mvi_l8", MVI_L8), ("mvi_l16", MVI_L16), ("mvi_l32", MVI_L32), ("mvi_l64", MVI_L64), ("mvi_l128", MVI_L128), ("mvi_l256", MVI_L256)] {
                g.add_pipeline(n, spv)?;
            }
            for (n, spv) in MVI_PIPES {
                g.add_pipeline(n, spv)?;
            }
            for (n, spv) in Q4KG_PIPES {
                g.add_pipeline(n, spv)?;
            }
        }
        if g.dot8 && kq_native() {
            for (n, spv) in MVIQ6_PIPES {
                g.add_pipeline(n, spv)?;
            }
        }
        if g.dot8 && crate::kq::kq5_native() {
            for (n, spv) in KQV.iter().copied() {
                g.add_pipeline(n, spv)?;
            }
            for (n, spv) in [
                ("q8rows2s", Q8ROWS2S),
                ("kqm8_32_q5k", KQM8_32_Q5K),
                ("kqm8_64_q5k", KQM8_64_Q5K),
                ("kqm8_32_iq4xs", KQM8_32_IQ4XS),
                ("kqm8_64_iq4xs", KQM8_64_IQ4XS),
            ] {
                g.add_pipeline(n, spv)?;
            }
        }
        if g.dot8 && (std::env::var("LMX_NOMVI").is_err() || kq_native() || crate::kq::kq5_native()) {
            g.mvi_q = g.buffer(MVI_RING * MVI_SLOT)?.0;
            g.mvi_d = g.buffer(MVI_RING * MVI_YSLOT)?.0;
            g.mvi_s = g.buffer(MVI_RING * MVI_YSLOT)?.0;
        }
        if deep {
            g.add_deepseek()?;
        }
        Ok(g)
    }

    pub fn add_pipeline(&mut self, name: &'static str, spv: &[u8]) -> Result<(), String> {
        let p = self.pipeline(name, spv, &[], false)?;
        self.pipes.insert(name, p);
        Ok(())
    }

    fn pipeline(&self, name: &str, spv: &[u8], with: &[(u32, u32)], full: bool) -> Result<vk::Pipeline, String> {
        let at: Vec<vk::SpecializationMapEntry> = with.iter().enumerate().map(|(i, w)| vk::SpecializationMapEntry { constant_id: w.0, offset: i as u32 * 4, size: 4 }).collect();
        let data: Vec<u8> = with.iter().flat_map(|w| w.1.to_le_bytes()).collect();
        let info = vk::SpecializationInfo::default().map_entries(&at).data(&data);
        let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        unsafe {
            let sm = self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).map_err(|e| e.to_string())?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(c"main");
            let stage = if with.is_empty() { stage } else { stage.specialization_info(&info) };
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(self.wave.max(1));
            let stage = if full && self.wave > 0 { stage.push_next(&mut size).flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS) } else { stage };
            let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)];
            let res = self.dev.create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
            self.dev.destroy_shader_module(sm, None);
            Ok(res.map_err(|(_, e)| format!("pipeline {name}: {e}"))?[0])
        }
    }

    fn alloc_raw(&mut self, size: u64, kind: Mem) -> Result<Buf, String> {
        let host = kind != Mem::Device;
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let info = vk::BufferCreateInfo::default().size(size).usage(usage);
            let info = if self.share.len() > 1 { info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.share) } else { info.sharing_mode(vk::SharingMode::EXCLUSIVE) };
            let buf = self.dev.create_buffer(&info, None).map_err(|e| e.to_string())?;
            let req = self.dev.get_buffer_memory_requirements(buf);
            let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let ti = match kind {
                Mem::Device => find_type(&self.mem, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::HOST_VISIBLE),
                Mem::Upload => find_type(&self.mem, req.memory_type_bits, coherent, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                Mem::Post if !self.coherent_amd && self.has_type(req.memory_type_bits, coherent | vk::MemoryPropertyFlags::HOST_CACHED) => find_type(&self.mem, req.memory_type_bits, coherent | vk::MemoryPropertyFlags::HOST_CACHED, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                Mem::Mailbox | Mem::Post => find_type(&self.mem, req.memory_type_bits, coherent | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD | vk::MemoryPropertyFlags::HOST_CACHED, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .filter(|&i| self.coherent_amd && self.mem.memory_types[i as usize].property_flags.contains(coherent | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD | vk::MemoryPropertyFlags::HOST_CACHED))
                    .or_else(|| find_type(&self.mem, req.memory_type_bits, coherent | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD, vk::MemoryPropertyFlags::DEVICE_LOCAL).filter(|&i| self.coherent_amd && self.mem.memory_types[i as usize].property_flags.contains(coherent | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD)))
                    .or_else(|| find_type(&self.mem, req.memory_type_bits, coherent, vk::MemoryPropertyFlags::DEVICE_LOCAL)),
                Mem::Readback => find_type(&self.mem, req.memory_type_bits, coherent | vk::MemoryPropertyFlags::HOST_CACHED, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .filter(|&i| self.mem.memory_types[i as usize].property_flags.contains(coherent | vk::MemoryPropertyFlags::HOST_CACHED))
                    .or_else(|| find_type(&self.mem, req.memory_type_bits, coherent, vk::MemoryPropertyFlags::DEVICE_LOCAL)),
            }
            .ok_or("no memory type")?;
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ti).push_next(&mut flags);
            let mem = match self.dev.allocate_memory(&ai, None) {
                Ok(m) => m,
                Err(e) => {
                    self.dev.destroy_buffer(buf, None);
                    return Err(format!("allocate {} MB: {e}", size >> 20));
                }
            };
            self.dev.bind_buffer_memory(buf, mem, 0).map_err(|e| e.to_string())?;
            let addr = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            let ptr = if host { self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(|e| e.to_string())? as *mut u8 } else { std::ptr::null_mut() };
            if !host {
                self.vram_used += req.size;
            }
            Ok(Buf { buf, mem, addr, ptr })
        }
    }

    fn has_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> bool {
        (0..self.mem.memory_type_count).any(|i| bits >> i & 1 == 1 && self.mem.memory_types[i as usize].property_flags.contains(want))
    }

    pub fn timing(&self) -> bool {
        self.prof.is_some()
    }

    pub fn buffer(&mut self, size: u64) -> Result<(u64, vk::Buffer), String> {
        let b = self.alloc_raw(size.max(256), Mem::Device)?;
        let out = (b.addr, b.buf);
        self.owned.push(b);
        Ok(out)
    }

    pub fn host_buffer(&mut self, size: u64) -> Result<(u64, vk::Buffer, *mut u8), String> {
        let b = self.alloc_raw(size.max(256), Mem::Upload)?;
        let out = (b.addr, b.buf, b.ptr);
        self.owned.push(b);
        Ok(out)
    }

    pub fn post_buffer(&mut self, size: u64) -> Result<(u64, vk::Buffer, *mut u8), String> {
        let b = self.alloc_raw(size.max(256), Mem::Post)?;
        let out = (b.addr, b.buf, b.ptr);
        self.owned.push(b);
        Ok(out)
    }

    fn ensure_mm8(&mut self, words: usize, need_s: bool) -> Result<(), String> {
        if words > self.mm8_cap || self.mm8_q == 0 {
            let cap = words.next_power_of_two().max(4096);
            let dn = (cap / 8).max(512);
            let (q1, _) = self.buffer((cap * 4) as u64)?;
            let (d1, _) = self.buffer((dn * 4) as u64)?;
            let (q2, _) = self.buffer((cap * 4) as u64)?;
            let (d2, _) = self.buffer((dn * 4) as u64)?;
            self.mm8_q = q1;
            self.mm8_d = d1;
            self.mm8_q2 = q2;
            self.mm8_d2 = d2;
            self.mm8_cap = cap;
            self.mm8_s_valid = false;
        }
        if need_s && self.mm8_s_cap < self.mm8_cap {
            let dn = (self.mm8_cap / 8).max(512);
            self.mm8_s = self.buffer((dn * 4) as u64)?.0;
            self.mm8_s_cap = self.mm8_cap;
            self.mm8_s_valid = false;
        }
        Ok(())
    }

    fn add_deepseek(&mut self) -> Result<(), String> {
        for (n, spv) in DEEP.iter().copied() {
            let second: &[u32] = match n {
                "v4" => &[0, 1],
                "v4gu" | "v8" | "ds_hcm" => &[0],
                "e_gu" | "e_dn" => &[4, 15],
                _ => {
                    self.add_pipeline(n, spv)?;
                    continue;
                }
            };
            for a in 1..=MANY as u32 {
                for b in second {
                    let p = self.pipeline(n, spv, &[(0, a), (1, *b), (8, self.wave), (9, 1)], n != "ds_hcm")?;
                    self.forms.insert((n, a, *b), p);
                }
            }
        }
        Ok(())
    }

    pub fn ports(&self) -> bool {
        self.porter.is_some()
    }

    pub fn whose(&self, addr: u64) -> Option<(vk::Buffer, u64)> {
        self.owned.iter().filter(|b| b.addr <= addr).max_by_key(|b| b.addr).map(|b| (b.buf, addr - b.addr))
    }

    pub fn ship(&mut self, list: &[(vk::Buffer, u64, vk::Buffer, u64, u64)], flag: (vk::Buffer, u64, u32)) -> Result<bool, String> {
        let Some(p) = &mut self.porter else { return Ok(false) };
        let i = p.turn % p.ships.len();
        let (cmd, fence, busy) = p.ships[i];
        unsafe {
            if busy {
                if !self.dev.get_fence_status(fence).unwrap_or(false) {
                    return Ok(false);
                }
                self.dev.reset_fences(&[fence]).map_err(|e| e.to_string())?;
                p.ships[i].2 = false;
            }
            self.dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
            for c in list {
                self.dev.cmd_copy_buffer(cmd, c.0, c.2, &[vk::BufferCopy { src_offset: c.1, dst_offset: c.3, size: c.4 }]);
            }
            let b = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
            self.dev.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &b, &[], &[]);
            self.dev.cmd_update_buffer(cmd, flag.0, flag.1, &flag.2.to_le_bytes());
            self.dev.end_command_buffer(cmd).map_err(|e| e.to_string())?;
            let cbs = [cmd];
            self.dev.queue_submit(p.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).map_err(|e| e.to_string())?;
        }
        p.ships[i].2 = true;
        p.turn += 1;
        Ok(true)
    }

    pub fn hold(&mut self, size: u64) {
        let was = self.vram_used;
        self.held = self.alloc_raw(size, Mem::Device).ok();
        self.vram_used = was;
    }

    pub fn unhold(&mut self) {
        if let Some(b) = self.held.take() {
            unsafe {
                self.dev.destroy_buffer(b.buf, None);
                self.dev.free_memory(b.mem, None);
            }
        }
    }

    pub fn slack(&self) -> u64 {
        self.arena.iter().map(|a| a.2 - a.1).sum()
    }

    pub fn mailbox_buffer(&mut self, size: u64) -> Result<(u64, vk::Buffer, *mut u8), String> {
        if std::env::var("LMX_MEMTYPES").is_ok() {
            for i in 0..self.mem.memory_type_count {
                eprintln!("memory type {i}: {:#x}", self.mem.memory_types[i as usize].property_flags.as_raw());
            }
        }
        let b = self.alloc_raw(size.max(256), Mem::Mailbox)?;
        let out = (b.addr, b.buf, b.ptr);
        self.owned.push(b);
        Ok(out)
    }

    pub fn readback_buffer(&mut self, size: u64) -> Result<(u64, vk::Buffer, *mut u8), String> {
        let b = self.alloc_raw(size.max(256), Mem::Readback)?;
        let out = (b.addr, b.buf, b.ptr);
        self.owned.push(b);
        Ok(out)
    }

    pub fn addr_of(&self, buf: vk::Buffer) -> u64 {
        unsafe { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) }
    }

    pub fn copy_plan(&mut self, plan: u64, mode: u32, k: u32, n: u32) {
        if n == 0 {
            return;
        }
        let p = Push::new().addr(plan).u32(mode).u32(k).u32(n);
        self.dispatch("copy_plan", &p, n);
        self.barrier();
    }

    pub fn copy(&mut self, src: vk::Buffer, src_off: u64, dst: vk::Buffer, dst_off: u64, size: u64) {
        self.begin();
        unsafe {
            self.dev.cmd_copy_buffer(self.cmd, src, dst, &[vk::BufferCopy { src_offset: src_off, dst_offset: dst_off, size }]);
        }
        self.stamp("copy");
    }

    /// Copy two disjoint uvec4-aligned regions into the same destination buffer in one dispatch.
    /// `n0`, `n1` are 32-bit word counts, `dst1_off` is the second region's word offset in `dst`.
    pub fn copy2(&mut self, src0: u64, src1: u64, dst: u64, dst1_off: u32, n0: u32, n1: u32) {
        if n0 == 0 && n1 == 0 {
            return;
        }
        assert_eq!(n0 % 4, 0);
        assert_eq!(n1 % 4, 0);
        assert_eq!(dst1_off % 4, 0);
        let p = Push::new().addr(src0).addr(src1).addr(dst).u32(n0 / 4).u32(dst1_off / 4).u32(n1 / 4);
        self.dispatch("hout_copy", &p, ((n0 + n1) / 4 + 255) / 256);
    }

    pub fn update_bytes(&mut self, dst: vk::Buffer, off: u64, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.begin();
        for (i, chunk) in bytes.chunks(65536).enumerate() {
            unsafe { self.dev.cmd_update_buffer(self.cmd, dst, off + (i * 65536) as u64, chunk) };
        }
    }

    pub fn update_u32(&mut self, dst: vk::Buffer, off: u64, data: &[u32]) {
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.update_bytes(dst, off, bytes);
    }

    pub fn fill_u32(&mut self, dst: vk::Buffer, size: u64, value: u32) {
        self.begin();
        unsafe {
            self.dev.cmd_fill_buffer(self.cmd, dst, 0, size, value);
        }
    }

    pub fn fill_zero(&mut self, dst: vk::Buffer, size: u64) {
        self.begin();
        unsafe {
            self.dev.cmd_fill_buffer(self.cmd, dst, 0, size, 0);
        }
    }

    pub fn arena_alloc(&mut self, size: u64) -> Result<(u64, vk::Buffer, u64), String> {
        let size = (size + 255) & !255;
        for (idx, a) in self.arena.iter_mut().enumerate() {
            if a.1 + size <= a.2 {
                let off = a.1;
                a.1 += size;
                let b = &self.owned[a.0 as usize];
                let _ = idx;
                return Ok((b.addr + off, b.buf, off));
            }
        }
        let mut chunk = self.chunk.max(size);
        let b = loop {
            match self.alloc_raw(chunk, Mem::Device) {
                Ok(b) => break b,
                Err(e) => {
                    if chunk <= size || self.chunk < ARENA_CHUNK {
                        return Err(e);
                    }
                    chunk = (chunk / 2).max(size);
                }
            }
        };
        let addr = b.addr;
        let buf = b.buf;
        self.owned.push(b);
        self.arena.push(((self.owned.len() - 1) as u64, size, chunk));
        Ok((addr, buf, 0))
    }

    pub fn upload(&mut self, dst: vk::Buffer, dst_off: u64, data: &[u8]) -> Result<(), String> {
        self.flush_stage()?;
        let (sbuf, sptr) = {
            let s = self.staging.as_ref().unwrap();
            (s.buf, s.ptr)
        };
        let mut done = 0usize;
        while done < data.len() {
            let n = (data.len() - done).min(STAGING as usize);
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().add(done), sptr, n) };
            self.begin();
            unsafe {
                self.dev.cmd_copy_buffer(self.cmd, sbuf, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: dst_off + done as u64, size: n as u64 }]);
            }
            self.submit_wait()?;
            done += n;
        }
        Ok(())
    }

    pub fn download_f32(&mut self, src: vk::Buffer, src_off: u64, n: usize) -> Result<Vec<f32>, String> {
        self.flush_stage()?;
        let (sbuf, sptr) = {
            let s = self.staging.as_ref().unwrap();
            (s.buf, s.ptr)
        };
        let bytes = (n * 4) as u64;
        self.begin();
        unsafe {
            self.dev.cmd_copy_buffer(self.cmd, src, sbuf, &[vk::BufferCopy { src_offset: src_off, dst_offset: 0, size: bytes }]);
        }
        self.submit_wait()?;
        let mut out = vec![0f32; n];
        unsafe { std::ptr::copy_nonoverlapping(sptr as *const f32, out.as_mut_ptr(), n) };
        Ok(out)
    }

    pub fn begin(&mut self) {
        if self.recording {
            return;
        }
        let _ = self.wait();
        unsafe {
            self.dev.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()).ok();
            self.dev.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok();
            if let Some(p) = self.prof.as_mut() {
                p.names.clear();
                self.dev.cmd_reset_query_pool(self.cmd, p.pool, 0, p.cap);
                self.dev.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, p.pool, 0);
            }
        }
        self.recording = true;
    }

    fn stamp(&mut self, name: &'static str) {
        if let Some(p) = self.prof.as_mut() {
            let q = p.names.len() as u32 + 1;
            if q < p.cap {
                unsafe { self.dev.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, p.pool, q) };
                p.names.push(name);
            }
        }
    }

    fn collect(&mut self) {
        if let Some(p) = self.prof.as_mut() {
            let n = p.names.len();
            if n == 0 {
                return;
            }
            let mut ts = vec![0u64; n + 1];
            let ok = unsafe { self.dev.get_query_pool_results(p.pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.is_ok();
            if ok {
                for i in 0..n {
                    let d = ts[i + 1].saturating_sub(ts[i]) as f64 * p.period_ns / 1e6;
                    let e = p.totals.entry(p.names[i]).or_insert((0.0, 0));
                    e.0 += d;
                    e.1 += 1;
                }
            }
            p.names.clear();
        }
    }

    pub fn prof_report(&mut self) -> Option<String> {
        let p = self.prof.as_mut()?;
        let mut v: Vec<(&'static str, (f64, u64))> = p.totals.drain().collect();
        v.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let total: f64 = v.iter().map(|x| x.1 .0).sum();
        let mut s = format!("GPU busy {total:.1} ms total\n");
        for (name, (ms, n)) in v {
            s.push_str(&format!("  {name:<14} {ms:>9.1} ms  {n:>7} calls  {:>7.1} us avg\n", ms * 1000.0 / n.max(1) as f64));
        }
        Some(s)
    }

    pub fn tag_shape(&mut self, pipe: &str, rows: usize, cols: usize) {
        static NAMES: std::sync::Mutex<Vec<(String, &'static str)>> = std::sync::Mutex::new(Vec::new());
        if self.prof.is_none() {
            return;
        }
        let key = format!("{pipe} {rows}x{cols}");
        let mut v = NAMES.lock().unwrap();
        let s = match v.iter().find(|e| e.0 == key) {
            Some(e) => e.1,
            None => {
                let s: &'static str = Box::leak(key.clone().into_boxed_str());
                v.push((key, s));
                s
            }
        };
        self.tag = Some(s);
    }

    pub fn dispatch(&mut self, pipe: &str, push: &Push, groups: u32) {
        self.dispatch2(pipe, push, groups, 1);
    }

    pub fn dispatch2(&mut self, pipe: &str, push: &Push, gx: u32, gy: u32) {
        if gx == 0 || gy == 0 {
            return;
        }
        self.begin();
        let (name, p) = self.pipes.get_key_value(pipe).map(|(k, p)| (*k, *p)).unwrap_or_else(|| panic!("no pipeline {pipe}"));
        self.run(name, p, push, gx, gy);
    }

    pub fn form(&mut self, pipe: &'static str, a: usize, b: u32, push: &Push, gx: u32, gy: u32) {
        if gx == 0 || gy == 0 {
            return;
        }
        self.begin();
        let p = *self.forms.get(&(pipe, a as u32, b)).unwrap_or_else(|| panic!("no pipeline {pipe} {a} {b}"));
        self.run(pipe, p, push, gx, gy);
    }

    fn run(&mut self, name: &'static str, p: vk::Pipeline, push: &Push, gx: u32, gy: u32) {
        unsafe {
            self.dev.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, p);
            self.dev.cmd_push_constants(self.cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push.bytes());
            self.dev.cmd_dispatch(self.cmd, gx, gy, 1);
        }
        if self.prof.is_some() {
            let name = self.tag.take().unwrap_or(name);
            self.stamp(name);
        }
        if self.sync_all {
            self.barrier();
        }
    }

    pub fn stage(&mut self, dst: vk::Buffer, dst_off: u64, parts: &[&[u8]]) -> Result<(), String> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        if total as u64 > STAGING {
            self.flush_stage()?;
            let mut off = dst_off;
            for p in parts {
                self.upload(dst, off, p)?;
                off += p.len() as u64;
            }
            return Ok(());
        }
        if self.stage_used + total as u64 > STAGING {
            self.flush_stage()?;
        }
        if self.stage_used == 0 {
            self.wait()?;
        }
        let (sbuf, sptr) = {
            let s = self.staging.as_ref().unwrap();
            (s.buf, s.ptr)
        };
        let mut at = self.stage_used as usize;
        for p in parts {
            unsafe { std::ptr::copy_nonoverlapping(p.as_ptr(), sptr.add(at), p.len()) };
            at += p.len();
        }
        self.begin();
        unsafe {
            self.dev.cmd_copy_buffer(self.cmd, sbuf, dst, &[vk::BufferCopy { src_offset: self.stage_used, dst_offset: dst_off, size: total as u64 }]);
        }
        self.stage_used = (at as u64 + 255) & !255;
        Ok(())
    }

    pub fn stage_done(&mut self) {
        if !self.recording && !self.pending {
            self.stage_used = 0;
        }
    }

    pub fn stage_all(&mut self, list: &[(vk::Buffer, u64, Vec<&[u8]>)]) -> Result<(), String> {
        const PIECE: usize = 256 << 10;
        let size = |p: &[&[u8]]| p.iter().map(|x| x.len()).sum::<usize>();
        let mut i = 0;
        while i < list.len() {
            if self.stage_used + size(&list[i].2) as u64 > STAGING {
                self.flush_stage()?;
            }
            if self.stage_used == 0 {
                self.wait()?;
            }
            let (sbuf, sptr) = {
                let s = self.staging.as_ref().unwrap();
                (s.buf, s.ptr as usize)
            };
            let mut at = self.stage_used as usize;
            let mut jobs: Vec<(usize, &[u8])> = Vec::new();
            let mut sends: Vec<(vk::Buffer, vk::BufferCopy)> = Vec::new();
            while i < list.len() {
                let (dst, off, parts) = &list[i];
                let total = size(parts);
                if total as u64 > STAGING {
                    return Err("an expert is larger than the upload buffer".into());
                }
                if (at + total) as u64 > STAGING {
                    break;
                }
                sends.push((*dst, vk::BufferCopy { src_offset: at as u64, dst_offset: *off, size: total as u64 }));
                let mut o = at;
                for p in parts {
                    for ch in p.chunks(PIECE) {
                        jobs.push((o, ch));
                        o += ch.len();
                    }
                }
                at = (at + total + 255) & !255;
                i += 1;
            }
            crate::pool::get().run(jobs.len(), |k| {
                let (o, ch) = jobs[k];
                unsafe { std::ptr::copy_nonoverlapping(ch.as_ptr(), (sptr + o) as *mut u8, ch.len()) };
            });
            self.begin();
            for (dst, c) in &sends {
                unsafe { self.dev.cmd_copy_buffer(self.cmd, sbuf, *dst, &[*c]) };
            }
            self.stamp("stage");
            self.stage_used = at as u64;
        }
        Ok(())
    }

    pub fn flush_stage(&mut self) -> Result<(), String> {
        if self.stage_used > 0 {
            self.submit_wait()?;
            self.stage_used = 0;
        }
        Ok(())
    }

    pub fn barrier(&mut self) {
        // A pipeline barrier separates independent read/write groups; a quantized-input
        // cache entry from before the barrier can belong to a scratch buffer whose contents
        // were rewritten in between (same address, same shape, new data). mm_kq/native
        // callers populate the cache after their internal q8rows barrier, so consecutive
        // projections on one unchanged input still hit within a group.
        self.mvi_cache = None;
        self.mm8_s_valid = false;
        self.begin();
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ)];
        unsafe {
            self.dev.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
    }

    pub fn submit(&mut self) -> Result<(), String> {
        if !self.recording {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        unsafe {
            self.dev.end_command_buffer(self.cmd).map_err(|e| e.to_string())?;
            let cbs = [self.cmd];
            match self.relay.as_mut().filter(|r| r.hold > 0) {
                Some(r) => {
                    let (on, at, stage) = ([r.heard], [r.hold], [vk::PipelineStageFlags::ALL_COMMANDS]);
                    let mut line = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&at);
                    let si = [vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&on).wait_dst_stage_mask(&stage).push_next(&mut line)];
                    r.hold = 0;
                    self.dev.queue_submit(self.queue, &si, self.fence).map_err(|e| e.to_string())?;
                }
                None => {
                    let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
                    self.dev.queue_submit(self.queue, &si, self.fence).map_err(|e| e.to_string())?;
                }
            }
        }
        self.t_submit += t0.elapsed().as_secs_f64();
        self.recording = false;
        self.pending = true;
        Ok(())
    }

    pub fn relays(&self) -> bool {
        self.relay.is_some()
    }

    pub fn hand_over(&mut self) -> Result<u64, String> {
        self.begin();
        let t0 = std::time::Instant::now();
        let r = self.relay.as_mut().ok_or("no relay on this system")?;
        r.count += 1;
        unsafe {
            self.dev.end_command_buffer(self.cmd).map_err(|e| e.to_string())?;
            let (cbs, on, at, stage, to, next) = ([self.cmd], [r.heard], [r.hold], [vk::PipelineStageFlags::ALL_COMMANDS], [r.told], [r.count]);
            let held = r.hold > 0;
            let mut line = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&next);
            if held {
                line = line.wait_semaphore_values(&at);
            }
            let mut si = vk::SubmitInfo::default().command_buffers(&cbs).signal_semaphores(&to);
            if held {
                si = si.wait_semaphores(&on).wait_dst_stage_mask(&stage);
            }
            self.dev.queue_submit(self.queue, &[si.push_next(&mut line)], vk::Fence::null()).map_err(|e| e.to_string())?;
            let turn = r.turn;
            std::mem::swap(&mut self.cmd, &mut r.ring[turn]);
            r.turn = (turn + 1) % r.ring.len();
            r.hold = r.count;
            self.dev.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()).map_err(|e| e.to_string())?;
            self.dev.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
        }
        self.t_submit += t0.elapsed().as_secs_f64();
        Ok(r.count)
    }

    pub fn told(&self, mark: u64) -> bool {
        self.relay.as_ref().map(|r| unsafe { self.dev.get_semaphore_counter_value(r.told) }.map(|v| v >= mark).unwrap_or(true)).unwrap_or(true)
    }

    pub fn reply(&self, mark: u64) {
        if let Some(r) = &self.relay {
            unsafe {
                if self.dev.get_semaphore_counter_value(r.heard).map(|v| v < mark).unwrap_or(false) {
                    self.dev.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(r.heard).value(mark)).ok();
                }
            }
        }
    }

    pub fn reply_all(&self) {
        if let Some(r) = &self.relay {
            self.reply(r.count);
        }
    }

    pub fn wait(&mut self) -> Result<(), String> {
        if !self.pending {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        unsafe {
            self.dev.wait_for_fences(&[self.fence], true, 60_000_000_000).map_err(|e| e.to_string())?;
            self.dev.reset_fences(&[self.fence]).map_err(|e| e.to_string())?;
        }
        self.t_fence += t0.elapsed().as_secs_f64();
        self.pending = false;
        self.collect();
        Ok(())
    }

    pub fn size(&self) -> u64 {
        self.mem.memory_heaps[..self.mem.memory_heap_count as usize].iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size).max().unwrap_or(0)
    }

    pub fn done(&self) -> bool {
        !self.pending || unsafe { self.dev.get_fence_status(self.fence) }.unwrap_or(true)
    }

    pub fn submit_flip(&mut self) -> Result<usize, String> {
        self.submit()?;
        let done = self.slot;
        let (c, f, p) = self.alt;
        self.alt = (self.cmd, self.fence, self.pending);
        self.cmd = c;
        self.fence = f;
        self.pending = p;
        self.slot ^= 1;
        Ok(done)
    }

    pub fn wait_slot(&mut self, s: usize) -> Result<(), String> {
        if s == self.slot {
            return self.wait();
        }
        if self.alt.2 {
            let t0 = std::time::Instant::now();
            unsafe {
                self.dev.wait_for_fences(&[self.alt.1], true, 60_000_000_000).map_err(|e| e.to_string())?;
                self.dev.reset_fences(&[self.alt.1]).map_err(|e| e.to_string())?;
            }
            self.t_fence += t0.elapsed().as_secs_f64();
            self.alt.2 = false;
        }
        Ok(())
    }

    pub fn wait_all(&mut self) -> Result<(), String> {
        self.wait()?;
        let other = self.slot ^ 1;
        self.wait_slot(other)
    }

    pub fn submit_wait(&mut self) -> Result<(), String> {
        self.submit()?;
        self.wait()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.reply_all();
        unsafe {
            self.dev.device_wait_idle().ok();
            if let Some(r) = self.relay.take() {
                self.dev.destroy_semaphore(r.told, None);
                self.dev.destroy_semaphore(r.heard, None);
            }
            for p in self.pipes.values().chain(self.forms.values()) {
                self.dev.destroy_pipeline(*p, None);
            }
            self.dev.destroy_pipeline_layout(self.layout, None);
            if let Some(p) = self.prof.take() {
                self.dev.destroy_query_pool(p.pool, None);
            }
            for b in self.owned.drain(..).chain(self.staging.take()) {
                self.dev.destroy_buffer(b.buf, None);
                self.dev.free_memory(b.mem, None);
            }
            self.dev.destroy_fence(self.fence, None);
            self.dev.destroy_fence(self.alt.1, None);
            self.dev.destroy_command_pool(self.pool, None);
            if let Some(p) = self.porter.take() {
                p.ships.iter().for_each(|s| self.dev.destroy_fence(s.1, None));
                self.dev.destroy_command_pool(p.pool, None);
            }
            self.dev.destroy_device(None);
        }
    }
}

#[derive(Clone, Copy)]
pub struct GpuWeight {
    pub kind: &'static str,
    pub qs: u64,
    pub sc: u64,
    pub rows: usize,
    pub cols: usize,
}

pub use crate::kq::kq_native;

pub fn upload_weight(g: &mut Gpu, ty: u32, rows: usize, cols: usize, row_bytes: usize, data: &[u8]) -> Result<GpuWeight, String> {
    if crate::kq::kq5_native() && matches!(ty, 13 | 23) && cols % 256 == 0 && cols <= 8192 && data.len() >= rows * row_bytes {
        let (a, b, o) = g.arena_alloc(data.len() as u64)?;
        g.upload(b, o, data)?;
        return Ok(GpuWeight { kind: if ty == 13 { "mv_q5k" } else { "mv_iq4xs" }, qs: a, sc: 0, rows, cols });
    }
    match ty {
        8 => {
            let nb = cols / 32;
            let mut qs = vec![0u8; rows * cols];
            let mut sc = vec![0u8; rows * nb * 4];
            for r in 0..rows {
                let row = &data[r * row_bytes..(r + 1) * row_bytes];
                for b in 0..nb {
                    let blk = &row[b * 34..b * 34 + 34];
                    let d = crate::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    sc[(r * nb + b) * 4..(r * nb + b) * 4 + 4].copy_from_slice(&d.to_le_bytes());
                    qs[r * cols + b * 32..r * cols + b * 32 + 32].copy_from_slice(&blk[2..34]);
                }
            }
            let (qa, qb, qo) = g.arena_alloc(qs.len() as u64)?;
            g.upload(qb, qo, &qs)?;
            let (sa, sb, so) = g.arena_alloc(sc.len() as u64)?;
            g.upload(sb, so, &sc)?;
            Ok(GpuWeight { kind: "mv_q8", qs: qa, sc: sa, rows, cols })
        }
        12 => {
            let (a, b, o) = g.arena_alloc(data.len() as u64)?;
            g.upload(b, o, data)?;
            Ok(GpuWeight { kind: "mv_q4k", qs: a, sc: 0, rows, cols })
        }
        30 | 0 => {
            let (a, b, o) = g.arena_alloc(data.len() as u64)?;
            g.upload(b, o, data)?;
            Ok(GpuWeight { kind: if ty == 30 { "mv_bf16" } else { "mv_f32" }, qs: a, sc: 0, rows, cols })
        }
        14 if kq_native() => upload_raw(g, rows, cols, row_bytes, data),
        t if crate::quant::supported(t) && cols % 32 == 0 => upload_weight_q8(g, t, rows, cols, row_bytes, data),
        other => Err(format!("GPU upload of ggml type {other} not supported yet")),
    }
}

pub fn upload_raw(g: &mut Gpu, rows: usize, cols: usize, row_bytes: usize, data: &[u8]) -> Result<GpuWeight, String> {
    if cols % 256 != 0 || row_bytes != cols / 256 * 210 {
        return Err(format!("mv_q6k needs cols % 256 == 0 and row_bytes={}, got cols={cols} row_bytes={row_bytes}", cols / 256 * 210));
    }
    if data.len() < rows * row_bytes {
        return Err(format!("mv_q6k data too short: {} < {}", data.len(), rows * row_bytes));
    }
    let size = rows * row_bytes;
    let (a, b, o) = g.arena_alloc(size as u64)?;
    g.upload(b, o, &data[..size])?;
    Ok(GpuWeight { kind: "mv_q6k", qs: a, sc: 0, rows, cols })
}

pub fn upload_weight_q8(g: &mut Gpu, t: u32, rows: usize, cols: usize, row_bytes: usize, data: &[u8]) -> Result<GpuWeight, String> {
    {
        {
            let nb = cols / 32;
            let mut qs = vec![0u8; rows * cols];
            let mut sc = vec![0u8; rows * nb * 4];
            let (qp, sp) = (RawOut(qs.as_mut_ptr()), RawOut(sc.as_mut_ptr()));
            let per = 512usize;
            crate::pool::get().run(rows.div_ceil(per), |task| {
                let mut f = vec![0f32; cols];
                for r in task * per..((task + 1) * per).min(rows) {
                    if crate::quant::dequantize(t, &data[r * row_bytes..(r + 1) * row_bytes], cols, &mut f).is_err() {
                        continue;
                    }
                    for b in 0..nb {
                        let blk = &f[b * 32..b * 32 + 32];
                        let d = blk.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                        for (i, v) in blk.iter().enumerate() {
                            qp.put(r * cols + b * 32 + i, (v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                        }
                        for (k, byte) in d.to_le_bytes().into_iter().enumerate() {
                            sp.put((r * nb + b) * 4 + k, byte);
                        }
                    }
                }
            });
            let (qa, qb, qo) = g.arena_alloc(qs.len() as u64)?;
            g.upload(qb, qo, &qs)?;
            let (sa, sb, so) = g.arena_alloc(sc.len() as u64)?;
            g.upload(sb, so, &sc)?;
            Ok(GpuWeight { kind: "mv_q8", qs: qa, sc: sa, rows, cols })
        }
    }
}

/// True when the fast `q4kg` GEMV pipeline can handle a matrix with `cols` columns.
pub fn q4kg_ok(cols: usize) -> bool {
    q4kg_lpr(cols).is_some()
}

/// Quantize BF16/F32 rows into Q4_K blocks and upload as `mv_q4k`.
pub fn upload_weight_q4k(g: &mut Gpu, t: u32, rows: usize, cols: usize, row_bytes: usize, data: &[u8]) -> Result<GpuWeight, String> {
    if !q4kg_ok(cols) || cols % 256 != 0 {
        return Err(format!("q4k needs cols % 256 == 0 and q4kg_lpr(cols), got cols={cols}"));
    }
    let rb = cols / 256 * 144;
    if data.len() < rows * row_bytes {
        return Err(format!("q4k data too short: {} < {}", data.len(), rows * row_bytes));
    }
    let mut qs = vec![0u8; rows * rb];
    let qp = RawOut(qs.as_mut_ptr());
    let per = 64usize;
    crate::pool::get().run(rows.div_ceil(per), |task| {
        for r in task * per..((task + 1) * per).min(rows) {
            let src = &data[r * row_bytes..(r + 1) * row_bytes];
            let mut block = [0u8; 144];
            for bi in 0..cols / 256 {
                if crate::quant::quantize_q4k(t, &src[bi * 256 * (if t == 30 { 2 } else { 4 })..], 256, &mut block).is_err() {
                    return;
                }
                for k in 0..144 {
                    qp.put(r * rb + bi * 144 + k, block[k]);
                }
            }
        }
    });
    let (a, b, o) = g.arena_alloc(qs.len() as u64)?;
    g.upload(b, o, &qs)?;
    Ok(GpuWeight { kind: "mv_q4k", qs: a, sc: 0, rows, cols })
}

struct RawOut(*mut u8);
unsafe impl Send for RawOut {}
unsafe impl Sync for RawOut {}

impl RawOut {
    fn put(&self, i: usize, v: u8) {
        unsafe { *self.0.add(i) = v };
    }
}

pub static MVX: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn mv(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, first_row: usize, rows: usize, accumulate: bool, alpha: f32) {
    if w.kind == "mv_q6k" {
        if first_row != 0 || accumulate || alpha != 1.0 || rows > w.rows {
            panic!("mv_q6k supports only full-row GEMV (first_row=0, accumulate=false, alpha=1.0)");
        }
        let sub = GpuWeight { rows, ..*w };
        if !mm_q6k(g, &sub, x, y, 1, w.cols) {
            panic!("mv_q6k: no matching Q6_K GEMV pipeline (cols={})", w.cols);
        }
        return;
    }
    if crate::kq::is_native(w.kind) {
        mm_kq(g, w, x, y, 1, w.cols, first_row, rows, accumulate, alpha);
        return;
    }
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let q = matches!(w.kind, "mv_q8" | "mv_q4k");
    let push = Push::new().addr(w.qs).addr(w.sc).addr(x).addr(y).u32(w.cols as u32).u32(first_row as u32).u32(accumulate as u32).f32(alpha);
    if !q || *OLD.get_or_init(|| std::env::var("LMX_OLDMV").is_ok()) {
        g.dispatch(w.kind, &push, rows as u32);
    } else if w.cols <= 512 {
        g.dispatch(if w.kind == "mv_q8" { "mvs_q8" } else { "mvs_q4k" }, &push.u32(rows as u32), rows.div_ceil(8) as u32);
    } else if rows >= 2048 && w.kind == "mv_q8" && w.cols <= 4096 && w.cols % 32 == 0 && w.qs % 16 == 0 && MVX.load(std::sync::atomic::Ordering::Relaxed) {
        g.dispatch("mvr_q8x", &push.u32(rows as u32), rows.div_ceil(64) as u32);
    } else if rows >= 2048 {
        g.dispatch(if w.kind == "mv_q8" { "mvr_q8" } else { "mvr_q4k" }, &push.u32(rows as u32), rows.div_ceil(8) as u32);
    } else {
        g.dispatch(w.kind, &push, rows as u32);
    }
}

pub fn small(cols: usize) -> usize {
    cols / 32 * 10
}

pub fn q8(g: &mut Gpu, x: u64, to: u64, cols: usize, n: usize) {
    let p = Push::new().addr(x).addr(to).u32(cols as u32).u32(n as u32);
    g.dispatch("q8", &p, (n * cols / 32).div_ceil(64) as u32);
}

pub struct Out {
    pub at: u64,
    pub step: usize,
    pub pack: bool,
    pub add: bool,
}

pub fn v4(g: &mut Gpu, w: &GpuWeight, x: u64, x_step: usize, split: (usize, usize), rows: usize, n: usize, o: Out) {
    for t in (0..n).step_by(MANY) {
        let k = (n - t).min(MANY);
        let to = o.at + (t * if o.pack { small(o.step) } else { o.step } * 4) as u64;
        let p = Push::new().addr(w.qs).addr(w.sc).addr(x + (t * x_step * 4) as u64).addr(to).u32(w.cols as u32).u32(0).u32(split.0 as u32).u32(split.1 as u32 / 4).u32(x_step as u32 / 4).u32(o.step as u32).u32(o.add as u32);
        g.tag_shape("v4", w.rows, w.cols);
        g.form("v4", k, o.pack as u32, &p, rows.div_ceil(64) as u32, 1);
    }
}

const MM_PART: u64 = 8 << 20;
const MVI_RING: u64 = 8;
const MVI_MAX_N: u64 = 8;
const MVI_MAX_COLS: u64 = 16384;
const MVI_SLOT: u64 = MVI_MAX_N * MVI_MAX_COLS;
const MVI_YSLOT: u64 = MVI_MAX_N * (MVI_MAX_COLS / 32) * 4;
const MM_TARGET_WG: usize = 192;

fn nomvi() -> bool {
    static NOMVI: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NOMVI.get_or_init(|| std::env::var("LMX_NOMVI").is_ok())
}

fn kind_id(kind: &str) -> u32 {
    match kind {
        "mv_q8" => 0,
        "mv_bf16" => 1,
        "mv_f32" => 2,
        "mv_q40" => 4,
        "mv_q4r" => 16,
        _ => 3,
    }
}

const MVI_PIPES: [(&str, &[u8]); 64] = [
    ("mvi_l8_n1", MVI_L8_N1),
    ("mvi_l8_n2", MVI_L8_N2),
    ("mvi_l8_n3", MVI_L8_N3),
    ("mvi_l8_n4", MVI_L8_N4),
    ("mvi_l8_n5", MVI_L8_N5),
    ("mvi_l8_n6", MVI_L8_N6),
    ("mvi_l8_n7", MVI_L8_N7),
    ("mvi_l8_n8", MVI_L8_N8),
    ("mvi_l16_n1", MVI_L16_N1),
    ("mvi_l16_n2", MVI_L16_N2),
    ("mvi_l16_n3", MVI_L16_N3),
    ("mvi_l16_n4", MVI_L16_N4),
    ("mvi_l16_n5", MVI_L16_N5),
    ("mvi_l16_n6", MVI_L16_N6),
    ("mvi_l16_n7", MVI_L16_N7),
    ("mvi_l16_n8", MVI_L16_N8),
    ("mvi_l32_n1", MVI_L32_N1),
    ("mvi_l32_n2", MVI_L32_N2),
    ("mvi_l32_n3", MVI_L32_N3),
    ("mvi_l32_n4", MVI_L32_N4),
    ("mvi_l32_n5", MVI_L32_N5),
    ("mvi_l32_n6", MVI_L32_N6),
    ("mvi_l32_n7", MVI_L32_N7),
    ("mvi_l32_n8", MVI_L32_N8),
    ("mvi_l64_n1", MVI_L64_N1),
    ("mvi_l64_n2", MVI_L64_N2),
    ("mvi_l64_n3", MVI_L64_N3),
    ("mvi_l64_n4", MVI_L64_N4),
    ("mvi_l64_n5", MVI_L64_N5),
    ("mvi_l64_n6", MVI_L64_N6),
    ("mvi_l64_n7", MVI_L64_N7),
    ("mvi_l64_n8", MVI_L64_N8),
    ("mvi_l128_n1", MVI_L128_N1),
    ("mvi_l128_n2", MVI_L128_N2),
    ("mvi_l128_n3", MVI_L128_N3),
    ("mvi_l128_n4", MVI_L128_N4),
    ("mvi_l128_n5", MVI_L128_N5),
    ("mvi_l128_n6", MVI_L128_N6),
    ("mvi_l128_n7", MVI_L128_N7),
    ("mvi_l128_n8", MVI_L128_N8),
    ("mvi_l256_n1", MVI_L256_N1),
    ("mvi_l256_n2", MVI_L256_N2),
    ("mvi_l256_n3", MVI_L256_N3),
    ("mvi_l256_n4", MVI_L256_N4),
    ("mvi_l256_n5", MVI_L256_N5),
    ("mvi_l256_n6", MVI_L256_N6),
    ("mvi_l256_n7", MVI_L256_N7),
    ("mvi_l256_n8", MVI_L256_N8),
    ("mvi_l192_n1", MVI_L192_N1),
    ("mvi_l192_n2", MVI_L192_N2),
    ("mvi_l192_n3", MVI_L192_N3),
    ("mvi_l192_n4", MVI_L192_N4),
    ("mvi_l192_n5", MVI_L192_N5),
    ("mvi_l192_n6", MVI_L192_N6),
    ("mvi_l192_n7", MVI_L192_N7),
    ("mvi_l192_n8", MVI_L192_N8),
    ("mvi_l320_n1", MVI_L320_N1),
    ("mvi_l320_n2", MVI_L320_N2),
    ("mvi_l320_n3", MVI_L320_N3),
    ("mvi_l320_n4", MVI_L320_N4),
    ("mvi_l320_n5", MVI_L320_N5),
    ("mvi_l320_n6", MVI_L320_N6),
    ("mvi_l320_n7", MVI_L320_N7),
    ("mvi_l320_n8", MVI_L320_N8),
];

fn mvi_pipe(cols: usize, n: usize) -> Option<(&'static str, usize)> {
    let (li, lpr) = match cols {
        256 => (0, 8),
        512 => (1, 16),
        1024 => (2, 32),
        2048 => (3, 64),
        4096 => (4, 128),
        8192 => (5, 256),
        6144 => (6, 64),
        10240 => (7, 64),
        _ => return None,
    };
    if n == 0 || n > 8 {
        return None;
    }
    MVI_PIPES.get(li * 8 + n - 1).map(|(name, _)| (*name, 256 / lpr))
}

const Q4KG_PIPES: [(&str, &[u8]); 48] = [
    ("q4kg_l8_n1", Q4KG_L8_N1),
    ("q4kg_l8_n2", Q4KG_L8_N2),
    ("q4kg_l8_n3", Q4KG_L8_N3),
    ("q4kg_l8_n4", Q4KG_L8_N4),
    ("q4kg_l8_n5", Q4KG_L8_N5),
    ("q4kg_l8_n6", Q4KG_L8_N6),
    ("q4kg_l8_n7", Q4KG_L8_N7),
    ("q4kg_l8_n8", Q4KG_L8_N8),
    ("q4kg_l16_n1", Q4KG_L16_N1),
    ("q4kg_l16_n2", Q4KG_L16_N2),
    ("q4kg_l16_n3", Q4KG_L16_N3),
    ("q4kg_l16_n4", Q4KG_L16_N4),
    ("q4kg_l16_n5", Q4KG_L16_N5),
    ("q4kg_l16_n6", Q4KG_L16_N6),
    ("q4kg_l16_n7", Q4KG_L16_N7),
    ("q4kg_l16_n8", Q4KG_L16_N8),
    ("q4kg_l32_n1", Q4KG_L32_N1),
    ("q4kg_l32_n2", Q4KG_L32_N2),
    ("q4kg_l32_n3", Q4KG_L32_N3),
    ("q4kg_l32_n4", Q4KG_L32_N4),
    ("q4kg_l32_n5", Q4KG_L32_N5),
    ("q4kg_l32_n6", Q4KG_L32_N6),
    ("q4kg_l32_n7", Q4KG_L32_N7),
    ("q4kg_l32_n8", Q4KG_L32_N8),
    ("q4kg_l64_n1", Q4KG_L64_N1),
    ("q4kg_l64_n2", Q4KG_L64_N2),
    ("q4kg_l64_n3", Q4KG_L64_N3),
    ("q4kg_l64_n4", Q4KG_L64_N4),
    ("q4kg_l64_n5", Q4KG_L64_N5),
    ("q4kg_l64_n6", Q4KG_L64_N6),
    ("q4kg_l64_n7", Q4KG_L64_N7),
    ("q4kg_l64_n8", Q4KG_L64_N8),
    ("q4kg_l128_n1", Q4KG_L128_N1),
    ("q4kg_l128_n2", Q4KG_L128_N2),
    ("q4kg_l128_n3", Q4KG_L128_N3),
    ("q4kg_l128_n4", Q4KG_L128_N4),
    ("q4kg_l128_n5", Q4KG_L128_N5),
    ("q4kg_l128_n6", Q4KG_L128_N6),
    ("q4kg_l128_n7", Q4KG_L128_N7),
    ("q4kg_l128_n8", Q4KG_L128_N8),
    ("q4kg_l256_n1", Q4KG_L256_N1),
    ("q4kg_l256_n2", Q4KG_L256_N2),
    ("q4kg_l256_n3", Q4KG_L256_N3),
    ("q4kg_l256_n4", Q4KG_L256_N4),
    ("q4kg_l256_n5", Q4KG_L256_N5),
    ("q4kg_l256_n6", Q4KG_L256_N6),
    ("q4kg_l256_n7", Q4KG_L256_N7),
    ("q4kg_l256_n8", Q4KG_L256_N8),
];

fn q4kg_lpr(cols: usize) -> Option<usize> {
    let nb = cols / 32;
    if nb == 0 || nb % 8 != 0 || nb > 256 {
        return None;
    }
    let mut lpr = 8usize;
    while lpr * 2 <= 256 && nb % (lpr * 2) == 0 {
        lpr *= 2;
    }
    Some(lpr)
}

fn q4kg_pipe(cols: usize, n: usize) -> Option<(&'static str, usize)> {
    if n == 0 || n > 8 {
        return None;
    }
    let lpr = q4kg_lpr(cols)?;
    let li = match lpr {
        8 => 0,
        16 => 1,
        32 => 2,
        64 => 3,
        128 => 4,
        256 => 5,
        _ => return None,
    };
    Q4KG_PIPES.get(li * 8 + n - 1).map(|(name, _)| (*name, lpr))
}

const MVIQ6_PIPES: [(&str, &[u8]); 48] = [
    ("mviq6_l8_n1", MVIQ6_L8_N1), ("mviq6_l8_n2", MVIQ6_L8_N2), ("mviq6_l8_n3", MVIQ6_L8_N3), ("mviq6_l8_n4", MVIQ6_L8_N4),
    ("mviq6_l8_n5", MVIQ6_L8_N5), ("mviq6_l8_n6", MVIQ6_L8_N6), ("mviq6_l8_n7", MVIQ6_L8_N7), ("mviq6_l8_n8", MVIQ6_L8_N8),
    ("mviq6_l16_n1", MVIQ6_L16_N1), ("mviq6_l16_n2", MVIQ6_L16_N2), ("mviq6_l16_n3", MVIQ6_L16_N3), ("mviq6_l16_n4", MVIQ6_L16_N4),
    ("mviq6_l16_n5", MVIQ6_L16_N5), ("mviq6_l16_n6", MVIQ6_L16_N6), ("mviq6_l16_n7", MVIQ6_L16_N7), ("mviq6_l16_n8", MVIQ6_L16_N8),
    ("mviq6_l32_n1", MVIQ6_L32_N1), ("mviq6_l32_n2", MVIQ6_L32_N2), ("mviq6_l32_n3", MVIQ6_L32_N3), ("mviq6_l32_n4", MVIQ6_L32_N4),
    ("mviq6_l32_n5", MVIQ6_L32_N5), ("mviq6_l32_n6", MVIQ6_L32_N6), ("mviq6_l32_n7", MVIQ6_L32_N7), ("mviq6_l32_n8", MVIQ6_L32_N8),
    ("mviq6_l64_n1", MVIQ6_L64_N1), ("mviq6_l64_n2", MVIQ6_L64_N2), ("mviq6_l64_n3", MVIQ6_L64_N3), ("mviq6_l64_n4", MVIQ6_L64_N4),
    ("mviq6_l64_n5", MVIQ6_L64_N5), ("mviq6_l64_n6", MVIQ6_L64_N6), ("mviq6_l64_n7", MVIQ6_L64_N7), ("mviq6_l64_n8", MVIQ6_L64_N8),
    ("mviq6_l128_n1", MVIQ6_L128_N1), ("mviq6_l128_n2", MVIQ6_L128_N2), ("mviq6_l128_n3", MVIQ6_L128_N3), ("mviq6_l128_n4", MVIQ6_L128_N4),
    ("mviq6_l128_n5", MVIQ6_L128_N5), ("mviq6_l128_n6", MVIQ6_L128_N6), ("mviq6_l128_n7", MVIQ6_L128_N7), ("mviq6_l128_n8", MVIQ6_L128_N8),
    ("mviq6_l256_n1", MVIQ6_L256_N1), ("mviq6_l256_n2", MVIQ6_L256_N2), ("mviq6_l256_n3", MVIQ6_L256_N3), ("mviq6_l256_n4", MVIQ6_L256_N4),
    ("mviq6_l256_n5", MVIQ6_L256_N5), ("mviq6_l256_n6", MVIQ6_L256_N6), ("mviq6_l256_n7", MVIQ6_L256_N7), ("mviq6_l256_n8", MVIQ6_L256_N8),
];

fn mviq6_pipe(cols: usize, n: usize) -> Option<&'static str> {
    if n == 0 || n > 8 || cols % 256 != 0 {
        return None;
    }
    let li = match cols / 32 {
        8 => 0,
        16 => 1,
        32 => 2,
        64 => 3,
        128 => 4,
        256 => 5,
        _ => return None,
    };
    MVIQ6_PIPES.get(li * 8 + n - 1).map(|(name, _)| *name)
}

pub fn mm_q6k(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize, x_stride: usize) -> bool {
    let pipe = match mviq6_pipe(w.cols, n) {
        Some(p) => p,
        None => return false,
    };
    if g.mvi_q == 0 || w.kind != "mv_q6k" || x_stride % 4 != 0 || !g.dot8 {
        return false;
    }
    let nb = w.cols / 32;
    let rps = 256 / nb;
    let use_cache = std::env::var("LMX_NOQ8C").is_err();
    let hit = if use_cache { g.mvi_cache.filter(|c| c.0 == x && c.1 == x_stride && c.2 == w.cols && c.3 == n) } else { None };
    let (q, d) = if let Some(c) = hit {
        (c.4, c.5)
    } else {
        let k = g.mvi_next % MVI_RING;
        g.mvi_next += 1;
        let (q, d, s) = (g.mvi_q + k * MVI_SLOT, g.mvi_d + k * MVI_YSLOT, g.mvi_s + k * MVI_YSLOT);
        let p = Push::new().addr(x).addr(q).addr(d).addr(s).u32(w.cols as u32).u32((n * nb) as u32).u32(x_stride as u32);
        g.dispatch("q8rows", &p, (n * nb).div_ceil(32) as u32);
        g.barrier();
        if use_cache {
            g.mvi_cache = Some((x, x_stride, w.cols, n, q, d, s));
        }
        (q, d)
    };
    let p = Push::new().addr(w.qs).addr(0).addr(q).addr(d).addr(y).u32(w.cols as u32).u32(w.rows as u32).u32(n as u32).u32(w.rows as u32);
    g.tag_shape(pipe, w.rows, w.cols);
    static KQG: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let cap = *KQG.get_or_init(|| std::env::var("LMX_KQVG").or_else(|_| std::env::var("LMX_MVIG")).ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(896).max(1));
    g.dispatch(pipe, &p, w.rows.div_ceil(rps).min(cap as usize) as u32);
    true
}

pub fn mm_int8(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize, x_stride: usize) -> bool {
    if nomvi() {
        return false;
    }
    let (pipe, rps) = match mvi_pipe(w.cols, n) {
        Some(p) => p,
        None => return false,
    };
    if g.mvi_q == 0 || w.kind != "mv_q8" || x_stride % 4 != 0 {
        return false;
    }
    let nb = w.cols / 32;
    let use_cache = std::env::var("LMX_NOQ8C").is_err();
    let hit = if use_cache { g.mvi_cache.filter(|c| c.0 == x && c.1 == x_stride && c.2 == w.cols && c.3 == n) } else { None };
    let (q, d) = if let Some(c) = hit {
        (c.4, c.5)
    } else {
        let k = g.mvi_next % MVI_RING;
        g.mvi_next += 1;
        let (q, d, s) = (g.mvi_q + k * MVI_SLOT, g.mvi_d + k * MVI_YSLOT, g.mvi_s + k * MVI_YSLOT);
        let p = Push::new().addr(x).addr(q).addr(d).addr(s).u32(w.cols as u32).u32((n * nb) as u32).u32(x_stride as u32);
        g.dispatch("q8rows", &p, (n * nb).div_ceil(32) as u32);
        g.barrier();
        if use_cache {
            g.mvi_cache = Some((x, x_stride, w.cols, n, q, d, s));
        }
        (q, d)
    };
    let p = Push::new().addr(w.qs).addr(w.sc).addr(q).addr(d).addr(y).u32(w.cols as u32).u32(w.rows as u32).u32(n as u32).u32(w.rows as u32);
    g.tag_shape(pipe, w.rows, w.cols);
    static MVIG: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let cap = *MVIG.get_or_init(|| std::env::var("LMX_MVIG").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(224).max(1));
    g.dispatch(pipe, &p, w.rows.div_ceil(rps).min(cap as usize) as u32);
    true
}

pub fn mm_q4k(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize, x_stride: usize) -> bool {
    let (pipe, lpr) = match q4kg_pipe(w.cols, n) {
        Some(v) => v,
        None => return false,
    };
    if g.mvi_q == 0 || w.kind != "mv_q4k" || x % 16 != 0 || x_stride % 4 != 0 {
        return false;
    }
    let nb = w.cols / 32;
    let rps = 256 / lpr;
    let use_cache = std::env::var("LMX_NOQ8C").is_err();
    let hit = if use_cache { g.mvi_cache.filter(|c| c.0 == x && c.1 == x_stride && c.2 == w.cols && c.3 == n) } else { None };
    let (q, d, s) = if let Some(c) = hit {
        (c.4, c.5, c.6)
    } else {
        let k = g.mvi_next % MVI_RING;
        g.mvi_next += 1;
        let (q, d, s) = (g.mvi_q + k * MVI_SLOT, g.mvi_d + k * MVI_YSLOT, g.mvi_s + k * MVI_YSLOT);
        let p = Push::new().addr(x).addr(q).addr(d).addr(s).u32(w.cols as u32).u32((n * nb) as u32).u32(x_stride as u32);
        g.dispatch("q8rows", &p, (n * nb).div_ceil(32) as u32);
        g.barrier();
        if use_cache {
            g.mvi_cache = Some((x, x_stride, w.cols, n, q, d, s));
        }
        (q, d, s)
    };
    let p = Push::new().addr(w.qs).addr(0).addr(q).addr(d).addr(s).addr(y)
        .u32(w.cols as u32).u32(w.rows as u32).u32(n as u32).u32(w.rows as u32);
    g.tag_shape(pipe, w.rows, w.cols);
    static Q4KG: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let cap = *Q4KG.get_or_init(|| std::env::var("LMX_MVIG").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(224).max(1));
    g.dispatch(pipe, &p, w.rows.div_ceil(rps).min(cap as usize) as u32);
    true
}

pub fn mm_kq(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize, x_stride: usize, first_row: usize, rows: usize, accumulate: bool, alpha: f32) -> bool {
    static MVIG: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    if !crate::kq::kq5_native() || !g.dot8 || g.mvi_q == 0 || !crate::kq::is_native(w.kind)
        || n == 0 || n > 8 || x_stride % 4 != 0 || w.cols % 256 != 0 || w.cols > 8192
    {
        return false;
    }
    let nb = w.cols / 32;
    let lpr = if nb <= 64 { 64u32 } else if nb <= 128 { 128u32 } else { 256u32 };
    let li = match lpr { 64 => 0usize, 128 => 1, _ => 2 };
    let fi = if w.kind == "mv_q5k" { 0usize } else { 1 };
    let pipe = KQV[(fi * 3 + li) * 8 + (n - 1)].0;
    let use_cache = std::env::var("LMX_NOQ8C").is_err();
    let hit = if use_cache { g.mvi_cache.filter(|c| c.0 == x && c.1 == x_stride && c.2 == w.cols && c.3 == n) } else { None };
    let (q, d, s) = if let Some(c) = hit {
        (c.4, c.5, c.6)
    } else {
        let k = g.mvi_next % MVI_RING;
        g.mvi_next += 1;
        let (q, d, s) = (g.mvi_q + k * MVI_SLOT, g.mvi_d + k * MVI_YSLOT, g.mvi_s + k * MVI_YSLOT);
        let p = Push::new().addr(x).addr(q).addr(d).addr(s).u32(w.cols as u32).u32((n * nb) as u32).u32(x_stride as u32);
        g.dispatch("q8rows", &p, (n * nb).div_ceil(32) as u32);
        g.barrier();
        if use_cache {
            g.mvi_cache = Some((x, x_stride, w.cols, n, q, d, s));
        }
        (q, d, s)
    };
    let p = Push::new()
        .addr(w.qs)
        .addr(q)
        .addr(d)
        .addr(s)
        .addr(y)
        .u32(w.cols as u32)
        .u32(rows as u32)
        .u32(n as u32)
        .u32(w.rows as u32)
        .u32(first_row as u32)
        .u32(accumulate as u32)
        .f32(alpha);
    g.tag_shape(pipe, w.rows, w.cols);
    let cap = *MVIG.get_or_init(|| std::env::var("LMX_MVIG").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(224).max(1));
    let rps = 256 / lpr as usize;
    g.dispatch(pipe, &p, rows.div_ceil(rps).min(cap as usize) as u32);
    true
}

pub fn mm_kq_tiled(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize, x_stride: usize) -> bool {
    if !crate::kq::kq5_native() || !g.dot8 || !crate::kq::is_native(w.kind)
        || n <= 8 || x_stride % 4 != 0 || w.cols % 256 != 0
    {
        return false;
    }
    let words = n * (w.cols / 4);
    if g.ensure_mm8(words, true).is_err() {
        return false;
    }
    let nb = w.cols / 32;
    let (q1, d1, s) = (g.mm8_q, g.mm8_d, g.mm8_s);
    let use_cache = std::env::var("LMX_NOQ8C").is_err();
    const KQ8_TAG: u64 = 1 << 63;
    let key = (x ^ KQ8_TAG, x_stride, w.cols, n);
    let hit = use_cache && g.mm8_s_valid && g.mm8_cache == Some(key);
    if !hit {
        let p = Push::new().addr(x).addr(q1).addr(d1).addr(s)
            .u32(w.cols as u32).u32((n * nb) as u32).u32(x_stride as u32);
        g.dispatch("q8rows", &p, (n * nb).div_ceil(32) as u32);
        g.barrier();
        if use_cache {
            g.mm8_cache = Some(key);
            g.mm8_s_valid = true;
        }
    }
    let (pipe, tiles) = match (w.kind, n <= 32) {
        ("mv_q5k", true) => ("kqm8_32_q5k", 32usize),
        ("mv_q5k", false) => ("kqm8_64_q5k", 64usize),
        ("mv_iq4xs", true) => ("kqm8_32_iq4xs", 32usize),
        _ => ("kqm8_64_iq4xs", 64usize),
    };
    let row_bytes = (w.cols / 256) * crate::kq::block_bytes(crate::kq::format_id(w.kind));
    let p = Push::new()
        .addr(w.qs)
        .addr(q1)
        .addr(d1)
        .addr(s)
        .addr(y)
        .u32(w.cols as u32)
        .u32(w.rows as u32)
        .u32(n as u32)
        .u32(w.rows as u32)
        .u32(row_bytes as u32);
    g.tag_shape(pipe, w.rows, w.cols);
    g.dispatch2(pipe, &p, w.rows.div_ceil(16) as u32, n.div_ceil(tiles) as u32);
    true
}

pub fn mm_tiled(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize, x_stride: usize, y_stride: usize, accumulate: bool) {
    g.tag_shape("mm", w.rows, w.cols);
    let push = Push::new()
        .addr(w.qs)
        .addr(w.sc)
        .addr(x)
        .addr(y)
        .u32(w.cols as u32)
        .u32(w.rows as u32)
        .u32(n as u32)
        .u32(x_stride as u32)
        .u32(y_stride as u32)
        .u32(kind_id(w.kind))
        .u32(accumulate as u32)
        .f32(1.0);
    let (gx, gy) = (w.rows.div_ceil(64), n.div_ceil(64));
    let mut y0 = 0usize;
    while y0 < gy {
        let cnt = (gy - y0).min(65535);
        let p = Push::new()
            .addr(w.qs)
            .addr(w.sc)
            .addr(x + (y0 * 64 * x_stride * 4) as u64)
            .addr(y + (y0 * 64 * y_stride * 4) as u64)
            .u32(w.cols as u32)
            .u32(w.rows as u32)
            .u32((n - y0 * 64).min(cnt * 64) as u32)
            .u32(x_stride as u32)
            .u32(y_stride as u32)
            .u32(kind_id(w.kind))
            .u32(accumulate as u32)
            .f32(1.0);
        g.dispatch2(if w.kind == "mv_q4r" { "ds_mm" } else { "mm" }, if y0 == 0 && cnt == gy { &push } else { &p }, gx as u32, cnt as u32);
        y0 += cnt;
    }
}

pub fn mm(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize, x_stride: usize) {
    if w.kind == "mv_q6k" {
        let mut c = 0;
        while c < n {
            let cnt = (n - c).min(8);
            if !mm_q6k(g, w, x + (c * x_stride * 4) as u64, y + (c * w.rows * 4) as u64, cnt, x_stride) {
                panic!("mv_q6k: no matching Q6_K GEMV pipeline (cols={}, n={cnt})", w.cols);
            }
            c += cnt;
        }
        return;
    }
    if w.kind == "mv_q40" {
        mm_tiled(g, w, x, y, n, x_stride, w.rows, false);
        return;
    }
    static OLDN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static OLDB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static Q4KOLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static OLDMV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if w.kind == "mv_q4k"
        && !*Q4KOLD.get_or_init(|| std::env::var("LMX_Q4K_OLD").is_ok())
        && !(n == 1 && *OLDMV.get_or_init(|| std::env::var("LMX_OLDMV").is_ok()))
        && !(n <= 8 && *OLDB.get_or_init(|| std::env::var("LMX_OLDMVB").is_ok()))
        && mm_q4k(g, w, x, y, n, x_stride)
    {
        return;
    }
    if crate::kq::is_native(w.kind) {
        let ok = if n <= 8 { mm_kq(g, w, x, y, n, x_stride, 0, w.rows, false, 1.0) } else { mm_kq_tiled(g, w, x, y, n, x_stride) };
        if !ok {
            panic!("{}: no matching native K-quant kernel (cols={}, n={n})", w.kind, w.cols);
        }
        return;
    }
    if n == 1 {
        mv(g, w, x, y, 0, w.rows, false, 1.0);
        return;
    }
    let kid = kind_id(w.kind);
    if kid == 0 && mm_int8(g, w, x, y, n, x_stride) {
        return;
    }
    static MM8ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if kid == 0
        && n > 8
        && g.dot8
        && (x_stride % 4 == 0 || std::env::var("LMX_MM8X").is_ok())
        && w.cols % 128 == 0
        && x % 16 == 0
        && *MM8ON.get_or_init(|| {
            std::env::var("LMX_NOMM8").is_err() && std::env::var("LMX_MM8").map(|v| v != "0").unwrap_or(true)
        })
    {
        let words = n * (w.cols / 4);
        if g.ensure_mm8(words, false).is_ok() {
            let nb = w.cols / 32;
            let (q1, d1, q2, d2) = (g.mm8_q, g.mm8_d, g.mm8_q2, g.mm8_d2);
            let use_cache = std::env::var("LMX_NOQ8C").is_err();
            let hit = if use_cache { g.mm8_cache == Some((x, x_stride, w.cols, n)) } else { false };
            if !hit {
                let p = Push::new().addr(x).addr(q1).addr(d1).addr(q2).addr(d2).u32(w.cols as u32).u32((n * nb) as u32).u32(x_stride as u32);
                g.dispatch("q8rows2", &p, (n * nb).div_ceil(64) as u32);
                g.barrier();
                if use_cache {
                    g.mm8_cache = Some((x, x_stride, w.cols, n));
                }
                g.mm8_s_valid = false;
            }
            let mode = std::env::var("LMX_MM8S").unwrap_or_default();
            let small = match mode.as_str() {
                "1" | "all" => true,
                "0" | "old" => false,
                _ => w.rows <= 1024,
            };
            let short = n <= 32 && mode != "old" && mode != "no32";
            let p = Push::new().addr(w.qs).addr(w.sc).addr(q1).addr(d1).addr(q2).addr(d2).addr(y).u32(w.cols as u32).u32(w.rows as u32).u32(n as u32).u32(w.rows as u32);
            if short && small {
                g.tag_shape("mm8s32", w.rows, w.cols);
                g.dispatch2("mm8s32", &p, w.rows.div_ceil(16) as u32, n.div_ceil(32) as u32);
            } else if short {
                g.tag_shape("mm8t", w.rows, w.cols);
                g.dispatch2("mm8t", &p, w.rows.div_ceil(64) as u32, n.div_ceil(32) as u32);
            } else if small {
                g.tag_shape("mm8s", w.rows, w.cols);
                g.dispatch2("mm8s", &p, w.rows.div_ceil(16) as u32, n.div_ceil(64) as u32);
            } else {
                g.tag_shape("mm8", w.rows, w.cols);
                g.dispatch2("mm8", &p, w.rows.div_ceil(64) as u32, n.div_ceil(64) as u32);
            }
            return;
        }
    }
    if n <= 8 && w.cols % 256 == 0 && !*OLDB.get_or_init(|| std::env::var("LMX_OLDMVB").is_ok()) {
        let vecx = x % 16 == 0 && x_stride % 4 == 0;
        let (pipe, rpw) = match kid {
            0 => (if vecx { "mvb_q8" } else { "mvb_q8_s" }, 32),
            1 => (if vecx { "mvb_bf" } else { "mvb_bf_s" }, 64),
            2 => (if vecx { "mvb_f32" } else { "mvb_f32_s" }, 32),
            _ => (if vecx { "mvb_q4k" } else { "mvb_q4k_s" }, 32),
        };
        let wg_rows = w.rows.div_ceil(rpw);
        let chunks = w.cols / 512;
        let mut splits = 1usize;
        if chunks > 1 {
            splits = (MM_TARGET_WG.div_ceil(wg_rows)).min(chunks).min((MM_PART as usize / 4) / (8 * w.rows)).max(1);
        }
        let split_cols = chunks.max(1).div_ceil(splits) * 512;
        let splits = w.cols.div_ceil(split_cols);
        let push = Push::new()
            .addr(w.qs)
            .addr(w.sc)
            .addr(x)
            .addr(if splits > 1 { g.mm_part } else { y })
            .u32(w.cols as u32)
            .u32(w.rows as u32)
            .u32(n as u32)
            .u32(x_stride as u32)
            .u32(w.rows as u32)
            .u32(kid)
            .u32(split_cols.max(512) as u32)
            .u32((8 * w.rows) as u32);
        g.tag_shape(pipe, w.rows, w.cols);
        g.dispatch2(pipe, &push, wg_rows as u32, splits as u32);
        if splits > 1 {
            g.barrier();
            let p = Push::new().addr(g.mm_part).addr(y).u32((n * w.rows) as u32).u32(splits as u32).u32((8 * w.rows) as u32);
            g.dispatch("mred", &p, (n * w.rows).div_ceil(256) as u32);
        }
        return;
    }
    if n <= 8 && w.rows >= 2048 && w.cols >= 1024 && !*OLDN.get_or_init(|| std::env::var("LMX_OLDMVN").is_ok()) {
        let mut k0 = 0;
        while k0 < n {
            let cnt = (n - k0).min(4);
            let push = Push::new()
                .addr(w.qs)
                .addr(w.sc)
                .addr(x + (k0 * x_stride * 4) as u64)
                .addr(y + (k0 * w.rows * 4) as u64)
                .u32(w.cols as u32)
                .u32(w.rows as u32)
                .u32(cnt as u32)
                .u32(x_stride as u32)
                .u32(w.rows as u32)
                .u32(kind_id(w.kind))
                .u32(0)
                .f32(1.0);
            g.dispatch("mvn4", &push, w.rows.div_ceil(16) as u32);
            k0 += cnt;
        }
        return;
    }
    if n <= 8 {
        let push = Push::new()
            .addr(w.qs)
            .addr(w.sc)
            .addr(x)
            .addr(y)
            .u32(w.cols as u32)
            .u32(w.rows as u32)
            .u32(n as u32)
            .u32(x_stride as u32)
            .u32(w.rows as u32)
            .u32(kind_id(w.kind))
            .u32(0)
            .f32(1.0);
        g.dispatch("mvn", &push, w.rows as u32);
        return;
    }
    let push = Push::new()
        .addr(w.qs)
        .addr(w.sc)
        .addr(x)
        .addr(y)
        .u32(w.cols as u32)
        .u32(w.rows as u32)
        .u32(n as u32)
        .u32(x_stride as u32)
        .u32(w.rows as u32)
        .u32(kind_id(w.kind))
        .u32(0)
        .f32(1.0);
    g.tag_shape("mm", w.rows, w.cols);
    g.dispatch2("mm", &push, w.rows.div_ceil(64) as u32, n.div_ceil(64) as u32);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4kg_selects_valid_pipes() {
        for (cols, lpr) in [(256, 8), (512, 16), (1024, 32), (2048, 64), (4096, 128), (8192, 256)] {
            assert_eq!(q4kg_lpr(cols), Some(lpr));
            for n in 1..=8 {
                let (name, got) = q4kg_pipe(cols, n).unwrap();
                assert_eq!(got, lpr);
                assert_eq!(name, format!("q4kg_l{lpr}_n{n}"));
            }
        }
        assert_eq!(q4kg_lpr(12288), None);
        assert_eq!(q4kg_lpr(384), None);
        assert!(q4kg_pipe(2048, 9).is_none());
    }
}

#[cfg(test)]
mod q6k_tests {
    fn rd32(b: &[u8], o: usize) -> u32 {
        u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
    }

    fn load_w(b: &[u8], base: usize, i: usize, sh: u32) -> u32 {
        let w = base + i;
        let a = rd32(b, 4 * w);
        if sh == 0 { a } else { (a >> sh) | (rd32(b, 4 * (w + 1)) << (32 - sh)) }
    }

    /// Scalar mirror of mviq6.glsl for one 32-column lane of one row.
    fn lane_q6k(b: &[u8], lane: usize) -> ([i32; 32], f32, [f32; 2]) {
        let c0 = lane * 32;
        let sbase = (c0 / 256) * 210;
        let co = c0 % 256;
        let hf = co >> 7;
        let oo = co - hf * 128;
        let g = oo >> 5;
        let nib = if g & 2 != 0 { 4 } else { 0 };
        let qhs = 2 * g;
        let wbase = sbase;
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([b[wbase + 208], b[wbase + 209]]));
        let scb = wbase + 192 + (co >> 4);
        let sr = [b[scb] as i8 as f32, b[scb + 1] as i8 as f32];
        let qlb = wbase + hf * 64 + (g & 1) * 32 + (oo & 31);
        let qhb = wbase + 128 + hf * 32 + (oo & 31);
        let shlr = (qlb & 3) * 8;
        let shhr = (qhb & 3) * 8;
        let mut q6 = [0i32; 32];
        for k in 0..8 {
            let qlw = load_w(b, qlb >> 2, k, shlr as u32);
            let qhw = load_w(b, qhb >> 2, k, shhr as u32);
            for e in 0..4 {
                let shift = 8 * e;
                let v = ((qlw >> (nib + shift)) & 15) | (((qhw >> (qhs + shift)) & 3) << 4);
                q6[4 * k + e] = v as i32 - 32;
            }
        }
        (q6, d, sr)
    }

    #[test]
    fn q6k_scalar_matches_quant_dequant() {
        let cols = 512usize;
        let row_bytes = cols / 256 * 210;
        let mut state = 0x1234_5678u32;
        let mut b = vec![0u8; row_bytes];
        for v in &mut b {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (state >> 24) as u8;
        }
        for sb in 0..2 {
            let fp16 = if sb == 0 { 0x3000u16 } else { 0x2c00u16 }; // 0.125, 0.0625
            let off = sb * 210 + 208;
            b[off] = fp16 as u8;
            b[off + 1] = (fp16 >> 8) as u8;
        }
        let mut want = vec![0f32; cols];
        crate::quant::dequantize(14, &b, cols, &mut want).unwrap();
        for lane in 0..(cols / 32) {
            let (q6, d, sr) = lane_q6k(&b, lane);
            for j in 0..32 {
                let got = d * sr[j / 16] * q6[j] as f32;
                let e = want[lane * 32 + j];
                assert!((got - e).abs() <= 1e-6 * e.abs().max(1e-4), "lane {lane} j {j}: {got} vs {e}");
            }
        }
    }

    #[test]
    fn q6k_q8_dot_matches_dequant_dot() {
        let cols = 512usize;
        let row_bytes = cols / 256 * 210;
        let mut state = 0x9e37_79b9u32;
        let mut b = vec![0u8; row_bytes];
        for v in &mut b {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (state >> 24) as u8;
        }
        let off = 208;
        b[off] = 0x00;
        b[off + 1] = 0x30; // 0.125
        b[210 + 208] = 0x00;
        b[210 + 209] = 0x30;
        let mut want = vec![0f32; cols];
        crate::quant::dequantize(14, &b, cols, &mut want).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.7713).sin() * 0.5) + ((i % 7) as f32 - 3.0) * 0.05).collect();
        let nb = cols / 32;
        let mut xq = vec![0i8; cols];
        let mut xs = vec![0f32; nb];
        for blk in 0..nb {
            let chunk = &x[blk * 32..blk * 32 + 32];
            let amax = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let dd = amax / 127.0;
            xs[blk] = dd;
            for (i, v) in chunk.iter().enumerate() {
                xq[blk * 32 + i] = if dd > 0.0 { (v / dd).round().clamp(-127.0, 127.0) as i8 } else { 0 };
            }
        }
        let mut got = 0f64;
        let mut exact = 0f64;
        for lane in 0..nb {
            let (q6, d, sr) = lane_q6k(&b, lane);
            let mut d0 = 0i32;
            let mut d1 = 0i32;
            for j in 0..32 {
                if j < 16 { d0 += q6[j] * xq[lane * 32 + j] as i32; } else { d1 += q6[j] * xq[lane * 32 + j] as i32; }
                exact += want[lane * 32 + j] as f64 * (xq[lane * 32 + j] as f64 * xs[lane] as f64);
            }
            got += ((d0 as f32 * sr[0] + d1 as f32 * sr[1]) * d * xs[lane]) as f64;
        }
        assert!((got - exact).abs() <= 1e-5 * exact.abs().max(1e-3), "q8 dot {got} vs {exact}");
    }
}
