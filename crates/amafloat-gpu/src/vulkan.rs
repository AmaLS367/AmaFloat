//! Vulkan backend (ash): device setup, buffers, pipelines and kernel dispatch.
//!
//! Requirements: Vulkan 1.1, subgroup basic + shuffle ops in compute shaders,
//! `shaderInt64`, and a subgroup size of 32 (requested through subgroup size
//! control where the size varies, e.g. Intel / AMD RDNA) or >= 32 (AMD GCN wave64).

use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CStr, c_char},
    sync::{Arc, Mutex},
    time::Instant,
};

use amafloat_core::hgemv::{Hgemv8Layout, HgemvLayout};
use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use bytemuck::{Pod, Zeroable};

use crate::{NT, OutMode, ROWS, WPB, check_shape, half_xs};

macro_rules! spv {
    ($name:literal) => {
        (
            $name,
            [
                include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/", $name, "_dp.spv")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/", $name, "_u64.spv")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/", $name, "_u64_dp.spv")).as_slice(),
            ],
        )
    };
}

/// (kernel, SPIR-V builds indexed by `u64 as usize * 2 + denorm_preserve as usize`)
const SHADERS: &[(&str, [&[u8]; 4])] = &[
    spv!("hgemv"),
    spv!("hgemv_hx"),
    spv!("pgemv"),
    spv!("pgemv_hx"),
    spv!("hgemv8_lb8"),
    spv!("hgemv8_lb10"),
    spv!("hgemv8_lb12"),
    spv!("pgemv8"),
    spv!("dequant"),
    spv!("gather"),
    spv!("op_gemv"),
    spv!("op_gemv_hz"),
    spv!("op_gemv_xg"),
    spv!("op_gemv_hz_xg"),
    spv!("op_gemv_t4"),
    spv!("op_gemv_hz_t4"),
    spv!("op_gemv_t2"),
    spv!("op_gemv_hz_t2"),
    spv!("op_df_rmsnorm"),
    spv!("op_df_gather"),
    spv!("op_df_conv"),
    spv!("op_df_norm_rope"),
    spv!("op_df_silu_mul"),
    spv!("op_df_attn"),
    spv!("op_df_merge"),
    spv!("op_df_topk"),
    spv!("op_df_select"),
    spv!("op_df_tobf"),
    spv!("op_tts_conv"),
    spv!("op_tts_snake"),
    spv!("op_attn_std"),
    spv!("op_attn_std_kvz"),
    spv!("op_misc"),
    spv!("op_delta"),
    spv!("op_q4"),
    spv!("op_q4_kvz"),
    spv!("op_moe"),
    spv!("op_moe_hz"),
    spv!("op_gemm"),
    spv!("op_gemv_pfs"),
    spv!("op_gemv_pff"),
    spv!("op_dequant"),
];

/// Kernels of shaders/ops.comp: buffer device addresses, push constants [`OpPush`],
/// no descriptor sets.
fn is_op_kernel(k: &str) -> bool {
    k.starts_with("op_")
}

/// Bindings of every kernel (see shaders/amafloat.comp).
const BINDINGS: u32 = 8;

struct Inner {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
}

impl Drop for Inner {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// A device buffer. Freed on drop.
pub struct Buffer {
    pub buf: vk::Buffer,
    mem: vk::DeviceMemory,
    pub size: u64,
    /// Device address (0 without bufferDeviceAddress).
    pub addr: u64,
    /// Host mapping of a host-visible buffer (0: none), persistent.
    map: usize,
    inner: Arc<Inner>,
}

impl Buffer {
    /// The host mapping of a buffer from [`Vulkan::alloc_host`].
    pub fn host(&self) -> Option<&[u8]> {
        (self.map != 0).then(|| unsafe { std::slice::from_raw_parts(self.map as *const u8, self.size as usize) })
    }
    pub fn host_mut(&mut self) -> Option<&mut [u8]> {
        (self.map != 0).then(|| unsafe { std::slice::from_raw_parts_mut(self.map as *mut u8, self.size as usize) })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.inner.device.destroy_buffer(self.buf, None);
            self.inner.device.free_memory(self.mem, None);
        }
    }
}

/// Largest staging buffer [`Vulkan::write_new`] keeps; larger uploads go in pieces.
const STAGE: u64 = 64 << 20;

/// Push constants (layout of `P` in the shader).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, Pod, Zeroable)]
pub struct Push {
    pub n: i32,
    pub k: i32,
    pub s: i32,
    pub mode: i32,
    pub has_scale: i32,
    pub num_ids: i32,
    pub scale: f32,
    pub pad: i32,
}

/// One kernel launch; unused bindings get a dummy buffer.
pub struct Dispatch<'a> {
    pub kernel: &'static str,
    /// Specialization constant 0: x staging length (floats or bf16), 0 if unused.
    pub xs_len: u32,
    pub bufs: [Option<&'a Buffer>; BINDINGS as usize],
    pub push: Push,
    pub groups: u32,
}

/// Huffman BF16 matrix in device memory ([`HgemvLayout`], rows = 4, lb = 8).
pub struct HgemvGpu {
    pub n: usize,
    pub k: usize,
    pub slices: usize,
    pub stream: Buffer,
    pub off: Buffer,
    pub lo: Buffer,
    pub lut: Buffer,
}

/// Huffman 8-bit matrix in device memory ([`Hgemv8Layout`], rows = 4, lb = 8, 10 or 12).
pub struct Hgemv8Gpu {
    pub n: usize,
    pub k: usize,
    pub slices: usize,
    pub lb: u32,
    pub stream: Buffer,
    pub off: Buffer,
    pub lut: Buffer,
    pub val_lut: Buffer,
}

pub struct Vulkan {
    inner: Arc<Inner>,
    pdev: vk::PhysicalDevice,
    queue: vk::Queue,
    pool: vk::CommandPool,
    // Submissions are synchronous and Vulkan is !Sync: these are idle between calls.
    transfer: vk::CommandBuffer,
    fence: vk::Fence,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    /// Device name.
    pub name: String,
    /// ns per timestamp tick.
    pub timestamp_period: f64,
    /// Mask of the queue's valid timestamp bits.
    timestamp_mask: u64,
    /// `maxStorageBufferRange`: the largest buffer a dispatch can bind.
    pub max_storage_range: u64,
    /// Multiprocessors / compute units (NV / AMD extensions), else a guess.
    pub cores: u32,
    /// Max shared memory per workgroup.
    pub max_shared: u32,
    /// f32 denormals kept (else flushed, as NVIDIA does): pass `!denorm_preserve`
    /// as `ftz` to the [`crate::reference`] functions.
    pub denorm_preserve: bool,
    /// Kernels built with 64-bit stream buffers.
    pub u64_streams: bool,
    /// Require subgroup size 32 on pipelines.
    require_32: bool,
    stats: bool,
    set_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    modules: HashMap<&'static str, vk::ShaderModule>,
    pipelines: RefCell<HashMap<(&'static str, [u32; 3]), vk::Pipeline>>,
    dummy: Buffer,
    /// Staging buffer of [`Vulkan::write_new`], kept between uploads (at most `STAGE` bytes).
    stage: RefCell<Option<Buffer>>,
    /// bufferDeviceAddress, scalar layout and 16-bit storage: the ops.comp kernels run.
    pub ops: bool,
    op_layout: vk::PipelineLayout,
    /// Memory heaps: (size, device local) and memory types (flags, heap).
    pub heaps: Vec<(u64, bool)>,
    /// Host-visible memory that is also device local covers most of RAM (unified memory,
    /// resizable BAR): prefer it for host-visible allocations.
    pub unified: bool,
    pub vendor_id: u32,
    dpools: RefCell<Vec<vk::DescriptorPool>>,
}

/// Names of the Vulkan devices, in enumeration order.
pub fn devices() -> Result<Vec<String>> {
    unsafe {
        let entry = ash::Entry::load().context("loading the Vulkan loader")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
        let names = instance.enumerate_physical_devices()?.into_iter().map(|p| cstr(&instance.get_physical_device_properties(p).device_name)).collect();
        instance.destroy_instance(None);
        Ok(names)
    }
}

fn cstr(a: &[c_char]) -> String {
    unsafe { CStr::from_ptr(a.as_ptr()) }.to_string_lossy().into_owned()
}

fn has_ext(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter().any(|e| e.extension_name_as_c_str().ok() == Some(name))
}

impl Vulkan {
    /// Open device `index` (enumeration order); `None`: `AMAF_VK_DEVICE`, else the
    /// first discrete GPU, else device 0.
    pub fn new(index: Option<usize>) -> Result<Self> {
        unsafe { Self::create(index, false) }
    }

    unsafe fn create(index: Option<usize>, transfers_only: bool) -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }.context("loading the Vulkan loader")?;
        let app = vk::ApplicationInfo::default().application_name(c"amafloat").api_version(vk::API_VERSION_1_3);
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)? };
        let pdevs = unsafe { instance.enumerate_physical_devices()? };
        ensure!(!pdevs.is_empty(), "no Vulkan devices");
        let index = index.or_else(|| std::env::var("AMAF_VK_DEVICE").ok().and_then(|v| v.parse().ok()));
        let pdev = match index {
            Some(i) => *pdevs.get(i).with_context(|| format!("no Vulkan device {i} ({} found)", pdevs.len()))?,
            None => *pdevs
                .iter()
                .find(|&&p| unsafe { instance.get_physical_device_properties(p) }.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
                .unwrap_or(&pdevs[0]),
        };
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let name = cstr(&props.device_name);
        let api = props.api_version;
        ensure!(api >= vk::API_VERSION_1_1, "{name}: Vulkan 1.1 required");
        let exts = unsafe { instance.enumerate_device_extension_properties(pdev)? };

        // Subgroups.
        let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
        let mut sgc = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut nv_sm = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
        let mut amd_core = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
        let mut fc = vk::PhysicalDeviceFloatControlsProperties::default();
        let has_fc = api >= vk::API_VERSION_1_2 || has_ext(&exts, ash::khr::shader_float_controls::NAME);
        let has_sgc_ext = has_ext(&exts, ash::ext::subgroup_size_control::NAME);
        let core13 = api >= vk::API_VERSION_1_3;
        let has_nv_sm = has_ext(&exts, ash::nv::shader_sm_builtins::NAME);
        let has_amd_core = has_ext(&exts, ash::amd::shader_core_properties::NAME);
        {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
            if core13 || has_sgc_ext {
                p2 = p2.push_next(&mut sgc);
            }
            if has_fc {
                p2 = p2.push_next(&mut fc);
            }
            if has_nv_sm {
                p2 = p2.push_next(&mut nv_sm);
            }
            if has_amd_core {
                p2 = p2.push_next(&mut amd_core);
            }
            unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
        }
        ensure!(sg.supported_stages.contains(vk::ShaderStageFlags::COMPUTE), "{name}: no subgroup ops in compute shaders");
        ensure!(
            sg.supported_operations.contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::SHUFFLE),
            "{name}: subgroup shuffle not supported"
        );

        // Features.
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut fsgc = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default();
        let core12 = api >= vk::API_VERSION_1_2;
        if core13 {
            f2 = f2.push_next(&mut f13);
        } else if has_sgc_ext {
            f2 = f2.push_next(&mut fsgc);
        }
        if core12 {
            f2 = f2.push_next(&mut f12).push_next(&mut f11);
        }
        unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
        let int16 = f2.features.shader_int16 == vk::TRUE;
        let int64 = f2.features.shader_int64 == vk::TRUE;
        let ops = core12
            && f12.buffer_device_address == vk::TRUE
            && f12.scalar_block_layout == vk::TRUE
            && f11.storage_buffer16_bit_access == vk::TRUE
            && std::env::var_os("AMAF_VK_NO_OPS").is_none();
        let (ctrl, full) = if core13 {
            (f13.subgroup_size_control == vk::TRUE, f13.compute_full_subgroups == vk::TRUE)
        } else {
            (fsgc.subgroup_size_control == vk::TRUE, fsgc.compute_full_subgroups == vk::TRUE)
        };
        ensure!(int64, "{name}: shaderInt64 required");
        let can_32 = ctrl
            && full
            && sgc.min_subgroup_size <= 32
            && sgc.max_subgroup_size >= 32
            && sgc.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        let require_32 = if can_32 && !(sgc.min_subgroup_size == 32 && sgc.max_subgroup_size == 32) {
            true
        } else if sg.subgroup_size >= 32 || transfers_only {
            false
        } else {
            bail!("{name}: needs subgroup size >= 32 (has {}, control {ctrl})", sg.subgroup_size)
        };

        let cores = if has_nv_sm && nv_sm.shader_sm_count > 0 {
            nv_sm.shader_sm_count
        } else if has_amd_core && amd_core.compute_units_per_shader_array > 0 {
            amd_core.shader_engine_count * amd_core.shader_arrays_per_engine_count * amd_core.compute_units_per_shader_array
        } else {
            std::env::var("AMAF_VK_CORES").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
        };

        // Queue with compute.
        let qf = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let qfi = qf
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.timestamp_valid_bits > 0)
            .with_context(|| format!("{name}: no compute queue with timestamps"))? as u32;

        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfi).queue_priorities(&prio)];
        let mut ext_names: Vec<*const c_char> = Vec::new();
        // AMAF_VK_STATS=1: print the driver's pipeline statistics (registers, ...).
        let stats = std::env::var_os("AMAF_VK_STATS").is_some() && has_ext(&exts, ash::khr::pipeline_executable_properties::NAME);
        let mut pep = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        if stats {
            ext_names.push(ash::khr::pipeline_executable_properties::NAME.as_ptr());
        }
        let denorm_preserve = has_fc && fc.shader_denorm_preserve_float32 == vk::TRUE;
        if denorm_preserve && api < vk::API_VERSION_1_2 {
            ext_names.push(ash::khr::shader_float_controls::NAME.as_ptr());
        }
        let mut en13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut ensgc = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut en12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut en11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut en_f2 = vk::PhysicalDeviceFeatures2::default().features(vk::PhysicalDeviceFeatures::default().shader_int64(true).shader_int16(int16));
        if ops {
            en12 = en12.buffer_device_address(true).scalar_block_layout(true);
            en11 = en11.storage_buffer16_bit_access(true);
            en_f2 = en_f2.push_next(&mut en12).push_next(&mut en11);
        }
        if require_32 {
            if core13 {
                en13 = en13.subgroup_size_control(true).compute_full_subgroups(true);
                en_f2 = en_f2.push_next(&mut en13);
            } else {
                ext_names.push(ash::ext::subgroup_size_control::NAME.as_ptr());
                ensgc = ensgc.subgroup_size_control(true).compute_full_subgroups(true);
                en_f2 = en_f2.push_next(&mut ensgc);
            }
        }
        if stats {
            en_f2 = en_f2.push_next(&mut pep);
        }
        let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&ext_names).push_next(&mut en_f2);
        let device = unsafe { instance.create_device(pdev, &dci, None)? };
        let queue = unsafe { device.get_device_queue(qfi, 0) };
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(qfi).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let inner = Arc::new(Inner { _entry: entry, instance, device });
        let d = &inner.device;

        let binds: Vec<_> = (0..BINDINGS)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None)? };
        let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(size_of::<Push>() as u32)];
        let sls = [set_layout];
        let pipe_layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None)? };
        let opr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(size_of::<OpPush>() as u32)];
        let op_layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&opr), None)? };
        let mut modules = HashMap::new();
        // 64-bit stream buffers: one funnel shift per code on NVIDIA (+10 % GEMV),
        // but emulated on Intel (-30 %). AMAF_VK_U64=0/1 overrides.
        let u64_streams = match std::env::var("AMAF_VK_U64").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => props.vendor_id != 0x8086,
        };
        for &(n, builds) in SHADERS {
            if is_op_kernel(n) && !ops {
                continue;
            }
            let spv = builds[u64_streams as usize * 2 + denorm_preserve as usize];
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
            modules.insert(n, unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)? });
        }

        let heaps: Vec<(u64, bool)> = mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
            .iter()
            .map(|h| (h.size, h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)))
            .collect();
        // Unified memory (iGPU, APU such as Strix Halo): a host-visible, device-local type in
        // a heap of at least half of the largest heap.
        let max_heap = heaps.iter().map(|h| h.0).max().unwrap_or(0);
        let unified = mem_props.memory_types[..mem_props.memory_type_count as usize].iter().any(|t| {
            t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE)
                && heaps[t.heap_index as usize].0 * 2 >= max_heap
        });
        let transfer = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?[0]
        };
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let mut me = Self {
            dummy: Buffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), size: 0, addr: 0, map: 0, inner: inner.clone() },
            ops,
            op_layout,
            heaps,
            unified,
            vendor_id: props.vendor_id,
            dpools: RefCell::new(Vec::new()),
            inner,
            pdev,
            queue,
            pool,
            transfer,
            fence,
            mem_props,
            name,
            timestamp_period: props.limits.timestamp_period as f64,
            timestamp_mask: u64::MAX >> (64 - qf[qfi as usize].timestamp_valid_bits.min(64)),
            max_storage_range: props.limits.max_storage_buffer_range as u64,
            cores,
            max_shared: props.limits.max_compute_shared_memory_size,
            denorm_preserve,
            u64_streams,
            require_32,
            stats,
            set_layout,
            pipe_layout,
            modules,
            pipelines: RefCell::new(HashMap::new()),
            stage: RefCell::new(None),
        };
        me.dummy = me.alloc(16)?;
        Ok(me)
    }

    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.pdev
    }

    /// Warps the device keeps busy (about 3 workgroups of 8 warps per core): pass to
    /// [`crate::suggest_slices`].
    pub fn warps(&self) -> usize {
        self.cores as usize * 3 * WPB as usize
    }

    fn mem_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32> {
        (0..self.mem_props.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(flags))
            .context("no suitable memory type")
    }

    fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, flags: vk::MemoryPropertyFlags) -> Result<Buffer> {
        self.buffer_typed(size, usage, |bits| self.mem_type(bits, flags))
    }

    fn buffer_typed(&self, size: u64, mut usage: vk::BufferUsageFlags, ty: impl FnOnce(u32) -> Result<u32>) -> Result<Buffer> {
        let d = &self.inner.device;
        let size = size.max(16).next_multiple_of(16);
        let bda = self.ops && usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER);
        if bda {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        unsafe {
            let buf = d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?;
            let req = d.get_buffer_memory_requirements(buf);
            let ti = ty(req.memory_type_bits)?;
            let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ti);
            if bda {
                ai = ai.push_next(&mut fl);
            }
            let mem = match d.allocate_memory(&ai, None) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buf, None);
                    return Err(e).with_context(|| format!("allocating {size} bytes"));
                }
            };
            d.bind_buffer_memory(buf, mem, 0)?;
            let addr = if bda { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) } else { 0 };
            // Storage buffers in host-visible memory stay mapped (staging buffers are mapped per use).
            let host = usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER)
                && self.mem_props.memory_types[ti as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
            let map = if host { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as usize } else { 0 };
            Ok(Buffer { buf, mem, size, addr, map, inner: self.inner.clone() })
        }
    }

    /// Zeroed storage buffer in host-visible, coherent memory, mapped. `device_local`:
    /// prefer a type that is also device local (unified memory, resizable BAR).
    pub fn alloc_host(&self, bytes: usize, device_local: bool) -> Result<Buffer> {
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mut b = self.buffer_typed(
            bytes as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            |bits| {
                let pick = |f: vk::MemoryPropertyFlags, not: vk::MemoryPropertyFlags| {
                    (0..self.mem_props.memory_type_count).find(|&i| {
                        let p = self.mem_props.memory_types[i as usize].property_flags;
                        bits & (1 << i) != 0 && p.contains(f) && !p.intersects(not)
                    })
                };
                let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
                let t = if device_local { pick(hv | dl, vk::MemoryPropertyFlags::empty()).or_else(|| pick(hv, dl)) } else { pick(hv, dl) };
                t.or_else(|| pick(hv, vk::MemoryPropertyFlags::empty())).context("no host-visible memory type")
            },
        )?;
        b.host_mut().unwrap().fill(0);
        Ok(b)
    }

    /// Whether `b` is in device-local memory.
    pub fn is_device_local(&self, b: &Buffer) -> bool {
        b.map == 0 || self.unified
    }

    fn staging(&self, size: u64) -> Result<Buffer> {
        self.buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    }

    /// Zeroed device-local storage buffer.
    pub fn alloc(&self, bytes: usize) -> Result<Buffer> {
        let b = self.buffer(
            bytes as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        self.one_shot(|d, cb| unsafe { d.cmd_fill_buffer(cb, b.buf, 0, vk::WHOLE_SIZE, 0) })?;
        Ok(b)
    }

    /// Device-local storage buffer, contents undefined: fill it with [`Self::write_new`].
    pub fn alloc_uninit(&self, bytes: usize) -> Result<Buffer> {
        self.buffer(
            bytes as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
    }

    /// Device-local copy of `data`.
    pub fn upload<T: Pod>(&self, data: &[T]) -> Result<Buffer> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let b = self.alloc_uninit(bytes.len())?;
        self.write_new(&[(&b, bytes)])?;
        Ok(b)
    }

    /// Set whole buffers: each to its data, then zeros to its end. All go through one staging
    /// buffer, kept for the next call, and one submit per `STAGE` bytes: a submit per buffer costs
    /// more than copying a small one.
    pub fn write_new(&self, writes: &[(&Buffer, &[u8])]) -> Result<()> {
        for &(b, data) in writes {
            self.owns(b)?;
            ensure!(data.len() as u64 <= b.size, "write past the buffer end");
        }
        for &(b, data) in writes.iter().filter(|w| w.0.map != 0) {
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), b.map as *mut u8, data.len());
                std::ptr::write_bytes((b.map as *mut u8).add(data.len()), 0, b.size as usize - data.len());
            }
        }
        let staged: Vec<_> = writes.iter().filter(|w| w.0.map == 0).collect();
        let total: u64 = staged.iter().map(|w| w.0.size).sum();
        if total == 0 {
            return Ok(());
        }
        let mut stage = self.stage.borrow_mut();
        let want = total.next_power_of_two().clamp(64 << 10, STAGE);
        if stage.as_ref().is_none_or(|s| s.size < want) {
            *stage = None; // freed before the larger one is allocated
            *stage = Some(self.staging(want)?);
        }
        let st = stage.as_ref().unwrap();
        let cap = st.size as usize;
        // Copies of the current submit: (buffer, region).
        let mut copies: Vec<(vk::Buffer, vk::BufferCopy)> = Vec::new();
        let mut used = 0;
        let d = &self.inner.device;
        let p = unsafe { d.map_memory(st.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? } as *mut u8;
        let flush = |copies: &mut Vec<(vk::Buffer, vk::BufferCopy)>| {
            let r = self.one_shot(|d, cb| copies.iter().for_each(|(b, r)| unsafe { d.cmd_copy_buffer(cb, st.buf, *b, &[*r]) }));
            copies.clear();
            r
        };
        let r = (|| {
            for &&(b, data) in &staged {
                let (mut at, size) = (0, b.size as usize);
                while at < size {
                    if used == cap {
                        flush(&mut copies)?;
                        used = 0;
                    }
                    // Buffer sizes and `cap` are multiples of 16, so every offset is too.
                    let n = (size - at).min(cap - used);
                    let from = &data[at.min(data.len())..(at + n).min(data.len())];
                    unsafe {
                        std::ptr::copy_nonoverlapping(from.as_ptr(), p.add(used), from.len());
                        std::ptr::write_bytes(p.add(used + from.len()), 0, n - from.len());
                    }
                    copies.push((b.buf, vk::BufferCopy::default().src_offset(used as u64).dst_offset(at as u64).size(n as u64)));
                    (at, used) = (at + n, used + n);
                }
            }
            flush(&mut copies)
        })();
        unsafe { d.unmap_memory(st.mem) };
        r
    }

    /// Free the staging buffer kept by [`Self::write_new`] (after loading a model).
    pub fn free_stage(&self) {
        *self.stage.borrow_mut() = None;
    }

    /// `b` was created on this device.
    fn owns(&self, b: &Buffer) -> Result<()> {
        ensure!(Arc::ptr_eq(&b.inner, &self.inner), "buffer belongs to another Vulkan device");
        Ok(())
    }

    /// Copy `data` to the start of `b`.
    pub fn write<T: Pod>(&self, b: &Buffer, data: &[T]) -> Result<()> {
        self.owns(b)?;
        let bytes: &[u8] = bytemuck::cast_slice(data);
        ensure!(bytes.len() as u64 <= b.size, "write past the buffer end");
        if bytes.is_empty() {
            return Ok(());
        }
        let st = self.staging(bytes.len() as u64)?;
        let d = &self.inner.device;
        unsafe {
            let p = d.map_memory(st.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
            d.unmap_memory(st.mem);
        }
        let region = [vk::BufferCopy::default().size(bytes.len() as u64)];
        self.one_shot(|d, cb| unsafe { d.cmd_copy_buffer(cb, st.buf, b.buf, &region) })
    }

    /// The first `len` elements of `b`.
    pub fn read<T: Pod>(&self, b: &Buffer, len: usize) -> Result<Vec<T>> {
        self.owns(b)?;
        let bytes = (len * size_of::<T>()) as u64;
        ensure!(bytes <= b.size, "read past the buffer end");
        let mut out = vec![T::zeroed(); len];
        if len == 0 {
            return Ok(out);
        }
        let st = self.staging(bytes)?;
        let region = [vk::BufferCopy::default().size(bytes)];
        self.one_shot(|d, cb| unsafe { d.cmd_copy_buffer(cb, b.buf, st.buf, &region) })?;
        let d = &self.inner.device;
        unsafe {
            let p = d.map_memory(st.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *const u8;
            std::ptr::copy_nonoverlapping(p, bytemuck::cast_slice_mut::<T, u8>(&mut out).as_mut_ptr(), bytes as usize);
            d.unmap_memory(st.mem);
        }
        Ok(out)
    }

    fn submit_wait(&self, cbs: &[vk::CommandBuffer]) -> Result<()> {
        let d = &self.inner.device;
        unsafe {
            d.reset_fences(&[self.fence])?;
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(cbs)], self.fence)?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
        }
        Ok(())
    }

    fn one_shot(&self, rec: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        let d = &self.inner.device;
        unsafe {
            // RESET_COMMAND_BUFFER on the pool allows begin to reset the completed buffer.
            let cb = self.transfer;
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            // Earlier dispatches / transfers -> this transfer (fences order execution, not memory).
            let before = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &before,
                &[],
                &[],
            );
            rec(d, cb);
            // This transfer -> later dispatches / transfers and host reads of staging.
            let after = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::HOST_READ,
            )];
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &after,
                &[],
                &[],
            );
            d.end_command_buffer(cb)?;
            self.submit_wait(&[cb])
        }
    }

    fn pipeline(&self, kernel: &'static str, xs_len: u32) -> Result<vk::Pipeline> {
        self.pipeline_spec(kernel, [xs_len.max(8), 0, 0])
    }

    fn pipeline_spec(&self, kernel: &'static str, spec_v: [u32; 3]) -> Result<vk::Pipeline> {
        let key = (kernel, spec_v);
        if let Some(&p) = self.pipelines.borrow().get(&key) {
            return Ok(p);
        }
        let module = *self.modules.get(kernel).with_context(|| format!("unknown kernel {kernel} (ops kernels need bufferDeviceAddress)"))?;
        let spec_data: Vec<u8> = spec_v.iter().flat_map(|v| v.to_le_bytes()).collect();
        let spec_map: Vec<_> = (0..3).map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(4 * i).size(4)).collect();
        let spec = vk::SpecializationInfo::default().map_entries(&spec_map).data(&spec_data);
        let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
        let mut stage =
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main").specialization_info(&spec);
        // op_gemm uses no subgroup operations: the driver picks its width (Intel: SIMD8 / 16,
        // whose wider register file per lane avoids SIMD32's spills).
        if self.require_32 && kernel != "op_gemm" {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).push_next(&mut req);
        }
        let layout = if is_op_kernel(kernel) { self.op_layout } else { self.pipe_layout };
        let mut ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        if self.stats {
            ci = ci.flags(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR);
        }
        let p = unsafe { self.inner.device.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) }
            .map_err(|(_, e)| e)
            .with_context(|| format!("creating pipeline {kernel}"))?[0];
        if self.stats {
            self.print_stats(kernel, p);
        }
        self.pipelines.borrow_mut().insert(key, p);
        Ok(p)
    }

    fn print_stats(&self, kernel: &str, p: vk::Pipeline) {
        let ext = ash::khr::pipeline_executable_properties::Device::new(&self.inner.instance, &self.inner.device);
        let info = vk::PipelineInfoKHR::default().pipeline(p);
        let Ok(execs) = (unsafe { ext.get_pipeline_executable_properties(&info) }) else { return };
        for i in 0..execs.len() as u32 {
            let ei = vk::PipelineExecutableInfoKHR::default().pipeline(p).executable_index(i);
            let Ok(st) = (unsafe { ext.get_pipeline_executable_statistics(&ei) }) else { continue };
            let s: Vec<String> = st
                .iter()
                .map(|s| {
                    let v = unsafe {
                        match s.format {
                            vk::PipelineExecutableStatisticFormatKHR::BOOL32 => s.value.b32.to_string(),
                            vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64.to_string(),
                            vk::PipelineExecutableStatisticFormatKHR::UINT64 => s.value.u64.to_string(),
                            _ => format!("{:.2}", s.value.f64),
                        }
                    };
                    format!("{}={v}", cstr(&s.name))
                })
                .collect();
            eprintln!("[{kernel}] {}", s.join(", "));
        }
    }

    /// Run `list` `repeat` times in one command buffer (a barrier after each
    /// dispatch, like launches on one CUDA stream) and wait. Returns GPU time in ns.
    pub fn run(&self, list: &[Dispatch], repeat: usize) -> Result<f64> {
        for b in list.iter().flat_map(|x| x.bufs.iter().flatten()) {
            self.owns(b)?;
            ensure!(b.size <= self.max_storage_range, "{} B buffer exceeds maxStorageBufferRange ({} B)", b.size, self.max_storage_range);
        }
        let d = &self.inner.device;
        let pipes: Vec<_> = list.iter().map(|x| self.pipeline(x.kernel, x.xs_len)).collect::<Result<_>>()?;
        unsafe {
            let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(BINDINGS * list.len().max(1) as u32)];
            let dpool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(list.len().max(1) as u32).pool_sizes(&sizes), None)?;
            let qpool = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)?;
            let res = (|| -> Result<f64> {
                let layouts = vec![self.set_layout; list.len()];
                let sets = if list.is_empty() {
                    vec![]
                } else {
                    d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&layouts))?
                };
                let infos: Vec<[vk::DescriptorBufferInfo; BINDINGS as usize]> = list
                    .iter()
                    .map(|x| {
                        std::array::from_fn(|i| {
                            let b = x.bufs[i].unwrap_or(&self.dummy);
                            vk::DescriptorBufferInfo::default().buffer(b.buf).offset(0).range(vk::WHOLE_SIZE)
                        })
                    })
                    .collect();
                let writes: Vec<_> = sets
                    .iter()
                    .zip(&infos)
                    .flat_map(|(&s, inf)| {
                        (0..BINDINGS).map(move |b| {
                            vk::WriteDescriptorSet::default()
                                .dst_set(s)
                                .dst_binding(b)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(std::slice::from_ref(&inf[b as usize]))
                        })
                    })
                    .collect();
                d.update_descriptor_sets(&writes, &[]);

                let cb = d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                )?[0];
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                d.cmd_reset_query_pool(cb, qpool, 0, 2);
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qpool, 0);
                let mb = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                for _ in 0..repeat {
                    for ((x, &p), &s) in list.iter().zip(&pipes).zip(&sets) {
                        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
                        d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_layout, 0, &[s], &[]);
                        d.cmd_push_constants(cb, self.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&x.push));
                        d.cmd_dispatch(cb, x.groups.max(1), 1, 1);
                        d.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &mb,
                            &[],
                            &[],
                        );
                    }
                }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, 1);
                d.end_command_buffer(cb)?;
                let r = self.submit_wait(&[cb]);
                d.free_command_buffers(self.pool, &[cb]);
                r?;
                let mut ts = [0u64; 2];
                d.get_query_pool_results(qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
                Ok((ts[1].wrapping_sub(ts[0]) & self.timestamp_mask) as f64 * self.timestamp_period)
            })();
            d.destroy_query_pool(qpool, None);
            d.destroy_descriptor_pool(dpool, None);
            res
        }
    }

    // ---- kernels ----

    fn gemv_groups(slices: usize) -> u32 {
        (slices as u32).div_ceil(WPB).clamp(1, 65535)
    }

    pub fn upload_hgemv(&self, h: &HgemvLayout) -> Result<HgemvGpu> {
        check_shape(h.n, h.k)?;
        ensure!(h.rows == ROWS && h.lb == 8, "kernels need rows = {ROWS}, lb = 8 (got {}, {})", h.rows, h.lb);
        ensure!(h.slices as u64 * (h.n / ROWS) as u64 <= u32::MAX as u64, "{} slices of {} rows: too many for the shaders' 32-bit division", h.slices, h.n);
        Ok(HgemvGpu {
            n: h.n,
            k: h.k,
            slices: h.slices,
            stream: self.upload(&h.stream)?,
            off: self.upload(&h.slice_off)?,
            lo: self.upload(&h.lo)?,
            lut: self.upload(&h.lut)?,
        })
    }

    pub fn upload_hgemv8(&self, h: &Hgemv8Layout) -> Result<Hgemv8Gpu> {
        check_shape(h.n, h.k)?;
        ensure!(h.rows == ROWS && matches!(h.lb, 8 | 10 | 12), "kernels need rows = {ROWS}, lb = 8, 10 or 12");
        Ok(Hgemv8Gpu {
            n: h.n,
            k: h.k,
            slices: h.slices,
            lb: h.lb,
            stream: self.upload(&h.stream)?,
            off: self.upload(&h.slice_off)?,
            lut: self.upload(&h.lut)?,
            val_lut: self.upload(&h.value_lut())?,
        })
    }

    /// x staging for `k`; `extra`: the shader's other shared arrays (bytes).
    fn xs(&self, k: usize, extra: usize) -> Result<(bool, u32)> {
        let hx = half_xs(k);
        let bytes = k * if hx { 2 } else { 4 };
        ensure!(bytes + extra <= self.max_shared as usize, "k = {k} needs {} B of shared memory ({} max)", bytes + extra, self.max_shared);
        Ok((hx, k as u32))
    }

    /// `y = W x (+ bias)`: x, bias, y bf16 (x has `k`, bias / y `n` elements).
    pub fn hgemv<'a>(&self, w: &'a HgemvGpu, x: &'a Buffer, bias: Option<&'a Buffer>, y: &'a Buffer) -> Result<Dispatch<'a>> {
        let (hx, xs_len) = self.xs(w.k, 4 << 8)?; // lut
        Ok(Dispatch {
            kernel: if hx { "hgemv_hx" } else { "hgemv" },
            xs_len,
            bufs: [Some(&w.stream), Some(&w.off), Some(&w.lo), Some(&w.lut), Some(x), Some(y), bias, None],
            push: Push { n: w.n as i32, k: w.k as i32, s: w.slices as i32, mode: bias.is_some() as i32, ..Default::default() },
            groups: Self::gemv_groups(w.slices),
        })
    }

    /// Plain BF16 GEMV with `hgemv`'s slicing and summation order (reference / baseline).
    pub fn pgemv<'a>(&self, w: &'a Buffer, n: usize, k: usize, slices: usize, x: &'a Buffer, y: &'a Buffer) -> Result<Dispatch<'a>> {
        check_shape(n, k)?;
        let (hx, xs_len) = self.xs(k, 4 << 8)?; // lut (declared in every kernel)
        Ok(Dispatch {
            kernel: if hx { "pgemv_hx" } else { "pgemv" },
            xs_len,
            bufs: [None, None, Some(w), None, Some(x), Some(y), None, None],
            push: Push { n: n as i32, k: k as i32, s: slices as i32, ..Default::default() },
            groups: Self::gemv_groups(slices),
        })
    }

    /// 8-bit GEMV; `y` is bf16 or f32 per `mode`, `row_scale` f32 per row.
    pub fn hgemv8<'a>(&self, w: &'a Hgemv8Gpu, row_scale: Option<&'a Buffer>, x: &'a Buffer, y: &'a Buffer, mode: OutMode) -> Result<Dispatch<'a>> {
        ensure!(!half_xs(w.k), "hgemv8: k = {} above the f32 x staging limit", w.k);
        let (_, xs_len) = self.xs(w.k, (4 << w.lb) + 1024)?; // lut + val_lut
        Ok(Dispatch {
            kernel: match w.lb {
                12 => "hgemv8_lb12",
                10 => "hgemv8_lb10",
                _ => "hgemv8_lb8",
            },
            xs_len,
            bufs: [Some(&w.stream), Some(&w.off), None, Some(&w.lut), Some(x), Some(y), Some(&w.val_lut), row_scale],
            push: Push { n: w.n as i32, k: w.k as i32, s: w.slices as i32, mode: mode as i32, has_scale: row_scale.is_some() as i32, ..Default::default() },
            groups: Self::gemv_groups(w.slices),
        })
    }

    /// Plain 8-bit GEMV with `hgemv8`'s order. `w`: `[n][k]` bytes, `val_lut`: 256 f32.
    #[allow(clippy::too_many_arguments)]
    pub fn pgemv8<'a>(
        &self,
        w: &'a Buffer,
        val_lut: &'a Buffer,
        row_scale: Option<&'a Buffer>,
        n: usize,
        k: usize,
        slices: usize,
        x: &'a Buffer,
        y: &'a Buffer,
        mode: OutMode,
    ) -> Result<Dispatch<'a>> {
        check_shape(n, k)?;
        ensure!(!half_xs(k), "pgemv8: k = {k} above the f32 x staging limit");
        let (_, xs_len) = self.xs(k, (4 << 8) + 1024)?; // lut + val_lut
        Ok(Dispatch {
            kernel: "pgemv8",
            xs_len,
            bufs: [None, None, Some(w), None, Some(x), Some(y), Some(val_lut), row_scale],
            push: Push { n: n as i32, k: k as i32, s: slices as i32, mode: mode as i32, has_scale: row_scale.is_some() as i32, ..Default::default() },
            groups: Self::gemv_groups(slices),
        })
    }

    /// Whole matrix to BF16 `out` (`n * k` elements).
    pub fn dequant<'a>(&self, w: &'a HgemvGpu, out: &'a Buffer) -> Dispatch<'a> {
        Dispatch {
            kernel: "dequant",
            xs_len: 0,
            bufs: [Some(&w.stream), Some(&w.off), Some(&w.lo), Some(&w.lut), None, Some(out), None, None],
            push: Push { n: w.n as i32, k: w.k as i32, s: w.slices as i32, ..Default::default() },
            groups: Self::gemv_groups(w.slices).min(4096),
        }
    }

    /// Rows `ids` (u32) to BF16 `out` (`num_ids * k`), times `scale` if given.
    pub fn gather<'a>(&self, w: &'a HgemvGpu, ids: &'a Buffer, num_ids: usize, out: &'a Buffer, scale: Option<f32>) -> Dispatch<'a> {
        Dispatch {
            kernel: "gather",
            xs_len: 0,
            bufs: [Some(&w.stream), Some(&w.off), Some(&w.lo), Some(&w.lut), None, Some(out), Some(ids), None],
            push: Push {
                n: w.n as i32,
                k: w.k as i32,
                s: w.slices as i32,
                has_scale: scale.is_some() as i32,
                num_ids: num_ids as i32,
                scale: scale.unwrap_or(1.0),
                ..Default::default()
            },
            groups: (num_ids as u32).div_ceil(WPB).max(1),
        }
    }
}

/// Push constants of the ops.comp kernels: op table address and op index.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, Pod, Zeroable)]
pub struct OpPush {
    pub ops: u64,
    pub idx: i32,
    pub pad: i32,
}

/// One step of a [`Graph`].
pub enum Step<'a> {
    /// An ops.comp kernel on op `idx` of the table; `spec` = (x staging length in
    /// uvec4, input mode, output mode).
    Op { kernel: &'static str, spec: [u32; 3], idx: i32, groups: u32 },
    /// As `Op` on a grid of workgroups (x, y): batched prefill, y = token of the chunk (the
    /// op table holds a copy of the op per token: workgroup y runs op `idx + y`).
    OpGrid { kernel: &'static str, spec: [u32; 3], idx: i32, groups: [u32; 2] },
    /// A descriptor-bound kernel (amafloat.comp).
    Desc(Dispatch<'a>),
    /// Copy `size` bytes between buffers.
    Copy { src: &'a Buffer, src_off: u64, dst: &'a Buffer, dst_off: u64, size: u64 },
}

/// A recorded command buffer (a barrier after every step), submitted as often as
/// needed with [`Vulkan::submit`]. The buffers it uses must outlive it.
pub struct Graph {
    cb: vk::CommandBuffer,
    pool: vk::DescriptorPool,
    inner: Arc<Inner>,
    cmd_pool: vk::CommandPool,
    /// Steps (dispatches and copies).
    pub len: usize,
    /// `AMAF_VK_PROFILE=1`: a timestamp after every step.
    prof: Option<Prof>,
}

/// Per-step GPU timestamps of a [`Graph`], summed over its submissions and printed
/// when the graph is dropped.
struct Prof {
    qpool: vk::QueryPool,
    /// Kernel of each step (with its specialization constants).
    labels: Vec<String>,
    /// Barriers between steps were recorded (`AMAF_VK_BARRIERS=0`: not).
    barriers: bool,
    period: f64,
    mask: u64,
    acc: Mutex<ProfAcc>,
}

#[derive(Default)]
struct ProfAcc {
    /// Submissions and replays (a submission can replay the graph `n` times).
    submits: usize,
    replays: usize,
    /// ns per step summed over replays (the last replay of a submission, times `n`).
    step_ns: Vec<f64>,
    /// Smallest time of each step over submissions.
    step_min: Vec<f64>,
    /// GPU time from the first to the last timestamp, wall time of the submissions
    /// (queue submit to fence signalled), host time between consecutive submissions.
    gpu_ns: f64,
    wall_ns: f64,
    gap_ns: f64,
    gaps: usize,
    last_end: Option<Instant>,
}

impl Prof {
    /// Read the timestamps of the last replay after a submission (`n` replays) that took
    /// `wall` from `start`.
    fn add(&self, d: &ash::Device, n: usize, start: Instant, wall: f64) -> Result<()> {
        let mut ts = vec![0u64; self.labels.len() + 1];
        unsafe { d.get_query_pool_results(self.qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
        let mut a = self.acc.lock().unwrap();
        if a.step_ns.is_empty() {
            a.step_ns = vec![0.0; self.labels.len()];
            a.step_min = vec![f64::INFINITY; self.labels.len()];
        }
        for i in 0..self.labels.len() {
            let t = (ts[i + 1].wrapping_sub(ts[i]) & self.mask) as f64 * self.period;
            a.step_ns[i] += t * n as f64;
            a.step_min[i] = a.step_min[i].min(t);
        }
        a.gpu_ns += (ts[self.labels.len()].wrapping_sub(ts[0]) & self.mask) as f64 * self.period * n as f64;
        a.wall_ns += wall;
        if let Some(e) = a.last_end {
            a.gap_ns += start.duration_since(e).as_secs_f64() * 1e9;
            a.gaps += 1;
        }
        a.last_end = Some(start + std::time::Duration::from_secs_f64(wall * 1e-9));
        a.submits += 1;
        a.replays += n;
        Ok(())
    }

    fn report(&self) {
        let a = self.acc.lock().unwrap();
        if a.replays == 0 {
            return;
        }
        let r = a.replays as f64;
        let mut out = format!(
            "vk profile: graph of {} steps, {} submissions, {} replays{}\n  per replay: GPU {:.3} ms (first to last timestamp), wall {:.3} ms per submission, host gap {:.3} ms between submissions\n",
            self.labels.len(),
            a.submits,
            a.replays,
            if self.barriers { "" } else { " (AMAF_VK_BARRIERS=0: no barriers between steps, results invalid)" },
            a.gpu_ns / r * 1e-6,
            a.wall_ns / a.submits as f64 * 1e-6,
            if a.gaps > 0 { a.gap_ns / a.gaps as f64 * 1e-6 } else { 0.0 },
        );
        // By kernel: steps per replay, ms per replay, share, mean and smallest step.
        let mut by: Vec<(&str, usize, f64, f64)> = Vec::new();
        for (i, l) in self.labels.iter().enumerate() {
            match by.iter_mut().find(|b| b.0 == l) {
                Some(b) => {
                    b.1 += 1;
                    b.2 += a.step_ns[i];
                    b.3 = b.3.min(a.step_min[i]);
                }
                None => by.push((l, 1, a.step_ns[i], a.step_min[i])),
            }
        }
        by.sort_by(|x, y| y.2.total_cmp(&x.2));
        let total: f64 = a.step_ns.iter().sum();
        out += &format!("  {:<34} {:>6} {:>10} {:>6} {:>9} {:>9}\n", "kernel [spec]", "steps", "ms/replay", "%", "mean us", "min us");
        for (l, c, ns, mn) in &by {
            out += &format!(
                "  {:<34} {:>6} {:>10.3} {:>5.1}% {:>9.1} {:>9.1}\n",
                l,
                c,
                ns / r * 1e-6,
                100.0 * ns / total.max(1.0),
                ns / r / *c as f64 * 1e-3,
                mn * 1e-3
            );
        }
        // The smallest steps bound the fixed cost of a dispatch + barrier from above.
        let mut mins: Vec<f64> = a.step_min.clone();
        mins.sort_by(f64::total_cmp);
        let floor = mins[mins.len() / 10];
        out += &format!(
            "  10th-percentile step {:.1} us: {} steps x {:.1} us = {:.3} ms per replay at most for the fixed dispatch + barrier cost\n",
            floor * 1e-3,
            self.labels.len(),
            floor * 1e-3,
            floor * self.labels.len() as f64 * 1e-6
        );
        let mut top: Vec<usize> = (0..self.labels.len()).collect();
        top.sort_by(|&x, &y| a.step_ns[y].total_cmp(&a.step_ns[x]));
        out += "  slowest steps:";
        for &i in top.iter().take(8) {
            out += &format!(" #{i} {} {:.1} us;", self.labels[i], a.step_ns[i] / r * 1e-3);
        }
        eprintln!("{out}");
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            let d = &self.inner.device;
            let _ = d.device_wait_idle();
            if let Some(p) = &self.prof {
                p.report();
                d.destroy_query_pool(p.qpool, None);
            }
            d.free_command_buffers(self.cmd_pool, &[self.cb]);
            if self.pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.pool, None);
            }
        }
    }
}

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0")
}

impl Vulkan {
    /// Record `steps` (ops of the table at `ops`) into a reusable command buffer.
    pub fn record(&self, ops: u64, steps: &[Step]) -> Result<Graph> {
        ensure!(self.ops, "{}: the decode ops need bufferDeviceAddress, scalarBlockLayout and 16-bit storage", self.name);
        let d = &self.inner.device;
        let ndesc = steps.iter().filter(|s| matches!(s, Step::Desc(_))).count() as u32;
        unsafe {
            let pool = if ndesc > 0 {
                let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(BINDINGS * ndesc)];
                d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(ndesc).pool_sizes(&sizes), None)?
            } else {
                vk::DescriptorPool::null()
            };
            let cb = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?[0];
            // AMAF_VK_BARRIERS=0 drops the barriers between steps (an A/B of their cost: the
            // results are invalid); AMAF_VK_PROFILE=1 writes a timestamp after every step.
            let barriers = std::env::var("AMAF_VK_BARRIERS").map_or(true, |v| v != "0");
            if !barriers {
                eprintln!(
                    "warning: AMAF_VK_BARRIERS=0: no barriers between the {} steps of a graph (except around the token state), the output is invalid (timing only)",
                    steps.len()
                );
            }
            let prof = if env_on("AMAF_VK_PROFILE") && self.timestamp_mask != 0 && !steps.is_empty() {
                let n = steps.len() as u32 + 1;
                let qpool = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(n), None)?;
                let labels = steps
                    .iter()
                    .map(|s| match s {
                        Step::Op { kernel, spec, .. } | Step::OpGrid { kernel, spec, .. } => format!("{kernel} {spec:?}"),
                        Step::Desc(x) => x.kernel.to_string(),
                        Step::Copy { .. } => "copy".to_string(),
                    })
                    .collect();
                Some(Prof { qpool, labels, barriers, period: self.timestamp_period, mask: self.timestamp_mask, acc: Mutex::new(ProfAcc::default()) })
            } else {
                None
            };
            let qpool = prof.as_ref().map(|p| p.qpool);
            let g = Graph { cb, pool, inner: self.inner.clone(), cmd_pool: self.pool, len: steps.len(), prof };
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE))?;
            if let Some(q) = qpool {
                d.cmd_reset_query_pool(cb, q, 0, steps.len() as u32 + 1);
            }
            // Everything before (earlier submissions, transfers, host writes) -> this graph.
            let all = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
            let mb0 = [vk::MemoryBarrier::default().src_access_mask(all | vk::AccessFlags::HOST_WRITE).dst_access_mask(all)];
            let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
            d.cmd_pipeline_barrier(cb, stages | vk::PipelineStageFlags::HOST, stages, vk::DependencyFlags::empty(), &mb0, &[], &[]);
            if let Some(q) = qpool {
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, q, 0);
            }
            let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(all)];
            for (si, st) in steps.iter().enumerate() {
                match st {
                    Step::Op { kernel, spec, idx, groups } => {
                        ensure!(is_op_kernel(kernel), "{kernel} is not an ops kernel");
                        let p = self.pipeline_spec(kernel, *spec)?;
                        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
                        let push = OpPush { ops, idx: *idx, pad: 0 };
                        d.cmd_push_constants(cb, self.op_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                        d.cmd_dispatch(cb, (*groups).max(1), 1, 1);
                    }
                    Step::OpGrid { kernel, spec, idx, groups } => {
                        ensure!(is_op_kernel(kernel), "{kernel} is not an ops kernel");
                        let p = self.pipeline_spec(kernel, *spec)?;
                        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
                        let push = OpPush { ops, idx: *idx, pad: 0 };
                        d.cmd_push_constants(cb, self.op_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                        d.cmd_dispatch(cb, groups[0].max(1), groups[1].max(1), 1);
                    }
                    Step::Desc(x) => {
                        for b in x.bufs.iter().flatten() {
                            self.owns(b)?;
                        }
                        let p = self.pipeline(x.kernel, x.xs_len)?;
                        let set =
                            d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[self.set_layout]))?[0];
                        let infos: [vk::DescriptorBufferInfo; BINDINGS as usize] = std::array::from_fn(|i| {
                            let b = x.bufs[i].unwrap_or(&self.dummy);
                            vk::DescriptorBufferInfo::default().buffer(b.buf).offset(0).range(vk::WHOLE_SIZE)
                        });
                        let writes: Vec<_> = (0..BINDINGS)
                            .map(|b| {
                                vk::WriteDescriptorSet::default()
                                    .dst_set(set)
                                    .dst_binding(b)
                                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                    .buffer_info(std::slice::from_ref(&infos[b as usize]))
                            })
                            .collect();
                        d.update_descriptor_sets(&writes, &[]);
                        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
                        d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_layout, 0, &[set], &[]);
                        d.cmd_push_constants(cb, self.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&x.push));
                        d.cmd_dispatch(cb, x.groups.max(1), 1, 1);
                    }
                    Step::Copy { src, src_off, dst, dst_off, size } => {
                        self.owns(src)?;
                        self.owns(dst)?;
                        let region = [vk::BufferCopy::default().src_offset(*src_off).dst_offset(*dst_off).size(*size)];
                        d.cmd_copy_buffer(cb, src.buf, dst.buf, &region);
                    }
                }
                // Without barriers the token state (argmax / feed and its readback copy) is still
                // ordered, so the run goes on: position and token stay consistent.
                let state = |s: &Step| matches!(s, Step::Copy { .. } | Step::Op { kernel: "op_misc", .. });
                if barriers || state(st) || steps.get(si + 1).is_none_or(state) {
                    d.cmd_pipeline_barrier(cb, stages, stages, vk::DependencyFlags::empty(), &mb, &[], &[]);
                }
                if let Some(q) = qpool {
                    d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, q, si as u32 + 1);
                }
            }
            // -> host reads of mapped buffers.
            let mh = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(cb, stages, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &mh, &[], &[]);
            d.end_command_buffer(cb)?;
            Ok(g)
        }
    }

    /// Submit graphs in order (`count` times each) as one batch and wait.
    pub fn submit(&self, graphs: &[(&Graph, usize)]) -> Result<()> {
        let cbs: Vec<vk::CommandBuffer> = graphs.iter().flat_map(|(g, n)| std::iter::repeat_n(g.cb, *n)).collect();
        if cbs.is_empty() {
            return Ok(());
        }
        let start = Instant::now();
        self.submit_wait(&cbs).context("queue submit")?;
        let wall = start.elapsed().as_secs_f64() * 1e9;
        // A graph submitted more than once in the batch: its queries hold its last replay.
        for (g, n) in graphs {
            if let Some(p) = &g.prof
                && *n > 0
            {
                p.add(&self.inner.device, *n, start, wall)?;
            }
        }
        Ok(())
    }

    /// Copy `data` to byte offset `off` of `b` (mapped buffers: directly).
    pub fn write_at<T: Pod>(&self, b: &Buffer, off: usize, data: &[T]) -> Result<()> {
        self.owns(b)?;
        let bytes: &[u8] = bytemuck::cast_slice(data);
        ensure!((off + bytes.len()) as u64 <= b.size, "write past the buffer end");
        if b.map != 0 {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (b.map as *mut u8).add(off), bytes.len()) };
            return Ok(());
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let st = self.staging(bytes.len() as u64)?;
        let d = &self.inner.device;
        unsafe {
            let p = d.map_memory(st.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
            d.unmap_memory(st.mem);
        }
        let region = [vk::BufferCopy::default().dst_offset(off as u64).size(bytes.len() as u64)];
        self.one_shot(|d, cb| unsafe { d.cmd_copy_buffer(cb, st.buf, b.buf, &region) })
    }

    /// Byte ranges `(offset, length)` of `b`, concatenated (one transfer for all of them).
    pub fn read_ranges(&self, b: &Buffer, ranges: &[(usize, usize)]) -> Result<Vec<u8>> {
        self.owns(b)?;
        ensure!(ranges.iter().all(|r| (r.0 + r.1) as u64 <= b.size), "read past the buffer end");
        let total: usize = ranges.iter().map(|r| r.1).sum();
        let mut out = vec![0u8; total];
        if total == 0 {
            return Ok(out);
        }
        let (mut regions, mut o) = (Vec::new(), 0usize);
        for &(off, len) in ranges {
            if b.map != 0 {
                out[o..o + len].copy_from_slice(&b.host().unwrap()[off..off + len]);
            } else if len > 0 {
                regions.push(vk::BufferCopy::default().src_offset(off as u64).dst_offset(o as u64).size(len as u64));
            }
            o += len;
        }
        if b.map != 0 {
            return Ok(out);
        }
        let st = self.staging(total as u64)?;
        self.one_shot(|d, cb| unsafe { d.cmd_copy_buffer(cb, b.buf, st.buf, &regions) })?;
        let d = &self.inner.device;
        unsafe {
            let p = d.map_memory(st.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *const u8;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), total);
            d.unmap_memory(st.mem);
        }
        Ok(out)
    }

    /// Write `data` to the byte ranges `(offset, length)` of `b` in order (as [`Self::read_ranges`] read them).
    pub fn write_ranges(&self, b: &Buffer, ranges: &[(usize, usize)], data: &[u8]) -> Result<()> {
        self.owns(b)?;
        ensure!(ranges.iter().all(|r| (r.0 + r.1) as u64 <= b.size), "write past the buffer end");
        let total: usize = ranges.iter().map(|r| r.1).sum();
        ensure!(total == data.len(), "write_ranges: {} bytes for {total}", data.len());
        if total == 0 {
            return Ok(());
        }
        if b.map != 0 {
            let mut o = 0;
            for &(off, len) in ranges {
                unsafe { std::ptr::copy_nonoverlapping(data[o..].as_ptr(), (b.map as *mut u8).add(off), len) };
                o += len;
            }
            return Ok(());
        }
        let st = self.staging(total as u64)?;
        let d = &self.inner.device;
        unsafe {
            let p = d.map_memory(st.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8;
            std::ptr::copy_nonoverlapping(data.as_ptr(), p, total);
            d.unmap_memory(st.mem);
        }
        let (mut regions, mut o) = (Vec::new(), 0usize);
        for &(off, len) in ranges {
            if len > 0 {
                regions.push(vk::BufferCopy::default().src_offset(o as u64).dst_offset(off as u64).size(len as u64));
            }
            o += len;
        }
        self.one_shot(|d, cb| unsafe { d.cmd_copy_buffer(cb, st.buf, b.buf, &regions) })
    }

    /// Buffer-to-buffer copies `(src, src offset, dst, dst offset, bytes)` in one transfer.
    pub fn copy_many(&self, copies: &[(&Buffer, usize, &Buffer, usize, usize)]) -> Result<()> {
        self.copy_and_update(copies, &[])
    }

    /// Independent copies and small word-aligned table updates in one submission.
    /// The update bytes are recorded inline, so there is no staging buffer to keep alive.
    pub fn copy_and_update(&self, copies: &[(&Buffer, usize, &Buffer, usize, usize)], updates: &[(&Buffer, usize, &[u8])]) -> Result<()> {
        for &(s, so, d, doff, n) in copies {
            self.owns(s)?;
            self.owns(d)?;
            ensure!(
                so.checked_add(n).is_some_and(|x| x as u64 <= s.size) && doff.checked_add(n).is_some_and(|x| x as u64 <= d.size),
                "copy past the buffer end"
            );
        }
        for &(b, off, data) in updates {
            self.owns(b)?;
            ensure!(off.checked_add(data.len()).is_some_and(|x| x as u64 <= b.size), "update past the buffer end");
            ensure!(off.is_multiple_of(4) && data.len().is_multiple_of(4) && data.len() <= 65536, "invalid inline buffer update");
        }
        if copies.iter().all(|c| c.4 == 0) && updates.iter().all(|u| u.2.is_empty()) {
            return Ok(());
        }
        self.one_shot(|d, cb| unsafe {
            for &(s, so, dst, doff, n) in copies.iter().filter(|c| c.4 > 0) {
                let region = [vk::BufferCopy::default().src_offset(so as u64).dst_offset(doff as u64).size(n as u64)];
                d.cmd_copy_buffer(cb, s.buf, dst.buf, &region);
            }
            // The table and weight destinations are disjoint. one_shot publishes both
            // to subsequent compute/transfer commands with the same trailing barrier.
            for &(b, off, data) in updates.iter().filter(|u| !u.2.is_empty()) {
                d.cmd_update_buffer(cb, b.buf, off as u64, data);
            }
        })
    }

    /// Writes `(buffer, byte offset, bytes)` through one staging buffer and one transfer
    /// (mapped buffers: directly).
    pub fn write_many(&self, writes: &[(&Buffer, usize, &[u8])]) -> Result<()> {
        for &(b, off, data) in writes {
            self.owns(b)?;
            ensure!((off + data.len()) as u64 <= b.size, "write past the buffer end");
        }
        let staged: Vec<_> = writes.iter().filter(|w| w.0.map == 0 && !w.2.is_empty()).collect();
        for &(b, off, data) in writes.iter().filter(|w| w.0.map != 0) {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), (b.map as *mut u8).add(off), data.len()) };
        }
        if staged.is_empty() {
            return Ok(());
        }
        let total: usize = staged.iter().map(|w| w.2.len()).sum();
        let st = self.staging(total as u64)?;
        let d = &self.inner.device;
        unsafe {
            let p = d.map_memory(st.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8;
            let mut o = 0;
            for w in &staged {
                std::ptr::copy_nonoverlapping(w.2.as_ptr(), p.add(o), w.2.len());
                o += w.2.len();
            }
            d.unmap_memory(st.mem);
        }
        self.one_shot(|d, cb| unsafe {
            let mut o = 0u64;
            for w in &staged {
                let region = [vk::BufferCopy::default().src_offset(o).dst_offset(w.1 as u64).size(w.2.len() as u64)];
                d.cmd_copy_buffer(cb, st.buf, w.0.buf, &region);
                o += w.2.len() as u64;
            }
        })
    }

    /// Copy the first `size` bytes of `src` to the start of `dst`.
    pub fn copy(&self, src: &Buffer, dst: &Buffer, size: usize) -> Result<()> {
        self.owns(src)?;
        self.owns(dst)?;
        ensure!(size as u64 <= src.size && size as u64 <= dst.size, "copy past the buffer end");
        if size == 0 {
            return Ok(());
        }
        let region = [vk::BufferCopy::default().size(size as u64)];
        self.one_shot(|d, cb| unsafe { d.cmd_copy_buffer(cb, src.buf, dst.buf, &region) })
    }

    /// Zero the whole buffer.
    pub fn fill_zero(&self, b: &Buffer) -> Result<()> {
        self.owns(b)?;
        if b.host().is_some() {
            unsafe { std::ptr::write_bytes(b.map as *mut u8, 0, b.size as usize) };
            return Ok(());
        }
        self.one_shot(|d, cb| unsafe { d.cmd_fill_buffer(cb, b.buf, 0, vk::WHOLE_SIZE, 0) })
    }

    /// Largest device-local heap and the host-visible memory (bytes).
    pub fn memory(&self) -> (u64, u64) {
        let dl = self.heaps.iter().filter(|h| h.1).map(|h| h.0).max().unwrap_or(0);
        let host = self.heaps.iter().filter(|h| !h.1).map(|h| h.0).sum();
        (dl, host)
    }

    /// Current usage and budget of the device-local heaps (VK_EXT_memory_budget), if known.
    pub fn device_budget(&self) -> Option<(u64, u64)> {
        let exts = unsafe { self.inner.instance.enumerate_device_extension_properties(self.pdev).ok()? };
        if !has_ext(&exts, ash::ext::memory_budget::NAME) {
            return None;
        }
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.inner.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        let (mut used, mut budget) = (0, 0);
        for (i, h) in self.heaps.iter().enumerate() {
            if h.1 {
                used += b.heap_usage[i];
                budget += b.heap_budget[i];
            }
        }
        Some((used, budget))
    }
}

impl Drop for Vulkan {
    fn drop(&mut self) {
        let d = &self.inner.device;
        unsafe {
            let _ = d.device_wait_idle();
            for (_, p) in self.pipelines.borrow_mut().drain() {
                d.destroy_pipeline(p, None);
            }
            for (_, m) in self.modules.drain() {
                d.destroy_shader_module(m, None);
            }
            d.destroy_pipeline_layout(self.pipe_layout, None);
            d.destroy_pipeline_layout(self.op_layout, None);
            for p in self.dpools.borrow_mut().drain(..) {
                d.destroy_descriptor_pool(p, None);
            }
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
}

const _: () = assert!(NT == 256);

#[test]
fn expert_updates_and_copies_share_a_transfer() {
    // Transfers also run on software drivers whose subgroups are too small for the shaders.
    let Ok(names) = devices() else { return };
    for (i, name) in names.iter().enumerate() {
        let v = match unsafe { Vulkan::create(Some(i), true) } {
            Ok(v) => v,
            Err(e) => {
                eprintln!("{name}: skipped ({e:#})");
                continue;
            }
        };
        eprintln!("checking expert transfers on {name}");
        let src = v.upload(&[10u64, 11, 12, 13]).unwrap();
        let dst = v.alloc(32).unwrap();
        let table = v.alloc(64).unwrap();
        let mapped = v.alloc_host(16, false).unwrap();
        for i in 0..4 {
            let record = [i as u64; 6];
            let bytes = bytemuck::cast_slice(&record);
            v.copy_and_update(&[(&src, i * 8, &dst, 8, 8)], &[(&table, 8, bytes), (&mapped, 0, &bytes[..8])]).unwrap();
            assert_eq!(v.read::<u64>(&dst, 3).unwrap(), [0, 10 + i as u64, 0]);
            assert_eq!(&v.read::<u64>(&table, 8).unwrap()[1..7], &record);
            assert_eq!(&mapped.host().unwrap()[..8], &bytes[..8]);
        }
        assert!(v.copy_and_update(&[], &[(&table, 2, &[0; 4])]).is_err());
        assert!(v.copy_and_update(&[], &[(&table, 64, &[0; 4])]).is_err());
    }
}
