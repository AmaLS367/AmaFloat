//! Vulkan backend (ash): device setup, buffers, pipelines and kernel dispatch.
//!
//! Requirements: Vulkan 1.1, subgroup basic + shuffle ops in compute shaders,
//! `shaderInt64`, and a subgroup size of 32 (requested through subgroup size
//! control where the size varies, e.g. Intel / AMD RDNA) or >= 32 (AMD GCN wave64).

use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CStr, c_char},
    sync::Arc,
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
    spv!("hgemv8_lb12"),
    spv!("pgemv8"),
    spv!("dequant"),
    spv!("gather"),
];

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
    inner: Arc<Inner>,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.inner.device.destroy_buffer(self.buf, None);
            self.inner.device.free_memory(self.mem, None);
        }
    }
}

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

/// Huffman 8-bit matrix in device memory ([`Hgemv8Layout`], rows = 4, lb = 8 or 12).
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
    pipelines: RefCell<HashMap<(&'static str, u32), vk::Pipeline>>,
    dummy: Buffer,
}

/// Names of the Vulkan devices, in enumeration order.
pub fn devices() -> Result<Vec<String>> {
    unsafe {
        let entry = ash::Entry::load().context("loading the Vulkan loader")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
        let names = instance
            .enumerate_physical_devices()?
            .into_iter()
            .map(|p| cstr(&instance.get_physical_device_properties(p).device_name))
            .collect();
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
        unsafe { Self::create(index) }
    }

    unsafe fn create(index: Option<usize>) -> Result<Self> {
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
        let mut fsgc = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default();
        if core13 {
            f2 = f2.push_next(&mut f13);
        } else if has_sgc_ext {
            f2 = f2.push_next(&mut fsgc);
        }
        unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
        let int64 = f2.features.shader_int64 == vk::TRUE;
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
        } else if sg.subgroup_size >= 32 {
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
        let mut en_f2 = vk::PhysicalDeviceFeatures2::default().features(vk::PhysicalDeviceFeatures::default().shader_int64(true));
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
        let pipe_layout =
            unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None)? };
        let mut modules = HashMap::new();
        // 64-bit stream buffers: one funnel shift per code on NVIDIA (+10 % GEMV),
        // but emulated on Intel (-30 %). AMAF_VK_U64=0/1 overrides.
        let u64_streams = match std::env::var("AMAF_VK_U64").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => props.vendor_id != 0x8086,
        };
        for &(n, builds) in SHADERS {
            let spv = builds[u64_streams as usize * 2 + denorm_preserve as usize];
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
            modules.insert(n, unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)? });
        }

        let mut me = Self {
            dummy: Buffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), size: 0, inner: inner.clone() },
            inner,
            pdev,
            queue,
            pool,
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
        let d = &self.inner.device;
        let size = size.max(16).next_multiple_of(16);
        unsafe {
            let buf = d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?;
            let req = d.get_buffer_memory_requirements(buf);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(self.mem_type(req.memory_type_bits, flags)?);
            let mem = d.allocate_memory(&ai, None).with_context(|| format!("allocating {size} bytes"))?;
            d.bind_buffer_memory(buf, mem, 0)?;
            Ok(Buffer { buf, mem, size, inner: self.inner.clone() })
        }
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

    /// Device-local copy of `data`.
    pub fn upload<T: Pod>(&self, data: &[T]) -> Result<Buffer> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let b = self.alloc(bytes.len())?;
        self.write(&b, data)?;
        Ok(b)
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

    fn submit_wait(&self, cb: vk::CommandBuffer) -> Result<()> {
        let d = &self.inner.device;
        unsafe {
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cbs = [cb];
            let r = d
                .queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence)
                .and_then(|_| d.wait_for_fences(&[fence], true, u64::MAX));
            d.destroy_fence(fence, None);
            r?;
        }
        Ok(())
    }

    fn one_shot(&self, rec: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        let d = &self.inner.device;
        unsafe {
            let cb = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?[0];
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
            let r = self.submit_wait(cb);
            d.free_command_buffers(self.pool, &[cb]);
            r
        }
    }

    fn pipeline(&self, kernel: &'static str, xs_len: u32) -> Result<vk::Pipeline> {
        let key = (kernel, xs_len.max(8));
        if let Some(&p) = self.pipelines.borrow().get(&key) {
            return Ok(p);
        }
        let module = *self.modules.get(kernel).with_context(|| format!("unknown kernel {kernel}"))?;
        let spec_data = key.1.to_le_bytes();
        let spec_map = [vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4)];
        let spec = vk::SpecializationInfo::default().map_entries(&spec_map).data(&spec_data);
        let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&spec);
        if self.require_32 {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).push_next(&mut req);
        }
        let mut ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.pipe_layout);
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
            ensure!(
                b.size <= self.max_storage_range,
                "{} B buffer exceeds maxStorageBufferRange ({} B)",
                b.size,
                self.max_storage_range
            );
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
                let r = self.submit_wait(cb);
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
        ensure!(h.rows == ROWS && (h.lb == 8 || h.lb == 12), "kernels need rows = {ROWS}, lb = 8 or 12");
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
        ensure!(
            bytes + extra <= self.max_shared as usize,
            "k = {k} needs {} B of shared memory ({} max)",
            bytes + extra,
            self.max_shared
        );
        Ok((hx, k as u32))
    }

    /// `y = W x (+ bias)`: x, bias, y bf16 (x has `k`, bias / y `n` elements).
    pub fn hgemv<'a>(&self, w: &'a HgemvGpu, x: &'a Buffer, bias: Option<&'a Buffer>, y: &'a Buffer) -> Result<Dispatch<'a>> {
        let (hx, xs_len) = self.xs(w.k, 4 << 8)?;  // lut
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
        let (hx, xs_len) = self.xs(k, 4 << 8)?;  // lut (declared in every kernel)
        Ok(Dispatch {
            kernel: if hx { "pgemv_hx" } else { "pgemv" },
            xs_len,
            bufs: [None, None, Some(w), None, Some(x), Some(y), None, None],
            push: Push { n: n as i32, k: k as i32, s: slices as i32, ..Default::default() },
            groups: Self::gemv_groups(slices),
        })
    }

    /// 8-bit GEMV; `y` is bf16 or f32 per `mode`, `row_scale` f32 per row.
    pub fn hgemv8<'a>(
        &self, w: &'a Hgemv8Gpu, row_scale: Option<&'a Buffer>, x: &'a Buffer, y: &'a Buffer, mode: OutMode,
    ) -> Result<Dispatch<'a>> {
        ensure!(!half_xs(w.k), "hgemv8: k = {} above the f32 x staging limit", w.k);
        let (_, xs_len) = self.xs(w.k, (4 << w.lb) + 1024)?;  // lut + val_lut
        Ok(Dispatch {
            kernel: if w.lb == 12 { "hgemv8_lb12" } else { "hgemv8_lb8" },
            xs_len,
            bufs: [Some(&w.stream), Some(&w.off), None, Some(&w.lut), Some(x), Some(y), Some(&w.val_lut), row_scale],
            push: Push {
                n: w.n as i32,
                k: w.k as i32,
                s: w.slices as i32,
                mode: mode as i32,
                has_scale: row_scale.is_some() as i32,
                ..Default::default()
            },
            groups: Self::gemv_groups(w.slices),
        })
    }

    /// Plain 8-bit GEMV with `hgemv8`'s order. `w`: `[n][k]` bytes, `val_lut`: 256 f32.
    #[allow(clippy::too_many_arguments)]
    pub fn pgemv8<'a>(
        &self, w: &'a Buffer, val_lut: &'a Buffer, row_scale: Option<&'a Buffer>, n: usize, k: usize, slices: usize, x: &'a Buffer,
        y: &'a Buffer, mode: OutMode,
    ) -> Result<Dispatch<'a>> {
        check_shape(n, k)?;
        ensure!(!half_xs(k), "pgemv8: k = {k} above the f32 x staging limit");
        let (_, xs_len) = self.xs(k, (4 << 8) + 1024)?;  // lut + val_lut
        Ok(Dispatch {
            kernel: "pgemv8",
            xs_len,
            bufs: [None, None, Some(w), None, Some(x), Some(y), Some(val_lut), row_scale],
            push: Push {
                n: n as i32,
                k: k as i32,
                s: slices as i32,
                mode: mode as i32,
                has_scale: row_scale.is_some() as i32,
                ..Default::default()
            },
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
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
}

const _: () = assert!(NT == 256);
