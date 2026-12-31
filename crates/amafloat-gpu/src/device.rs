//! One device API over the Vulkan and Metal backends for the decode engine
//! (amafloat-engine vkfast.rs / vkq4.rs / vkprefill.rs): buffers with device addresses,
//! recorded graphs of ops.comp kernels, transfers. The kernels are the same GLSL on both
//! (Metal: translated to MSL at build time), so the engine code is shared and each
//! backend only provides memory, dispatch and synchronization.

use anyhow::{Result, bail};
use bytemuck::Pod;

use amafloat_core::hgemv::HgemvLayout;

#[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
use crate::emu;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
use crate::metal;
#[cfg(feature = "vulkan")]
use crate::vulkan;

/// The GPU API of a [`Gpu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    Vulkan,
    Metal,
}

impl Api {
    pub fn name(self) -> &'static str {
        match self {
            Api::Vulkan => "vulkan",
            Api::Metal => "metal",
        }
    }
}

enum Imp {
    #[cfg(feature = "vulkan")]
    Vk(vulkan::Vulkan),
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    Mtl(metal::Metal),
    #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
    Emu(emu::Emu),
}

enum BufImp {
    #[cfg(feature = "vulkan")]
    Vk(vulkan::Buffer),
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    Mtl(metal::Buffer),
    #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
    Emu(emu::Buffer),
}

/// A device buffer. Freed on drop.
pub struct Buffer {
    /// Device address (what the op table holds).
    pub addr: u64,
    pub size: u64,
    imp: BufImp,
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

/// A descriptor-bound kernel launch (only the embedding row gather is used).
pub struct Dispatch<'a> {
    w: &'a HgemvGpu,
    ids: &'a Buffer,
    num_ids: usize,
    out: &'a Buffer,
    scale: Option<f32>,
}

/// One step of a [`Graph`].
pub enum Step<'a> {
    /// An ops.comp kernel on op `idx` of the table; `spec` = (x staging length in uvec4,
    /// input mode, output mode).
    Op { kernel: &'static str, spec: [u32; 3], idx: i32, groups: u32 },
    /// As `Op` on a grid (x, y): workgroup y runs op `idx + y` (batched prefill).
    OpGrid { kernel: &'static str, spec: [u32; 3], idx: i32, groups: [u32; 2] },
    /// A descriptor-bound kernel ([`Gpu::gather`]).
    Desc(Dispatch<'a>),
    /// Copy `size` bytes between buffers.
    Copy { src: &'a Buffer, src_off: u64, dst: &'a Buffer, dst_off: u64, size: u64 },
}

enum GraphImp {
    #[cfg(feature = "vulkan")]
    Vk(vulkan::Graph),
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    Mtl(metal::Graph),
    #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
    Emu(emu::Graph),
}

/// Recorded steps (a barrier after each), submitted as often as needed with
/// [`Gpu::submit`]. The buffers it uses must outlive it.
pub struct Graph {
    /// Steps (dispatches and copies).
    pub len: usize,
    imp: GraphImp,
}

/// A GPU for the decode engine.
pub struct Gpu {
    pub api: Api,
    /// Device name.
    pub name: String,
    /// Multiprocessors / compute units / GPU cores (sizes the workgroup counts).
    pub cores: u32,
    /// The ops.comp kernels run (Vulkan: bufferDeviceAddress, scalar layout, 16-bit
    /// storage; Metal: Metal 3).
    pub ops: bool,
    /// Host-visible memory is device memory (unified memory, resizable BAR).
    pub unified: bool,
    imp: Imp,
}

macro_rules! on {
    ($s:expr, $d:ident => $e:expr) => {
        match &$s.imp {
            #[cfg(feature = "vulkan")]
            Imp::Vk($d) => $e,
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Imp::Mtl($d) => $e,
            #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
            Imp::Emu($d) => $e,
        }
    };
}

#[cfg(feature = "vulkan")]
fn vkb(b: &Buffer) -> &vulkan::Buffer {
    match &b.imp {
        BufImp::Vk(x) => x,
        #[allow(unreachable_patterns)]
        _ => panic!("a buffer of another GPU API"),
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
fn mtb(b: &Buffer) -> &metal::Buffer {
    match &b.imp {
        BufImp::Mtl(x) => x,
        #[allow(unreachable_patterns)]
        _ => panic!("a buffer of another GPU API"),
    }
}

/// The backend buffer inside a [`Buffer`] (panics on a buffer of another API).
trait Pick {
    type B;
    fn pick<'a>(&self, b: &'a Buffer) -> &'a Self::B;
}

#[cfg(feature = "vulkan")]
impl Pick for vulkan::Vulkan {
    type B = vulkan::Buffer;
    fn pick<'a>(&self, b: &'a Buffer) -> &'a vulkan::Buffer {
        vkb(b)
    }
}

#[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
fn emb(b: &Buffer) -> &emu::Buffer {
    match &b.imp {
        BufImp::Emu(x) => x,
        #[allow(unreachable_patterns)]
        _ => panic!("a buffer of another GPU API"),
    }
}

#[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
impl Pick for emu::Emu {
    type B = emu::Buffer;
    fn pick<'a>(&self, b: &'a Buffer) -> &'a emu::Buffer {
        emb(b)
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
impl Pick for metal::Metal {
    type B = metal::Buffer;
    fn pick<'a>(&self, b: &'a Buffer) -> &'a metal::Buffer {
        mtb(b)
    }
}

impl Buffer {
    /// The host mapping of a host-visible buffer (Metal: every buffer).
    pub fn host(&self) -> Option<&[u8]> {
        match &self.imp {
            #[cfg(feature = "vulkan")]
            BufImp::Vk(b) => b.host(),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            BufImp::Mtl(b) => b.host(),
            #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
            BufImp::Emu(b) => b.host(),
        }
    }
    pub fn host_mut(&mut self) -> Option<&mut [u8]> {
        match &mut self.imp {
            #[cfg(feature = "vulkan")]
            BufImp::Vk(b) => b.host_mut(),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            BufImp::Mtl(b) => b.host_mut(),
            #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
            BufImp::Emu(b) => b.host_mut(),
        }
    }
}

impl Gpu {
    /// Open device `index` (Vulkan enumeration order; Metal: the system default device).
    pub fn new(api: Api, index: Option<usize>) -> Result<Self> {
        match api {
            #[cfg(feature = "vulkan")]
            Api::Vulkan => {
                let v = vulkan::Vulkan::new(index)?;
                Ok(Self { api, name: v.name.clone(), cores: v.cores, ops: v.ops, unified: v.unified, imp: Imp::Vk(v) })
            }
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Api::Metal => {
                anyhow::ensure!(index.is_none_or(|i| i == 0), "Metal: only the default device (0)");
                let m = metal::Metal::new()?;
                Ok(Self { api, name: m.name.clone(), cores: m.cores, ops: m.ops, unified: true, imp: Imp::Mtl(m) })
            }
            #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
            Api::Metal => {
                let _ = index;
                let m = emu::Emu::new()?;
                Ok(Self { api, name: m.name.clone(), cores: m.cores, ops: true, unified: true, imp: Imp::Emu(m) })
            }
            #[allow(unreachable_patterns)]
            _ => {
                let _ = index;
                bail!("this build has no {} backend", api.name())
            }
        }
    }

    /// Shared memory per workgroup the 2- and 4-token GEMV kernels (`op_gemv_t4`, `op_gemv_hz_t4`)
    /// can use; 0 where they are not built (Metal).
    pub fn spec_shared(&self) -> usize {
        match &self.imp {
            #[cfg(feature = "vulkan")]
            Imp::Vk(d) => d.max_shared as usize,
            #[allow(unreachable_patterns)]
            _ => 0,
        }
    }

    /// Shared (threadgroup) memory per workgroup.
    pub fn max_shared(&self) -> usize {
        match &self.imp {
            #[cfg(feature = "vulkan")]
            Imp::Vk(d) => d.max_shared as usize,
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Imp::Mtl(d) => d.max_threadgroup_memory,
            #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
            Imp::Emu(_) => emu::MAX_THREADGROUP_MEMORY,
        }
    }

    /// Warps (32-lane groups) the device keeps busy: pass to [`crate::suggest_slices`].
    pub fn warps(&self) -> usize {
        on!(self, d => d.warps())
    }

    fn wrap(b: impl Into<BufAny>) -> Buffer {
        b.into().0
    }

    /// Zeroed device buffer.
    pub fn alloc(&self, bytes: usize) -> Result<Buffer> {
        Ok(match &self.imp {
            #[cfg(feature = "vulkan")]
            Imp::Vk(d) => Self::wrap(d.alloc(bytes)?),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Imp::Mtl(d) => Self::wrap(d.try_alloc(bytes)?),
            #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
            Imp::Emu(d) => Self::wrap(d.try_alloc(bytes)?),
        })
    }

    /// Zeroed host-visible buffer, mapped. `device_local`: prefer memory that is also
    /// device local.
    pub fn alloc_host(&self, bytes: usize, device_local: bool) -> Result<Buffer> {
        Ok(match &self.imp {
            #[cfg(feature = "vulkan")]
            Imp::Vk(d) => Self::wrap(d.alloc_host(bytes, device_local)?),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Imp::Mtl(d) => Self::wrap(d.alloc_host(bytes, device_local)?),
            #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
            Imp::Emu(d) => Self::wrap(d.alloc_host(bytes, device_local)?),
        })
    }

    /// Whether `b` is in device-local memory.
    pub fn is_device_local(&self, b: &Buffer) -> bool {
        match &self.imp {
            #[cfg(feature = "vulkan")]
            Imp::Vk(d) => d.is_device_local(vkb(b)),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Imp::Mtl(_) => {
                let _ = b;
                true
            }
            #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
            Imp::Emu(_) => {
                let _ = b;
                true
            }
        }
    }

    /// Device buffer whose contents are undefined until [`Self::write_new`].
    fn alloc_uninit(&self, bytes: usize) -> Result<Buffer> {
        match &self.imp {
            #[cfg(feature = "vulkan")]
            Imp::Vk(d) => Ok(Self::wrap(d.alloc_uninit(bytes)?)),
            #[allow(unreachable_patterns)]
            _ => self.alloc(bytes),
        }
    }

    /// Set new buffers: each to its data, then zeros. Vulkan: in one transfer.
    fn write_new(&self, writes: &[(&Buffer, &[u8])]) -> Result<()> {
        match &self.imp {
            #[cfg(feature = "vulkan")]
            Imp::Vk(d) => d.write_new(&writes.iter().map(|&(b, x)| (vkb(b), x)).collect::<Vec<_>>()),
            // Shared memory, zeroed by `alloc`.
            #[allow(unreachable_patterns)]
            _ => self.write_many(&writes.iter().map(|&(b, x)| (b, 0, x)).collect::<Vec<_>>()),
        }
    }

    /// Free what uploads keep between calls (after loading a model).
    pub fn free_stage(&self) {
        #[cfg(feature = "vulkan")]
        #[allow(irrefutable_let_patterns)]
        if let Imp::Vk(d) = &self.imp {
            d.free_stage();
        }
    }

    /// Device copy of `data`.
    pub fn upload<T: Pod>(&self, data: &[T]) -> Result<Buffer> {
        let b = self.alloc_uninit(std::mem::size_of_val(data))?;
        self.write_new(&[(&b, bytemuck::cast_slice(data))])?;
        Ok(b)
    }

    /// Copy `data` to the start of `b`.
    pub fn write<T: Pod>(&self, b: &Buffer, data: &[T]) -> Result<()> {
        self.write_at(b, 0, data)
    }

    /// Copy `data` to byte offset `off` of `b`.
    pub fn write_at<T: Pod>(&self, b: &Buffer, off: usize, data: &[T]) -> Result<()> {
        on!(self, d => d.write_at(d.pick(b), off, data))
    }

    /// The first `len` elements of `b`.
    pub fn read<T: Pod>(&self, b: &Buffer, len: usize) -> Result<Vec<T>> {
        let bytes = self.read_ranges(b, &[(0, len * size_of::<T>())])?;
        let mut out = vec![T::zeroed(); len];
        bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&bytes);
        Ok(out)
    }

    /// Byte ranges `(offset, length)` of `b`, concatenated.
    pub fn read_ranges(&self, b: &Buffer, ranges: &[(usize, usize)]) -> Result<Vec<u8>> {
        on!(self, d => d.read_ranges(d.pick(b), ranges))
    }

    /// Write `data` to the byte ranges `(offset, length)` of `b` in order.
    pub fn write_ranges(&self, b: &Buffer, ranges: &[(usize, usize)], data: &[u8]) -> Result<()> {
        on!(self, d => d.write_ranges(d.pick(b), ranges, data))
    }

    /// Buffer-to-buffer copies `(src, src offset, dst, dst offset, bytes)`.
    pub fn copy_many(&self, copies: &[(&Buffer, usize, &Buffer, usize, usize)]) -> Result<()> {
        on!(self, d => {
            let c: Vec<_> = copies.iter().map(|&(s, so, t, to, n)| (d.pick(s), so, d.pick(t), to, n)).collect();
            d.copy_many(&c)
        })
    }

    /// Independent copies and small table updates (4-byte multiples, up to 64 KiB each).
    pub fn copy_and_update(&self, copies: &[(&Buffer, usize, &Buffer, usize, usize)], updates: &[(&Buffer, usize, &[u8])]) -> Result<()> {
        match &self.imp {
            #[cfg(feature = "vulkan")]
            Imp::Vk(d) => {
                let c: Vec<_> = copies.iter().map(|&(s, so, t, to, n)| (vkb(s), so, vkb(t), to, n)).collect();
                let u: Vec<_> = updates.iter().map(|&(b, o, x)| (vkb(b), o, x)).collect();
                d.copy_and_update(&c, &u)
            }
            #[allow(unreachable_patterns)]
            _ => {
                self.copy_many(copies)?;
                self.write_many(updates)
            }
        }
    }

    /// Writes `(buffer, byte offset, bytes)` in one transfer.
    pub fn write_many(&self, writes: &[(&Buffer, usize, &[u8])]) -> Result<()> {
        on!(self, d => {
            let w: Vec<_> = writes.iter().map(|&(b, o, x)| (d.pick(b), o, x)).collect();
            d.write_many(&w)
        })
    }

    /// Copy the first `size` bytes of `src` to the start of `dst`.
    pub fn copy(&self, src: &Buffer, dst: &Buffer, size: usize) -> Result<()> {
        on!(self, d => d.copy(d.pick(src), d.pick(dst), size))
    }

    /// Zero the whole buffer.
    pub fn fill_zero(&self, b: &Buffer) -> Result<()> {
        on!(self, d => d.fill_zero(d.pick(b)))
    }

    /// Largest device-local heap and the host-visible memory (bytes); Metal: the
    /// recommended working set and 0.
    pub fn memory(&self) -> (u64, u64) {
        on!(self, d => d.memory())
    }

    /// Current usage and budget of device memory, if known.
    pub fn device_budget(&self) -> Option<(u64, u64)> {
        on!(self, d => d.device_budget())
    }

    /// A matrix in device memory and its `HMat` descriptor (ops.comp).
    pub fn upload_hgemv(&self, h: &HgemvLayout) -> Result<(HgemvGpu, Buffer)> {
        crate::check_shape(h.n, h.k)?;
        anyhow::ensure!(h.rows == crate::ROWS && h.lb == 8, "kernels need rows = {}, lb = 8 (got {}, {})", crate::ROWS, h.rows, h.lb);
        let parts: [&[u8]; 4] = [bytemuck::cast_slice(&h.stream), bytemuck::cast_slice(&h.slice_off), &h.lo, bytemuck::cast_slice(&h.lut)];
        let [stream, off, lo, lut] = parts.map(|p| self.alloc_uninit(p.len()));
        let g = HgemvGpu { n: h.n, k: h.k, slices: h.slices, stream: stream?, off: off?, lo: lo?, lut: lut? };
        let d = [g.stream.addr, g.off.addr, g.lo.addr, g.lut.addr, h.slices as u64 | (h.n as u64) << 32, 0u64];
        let desc = self.alloc_uninit(size_of_val(&d))?;
        let [stream, off, lo, lut] = parts;
        self.write_new(&[(&g.stream, stream), (&g.off, off), (&g.lo, lo), (&g.lut, lut), (&desc, bytemuck::cast_slice(&d))])?;
        Ok((g, desc))
    }

    /// Rows `ids` (u32) of `w` to BF16 `out` (`num_ids * k`), times `scale` if given.
    pub fn gather<'a>(&self, w: &'a HgemvGpu, ids: &'a Buffer, num_ids: usize, out: &'a Buffer, scale: Option<f32>) -> Dispatch<'a> {
        Dispatch { w, ids, num_ids, out, scale }
    }

    /// Record `steps` (ops of the table at `ops`) into a reusable graph.
    pub fn record(&self, ops: u64, steps: &[Step]) -> Result<Graph> {
        let len = steps.len();
        let imp = match &self.imp {
            #[cfg(feature = "vulkan")]
            Imp::Vk(d) => {
                use vulkan::Step as S;
                let v: Vec<S> = steps
                    .iter()
                    .map(|s| match *s {
                        Step::Op { kernel, spec, idx, groups } => S::Op { kernel, spec, idx, groups },
                        Step::OpGrid { kernel, spec, idx, groups } => S::OpGrid { kernel, spec, idx, groups },
                        Step::Desc(ref x) => S::Desc(vulkan::Dispatch {
                            kernel: "gather",
                            xs_len: 0,
                            bufs: [
                                Some(vkb(&x.w.stream)),
                                Some(vkb(&x.w.off)),
                                Some(vkb(&x.w.lo)),
                                Some(vkb(&x.w.lut)),
                                None,
                                Some(vkb(x.out)),
                                Some(vkb(x.ids)),
                                None,
                            ],
                            push: vulkan::Push {
                                n: x.w.n as i32,
                                k: x.w.k as i32,
                                s: x.w.slices as i32,
                                has_scale: x.scale.is_some() as i32,
                                num_ids: x.num_ids as i32,
                                scale: x.scale.unwrap_or(1.0),
                                ..Default::default()
                            },
                            groups: (x.num_ids as u32).div_ceil(crate::WPB).max(1),
                        }),
                        Step::Copy { src, src_off, dst, dst_off, size } => S::Copy { src: vkb(src), src_off, dst: vkb(dst), dst_off, size },
                    })
                    .collect();
                GraphImp::Vk(d.record(ops, &v)?)
            }
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Imp::Mtl(d) => {
                use metal::Step as S;
                let v: Vec<S> = steps
                    .iter()
                    .map(|s| match *s {
                        Step::Op { kernel, spec, idx, groups } => S::Op { kernel, spec, idx, groups },
                        Step::OpGrid { kernel, spec, idx, groups } => S::OpGrid { kernel, spec, idx, groups },
                        Step::Desc(ref x) => S::Desc(metal::Dispatch {
                            kernel: "gather",
                            hx: false,
                            xs_bytes: 0,
                            bufs: [
                                Some(mtb(&x.w.stream)),
                                Some(mtb(&x.w.off)),
                                Some(mtb(&x.w.lo)),
                                Some(mtb(&x.w.lut)),
                                None,
                                Some(mtb(x.out)),
                                Some(mtb(x.ids)),
                                None,
                            ],
                            params: metal::Params {
                                n: x.w.n as i32,
                                k: x.w.k as i32,
                                s: x.w.slices as i32,
                                has_scale: x.scale.is_some() as i32,
                                num_ids: x.num_ids as i32,
                                scale: x.scale.unwrap_or(1.0),
                                ..Default::default()
                            },
                            groups: x.num_ids.div_ceil(crate::WPB as usize).max(1),
                        }),
                        Step::Copy { src, src_off, dst, dst_off, size } => S::Copy { src: mtb(src), src_off, dst: mtb(dst), dst_off, size },
                    })
                    .collect();
                GraphImp::Mtl(d.record(ops, &v)?)
            }
            #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
            Imp::Emu(d) => {
                use emu::Step as S;
                let v: Vec<S> = steps
                    .iter()
                    .map(|s| match *s {
                        Step::Op { kernel, spec, idx, groups } => S::Op { kernel, spec, idx, groups },
                        Step::OpGrid { kernel, spec, idx, groups } => S::OpGrid { kernel, spec, idx, groups },
                        Step::Desc(ref x) => S::Gather {
                            w: [emb(&x.w.stream), emb(&x.w.off), emb(&x.w.lo), emb(&x.w.lut)],
                            ids: emb(x.ids),
                            out: emb(x.out),
                            params: emu::Params {
                                n: x.w.n as i32,
                                k: x.w.k as i32,
                                s: x.w.slices as i32,
                                has_scale: x.scale.is_some() as i32,
                                num_ids: x.num_ids as i32,
                                scale: x.scale.unwrap_or(1.0),
                                ..Default::default()
                            },
                        },
                        Step::Copy { src, src_off, dst, dst_off, size } => S::Copy { src: emb(src), src_off, dst: emb(dst), dst_off, size },
                    })
                    .collect();
                GraphImp::Emu(d.record(ops, &v)?)
            }
        };
        Ok(Graph { len, imp })
    }

    /// Submit graphs in order (`count` times each) as one batch and wait.
    pub fn submit(&self, graphs: &[(&Graph, usize)]) -> Result<()> {
        match &self.imp {
            #[cfg(feature = "vulkan")]
            Imp::Vk(d) => {
                let g: Vec<_> = graphs
                    .iter()
                    .map(|&(g, n)| match &g.imp {
                        GraphImp::Vk(x) => (x, n),
                        #[allow(unreachable_patterns)]
                        _ => panic!("a graph of another GPU API"),
                    })
                    .collect();
                d.submit(&g)
            }
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Imp::Mtl(d) => {
                let g: Vec<_> = graphs
                    .iter()
                    .map(|&(g, n)| match &g.imp {
                        GraphImp::Mtl(x) => (x, n),
                        #[allow(unreachable_patterns)]
                        _ => panic!("a graph of another GPU API"),
                    })
                    .collect();
                d.submit(&g)
            }
            #[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
            Imp::Emu(d) => {
                let g: Vec<_> = graphs
                    .iter()
                    .map(|&(g, n)| match &g.imp {
                        GraphImp::Emu(x) => (x, n),
                        #[allow(unreachable_patterns)]
                        _ => panic!("a graph of another GPU API"),
                    })
                    .collect();
                d.submit(&g)
            }
        }
    }
}

/// A backend buffer converted to a [`Buffer`].
struct BufAny(Buffer);

#[cfg(feature = "vulkan")]
impl From<vulkan::Buffer> for BufAny {
    fn from(b: vulkan::Buffer) -> Self {
        BufAny(Buffer { addr: b.addr, size: b.size, imp: BufImp::Vk(b) })
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
impl From<metal::Buffer> for BufAny {
    fn from(b: metal::Buffer) -> Self {
        BufAny(Buffer { addr: b.addr, size: b.size as u64, imp: BufImp::Mtl(b) })
    }
}

#[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
impl From<emu::Buffer> for BufAny {
    fn from(b: emu::Buffer) -> Self {
        BufAny(Buffer { addr: b.addr, size: b.size as u64, imp: BufImp::Emu(b) })
    }
}
