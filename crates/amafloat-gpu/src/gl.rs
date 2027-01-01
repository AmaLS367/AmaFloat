//! OpenGL 4.3 compute without a window: EGL for the context, buffers, programs and dispatches.
//! For GPUs that have no Vulkan and no current CUDA (NVIDIA Fermi on nouveau was the first).
//! libEGL is loaded at run time, so nothing is needed to build it.

use std::cell::Cell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::{null, null_mut};
use std::rc::Rc;

use anyhow::{Context, Result, bail, ensure};

type Ptr = *mut c_void;

/// Shader storage and texture buffer binding targets.
const SSBO: u32 = 0x90D2;
const TEXTURE_BUFFER: u32 = 0x8C2A;
const COPY_READ: u32 = 0x8F36;
const COPY_WRITE: u32 = 0x8F37;

/// The entry points used, resolved with eglGetProcAddress.
macro_rules! gl_fns {
    ($($field:ident = $name:literal ($($t:ty),*) $(-> $r:ty)?;)*) => {
        struct Fns { $($field: unsafe extern "system" fn($($t),*) $(-> $r)?,)* }
        impl Fns {
            fn load(get: unsafe extern "system" fn(*const c_char) -> Ptr) -> Result<Self> {
                Ok(Self { $($field: {
                    // SAFETY: a null-terminated name; the current context is OpenGL 4.3 core,
                    // which has every function of the list with this signature.
                    unsafe {
                        let p = get(concat!($name, "\0").as_ptr().cast());
                        ensure!(!p.is_null(), "OpenGL has no {}", $name);
                        std::mem::transmute::<Ptr, unsafe extern "system" fn($($t),*) $(-> $r)?>(p)
                    }
                },)* })
            }
        }
    };
}

gl_fns! {
    get_string = "glGetString"(u32) -> *const c_char;
    get_integer = "glGetIntegerv"(u32, *mut i32);
    get_integer_i = "glGetIntegeri_v"(u32, u32, *mut i32);
    get_error = "glGetError"() -> u32;
    create_shader = "glCreateShader"(u32) -> u32;
    shader_source = "glShaderSource"(u32, i32, *const *const c_char, *const i32);
    compile_shader = "glCompileShader"(u32);
    shader_iv = "glGetShaderiv"(u32, u32, *mut i32);
    shader_log = "glGetShaderInfoLog"(u32, i32, *mut i32, *mut c_char);
    delete_shader = "glDeleteShader"(u32);
    create_program = "glCreateProgram"() -> u32;
    attach_shader = "glAttachShader"(u32, u32);
    link_program = "glLinkProgram"(u32);
    program_iv = "glGetProgramiv"(u32, u32, *mut i32);
    program_log = "glGetProgramInfoLog"(u32, i32, *mut i32, *mut c_char);
    delete_program = "glDeleteProgram"(u32);
    use_program = "glUseProgram"(u32);
    uniform_uiv = "glUniform1uiv"(i32, i32, *const u32);
    dispatch = "glDispatchCompute"(u32, u32, u32);
    memory_barrier = "glMemoryBarrier"(u32);
    finish = "glFinish"();
    gen_buffers = "glGenBuffers"(i32, *mut u32);
    delete_buffers = "glDeleteBuffers"(i32, *const u32);
    bind_buffer = "glBindBuffer"(u32, u32);
    bind_base = "glBindBufferBase"(u32, u32, u32);
    buffer_data = "glBufferData"(u32, isize, *const c_void, u32);
    buffer_sub_data = "glBufferSubData"(u32, isize, isize, *const c_void);
    get_buffer_sub_data = "glGetBufferSubData"(u32, isize, isize, *mut c_void);
    copy_buffer = "glCopyBufferSubData"(u32, u32, isize, isize, isize);
    clear_buffer = "glClearBufferData"(u32, u32, u32, u32, *const c_void);
    gen_textures = "glGenTextures"(i32, *mut u32);
    delete_textures = "glDeleteTextures"(i32, *const u32);
    active_texture = "glActiveTexture"(u32);
    bind_texture = "glBindTexture"(u32, u32);
    tex_buffer = "glTexBuffer"(u32, u32, u32);
}

/// The EGL functions used.
struct Egl {
    get_error: unsafe extern "system" fn() -> i32,
    make_current: unsafe extern "system" fn(Ptr, Ptr, Ptr, Ptr) -> u32,
    get_current: unsafe extern "system" fn() -> Ptr,
    destroy_context: unsafe extern "system" fn(Ptr, Ptr) -> u32,
    initialize: unsafe extern "system" fn(Ptr, *mut i32, *mut i32) -> u32,
    bind_api: unsafe extern "system" fn(u32) -> u32,
    create_context: unsafe extern "system" fn(Ptr, Ptr, Ptr, *const i32) -> Ptr,
    query_string: unsafe extern "system" fn(Ptr, i32) -> *const c_char,
    get_proc: unsafe extern "system" fn(*const c_char) -> Ptr,
    _lib: libloading::Library,
}

impl Egl {
    fn open() -> Result<Self> {
        // SAFETY: the system's EGL library; the signatures are those of EGL 1.5.
        unsafe {
            let lib = ["libEGL.so.1", "libEGL.so"]
                .iter()
                .find_map(|n| libloading::Library::new(n).ok())
                .context("no libEGL.so.1: the OpenGL backend needs EGL (Linux; Mesa or the NVIDIA driver)")?;
            macro_rules! sym {
                ($n:literal) => {
                    *lib.get(concat!($n, "\0").as_bytes()).with_context(|| format!("libEGL has no {}", $n))?
                };
            }
            Ok(Self {
                get_error: sym!("eglGetError"),
                make_current: sym!("eglMakeCurrent"),
                get_current: sym!("eglGetCurrentContext"),
                destroy_context: sym!("eglDestroyContext"),
                initialize: sym!("eglInitialize"),
                bind_api: sym!("eglBindAPI"),
                create_context: sym!("eglCreateContext"),
                query_string: sym!("eglQueryString"),
                get_proc: sym!("eglGetProcAddress"),
                _lib: lib,
            })
        }
    }

    /// An extension function, if EGL has it.
    fn ext<F: Copy>(&self, name: &CStr) -> Option<F> {
        const { assert!(size_of::<F>() == size_of::<Ptr>()) };
        // SAFETY: the callers give `F` the extension's signature.
        unsafe {
            let p = (self.get_proc)(name.as_ptr());
            (!p.is_null()).then(|| std::mem::transmute_copy::<Ptr, F>(&p))
        }
    }

    /// A context on `display`, made current.
    fn context(&self, display: Ptr) -> Result<Ptr> {
        // SAFETY: plain EGL calls; the attribute list ends with EGL_NONE.
        unsafe {
            ensure!(!display.is_null(), "no display");
            ensure!((self.initialize)(display, null_mut(), null_mut()) != 0, "eglInitialize: 0x{:x}", (self.get_error)());
            let ext = (self.query_string)(display, 0x3055);
            let ext = if ext.is_null() { "".into() } else { CStr::from_ptr(ext).to_string_lossy() };
            ensure!(ext.contains("EGL_KHR_surfaceless_context"), "EGL has no EGL_KHR_surfaceless_context");
            ensure!((self.bind_api)(0x30A2) != 0, "no desktop OpenGL");
            // Version 4.3, core profile, no config.
            let attrs = [0x3098, 4, 0x30FB, 3, 0x30FD, 1, 0x3038];
            let ctx = (self.create_context)(display, null_mut(), null_mut(), attrs.as_ptr());
            ensure!(!ctx.is_null(), "no OpenGL 4.3 core context (EGL error 0x{:x})", (self.get_error)());
            if (self.make_current)(display, null_mut(), null_mut(), ctx) == 0 {
                let e = (self.get_error)();
                (self.destroy_context)(display, ctx);
                bail!("eglMakeCurrent: 0x{e:x}");
            }
            Ok(ctx)
        }
    }

    /// The displays to try: one per EGL device, then Mesa's default one.
    fn displays(&self) -> Vec<Ptr> {
        type QueryDevices = unsafe extern "system" fn(i32, *mut Ptr, *mut i32) -> u32;
        type PlatformDisplay = unsafe extern "system" fn(u32, Ptr, *const i32) -> Ptr;
        let Some(display) = self.ext::<PlatformDisplay>(c"eglGetPlatformDisplayEXT") else { return Vec::new() };
        let mut v = Vec::new();
        // SAFETY: `devices` has room for the count passed.
        unsafe {
            if let Some(query) = self.ext::<QueryDevices>(c"eglQueryDevicesEXT") {
                let (mut devices, mut n) = ([null_mut(); 16], 0);
                if (query)(16, devices.as_mut_ptr(), &mut n) != 0 {
                    v.extend(devices[..n as usize].iter().map(|&d| display(0x313F, d, null())));
                }
            }
            v.push(display(0x31DD, null_mut(), null()));
        }
        v.retain(|d| !d.is_null());
        v
    }
}

struct Ctx {
    egl: Egl,
    display: Ptr,
    ctx: Ptr,
    gl: Fns,
}

impl Ctx {
    /// Make this context the thread's (another `Gl` may have been used in between).
    fn bind(&self) {
        // SAFETY: a live context of this thread (`Ctx` is not Send).
        unsafe {
            if (self.egl.get_current)() != self.ctx {
                (self.egl.make_current)(self.display, null_mut(), null_mut(), self.ctx);
            }
        }
    }
}

impl Drop for Ctx {
    fn drop(&mut self) {
        // SAFETY: nothing uses the context after this; buffers and programs hold an Rc of it.
        unsafe {
            if (self.egl.get_current)() == self.ctx {
                (self.egl.make_current)(self.display, null_mut(), null_mut(), null_mut());
            }
            (self.egl.destroy_context)(self.display, self.ctx);
        }
    }
}

/// A buffer in device memory, with a texture view of it if it holds weights.
pub struct Buffer {
    ctx: Rc<Ctx>,
    id: u32,
    texture: u32,
    pub size: usize,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.ctx.bind();
        // SAFETY: names made by this context; 0 is ignored.
        unsafe {
            (self.ctx.gl.delete_textures)(1, &self.texture);
            (self.ctx.gl.delete_buffers)(1, &self.id);
        }
    }
}

pub struct Program {
    ctx: Rc<Ctx>,
    id: u32,
}

impl Drop for Program {
    fn drop(&mut self) {
        self.ctx.bind();
        // SAFETY: a program of this context.
        unsafe { (self.ctx.gl.delete_program)(self.id) }
    }
}

/// An OpenGL 4.3 compute device. Lives on the thread that made it.
pub struct Gl {
    ctx: Rc<Ctx>,
    pub name: String,
    /// Largest shader storage block, bytes.
    pub max_ssbo: usize,
    /// Largest texture buffer of 16-byte texels, bytes.
    pub max_texture: usize,
    /// Program in use (0: none).
    current: Cell<u32>,
}

impl Gl {
    /// Device `device` (a number of [`Gl::list`]; default: AMAF_GL_DEVICE, else the first that
    /// is not a CPU rasterizer).
    pub fn new(device: Option<usize>) -> Result<Self> {
        let device = device.or_else(|| std::env::var("AMAF_GL_DEVICE").ok()?.parse().ok());
        let n = Egl::open()?.displays().len();
        let (mut software, mut errors) = (None, Vec::new());
        for i in device.map_or(0..n, |d| d..d + 1) {
            match Self::open(i) {
                Ok(g) if device.is_some() || !g.software() => return Ok(g),
                Ok(g) => software = software.or(Some(g)),
                Err(e) => errors.push(format!("device {i}: {e:#}")),
            }
        }
        software.with_context(|| format!("no OpenGL 4.3 device ({})", if errors.is_empty() { "EGL lists none".into() } else { errors.join("; ") }))
    }

    /// Names of the devices by number (None: not usable).
    pub fn list() -> Result<Vec<Option<String>>> {
        Ok((0..Egl::open()?.displays().len()).map(|i| Self::open(i).ok().map(|g| g.name)).collect())
    }

    fn software(&self) -> bool {
        ["llvmpipe", "softpipe", "swrast"].iter().any(|s| self.name.contains(s))
    }

    fn open(i: usize) -> Result<Self> {
        let egl = Egl::open()?;
        let display = *egl.displays().get(i).with_context(|| format!("no EGL device {i}"))?;
        let ctx = egl.context(display)?;
        let gl = Fns::load(egl.get_proc)?;
        let int = |e: u32| {
            let mut v = [0i32; 4];
            // SAFETY: room for the largest of these queries.
            unsafe { (gl.get_integer)(e, v.as_mut_ptr()) };
            v[0].max(0) as usize
        };
        // SAFETY: GL_RENDERER of a current context is a static string.
        let name = unsafe {
            let p = (gl.get_string)(0x1F01);
            if p.is_null() { "OpenGL".into() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
        };
        let (max_ssbo, max_texture) = (int(0x90DE), int(0x8C2B).saturating_mul(16));
        Ok(Self { ctx: Rc::new(Ctx { egl, display, ctx, gl }), name, max_ssbo, max_texture, current: Cell::new(0) })
    }

    /// Call before a series of `run`, `read` or `write`.
    pub fn bind(&self) {
        self.ctx.bind();
    }

    /// The first error since the last call.
    pub fn check(&self, what: &str) -> Result<()> {
        // SAFETY: no arguments.
        let e = unsafe { (self.ctx.gl.get_error)() };
        // (Out of memory leaves the state undefined, the others are bugs here.)
        ensure!(e == 0, "OpenGL: {what}: {}", if e == 0x0505 { "out of memory".into() } else { format!("error 0x{e:x}") });
        Ok(())
    }

    /// `size` bytes of device memory, zeroed if `zero`.
    pub fn alloc(&self, size: usize, zero: bool) -> Result<Buffer> {
        self.bind();
        let gl = &self.ctx.gl;
        let mut b = Buffer { ctx: self.ctx.clone(), id: 0, texture: 0, size };
        // SAFETY: a null pointer allocates; the clear value is one R32UI zero.
        unsafe {
            (gl.gen_buffers)(1, &mut b.id);
            (gl.bind_buffer)(SSBO, b.id);
            (gl.buffer_data)(SSBO, size as isize, null(), 0x88E8);
            self.check(&format!("{:.1} MiB buffer", size as f64 / (1 << 20) as f64))?;
            if zero {
                (gl.clear_buffer)(SSBO, 0x8236, 0x8D94, 0x1405, null());
                self.check("clear")?;
            }
        }
        Ok(b)
    }

    /// Let shaders read `b` as a `usamplerBuffer` (`float`: `samplerBuffer`) of 16-byte texels: on Fermi several times
    /// faster than as a storage block (the texture cache).
    pub fn texture(&self, b: &mut Buffer, float: bool) -> Result<()> {
        ensure!(b.size <= self.max_texture, "{} bytes do not fit in a texture buffer ({})", b.size, self.max_texture);
        self.bind();
        let gl = &self.ctx.gl;
        // SAFETY: a GL_RGBA32F or GL_RGBA32UI view of a live buffer.
        unsafe {
            (gl.gen_textures)(1, &mut b.texture);
            (gl.bind_texture)(TEXTURE_BUFFER, b.texture);
            (gl.tex_buffer)(TEXTURE_BUFFER, if float { 0x8814 } else { 0x8D70 }, b.id);
        }
        self.check("texture buffer")
    }

    pub fn write(&self, b: &Buffer, offset: usize, data: &[u8]) {
        assert!(offset + data.len() <= b.size, "write past the buffer's end");
        self.bind();
        // SAFETY: in bounds, `data` is read during the call.
        unsafe {
            (self.ctx.gl.bind_buffer)(COPY_WRITE, b.id);
            (self.ctx.gl.buffer_sub_data)(COPY_WRITE, offset as isize, data.len() as isize, data.as_ptr().cast());
        }
    }

    pub fn read(&self, b: &Buffer, offset: usize, out: &mut [u8]) {
        assert!(offset + out.len() <= b.size, "read past the buffer's end");
        self.bind();
        // SAFETY: in bounds; BUFFER_UPDATE waits for the shaders' writes.
        unsafe {
            (self.ctx.gl.memory_barrier)(0x200);
            (self.ctx.gl.bind_buffer)(COPY_READ, b.id);
            (self.ctx.gl.get_buffer_sub_data)(COPY_READ, offset as isize, out.len() as isize, out.as_mut_ptr().cast());
        }
    }

    /// `read` through `stage`, a buffer the driver keeps in host memory: reading device memory
    /// directly goes over PCIe a word at a time on some drivers.
    pub fn read_staged(&self, b: &Buffer, offset: usize, stage: &Buffer, out: &mut [u8]) {
        assert!(offset + out.len() <= b.size && out.len() <= stage.size, "read past the buffer's end");
        self.bind();
        let gl = &self.ctx.gl;
        // SAFETY: in bounds of both buffers.
        unsafe {
            (gl.memory_barrier)(0x200);
            (gl.bind_buffer)(COPY_READ, b.id);
            (gl.bind_buffer)(COPY_WRITE, stage.id);
            (gl.copy_buffer)(COPY_READ, COPY_WRITE, offset as isize, 0, out.len() as isize);
            (gl.get_buffer_sub_data)(COPY_WRITE, 0, out.len() as isize, out.as_mut_ptr().cast());
        }
    }

    /// A buffer for `read_staged`.
    pub fn stage(&self, size: usize) -> Result<Buffer> {
        self.bind();
        let gl = &self.ctx.gl;
        let mut b = Buffer { ctx: self.ctx.clone(), id: 0, texture: 0, size };
        // SAFETY: as `alloc`, GL_STREAM_READ.
        unsafe {
            (gl.gen_buffers)(1, &mut b.id);
            (gl.bind_buffer)(COPY_WRITE, b.id);
            (gl.buffer_data)(COPY_WRITE, size as isize, null(), 0x88E1);
        }
        self.check("staging buffer")?;
        Ok(b)
    }

    /// Compile a compute shader.
    pub fn program(&self, label: &str, source: &str) -> Result<Program> {
        self.bind();
        let gl = &self.ctx.gl;
        let src = CString::new(source)?;
        // SAFETY: `log` is as long as said; the shader is freed with its program.
        unsafe {
            let sh = (gl.create_shader)(0x91B9);
            (gl.shader_source)(sh, 1, &src.as_ptr(), null());
            (gl.compile_shader)(sh);
            let (mut ok, mut log) = (0, [0u8; 4096]);
            (gl.shader_iv)(sh, 0x8B81, &mut ok);
            if ok == 0 {
                (gl.shader_log)(sh, log.len() as i32, null_mut(), log.as_mut_ptr().cast());
                (gl.delete_shader)(sh);
                bail!("OpenGL shader {label}: {}", CStr::from_ptr(log.as_ptr().cast()).to_string_lossy());
            }
            let p = Program { ctx: self.ctx.clone(), id: (gl.create_program)() };
            (gl.attach_shader)(p.id, sh);
            (gl.link_program)(p.id);
            (gl.delete_shader)(sh);
            (gl.program_iv)(p.id, 0x8B82, &mut ok);
            if ok == 0 {
                (gl.program_log)(p.id, log.len() as i32, null_mut(), log.as_mut_ptr().cast());
                bail!("OpenGL program {label}: {}", CStr::from_ptr(log.as_ptr().cast()).to_string_lossy());
            }
            self.check(label)?;
            Ok(p)
        }
    }

    /// Bind a buffer to storage block `slot` of the next dispatches.
    pub fn bind_storage(&self, slot: u32, b: &Buffer) {
        // SAFETY: a live buffer.
        unsafe { (self.ctx.gl.bind_base)(SSBO, slot, b.id) }
    }

    /// Bind a buffer's texture view to `unit`.
    pub fn bind_texture(&self, unit: u32, b: &Buffer) {
        // SAFETY: a live texture (0 unbinds).
        unsafe {
            (self.ctx.gl.active_texture)(0x84C0 + unit);
            (self.ctx.gl.bind_texture)(TEXTURE_BUFFER, b.texture);
        }
    }

    /// Dispatch `p` with its uniform array at location 0; later dispatches see its writes (storage and texture reads).
    pub fn run(&self, p: &Program, uniforms: &[u32], x: u32, y: u32) {
        let gl = &self.ctx.gl;
        // SAFETY: the program is alive; the array is read during the call.
        unsafe {
            if self.current.replace(p.id) != p.id {
                (gl.use_program)(p.id);
            }
            (gl.uniform_uiv)(0, uniforms.len() as i32, uniforms.as_ptr());
            (gl.dispatch)(x, y, 1);
            (gl.memory_barrier)(0x2008);
        }
    }

    /// Wait for everything submitted.
    pub fn finish(&self) {
        self.bind();
        // SAFETY: no arguments.
        unsafe { (self.ctx.gl.finish)() }
    }

    /// Most workgroups of a dispatch in x.
    pub fn max_groups(&self) -> usize {
        let mut v = 0;
        // SAFETY: one integer.
        unsafe { (self.ctx.gl.get_integer_i)(0x91BE, 0, &mut v) };
        v.max(0) as usize
    }
}
