// A HIP runtime and HIPRTC that run kernels/flat.cu on the CPU, to test the AMD path without an
// AMD GPU (test_hip_cpu.py): "device" pointers are host pointers. FAKE_WAVE = lanes per wave.
//
// Every thread of a block is a fiber. A ballot waits until each lane of its wave is at a
// ballot, at a barrier or done, like the lanes of a hardware wave after a branch.
#include <ucontext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
static uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
static uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
struct Dim { int x; };

enum State { RUN, BALLOT, BARRIER, DONE };
struct Fiber {
    ucontext_t c;
    std::unique_ptr<char[]> stack;
    State state;
    bool vote;
    uint64_t result;
};
static ucontext_t scheduler;
static std::vector<Fiber> fibers;
static int current, wave = 32;
static Dim blockIdx, blockDim, gridDim;
static struct { struct { operator int() const { return current; } } x; } threadIdx;

static void yield(State s) {
    fibers[current].state = s;
    swapcontext(&fibers[current].c, &scheduler);
}
static void __syncthreads() { yield(BARRIER); }
static uint64_t __ballot(bool p) {
    fibers[current].vote = p;
    yield(BALLOT);
    return fibers[current].result;
}
static unsigned __lane_id() { return current % wave; }
static int __popc(unsigned v) { return __builtin_popcount(v); }
template <class T> static T __ldg(const T* p) { return *p; }
static unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
static float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static float __fmul_rn(float a, float b) { return a * b; }
static unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned s) { s &= 31; return s ? hi << s | lo >> (32 - s) : hi; }

#define __HIP__ 1
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(n)
#define __shared__ static  // one block runs at a time
#include "../kernels/flat.cu"

template <class F> static void run(int blocks, int threads, F body) {
    static F* job;
    job = &body;
    blockDim.x = threads, gridDim.x = blocks;
    for (blockIdx.x = 0; blockIdx.x < blocks; blockIdx.x++) {
        fibers.resize(threads);
        for (auto& f : fibers) {
            if (!f.stack) f.stack.reset(new char[1 << 16]);
            f.state = RUN;
            getcontext(&f.c);
            f.c.uc_stack = {f.stack.get(), 0, 1 << 16};
            f.c.uc_link = &scheduler;
            makecontext(&f.c, +[] { (*job)(); fibers[current].state = DONE; }, 0);
        }
        for (;;) {
            for (current = 0; current < threads; current++)
                if (fibers[current].state == RUN) swapcontext(&scheduler, &fibers[current].c);
            bool voted = false;
            for (int w = 0; w < threads; w += wave) {
                uint64_t mask = 0;
                const int end = std::min(w + wave, threads);
                for (int t = w; t < end; t++) mask |= uint64_t(fibers[t].state == BALLOT && fibers[t].vote) << (t - w);
                for (int t = w; t < end; t++)
                    if (fibers[t].state == BALLOT) fibers[t].result = mask, fibers[t].state = RUN, voted = true;
            }
            if (voted) continue;
            bool waiting = false;
            for (auto& f : fibers)
                if (f.state == BARRIER) f.state = RUN, waiting = true;
            if (!waiting) break;
        }
    }
}

static std::string kernel;
static std::vector<std::string> names;
static bool compiled;

extern "C" {
int hipGetDevice(int* d) { *d = 0; return 0; }
const char* hipGetErrorString(int) { return "fake error"; }
int hipModuleLoadData(void** m, const void* code) { *m = (void*)1; return memcmp(code, "FAKE", 4) ? 200 : 0; }
int hipModuleGetFunction(void** f, void* m, const char* name) {
    if (m != (void*)1) return 400;
    names.push_back(name);
    *f = (void*)names.size();
    return 0;
}
int hipHostRegister(void* p, size_t n, unsigned flags) { return p && n && !flags ? 0 : 1; }
int hipHostUnregister(void* p) { return p ? 0 : 1; }
int hipModuleLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shared,
                          void*, void** p, void** extra) {
    if (gy != 1 || gz != 1 || by != 1 || bz != 1 || shared || extra) return 1;
    wave = getenv("FAKE_WAVE") ? atoi(getenv("FAKE_WAVE")) : 32;
    const std::string& name = names.at((size_t)f - 1);
    if (name == "grid_decode") {
        const GridDesc d = *(GridDesc*)p[0];
        run(gx, bx, [&] { grid_decode(d); });
        return bx == 256 ? 0 : 1;
    }
    const Desc* d = *(const Desc**)p[0];
    const int nd = *(int*)p[1], blocks = *(int*)p[2];
#define CASE(n)                                                                     \
    if (name == "flat_decode_" #n) run(gx, bx, [&] { flat_decode_##n(d, nd, blocks); }); \
    else if (name == "byte_decode_" #n) run(gx, bx, [&] { byte_decode_##n(d, nd, blocks); });
    CASE(64) else CASE(128) else CASE(256) else return 500;
    return bx == (unsigned)atoi(name.c_str() + 12) ? 0 : 1;
}
int hiprtcCreateProgram(void** p, const char* src, const char*, int, const char**, const char**) {
    *p = (void*)1;
    return strstr(src, "byte_decode_128") ? 0 : 1;
}
int hiprtcCompileProgram(void*, int n, const char** o) {
    for (int i = 0; i < n; i++) compiled |= !strcmp(o[i], "--offload-arch=gfx1100");
    return compiled ? 0 : 6;
}
int hiprtcGetProgramLogSize(void*, size_t* n) { *n = 5; return 0; }
int hiprtcGetProgramLog(void*, char* s) { memcpy(s, "fail", 5); return 0; }
int hiprtcGetCodeSize(void*, size_t* n) { *n = 4; return 0; }
int hiprtcGetCode(void*, char* c) { memcpy(c, "FAKE", 4); return 0; }
int hiprtcDestroyProgram(void** p) { *p = nullptr; return 0; }
}
