// Runtime of the CPU emulator of the Metal decode kernels (feature `metal-emu`): runs the
// ops2cpp.py translations of the ops.comp MSL and the hand-written amafloat.metal `gather`
// (msl2cpp.py). A GPU thread is a fiber (ucontext); a worker OS thread runs one
// threadgroup's 256 fibers round-robin, switching at barriers and simdgroup shuffles;
// threadgroups of a dispatch run in parallel on a pool of workers.
#include <ucontext.h>

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#include "ops_emu.h"

thread_local EmuThread* emu_p;
uint emu_spec[3];

namespace {

typedef void (*KernelFn)(const void*);

enum { READY, AT_SG, AT_TG, DONE };
constexpr size_t STACK = 128 << 10;

struct Fiber {
    ucontext_t ctx;
    int state;
    EmuThread st;
    char* stack;
};

struct Worker {
    ucontext_t main;
    Fiber f[256];
    uint64_t slots[8][2][32];
    KernelFn fn;
    const void* pc;
    int cur;
    Worker() {
        for (auto& x : f) x.stack = (char*)std::malloc(STACK);
    }
    ~Worker() {
        for (auto& x : f) std::free(x.stack);
    }
    void resume(int i) {
        cur = i;
        emu_p = &f[i].st;
        swapcontext(&main, &f[i].ctx);
    }
    void group(uint3 wg, uint3 nwg);
};

thread_local Worker* worker;

void fiber_entry() {
    Worker* w = worker;
    w->fn(w->pc);
    w->f[w->cur].state = DONE;
    // uc_link returns to the scheduler.
}

void Worker::group(uint3 wg, uint3 nwg) {
    for (uint t = 0; t < 256; t++) {
        Fiber& x = f[t];
        x.state = READY;
        x.st = EmuThread{slots[t / 32], t % 32, t / 32, t, 0, wg, nwg};
        getcontext(&x.ctx);
        x.ctx.uc_stack.ss_sp = x.stack;
        x.ctx.uc_stack.ss_size = STACK;
        x.ctx.uc_link = &main;
        makecontext(&x.ctx, fiber_entry, 0);
    }
    for (;;) {
        for (int g = 0; g < 8; g++) {
            for (;;) {
                for (int i = g * 32; i < g * 32 + 32; i++)
                    if (f[i].state == READY) resume(i);
                int sg = 0;
                for (int i = g * 32; i < g * 32 + 32; i++) sg += f[i].state == AT_SG;
                if (sg == 0) break;
                for (int i = g * 32; i < g * 32 + 32; i++)
                    if (f[i].state == AT_SG) f[i].state = READY;
            }
        }
        int tg = 0;
        for (auto& x : f) tg += x.state == AT_TG;
        if (tg == 0) break;
        for (auto& x : f)
            if (x.state == AT_TG) x.state = READY;
    }
}

struct Pool {
    std::vector<std::thread> th;
    std::mutex m;
    std::condition_variable cv, cv_done;
    uint64_t gen = 0;
    int busy = 0;
    bool quit = false;
    KernelFn fn;
    const void* pc;
    uint gx, gy;
    std::atomic<uint64_t> next{0};

    Pool() {
        unsigned n = std::thread::hardware_concurrency();
        if (const char* e = std::getenv("AMAF_EMU_THREADS")) n = std::atoi(e);
        n = n ? n : 1;
        for (unsigned i = 0; i < n; i++) {
            th.emplace_back([this] {
                worker = new Worker();
                uint64_t seen = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> l(m);
                        cv.wait(l, [&] { return quit || gen != seen; });
                        if (quit) break;
                        seen = gen;
                    }
                    worker->fn = fn;
                    worker->pc = pc;
                    const uint64_t total = (uint64_t)gx * gy;
                    for (uint64_t i; (i = next.fetch_add(1)) < total;) worker->group(uint3(uint(i % gx), uint(i / gx), 0), uint3(gx, gy, 1));
                    std::lock_guard<std::mutex> l(m);
                    if (--busy == 0) cv_done.notify_all();
                }
                delete worker;
            });
        }
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> l(m);
            quit = true;
        }
        cv.notify_all();
        for (auto& t : th) t.join();
    }

    void run(KernelFn f, const void* p, uint x, uint y) {
        std::unique_lock<std::mutex> l(m);
        fn = f;
        pc = p;
        gx = x;
        gy = y;
        next = 0;
        busy = (int)th.size();
        gen++;
        cv.notify_all();
        cv_done.wait(l, [&] { return busy == 0; });
    }
};

Pool& pool() {
    static Pool p;
    return p;
}

}  // namespace

void emu_yield(int tg) {
    Worker* w = worker;
    Fiber& x = w->f[w->cur];
    x.state = tg ? AT_TG : AT_SG;
    swapcontext(&x.ctx, &w->main);
}

#define K(name) extern "C" void emu_##name(const void*);
#include "ops_emu_kernels.h"
#undef K

struct Entry {
    const char* name;
    KernelFn fn;
};
static const Entry KERNELS[] = {
#define K(name) {#name, emu_##name},
#include "ops_emu_kernels.h"
#undef K
};

// Run ops kernel `name` on a (gx, gy) grid with push constants `pc` (16 bytes) and
// specialization constants `spec`. Returns 0, or -1 for an unknown kernel.
extern "C" int amaf_emu_dispatch(const char* name, const void* pc, const uint* spec, uint gx, uint gy) {
    static std::mutex m;
    std::lock_guard<std::mutex> l(m);
    for (const auto& e : KERNELS) {
        if (std::strcmp(e.name, name) == 0) {
            if (spec[0] > EMU_XS_MAX) {
                std::fprintf(stderr, "metal-emu: %s x staging %u > EMU_XS_MAX\n", name, spec[0]);
                return -2;
            }
            emu_spec[0] = spec[0];
            emu_spec[1] = spec[1];
            emu_spec[2] = spec[2];
            pool().run(e.fn, pc, gx, gy);
            return 0;
        }
    }
    return -1;
}

// ---- amafloat.metal gather (as tools/metal-emu/harness.cpp runs it) ----
namespace gk {
#include "amafloat_metal.cpp"
thread_local EmuThread emu;
bool HX_ = false;
}  // namespace gk

extern "C" void amaf_emu_gather(const uint* stream, const uint* off, const void* lo, const void* lut, void* out, const uint* ids, const void* params,
                                uint groups) {
    static std::mutex m;
    std::lock_guard<std::mutex> l(m);
    gk::Params p;
    std::memcpy(&p, params, sizeof p);
    for (uint g = 0; g < groups; g++) {
        std::barrier<> tg(256);
        std::vector<std::barrier<>*> sg;
        for (int i = 0; i < 8; i++) sg.push_back(new std::barrier<>(32));
        static float slots[8][32];
        std::vector<std::thread> th;
        for (uint t = 0; t < 256; t++) {
            th.emplace_back([&, t] {
                gk::emu = gk::EmuThread{&tg, sg[t / 32], slots[t / 32], t % 32};
                gk::gather(stream, off, (const gk::uint2*)lo, (const uint*)lut, (uint*)out, ids, p, t, t % 32, t / 32, g, groups);
            });
        }
        for (auto& x : th) x.join();
        for (auto* b : sg) delete b;
    }
}
