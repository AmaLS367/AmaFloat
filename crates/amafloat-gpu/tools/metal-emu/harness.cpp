// Runs the Metal kernels (amafloat.metal rewritten by msl2cpp.py) on the CPU with
// one thread per GPU thread and checks them against the cases written by
// `cargo run --example metal_emu_cases`. usage: harness CASES_FILE
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <thread>
#include <vector>

#include "amafloat_metal.cpp"

thread_local EmuThread emu;
bool HX_ = false;

struct Reader {
    std::vector<char> d;
    size_t p = 0;
    uint u32() {
        uint v;
        std::memcpy(&v, &d[p], 4);
        p += 4;
        return v;
    }
    template <class T> std::vector<T> arr() {
        uint64_t n;
        std::memcpy(&n, &d[p], 8);
        p += 8;
        std::vector<T> v(n / sizeof(T));
        std::memcpy(v.data(), &d[p], n);
        p += n;
        return v;
    }
};

using Fn = std::function<void(uint tid, uint lane, uint sgi, uint gid, uint ngroups)>;

static void dispatch(uint groups, const Fn& f) {
    for (uint g = 0; g < groups; g++) {
        std::barrier<> tg(256);
        std::vector<std::barrier<>*> sg;
        for (int i = 0; i < 8; i++) sg.push_back(new std::barrier<>(32));
        static float slots[8][32];
        std::vector<std::thread> th;
        for (uint t = 0; t < 256; t++) {
            th.emplace_back([&, t] {
                emu = EmuThread{&tg, sg[t / 32], slots[t / 32], t % 32};
                f(t, t % 32, t / 32, g, groups);
            });
        }
        for (auto& x : th) x.join();
        for (auto* b : sg) delete b;
    }
}

template <class T, class U> static size_t mism(const std::vector<T>& a, const std::vector<U>& b, size_t n) {
    size_t m = 0;
    for (size_t i = 0; i < n; i++) m += (uint64_t)a[i] != (uint64_t)b[i];
    return m;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::ifstream f(argv[1], std::ios::binary);
    Reader r{std::vector<char>(std::istreambuf_iterator<char>(f), {})};
    size_t fails = 0;
    uint nb = r.u32();
    for (uint c = 0; c < nb; c++) {
        int n = r.u32(), k = r.u32(), S = r.u32();
        auto stream = r.arr<uint>();
        stream.resize(stream.size() + 64);
        auto off = r.arr<uint>();
        auto lo = r.arr<uint8_t>();
        auto lut = r.arr<uint16_t>();
        auto w = r.arr<uint16_t>();
        auto x = r.arr<uint16_t>();
        auto bias = r.arr<uint16_t>();
        auto ids = r.arr<uint>();
        auto ey = r.arr<uint16_t>(), eyb = r.arr<uint16_t>(), eg = r.arr<uint16_t>(), egs = r.arr<uint16_t>();
        HX_ = k * 4 > 24 * 1024;
        std::vector<uint4> xs(k / 4 + 4);
        Params p{n, k, S, 0, 0, 0, 1.0f, 0};
        uint groups = (S + 7) / 8;
        std::vector<uint16_t> y(n), yp(n), yb(n), dq((size_t)n * k), g(ids.size() * k), gs(ids.size() * k);
        auto U = [](auto& v) { return (uint*)v.data(); };
        dispatch(groups, [&](uint t, uint l, uint s, uint gi, uint ng) {
            hgemv(stream.data(), off.data(), (const uint2*)lo.data(), (const uint*)lut.data(), (const uint4*)x.data(), U(y), nullptr, p,
                  xs.data(), t, l, s, gi, ng);
        });
        dispatch(groups, [&](uint t, uint l, uint s, uint gi, uint ng) {
            pgemv((const uint2*)w.data(), (const uint4*)x.data(), U(yp), nullptr, p, xs.data(), t, l, s, gi, ng);
        });
        Params pb = p;
        pb.mode = 1;
        dispatch(groups, [&](uint t, uint l, uint s, uint gi, uint ng) {
            hgemv(stream.data(), off.data(), (const uint2*)lo.data(), (const uint*)lut.data(), (const uint4*)x.data(), U(yb),
                  (const uint*)bias.data(), pb, xs.data(), t, l, s, gi, ng);
        });
        dispatch(groups, [&](uint t, uint l, uint s, uint gi, uint ng) {
            dequant(stream.data(), off.data(), (const uint2*)lo.data(), (const uint*)lut.data(), U(dq), p, t, l, s, gi, ng);
        });
        Params pg = p;
        pg.num_ids = ids.size();
        uint gg = (ids.size() + 7) / 8;
        dispatch(gg, [&](uint t, uint l, uint s, uint gi, uint ng) {
            gather(stream.data(), off.data(), (const uint2*)lo.data(), (const uint*)lut.data(), U(g), ids.data(), pg, t, l, s, gi, ng);
        });
        Params pgs = pg;
        pgs.has_scale = 1;
        pgs.scale = 0.37f;
        dispatch(gg, [&](uint t, uint l, uint s, uint gi, uint ng) {
            gather(stream.data(), off.data(), (const uint2*)lo.data(), (const uint*)lut.data(), U(gs), ids.data(), pgs, t, l, s, gi, ng);
        });
        size_t m[6] = {mism(y, ey, n), mism(yp, ey, n), mism(yb, eyb, n), mism(dq, w, (size_t)n * k), mism(g, eg, g.size()),
                       mism(gs, egs, gs.size())};
        size_t tot = 0;
        for (auto v : m) tot += v;
        fails += tot > 0;
        std::printf("bf16 %dx%d slices %d hx %d: mismatches hgemv %zu pgemv %zu bias %zu dequant %zu gather %zu/%zu\n", n, k, S, HX_, m[0],
                    m[1], m[2], m[3], m[4], m[5]);
    }
    uint n8 = r.u32();
    for (uint c = 0; c < n8; c++) {
        int n = r.u32(), k = r.u32(), S = r.u32(), lb = r.u32();
        auto stream = r.arr<uint>();
        stream.resize(stream.size() + 64);
        auto off = r.arr<uint>();
        auto lut = r.arr<uint16_t>();
        auto w = r.arr<uint8_t>();
        auto vl = r.arr<float>();
        auto sc = r.arr<float>();
        auto x = r.arr<uint16_t>();
        auto y0 = r.arr<uint16_t>();
        HX_ = false;
        std::vector<uint4> xs(k / 4 + 4);
        uint groups = (S + 7) / 8;
        for (int mode = 0; mode < 3; mode++) {
            auto e = r.arr<uint>();
            Params p{n, k, S, mode, 1, 0, 1.0f, 0};
            std::vector<uint> yh(n), yp(n);
            if (mode != 2) {
                std::memcpy(yh.data(), y0.data(), n * 2);
                std::memcpy(yp.data(), y0.data(), n * 2);
            }
            dispatch(groups, [&](uint t, uint l, uint s, uint gi, uint ng) {
                auto f = lb == 12 ? hgemv8<12> : lb == 10 ? hgemv8<10> : hgemv8<8>;
                f(stream.data(), off.data(), (const uint*)lut.data(), (const uint4*)x.data(), yh.data(), vl.data(), sc.data(), p, xs.data(), t,
                  l, s, gi, ng);
            });
            dispatch(groups, [&](uint t, uint l, uint s, uint gi, uint ng) {
                pgemv8((const uint2*)w.data(), (const uint4*)x.data(), yp.data(), vl.data(), sc.data(), p, xs.data(), t, l, s, gi, ng);
            });
            auto get = [&](const std::vector<uint>& v) {
                std::vector<uint> o(n);
                for (int i = 0; i < n; i++) o[i] = mode == 2 ? v[i] : ((const uint16_t*)v.data())[i];
                return o;
            };
            size_t mh = mism(get(yh), e, n), mp = mism(get(yp), e, n);
            fails += mh + mp > 0;
            std::printf("u8 %dx%d lb %d mode %d: mismatches hgemv8 %zu pgemv8 %zu\n", n, k, lb, mode, mh, mp);
        }
    }
    std::printf(fails ? "FAILED\n" : "all Metal kernels bit-exact (CPU emulation)\n");
    return fails ? 1 : 0;
}
