// Minimal CPU stand-in for the parts of metal_stdlib that amafloat.metal uses, so
// the Metal kernels can be compiled as C++ and run with one OS thread per GPU
// thread (msl2cpp.py rewrites address spaces and attributes). simd_shuffle_xor
// and threadgroup_barrier synchronize the emulated simdgroup / threadgroup.
#pragma once
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

typedef uint32_t uint;
typedef uint16_t ushort;

template <class T, int N> struct vec;
template <class T> struct vec<T, 2> {
    T x, y;
    vec() = default;
    explicit vec(T s) : x(s), y(s) {}
    vec(T a, T b) : x(a), y(b) {}
};
template <class T> struct vec<T, 4> {
    T x, y, z, w;
    vec() = default;
    explicit vec(T s) : x(s), y(s), z(s), w(s) {}
    vec(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {}
};
typedef vec<uint, 2> uint2;
typedef vec<uint, 4> uint4;
typedef vec<float, 4> float4;

template <class T, class S> inline T as_type(S s) {
    static_assert(sizeof(T) == sizeof(S));
    T t;
    std::memcpy(&t, &s, sizeof(T));
    return t;
}

inline uint extract_bits(uint x, uint off, uint bits) { return (x >> off) & ((bits >= 32) ? ~0u : ((1u << bits) - 1u)); }
using std::fma;

namespace metal {
enum class mem_flags { mem_none, mem_device, mem_threadgroup };
}
using metal::mem_flags;

// Per emulated thread: its barriers and the simdgroup's exchange slots.
struct EmuThread {
    std::barrier<>* tg;
    std::barrier<>* sg;
    float* slots;  // 32 per simdgroup
    uint lane;
};
extern thread_local EmuThread emu;

inline void threadgroup_barrier(mem_flags) { emu.tg->arrive_and_wait(); }

inline float simd_shuffle_xor(float v, ushort mask) {
    emu.slots[emu.lane] = v;
    emu.sg->arrive_and_wait();
    float r = emu.slots[emu.lane ^ mask];
    emu.sg->arrive_and_wait();
    return r;
}

#define is_function_constant_defined(x) true
