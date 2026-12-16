// CPU stand-in for the parts of metal_stdlib that the spirv-cross translation of
// shaders/ops.comp uses (ops2cpp.py rewrites each kernel as C++ against this header).
// A GPU thread is a fiber; one OS thread runs a threadgroup's 256 fibers, threadgroups
// run in parallel on a pool, so threadgroup arrays are thread_local statics.
#pragma once
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

typedef uint32_t uint;
typedef uint16_t ushort;
typedef uint64_t ulong;
typedef uint8_t uchar;

template <class T, int N> struct vec;
template <class T> struct vec<T, 2> {
    T x, y;
    vec() = default;
    explicit vec(T s) : x(s), y(s) {}
    vec(T a, T b) : x(a), y(b) {}
    T& operator[](size_t i) { return (&x)[i]; }
    const T& operator[](size_t i) const { return (&x)[i]; }
};
template <class T> struct vec<T, 3> {
    T x, y, z;
    vec() = default;
    explicit vec(T s) : x(s), y(s), z(s) {}
    vec(T a, T b, T c) : x(a), y(b), z(c) {}
    T& operator[](size_t i) { return (&x)[i]; }
    const T& operator[](size_t i) const { return (&x)[i]; }
};
template <class T> struct vec<T, 4> {
    T x, y, z, w;
    vec() = default;
    explicit vec(T s) : x(s), y(s), z(s), w(s) {}
    vec(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {}
    T& operator[](size_t i) { return (&x)[i]; }
    const T& operator[](size_t i) const { return (&x)[i]; }
};
template <class T, int C, int R> struct matrix;

#define EMU_VOP(op)                                                                          \
    template <class T, int N> inline vec<T, N> operator op(vec<T, N> a, vec<T, N> b) {       \
        vec<T, N> r;                                                                         \
        for (int i = 0; i < N; i++) r[i] = a[i] op b[i];                                     \
        return r;                                                                            \
    }                                                                                        \
    template <class T, int N> inline vec<T, N> operator op(vec<T, N> a, T b) {               \
        vec<T, N> r;                                                                         \
        for (int i = 0; i < N; i++) r[i] = a[i] op b;                                        \
        return r;                                                                            \
    }
EMU_VOP(+)
EMU_VOP(-)
EMU_VOP(*)
EMU_VOP(/)
EMU_VOP(&)
EMU_VOP(|)
EMU_VOP(^)
EMU_VOP(>>)
EMU_VOP(<<)

typedef vec<uint, 2> uint2;
typedef vec<uint, 3> uint3;
typedef vec<uint, 4> uint4;
typedef vec<int, 2> int2;
typedef vec<int, 4> int4;
typedef vec<float, 2> float2;
typedef vec<float, 3> float3;
typedef vec<float, 4> float4;
typedef vec<ushort, 2> ushort2;
typedef vec<ushort, 4> ushort4;

template <class T, class S> inline T as_type(S s) {
    static_assert(sizeof(T) == sizeof(S));
    T t;
    std::memcpy(&t, &s, sizeof(T));
    return t;
}

template <class T> inline T extract_bits(T x, uint off, uint bits) {
    using U = std::make_unsigned_t<T>;
    U u = U(x) >> off;
    U m = bits >= sizeof(T) * 8 ? U(~U(0)) : U((U(1) << bits) - 1);
    U r = u & m;
    if constexpr (std::is_signed_v<T>) {
        if (bits > 0 && bits < sizeof(T) * 8 && (r >> (bits - 1)) & 1) r |= ~m;
    }
    return T(r);
}

inline float fma(float a, float b, float c) { return std::fma(a, b, c); }
template <int N> inline vec<float, N> fma(vec<float, N> a, vec<float, N> b, vec<float, N> c) {
    vec<float, N> r;
    for (int i = 0; i < N; i++) r[i] = std::fma(a[i], b[i], c[i]);
    return r;
}
inline float rsqrt(float x) { return 1.0f / std::sqrt(x); }
using std::abs;
using std::exp;
using std::log;
using std::sqrt;
using std::tanh;
template <class T> inline T max(T a, T b) { return a > b ? a : b; }
template <class T> inline T min(T a, T b) { return a < b ? a : b; }
inline float max(float a, float b) { return std::fmax(a, b); }
inline float min(float a, float b) { return std::fmin(a, b); }
template <class T> inline T select(T a, T b, bool c) { return c ? b : a; }
template <class T> inline T clamp(T x, T a, T b) { return min(max(x, a), b); }

namespace fast {
using ::max;
using ::min;
inline float exp(float x) { return std::exp(x); }
}  // namespace fast
namespace precise {
inline float tanh(float x) { return std::tanh(x); }
inline float exp(float x) { return std::exp(x); }
}  // namespace precise

namespace metal {
enum class mem_flags : int { mem_none = 0, mem_device = 1, mem_threadgroup = 2, mem_texture = 4 };
inline mem_flags operator|(mem_flags a, mem_flags b) { return mem_flags(int(a) | int(b)); }
enum memory_order { memory_order_relaxed };
}  // namespace metal
using metal::mem_flags;
using metal::memory_order_relaxed;

typedef std::atomic<uint> atomic_uint;
typedef std::atomic<int> atomic_int;
template <class A, class V> inline auto atomic_fetch_add_explicit(A* a, V v, metal::memory_order) {
    return a->fetch_add(v, std::memory_order_seq_cst);
}
template <class A, class V> inline auto atomic_exchange_explicit(A* a, V v, metal::memory_order) {
    return a->exchange(v, std::memory_order_seq_cst);
}

// Per emulated thread (a fiber): builtins and its simdgroup's exchange slots (double
// buffered: lanes of a simdgroup meet at every shuffle, so one sync per shuffle).
struct EmuThread {
    uint64_t (*slots)[32];  // [2][32] of its simdgroup
    uint lane, sgi, tid, par;
    uint3 wg, nwg;
};
// The running fiber's state (set by the scheduler before it resumes a fiber).
extern thread_local EmuThread* emu_p;
// Specialization constants of the running dispatch (x staging length, IN, OUT).
extern uint emu_spec[3];
// Suspend the running fiber at a threadgroup barrier (1) or a simdgroup sync (0).
void emu_yield(int tg);

inline void threadgroup_barrier(mem_flags) { emu_yield(1); }

template <class T> inline T simd_shuffle_xor(T v, ushort mask) {
    static_assert(sizeof(T) <= 8);
    EmuThread* e = emu_p;
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(T));
    uint p = e->par;
    e->slots[p][e->lane] = b;
    emu_yield(0);
    e = emu_p;
    uint64_t o = e->slots[p][e->lane ^ mask];
    e->par = p ^ 1;
    T r;
    std::memcpy(&r, &o, sizeof(T));
    return r;
}

// spirv-cross helpers (address-space overloads dropped).
template <typename T, size_t Num> struct spvUnsafeArray {
    T elements[Num ? Num : 1];
    T& operator[](size_t pos) { return elements[pos]; }
    const T& operator[](size_t pos) const { return elements[pos]; }
};
template <typename Tx, typename Ty> inline Tx spvSMod(Tx x, Ty y) {
    Tx remainder = x - y * (x / y);
    return (remainder == 0 || (x >= 0) == (y >= 0)) ? remainder : Tx(remainder + y);
}
template <typename T> inline T spvFMul(T l, T r) {
    volatile T p = l * r;
    return p;
}
template <typename T> inline T spvFAdd(T l, T r) {
    volatile T p = l + r;
    return p;
}
template <typename T> inline T spvSubgroupShuffleXor(T value, ushort mask) { return simd_shuffle_xor(value, mask); }

#define is_function_constant_defined(x) true
