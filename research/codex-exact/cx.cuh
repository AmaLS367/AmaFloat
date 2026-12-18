// Archive layout for this checkpoint only. LUT[512:] holds the 1024 u16
// column translations, followed by 256 alias bits, LSB first. All of it
// lives on the device. A lookup reads either the requested row or its parent.
constexpr unsigned CX_K = 1024;
constexpr unsigned CX_N = 248064;
__device__ __forceinline__ unsigned cx_bit(const HMat* mp, unsigned i) {
    return (__ldg((const unsigned*)(mp->lut+512+CX_K)+(i>>5))>>(i&31))&1u;
}
__device__ __forceinline__ unsigned cx_physical(const HMat* mp, unsigned id) {
    if (id-177u < 7u) return 124u + cx_bit(mp,id-177u);
    if (id<CX_N) return id;
    if (id<248070u) return 177u + id-CX_N;
    if (id==248073u) return 183u;
    return 124u + cx_bit(mp,id-248070u+7u-(id>248073u));
}
__device__ __forceinline__ unsigned cx_logical(unsigned row) {
    if (row-177u < 7u) return row==183u ? 248073u : CX_N+row-177u;
    return row;
}
__device__ __forceinline__ unsigned cx_alias(unsigned i) {
    return i<7u ? 177u+i : 248070u+i-7u+(i>=10u);
}
// Inverse of independent 16-bit modular subtractions, without propagating
// a carry from the first word of a pair into the second.
__device__ __forceinline__ unsigned cx_add2(unsigned a, unsigned b) {
    return ((a+b)&65535u) | (((a&0xffff0000u)+(b&0xffff0000u))&0xffff0000u);
}
__device__ __forceinline__ uint4 cx_restore(const HMat* mp, int c, uint4 y) {
#if CX_STYLE
    uint4 d=__ldg((const uint4*)(mp->lut+512)+c);
    y=make_uint4(cx_add2(y.x,d.x),cx_add2(y.y,d.y),cx_add2(y.z,d.z),cx_add2(y.w,d.w));
#endif
    return y;
}
// Matrix alignments. Values in the LUT trailer are either signed bytes in
// units of eight BF16 code points or signed shorts in units of one.
__device__ __forceinline__ unsigned cx_row_delta(const HMat* mp, int i) {
#if CX_STYLE == 3 || CX_STYLE == 4 || CX_STYLE >= 8
    return (unsigned)__ldg((const signed char*)(mp->lut+512)+i)<<19;
#elif CX_STYLE == 5 || CX_STYLE == 6 || CX_STYLE == 7
    return (unsigned)__ldg(mp->lut+512+i)<<16;
#else
    return 0;
#endif
}
__device__ __forceinline__ unsigned cx_col_delta(const HMat* mp, int j) {
#if CX_STYLE == 4 || CX_STYLE == 9 || CX_STYLE == 11
    return (unsigned)__ldg((const signed char*)(mp->lut+512)+mp->N+j)<<19;
#elif CX_STYLE == 6
    return (unsigned)__ldg(mp->lut+512+mp->N+j)<<16;
#else
    return 0;
#endif
}
__device__ __forceinline__ uint4 cx_cols(const HMat* mp,int p) {
#if CX_STYLE == 4
    const uint2 d=__ldg((const uint2*)((const char*)(mp->lut+512)+mp->N)+p);
    return make_uint4(d.x,0,d.y,0);
#elif CX_STYLE == 6
    return __ldg((const uint4*)(mp->lut+512+mp->N)+p);
#else
    return make_uint4(0,0,0,0);
#endif
}
template <bool COL, bool ROW>
__device__ __forceinline__ float cx_value(float y, uint2 dd, unsigned row, int h) {
    unsigned a=0;
    if constexpr (COL) {
#if CX_STYLE==4
        if constexpr (ROW) a=(unsigned)(signed char)(dd.x>>(h*8))<<19;
        else
#endif
        {
            unsigned w=h<2?dd.x:dd.y;
            a=h&1 ? w&0xffff0000u : w<<16;
        }
    }
    return __uint_as_float(__float_as_uint(y) + a + (ROW?row:0u));
}
