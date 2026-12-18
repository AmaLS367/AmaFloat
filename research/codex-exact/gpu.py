"""Generate batch-1 sm_86 PTX in work/ based on the actual AmaFloat HZ2 kernel.

  0   copies only, with a zero translation
  1   arbitrary u16 translations, fused integer inverse
  2   dyadic sign/scale, fold the inverse into the input of the dot product
  3   integer row biases, plus 1
  4   integer row + column biases, plus 1
  5   powers of 2, folded after the warp reduction, plus 2
  6   row + column as 16-bit vectors, plus 1
  7   row as 16-bit vector, plus 1
  8   optimized dyadic rows, plus 1
  9   optimized dyadic rows and columns, plus 1
 10   as 8, fold arbitrary dyadic shifts into head inputs
 11   as 9, fold arbitrary dyadic shifts into head inputs
"""
from pathlib import Path
import subprocess as sp, sys
def once(s,from_,to):
    assert s.count(from_)==1, (from_,s.count(from_))
    return s.replace(from_,to)
base=Path('../../crates/amafloat-engine/kernels')
orig=(base/'mega.cu').read_text()
s=once(orig,'#define HZ_EVERY 4','#define HZ_EVERY 4\n#include "cx.cuh"')
s=once(s,'const int G = op.N / 4, g0','const int G = __ldg(&mp->N) / 4, g0')
s=once(s,'void hz_row(const HMat* mp, int K, unsigned t, bf16* ebuf) {',
       'void hz_row(const HMat* mp, int K, unsigned t, bf16* ebuf) {\n    t = cx_physical(mp,t);')
s=once(s,'reinterpret_cast<uint4*>(ebuf)[c] = make_uint4(hz_pair(l.x,',
       'reinterpret_cast<uint4*>(ebuf)[c] = cx_restore(mp,c,make_uint4(hz_pair(l.x,')
s=once(s,'hz_pair(l.y, eb[2], eb[3], 1));','hz_pair(l.y, eb[2], eb[3], 1)));')
s=once(s,'template <bool FIRST>\n__device__ __forceinline__ void hz_half(',
       'template <bool FIRST, bool CX=false, bool ROW=false>\n__device__ __forceinline__ void hz_half(')
s=once(s,'float4 x, float (&f)[HR]) {','float4 x, float (&f)[HR], uint2 dd=make_uint2(0,0), const unsigned* rd=nullptr) {')
s=once(s,'const float v = hz_val(lw[r], e, h);\n            if (!FIRST)',
       'const float v = cx_value<CX,ROW>(hz_val(lw[r], e, h),dd,ROW?rd[r]:0,h);\n            if (!FIRST)')
s=once(s,'else if (h == 0) e0[r] = e;', 'else if (h == 0) e0[r] = __float_as_uint(v);')
s=once(s,'__fmaf_rn(hz_val(lw[r], e0[r], 0), xv[0], __fmul_rn(v, xv[1]))',
       '__fmaf_rn(__uint_as_float(e0[r]), xv[0], __fmul_rn(v, xv[1]))')
s=once(s,'if ((threadIdx.x & 31) == 0) TOKP(float*, op.y, tk)[row] = l;', '''
        // A full logical logit vector, including all 256 aliases. Both parents
        // precede their aliases, so they always win ties under the stock rule.
        if ((unsigned)(row-124)<2u) {
            const HMat* mp=(const HMat*)op.W;
#pragma unroll 1
            for (unsigned j=threadIdx.x&31; j<256; j+=32)
                if (cx_bit(mp,j)==(unsigned)(row-124)) TOKP(float*,op.y,tk)[cx_alias(j)] = l;
        }
        row=cx_logical((unsigned)row);
        if ((threadIdx.x & 31) == 0) TOKP(float*, op.y, tk)[row] = l;''')
start=s.index('__device__ void gemv_hz(')
end=s.index('#ifdef SPEC\n// ---',start)
a=s[start:end]
a=once(a,'const int N = op.N, K = op.K, lane = threadIdx.x & 31;', '''
    // Logical and physical N differ only for the tied head.
    const int N = OUT == OUT_LOGITS ? __ldg(&mp->N) : op.N, K = op.K, lane = threadIdx.x & 31;
#if CX_STYLE == 2 || CX_STYLE == 5
    if constexpr (OUT == OUT_LOGITS) {
        for (int j=threadIdx.x; j<K; j+=NT) {
            const unsigned d=__ldg(mp->lut+512+j);
            const unsigned xb=__float_as_uint(xs[j]);
            // x is BF16 widened to float32. Do not silently overflow 2*x.
            if ((xb&0x7f800000u)>=0x7f000000u) __trap();
            xs[j]=__uint_as_float(xb^((d&0x8000u)<<16))*2.0f;
        }
        __syncthreads();
    }
#endif
#if CX_STYLE>=8
    if constexpr ((OUT == OUT_LOGITS && CX_STYLE>=10) ||
                  (OUT != OUT_LOGITS && (CX_STYLE==9 || CX_STYLE==11))) {
        if constexpr (!PACKED(IN)) {
            for (int j=threadIdx.x; j<K; j+=NT) {
                const unsigned d=OUT==OUT_LOGITS ?
                     ((unsigned)__ldg(mp->lut+512+j)<<16) : cx_col_delta(mp,j);
                const unsigned mag_scale=(unsigned)((int)(d<<1)>>1);
                const unsigned sign_scale=(d-mag_scale)&0x80000000u;
                const float s=__uint_as_float((0x3f800000u+mag_scale)^sign_scale);
                const float z=xs[j]*s;
                const unsigned exp=__float_as_uint(z)&0x7f800000u;
                if ((exp==0 && xs[j]!=0.0f) || exp==0x7f800000u) __trap();
                xs[j]=z;
            }
            __syncthreads();
        } else { __trap(); }
    }
#endif''')
part=a.index('#else  // K % 256 == 0: a lane')
t=a[part:]
t=once(t,'int row = g0 * HR;', "int row = g0 * HR; unsigned rd[HR] = {};")
t=once(t,'float f[HR];' ,'''float f[HR];
            constexpr bool rows = OUT != OUT_LOGITS && CX_STYLE >= 3 && CX_STYLE <= 7 && CX_STYLE != 5;
            constexpr bool adjust = OUT == OUT_LOGITS ? (CX_STYLE != 0 && CX_STYLE != 2 && CX_STYLE != 5 && CX_STYLE<10)
                                                     : (CX_STYLE == 4 || CX_STYLE == 6);
            if constexpr (rows) {
                if (u == 0) {
#pragma unroll
                    for (int r=0; r<HR; ++r) rd[r]=cx_row_delta(mp,row+r);
                }
            }
            uint4 dd = make_uint4(0,0,0,0);
            if constexpr (adjust) {
                if constexpr (OUT == OUT_LOGITS) dd=__ldg((const uint4*)(mp->lut+512)+lane+32*u);
                else dd=cx_cols(mp,lane+32*u);
            }''')
for ab,xy,first in [('a','x,y','true'),('b','z,w','false')]:
    u,v=xy.split(',')
    t=once(t,f'hz_half<{first}>(st, sb, lut, lw, x{ab}, f);',
            f'hz_half<{first},adjust,rows>(st, sb, lut, lw, x{ab}, f, make_uint2(dd.{u},dd.{v}),rd);')
t=once(t,'store_row<OUT>(op, row + r, warp_sum(acc[r]), best, bi);','''
                    float sum=warp_sum(acc[r]);
                    if constexpr (OUT != OUT_LOGITS && (CX_STYLE==5 || CX_STYLE>=8))
                        sum*=__uint_as_float(0x3f800000u+cx_row_delta(mp,row+r));
                    store_row<OUT>(op,row+r,sum,best,bi);''')
s=s[:start]+a[:part]+t+s[end:]
# The prefill kernel is also the independent all-matrix verification route.
s=once(s,'*(uint4*)(W + base) = make_uint4(o[0], o[1], o[2], o[3]);','''
#if CX_STYLE>=3
        const unsigned dr=cx_row_delta(mp,(int)(base/K));
#pragma unroll
        for (int e=0;e<8;e+=2) {
            const unsigned a=dr+cx_col_delta(mp,(int)(base%K)+e);
            const unsigned b=dr+cx_col_delta(mp,(int)(base%K)+e+1);
            o[e/2]=cx_add2(o[e/2],(a>>16)|b);
        }
#endif
        *(uint4*)(W + base) = make_uint4(o[0], o[1], o[2], o[3]);''')
s+='''
#ifndef CX_NO_AUDIT
// Test only: the exact same gather as token input, for *all* logical ids.
extern "C" __global__ void cx_dump(const HMat* mp, bf16* dst, unsigned first) {
    extern __shared__ __align__(16) unsigned char space[];
    bf16* e=(bf16*)space;
    hz_row(mp,1024,first+blockIdx.x,e);
    __syncthreads();
    for (int j=threadIdx.x; j<1024; j+=256) dst[blockIdx.x*1024+j]=e[j];
}
#endif
'''
Path('work/cx.cu').write_text(s)
def no_split(src):
    # Exactly the branch taken on this RTX 3050. Keep the same 32-block
    # scheduling, row order, FMA order, HZ2 slices and data layout.
    begin=src.index('__device__ void gemv_hz(')
    end=src.index('#ifdef SPEC\n// ---',begin)
    return src[:begin]+src[begin:end].replace('op.sp','0')+src[end:]
def lean(src,method):
    src=no_split(src)
    if method=='n':return src
    begin=src.index('__device__ void gemv_hz(')
    end=src.index('#ifdef SPEC\n// ---',begin)
    a=src[begin:end]
    a=once(a,'const int g0 = v0 / nu;', 'const int g0 = hz_g0(s,G,S);')
    a=once(a,'int u = v0 - g0 * nu, pu = u;', 'int u = 0, pu = 0;')
    if method in ('p','q','j','x'):
        first=a.index('            if constexpr (rows) {')
        last=a.index('            uint4 dd =', first)
        a=a[:first]+"""
            if constexpr (rows) {
                unsigned pack=__ldg((const unsigned*)(mp->lut+512)+(row>>2));
#pragma unroll
                for(int r=0;r<HR;++r)
                    rd[r]=(unsigned)(signed char)(pack>>(r*8))<<19;
            }
"""+a[last:]
    if method in ('q','x','l'):
        a=once(a,'__device__ void gemv_hz(', '__device__ __noinline__ void gemv_hz(')
    if method in ('j','x'):
        # Simpler addressing at the cost of losing software prefetch.
        i=a.index('        // Low bytes one chunk ahead;')
        j=a.index('        float acc[HR];',i)
        a=a[:i]+"""        int u=0;
        const unsigned char* pb=lo+(size_t)g0*HR*K+lane*8;
"""+a[j:]
        i=a.index('            uint2 cl[HR];',i)
        j=a.index('            float4 xa, xb;',i)
        a=a[:i]+"""            uint2 cl[HR];
#pragma unroll
            for(int r=0;r<HR;++r)
                cl[r]=__ldg(reinterpret_cast<const uint2*>(pb+((unsigned)r*K)));
            pb+=256;
            if (u+1==nu) pb+=(HR-1)*K;
"""+a[j:]
    return src[:begin]+a+src[end:]
def compile_variant(style,audit=False):
    direct=style.endswith('d')
    kernel=style.removesuffix('d')
    method=kernel[-1] if kernel[-1] in 'npqjxl' else ''
    variant=kernel.removesuffix(method)
    src=base/'mega.cu' if variant=='stock' else 'work/cx.cu'
    if method or direct:
        updated=Path(src).read_text()
        if method: updated=lean(updated,method)
        if direct:
            start=updated.index(', a = max(g / HZ_EVERY * HZ_EVERY, g0);')
            end=updated.index('    unsigned hi = word(0)',start)
            updated=updated[:start]+';\n'+Path('direct.cuh').read_text()+updated[end:]
        src='work/'+style+'.cu'
        Path(src).write_text(updated)
    cmd=['nvcc','--allow-unsupported-compiler','-diag-suppress=68','-diag-suppress=128','-O3','-std=c++17','-lineinfo','-arch=sm_86','-DHZ','-DHZ2','-I.',f'-I{base}']
    if variant!='stock':cmd+=[f'-DCX_STYLE={variant}']
    if not audit:cmd+=['-DCX_NO_AUDIT']
    path='work/'+('test' if audit else 'kernel')+style
    print('building',path)
    sp.run(cmd+['-ptx',str(src),'-o',path+'.ptx'],check=True)
    ptx=Path(path+'.ptx')
    ptx.write_text(f'// CX-v1 {variant} {int(direct)}\n'+ptx.read_text())
    if not audit:
        sp.run(['ptxas','-arch=sm_86','-O3','-v',path+'.ptx','-o',path+'.cubin'],check=True)
        print('cubin bytes',Path(path+'.cubin').stat().st_size)
for style in [k for k in sys.argv[1:] if k!='--quick'] or ['stock','0','1','2']:
    compile_variant(style)
    if not style.startswith('stock') and '--quick' not in sys.argv:compile_variant(style,True)
