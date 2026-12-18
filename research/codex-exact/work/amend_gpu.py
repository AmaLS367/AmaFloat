from pathlib import Path
p=Path('gpu.py');t=p.read_text()
i=t.index('def compile_variant(')
t=t[:i]+'''def lean(src,method):
    src=no_split(src)
    if method=='n':return src
    begin=src.index('__device__ void gemv_hz(')
    end=src.index('#ifdef SPEC\\n// ---',begin)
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
''' +t[i:]
t=t.replace("variant=style.removesuffix('n')","method=style[-1] if style[-1] in 'npqjxl' else ''\n    variant=style.removesuffix(method)")
t=t.replace("if style.endswith('n'):\n        updated=no_split(Path(src).read_text())","if method:\n        updated=lean(Path(src).read_text(),method)")
t=t.replace("for style in sys.argv[1:] or", "for style in [k for k in sys.argv[1:] if k!='--quick'] or")
t=t.replace("if not style.startswith('stock'):compile_variant", "if not style.startswith('stock') and '--quick' not in sys.argv:compile_variant")
p.write_text(t)
