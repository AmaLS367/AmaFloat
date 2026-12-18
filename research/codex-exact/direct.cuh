// Row access without a per-lane offset array. Start at the containing
// paired stream's origin and walk the same Huffman codes as the GEMV.
// There is only one gather per input token. The bounds apply to padding too.
    const int a=g0;
    unsigned short* lut=(unsigned short*)(ebuf+K);
    if (threadIdx.x < 128) ((unsigned*)lut)[threadIdx.x]=__ldg((const unsigned*)__ldg((const unsigned long long*)&mp->lut)+threadIdx.x);
    __syncthreads();
    if (w != 0) return;
    const unsigned* stream = (const unsigned*)__ldg((const unsigned long long*)&mp->stream);
    unsigned starts[HR];
    const unsigned hs=hz2_start((const unsigned*)__ldg((const unsigned long long*)&mp->off),s,lane,starts);
    const unsigned height=r<2?hs&65535u:hs>>16;
    const int dir=(r&1)?-32:32;
    const unsigned first=(r==0?starts[0]:r==1?starts[1]:r==2?starts[2]:starts[3]);
    auto word=[&](int j) {
        const unsigned v=(unsigned)j<height ? __ldg(stream+first+j*dir) : 0u;
        return (r&1)?__brev(v):v;
    };
