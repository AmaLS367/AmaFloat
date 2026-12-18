// Byte rANS for a 2-symbol source per column. This codes *only positions*.
// For a hit, slot [0,f) is used. For a miss, slot [f,65536).
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#define L (1ULL << 31)
size_t pack_mask(const uint8_t *hit, size_t n, const uint16_t *freq,
                 uint8_t *out, size_t cap) {
    uint64_t x = L;
    size_t p = cap;
    for (size_t i=n; i-- > 0;) {
        uint32_t f = freq[i & 1023];
        if (!f) return 0;
        uint32_t w = hit[i] ? f : 65536u-f;
        uint32_t b = hit[i] ? 0 : f;
        while (x >= ((L >> 16) << 8)*w) {
            if (p==0) return 0;
            out[--p] = (uint8_t)x;
            x >>= 8;
        }
        uint64_t q=x/w;
        x=(q<<16)+(x-q*w)+b;
    }
    if (p<8) return 0;
    memcpy(out+p-8,&x,8);
    return cap-p+8;
}
int unpack_mask(uint8_t *hit, size_t n, const uint16_t *freq,
                const uint8_t *data, size_t length) {
    if(length<8) return 1;
    uint64_t x;
    memcpy(&x,data,8);
    if(x<L || x>=L*256) return 2;
    size_t p=8;
    for(size_t i=0;i<n;i++) {
        uint32_t f=freq[i&1023];
        uint32_t u=x&65535;
        uint8_t h=u<f;
        hit[i]=h;
        x=(x>>16)*(h?f:65536u-f)+(h?u:u-f);
        while(x<L){
            if (p==length) return 3;
            x=(x<<8)+data[p++];
        }
    }
    return (p!=length || x!=L) ? 4 : 0;
}
