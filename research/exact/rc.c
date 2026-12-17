// Binary range coder (LZMA-style carry handling), 16-bit probabilities.
// Models: adaptive 16-bit symbol bit-tree (order-0), adaptive byte tree,
// parametric conditional coding of bf16 given (mu, sigma) via ordinal bisection.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct { uint64_t low; uint32_t range; uint8_t cache; uint64_t csize; uint8_t *buf; size_t n, cap; } Enc;
typedef struct { uint32_t range, code; const uint8_t *buf; size_t pos, n; } Dec;
static void put(Enc*e,uint8_t b){ if(e->n==e->cap){e->cap=e->cap?e->cap*2:1<<20;e->buf=realloc(e->buf,e->cap);} e->buf[e->n++]=b; }
static void shift_low(Enc*e){
  if((uint32_t)e->low<0xFF000000u || (e->low>>32)){
    uint8_t carry=e->low>>32; uint8_t t=e->cache;
    do{ put(e,(uint8_t)(t+carry)); t=0xFF; }while(--e->csize);
    e->cache=(uint8_t)(e->low>>24);
  }
  e->csize++; e->low=(e->low&0x00FFFFFFu)<<8;
}
Enc* enc_new(void){ Enc*e=calloc(1,sizeof(Enc)); e->range=0xFFFFFFFFu; e->csize=1; return e; }
static inline void enc_bit(Enc*e,uint32_t p0,int bit){ // p0 = P(bit=0) in 1..65535 /65536
  uint32_t bound=(e->range>>16)*p0;
  if(!bit) e->range=bound; else { e->low+=bound; e->range-=bound; }
  while(e->range<(1u<<24)){ e->range<<=8; shift_low(e); }
}
size_t enc_finish(Enc*e){ for(int i=0;i<5;i++) shift_low(e); return e->n; }
const uint8_t* enc_buf(Enc*e){ return e->buf; }
void enc_free(Enc*e){ free(e->buf); free(e); }
Dec* dec_new(const uint8_t*buf,size_t n){ Dec*d=calloc(1,sizeof(Dec)); d->buf=buf; d->n=n; d->range=0xFFFFFFFFu;
  for(int i=0;i<5;i++) d->code=(d->code<<8)|(d->pos<n?buf[d->pos++]:0); return d; }
void dec_free(Dec*d){ free(d); }
static inline int dec_bit(Dec*d,uint32_t p0){
  uint32_t bound=(d->range>>16)*p0; int bit;
  if(d->code<bound){ d->range=bound; bit=0; } else { d->code-=bound; d->range-=bound; bit=1; }
  while(d->range<(1u<<24)){ d->range<<=8; d->code=(d->code<<8)|(d->pos<d->n?d->buf[d->pos++]:0); }
  return bit;
}
// ---- adaptive two-rate bit model ----
typedef struct { uint16_t f, s; } Bit;
static inline uint32_t bp(Bit*b){ uint32_t p=((uint32_t)b->f+b->s)>>1; if(p<32)p=32; if(p>65504)p=65504; return p; }
static inline void bupd(Bit*b,int bit){
  if(bit){ b->f-=b->f>>4; b->s-=b->s>>7; } else { b->f+=(65535-b->f)>>4; b->s+=(65535-b->s)>>7; }
}
typedef struct { int nbits; Bit *t; } Tree;
Tree* tree_new(int nbits){ Tree*t=malloc(sizeof(Tree)); t->nbits=nbits; size_t n=(size_t)1<<nbits; t->t=malloc(n*sizeof(Bit)); for(size_t i=0;i<n;i++){t->t[i].f=t->t[i].s=32768;} return t; }
void tree_free(Tree*t){ free(t->t); free(t); }
void tree_enc(Enc*e,Tree*t,const uint16_t*sym,size_t n){
  for(size_t i=0;i<n;i++){ uint32_t c=1; for(int k=t->nbits-1;k>=0;k--){ int b=(sym[i]>>k)&1; Bit*m=&t->t[c]; enc_bit(e,bp(m),b); bupd(m,b); c=(c<<1)|b; } }
}
void tree_dec(Dec*d,Tree*t,uint16_t*sym,size_t n){
  for(size_t i=0;i<n;i++){ uint32_t c=1; for(int k=t->nbits-1;k>=0;k--){ Bit*m=&t->t[c]; int b=dec_bit(d,bp(m)); bupd(m,b); c=(c<<1)|b; } sym[i]=(uint16_t)(c-(1u<<t->nbits)); }
}
void raw_enc(Enc*e,const uint8_t*bits,size_t n){ for(size_t i=0;i<n;i++) enc_bit(e,32768,bits[i]); }
void raw_dec(Dec*d,uint8_t*bits,size_t n){ for(size_t i=0;i<n;i++) bits[i]=dec_bit(d,32768); }
// ---- parametric: ordinal index k in [0,65536); edges E[0..65536] ----
static double EDGE[65537]; static int edge_ok=0;
static double val_of_k(int k){ // k -> bf16 bits
  uint16_t u = k<32768 ? (uint16_t)(0x8000 | (32767-k)) : (uint16_t)(k-32768);
  uint32_t w=(uint32_t)u<<16; float f; memcpy(&f,&w,4);
  if(isnan(f)) return k<32768 ? -INFINITY : INFINITY; return (double)f;
}
static void edges(void){
  if(edge_ok) return;
  EDGE[0]=-1e300; EDGE[65536]=1e300;
  for(int k=1;k<65536;k++){ double a=val_of_k(k-1), b=val_of_k(k);
    if(isinf(a)||isinf(b)) EDGE[k]= (k<32768)? -1e300 : 1e300; else EDGE[k]=0.5*(a+b); }
  edge_ok=1;
}
static inline double Phi(double x){ return 0.5*erfc(-x*0.70710678118654752440); }
static inline double mass(double xa,double xb){ // Phi(xb)-Phi(xa), tail-accurate
  if(xa>0) return 0.5*(erfc(xa*0.70710678118654752440)-erfc(xb*0.70710678118654752440));
  if(xb<0) return 0.5*(erfc(-xb*0.70710678118654752440)-erfc(-xa*0.70710678118654752440));
  return 1.0-Phi(xa)-0.5*erfc(xb*0.70710678118654752440);
}
static inline double M(int a,int b,double mu,double s,double s0,double eps){
  double m1=mass((EDGE[a]-mu)/s,(EDGE[b]-mu)/s), m0=mass(EDGE[a]/s0,EDGE[b]/s0);
  return (1-eps)*m1+eps*m0+1e-13*(b-a);
}
static inline int k_of(uint16_t u){ return (u&0x8000)? 32767-(u&0x7fff) : 32768+u; }
static inline uint16_t u_of(int k){ return k<32768 ? (uint16_t)(0x8000|(32767-k)) : (uint16_t)(k-32768); }
static inline uint32_t qp(double p){ long v=lround(p*65536.0); if(v<16)v=16; if(v>65520)v=65520; return (uint32_t)v; }
typedef struct { double t; int neg; } Pt;   // t = tail mass beyond |x|, neg = x<0
static inline Pt pt(double x){ Pt p; p.neg = x<0; p.t = 0.5*erfc(fabs(x)*0.70710678118654752440); return p; }
static inline double pmf(Pt a,Pt b){ if(!a.neg) return a.t-b.t; if(b.neg) return b.t-a.t; return 1.0-a.t-b.t; }
static void bisect(Enc*e,Dec*d,uint16_t*sym,double mu,double s,double s0,double eps,double*bits){
  int a=0,b=65536; int k = e? k_of(*sym) : 0;
  Pt a1=pt((EDGE[a]-mu)/s), b1=pt((EDGE[b]-mu)/s), a0=pt(EDGE[a]/s0), b0=pt(EDGE[b]/s0);
  while(b-a>1){ int mid=(a+b)>>1;
    Pt m1=pt((EDGE[mid]-mu)/s), m0=pt(EDGE[mid]/s0);
    double ml=(1-eps)*pmf(a1,m1)+eps*pmf(a0,m0)+1e-13*(mid-a);
    double mr=(1-eps)*pmf(m1,b1)+eps*pmf(m0,b0)+1e-13*(b-mid);
    uint32_t p0=qp(ml/(ml+mr)); int bit;
    if(e){ bit=k>=mid; enc_bit(e,p0,bit); if(bits) *bits-=log2((bit?65536.0-p0:p0)/65536.0); }
    else bit=dec_bit(d,p0);
    if(bit){ a=mid; a1=m1; a0=m0; } else { b=mid; b1=m1; b0=m0; }
  }
  if(!e) *sym=u_of(a);
}
double param_enc(Enc*e,const uint16_t*sym,const double*mu,const double*s,const double*s0,double eps,size_t n){
  edges(); double bits=0; for(size_t i=0;i<n;i++){ uint16_t x=sym[i]; bisect(e,0,&x,mu[i],s[i],s0[i],eps,&bits); } return bits;
}
void param_dec(Dec*d,uint16_t*sym,const double*mu,const double*s,const double*s0,double eps,size_t n){
  edges(); for(size_t i=0;i<n;i++) bisect(0,d,&sym[i],mu[i],s[i],s0[i],eps,0);
}
