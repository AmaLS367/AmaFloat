// 64-bit range coder (carry-less, Subbotin) with a Gaussian-mixture CDF over the ordered float values
#include <math.h>
#include <stdint.h>
typedef uint64_t u64; typedef uint8_t u8;
#define B 30
#define TOP (1ull<<56)
#define BOT (1ull<<48)
static double cdf(double x,double s,const u8*w,const double*m){double t=0,W=0;for(int k=0;k<5;k++){t+=w[k]*0.5*erfc(-x/(s*m[k])*M_SQRT1_2);W+=w[k];}return t/W;}
static u64 cum(int i,double mu,double s,const double*e,int nv,const u8*w,const double*m){ if(i<=0)return 0; if(i>=nv)return 1ull<<B; return (u64)(cdf(e[i]-mu,s,w,m)*(double)((1ull<<B)-nv))+i; }
long enc(const int*x,const double*mu,const double*s,long n,const double*e,int nv,const u8*w,const double*m,u8*o){ u64 l=0,r=~0ull; long p=0;
 for(long i=0;i<n;i++){u64 a=cum(x[i],mu[i],s[i],e,nv,w,m),b=cum(x[i]+1,mu[i],s[i],e,nv,w,m); r>>=B; l+=a*r; r*=b-a;
  while((l^(l+r))<TOP||(r<BOT&&((r=-l&(BOT-1)),1))){o[p++]=l>>56;l<<=8;r<<=8;}} for(int k=0;k<8;k++){o[p++]=l>>56;l<<=8;} return p;}
void dinit(u64*t,const u8*o){t[0]=0;t[1]=~0ull;t[2]=0;t[3]=0;for(int k=0;k<8;k++)t[2]=t[2]<<8|o[t[3]++];}
void dec(u64*t,const u8*o,int*x,const double*mu,const double*s,long n,const double*e,int nv,const u8*w,const double*m){ u64 l=t[0],r=t[1],c=t[2],p=t[3];
 for(long i=0;i<n;i++){ r>>=B; u64 f=(c-l)/r; int a=0,b=nv; while(b-a>1){int h=(a+b)/2; if(cum(h,mu[i],s[i],e,nv,w,m)<=f)a=h; else b=h;}
  u64 A=cum(a,mu[i],s[i],e,nv,w,m),E=cum(a+1,mu[i],s[i],e,nv,w,m); x[i]=a; l+=A*r; r*=E-A;
  while((l^(l+r))<TOP||(r<BOT&&((r=-l&(BOT-1)),1))){c=c<<8|o[p++];l<<=8;r<<=8;}} t[0]=l;t[1]=r;t[2]=c;t[3]=p;}
