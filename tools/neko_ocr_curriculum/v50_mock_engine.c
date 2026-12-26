// Only for verifying JNI boundary / Unicode / lifecycle, NOT OCR correctness.
#include <string.h>
#include <stddef.h>
#include <stdint.h>
void* neko_v47_open(const char*a,const char*b,const char*g){return !strcmp(a,"mock")&&!strcmp(b,"mock")&&(!g||!strcmp(g,"mock"))?(void*)(uintptr_t)1:NULL;}
void neko_v47_close(void*p){(void)p;}
const char*neko_v47_label(void*p,int id){(void)p;return id==1?"A":id==2?"\xf0\xa0\xae\xb7":NULL;}
int neko_v3_prepare_rgb(const uint8_t*d,size_t len,int w,int h,size_t stride,float*x,size_t cap,int*active){(void)d;(void)len;(void)w;(void)h;(void)stride;(void)x;(void)cap;*active=320;return 320;}
int neko_v49_decode(void*p,const float*x,int w,int a,int*out,int cap,int workers,int fast,double t,double q,double l,double vote,int restrictf,int guard,int*early){(void)p;(void)x;(void)w;(void)a;(void)cap;(void)workers;(void)fast;(void)t;(void)q;(void)l;(void)vote;(void)restrictf;(void)guard;*early=0;out[0]=1;out[1]=2;return 2;}

int neko_v50_recognize_rgb(void*p,const uint8_t*r,size_t n,int w,int h,size_t st,int*out,int cap,int workers,int*route){(void)p;(void)r;(void)n;(void)w;(void)h;(void)st;(void)cap;(void)workers;*route=0;out[0]=1;out[1]=2;return 2;}
