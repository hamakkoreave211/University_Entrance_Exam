#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
typedef struct {void*engine,*bank;} V47;
extern int neko_v53_decode_engine(void*,void*,const float*,int,int,int*,int,int,double*);
extern int neko_v3_prepare_rgb(const uint8_t*,size_t,int,int,size_t,float*,size_t,int*);
int neko_v53_scored(void*p,const uint8_t*r,size_t bytes,int w,int h,size_t stride,int*out,int cap,int workers,double*score){
 if(!p||!r||!out||!score||workers<1||workers>4)return -1;
 V47*m=p;size_t len=4096*48*3;float*x=malloc(len*sizeof(float));if(!x)return -1;
 int active=0,n=neko_v3_prepare_rgb(r,bytes,w,h,stride,x,len,&active),q=-1;
 if(n>0)q=neko_v53_decode_engine(m->engine,m->bank,x,n,active,out,cap,workers,score);
 free(x);return q;
}
