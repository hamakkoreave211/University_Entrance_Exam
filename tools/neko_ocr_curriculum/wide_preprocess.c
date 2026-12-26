// Portable deterministic RGB8->BGR CHW line tensor, separable cubic resampling.
// Natural aspect ratio, no arbitrary 960px limit. No external vision library.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stddef.h>
enum {MAX_WIDTH=4096,LINE_H=48,COEF_BITS=22,MAX_IMAGE=32768};
typedef struct {int start,n;int32_t*coef;} Kernel;
static double cubic(double x){
 x=fabs(x);
 if(x<1.)return ((1.5*x-2.5)*x)*x+1.;
 if(x<2.)return (((-.5*x+2.5)*x-4.)*x)+2.;
 return 0.;
}
static void free_kernels(Kernel*k,int n){if(k){for(int i=0;i<n;i++)free(k[i].coef);free(k);}}
static Kernel* kernels(int in,int out){
 Kernel*k=calloc((size_t)out,sizeof(*k));if(!k)return NULL;
 double scale=(double)in/out,fs=scale>1?scale:1,support=2*fs;
 for(int i=0;i<out;i++){
  double center=(i+.5)*scale;int start=(int)(center-support+.5),end=(int)(center+support+.5);
  if(start<0)start=0;if(end>in)end=in;
  if(end<=start){free_kernels(k,out);return NULL;}
  int n=end-start;k[i].start=start;k[i].n=n;k[i].coef=malloc((size_t)n*sizeof(int32_t));if(!k[i].coef){free_kernels(k,out);return NULL;}
  double sum=0.;for(int j=0;j<n;j++)sum+=cubic((j+start-center+.5)/fs);
  if(sum==0.){free_kernels(k,out);return NULL;}
  for(int j=0;j<n;j++){
   double v=cubic((j+start-center+.5)/fs)/sum*(1<<COEF_BITS);
   k[i].coef[j]=(int32_t)(v<0?v-.5:v+.5);
  }
 }
 return k;
}
static uint8_t quantize(int64_t a){int64_t z=a>>COEF_BITS;return (uint8_t)(z<0?0:z>255?255:z);}
static int round_ties_even(uint64_t n,uint64_t d){
 uint64_t q=n/d,r=n%d;if(2*r>d||(2*r==d&&(q&1)))q++;return (int)q;
}
int neko_v3_line_geometry(int w,int h,int*active_width){
 if(w<=0||h<=0||w>MAX_IMAGE||h>MAX_IMAGE)return -1;
 int a=round_ties_even((uint64_t)w*LINE_H,(uint64_t)h);
 if(a<1)a=1;if(a>MAX_WIDTH)a=MAX_WIDTH;
 int full=(a+31)&~31;
 // Use exactly the same ceil(natural/32) bucket as the historical reference,
 // even if rounded active width falls on a bucket boundary.
 uint64_t denom=(uint64_t)h*32,numer=(uint64_t)w*LINE_H;
 int bucket=(int)((numer+denom-1)/denom)*32;
 if(bucket>full)full=bucket;if(full<320)full=320;if(full>MAX_WIDTH)full=MAX_WIDTH;
 if(active_width)*active_width=a;return full;
}
// src_size is bytes, stride is bytes, capacity is float count. Returns padded
// width (multiple of 32) or -1. NKV2 inference only consumes CHW float tensors.
int neko_v3_prepare_rgb(const uint8_t*rgb,size_t src_size,int w,int h,size_t stride,float*out,size_t capacity,int*active_width){
 int a,full=neko_v3_line_geometry(w,h,&a);if(full<0||!rgb||!out||stride<(size_t)w*3||capacity<(size_t)3*LINE_H*full)return -1;
 if(stride>SIZE_MAX/(size_t)h||src_size<(size_t)(h-1)*stride+(size_t)w*3)return -1;
 size_t row=(size_t)a*3;uint8_t*tmp=malloc(row*(size_t)h);uint8_t*pix=malloc(row*LINE_H);Kernel*kx=NULL,*ky=NULL;
 if(!tmp||!pix)goto failed;
 if(w==a){for(int y=0;y<h;y++)memcpy(tmp+(size_t)y*row,rgb+(size_t)y*stride,row);}
 else{
  kx=kernels(w,a);if(!kx)goto failed;
  for(int y=0;y<h;y++)for(int x=0;x<a;x++)for(int c=0;c<3;c++){
   int64_t sum=1<<(COEF_BITS-1);Kernel*k=kx+x;const uint8_t*s=rgb+(size_t)y*stride;
   for(int j=0;j<k->n;j++)sum+=(int64_t)s[(size_t)(k->start+j)*3+c]*k->coef[j];
   tmp[(size_t)y*row+(size_t)x*3+c]=quantize(sum);
  }
 }
 if(h==LINE_H)memcpy(pix,tmp,row*LINE_H);
 else{
  ky=kernels(h,LINE_H);if(!ky)goto failed;
  for(int y=0;y<LINE_H;y++)for(size_t x=0;x<row;x++){
   int64_t sum=1<<(COEF_BITS-1);Kernel*k=ky+y;
   for(int j=0;j<k->n;j++)sum+=(int64_t)tmp[(size_t)(k->start+j)*row+x]*k->coef[j];
   pix[(size_t)y*row+x]=quantize(sum);
  }
 }
 memset(out,0,(size_t)3*LINE_H*full*sizeof(float));
 for(int c=0;c<3;c++)for(int y=0;y<LINE_H;y++)for(int x=0;x<a;x++)
  out[((size_t)c*LINE_H+y)*full+x]=(float)pix[(size_t)y*row+(size_t)x*3+(2-c)]/127.5f-1.f;
 if(active_width)*active_width=a;
 free(tmp);free(pix);free_kernels(kx,a);free_kernels(ky,LINE_H);return full;
failed:
 free(tmp);free(pix);free_kernels(kx,a);free_kernels(ky,LINE_H);return -1;
}
