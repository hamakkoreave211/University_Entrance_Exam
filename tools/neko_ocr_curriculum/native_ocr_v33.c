// Portable standalone V3 OCR, pure C11, zlib/libm/pthread only.
// No C++ runtime, ORT, OpenCV, JNI, nor Android application integration.
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <setjmp.h>
#include <pthread.h>
#include <zlib.h>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
enum {V=18710,D=120,MAX_W=2048,MAX_RAW=2000000,MAX_ALLOCS=256};
static _Thread_local const char *error_msg;
typedef struct {jmp_buf jump; void *p[MAX_ALLOCS]; int used;} Arena;
static void fail(Arena*a,const char*s){error_msg=s;longjmp(a->jump,1);}
#define REQ(a,c,s) do{if(!(c))fail(a,s);}while(0)
static Arena* arena(void){return calloc(1,sizeof(Arena));}
static void* mem(Arena*a,size_t n){
 REQ(a,n>0&&n<=256u*1024*1024,"allocation bounds");
 void*q=malloc(n);REQ(a,q,"allocation failed");
 for(int i=0;i<a->used;i++)if(!a->p[i]){a->p[i]=q;return q;}
 if(a->used>=MAX_ALLOCS){free(q);fail(a,"allocation slots");}
 a->p[a->used++]=q;return q;
}
static void release(Arena*a,void*p){if(!p)return;for(int i=0;i<a->used;i++)if(a->p[i]==p){free(p);a->p[i]=NULL;return;}}
static void clear(Arena*a){if(a){for(int i=0;i<a->used;i++)free(a->p[i]);free(a);}}
static uint32_t u32(const uint8_t*p){return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;}
static float f32(const uint8_t*p){uint32_t n=u32(p);float f;memcpy(&f,&n,4);return f;}
static float half(const uint8_t*p){unsigned x=p[0]|p[1]<<8,e=(x>>10)&31,k=x&1023;float f=e==0?ldexpf((float)k,-24):e==31?INFINITY:ldexpf((float)(1024+k),(int)e-25);return x&32768?-f:f;}
static uint8_t* file(Arena*a,const char*path,size_t*size){
 FILE*f=fopen(path,"rb");REQ(a,f,"file open");
 int ok=fseek(f,0,SEEK_END);long n=ftell(f);
 if(ok||n<=0||n>MAX_RAW||fseek(f,0,SEEK_SET)){fclose(f);fail(a,"file length");}
 // Allocate before read; close the handle even on allocation failure.
 uint8_t*p=malloc((size_t)n);if(!p){fclose(f);fail(a,"file allocation");}
 size_t got=fread(p,1,(size_t)n,f);fclose(f);if(got!=(size_t)n){free(p);fail(a,"file read");}
 if(a->used>=MAX_ALLOCS){free(p);fail(a,"allocation slots");}a->p[a->used++]=p;*size=got;return p;
}
static uint8_t* inflate_exact(Arena*a,const uint8_t*p,size_t n,size_t bytes){
 REQ(a,n>0&&n<=MAX_RAW&&bytes<=MAX_RAW&&bytes>0,"zlib bounds");uint8_t*q=mem(a,bytes);
 z_stream z={0};z.next_in=(Bytef*)p;z.avail_in=(uInt)n;z.next_out=q;z.avail_out=(uInt)bytes;
 REQ(a,inflateInit(&z)==Z_OK,"inflate init");int rc=inflate(&z,Z_FINISH);int ok=rc==Z_STREAM_END&&z.total_in==n&&z.total_out==bytes;inflateEnd(&z);REQ(a,ok,"inflate stream");return q;
}
typedef struct {const uint8_t*p;size_t n,i;Arena*a;} Reader;
static const uint8_t* readn(Reader*r,size_t n){REQ(r->a,n<=r->n-r->i,"tensor bounds");const uint8_t*p=r->p+r->i;r->i+=n;return p;}
static uint32_t number(Reader*r){return u32(readn(r,4));}
typedef struct {char name[96];int nd,d[4],code;size_t n;float*v;} Tensor;
typedef struct {Arena*a;int detector,nt,expanded;Tensor t[148];char**labels;int8_t*q;float*scale,*bias;} Model;
static Tensor* find(Model*m,const char*k){for(int i=0;i<m->nt;i++)if(!strcmp(m->t[i].name,k))return &m->t[i];return NULL;}
static Tensor* get(Arena*a,Model*m,const char*k){Tensor*t=find(m,k);REQ(a,t&&t->v,"missing parameter");return t;}
static const float* val(Arena*a,Model*m,const char*k,size_t n){Tensor*t=get(a,m,k);REQ(a,t->n==n,"parameter size");return t->v;}
static void suffix(char*k,const char*a,const char*b){snprintf(k,96,"%s%s",a,b);}
static void load_visual(Arena*a,Model*m,const char*path,int det){
 size_t size;uint8_t*blob=file(a,path,&size);REQ(a,size>=12&&!memcmp(blob,det?"NKD2":"NKV2",4),"visual magic");
 uint32_t n=u32(blob+4),z=u32(blob+8);REQ(a,z==size-12,"visual length");uint8_t*raw=inflate_exact(a,blob+12,z,n);release(a,blob);
 Reader r={raw,n,0,a};uint32_t count=number(&r),labels=number(&r);REQ(a,(det?count==108u:(count==111u||count==148u))&&labels==(det?0u:V),"tensor counts");m->nt=(int)count;m->detector=det;m->expanded=!det&&count==148u;
 for(uint32_t i=0;i<count;i++){
  const uint8_t*h=readn(&r,4);int k=h[0],code=h[1],nd=h[2];REQ(a,k>0&&k<96&&code>=1&&code<=3&&nd<=4&&!h[3],"tensor metadata");
  Tensor*t=m->t+i;t->nd=nd;t->code=code;memcpy(t->name,readn(&r,k),k);t->name[k]=0;t->n=1;
  for(uint32_t j=0;j<i;j++)REQ(a,strcmp(t->name,m->t[j].name),"duplicate tensor");
  for(int j=0;j<nd;j++){uint32_t d=number(&r);REQ(a,d>0&&d<=250000&&t->n<=250000/d,"tensor dims");t->d[j]=(int)d;t->n*=d;}
  const uint8_t*p=readn(&r,t->n*(code==1?1:code==2?4:8));
  if(code!=3){t->v=mem(a,t->n*sizeof(float));for(size_t j=0;j<t->n;j++){float f=code==1?(float)(int8_t)p[j]:f32(p+4*j);REQ(a,isfinite(f),"tensor nonfinite");t->v[j]=f;}}
 }
 if(labels){
  m->labels=mem(a,V*sizeof(char*));char*pool=mem(a,n+V);size_t pos=0;
  for(int i=0;i<V;i++){const uint8_t*p=readn(&r,2);int k=p[0]+256*p[1];REQ(a,pos+k+1<=n+V,"label length");m->labels[i]=pool+pos;memcpy(pool+pos,readn(&r,k),k);pos+=k;pool[pos++]=0;}
 }
 REQ(a,r.i==n,"visual trailing");release(a,raw);
 for(int i=0;i<m->nt;i++){
  Tensor*t=m->t+i;size_t k=strlen(t->name);
  if(k>2&&!strcmp(t->name+k-2,".q")){
   t->name[k-2]=0;char key[96];suffix(key,t->name,".scale");Tensor*s=get(a,m,key);REQ(a,t->code==1&&t->nd>0&&s->n==(size_t)t->d[0]&&t->n%s->n==0,"scale shape");
   size_t group=t->n/s->n;for(size_t j=0;j<t->n;j++){float sc=s->v[j/group];REQ(a,sc>0,"scale invalid");t->v[j]*=sc;}
  }else if(k>4&&!strcmp(t->name+k-4,".raw"))t->name[k-4]=0;
 }
}
static void load_head(Arena*a,Model*m,const char*path){
 size_t size;uint8_t*p=file(a,path,&size);const size_t nq=(size_t)V*D,pl=(nq+7)/8;
 REQ(a,size>=40&&!memcmp(p,"NKH2",4)&&u32(p+4)==V&&u32(p+8)==D,"head header");
 size_t pos=40,expect[7]={2*V,4*V,pl,pl,pl,pl,pl};uint8_t*r[7];
 for(int i=0;i<7;i++){size_t n=u32(p+12+i*4);REQ(a,n>0&&n<=size-pos,"head bounds");r[i]=inflate_exact(a,p+pos,n,expect[i]);pos+=n;}
 REQ(a,pos==size,"head trailing");release(a,p);
 m->q=mem(a,nq);m->scale=mem(a,V*sizeof(float));m->bias=mem(a,V*sizeof(float));
 for(int i=0;i<V;i++){uint8_t s[2]={r[0][i],r[0][V+i]},b[4]={r[1][i],r[1][V+i],r[1][2*V+i],r[1][3*V+i]};m->scale[i]=half(s);m->bias[i]=f32(b);REQ(a,m->scale[i]>0&&isfinite(m->scale[i])&&isfinite(m->bias[i]),"head metadata");}
 for(size_t i=0;i<nq;i++){unsigned u=0;for(int k=0;k<5;k++)u|=((r[k+2][i>>3]>>(i&7))&1u)<<k;REQ(a,u<=30,"head reserved code");m->q[i]=(int8_t)((u&1)?-(int)((u+1)/2):(int)(u/2));}
 for(int k=0;k<7;k++)release(a,r[k]);
}
typedef struct {int c,h,w;float*v;} Img;
static Img image(Arena*a,int c,int h,int w){REQ(a,c>0&&c<=240&&h>0&&w>0&&h<=2048&&w<=2048,"image dims");Img x={c,h,w,mem(a,(size_t)c*h*w*sizeof(float))};return x;}
#define AT(x,c,y,z) ((x).v[((size_t)(c)*(x).h+(y))*(x).w+(z)])
static Img conv(Arena*a,Model*m,Img x,const char*name,int sy,int sx,int dw){
 char k[96];suffix(k,name,".0.weight");Tensor*t=get(a,m,k);REQ(a,t->nd==4,"conv rank");
 int o=t->d[0],ic=t->d[1],kh=t->d[2],kw=t->d[3];REQ(a,o>0&&o<=240&&kh<=7&&kw<=7&&kh%2&&kw%2&&((dw&&o==x.c&&ic==1)||(!dw&&ic==x.c)),"conv shape");
 Img y=image(a,o,(x.h+sy-1)/sy,(x.w+sx-1)/sx);const float*w=t->v;
 suffix(k,name,".1.running_mean");const float*bm=val(a,m,k,o);
 suffix(k,name,".1.running_var");const float*bv=val(a,m,k,o);
 suffix(k,name,".1.weight");const float*bw=val(a,m,k,o);
 suffix(k,name,".1.bias");const float*bb=val(a,m,k,o);
 for(int co=0;co<o;co++){REQ(a,bv[co]>=0,"variance");float gain=bw[co]/sqrtf(bv[co]+1e-5f);
  for(int yy=0;yy<y.h;yy++)for(int xx=0;xx<y.w;xx++){float sum=0;
   for(int ci=0;ci<ic;ci++)for(int ky=0;ky<kh;ky++){int iy=yy*sy+ky-kh/2;if(iy<0||iy>=x.h)continue;
    for(int kx=0;kx<kw;kx++){int ix=xx*sx+kx-kw/2;if(ix>=0&&ix<x.w)sum+=AT(x,dw?co:ci,iy,ix)*w[((co*ic+ci)*kh+ky)*kw+kx];}}
   float f=(sum-bm[co])*gain+bb[co];AT(y,co,yy,xx)=f>0?f:0;
  }
 }return y;
}
static Img convdrop(Arena*a,Model*m,Img x,const char*k,int sy,int sx,int dw){Img y=conv(a,m,x,k,sy,sx,dw);release(a,x.v);return y;}
static float gelu(float x){return .5f*x*(1.f+erff(x*.7071067811865475f));}
static float sig(float x){return 1.f/(1.f+expf(-x));}
static float* linear(Arena*a,Model*m,const float*x,int t,int in,int out,const char*name){
 char k[96];suffix(k,name,".weight");const float*w=val(a,m,k,(size_t)in*out);suffix(k,name,".bias");const float*b=val(a,m,k,out);float*y=mem(a,(size_t)t*out*sizeof(float));
 for(int i=0;i<t;i++)for(int j=0;j<out;j++){float v=0;for(int z=0;z<in;z++)v+=x[(size_t)i*in+z]*w[(size_t)j*in+z];y[(size_t)i*out+j]=v+b[j];}return y;
}
static float* depth(Arena*a,Model*m,const float*x,int t,const char*name,int dil){
 char k[96];suffix(k,name,".weight");const float*w=val(a,m,k,96*5);suffix(k,name,".bias");const float*b=val(a,m,k,96);float*y=mem(a,(size_t)t*96*sizeof(float));
 for(int i=0;i<t;i++)for(int j=0;j<96;j++){float v=0;for(int z=0;z<5;z++){int p=i+(z-2)*dil;if(p>=0&&p<t)v+=x[(size_t)p*96+j]*w[j*5+z];}y[(size_t)i*96+j]=v+b[j];}return y;
}
static float* gru(Arena*a,Model*m,const float*x,int t,int rev){
 char k[96];const char*s=rev?"_reverse":"";suffix(k,"gru.weight_ih_l0",s);const float*wi=val(a,m,k,180*96);suffix(k,"gru.weight_hh_l0",s);const float*wh=val(a,m,k,180*60);suffix(k,"gru.bias_ih_l0",s);const float*bi=val(a,m,k,180);suffix(k,"gru.bias_hh_l0",s);const float*bh=val(a,m,k,180);
 float*y=mem(a,(size_t)t*60*sizeof(float)),h[60]={0},v[180],w[180];
 for(int it=0;it<t;it++){int i=rev?t-1-it:it;
  for(int j=0;j<180;j++){float xx=0,hh=0;for(int z=0;z<96;z++)xx+=x[(size_t)i*96+z]*wi[j*96+z];for(int z=0;z<60;z++)hh+=h[z]*wh[j*60+z];v[j]=xx+bi[j];w[j]=hh+bh[j];}
  for(int j=0;j<60;j++){float r=sig(v[j]+w[j]),u=sig(v[60+j]+w[60+j]),n=tanhf(v[120+j]+r*w[120+j]);h[j]=(1-u)*n+u*h[j];y[(size_t)i*60+j]=h[j];}
 }return y;
}
static float* features(Arena*a,Model*m,const float*input,int width){
 REQ(a,m&&!m->detector&&input&&width>=8&&width<=MAX_W&&width%8==0,"recognition input");Img x=image(a,3,48,width);
 for(size_t i=0;i<(size_t)3*48*width;i++){REQ(a,isfinite(input[i])&&fabsf(input[i])<=2,"input invalid");x.v[i]=input[i];}
 x=convdrop(a,m,x,"body.0",2,2,0);const int sy[5]={2,2,2,1,1},sx[5]={2,2,1,1,1};char key[96];
 float*detail=NULL;
 for(int j=1;j<=5;j++){
  snprintf(key,96,"body.%d.0",j);x=convdrop(a,m,x,key,sy[j-1],sx[j-1],1);snprintf(key,96,"body.%d.1",j);x=convdrop(a,m,x,key,1,1,0);
  if(j==1&&m->expanded){
   Img d=conv(a,m,x,"detail.0.0",2,2,1);d=convdrop(a,m,d,"detail.0.1",1,1,0);d=convdrop(a,m,d,"detail.1.0",2,1,1);d=convdrop(a,m,d,"detail.1.1",1,1,0);
   REQ(a,d.c==48&&d.h==3&&d.w==width/8,"detail shape");float*q=mem(a,(size_t)d.w*144*sizeof(float));
   for(int k=0;k<d.w;k++)for(int c=0;c<48;c++)for(int y=0;y<3;y++)q[(size_t)k*144+c*3+y]=AT(d,c,y,k);
   detail=linear(a,m,q,d.w,144,96,"detail_proj");release(a,q);release(a,d.v);
  }
 }
 REQ(a,x.h==3&&x.c==80,"visual shape");int t=x.w;float*v=mem(a,(size_t)t*240*sizeof(float));
 for(int i=0;i<t;i++)for(int c=0;c<80;c++)for(int y=0;y<3;y++)v[(size_t)i*240+c*3+y]=AT(x,c,y,i);release(a,x.v);
 float*z=linear(a,m,v,t,240,96,"project.0");release(a,v);const float*lw=val(a,m,"project.1.weight",96),*lb=val(a,m,"project.1.bias",96);
 for(int i=0;i<t;i++){float*r=z+(size_t)i*96,mean=0,var=0;for(int j=0;j<96;j++)mean+=r[j];mean/=96;for(int j=0;j<96;j++){float d=r[j]-mean;var+=d*d;}float inv=1/sqrtf(var/96+1e-5f);for(int j=0;j<96;j++)r[j]=gelu((r[j]-mean)*inv*lw[j]+lb[j]);}
 if(detail){for(int j=0;j<t*96;j++)z[j]+=detail[j];release(a,detail);}
 float*c=depth(a,m,z,t,"context.0",1),*u=linear(a,m,c,t,96,96,"context.1");release(a,c);for(int j=0;j<t*96;j++)u[j]=gelu(u[j]);c=depth(a,m,u,t,"context.3",2);release(a,u);u=linear(a,m,c,t,96,96,"context.4");release(a,c);for(int j=0;j<t*96;j++)z[j]+=u[j];release(a,u);
 if(m->expanded){c=linear(a,m,z,t,96,144,"refine.0");for(int j=0;j<t*144;j++)c[j]=gelu(c[j]);u=linear(a,m,c,t,144,96,"refine.2");release(a,c);for(int j=0;j<t*96;j++)z[j]+=u[j];release(a,u);}
 float*f=gru(a,m,z,t,0),*b=gru(a,m,z,t,1),*out=linear(a,m,z,t,96,120,"skip");release(a,z);const float*mean=val(a,m,"mean",D),*std=val(a,m,"std",D);
 for(int i=0;i<t;i++)for(int j=0;j<D;j++){size_t k=(size_t)i*D+j;out[k]=(out[k]+(j<60?f[(size_t)i*60+j]:b[(size_t)i*60+j-60]))*std[j]+mean[j];}release(a,f);release(a,b);return out;
}
static Img resize(Arena*a,Img x,int h,int w){
 Img out=image(a,x.c,h,w);
 for(int y=0;y<h;y++){float fy=fmaxf(0,(y+.5f)*x.h/h-.5f);int y0=(int)fy<x.h?(int)fy:x.h-1,y1=y0+1<x.h?y0+1:y0;float ay=fy-y0;
  for(int z=0;z<w;z++){float fx=fmaxf(0,(z+.5f)*x.w/w-.5f);int z0=(int)fx<x.w?(int)fx:x.w-1,z1=z0+1<x.w?z0+1:z0;float ax=fx-z0;
   for(int c=0;c<x.c;c++){float v=AT(x,c,y0,z0)*(1-ax)+AT(x,c,y0,z1)*ax,u=AT(x,c,y1,z0)*(1-ax)+AT(x,c,y1,z1)*ax;AT(out,c,y,z)=v*(1-ay)+u*ay;}
  }
 }return out;
}
static Img detection(Arena*a,Model*m,const float*input,int h,int w){
 REQ(a,m&&m->detector&&input&&h>0&&w>0&&h<=2048&&w<=2048&&(size_t)h*w<=1024*1024,"detector dimensions");Img x=image(a,3,h,w);
 for(size_t i=0;i<(size_t)3*h*w;i++){REQ(a,isfinite(input[i])&&fabsf(input[i])<=6,"detector input");x.v[i]=input[i];}
 Img stem=convdrop(a,m,x,"stem",2,2,0),b=conv(a,m,stem,"body.0.0",2,2,1);b=convdrop(a,m,b,"body.0.1",1,1,0);char key[96];
 for(int j=1;j<5;j++){snprintf(key,96,"body.%d.0",j);b=convdrop(a,m,b,key,1,1,1);snprintf(key,96,"body.%d.1",j);b=convdrop(a,m,b,key,1,1,0);}
 Img r=resize(a,b,stem.h,stem.w);release(a,b.v);Img c=image(a,stem.c+r.c,stem.h,stem.w);size_t n=(size_t)stem.c*stem.h*stem.w;memcpy(c.v,stem.v,n*sizeof(float));memcpy(c.v+n,r.v,(size_t)r.c*r.h*r.w*sizeof(float));release(a,stem.v);release(a,r.v);
 for(int j=0;j<2;j++){snprintf(key,96,"fuse.%d.0",j);c=convdrop(a,m,c,key,1,1,1);snprintf(key,96,"fuse.%d.1",j);c=convdrop(a,m,c,key,1,1,0);}
 const float*wt=val(a,m,"out.weight",c.c),*bias=val(a,m,"out.bias",1);Img small=image(a,1,c.h,c.w);
 for(int i=0;i<c.h;i++)for(int j=0;j<c.w;j++){float v=0;for(int k=0;k<c.c;k++)v+=AT(c,k,i,j)*wt[k];AT(small,0,i,j)=v+bias[0];}release(a,c.v);Img out=resize(a,small,h,w);release(a,small.v);for(int i=0;i<h*w;i++)out.v[i]=sig(out.v[i]);return out;
}
// SIMD dot against the unchanged integer weights, preserving FP32 inference.
static float dot(const float*x,const int8_t*q){
 int i=0;float sum=0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
 float32x4_t a=vdupq_n_f32(0),b=a,c=a,d=a;
 for(;i+16<=D;i+=16){int8x16_t z=vld1q_s8(q+i);int16x8_t l=vmovl_s8(vget_low_s8(z)),h=vmovl_s8(vget_high_s8(z));a=vaddq_f32(a,vmulq_f32(vld1q_f32(x+i),vcvtq_f32_s32(vmovl_s16(vget_low_s16(l)))));b=vaddq_f32(b,vmulq_f32(vld1q_f32(x+i+4),vcvtq_f32_s32(vmovl_s16(vget_high_s16(l)))));c=vaddq_f32(c,vmulq_f32(vld1q_f32(x+i+8),vcvtq_f32_s32(vmovl_s16(vget_low_s16(h)))));d=vaddq_f32(d,vmulq_f32(vld1q_f32(x+i+12),vcvtq_f32_s32(vmovl_s16(vget_high_s16(h)))));}
 float tmp[4];vst1q_f32(tmp,vaddq_f32(vaddq_f32(a,b),vaddq_f32(c,d)));sum=tmp[0]+tmp[1]+tmp[2]+tmp[3];
#elif defined(__SSE2__)
 __m128 a=_mm_setzero_ps(),b=a,c=a,d=a;
 for(;i+16<=D;i+=16){__m128i z=_mm_loadu_si128((const __m128i*)(q+i)),sign=_mm_cmpgt_epi8(_mm_setzero_si128(),z),l=_mm_unpacklo_epi8(z,sign),h=_mm_unpackhi_epi8(z,sign),sl=_mm_cmpgt_epi16(_mm_setzero_si128(),l),sh=_mm_cmpgt_epi16(_mm_setzero_si128(),h);a=_mm_add_ps(a,_mm_mul_ps(_mm_loadu_ps(x+i),_mm_cvtepi32_ps(_mm_unpacklo_epi16(l,sl))));b=_mm_add_ps(b,_mm_mul_ps(_mm_loadu_ps(x+i+4),_mm_cvtepi32_ps(_mm_unpackhi_epi16(l,sl))));c=_mm_add_ps(c,_mm_mul_ps(_mm_loadu_ps(x+i+8),_mm_cvtepi32_ps(_mm_unpacklo_epi16(h,sh))));d=_mm_add_ps(d,_mm_mul_ps(_mm_loadu_ps(x+i+12),_mm_cvtepi32_ps(_mm_unpackhi_epi16(h,sh))));}
 float tmp[4];_mm_storeu_ps(tmp,_mm_add_ps(_mm_add_ps(a,b),_mm_add_ps(c,d)));sum=tmp[0]+tmp[1]+tmp[2]+tmp[3];
#endif
 for(;i<D;i++)sum+=x[i]*q[i];return sum;
}
typedef struct{Model*m;const float*x;int *out,start,end;} Work;
static void* classify(void*p){Work*w=p;Model*m=w->m;for(int i=w->start;i<w->end;i++){float best=-INFINITY;int id=0;
 for(int j=0;j<V;j++){float v=dot(w->x+(size_t)i*D,m->q+(size_t)j*D)*m->scale[j]+m->bias[j];if(v>best){best=v;id=j;}}w->out[i]=id;}return NULL;}
static void parallel(Model*m,const float*x,int n,int*out,int workers){pthread_t th[8];Work work[8];int launched[8]={0};if(workers>n)workers=n;for(int i=0;i<workers;i++){work[i]=(Work){m,x,out,n*i/workers,n*(i+1)/workers};if(i>0&&pthread_create(th+i,NULL,classify,work+i)==0)launched[i]=1;else if(i>0)classify(work+i);}classify(work);for(int i=1;i<workers;i++)if(launched[i])pthread_join(th[i],NULL);}
const char*neko_v3_error(void){return error_msg?error_msg:"";}
static Model* openmodel(const char*v,const char*h,int det){
 Arena*a=arena();if(!a){error_msg="allocation";return NULL;}if(setjmp(a->jump)){clear(a);return NULL;}
 Model*m=mem(a,sizeof(Model));memset(m,0,sizeof(*m));m->a=a;load_visual(a,m,v,det);if(!det)load_head(a,m,h);return m;
}
void*neko_v3_open(const char*v,const char*h){if(!v||!h)return NULL;return openmodel(v,h,0);}
void*neko_v3_open_detector(const char*v){if(!v)return NULL;return openmodel(v,NULL,1);}
void neko_v3_close(void*p){if(p)clear(((Model*)p)->a);}
const char*neko_v3_label(void*p,int id){Model*m=p;return m&&m->labels&&id>=0&&id<V?m->labels[id]:NULL;}
int neko_v3_features(void*p,const float*x,int width,float*out,int cap){
 if(!p||!out||width<8||width>MAX_W||width%8||cap<width/8*D)return -1;Arena*a=arena();if(!a)return -1;if(setjmp(a->jump)){clear(a);return -1;}float*f=features(a,p,x,width);memcpy(out,f,(size_t)width/8*D*sizeof(float));clear(a);return width/8;
}
int neko_v3_top1(void*p,const float*x,int width,int*out,int cap,int workers){
 if(!p||!out||width<8||width>MAX_W||width%8||cap<width/8||workers<1||workers>8)return -1;Arena*a=arena();if(!a)return -1;if(setjmp(a->jump)){clear(a);return -1;}float*f=features(a,p,x,width);parallel(p,f,width/8,out,workers);clear(a);return width/8;
}
int neko_v3_detect(void*p,const float*x,int h,int w,float*out,int cap){
 if(!p||!out||h<=0||w<=0||h>2048||w>2048||cap<h*w)return -1;Arena*a=arena();if(!a)return -1;if(setjmp(a->jump)){clear(a);return -1;}Img z=detection(a,p,x,h,w);memcpy(out,z.v,(size_t)h*w*sizeof(float));clear(a);return h*w;
}

// Prefix beam decoding, no language model or new model parameters. Native Q5
// logits with the same top-K candidate definition as the development audit.
enum {BEAM_MAX=12,TOP_K=8,FRAME_MAX=MAX_W/8,CAND_MAX=BEAM_MAX*(TOP_K+2)};
typedef struct {float v[TOP_K],blank;uint16_t id[TOP_K];} Top;
typedef struct {Model*m;const float*x;Top*out;int start,end;} TopWork;
static void* beam_logits(void*p){
 TopWork*w=p;Model*m=w->m;
 for(int i=w->start;i<w->end;i++){
  Top*t=w->out+i;for(int k=0;k<TOP_K;k++){t->v[k]=-INFINITY;t->id[k]=0;}
  const float*x=w->x+(size_t)i*D;
  for(int j=0;j<V;j++){
   float v=dot(x,m->q+(size_t)j*D)*m->scale[j]+m->bias[j];if(!j)t->blank=v;
   if(v<=t->v[TOP_K-1])continue;int k=TOP_K-1;
   while(k>0&&v>t->v[k-1]){t->v[k]=t->v[k-1];t->id[k]=t->id[k-1];k--;}
   t->v[k]=v;t->id[k]=(uint16_t)j;
  }
  float mx=t->v[0];t->blank-=mx;for(int k=0;k<TOP_K;k++)t->v[k]-=mx;
 }return NULL;
}
static void beam_parallel(Model*m,const float*x,int n,Top*out,int workers){
 pthread_t th[8];TopWork work[8];int launched[8]={0};if(workers>n)workers=n;
 for(int i=0;i<workers;i++){work[i]=(TopWork){m,x,out,n*i/workers,n*(i+1)/workers};if(i>0&&pthread_create(th+i,NULL,beam_logits,work+i)==0)launched[i]=1;else if(i>0)beam_logits(work+i);}
 beam_logits(work);for(int i=1;i<workers;i++)if(launched[i])pthread_join(th[i],NULL);
}
typedef struct {uint16_t id[FRAME_MAX];uint16_t n;double pb,pn;} Prefix;
static double logplus(double a,double b){if(a==-INFINITY)return b;if(b==-INFINITY)return a;if(a<b){double t=a;a=b;b=t;}return a+log1p(exp(b-a));}
static void add_prefix(Arena*a,Prefix*dst,int*count,const Prefix*p,int add,double pb,double pn){
 unsigned n=p->n+(add>=0);REQ(a,n<=FRAME_MAX,"beam length");
 int i;
 for(i=0;i<*count;i++){
  if(dst[i].n!=n||memcmp(dst[i].id,p->id,p->n*sizeof(uint16_t)))continue;
  if(add>=0&&dst[i].id[n-1]!=(uint16_t)add)continue;
  break;
 }
 if(i==*count){REQ(a,*count<CAND_MAX,"beam candidates");++*count;dst[i].n=(uint16_t)n;memcpy(dst[i].id,p->id,p->n*sizeof(uint16_t));if(add>=0)dst[i].id[n-1]=(uint16_t)add;dst[i].pb=-INFINITY;dst[i].pn=-INFINITY;}
 dst[i].pb=logplus(dst[i].pb,pb);dst[i].pn=logplus(dst[i].pn,pn);
}
static int prefix_ctc(Arena*a,const Top*top,int n,int B,int*out){
 Prefix*beam=mem(a,BEAM_MAX*sizeof(Prefix)),*cand=mem(a,CAND_MAX*sizeof(Prefix));int nb=1;beam[0].n=0;beam[0].pb=0;beam[0].pn=-INFINITY;
 for(int i=0;i<n;i++){
  int nc=0;const Top*t=top+i;
  for(int j=0;j<nb;j++){
   const Prefix*p=beam+j;double total=logplus(p->pb,p->pn);int last=p->n?p->id[p->n-1]:-1;
   add_prefix(a,cand,&nc,p,-1,total+t->blank,-INFINITY);
   for(int k=0;k<TOP_K;k++){
    int c=t->id[k];double v=t->v[k];if(!c)continue;
    if(c==last){add_prefix(a,cand,&nc,p,-1,-INFINITY,p->pn+v);if(p->pb!=-INFINITY)add_prefix(a,cand,&nc,p,c,-INFINITY,p->pb+v);}
    else add_prefix(a,cand,&nc,p,c,-INFINITY,total+v);
   }
  }
  nb=nc<B?nc:B;double scores[CAND_MAX];for(int k=0;k<nc;k++)scores[k]=logplus(cand[k].pb,cand[k].pn);
  for(int k=0;k<nb;k++){int best=-1;for(int j=0;j<nc;j++)if(best<0||scores[j]>scores[best])best=j;beam[k]=cand[best];scores[best]=-INFINITY;}
 }
 int count=beam[0].n;for(int i=0;i<count;i++)out[i]=beam[0].id[i];return count;
}
int neko_v3_decode_beam(void*p,const float*x,int width,int*out,int cap,int workers,int beam){
 if(!p||!out||width<8||width>MAX_W||width%8||cap<width/8||workers<1||workers>8||beam<2||beam>BEAM_MAX)return -1;
 Arena*a=arena();if(!a)return -1;if(setjmp(a->jump)){clear(a);return -1;}float*f=features(a,p,x,width);int n=width/8;Top*t=mem(a,(size_t)n*sizeof(Top));beam_parallel(p,f,n,t,workers);int count=prefix_ctc(a,t,n,beam,out);clear(a);return count;
}
