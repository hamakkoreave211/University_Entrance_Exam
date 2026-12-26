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
enum {V=18710,D=120,MAX_W=4096,MAX_RAW=2000000,MAX_ALLOCS=512};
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
typedef struct {Arena*a;int detector,nt,expanded,tcn;Tensor t[184];char**labels;int8_t*q;float*scale,*bias;} Model;
static Tensor* find(Model*m,const char*k){for(int i=0;i<m->nt;i++)if(!strcmp(m->t[i].name,k))return &m->t[i];return NULL;}
static Tensor* get(Arena*a,Model*m,const char*k){Tensor*t=find(m,k);REQ(a,t&&t->v,"missing parameter");return t;}
static const float* val(Arena*a,Model*m,const char*k,size_t n){Tensor*t=get(a,m,k);REQ(a,t->n==n,"parameter size");return t->v;}
static void suffix(char*k,const char*a,const char*b){snprintf(k,96,"%s%s",a,b);}
static void parse_visual(Arena*a,Model*m,const uint8_t*raw,size_t n,int tcn,int filtered){
 Reader r={raw,n,0,a};uint32_t count=number(&r),labels=number(&r);
 REQ(a,count==(tcn?184u:148u)&&labels==V,"joint tensor counts");m->nt=(int)count;m->detector=0;m->expanded=1;m->tcn=tcn;
 for(uint32_t i=0;i<count;i++){
  const uint8_t*h=readn(&r,4);int k=h[0],code=h[1],nd=h[2];int mode=h[3];REQ(a,k>0&&k<96&&code>=1&&code<=3&&nd<=4&&(filtered?(code==1?mode==2:mode==1):mode==0),"tensor metadata");
  Tensor*t=m->t+i;t->nd=nd;t->code=code;memcpy(t->name,readn(&r,k),k);t->name[k]=0;t->n=1;
  for(uint32_t j=0;j<i;j++)REQ(a,strcmp(t->name,m->t[j].name),"duplicate tensor");
  for(int j=0;j<nd;j++){uint32_t d=number(&r);REQ(a,d>0&&d<=250000&&t->n<=250000/d,"tensor dims");t->d[j]=(int)d;t->n*=d;}
  const uint8_t*p=readn(&r,t->n*(code==1?1:code==2?4:8));
  if(code!=3){t->v=mem(a,t->n*sizeof(float));for(size_t j=0;j<t->n;j++){float f;
    if(code==1){unsigned u=p[j];if(mode==2)u=(u>>1)^(unsigned)-(int)(u&1);f=(float)(int8_t)(uint8_t)u;}
    else if(mode==1){uint8_t bytes[4];for(int k=0;k<4;k++)bytes[k]=p[(size_t)k*t->n+j];f=f32(bytes);}
    else f=f32(p+4*j);
    REQ(a,isfinite(f),"tensor nonfinite");t->v[j]=f;}}
 }
 REQ(a,r.i==n,"joint tensor trailing");
 for(int i=0;i<m->nt;i++){
  Tensor*t=m->t+i;size_t k=strlen(t->name);
  if(k>2&&!strcmp(t->name+k-2,".q")){
   t->name[k-2]=0;char key[96];suffix(key,t->name,".scale");Tensor*s=get(a,m,key);REQ(a,t->code==1&&t->nd>0&&s->n==(size_t)t->d[0]&&t->n%s->n==0,"scale shape");
   size_t group=t->n/s->n;for(size_t j=0;j<t->n;j++){float sc=s->v[j/group];REQ(a,sc>0,"scale invalid");t->v[j]*=sc;}
  }else if(k>4&&!strcmp(t->name+k-4,".raw"))t->name[k-4]=0;
 }
}
// NKJ3 uses the exact same tensor blobs and label IDs, but single-codepoint
// dictionary entries are zigzag delta varints. Decode standard UTF-8 without
// locale dependence. NKJ2 remains accepted for backward compatibility.
static int utf8_cp(char*p,uint32_t u){
 if(!u||u>0x10ffffu||(u>=0xd800u&&u<=0xdfffu))return 0;
 if(u<0x80){p[0]=(char)u;return 1;}
 if(u<0x800){p[0]=(char)(0xc0|(u>>6));p[1]=(char)(0x80|(u&63));return 2;}
 if(u<0x10000){p[0]=(char)(0xe0|(u>>12));p[1]=(char)(0x80|((u>>6)&63));p[2]=(char)(0x80|(u&63));return 3;}
 p[0]=(char)(0xf0|(u>>18));p[1]=(char)(0x80|((u>>12)&63));p[2]=(char)(0x80|((u>>6)&63));p[3]=(char)(0x80|(u&63));return 4;
}
static uint32_t label_varint(Reader*r){
 uint32_t u=0;for(int s=0;s<=21;s+=7){unsigned v=*readn(r,1);u|=(uint32_t)(v&127)<<s;if(!(v&128)){REQ(r->a,s==0||v!=0,"dictionary noncanonical varint");return u;}}
 fail(r->a,"dictionary varint overflow");return 0;
}
static void load_joint(Arena*a,Model*m,const char*path){
 size_t n;uint8_t*p=file(a,path,&n);REQ(a,n>=16,"joint visual header");int filtered=!memcmp(p,"NKJ4",4),delta=filtered||!memcmp(p,"NKJ3",4);REQ(a,delta||!memcmp(p,"NKJ2",4),"joint visual magic");
 uint32_t n0=u32(p+4),n1=u32(p+8),nd=u32(p+12);
 REQ(a,n0>8&&n1>8&&nd>(delta?0:V*2)&&n0<=MAX_RAW&&n1<=MAX_RAW&&nd<=MAX_RAW&&(size_t)n0+n1+nd<=MAX_RAW,"joint lengths");
 uint8_t*raw=inflate_exact(a,p+16,n-16,(size_t)n0+n1+nd);release(a,p);
 parse_visual(a,m,raw,n0,0,filtered);parse_visual(a,m+1,raw+n0,n1,1,filtered);
 Reader r={raw+n0+n1,nd,0,a};char**labels=mem(a,V*sizeof(char*));size_t cap=delta?(size_t)V*5+8:(size_t)nd+V;char*pool=mem(a,cap);size_t pos=0;
 if(delta){
  labels[0]=pool;memcpy(pool,"<blank>",8);pos=8;int64_t cp=0;
  for(int i=1;i<V;i++){
   uint32_t v=label_varint(&r);REQ(a,v<=0x21fffeu,"dictionary delta bounds");cp+=(v&1)?-((int64_t)(v/2)+1):(int64_t)(v/2);
   REQ(a,cp>0&&cp<=0x10ffff&&pos+5<=cap,"dictionary codepoint bounds");
   labels[i]=pool+pos;int k=utf8_cp(pool+pos,(uint32_t)cp);REQ(a,k>0,"dictionary UTF-8");pos+=k;pool[pos++]=0;
  }
 }else for(int i=0;i<V;i++){
  const uint8_t*q=readn(&r,2);int k=q[0]+256*q[1];REQ(a,k>0&&pos+k+1<=cap,"joint label length");labels[i]=pool+pos;const uint8_t*t=readn(&r,k);REQ(a,!memchr(t,0,k),"joint label NUL");memcpy(pool+pos,t,k);pos+=k;pool[pos++]=0;
 }
 REQ(a,r.i==nd,"joint label trailing");m[0].labels=m[1].labels=labels;release(a,raw);
}
typedef struct {int c,h,w;float*v;} Img;
static Img image(Arena*a,int c,int h,int w){REQ(a,c>0&&c<=240&&h>0&&w>0&&h<=2048&&w<=MAX_W,"image dims");Img x={c,h,w,mem(a,(size_t)c*h*w*sizeof(float))};return x;}
#define AT(x,c,y,z) ((x).v[((size_t)(c)*(x).h+(y))*(x).w+(z)])
static Img conv(Arena*a,Model*m,Img x,const char*name,int sy,int sx,int dw){
 char k[96];suffix(k,name,".0.weight");Tensor*t=get(a,m,k);REQ(a,t->nd==4,"conv rank");
 int o=t->d[0],ic=t->d[1],kh=t->d[2],kw=t->d[3];REQ(a,o>0&&o<=240&&kh<=7&&kw<=7&&kh%2&&kw%2&&((dw&&o==x.c&&ic==1)||(!dw&&ic==x.c)),"conv shape");
 Img y=image(a,o,(x.h+sy-1)/sy,(x.w+sx-1)/sx);const float*w=t->v;
 suffix(k,name,".1.running_mean");const float*bm=val(a,m,k,o);
 suffix(k,name,".1.running_var");const float*bv=val(a,m,k,o);
 suffix(k,name,".1.weight");const float*bw=val(a,m,k,o);
 suffix(k,name,".1.bias");const float*bb=val(a,m,k,o);
 // Pointwise convolutions: accumulate across spatial positions, retaining
 // the exact per-position channel order and FP32 operations. No FMA.
 if(!dw&&kh==1&&kw==1&&sy==1&&sx==1){
  size_t pixels=(size_t)x.h*x.w;
  for(int co=0;co<o;co++){
   REQ(a,bv[co]>=0,"variance");float gain=bw[co]/sqrtf(bv[co]+1e-5f);
   float*restrict dst=y.v+(size_t)co*pixels;memset(dst,0,pixels*sizeof(float));
   for(int ci=0;ci<ic;ci++){
    const float*restrict src=x.v+(size_t)ci*pixels;float q=w[(size_t)co*ic+ci];
    size_t j=0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    for(;j+4<=pixels;j+=4)vst1q_f32(dst+j,vaddq_f32(vld1q_f32(dst+j),vmulq_n_f32(vld1q_f32(src+j),q)));
#elif defined(__SSE2__)
    __m128 q4=_mm_set1_ps(q);
    for(;j+4<=pixels;j+=4)_mm_storeu_ps(dst+j,_mm_add_ps(_mm_loadu_ps(dst+j),_mm_mul_ps(_mm_loadu_ps(src+j),q4)));
#endif
    for(;j<pixels;j++)dst[j]+=src[j]*q;
   }
   for(size_t j=0;j<pixels;j++){float f=(dst[j]-bm[co])*gain+bb[co];dst[j]=f>0?f:0;}
  }return y;
 }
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
// Transpose rows in blocks of four. SIMD lanes represent independent outputs;
// each lane sums input features in the original order, with FP contraction off.
static float* linear(Arena*a,Model*m,const float*x,int t,int in,int out,const char*name){
 char k[96];suffix(k,name,".weight");const float*w=val(a,m,k,(size_t)in*out);suffix(k,name,".bias");const float*b=val(a,m,k,out);float*y=mem(a,(size_t)t*out*sizeof(float));
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__SSE2__)
 float*wt=mem(a,(size_t)in*out*sizeof(float));
 for(int j=0;j+4<=out;j+=4)for(int z=0;z<in;z++)for(int l=0;l<4;l++)wt[(size_t)j*in+4*z+l]=w[(size_t)(j+l)*in+z];
 for(int i=0;i<t;i++){
  const float*r=x+(size_t)i*in;float*d=y+(size_t)i*out;int j=0;
  for(;j+4<=out;j+=4){
   const float*q=wt+(size_t)j*in;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
   float32x4_t v=vdupq_n_f32(0);
   for(int z=0;z<in;z++)v=vaddq_f32(v,vmulq_n_f32(vld1q_f32(q+4*z),r[z]));
   vst1q_f32(d+j,vaddq_f32(v,vld1q_f32(b+j)));
#else
   __m128 v=_mm_setzero_ps();
   for(int z=0;z<in;z++)v=_mm_add_ps(v,_mm_mul_ps(_mm_loadu_ps(q+4*z),_mm_set1_ps(r[z])));
   _mm_storeu_ps(d+j,_mm_add_ps(v,_mm_loadu_ps(b+j)));
#endif
  }
  for(;j<out;j++){float v=0;for(int z=0;z<in;z++)v+=r[z]*w[(size_t)j*in+z];d[j]=v+b[j];}
 }
 release(a,wt);
#else
 for(int i=0;i<t;i++)for(int j=0;j<out;j++){float v=0;for(int z=0;z<in;z++)v+=x[(size_t)i*in+z]*w[(size_t)j*in+z];y[(size_t)i*out+j]=v+b[j];}
#endif
 return y;
}
static float* depth(Arena*a,Model*m,const float*x,int t,const char*name,int dil){
 char k[96];suffix(k,name,".weight");const float*w=val(a,m,k,96*5);suffix(k,name,".bias");const float*b=val(a,m,k,96);float*y=mem(a,(size_t)t*96*sizeof(float));
 for(int i=0;i<t;i++)for(int j=0;j<96;j++){float v=0;for(int z=0;z<5;z++){int p=i+(z-2)*dil;if(p>=0&&p<t)v+=x[(size_t)p*96+j]*w[j*5+z];}y[(size_t)i*96+j]=v+b[j];}return y;
}
static float* gru(Arena*a,Model*m,const float*x,int t,int rev){
 char k[96];const char*s=rev?"_reverse":"";suffix(k,"gru.weight_ih_l0",s);const float*wi=val(a,m,k,180*96);suffix(k,"gru.weight_hh_l0",s);const float*wh=val(a,m,k,180*60);suffix(k,"gru.bias_ih_l0",s);const float*bi=val(a,m,k,180);suffix(k,"gru.bias_hh_l0",s);const float*bh=val(a,m,k,180);
 float*y=mem(a,(size_t)t*60*sizeof(float)),h[60]={0},v[180],w[180];
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__SSE2__)
 float*ti=mem(a,180*96*sizeof(float)),*th=mem(a,180*60*sizeof(float));
 for(int j=0;j<180;j+=4)for(int l=0;l<4;l++){
  for(int z=0;z<96;z++)ti[j*96+4*z+l]=wi[(j+l)*96+z];
  for(int z=0;z<60;z++)th[j*60+4*z+l]=wh[(j+l)*60+z];
 }
#endif
 for(int it=0;it<t;it++){int i=rev?t-1-it:it;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
  const float*r=x+(size_t)i*96;
  for(int j=0;j<180;j+=4){float32x4_t xx=vdupq_n_f32(0),hh=xx;const float*qi=ti+j*96,*qh=th+j*60;
   for(int z=0;z<96;z++)xx=vaddq_f32(xx,vmulq_n_f32(vld1q_f32(qi+4*z),r[z]));
   for(int z=0;z<60;z++)hh=vaddq_f32(hh,vmulq_n_f32(vld1q_f32(qh+4*z),h[z]));
   vst1q_f32(v+j,vaddq_f32(xx,vld1q_f32(bi+j)));vst1q_f32(w+j,vaddq_f32(hh,vld1q_f32(bh+j)));
  }
#elif defined(__SSE2__)
  const float*r=x+(size_t)i*96;
  for(int j=0;j<180;j+=4){__m128 xx=_mm_setzero_ps(),hh=xx;const float*qi=ti+j*96,*qh=th+j*60;
   for(int z=0;z<96;z++)xx=_mm_add_ps(xx,_mm_mul_ps(_mm_loadu_ps(qi+4*z),_mm_set1_ps(r[z])));
   for(int z=0;z<60;z++)hh=_mm_add_ps(hh,_mm_mul_ps(_mm_loadu_ps(qh+4*z),_mm_set1_ps(h[z])));
   _mm_storeu_ps(v+j,_mm_add_ps(xx,_mm_loadu_ps(bi+j)));_mm_storeu_ps(w+j,_mm_add_ps(hh,_mm_loadu_ps(bh+j)));
  }
#else
  for(int j=0;j<180;j++){float xx=0,hh=0;for(int z=0;z<96;z++)xx+=x[(size_t)i*96+z]*wi[j*96+z];for(int z=0;z<60;z++)hh+=h[z]*wh[j*60+z];v[j]=xx+bi[j];w[j]=hh+bh[j];}
#endif
  for(int j=0;j<60;j++){float r=sig(v[j]+w[j]),u=sig(v[60+j]+w[60+j]),n=tanhf(v[120+j]+r*w[120+j]);h[j]=(1-u)*n+u*h[j];y[(size_t)i*60+j]=h[j];}
 }
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__SSE2__)
 release(a,ti);release(a,th);
#endif
 return y;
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
 if(!m->tcn){
 float*f=gru(a,m,z,t,0),*b=gru(a,m,z,t,1),*out=linear(a,m,z,t,96,120,"skip");release(a,z);const float*mean=val(a,m,"mean",D),*std=val(a,m,"std",D);
 for(int i=0;i<t;i++)for(int j=0;j<D;j++){size_t k=(size_t)i*D+j;out[k]=(out[k]+(j<60?f[(size_t)i*60+j]:b[(size_t)i*60+j-60]))*std[j]+mean[j];}release(a,f);release(a,b);return out;
 }
 // New TCN, no recurrent state. Five dilated gated residual blocks.
 float*skip=linear(a,m,z,t,96,120,"skip");
 for(int j=0;j<5;j++){
  char name[96];snprintf(name,sizeof(name),"temporal.%d.depth",j);
  float*d=depth(a,m,z,t,name,1<<j);
  snprintf(name,sizeof(name),"temporal.%d.mix",j);float*g=linear(a,m,d,t,96,192,name);release(a,d);
  float*gate=mem(a,(size_t)t*96*sizeof(float));
  for(int i=0;i<t;i++)for(int k=0;k<96;k++)gate[i*96+k]=gelu(g[i*192+k])*sig(g[i*192+96+k]);
  release(a,g);snprintf(name,sizeof(name),"temporal.%d.out",j);d=linear(a,m,gate,t,96,96,name);release(a,gate);
  for(int i=0;i<t*96;i++)z[i]+=d[i];release(a,d);
 }
 float*out=linear(a,m,z,t,96,120,"head");release(a,z);
 const float*mean=val(a,m,"mean",D),*std=val(a,m,"std",D);
 for(int i=0;i<t*D;i++)out[i]=(out[i]+skip[i])*std[i%D]+mean[i%D];release(a,skip);return out;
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
const char*neko_v3_error(void){return error_msg?error_msg:"";}
// Prefix beam decoding, no language model or new model parameters. Native Q5
// logits with the same top-K candidate definition as the development audit.
enum {BEAM_MAX=12,TOP_K=8,FRAME_MAX=MAX_W/8,CAND_MAX=BEAM_MAX*(TOP_K+2)};
typedef struct {float v[TOP_K],blank;uint16_t id[TOP_K];} Top;
typedef struct {uint16_t id[FRAME_MAX];uint16_t n;uint32_t hash;double pb,pn;} Prefix;
static double logplus(double a,double b){if(a==-INFINITY)return b;if(b==-INFINITY)return a;if(a<b){double t=a;a=b;b=t;}return a+log1p(exp(b-a));}
// Open-addressed prefix index. Candidate insertion order and all log-add
// operations are unchanged. Hash collisions are always resolved by full
// length/sequence comparison, so they cannot change the recognition result.
enum {PREFIX_SLOTS=256};
static void add_prefix(Arena*a,Prefix*dst,int*count,int*slots,const Prefix*p,int add,double pb,double pn){
 unsigned n=p->n+(add>=0);REQ(a,n<=FRAME_MAX,"beam length");
 uint32_t hash=add<0?p->hash:(p->hash^(uint32_t)(add+1))*16777619u;
 unsigned slot=(hash^(hash>>16))&(PREFIX_SLOTS-1);int i;
 while(slots[slot]){
  i=slots[slot]-1;
  if(dst[i].hash==hash&&dst[i].n==n&&!memcmp(dst[i].id,p->id,p->n*sizeof(uint16_t))&&(add<0||dst[i].id[n-1]==(uint16_t)add))goto merge;
  slot=(slot+1)&(PREFIX_SLOTS-1);
 }
 i=*count;REQ(a,i<CAND_MAX,"beam candidates");++*count;slots[slot]=i+1;
 dst[i].n=(uint16_t)n;dst[i].hash=hash;memcpy(dst[i].id,p->id,p->n*sizeof(uint16_t));if(add>=0)dst[i].id[n-1]=(uint16_t)add;dst[i].pb=-INFINITY;dst[i].pn=-INFINITY;
merge:
 dst[i].pb=logplus(dst[i].pb,pb);dst[i].pn=logplus(dst[i].pn,pn);
}
static int prefix_ctc(Arena*a,const Top*top,int n,int B,int*out){
 Prefix*beam=mem(a,BEAM_MAX*sizeof(Prefix)),*cand=mem(a,CAND_MAX*sizeof(Prefix));int nb=1;beam[0].n=0;beam[0].hash=2166136261u;beam[0].pb=0;beam[0].pn=-INFINITY;
 for(int i=0;i<n;i++){
  int nc=0,slots[PREFIX_SLOTS]={0};const Top*t=top+i;
  for(int j=0;j<nb;j++){
   const Prefix*p=beam+j;double total=logplus(p->pb,p->pn);int last=p->n?p->id[p->n-1]:-1;
   add_prefix(a,cand,&nc,slots,p,-1,total+t->blank,-INFINITY);
   for(int k=0;k<TOP_K;k++){
    int c=t->id[k];double v=t->v[k];if(!c)continue;
    if(c==last){add_prefix(a,cand,&nc,slots,p,-1,-INFINITY,p->pn+v);if(p->pb!=-INFINITY)add_prefix(a,cand,&nc,slots,p,c,-INFINITY,p->pb+v);}
    else add_prefix(a,cand,&nc,slots,p,c,-INFINITY,total+v);
   }
  }
  nb=nc<B?nc:B;double scores[CAND_MAX];for(int k=0;k<nc;k++)scores[k]=logplus(cand[k].pb,cand[k].pn);
  for(int k=0;k<nb;k++){int best=-1;for(int j=0;j<nc;j++)if(best<0||scores[j]>scores[best])best=j;beam[k].n=cand[best].n;beam[k].hash=cand[best].hash;beam[k].pb=cand[best].pb;beam[k].pn=cand[best].pn;memcpy(beam[k].id,cand[best].id,(size_t)beam[k].n*sizeof(uint16_t));scores[best]=-INFINITY;}
 }
 int count=beam[0].n;for(int i=0;i<count;i++)out[i]=beam[0].id[i];return count;
}
