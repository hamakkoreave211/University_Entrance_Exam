// NekoOCR prototype: lossless Q5 / mixed precision classifier decoder and
// portable FP32 scoring from packed Q4/Q8. No ONNX Runtime / OpenCV dependency.
#include <zlib.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <memory>
#include <fstream>
#include <stdexcept>
#include <string>
#include <limits>
#include <thread>
#include <atomic>
#include <algorithm>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
namespace {
constexpr uint32_t V=18710,D=120;constexpr size_t MAX_RAW=12*1024*1024;
thread_local std::string error;
uint32_t u32(const uint8_t*p){return uint32_t(p[0])|uint32_t(p[1])<<8|uint32_t(p[2])<<16|uint32_t(p[3])<<24;}
float fp32(const uint8_t*p){uint32_t x=u32(p);float f;std::memcpy(&f,&x,4);return f;}
float half(const uint8_t*p){uint32_t x=uint32_t(p[0])|(uint32_t(p[1])<<8);int e=(x>>10)&31,m=x&1023;float f=e==0?std::ldexp(float(m),-24):(e==31?std::numeric_limits<float>::infinity():std::ldexp(float(1024+m),e-25));return x&32768?-f:f;}
void require(bool x,const char*s){if(!x)throw std::runtime_error(s);}
struct Part {uint32_t n=0,g=0;std::vector<int8_t>q;std::vector<float>scale,bias;};
Part single(const uint8_t*data,size_t bytes){
 require(bytes>0&&bytes<=MAX_RAW,"invalid compressed segment");
 std::vector<uint8_t>a(MAX_RAW);uLongf len=a.size();
 require(uncompress(a.data(),&len,data,bytes)==Z_OK&&len>=20,"decompression failed");
 auto*p=a.data();require(!std::memcmp(p,"NKH1",4),"single header");
 uint32_t n=u32(p+4),d=u32(p+8),bits=u32(p+12),g=u32(p+16);
 require(n>0&&n<=V&&d==D&&bits>=3&&bits<=8&&g>0&&g<=D&&D%g==0,"single dimensions");
 size_t ns=size_t(n)*D/g,nq=size_t(n)*D,dataoff=20+ns*2+size_t(n)*4,nb=(nq*bits+7)/8;
 require(dataoff+nb==len,"single length");
 Part part;part.n=n;part.g=g;part.q.resize(nq);part.scale.resize(ns);part.bias.resize(n);
 for(size_t i=0;i<ns;i++){float f=half(p+20+2*i);require(f>0&&std::isfinite(f),"scale invalid");part.scale[i]=f;}
 for(size_t i=0;i<n;i++){float f=fp32(p+20+2*ns+4*i);require(std::isfinite(f),"bias invalid");part.bias[i]=f;}
 const uint8_t*r=p+dataoff;const uint32_t limit=(1u<<bits)-1u,mid=(1u<<(bits-1))-1u;
 for(size_t i=0;i<nq;i++){
   size_t b=i*bits,idx=b>>3;uint32_t v=r[idx];if((b&7)+bits>8){require(idx+1<nb,"short bit stream");v|=uint32_t(r[idx+1])<<8;}
   v=(v>>(b&7))&limit;require(v!=limit,"unused code");part.q[i]=int8_t(int(v)-int(mid));
 }
 return part;
}

// Bounded inflate of a single NKH2 stream. Every encoded byte must be consumed.
std::vector<uint8_t> inflate_exact(const uint8_t *p,size_t len,size_t expected){
 require(len>0&&len<=MAX_RAW&&expected<=MAX_RAW,"stream bounds");
 std::vector<uint8_t>a(expected);z_stream z{};z.next_in=const_cast<Bytef*>(p);
 z.avail_in=uInt(len);z.next_out=a.data();z.avail_out=uInt(expected);
 require(inflateInit(&z)==Z_OK,"inflate init");
 int rc=inflate(&z,Z_FINISH);bool ok=rc==Z_STREAM_END&&z.total_out==expected&&z.total_in==len;
 inflateEnd(&z);require(ok,"invalid NKH2 stream");return a;
}
Part lossless(const uint8_t*p,size_t bytes){
 constexpr size_t header=40,nq=size_t(V)*D,plane=(nq+7)/8;
 require(bytes>=header&&!std::memcmp(p,"NKH2",4)&&u32(p+4)==V&&u32(p+8)==D,"NKH2 header");
 size_t pos=header;std::vector<uint8_t>a[7];
 const size_t expected[7]={2*V,4*V,plane,plane,plane,plane,plane};
 for(size_t i=0;i<7;i++){size_t n=u32(p+12+i*4);require(n>0&&n<=bytes-pos,"NKH2 bounds");a[i]=inflate_exact(p+pos,n,expected[i]);pos+=n;}
 require(pos==bytes,"NKH2 length");
 Part out;out.n=V;out.g=D;out.scale.resize(V);out.bias.resize(V);out.q.resize(nq);
 for(size_t i=0;i<V;i++){
  uint8_t s[2]={a[0][i],a[0][V+i]},b[4]={a[1][i],a[1][V+i],a[1][2*V+i],a[1][3*V+i]};
  float sc=half(s),bb=fp32(b);require(sc>0&&std::isfinite(sc)&&std::isfinite(bb),"NKH2 metadata");out.scale[i]=sc;out.bias[i]=bb;
 }
 for(size_t i=0;i<nq;i++){
  unsigned u=0;for(size_t k=0;k<5;k++)u|=((a[k+2][i>>3]>>(i&7))&1u)<<k;
  require(u<=30,"NKH2 unused weight code");out.q[i]=int8_t(u&1?-int((u+1)/2):int(u/2));
 }
 return out;
}
struct Head {Part parts[2];std::vector<uint8_t>mask;std::vector<uint32_t>index;};
std::unique_ptr<Head> load(const uint8_t*p,size_t bytes){
 if(bytes>=4&&std::memcmp(p,"NKM1",4)!=0){
  auto h=std::make_unique<Head>();h->parts[0]=!std::memcmp(p,"NKH2",4)?lossless(p,bytes):single(p,bytes);
  require(h->parts[0].n==V&&h->parts[0].g==D,"full Q5 dimensions");h->mask.assign(V,0);h->index.resize(V);
  for(uint32_t i=0;i<V;i++)h->index[i]=i;return h;
 }
 require(bytes>=20&&std::memcmp(p,"NKM1",4)==0,"mixed header");
 uint32_t n=u32(p+4),ms=u32(p+8),a=u32(p+12),b=u32(p+16);
 require(n==V&&ms==(V+7)/8&&size_t(20)+ms+a+b==bytes,"mixed bounds");
 auto h=std::make_unique<Head>();h->parts[0]=single(p+20+ms,a);h->parts[1]=single(p+20+ms+a,b);h->mask.resize(V);h->index.resize(V);
 uint32_t count[2]={0,0};for(uint32_t i=0;i<V;i++){uint8_t k=(p[20+i/8]>>(i%8))&1;h->mask[i]=k;h->index[i]=count[k]++;}
 require(count[0]==h->parts[0].n&&count[1]==h->parts[1].n,"mixed class map");return h;
}
// 16 signed int8 weights at a time, convert to float and multiply by feature.
// No integer narrowing of activations: model stays the verified FP32 computation.
float dot(const float*x,const int8_t*q,size_t n){
 size_t i=0;float v=0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
 float32x4_t acc0=vdupq_n_f32(0),acc1=acc0,acc2=acc0,acc3=acc0;
 for(;i+16<=n;i+=16){
  int8x16_t a=vld1q_s8(q+i);int16x8_t lo=vmovl_s8(vget_low_s8(a)),hi=vmovl_s8(vget_high_s8(a));
  acc0=vaddq_f32(acc0,vmulq_f32(vld1q_f32(x+i),vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)))));
  acc1=vaddq_f32(acc1,vmulq_f32(vld1q_f32(x+i+4),vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)))));
  acc2=vaddq_f32(acc2,vmulq_f32(vld1q_f32(x+i+8),vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)))));
  acc3=vaddq_f32(acc3,vmulq_f32(vld1q_f32(x+i+12),vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)))));
 }
 float s[4];vst1q_f32(s,vaddq_f32(vaddq_f32(acc0,acc1),vaddq_f32(acc2,acc3)));v=s[0]+s[1]+s[2]+s[3];
#elif defined(__SSE2__)
 __m128 ac0=_mm_setzero_ps(),ac1=ac0,ac2=ac0,ac3=ac0;
 for(;i+16<=n;i+=16){
  __m128i a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(q+i));__m128i sign=_mm_cmpgt_epi8(_mm_setzero_si128(),a);
  __m128i lo=_mm_unpacklo_epi8(a,sign),hi=_mm_unpackhi_epi8(a,sign);
  __m128i slo=_mm_cmpgt_epi16(_mm_setzero_si128(),lo),shi=_mm_cmpgt_epi16(_mm_setzero_si128(),hi);
  ac0=_mm_add_ps(ac0,_mm_mul_ps(_mm_loadu_ps(x+i),_mm_cvtepi32_ps(_mm_unpacklo_epi16(lo,slo))));
  ac1=_mm_add_ps(ac1,_mm_mul_ps(_mm_loadu_ps(x+i+4),_mm_cvtepi32_ps(_mm_unpackhi_epi16(lo,slo))));
  ac2=_mm_add_ps(ac2,_mm_mul_ps(_mm_loadu_ps(x+i+8),_mm_cvtepi32_ps(_mm_unpacklo_epi16(hi,shi))));
  ac3=_mm_add_ps(ac3,_mm_mul_ps(_mm_loadu_ps(x+i+12),_mm_cvtepi32_ps(_mm_unpackhi_epi16(hi,shi))));
 }
 float s[4];_mm_storeu_ps(s,_mm_add_ps(_mm_add_ps(ac0,ac1),_mm_add_ps(ac2,ac3)));v=s[0]+s[1]+s[2]+s[3];
#endif
 for(;i<n;i++)v+=x[i]*float(q[i]);return v;
}
}
extern "C" {
const char*neko_head_error(){return error.c_str();}
void*neko_head_open(const char*path){
 try{std::ifstream f(path,std::ios::binary|std::ios::ate);require(bool(f),"open failed");auto size=f.tellg();require(size>0&&size<=int64_t(MAX_RAW),"asset bytes invalid");std::vector<uint8_t>a((size_t)size);f.seekg(0);require(bool(f.read(reinterpret_cast<char*>(a.data()),size)),"read failed");return load(a.data(),a.size()).release();}
 catch(const std::exception&e){error=e.what();return nullptr;}
}
void neko_head_close(void*h){delete static_cast<Head*>(h);}
#ifdef NEKO_TEST_EXPORT
int neko_head_export_q5(void*h,int8_t*q,float*scale,float*bias){
 if(!h||!q||!scale||!bias)return -1;
 auto&p=static_cast<Head*>(h)->parts[0];if(p.n!=V||p.g!=D)return -1;
 std::memcpy(q,p.q.data(),size_t(V)*D);std::memcpy(scale,p.scale.data(),V*sizeof(float));std::memcpy(bias,p.bias.data(),V*sizeof(float));return V;
}
#endif
int neko_head_top1(void*h,const float*x,int frames,int*idx){
 try{require(h&&x&&idx&&frames>0&&frames<=4096,"invalid input");auto& head=*static_cast<Head*>(h);
 for(int t=0;t<frames;t++){const float*f=x+size_t(t)*D;for(uint32_t i=0;i<D;i++)require(std::isfinite(f[i]),"invalid feature");
   float best=-std::numeric_limits<float>::infinity();uint32_t cls=0;
   for(uint32_t i=0;i<V;i++){auto&p=head.parts[head.mask[i]];uint32_t j=head.index[i];size_t ng=D/p.g;float v=p.bias[j];
     const int8_t*q=p.q.data()+size_t(j)*D;const float*s=p.scale.data()+size_t(j)*ng;
     for(size_t k=0;k<ng;k++)v+=dot(f+k*p.g,q+k*p.g,p.g)*s[k];
     if(v>best){best=v;cls=i;}}
   idx[t]=int(cls);
 }return frames;
 }catch(const std::exception&e){error=e.what();return -1;}
}
// Frame-level parallelization keeps the same arithmetic and class iteration
// as the verified single-thread implementation. The caller controls threads.
int neko_head_top1_parallel(void*h,const float*x,int frames,int*idx,int workers){
 if(!h||!x||!idx||frames<=0||frames>4096||workers<=0||workers>8){error="invalid parallel input";return -1;}
 workers=std::min(workers,frames);
 if(workers==1)return neko_head_top1(h,x,frames,idx);
 std::vector<std::thread> threads;std::atomic<int> failed{0};
 try{
  // Static partitions avoid contention; model bytes are read-only.
  for(int i=1;i<workers;i++)threads.emplace_back([&,i](){int a=frames*i/workers,b=frames*(i+1)/workers;if(neko_head_top1(h,x+size_t(a)*D,b-a,idx+a)!=b-a)failed.store(1);});
  int b=frames/workers;if(neko_head_top1(h,x,b,idx)!=b)failed.store(1);
 }catch(...){failed.store(1);}
 for(auto&t:threads)if(t.joinable())t.join();
 if(failed.load()){error="parallel classifier failed";return -1;}return frames;
}
}
